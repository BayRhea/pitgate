"""CI-only PR diff auditor using EVREN OpenAI-compatible Chat Completions API.

This script runs exclusively inside GitHub Actions PR workflows (never in live `src/` or `frontend/`).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MAX_DIFF_CHARS = 16_000
MAX_CONTRACTS_CHARS = 10_000
MAX_ERROR_BODY_CHARS = 2_000
MAX_MODEL_RETRIES = 2
REQUEST_TIMEOUT_SECONDS = 120
USER_AGENT = "Mozilla/5.0 (compatible; PitGate-CI-Auditor/0.1)"

NON_CHAT_MODEL_KEYWORDS = (
    "ocr",
    "embed",
    "rerank",
    "guard",
    "asr",
    "whisper",
    "tts",
    "stt",
)

CHAT_FALLBACK_PRIORITY = (
    "glm",
    "deepseek-v",
    "qwen3.8",
    "gemma-4-31b",
    "auto",
)

FAST_FALLBACK_PRIORITY = (
    "deepseek-v4.1-flash",
    "qwen3.8-flash-next",
    "deepseek-v4-flash",
    "gemma-4-31b",
    "auto",
)

DIFF_PRIORITY_PREFIXES = (
    "src/",
    "specs/",
    "tests/",
    ".github/",
)

SYSTEM_PROMPT = """You are an adversarial security and quantitative-integrity auditor for the PitGate repository.
Do NOT perform long reasoning or chain-of-thought; return ONLY the requested valid JSON object immediately.
(Uzun akıl yürütme yapma, yalnızca istenen geçerli JSON nesnesini döndür.)

Audit ONLY the provided git diff and specs/contracts.py for these four critical violation classes:
1. Look-ahead bias: missing mandatory `as_of_time` filtering, using candle open time instead of close time as `event_time`, future leakage, or global scaling across folds.
2. Live-code LLM imports or calls: any LLM SDK import (`openai`, `anthropic`, `google.genai`, `litellm`, `langchain`, etc.) or LLM API call inside `src/` or `frontend/`. (Note: `.github/scripts/llm_auditor.py` is CI-only and explicitly exempt.)
3. Pickle usage: any `.pkl`, `pickle`, `cPickle`, or `joblib` serialization usage.
4. Test or policy weakening: loosening assertions, deleting adversarial tests, or relaxing thresholds in `specs/audit_policy.yaml`.

Return ONLY a valid JSON object (no markdown commentary outside JSON) with this exact schema:
{
  "severity": "low" | "medium" | "high",
  "findings": [
    {"category": "string", "file": "string", "detail": "string"}
  ],
  "pm_summary_tr": "Tam olarak 3 cümleden oluşan kısa, net Türkçe yönetici özeti."
}

Use "high" ONLY if a real violation of the 4 rules above exists in the diff. If everything is clean, use "low" and an empty findings list.
"""


def _sanitize_model_name(raw: str) -> str:
    """Return the first non-empty stripped line from EVREN_MODEL_NAME."""
    for line in raw.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _resolve_endpoints(raw_base_url: str) -> tuple[str, str]:
    """Normalize EVREN_API_BASE_URL into (chat_completions_url, models_url)."""
    cleaned = raw_base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("EVREN_API_BASE_URL must include scheme and host (e.g. https://evren-llmapi.ssyz.org.tr/v1)")

    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        base_path = path[: -len("/chat/completions")].rstrip("/") or "/v1"
    elif path.endswith("/models"):
        base_path = path[: -len("/models")].rstrip("/") or "/v1"
    elif not path:
        base_path = "/v1"
    else:
        base_path = path

    chat_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"{base_path}/chat/completions", "", ""))
    models_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"{base_path}/models", "", ""))
    return chat_url, models_url


def _safe_url_path(url: str) -> str:
    """Return URL path without credentials or query parameters for safe logging."""
    return urllib.parse.urlsplit(url).path or "/"


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if len(body) > MAX_ERROR_BODY_CHARS:
        body = body[:MAX_ERROR_BODY_CHARS] + "... [truncated]"
    return body or "<empty response body>"


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if "timed out" in str(reason).lower() or "timeout" in str(reason).lower():
            return True
    return "timed out" in str(exc).lower()


def _extract_suggested_models(err_body: str) -> list[str]:
    """Extract error.evren.suggested_models list from an EVREN 404 JSON error body."""
    try:
        payload = json.loads(err_body)
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    err = payload.get("error")
    if not isinstance(err, dict):
        return []
    evren_info = err.get("evren")
    if not isinstance(evren_info, dict):
        return []
    suggested = evren_info.get("suggested_models")
    if not isinstance(suggested, list):
        return []
    return [str(m).strip() for m in suggested if isinstance(m, str) and m.strip()]


def _is_chat_capable_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(keyword in lowered for keyword in NON_CHAT_MODEL_KEYWORDS)


def _normalize_model_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _select_fallback_model(
    requested: str,
    available: list[str],
    tried: set[str],
) -> tuple[str, str] | None:
    """Choose the best untried fallback model from EVREN's /v1/models list after 404."""
    candidates = [m for m in available if m not in tried]
    if not candidates:
        return None

    req_lower = requested.lower()
    # 1. Exact case-insensitive match
    for m in candidates:
        if m.lower() == req_lower:
            return m, "models-case-insensitive"

    # 2. Prefix / normalized match among chat-capable models
    chat_candidates = [m for m in candidates if _is_chat_capable_model(m)]
    req_norm = _normalize_model_token(requested)
    if req_norm:
        for m in chat_candidates:
            leaf = m.split("/")[-1]
            leaf_norm = _normalize_model_token(leaf)
            full_norm = _normalize_model_token(m)
            if (
                leaf.lower().startswith(req_lower)
                or m.lower().startswith(req_lower)
                or leaf_norm.startswith(req_norm)
                or full_norm.startswith(req_norm)
                or req_norm.startswith(leaf_norm)
            ):
                return m, "models-prefix-normalized"

    # 3. Priority chat model fallback
    for prefix in CHAT_FALLBACK_PRIORITY:
        for m in chat_candidates:
            lowered = m.lower()
            leaf_lower = lowered.split("/")[-1]
            if leaf_lower.startswith(prefix) or lowered.startswith(prefix) or prefix in leaf_lower:
                return m, f"models-priority-fallback({prefix})"

    if chat_candidates:
        return chat_candidates[0], "models-first-chat-fallback"

    return None


def _select_fast_fallback_model(
    available: list[str],
    tried: set[str],
) -> tuple[str, str] | None:
    """Choose the fastest untried chat model after a timeout."""
    chat_candidates = [m for m in available if m not in tried and _is_chat_capable_model(m)]
    if not chat_candidates:
        return None

    for target in FAST_FALLBACK_PRIORITY:
        target_lower = target.lower()
        for m in chat_candidates:
            lowered = m.lower()
            leaf_lower = lowered.split("/")[-1]
            if (
                lowered == target_lower
                or leaf_lower == target_lower
                or leaf_lower.startswith(target_lower)
                or target_lower in leaf_lower
            ):
                return m, f"timeout-fast-fallback({target})"

    return chat_candidates[0], "timeout-first-chat-fallback"


def _prioritize_and_truncate_diff(raw_diff: str, max_chars: int = MAX_DIFF_CHARS) -> str:
    """Order diff hunks prioritizing src/, specs/, tests/, .github/ and truncate safely."""
    if not raw_diff.strip():
        return raw_diff

    sections = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    file_sections = [s for s in sections if s]

    def _section_priority(section: str) -> int:
        first_line = section.splitlines()[0] if section else ""
        match = re.search(r" b/([^\s]+)$", first_line)
        rel_path = match.group(1) if match else ""
        for idx, prefix in enumerate(DIFF_PRIORITY_PREFIXES):
            if rel_path.startswith(prefix):
                return idx
        return len(DIFF_PRIORITY_PREFIXES)

    ordered = sorted(file_sections, key=_section_priority)
    combined = "".join(ordered)
    if len(combined) > max_chars:
        combined = (
            combined[:max_chars]
            + f"\n\n... [DIFF TRUNCATED AT {max_chars} CHARS FOR AUDIT SAFETY; PRIORITY: src/, specs/, tests/, .github/] ...\n"
        )
    return combined


def _get_text_diff(base_ref: str) -> str:
    cmd = [
        "git",
        "diff",
        "--no-color",
        f"origin/{base_ref}...HEAD",
        "--",
        ".",
        ":(exclude)*.parquet",
        ":(exclude)*.png",
        ":(exclude)*.jpg",
        ":(exclude)*.jpeg",
        ":(exclude)*.gif",
        ":(exclude)*.pdf",
        ":(exclude)*.zip",
        ":(exclude)*.gz",
    ]
    raw_diff = subprocess.check_output(cmd, text=True, errors="replace")
    return _prioritize_and_truncate_diff(raw_diff, MAX_DIFF_CHARS)


def _read_contracts() -> str:
    contracts_path = Path("specs/contracts.py")
    if not contracts_path.exists():
        return "# specs/contracts.py not found in workspace"
    text = contracts_path.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_CONTRACTS_CHARS:
        text = text[:MAX_CONTRACTS_CHARS] + "\n# ... [TRUNCATED] ...\n"
    return text


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _extract_message_text(message: dict) -> str:
    """Extract text from message.content, falling back to reasoning_content if content is empty."""
    content = message.get("content")
    if isinstance(content, list):
        content_text = "".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()
    elif isinstance(content, str):
        content_text = content.strip()
    else:
        content_text = ""

    if content_text:
        return content_text

    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if isinstance(reasoning, list):
        reasoning_text = "".join(part.get("text", "") for part in reasoning if isinstance(part, dict)).strip()
    else:
        reasoning_text = str(reasoning).strip()

    if reasoning_text:
        print("INFO: message.content was empty; parsing JSON from reasoning_content.", file=sys.stderr)
        return reasoning_text

    raise ValueError("Assistant response had empty content and empty reasoning_content")


def _fetch_available_models(models_url: str, api_key: str) -> list[str]:
    req = urllib.request.Request(
        models_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_body = _read_http_error_body(exc)
        print(
            f"Model discovery failed: HTTP {exc.code} on {_safe_url_path(models_url)} -> {err_body}",
            file=sys.stderr,
        )
        return []
    except Exception as exc:
        print(f"Model discovery failed on {_safe_url_path(models_url)}: {exc}", file=sys.stderr)
        return []

    items = payload.get("data", []) if isinstance(payload, dict) else []
    model_ids = [
        str(item["id"]).strip()
        for item in items
        if isinstance(item, dict) and item.get("id")
    ]
    print(f"EVREN available model IDs ({len(model_ids)}): {model_ids}", file=sys.stderr)
    return model_ids


def _post_chat_completions(
    chat_url: str,
    api_key: str,
    model_name: str,
    user_content: str,
) -> dict:
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    message = body["choices"][0]["message"]
    raw_text = _extract_message_text(message)
    parsed_json_str = _strip_json_fences(raw_text)
    result = json.loads(parsed_json_str)
    if not isinstance(result, dict):
        raise ValueError("Auditor response JSON must be an object")
    return result


def _call_evren_auditor(
    base_url: str,
    api_key: str,
    model_name: str,
    diff_text: str,
    contracts_text: str,
) -> dict:
    chat_url, models_url = _resolve_endpoints(base_url)
    user_content = (
        "### specs/contracts.py\n"
        f"```python\n{contracts_text}\n```\n\n"
        "### PR git diff (binary/parquet excluded)\n"
        f"```diff\n{diff_text}\n```"
    )

    tried_models: set[str] = {model_name}
    available_models: list[str] | None = None
    last_exc: BaseException | None = None
    last_failure_kind = ""
    err_body = ""

    try:
        return _post_chat_completions(chat_url, api_key, model_name, user_content)
    except urllib.error.HTTPError as exc:
        err_body = _read_http_error_body(exc)
        print(
            f"EVREN API HTTPError: status={exc.code} path={_safe_url_path(chat_url)} "
            f"model={model_name!r} body={err_body}",
            file=sys.stderr,
        )
        if exc.code != 404:
            raise
        last_exc = exc
        last_failure_kind = "404"
    except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
        if not _is_timeout_error(exc):
            raise
        print(
            f"EVREN API TimeoutError ({REQUEST_TIMEOUT_SECONDS}s): path={_safe_url_path(chat_url)} "
            f"model={model_name!r} detail={exc}",
            file=sys.stderr,
        )
        last_exc = exc
        last_failure_kind = "timeout"

    # Automatic recovery for 404 (model_not_found) and TimeoutError (max 2 retries)
    for attempt in range(1, MAX_MODEL_RETRIES + 1):
        next_model: str | None = None
        recovery_reason = ""

        if last_failure_kind == "timeout":
            if available_models is None:
                available_models = _fetch_available_models(models_url, api_key)
            picked = _select_fast_fallback_model(available_models, tried_models)
            if picked is not None:
                next_model, recovery_reason = picked
        else:
            # 404 recovery step 1: suggested_models[0] from 404 body
            suggested = _extract_suggested_models(err_body)
            if suggested:
                candidate = next((m for m in suggested if m not in tried_models), None)
                if candidate is not None:
                    next_model = candidate
                    recovery_reason = "suggested_models"

            # 404 recovery step 2: GET .../v1/models matching & chat fallback
            if next_model is None:
                if available_models is None:
                    available_models = _fetch_available_models(models_url, api_key)
                picked = _select_fallback_model(model_name, available_models, tried_models)
                if picked is not None:
                    next_model, recovery_reason = picked

        if next_model is None:
            print("No untried EVREN fallback model available; aborting recovery.", file=sys.stderr)
            break

        tried_models.add(next_model)
        print(
            f"EVREN {last_failure_kind} recovery attempt {attempt}/{MAX_MODEL_RETRIES} "
            f"[{recovery_reason}]: retrying with model={next_model!r}",
            file=sys.stderr,
        )
        try:
            return _post_chat_completions(chat_url, api_key, next_model, user_content)
        except urllib.error.HTTPError as retry_exc:
            err_body = _read_http_error_body(retry_exc)
            print(
                f"EVREN API recovery HTTPError: status={retry_exc.code} "
                f"path={_safe_url_path(chat_url)} model={next_model!r} body={err_body}",
                file=sys.stderr,
            )
            last_exc = retry_exc
            if retry_exc.code != 404:
                raise
            last_failure_kind = "404"
        except (TimeoutError, socket.timeout, urllib.error.URLError) as retry_exc:
            if not _is_timeout_error(retry_exc):
                raise
            print(
                f"EVREN API recovery TimeoutError ({REQUEST_TIMEOUT_SECONDS}s): "
                f"path={_safe_url_path(chat_url)} model={next_model!r} detail={retry_exc}",
                file=sys.stderr,
            )
            last_exc = retry_exc
            last_failure_kind = "timeout"

    assert last_exc is not None
    raise last_exc


def _post_pr_comment(repo: str, pr_number: str, github_token: str, audit_result: dict) -> None:
    severity = str(audit_result.get("severity", "unknown")).lower()
    summary_tr = str(audit_result.get("pm_summary_tr", "")).strip()
    findings = audit_result.get("findings") or []

    badge = {"low": "🟢 LOW", "medium": "🟡 MEDIUM", "high": "🔴 HIGH"}.get(severity, f"⚪ {severity.upper()}")
    lines = [
        f"### PitGate EVREN PR Denetim Özeti — {badge}",
        "",
        summary_tr or "Denetim özeti üretilemedi.",
    ]

    if isinstance(findings, list) and findings:
        lines.append("")
        lines.append("**Bulgular:**")
        for item in findings[:10]:
            if isinstance(item, dict):
                cat = item.get("category", "genel")
                fpath = item.get("file", "-")
                detail = item.get("detail", "")
                lines.append(f"- `[{cat}]` `{fpath}`: {detail}")
            else:
                lines.append(f"- {item}")

    comment_body = "\n".join(lines)
    url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
    req = urllib.request.Request(
        url,
        data=json.dumps({"body": comment_body}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status not in (200, 201):
            raise RuntimeError(f"Failed to post PR comment: HTTP {resp.status}")


def main() -> int:
    base_url = os.environ.get("EVREN_API_BASE_URL", "").strip()
    api_key = os.environ.get("EVREN_API_KEY", "").strip()
    model_name = _sanitize_model_name(os.environ.get("EVREN_MODEL_NAME", ""))
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    base_ref = os.environ.get("GITHUB_BASE_REF", "main").strip() or "main"
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_number = os.environ.get("PR_NUMBER", "").strip()

    missing = [
        name
        for name, val in (
            ("EVREN_API_BASE_URL", base_url),
            ("EVREN_API_KEY", api_key),
            ("EVREN_MODEL_NAME", model_name),
        )
        if not val
    ]
    if missing:
        print(f"ERROR: Missing required EVREN audit secrets: {', '.join(missing)}", file=sys.stderr)
        return 1

    diff_text = _get_text_diff(base_ref)
    if not diff_text.strip():
        print("No text diff detected; skipping EVREN LLM audit.")
        return 0

    contracts_text = _read_contracts()

    try:
        audit_result = _call_evren_auditor(base_url, api_key, model_name, diff_text, contracts_text)
    except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"ERROR: EVREN LLM audit call or parse failed: {exc}", file=sys.stderr)
        return 1

    severity = str(audit_result.get("severity", "high")).lower()
    summary_tr = str(audit_result.get("pm_summary_tr", "")).strip()
    print(f"EVREN Audit Severity: {severity}")
    print(f"PM Summary (TR): {summary_tr}")

    if github_token and repo and pr_number:
        try:
            _post_pr_comment(repo, pr_number, github_token, audit_result)
            print(f"Posted audit summary comment to PR #{pr_number}.")
        except Exception as exc:
            print(f"WARNING: Could not post PR comment: {exc}", file=sys.stderr)

    if severity == "high":
        print("FAIL: High-severity audit finding detected.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
