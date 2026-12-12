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
REQUEST_TIMEOUT_SECONDS = 45
USER_AGENT = "Mozilla/5.0 (compatible; PitGate-CI-Auditor/0.1)"

NON_CHAT_MODEL_KEYWORDS = (
    "asr",
    "ocr",
    "embedding",
    "embed",
    "reranker",
    "rerank",
    "guard",
    "vox",
    "clef",
    "laya",
    "whisper",
    "tts",
    "stt",
)

FAST_FALLBACK_MODELS = (
    "deepseek-v4.1-flash",
    "qwen3.8-flash-next",
    "deepseek-v4-flash",
    "gemma-4-31b",
    "glm-5.3",
    "auto",
)

RETRYABLE_HTTP_CODES = {404, 429, 500, 502, 503, 504}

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


class EvrenCapacityUnavailableError(RuntimeError):
    """Raised when every candidate EVREN model is temporarily unavailable or at capacity."""

    def __init__(self, attempts: list[str]) -> None:
        self.attempts = attempts
        super().__init__("All EVREN candidate models were temporarily unavailable: " + "; ".join(attempts))


def _is_chat_capable_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(keyword in lowered for keyword in NON_CHAT_MODEL_KEYWORDS)


def _build_candidate_models(raw_secret: str) -> list[str]:
    """Parse multi-line/comma/space-separated EVREN_MODEL_NAME, filter non-chat models, and append fast fallbacks."""
    tokens = [tok.strip() for tok in re.split(r"[\s,]+", raw_secret.strip()) if tok.strip()]

    candidates: list[str] = []
    seen_lower: set[str] = set()

    for tok in tokens:
        if not _is_chat_capable_model(tok):
            print(f"Skipping non-chat model from EVREN_MODEL_NAME: {tok!r}", file=sys.stderr)
            continue
        key = tok.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            candidates.append(tok)

    for fallback in FAST_FALLBACK_MODELS:
        key = fallback.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            candidates.append(fallback)

    return candidates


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
    return [str(m).strip() for m in suggested if isinstance(m, str) and m.strip() and _is_chat_capable_model(m)]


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
    candidate_models: list[str],
    diff_text: str,
    contracts_text: str,
) -> tuple[dict, str]:
    chat_url, _ = _resolve_endpoints(base_url)
    user_content = (
        "### specs/contracts.py\n"
        f"```python\n{contracts_text}\n```\n\n"
        "### PR git diff (binary/parquet excluded)\n"
        f"```diff\n{diff_text}\n```"
    )

    queue = list(candidate_models)
    seen_lower = {m.lower() for m in queue}
    attempts: list[str] = []

    idx = 0
    while idx < len(queue):
        model_name = queue[idx]
        idx += 1
        print(
            f"EVREN audit attempt {idx}/{len(queue)}: model={model_name!r} "
            f"path={_safe_url_path(chat_url)} timeout={REQUEST_TIMEOUT_SECONDS}s",
            file=sys.stderr,
        )
        try:
            result = _post_chat_completions(chat_url, api_key, model_name, user_content)
            return result, model_name
        except urllib.error.HTTPError as exc:
            err_body = _read_http_error_body(exc)
            print(
                f"EVREN API HTTPError: status={exc.code} path={_safe_url_path(chat_url)} "
                f"model={model_name!r} body={err_body}",
                file=sys.stderr,
            )
            if exc.code in RETRYABLE_HTTP_CODES:
                attempts.append(f"{model_name}: HTTP {exc.code}")
                if exc.code == 404:
                    for suggested in reversed(_extract_suggested_models(err_body)):
                        if suggested.lower() not in seen_lower:
                            seen_lower.add(suggested.lower())
                            queue.insert(idx, suggested)
                continue
            raise
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            print(
                f"EVREN API network/timeout error: path={_safe_url_path(chat_url)} "
                f"model={model_name!r} detail={exc}",
                file=sys.stderr,
            )
            attempts.append(f"{model_name}: {type(exc).__name__}")
            continue
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            print(
                f"EVREN API parse error on model={model_name!r}: {exc}",
                file=sys.stderr,
            )
            attempts.append(f"{model_name}: parse_error")
            continue

    raise EvrenCapacityUnavailableError(attempts)


def _post_github_comment(repo: str, pr_number: str, github_token: str, comment_body: str) -> None:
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


def _post_pr_comment(
    repo: str,
    pr_number: str,
    github_token: str,
    audit_result: dict,
    model_used: str,
) -> None:
    severity = str(audit_result.get("severity", "unknown")).lower()
    summary_tr = str(audit_result.get("pm_summary_tr", "")).strip()
    findings = audit_result.get("findings") or []

    badge = {"low": "🟢 LOW", "medium": "🟡 MEDIUM", "high": "🔴 HIGH"}.get(severity, f"⚪ {severity.upper()}")
    lines = [
        f"### PitGate EVREN PR Denetim Özeti — {badge} (`{model_used}`)",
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

    _post_github_comment(repo, pr_number, github_token, "\n".join(lines))


def _post_capacity_notice_comment(repo: str, pr_number: str, github_token: str, attempts: list[str]) -> None:
    lines = [
        "### PitGate EVREN PR Denetim Özeti — ⚪ GEÇİCİ KAPASİTE DOLU",
        "",
        "EVREN API geçici kapasite dolu; otomatik güvenlik/pytest kontrolleri ayrı koştu.",
    ]
    if attempts:
        lines.append("")
        lines.append(f"Denenen modeller ({len(attempts)}): `{', '.join(attempts[:10])}`")
    _post_github_comment(repo, pr_number, github_token, "\n".join(lines))


def main() -> int:
    base_url = os.environ.get("EVREN_API_BASE_URL", "").strip()
    api_key = os.environ.get("EVREN_API_KEY", "").strip()
    raw_models = os.environ.get("EVREN_MODEL_NAME", "")
    github_token = os.environ.get("GITHUB_TOKEN", "").strip()
    base_ref = os.environ.get("GITHUB_BASE_REF", "main").strip() or "main"
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_number = os.environ.get("PR_NUMBER", "").strip()

    missing = [
        name
        for name, val in (
            ("EVREN_API_BASE_URL", base_url),
            ("EVREN_API_KEY", api_key),
        )
        if not val
    ]
    if missing:
        print(f"ERROR: Missing required EVREN audit secrets: {', '.join(missing)}", file=sys.stderr)
        return 1

    candidate_models = _build_candidate_models(raw_models)
    print(f"EVREN candidate chat models ({len(candidate_models)}): {candidate_models}", file=sys.stderr)

    diff_text = _get_text_diff(base_ref)
    if not diff_text.strip():
        print("No text diff detected; skipping EVREN LLM audit.")
        return 0

    contracts_text = _read_contracts()

    try:
        audit_result, model_used = _call_evren_auditor(
            base_url,
            api_key,
            candidate_models,
            diff_text,
            contracts_text,
        )
    except EvrenCapacityUnavailableError as exc:
        print(f"WARNING: {exc}", file=sys.stderr)
        print("EVREN API geçici kapasite dolu; otomatik güvenlik/pytest kontrolleri ayrı koştu.")
        if github_token and repo and pr_number:
            try:
                _post_capacity_notice_comment(repo, pr_number, github_token, exc.attempts)
                print(f"Posted EVREN capacity notice comment to PR #{pr_number}.")
            except Exception as comment_exc:
                print(f"WARNING: Could not post capacity notice comment: {comment_exc}", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"ERROR: EVREN LLM audit failed unexpectedly: {exc}", file=sys.stderr)
        return 1

    severity = str(audit_result.get("severity", "low")).lower()
    summary_tr = str(audit_result.get("pm_summary_tr", "")).strip()
    print(f"EVREN Audit Model: {model_used}")
    print(f"EVREN Audit Severity: {severity}")
    print(f"PM Summary (TR): {summary_tr}")

    if github_token and repo and pr_number:
        try:
            _post_pr_comment(repo, pr_number, github_token, audit_result, model_used)
            print(f"Posted audit summary comment to PR #{pr_number}.")
        except Exception as exc:
            print(f"WARNING: Could not post PR comment: {exc}", file=sys.stderr)

    if severity == "high":
        print("FAIL: High-severity audit finding detected.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
