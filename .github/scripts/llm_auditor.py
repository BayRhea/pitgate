"""CI-only PR diff auditor using EVREN OpenAI-compatible Chat Completions API.

This script runs exclusively inside GitHub Actions PR workflows (never in live `src/` or `frontend/`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

MAX_DIFF_CHARS = 60_000
MAX_CONTRACTS_CHARS = 20_000
REQUEST_TIMEOUT_SECONDS = 90

SYSTEM_PROMPT = """You are an adversarial security and quantitative-integrity auditor for the PitGate repository.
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
    diff = subprocess.check_output(cmd, text=True, errors="replace")
    if len(diff) > MAX_DIFF_CHARS:
        diff = (
            diff[:MAX_DIFF_CHARS]
            + f"\n\n... [DIFF TRUNCATED AT {MAX_DIFF_CHARS} CHARS FOR AUDIT SAFETY] ...\n"
        )
    return diff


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


def _call_evren_auditor(base_url: str, api_key: str, model_name: str, diff_text: str, contracts_text: str) -> dict:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    user_content = (
        "### specs/contracts.py\n"
        f"```python\n{contracts_text}\n```\n\n"
        "### PR git diff (binary/parquet excluded)\n"
        f"```diff\n{diff_text}\n```"
    )
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "pitgate-ci-auditor/0.1",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))

    parsed_json_str = _strip_json_fences(str(content))
    result = json.loads(parsed_json_str)
    if not isinstance(result, dict):
        raise ValueError("Auditor response JSON must be an object")
    return result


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
            "User-Agent": "pitgate-ci-auditor/0.1",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status not in (200, 201):
            raise RuntimeError(f"Failed to post PR comment: HTTP {resp.status}")


def main() -> int:
    base_url = os.environ.get("EVREN_API_BASE_URL", "").strip()
    api_key = os.environ.get("EVREN_API_KEY", "").strip()
    model_name = os.environ.get("EVREN_MODEL_NAME", "").strip()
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
    except (urllib.error.URLError, json.JSONDecodeError, KeyError, ValueError) as exc:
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
