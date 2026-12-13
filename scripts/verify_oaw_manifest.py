#!/usr/bin/env python3
"""Deterministic Open Agentic Web (OAW) / Doorframe manifest & runtime verifier."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TOOLS = [
    "pitgate_get_certificate",
    "pitgate_scan",
    "pitgate_what_if",
    "pitgate_get_schema",
]

FORBIDDEN_IMPORTS = {
    "openai",
    "anthropic",
    "google.genai",
    "google.generativeai",
    "litellm",
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_openai",
    "langchain_anthropic",
    "llama_index",
    "cohere",
    "mistralai",
    "groq",
    "together",
    "replicate",
    "vertexai",
    "vllm",
    "ollama",
    "transformers",
    "dspy",
    "pydantic_ai",
    "crewai",
    "autogen",
    "pickle",
    "joblib",
}


def _load_json(rel_path: str, errors: list[str]) -> dict[str, Any] | None:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        errors.append(f"MISSING_FILE: {rel_path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"INVALID_JSON: {rel_path} ({exc})")
        return None
    if not isinstance(data, dict):
        errors.append(f"INVALID_JSON_OBJECT: {rel_path} must be a JSON object")
        return None
    return data


def _scan_py_imports(rel_dir: str, errors: list[str]) -> int:
    directory = REPO_ROOT / rel_dir
    if not directory.is_dir():
        errors.append(f"MISSING_DIR: {rel_dir}")
        return 0
    py_files = sorted(directory.rglob("*.py"))
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden(alias.name):
                        errors.append(
                            f"FORBIDDEN_IMPORT: {py_file.relative_to(REPO_ROOT)}:{node.lineno} ({alias.name})"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_forbidden(mod):
                    errors.append(
                        f"FORBIDDEN_IMPORT: {py_file.relative_to(REPO_ROOT)}:{node.lineno} ({mod})"
                    )
    return len(py_files)


def _is_forbidden(module_name: str) -> bool:
    return any(
        module_name == banned or module_name.startswith(f"{banned}.")
        for banned in FORBIDDEN_IMPORTS
    )


def main() -> int:
    errors: list[str] = []
    checks_passed: list[str] = []

    # 1. Load required JSON manifests
    network = _load_json("pitgate.network.json", errors)
    root_manifest = _load_json("agent-manifest.json", errors)
    root_mcp = _load_json("agent-mcp.json", errors)
    server_json = _load_json("server.json", errors)

    wk_manifest = _load_json(".well-known/agent-manifest.json", errors)
    wk_card = _load_json(".well-known/agent-card.json", errors)
    wk_mcp = _load_json(".well-known/mcp.json", errors)

    pages_manifest = _load_json("frontend/public/.well-known/agent-manifest.json", errors)
    pages_card = _load_json("frontend/public/.well-known/agent-card.json", errors)
    pages_mcp = _load_json("frontend/public/.well-known/mcp.json", errors)

    if not (REPO_ROOT / "frontend/public/.nojekyll").is_file():
        errors.append("MISSING_FILE: frontend/public/.nojekyll")
    else:
        checks_passed.append("frontend/public/.nojekyll present")

    # 2. Parity checks between root, .well-known/, and frontend/public/.well-known/
    parity_pairs = [
        ("agent-manifest.json", root_manifest, ".well-known/agent-manifest.json", wk_manifest),
        ("agent-mcp.json", root_mcp, ".well-known/mcp.json", wk_mcp),
        (".well-known/agent-manifest.json", wk_manifest, "frontend/public/.well-known/agent-manifest.json", pages_manifest),
        (".well-known/agent-card.json", wk_card, "frontend/public/.well-known/agent-card.json", pages_card),
        (".well-known/mcp.json", wk_mcp, "frontend/public/.well-known/mcp.json", pages_mcp),
    ]
    for left_name, left_obj, right_name, right_obj in parity_pairs:
        if left_obj is not None and right_obj is not None:
            if left_obj != right_obj:
                errors.append(f"PARITY_MISMATCH: {left_name} != {right_name}")
    if not any(e.startswith("PARITY_MISMATCH") for e in errors):
        checks_passed.append("5/5 manifest parity checks match")

    # 3. Cross-manifest metadata, cost, endpoint, and tool checks
    if all(x is not None for x in (network, root_manifest, root_mcp, server_json, wk_card)):
        assert network is not None
        assert root_manifest is not None
        assert root_mcp is not None
        assert server_json is not None
        assert wk_card is not None

        versions = {
            "pitgate.network.json": network.get("version"),
            "agent-manifest.json": root_manifest.get("version"),
            "agent-mcp.json": root_mcp.get("version"),
            "server.json": server_json.get("version"),
            ".well-known/agent-card.json": wk_card.get("version"),
        }
        unique_versions = set(versions.values())
        if len(unique_versions) != 1 or None in unique_versions:
            errors.append(f"VERSION_MISMATCH: {versions}")
        else:
            checks_passed.append(f"version aligned ({next(iter(unique_versions))})")

        mcp_urls = {
            "pitgate.network.json": network.get("endpoints", {}).get("mcp_url"),
            "agent-manifest.json": root_manifest.get("mcp_url"),
            "agent-mcp.json": root_mcp.get("transport", {}).get("url"),
            "server.json": (server_json.get("remotes") or [{}])[0].get("url"),
        }
        if len(set(mcp_urls.values())) != 1 or None in mcp_urls.values():
            errors.append(f"MCP_URL_MISMATCH: {mcp_urls}")
        else:
            checks_passed.append("MCP endpoint URL aligned across all manifests")

        cost_checks = {
            "pitgate.network.json": network.get("runtime", {}).get("server_llm_cost_usd"),
            "agent-manifest.json": root_manifest.get("pricing", {}).get("server_llm_cost_usd"),
            "agent-mcp.json": root_mcp.get("authentication", {}).get("server_llm_cost_usd"),
        }
        if any(val != 0.0 for val in cost_checks.values()):
            errors.append(f"NON_ZERO_SERVER_LLM_COST: {cost_checks}")
        else:
            checks_passed.append("server_llm_cost_usd == 0.0 verified")

        manifest_tools = [
            t.get("name")
            for t in root_manifest.get("interfaces", {}).get("mcp", {}).get("tools", [])
            if isinstance(t, dict)
        ]
        mcp_tools = [
            t.get("name")
            for t in root_mcp.get("tools", [])
            if isinstance(t, dict) and t.get("readOnlyHint") is True
        ]
        if manifest_tools != EXPECTED_TOOLS or mcp_tools != EXPECTED_TOOLS:
            errors.append(
                f"MCP_TOOLS_MISMATCH: manifest={manifest_tools}, mcp_readonly={mcp_tools}"
            )
        else:
            checks_passed.append("4/4 read-only MCP tools verified")

    # 4. Runtime & Bridge module presence, zero-LLM/zero-pickle AST check, and import check
    runtime_files = _scan_py_imports("runtime", errors)
    bridge_files = _scan_py_imports("bridge", errors)
    if runtime_files > 0 and bridge_files > 0:
        checks_passed.append(
            f"runtime/ ({runtime_files} py) & bridge/ ({bridge_files} py) AST-clean"
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    for mod_name, attr_name in (
        ("runtime.agent_runtime", "PitGateAgentRuntime"),
        ("bridge.oaw_bridge", "PitGateOAWBridge"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            if not hasattr(mod, attr_name):
                errors.append(f"MISSING_SYMBOL: {mod_name}.{attr_name}")
        except Exception as exc:
            errors.append(f"IMPORT_ERROR: {mod_name} ({exc})")

    if not any(e.startswith(("MISSING_SYMBOL", "IMPORT_ERROR")) for e in errors):
        checks_passed.append("PitGateAgentRuntime & PitGateOAWBridge importable")

    if errors:
        print("OAW MANIFEST VERIFICATION: FAILED")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("OAW MANIFEST VERIFICATION: PASSED")
    for item in checks_passed:
        print(f"  [OK] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
