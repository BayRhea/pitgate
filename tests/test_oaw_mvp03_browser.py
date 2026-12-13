"""Offline verification tests for PitGate Open Agentic Web MVP Profile 0.3 browser bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = REPO_ROOT / "frontend" / "public"
EXPECTED_MODAL_ORIGIN = (
    "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run"
)
EXPECTED_MCP_URL = f"{EXPECTED_MODAL_ORIGIN}/mcp"

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{24,}"),
)

FORBIDDEN_JS_PACKAGES = (
    "openai",
    "@anthropic-ai/sdk",
    "@google/genai",
    "@google/generative-ai",
    "langchain",
    "@langchain/",
    "llamaindex",
    "cohere-ai",
    "@mistralai/",
    "groq-sdk",
    "ollama",
    "replicate",
    "@ai-sdk/",
)

JS_IMPORT_RE = re.compile(
    r"""(?:import\s+(?:[^'"]+?\s+from\s+)?|require\s*\(\s*|import\s*\(\s*)['"]([^'"]+)['"]"""
)


def _strip_hocon_comments(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def test_required_mvp03_files_and_runtime_exist() -> None:
    required_files = [
        PUBLIC_DIR / "agent-manifest.json",
        PUBLIC_DIR / "pitgate.hocon",
        PUBLIC_DIR / "pitgate.network.json",
        PUBLIC_DIR / "links.json",
        PUBLIC_DIR / "agent-mcp.json",
        PUBLIC_DIR / "site-actions.js",
        PUBLIC_DIR / "bridge" / "action-bridge.html",
        PUBLIC_DIR / "bridge" / "agent-manifest.json",
        PUBLIC_DIR / "bridge" / "bridge-actions.js",
        PUBLIC_DIR / ".well-known" / "nsdeploy.json",
        PUBLIC_DIR / ".well-known" / "nsdeploy-agent.json",
        PUBLIC_DIR / ".well-known" / "agent-manifest.json",
        PUBLIC_DIR / ".well-known" / "agent-card.json",
        PUBLIC_DIR / ".well-known" / "mcp.json",
        PUBLIC_DIR / ".nojekyll",
        PUBLIC_DIR / "runtime" / "kernel.js",
        PUBLIC_DIR / "runtime" / "hocon.js",
        PUBLIC_DIR / "runtime" / "engine.js",
        PUBLIC_DIR / "runtime" / "runner.js",
        PUBLIC_DIR / "runtime" / "ui.js",
        PUBLIC_DIR / "runtime" / "cruse.js",
        PUBLIC_DIR / "runtime" / "action-bridge.js",
        PUBLIC_DIR / "runtime" / "action-transport.js",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required OAW MVP 0.3 file: {path}"

    assert not (PUBLIC_DIR / "runtime" / "langchain-runner.mjs").exists()


def test_agent_manifest_and_discovery_parity() -> None:
    manifest = json.loads((PUBLIC_DIR / "agent-manifest.json").read_text(encoding="utf-8"))
    assert manifest["deployment"]["mode"] == "static"
    assert manifest["llm_router"]["byok_router"]
    assert manifest["peer_policy"]["mode"] == "closed"
    assert EXPECTED_MODAL_ORIGIN in manifest["allowed_peers"]

    nets = manifest["networks"]
    assert len(nets) == 1
    entry = nets[0]
    assert entry["name"] == "pitgate"
    assert entry["front_man"] == "pitgate_front_man"
    assert entry["hocon"] == "./pitgate.network.json"
    assert len(entry["sample_queries"]) >= 4

    actions = manifest["actions"]
    assert actions["version"] == 1
    assert actions["module"] == "./site-actions.js"
    assert actions["bridge"] == "./bridge/action-bridge.html"
    assert set(actions["agentTools"]) == {
        "get_audit_certificate",
        "verify_certificate_sha256",
        "run_funnel_scan",
        "run_what_if_scenario",
    }

    expected_agent_mcp = json.dumps(manifest["agent_mcp"], indent=2, ensure_ascii=False) + "\n"
    expected_linking = json.dumps(manifest["linking"], indent=2, ensure_ascii=False) + "\n"

    assert (PUBLIC_DIR / "agent-mcp.json").read_text(encoding="utf-8") == expected_agent_mcp
    assert (
        PUBLIC_DIR / ".well-known" / "nsdeploy-agent.json"
    ).read_text(encoding="utf-8") == expected_agent_mcp
    assert (
        PUBLIC_DIR / ".well-known" / "nsdeploy.json"
    ).read_text(encoding="utf-8") == expected_linking
    assert manifest["agent_mcp"]["url"] == EXPECTED_MCP_URL
    assert len(manifest["agent_mcp"]["tools"]) == 4


def test_network_hocon_two_agent_delegation_and_links() -> None:
    hocon_text = (PUBLIC_DIR / "pitgate.hocon").read_text(encoding="utf-8")
    net_text = (PUBLIC_DIR / "pitgate.network.json").read_text(encoding="utf-8")

    assert "${" not in net_text
    assert not re.search(r'(^|\n)\s*include\s+"', net_text)
    assert "TODO" not in hocon_text
    assert "demo_mode" not in net_text

    hocon_obj = json.loads(_strip_hocon_comments(hocon_text))
    net_obj = json.loads(net_text)
    assert hocon_obj == net_obj
    assert net_text == json.dumps(net_obj, indent=2, ensure_ascii=False) + "\n"

    manifest = json.loads((PUBLIC_DIR / "agent-manifest.json").read_text(encoding="utf-8"))
    assert net_obj["metadata"]["sample_queries"] == manifest["networks"][0]["sample_queries"]
    assert net_obj["llm_config"]["model_name"] != "mock-1"

    tools = net_obj["tools"]
    by_name = {t["name"]: t for t in tools}
    assert len(by_name) == len(tools)
    assert "pitgate_front_man" in by_name
    assert "audit_specialist" in by_name
    assert "what_if_analyst" in by_name

    # Internal delegation (>= 2 agents)
    front_tools = by_name["pitgate_front_man"]["tools"]
    assert "audit_specialist" in front_tools
    assert "what_if_analyst" in front_tools
    assert EXPECTED_MCP_URL in by_name["audit_specialist"]["tools"]

    # Every agent and toolbox entry has description + JSON Schema parameters
    for item in tools:
        fn = item.get("function", {})
        assert fn.get("description"), f"Missing function.description on {item['name']}"
        params = fn.get("parameters", {})
        assert params.get("type") == "object", f"Missing object schema on {item['name']}"

    # Toolbox agents cover every declared action
    for action_name in manifest["actions"]["agentTools"]:
        tb_name = f"website_{action_name}"
        assert tb_name in by_name
        assert by_name[tb_name].get("toolbox") == tb_name

    # links.json schema
    links = json.loads((PUBLIC_DIR / "links.json").read_text(encoding="utf-8"))
    assert links == {"version": 1, "networks": {"pitgate": {}}}


def test_site_actions_bridge_and_zero_secrets_zero_llm() -> None:
    site_actions = (PUBLIC_DIR / "site-actions.js").read_text(encoding="utf-8")
    bridge_actions = (PUBLIC_DIR / "bridge" / "bridge-actions.js").read_text(encoding="utf-8")
    bridge_html = (PUBLIC_DIR / "bridge" / "action-bridge.html").read_text(encoding="utf-8")
    bridge_manifest = json.loads(
        (PUBLIC_DIR / "bridge" / "agent-manifest.json").read_text(encoding="utf-8")
    )

    assert "export const registerActions" in site_actions
    assert "window.__PITGATE_BRIDGE__" in site_actions
    for action_name in (
        "get_audit_certificate",
        "verify_certificate_sha256",
        "run_funnel_scan",
        "run_what_if_scenario",
    ):
        assert f'name: "{action_name}"' in site_actions

    assert "export const registerActions" in bridge_actions
    assert 'availability: "bridge"' in bridge_actions
    assert "../runtime/action-bridge.js" in bridge_html
    assert bridge_manifest == {
        "networks": [{"name": "pitgate"}],
        "actions": {"version": 1, "module": "./bridge-actions.js"},
    }

    # Zero secrets across all published files
    for path in sorted(PUBLIC_DIR.rglob("*")):
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                assert not pat.search(content), f"Secret-like pattern in {path}"

    # Zero forbidden JS/TS LLM SDK imports across entire frontend/
    frontend_root = REPO_ROOT / "frontend"
    for ext in ("*.ts", "*.tsx", "*.js", "*.jsx", "*.mjs", "*.cjs"):
        for js_file in sorted(frontend_root.rglob(ext)):
            content = js_file.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(content.splitlines(), start=1):
                for match in JS_IMPORT_RE.finditer(line):
                    pkg = match.group(1)
                    for forbidden in FORBIDDEN_JS_PACKAGES:
                        if forbidden.endswith("/"):
                            assert not pkg.startswith(forbidden), f"{js_file}:{lineno} imports {pkg}"
                        else:
                            assert pkg != forbidden and not pkg.startswith(
                                forbidden + "/"
                            ), f"{js_file}:{lineno} imports {pkg}"


def test_byo_llm_panel_allows_rejected_explanation_and_blocks_signals() -> None:
    panel_src = (
        REPO_ROOT / "frontend" / "src" / "components" / "ByoLlmPanel.tsx"
    ).read_text(encoding="utf-8")

    # Allows explaining REJECTED certificates instead of hard-locking the button
    assert "disabled={!isApproved || isSending}" not in panel_src
    assert "rejected_audit_explainer_fail_closed_no_signals" in panel_src
    assert "trade_execution_allowed: isApproved" in panel_src
    assert "Server LLM Cost: $0.00" in panel_src
    # Key custody remains memory-only (no storage API calls)
    assert "localStorage.setItem" not in panel_src
    assert "sessionStorage.setItem" not in panel_src
