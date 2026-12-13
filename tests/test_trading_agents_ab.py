"""Tests for the deterministic TradingAgents A/B benchmark and Official MCP server.json."""

from __future__ import annotations

import json
from pathlib import Path

import pitgate
from benchmarks import trading_agents_ab as ab

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_JSON_PATH = REPO_ROOT / "server.json"


def test_trading_agents_ab_cold_start_and_zero_calls_on_rejected(monkeypatch, tmp_path: Path) -> None:
    """A/B benchmark must run deterministically in cold-start CI without artifacts/
    and Config C must emit 0 downstream calls on every REJECTED scenario."""
    # Force cold-start fallback (simulates GitHub Actions where artifacts/ is absent)
    monkeypatch.setattr(
        ab,
        "REAL_MARKET_AUDIT_SUMMARY_PATH",
        tmp_path / "nonexistent_audit_summary.json",
    )

    res1 = ab.run_ab_benchmark(n_scans=12, threshold=0.65, write_markdown=False)
    res2 = ab.run_ab_benchmark(n_scans=12, threshold=0.65, write_markdown=False)

    assert res1["real_market_provenance"] == "real_market_audit_md_reference"
    assert res1["real_market_exp4"]["status"] == "REJECTED"

    all_rows = res1["synthetic_and_external_rows"] + res1["real_market_rows"]
    all_rows_2 = res2["synthetic_and_external_rows"] + res2["real_market_rows"]

    # Deterministic candidate forwarding and call counts across runs
    for r1, r2 in zip(all_rows, all_rows_2, strict=True):
        assert r1["scenario"] == r2["scenario"]
        assert r1["config"] == r2["config"]
        assert r1["firewall_status"] == r2["firewall_status"]
        assert r1["candidates_evaluated"] == r2["candidates_evaluated"]
        assert r1["candidates_forwarded"] == r2["candidates_forwarded"]
        assert r1["downstream_llm_calls"] == r2["downstream_llm_calls"]
        assert r1["pitgate_runtime_llm_cost_usd"] == 0.0

    # Every REJECTED scenario must have 0 downstream LLM calls under Config C
    rejected_config_c = [
        r
        for r in all_rows
        if r["firewall_status"] == "REJECTED" and r["config"].startswith("Config C")
    ]
    assert len(rejected_config_c) == 4
    for row in rejected_config_c:
        assert row["candidates_forwarded"] == 0
        assert row["downstream_llm_calls"] == 0
        assert row["call_reduction_vs_a_pct"] == 100.0
        assert row["modeled_budget_cost_usd"] == 0.0
        assert row["modeled_frontier_cost_usd"] == 0.0
        assert row["blocked_unverified_strategy"] is True

    # APPROVED synthetic sandbox must filter candidates and reduce downstream calls
    sandbox_c = next(
        r
        for r in res1["synthetic_and_external_rows"]
        if r["scenario"] == "planted_edge_sandbox" and r["config"].startswith("Config C")
    )
    assert sandbox_c["firewall_status"] == "APPROVED"
    assert 0 < sandbox_c["candidates_forwarded"] < sandbox_c["candidates_evaluated"]
    assert sandbox_c["call_reduction_vs_a_pct"] > 0.0


def test_server_json_manifest_valid_and_version_synced() -> None:
    """Official MCP Registry server.json must be valid JSON, version-synced to 0.2.0,
    and contain valid HTTPS repository and streamable-http MCP URLs."""
    assert SERVER_JSON_PATH.exists(), "server.json missing at repository root"
    manifest = json.loads(SERVER_JSON_PATH.read_text(encoding="utf-8"))

    assert manifest["name"] == "io.github.BayRhea/pitgate"
    assert manifest["version"] == "0.2.0"
    assert pitgate.__version__ == "0.2.0"

    repo = manifest["repository"]
    assert repo["source"] == "github"
    assert repo["url"] == "https://github.com/BayRhea/pitgate"

    remotes = manifest["remotes"]
    assert isinstance(remotes, list) and len(remotes) >= 1
    assert remotes[0]["type"] == "streamable-http"
    assert remotes[0]["url"] == (
        "https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run/mcp"
    )

    packages = manifest["packages"]
    assert isinstance(packages, list) and len(packages) >= 1
    pypi_pkg = next(p for p in packages if p["registryType"] == "pypi")
    assert pypi_pkg["identifier"] == "pitgate"
    assert pypi_pkg["version"] == "0.2.0"
    assert pypi_pkg["transport"]["type"] == "streamable-http"
    assert pypi_pkg["transport"]["url"].startswith("https://")
