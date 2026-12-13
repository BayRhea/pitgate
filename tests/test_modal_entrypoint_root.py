"""Regression test for Modal entrypoint repo-root resolution."""

from __future__ import annotations

from pathlib import Path

from pitgate.serving.modal_app import _resolve_repo_root


def test_resolve_repo_root_modal_mount_does_not_raise_index_error() -> None:
    resolved = _resolve_repo_root(Path("/root/modal_app.py"))
    assert isinstance(resolved, Path)
    assert resolved.parts


def test_resolve_repo_root_finds_workspace_root() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert _resolve_repo_root(repo_root / "src" / "pitgate" / "serving" / "modal_app.py") == repo_root


def test_resolve_repo_root_honors_env_override(monkeypatch) -> None:
    monkeypatch.setenv("PITGATE_REPO_ROOT", "/tmp/custom-pitgate-root")
    assert _resolve_repo_root(Path("/root/modal_app.py")) == Path("/tmp/custom-pitgate-root")
