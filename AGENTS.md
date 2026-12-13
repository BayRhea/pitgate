# AGENTS.md — PitGate Workspace Rules

- **Python Environment:** Run all Python, pip, and pytest commands exclusively via `/home/ubuntu/pitgate/.venv`.
- **Zero LLM Rule:** Never import LLM SDKs (`openai`, `anthropic`, `google.genai`, etc.) or call LLM APIs under `src/` or `frontend/`.
- **Zero Pickle Rule:** Never use `pickle`, `joblib`, or `.pkl` files. Persist models as LightGBM `.txt` and metadata/calibrators as pure JSON.
- **Mandatory Point-in-Time (`as_of_time`):** Never read market data without `as_of_time`. Never use global scalers, Gaussian HMM, or future-leaking operations.
- **Multi-Symbol Isolation:** Isolate all rolling, regime, and barrier computations strictly by `symbol` sorted ascending by `event_time` (UTC microseconds).
- **LightGBM Policy:** Use `is_unbalance=False`, forbid `scale_pos_weight`, and require in-fold `callbacks=[lightgbm.early_stopping(...)]`.
- **Locked Files:** Never modify existing `tests/` files (e.g., `tests/test_leakage_canary.py`) or `specs/audit_policy.yaml` without explicit approval.
- **Context & Quota Hygiene:** Keep chat responses concise (no code dumps or long logs). Never scan `data/`, `.venv/`, or `.git/`.
- **Secrets Hygiene:** Never write tokens, API keys, or credentials to any file in the repository.
