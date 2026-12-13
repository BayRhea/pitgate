# STATE.md — PitGate Build State

- **Active Branch:** `feat/task-7-audit-predictions-and-ab`
- **Task 1 (Foundation & PIT Store):** DONE (merged to `main`)
- **Task 2A (Core Features, Regime, Labeling & Sandbox Generators):** DONE (merged to `main`)
- **Task 2B (Overfitting Firewall: CPCV, Calibrator, Metrics, Gate + Tests):** DONE (merged to `main`)
- **Task 3A (Explainable Pre-LLM Funnel, C++ SHAP, Bounded What-If, Demo Artifact Builder):** DONE (merged to `main`)
- **Task 3B (Modal REST/MCP Serving, Benchmarks, Funnel Tests):** DONE (merged to `main`)
- **Task 4A (Zero-LLM Frontend Dashboard SPA):** DONE (merged to `main`)
- **Task 4B (Flagship README, Frontend Build CI, PR #4):** DONE (merged to `main`)
- **Task 5A (Modal Production Guards + WebCrypto SHA-256 Verifier):** DONE (merged to `main` via PR #5)
- **Task 5B (GitHub Pages + PyPI OIDC + Wheel Fix + PR #5):** DONE (merged to `main` via PR #5)
- **Hotfix (Modal Runtime Root + Live API URL + Light-Theme Contrast):** DONE (4/4 live Modal smoke tests passed)
- **Task 6A & 6B (Real-Market 4H Hyperliquid Audit, Rate-Limit Backoff, `REAL_MARKET_AUDIT.md` & PR #7):** DONE (merged to `main` via PR #7)
- **Task 7A (Strategy-Agnostic `pitgate audit-predictions` CLI, `POST /v1/audit-predictions`, Purged CSCV PBO & Average Uniqueness):** DONE (local commit on `feat/task-7-audit-predictions-and-ab`; 50/50 pytest passed in 23.8s, 0 LLM/pickle violations)
  - **Live Modal API / MCP:** `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run` (`max_containers=2`, `scaledown_window=60`)
  - **GitHub Pages Dashboard:** `https://bayrhea.github.io/pitgate/`
  - **PyPI Package:** `https://pypi.org/project/pitgate/`
