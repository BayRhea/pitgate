# STATE.md — PitGate Build State

- **Active Branch:** `feat/task-9-base-sepolia-eas`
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
- **Task 7A & 7B (Strategy-Agnostic `audit-predictions`, TradingAgents A/B, Official MCP `server.json`, `v0.2.0` & PR #8):** DONE (merged to `main` via PR #8; PyPI `pitgate 0.2.0` live; live Modal API/MCP 5/5 smoke tests passed)
- **Task 8A & 8B (Open Agentic Web / Doorframe Manifests, `.well-known/`, `runtime/`, `bridge/`, Optional Client-Side BYO-LLM Panel, `verify_oaw_manifest.py`, `OAW_COMPLIANCE.md` & PR #9):** DONE (merged to `main` via PR #9 `0c2e4f9`; Modal 6/6 OAW discovery & GitHub Pages 3/3 `.well-known/` live verified)
- **Task 9A (Base Sepolia `$0` EAS Schema/ABI Encoder, EIP-712 Off-Chain v2 Draft, Cold-Start Verifier, `prepare_eas_attestation.py` & Tests):** DONE (local commit on `feat/task-9-base-sepolia-eas`; 64/64 pytest passed in 44.68s, 0 LLM/pickle AST guard violations; awaiting browser MetaMask signing for Task 9B)
  - **Live Modal API / MCP:** `https://yildirimburak706--pitgate-serving-modal-asgi-app.us-east.modal.run` (`max_containers=2`, `scaledown_window=60`)
  - **GitHub Pages Dashboard:** `https://bayrhea.github.io/pitgate/`
  - **PyPI Package:** `https://pypi.org/project/pitgate/`
