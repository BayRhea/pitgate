# SPEC.md — PitGate (v0.1 Lean)

## 1. Ürün Tanımı
PitGate, otonom AI ajanları ve quant geliştiriciler için strateji-bağımsız, MIT lisanslı 2 parçalı açık kaynak altyapıdır:
1. **Overfitting Firewall:** Kod seviyesinde zorunlu `as_of_time` kilidi, Purged/Embargo CPCV, Walk-Forward ve kilitli Holdout ile veri sızıntılı veya aşırı öğrenmiş modelleri otomatik `REJECTED` eder; yalnızca geçenlere SHA-256 imzalı (EAS-uyumlu) `audit_certificate.json` üretir.
2. **Explainable Pre-LLM Funnel:** Yalnızca `APPROVED` modelleri yükler; varlıkları tarayıp 0-1 kalibre uyum skoru verir, düşük skorluları eleyerek LLM token maliyetini düşürür, C++ Küme SHAP ile skoru açıklar ve `[p05, p95]` kısıtlı What-If kırılganlık eşiklerini raporlar.

## 2. Kesin Sınırlar ve Yasaklar (v0.1)
- **Kapsam Dışı (YAZMA):** 7/24 WebSocket dinleyici, canlı emir/broker bağlantısı, başsız Kaggle CI otomasyonu, Gaussian HMM, canlı PSI/ADWIN drift devre kesici, `.pkl` (pickle) serileştirme.
- **Sıfır LLM Kuralı:** `src/` ve `frontend/` altında hiçbir LLM SDK importu (`openai`, `anthropic`, `google.genai` vb.) veya LLM API çağrısı bulunamaz ($0 canlı maliyet).
- **Veri Sızıntısı Yasakları:** `as_of_time` olmadan veri okunamaz. Küresel scaler yasaktır. LightGBM 4.7+ API kullanılır: `is_unbalance=False`, `scale_pos_weight` yasak, kat-içi `callbacks=[lightgbm.early_stopping(...)]` zorunludur.
- **Mimari Bağımsız Paket:** Model ağırlıkları LightGBM `.txt`, kalibrasyon ve şema saf JSON olarak saklanır (pickle yok).
- **Sıfır Sürtünmeli Çalışma:** Repo içinde harici API anahtarı gerektirmeyen `data/sample_dataset.parquet` + tak-çıkar `DataAdapter` arayüzü (varsayılan açık DeFi adaptörü: `HyperliquidAdapter` — public perp OHLCV/funding) bulunur.
- **İki Modlu Kanıt:** (a) Sızıntılı veya saf gürültü verisinde Firewall %100 `REJECTED` verir; (b) kontrollü `planted-edge` sandbox verisinde `APPROVED` üreterek Funnel, SHAP, What-If ve MCP akışını uçtan uca kanıtlar.

## 3. Klasör Yapısı (Yalın)
- `pyproject.toml` — `pip install -e .` ile kurulabilir Python 3.11+ paketi (`pitgate`)
- `specs/contracts.py` — Pydantic v2 şemaları (`BarRecord`, `AuditCertificate`, `ScanRequest`, `ScanResponse`, `WhatIfRequest`)
- `specs/audit_policy.yaml` — Kilitli Firewall eşikleri
- `src/pitgate/pit_store/adapters.py` — `BaseDataAdapter`, `ParquetSampleAdapter`, `HyperliquidAdapter` (public API, key yok)
- `src/pitgate/pit_store/store.py` — Zorunlu `as_of_time` filtreli DuckDB/Parquet okuyucu (UTC mikrosaniye normalize)
- `src/pitgate/core/features.py` — Tek paylaşımlı 20-25 nedensel özellik (`float32`), 4 ekonomik küme, deterministik 3-durumlu rejim, `feature_schema_sha256`
- `src/pitgate/core/labeling.py` — Triple-Barrier (kötümser bar-içi SL + 15 bps maliyet + Average Uniqueness `sample_weight`) + Red-Team ve `planted-edge` sandbox üreteçleri
- `src/pitgate/firewall/` — `cpcv.py` (Purged/Embargo N=10, k=2 + Walk-Forward + Holdout), `calibrator.py` (JSON-serileştirilebilir Beta/Platt + belirsizlik kapısı), `metrics.py` (PBO, DSR, BSS, ECE, Spiegelhalter Z), `gate.py` (`APPROVED/REJECTED` + SHA-256 sertifika)
- `src/pitgate/funnel/predictor.py` — Onaylı `.txt` + JSON yükleyici, 0-1 skor + eleme, C++ `pred_contrib=True` Küme SHAP, `[p05, p95]` kısıtlı What-If motoru
- `src/pitgate/serving/modal_app.py` — Modal Starter FastAPI (`POST /v1/scan`, `POST /v1/what-if`, `GET /v1/certificate`) + Stateless Streamable HTTP MCP (`mcp>=2.3,<2.4`, kök `app.mount("/", mcp_app)`, lifespan, 4 salt-okunur araç)
- `benchmarks/run_all.py` — Tek komutla (1) Sızıntı Yakalama (%100 REJECTED) ve (2) Pre-LLM Funnel Token/Gecikme Tasarrufu raporu (`BENCHMARK.md`) üretir
- `frontend/` — Google AI Studio Build ile üretilmiş sıfır-LLM statik React SPA ("Load Sample Dataset", Firewall rozeti, Eleme Tablosu, SHAP grafiği, interaktif What-If kaydırıcısı)
- `tests/` — 4 adversarial pytest: `test_leakage_canary.py`, `test_firewall_redteam.py`, `test_cpcv_integrity.py`, `test_xai_and_zero_llm.py`
- `.github/` — `ci_adversarial_tests.yml` (test-tamper-guard dahil) + `scripts/llm_auditor.py` (EVREN `glm-5.3` PR diff denetçisi)

## 4. 4 Görevli İnşa Sırası (Her Görev Ayrı Branch + PR)
- **Görev 1:** `pyproject.toml` + `specs/` + `.github/` (CI + test kilidi + EVREN `glm-5.3` denetçi) + `src/pitgate/pit_store/` + `data/sample_dataset.parquet` + `tests/test_leakage_canary.py`
- **Görev 2:** `src/pitgate/core/` + `src/pitgate/firewall/` + `tests/test_cpcv_integrity.py` + `tests/test_firewall_redteam.py`
- **Görev 3:** `src/pitgate/funnel/predictor.py` + `src/pitgate/serving/modal_app.py` (REST + MCP) + `benchmarks/run_all.py` + `tests/test_xai_and_zero_llm.py`
- **Görev 4:** `frontend/` (Google AI Studio Build) + İngilizce `README.md` (60 sn Quickstart + Mermaid diyagram) + 2 dakikalık demo videosu + Devpost / DoraHacks başvuruları
