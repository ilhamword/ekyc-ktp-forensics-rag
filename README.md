# VerifID Indonesia — Hybrid On-Premise e-KYC Verification, Biometric Forensics, Hermes Diagnostic Agent & Compliance RAG

A privacy-first, hybrid Indonesian identity verification (**e-KYC**) and regulatory compliance platform built with **FastAPI**, **PyTorch (CUDA)**, **EasyOCR**, **MediaPipe**, **ArcFace (ONNX Runtime)** / **FaceNet**, **FAISS**, **Hermes Diagnostic Agent (Ollama `hermes3:3b` + Deterministic Fallback)**, **Microsoft Entra ID RBAC**, and **MySQL/SQLite**.

All KTP document images, OCR extraction, 5-point aligned facial embeddings, 2D FFT / ELA forensics, and 3-stage active liveness checks run **100% locally** by default with zero cloud image leakage, paired with a **PII-isolated Hybrid Compliance RAG Copilot**, a **Customer-Scoped RAG Assistant**, and a **Hermes Diagnostic Agent** citing verified Indonesian banking & data-protection statutes (**POJK No. 8 Tahun 2023**, **POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019**, **POJK No. 11/POJK.03/2022**, **SEOJK No. 29/SEOJK.03/2022**, and **UU No. 27 Tahun 2022 / UU PDP**).

> Companion Open-Source Synthetic Data Quality Sandbox: [`ekyc-compliance-ssot-rag`](https://github.com/ilhamword/ekyc-compliance-ssot-rag)

---

## Hybrid System Architecture

```mermaid
flowchart LR
  subgraph Client["Client & Identity Layer"]
    UI["Web Browser UI (e-KTP Upload & PDF)"]
    CAM["WebRTC Camera (3-Stage Liveness)"]
    ENTRA["Auth & 4-Role RBAC (Microsoft Entra ID RS256 JWKS / Local HMAC)"]
  end

  subgraph Core["On-Premise AI & Forensics Core (FastAPI + PyTorch CUDA + ONNX CPU)"]
    QG["Pre-Inference Quality Gate (Blur, HSV Glare, Exposure)"]
    CV["OpenCV 4-Pt Perspective Warp (1280x808) & Pasfoto Crop"]
    LIVE["Liveness Verifier (MediaPipe 478-LM EAR/MAR + 2D FFT Moire + Anti-Clone)"]
    OCR["OCR Provider (Local EasyOCR CUDA / Azure Doc Intel Opt-In)"]
    ALIGN["MediaPipe 5-Point Affine Face Alignment (112x112 / 160x160)"]
    FACE["Swappable Face Backbone (ArcFace ONNX CPU / FaceNet VGGFace2 CUDA)"]
    FOR["NIK, Kemendagri 38/514/7,285 & JPEG ELA Forensics"]
    API["FastAPI Decision Core (APPROVED / MANUAL_REVIEW / REJECTED)"]
    HERMES["Hermes Diagnostic Agent (4-Tool Trace + Ollama hermes3:3b / Deterministic Fallback)"]
    DB[("MySQL + SQLite Failover")]
    FAISS[("FAISS Vector Store (IndexFlatIP 384-D + TF-IDF)")]
    RAG["Hybrid Compliance RAG (/api/chat/rag & PII Guardrails)"]
  end

  DOCS["POJK & UU PDP Corpus (PDF + Markdown)"]
  WH["Core Banking Webhook (HMAC-SHA256 & Masked NIK)"]
  ADM["RBAC Compliance & Reviewer Portal (/admin)"]
  LLM["LLM Synthesis (Local Ollama hermes3:3b / Azure OpenAI Zero-PII Fallback)"]

  UI -->|KTP Image| CV
  CAM -->|3 Selfie Frames| LIVE
  CV --> QG
  QG --> OCR
  CV --> ALIGN
  LIVE --> ALIGN
  ALIGN --> FACE
  OCR --> FOR
  FOR --> API
  FACE --> API
  API -->|MANUAL_REVIEW / REJECTED| HERMES
  HERMES -->|4-Tool Diagnosis| DB
  FAISS -->|Clause Citations, Zero PII| HERMES
  API -->|Persist| DB
  API -->|Async Dispatch| WH
  DOCS -->|384-D Embeddings| FAISS
  FAISS -->|Top-K Context| RAG
  DB -->|Aggregate Metrics Only| RAG
  ENTRA -->|4-Role JWT / Cookie| ADM
  RAG <-->|Query & Citations| ADM
  HERMES <-->|Trace & Review Action| ADM
  RAG -.->|Policy + Totals Only| LLM
```

![VerifID Indonesia Hybrid e-KYC Architecture](docs/images/ekyc-process-flow.png)

### Visual Walkthrough (Privacy-Sanitized Showcase)

> All documentation screenshots mask raw NIKs, obfuscate sensitive fields, and blur biometric face thumbnails for UU PDP compliance.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/01_landing_hero.png" alt="VerifID Indonesia Landing Page & Interactive e-KTP Simulation" /><br />
      <sub><b>Landing & Interactive e-KTP Scanner Simulation</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/03_login_register_nik.png" alt="Split-Screen Registration with Live Kemendagri NIK Region Lookup" /><br />
      <sub><b>Unique NIK Registration & Live Kemendagri 7,285 Lookup</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/08_user_dashboard_kyc_pass.png" alt="Verified KYC Pass Dashboard with QR Code" /><br />
      <sub><b>Customer Dashboard & Active Verified KYC Pass (QR + PDF)</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/10_verify_public_qr.png" alt="Public Zero-PII QR Verification Proof Endpoint" /><br />
      <sub><b>Public Zero-PII Verification Proof (<code>/verify/{ref_id}</code>)</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/04_admin_dashboard.png" alt="Admin Audit Console (Face Thumbnails Censored)" /><br />
      <sub><b>RBAC Audit Console & KPI Telemetry (Faces Blurred)</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/05_admin_hermes_drawer.png" alt="Hermes 3B Diagnostic Agent Inspection Drawer" /><br />
      <sub><b>Hermes 3B Diagnostic Agent Drawer (Zero PII 4-Tool Trace)</b></sub>
    </td>
  </tr>
</table>

### Complete RAG Conversation Sequences (Zero-Clip Multi-Part Captures)

#### A. Admin Compliance RAG Copilot (`FAISS 384-D` + `hermes3:3b` — Full 5-Part Trace)
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/07_admin_rag_copilot_1.png" alt="Admin RAG Part 1: Question & POJK 8/2023 Opening" /><br />
      <sub><b>Part 1:</b> Question &amp; Opening (<code>POJK No. 8/2023</code> Anti-Spoofing)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/07_admin_rag_copilot_2.png" alt="Admin RAG Part 2: Passive & Active Liveness Stages" /><br />
      <sub><b>Part 2:</b> Passive Liveness (Laplacian/YCrCb) &amp; Active 3-Stage Guide</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/07_admin_rag_copilot_3.png" alt="Admin RAG Part 3: MAR, Kemendagri & FaceNet Intro" /><br />
      <sub><b>Part 3:</b> Mouth Aspect Ratio, Kemendagri Validation &amp; Two-Factor Pillars</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/07_admin_rag_copilot_4.png" alt="Admin RAG Part 4: FaceNet Thresholds & Legal References" /><br />
      <sub><b>Part 4:</b> Biometric Thresholds (<code>L2 &lt;= 0.85</code>, <code>Cosine &gt;= 0.60</code>) &amp; Legal Clauses</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/images/07_admin_rag_copilot_5.png" width="60%" alt="Admin RAG Part 5: Active Model Label & FAISS Source Chips" /><br />
      <sub><b>Part 5:</b> Closing Statutory Citations, <code>Local Ollama (hermes3:3b RAG)</code> Badge &amp; Source Chunks</sub>
    </td>
  </tr>
</table>

#### B. Customer Self-Help RAG Assistant (Status Lookup + UU PDP — Full 4-Part Trace)
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/09_user_rag_assistant_1.png" alt="User RAG Part 1: KYC Status Query & Summary" /><br />
      <sub><b>Part 1:</b> Self-Status Query (<code>KYC-1EBE4CBE</code>, Status <code>APPROVED</code>)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/09_user_rag_assistant_2.png" alt="User RAG Part 2: Biometric Scores & UU PDP Query" /><br />
      <sub><b>Part 2:</b> Scores Recap &amp; UU No. 27/2022 (UU PDP) Question Opening</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/09_user_rag_assistant_3.png" alt="User RAG Part 3: Local FaceNet Embedding Safeguards" /><br />
      <sub><b>Part 3:</b> Local Embedding Isolation &amp; L2 Rejection Guardrail</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/09_user_rag_assistant_4.png" alt="User RAG Part 4: Closing POJK Retention & Privacy Citations" /><br />
      <sub><b>Part 4:</b> Closing Citation (<code>POJK 11/2022 Pasal 54(2)</code> &amp; <code>POJK 8/2023 Pasal 63(1)</code>)</sub>
    </td>
  </tr>
</table>

---

## Key Engineering Capabilities

| Layer | Implementation Details |
| :--- | :--- |
| **Pre-Inference Quality Gate** | Evaluates minimum resolution, blur (`Laplacian variance`), HSV KTP lamination glare (`glare_ratio`, `glare_max_blob_ratio`), and over/under-exposure, routing borderline cases to `MANUAL_REVIEW`. |
| **Computer Vision & OCR Provider** | `OpenCV` (`CLAHE`), bilateral denoising, Canny 4-point perspective warp (`1280x808`), and **`OCRProvider`** pattern: GPU-accelerated `EasyOCR` on-premise default with optional UU PDP-gated `Azure AI Document Intelligence` fallback. |
| **Active & Passive 2D FFT Liveness** | WebRTC 3-stage (`Neutral -> Blink -> Mouth Open`), `STATIC_FRAME_CLONE` MAE anti-clone, **MediaPipe 478-landmark EAR/MAR + blendshapes**, `Laplacian` + `YCrCb` skin texture, and **2D FFT local spectral spike detection** (`fft_peak_spike >= 2.85` -> `SUSPECTED_SCREEN_REPLAY`). |
| **5-Pt Alignment & Swappable Biometrics** | **MediaPipe 5-point similarity affine alignment** (`112x112` / `160x160`) feeding a swappable single-active backend (`FACE_BACKEND=arcface_onnx` via **ONNX Runtime CPU** `arcface_w600k_r50.onnx` to avoid CUDA/cuDNN conflicts & save VRAM, with automatic fallback to **FaceNet VGGFace2**). |
| **Hermes Diagnostic Agent (Hybrid)** | 4-tool investigation workflow (`inspect_signal_quality`, `inspect_identity_and_region_forensics`, `inspect_biometric_and_liveness`, `query_compliance_rag`) paired with **Hybrid Inference**: local Ollama **`hermes3:3b`** structured JSON (`OLLAMA_NUM_GPU=-1`, `OLLAMA_KEEP_ALIVE=2m`, timeout `25s`) and automatic **`deterministic_fallback`** when offline. |
| **Dual RAG Assistants (Zero PII)** | **Admin Compliance Copilot** (`/api/chat/rag`): FAISS `IndexFlatIP` `384-D` (`paraphrase-multilingual-MiniLM-L12-v2`) + TF-IDF Word/Char, Ollama query router, fail-closed `INSUFFICIENT_EVIDENCE`, and role-gated HITL/`auto_execute` tools; plus **Customer-Scoped Assistant** (`/api/customer/chat/rag`) isolated strictly to user guides & own records (`BLOCKED_SCOPE` for other users/global stats). |
| **Enterprise RBAC & Identity Gates** | **4-Role RBAC** (`applicant`, `kyc_reviewer`, `compliance_officer`, `system_admin`) via **Microsoft Entra ID** (`RS256` JWKS JWT validation) or Local HMAC session cookies, **`REQUIRE_STAFF_KYC=true`** verification gate for staff portals, unique 16-digit NIK enforcement (1 staff + 1 customer per KTP allowed; 2 customers on 1 KTP blocked with `409 ALREADY_APPROVED`), and **`LLMProvider`** chain (`Azure OpenAI` / `Gemini` / `OpenAI` / `Ollama` / `Local`, Zero PII). |
| **Full National NIK & ELA Forensics** | Mathematical 16-digit NIK decomposition (`+40` female offset), offline Kemendagri master ([kemendagri_wilayah.json](data/kemendagri_wilayah.json): **`38` Prov, `514` Kab/Kota, `7,285` Kec**) with live `/api/public/nik-region` detection, `NIK_ACCOUNT_MISMATCH` cross-check, and JPEG ELA (`std <= 12.0`). |
| **Audit Ledger, QR Pass, Webhooks & PDF** | MySQL + SQLite failover (`audit_records` with `owner_role` scoping, `ekyc_users`, `webhook_logs`), public `/verify/{ref_id}` Zero-PII QR verification proof, `HMAC-SHA256` webhooks, and QR-sealed ReportLab PDFs. |

---

## 4-Role RBAC & Dual Auth Matrix

Configured via `AUTH_PROVIDER=hybrid|local|entra_id` in [auth_service.py](auth_service.py):

| Role | Portal & Verify | Read Records, Metrics & Hermes Diagnose | Approve / Reject `MANUAL_REVIEW` | Compliance RAG, CSV Export & KB Docs | Webhook Config & Provider Admin |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`applicant`** | Yes | - | - | - | - |
| **`kyc_reviewer`** | Yes | Yes | Yes | - | - |
| **`compliance_officer`** | Yes | Yes | - | Yes | - |
| **`system_admin`** | Yes | Yes | Yes | Yes | Yes |

---

## Quantitative Benchmark Results

Measured reproducibly via [`benchmarks/evaluate_pipeline.py`](benchmarks/evaluate_pipeline.py) on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** + CPU ONNX Runtime (`dataset_type: synthetic_calibration_suite`, 10 genuine + 10 impostor synthetic pairs, 4 synthetic Indonesian KTP cards; output saved to [`benchmarks/benchmark_results.json`](benchmarks/benchmark_results.json)):

> **Methodology Note:** Because synthetic OpenCV geometric faces lack natural skin micro-textures, baseline impostor similarity (`0.5767` / `0.6848`) exceeds real-photo thresholds (`0.38` / `0.60`), yielding `FAR@cfg = 100%` on synthetic ovals despite clean separability (`EER = 0.0%`). Real-world `FAR`/`FRR` calibration should be measured on photographic face pairs; `ArcFace ONNX` demonstrates a wider genuine-impostor cosine margin (`+0.3911` vs `+0.2860`).

| Biometric Backbone | Runtime | Aligned Rate | EER | EER Threshold | Genuine Cosine (Mean) | Impostor Cosine (Mean) | Cosine Margin | Latency `p50` / `p95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arcface_onnx` (`w600k_r50`)** | ONNX CPU | `70.0%` | `0.0%` | `0.756` | `0.9677` | `0.5767` | **`+0.3911`** | `171.24 ms` / `219.88 ms` |
| **`facenet` (`InceptionResnetV1`)** | PyTorch CUDA | `70.0%` | `0.0%` | `0.776` | `0.9708` | `0.6848` | `+0.2860` | `63.87 ms` / `96.28 ms` |

- **OCR Accuracy (4 Synthetic KTP Cards, EasyOCR CUDA):** `NIK Exact Match = 100.0%`, `NIK CER = 0.0%`, `Nama CER = 4.17%`, `Combined CER = 2.08%`.
- **Per-Stage Warm Latency (`p50` / `p95`):**
  - `quality_gate_ms`: `11.28 ms` / `13.15 ms`
  - `deskew_ms`: `44.16 ms` / `59.20 ms`
  - `ocr_ms` (EasyOCR CUDA): `502.54 ms` / `817.22 ms`
  - `nik_forensics_ms`: `0.07 ms` / `0.29 ms`
  - `passive_fft_liveness_ms` (Laplacian + YCrCb + 2D FFT): `2.79 ms` / `3.47 ms`
  - `ela_ms`: `33.71 ms` / `36.22 ms`
  - `hermes_deterministic_ms` (4 tools + local FAISS RAG): `12.14 ms` / `224.64 ms`

---

## Regulatory Grounding Matrix (Verified Statutory Clauses)

| Regulation & Article | Scope | Enforcement in Code |
| :--- | :--- | :--- |
| **POJK No. 8 Tahun 2023 Pasal 21 ayat (1)–(6)** *(replacing POJK 12/POJK.01/2017 jo. 23/POJK.01/2019 Pasal 17)* | Non-face-to-face electronic KYC legality & mandatory >= 2 authentication factors (*something you are* + *something you have*) | e-KTP OCR + Kemendagri `38/514/7,285` validation paired with MediaPipe liveness & FaceNet `512-D` facial verification ([ekyc_ktp_service.py](ekyc_ktp_service.py)) |
| **POJK No. 8 Tahun 2023 Pasal 22** | Governance of third-party electronic verification tools | Local self-hosted inference eliminates third-party cloud image transfer |
| **POJK No. 8 Tahun 2023 Pasal 63 ayat (1)** | Mandatory 5-year customer & transaction record retention | Immutable audit storage across `audit_records` & downloadable audit certificates ([ekyc_database.py](ekyc_database.py)) |
| **POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) & SEOJK No. 29/SEOJK.03/2022** | IT audit trail availability & log protection | Auth-protected admin portal `/admin`, `webhook_logs`, and `HMAC-SHA256` payload signatures ([main.py](main.py)) |
| **UU No. 27 Tahun 2022 (UU PDP) Pasal 4(2)b, 8, 35, 39, 43–44** | Biometrics as Specific Personal Data, security duties, deletion & destruction | Immediate temporary upload deletion (`finally` block), middle-6 NIK masking, & zero PII transfer to cloud LLMs ([rag_knowledge_service.py](rag_knowledge_service.py)) |

---

## Repository Structure

```text
├── main.py                              # FastAPI server, RBAC/KYC gates, /api/verify, /verify/{ref_id} & RAG endpoints
├── auth_service.py                      # 4-role RBAC + Microsoft Entra ID RS256 JWKS, Local HMAC & Staff KYC gate
├── hermes_diagnostic_agent.py           # 4-tool investigative agent + Hybrid Ollama hermes3:3b / fallback
├── ekyc_ktp_service.py                  # Quality Gate, 4-pt warp, 5-pt alignment, ArcFace/FaceNet, FFT, ELA
├── dukcapil_wilayah.py                  # 16-digit NIK & 38/514/7,285 Kemendagri cross-validation engine
├── rag_knowledge_service.py             # Persistent FAISS 384-D + TF-IDF Hybrid RAG, guardrails & customer scope
├── ekyc_database.py                     # MySQL ledger + SQLite failover, unique NIK users & role-scoped KYC checks
├── pdf_certificate_service.py           # ReportLab PDF audit certificate generator with embedded QR verification
├── setup_assets.py                      # Downloads face_landmarker.task & arcface_w600k_r50.onnx + FAISS index
├── DESIGN.md                            # Architectural FinTech daylight UI & WCAG contrast specification
├── providers/
│   ├── base.py                          # Abstract BaseLLMProvider / BaseOCRProvider & registry status
│   ├── llm_providers.py                 # Azure OpenAI / Gemini / OpenAI / Local Ollama & Deterministic chain
│   └── ocr_providers.py                 # Local EasyOCR CUDA & UU PDP-gated Azure Document Intelligence
├── static/
│   ├── verifid-theme.css                # Self-hosted font faces & daylight design tokens
│   └── fonts/                           # Variable WOFF2 fonts (Schibsted Grotesk & JetBrains Mono)
├── benchmarks/
│   ├── evaluate_pipeline.py             # Reproducible FAR, FRR, EER, OCR CER & stage latency harness
│   └── benchmark_results.json           # Saved quantitative benchmark report
├── data/
│   └── kemendagri_wilayah.json          # Full 6-digit Kemendagri dataset (38 prov, 514 kab/kota, 7,285 kec)
├── knowledge_base/
│   ├── BUKU_PANDUAN_AUDIT_EKYC_DAN_REGULASI_OJK_2026.pdf
│   ├── pojk_ekyc_regulations.md
│   └── sop_fraud_handling.md
├── templates/                           # Landing, Split-Screen Register/Login, KYC Pass, /verify & /admin console
├── tests/
│   ├── test_security_and_rag.py         # FAISS RAG, casual query/router, agent tools, customer RAG & webhook HMAC
│   ├── test_stage1_quality_and_forensics.py # Quality Gate, 2D FFT Moire, MANUAL_REVIEW & telemetry
│   ├── test_stage2_hermes_agent.py      # Hermes 4-tool agent, Hybrid Ollama/fallback & review workflow
│   ├── test_stage3_rbac_entra_providers.py  # 4-role RBAC, Entra ID RS256 JWT, Azure providers, NIK lock & Staff gate
│   └── test_stage4_arcface_alignment.py # 5-pt alignment & swappable ArcFace ONNX / FaceNet fallback
└── .env.example                         # Environment configuration template (RBAC, Staff Gate, Azure, Ollama, ONNX)
```

---

## Quick Start (Local Setup)

### 1. Environment & Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# Install PyTorch CUDA first if running with NVIDIA GPU, then project dependencies:
pip install -r requirements.txt
pip install mediapipe>=1.2.3 --no-deps
```

### 2. Configure Secrets & Bootstrap Local Assets

```bash
cp .env.example .env
# Edit .env to set ADMIN_PASSWORD, ADMIN_SECRET, WEBHOOK_SECRET, and optional GEMINI_API_KEY

python setup_assets.py
```

`setup_assets.py` downloads Google's `models/face_landmarker.task`, `models/arcface_w600k_r50.onnx`, and builds the local FAISS index in `data/faiss_store/`.

*(Optional for live Hermes & RAG synthesis)*: Install [Ollama](https://ollama.com) and run `ollama pull hermes3:3b` (configured with `OLLAMA_NUM_GPU=-1`, `OLLAMA_KEEP_ALIVE=2m`, and `OLLAMA_TIMEOUT_SECONDS=25.0`). Without Ollama running, Hermes seamlessly executes in `deterministic_fallback` mode.

> **Staff KYC Gate (`REQUIRE_STAFF_KYC=true`):** When enabled in `.env`, staff roles (`kyc_reviewer`, `compliance_officer`, `system_admin`) must complete a one-time e-KYC check on `/` before `/admin` unlocks. Staff verification uses an isolated `"staff"` scope so one staff account and one personal customer account (`applicant`) can verify the same physical e-KTP while two customer accounts sharing one KTP remain blocked (`409 ALREADY_APPROVED`).

### 3. Run Server

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- Applicant Verification UI: `http://127.0.0.1:8000/`
- Admin Compliance Dashboard: `http://127.0.0.1:8000/login` -> `/admin`

---

## Core API Endpoints

| Method & Path | Required Role / Auth | Description |
| :--- | :--- | :--- |
| `POST /api/auth/register` & `GET /api/public/nik-region` | Public | Registers unique 16-digit NIK applicant accounts & resolves live Kemendagri province/regency/district |
| `POST /api/auth/login` & `GET /api/auth/me` | Public Form / Bearer or Cookie | Issues signed 4-role RBAC cookie & returns principal, permissions & `is_kyc_verified` |
| `POST /api/verify` (alias `/api/v1/verify-ktp`) | Authenticated (`verify:submit`) | Runs Quality Gate, OCR, 5-pt alignment + ArcFace/FaceNet, 2D FFT + MediaPipe liveness, ELA, NIK cross-check, Hermes diagnosis & HMAC webhook |
| `GET /api/customer/dashboard` & `/api/customer/certificate/{id}` | Authenticated (`verify:submit`) | Returns Verified KYC Pass status, QR data URI & ownership-locked PDF audit certificate |
| `GET /verify/{ref_id}` | Public | Zero-PII public verification proof page linked from KYC Pass QR codes & certificates |
| `POST /api/customer/chat/rag` | Authenticated (`verify:submit`) | Customer-scoped RAG assistant for e-KYC troubleshooting, POJK/UU PDP FAQs & own status lookup |
| `GET /api/admin/records` & `/metrics` | Staff Portal (`admin:portal` + Verified Staff Gate) | Lists masked audit records, Quality Gate, telemetry & operational metrics |
| `POST /api/admin/records/{id}/diagnose` | Staff Portal (`records:diagnose`) | Runs/refreshes Hermes Diagnostic & Investigation report |
| `POST /api/admin/records/{id}/review` | `kyc_reviewer`, `system_admin` | Submits `APPROVED` / `REJECTED` Manual Review decision & dispatches Core Banking webhook |
| `POST /api/chat/rag`, `/export-csv` & `/knowledge-base/*` | `compliance_officer`, `system_admin` | Hybrid RAG Compliance Copilot (with RBAC-gated `auto_execute`), CSV export & PDF/MD Knowledge Base |
| `GET/POST /api/admin/users` & `/{username}/access` | `system_admin` | Lists registered/system accounts & updates RBAC role or active status |
| `GET /api/admin/providers/status` | Staff Portal | Inspects active Auth, LLM, OCR, Biometric & Hermes provider configuration |
| `GET/POST /api/admin/webhook-config` | `system_admin` | Configures and pings target Core Banking webhook URL |

---

## Verification & Automated Tests

Run the full automated unit and FastAPI integration test suite (**33 tests across 5 test modules**):

```bash
python -m unittest discover -s tests -v
```

Test coverage breakdown:
- [`tests/test_security_and_rag.py`](tests/test_security_and_rag.py) *(11 tests)*: Persistent FAISS `IndexFlatIP`, casual query normalization & Ollama query router, RBAC-gated agent tools (`auto_execute` vs HITL), customer-scoped `/api/customer/chat/rag` isolation, OJK/UU PDP clause citations, Kemendagri 38/514/7,285 validation, MediaPipe EAR/MAR & `STATIC_FRAME_CLONE`, and 64-hex webhook HMAC signing.
- [`tests/test_stage1_quality_and_forensics.py`](tests/test_stage1_quality_and_forensics.py) *(6 tests)*: Pre-inference blur/glare/low-res Quality Gate, 2D FFT Moiré `SUSPECTED_SCREEN_REPLAY`, gray-zone `MANUAL_REVIEW` triaging + stage latency telemetry, DB persistence, and `/api/verify` payload verification.
- [`tests/test_stage2_hermes_agent.py`](tests/test_stage2_hermes_agent.py) *(5 tests)*: Hermes root-cause discrimination (glare vs screen replay vs ELA tampering vs biometric gray-zone), Hybrid Inference (`ollama_hermes3` structured JSON + Zero PII + `deterministic_fallback`), `/api/admin/records/{id}/diagnose`, and `/review` workflow.
- [`tests/test_stage3_rbac_entra_providers.py`](tests/test_stage3_rbac_entra_providers.py) *(9 tests)*: 4-Role RBAC matrix, Microsoft Entra ID `RS256` JWKS verification, Azure OpenAI & Azure Doc Intel UU PDP gates, user promotion, unique NIK & `/verify/{ref_id}` checks, `REQUIRE_STAFF_KYC` portal gate, and isolated staff vs customer KTP scoping.
- [`tests/test_stage4_arcface_alignment.py`](tests/test_stage4_arcface_alignment.py) *(2 tests)*: MediaPipe 5-point similarity affine alignment (`112x112`) and swappable `arcface_onnx` (ONNX Runtime CPU) + automatic `facenet` fallback.

---

## Author

**Muhamad Ilham** — Applied AI & Machine Learning Engineer ([Portfolio](https://portofolio-ilham-henna.vercel.app/) | [GitHub](https://github.com/ilhamword))
