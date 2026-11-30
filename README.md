# On-Premise e-KYC KTP Verification, Biometric Forensics & Compliance RAG

An on-premise Indonesian identity verification (**e-KYC**) and regulatory compliance platform built with **FastAPI**, **PyTorch (CUDA)**, **EasyOCR**, **MediaPipe**, **FaceNet**, **FAISS**, and **MySQL/SQLite**.

All KTP document images, OCR extraction, 512-D facial embeddings, and 3-stage active liveness checks run **100% locally** with zero cloud image leakage, paired with a **PII-isolated Hybrid Compliance RAG Copilot** citing verified Indonesian banking & data-protection statutes (**POJK No. 8 Tahun 2023**, **POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019**, **POJK No. 11/POJK.03/2022**, **SEOJK No. 29/SEOJK.03/2022**, and **UU No. 27 Tahun 2022 / UU PDP**).

> Companion Open-Source Synthetic Data Quality Sandbox: [`ekyc-compliance-ssot-rag`](https://github.com/ilhamword/ekyc-compliance-ssot-rag)

---

## System Architecture

```mermaid
flowchart LR
  subgraph Client["Client Layer"]
    UI["Web Browser UI (e-KTP Upload & PDF)"]
    CAM["WebRTC Camera (3-Stage Liveness)"]
  end

  subgraph Core["On-Premise Processing Core (FastAPI + PyTorch CUDA)"]
    CV["OpenCV Pre-Processing (CLAHE, 4-Pt Warp, Pasfoto Crop)"]
    LIVE["Active Liveness Verifier (MediaPipe 478-LM EAR/MAR + Anti-Clone)"]
    OCR["EasyOCR CUDA Engine (CRAFT + CRNN BiLSTM)"]
    FN["FaceNet 512-D Matcher (InceptionResnetV1 L2 <= 0.85)"]
    FOR["NIK & ELA Forensics (DoB +40 Offset, Kemendagri & ELA std <= 12)"]
    API["FastAPI Decision Core (/api/verify & ReportLab PDF)"]
    DB[("MySQL + SQLite Failover")]
    FAISS[("FAISS Vector Store (IndexFlatIP 384-D + TF-IDF)")]
    RAG["Hybrid Compliance RAG (/api/chat/rag & Guardrails)"]
  end

  KMD["Kemendagri National Dataset (38 Prov / 514 Kab / 7,285 Kec)"]
  DOCS["POJK & UU PDP Corpus (PDF + Markdown)"]
  WH["Core Banking Webhook (HMAC-SHA256 & Masked NIK)"]
  ADM["Admin Audit Portal (/admin Auth)"]
  LLM["Gemini 1.5 Flash / OpenAI (Optional, Zero PII)"]

  UI -->|KTP Image| CV
  CAM -->|3 Selfie Frames| LIVE
  CV -->|Rectified KTP| OCR
  CV -->|Pasfoto Crop| FN
  LIVE -->|Validated Selfie| FN
  OCR -->|10 Parsed Fields| FOR
  KMD -->|6-Digit Lookup| FOR
  FOR -->|Forensic Score| API
  FN -->|L2 & Cosine| API
  API -->|Persist| DB
  API -->|Async Dispatch| WH
  DOCS -->|384-D Embeddings| FAISS
  FAISS -->|Top-K Context| RAG
  DB -->|Aggregate Metrics Only| RAG
  RAG <-->|Query & Clause Citations| ADM
  RAG -.->|Policy + Totals Only| LLM
```

![On-Premise e-KYC System Architecture](docs/images/ekyc-process-flow.png)

### Visual Walkthrough

<table>
  <tr>
    <td width="33%" align="center">
      <img src="docs/images/ekyc-admin-dashboard.png" alt="Admin Audit & Analytics Dashboard" /><br />
      <sub><b>Admin Audit Portal & Telemetry</b></sub>
    </td>
    <td width="33%" align="center">
      <img src="docs/images/ekyc-dukcapil-sync.png" alt="Dukcapil Kemendagri & Forensics Verification" /><br />
      <sub><b>Kemendagri 38/514/7,285 & ELA Forensics</b></sub>
    </td>
    <td width="33%" align="center">
      <img src="docs/images/ekyc-rag-compliance-chat.png" alt="PII-Isolated Compliance RAG Copilot" /><br />
      <sub><b>Compliance RAG Copilot (POJK & UU PDP)</b></sub>
    </td>
  </tr>
</table>

---

## Key Engineering Capabilities

| Layer | Implementation Details |
| :--- | :--- |
| **Computer Vision & OCR** | `OpenCV` adaptive contrast (`CLAHE`), bilateral denoising, Canny 4-point perspective warp (`1280x808`), automatic pasfoto extraction, and GPU-accelerated `EasyOCR` (`['id', 'en']`: CRAFT text detector + CRNN/BiLSTM recognizer). |
| **3-Stage Active Liveness** | Browser WebRTC (`Neutral -> Blink -> Mouth Open`) paired with backend multi-frame pixel anti-clone (`STATIC_FRAME_CLONE`, MAE `< 1.2`), passive texture (`Laplacian Variance >= 30.0`, `YCrCb` skin distribution), and **`MediaPipe FaceLandmarker`** (`478` 3D facial landmarks EAR/MAR + `eyeBlinkLeft/Right` & `jawOpen` blendshapes). |
| **Biometric Matching** | **`FaceNet` (`InceptionResnetV1`, pretrained `vggface2`)** on CUDA generating L2-normalized `512-D` face embeddings (`L2 Distance <= 0.85`, manual review flag `> 0.62`, `Cosine Similarity >= 0.60`). |
| **Image Tamper Forensics** | JPEG **Error Level Analysis (ELA)** at 90% re-compression checking residual pixel deviation (`std <= 12.0`, rejecting `std > 12.0` or `max > 220` as `REJECTED - Tampered Document`). |
| **Full National NIK Forensics** | Mathematical 16-digit NIK decomposition (gender-aware DoB with `+40` female offset) cross-validated against full offline Kemendagri administrative master data ([kemendagri_wilayah.json](data/kemendagri_wilayah.json): **`38` Provinces, `514` Regencies/Cities, `7,285` Districts**). |
| **Hybrid Vector RAG Copilot** | Persistent **`FAISS IndexFlatIP`** (`384-D` `paraphrase-multilingual-MiniLM-L12-v2` dense embeddings, weight `0.65`) fused with Scikit-Learn **TF-IDF** Word `1–2`gram + Char `3–5`gram (`0.35`, `min_score = 0.24`), supporting semantic paraphrases and built-in offline deterministic synthesis when no cloud LLM key is configured. |
| **Audit Ledger & Webhooks** | Asynchronous FastAPI `BackgroundTasks` persisting to **MySQL** (`audit_records`, `webhook_logs`) with transparent **SQLite** failover (`ekyc_audit.db`), `HMAC-SHA256` signed webhooks transmitting `nik_masked` + `nik_sha256` (never raw NIK), and QR-sealed **ReportLab** audit PDFs. |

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
├── main.py                              # FastAPI server, auth cookies, /api/verify, webhooks & /api/chat/rag
├── ekyc_ktp_service.py                  # OpenCV, EasyOCR CUDA, MediaPipe 478-LM EAR/MAR, FaceNet 512-D, JPEG ELA
├── dukcapil_wilayah.py                  # 16-digit NIK & 38/514/7,285 Kemendagri cross-validation engine
├── rag_knowledge_service.py             # Persistent FAISS 384-D + TF-IDF Hybrid RAG, guardrails & clause extractor
├── ekyc_database.py                     # MySQL ledger + transparent SQLite failover + HMAC-SHA256 webhooks
├── pdf_certificate_service.py           # ReportLab PDF audit certificate generator with embedded QR verification
├── create_master_compliance_pdf.py      # Generates the compliance handbook PDF for RAG ingestion
├── setup_assets.py                      # Downloads MediaPipe face_landmarker.task & builds local FAISS store
├── data/
│   └── kemendagri_wilayah.json          # Full 6-digit Kemendagri dataset (38 prov, 514 kab/kota, 7,285 kec)
├── knowledge_base/
│   ├── BUKU_PANDUAN_AUDIT_EKYC_DAN_REGULASI_OJK_2026.pdf
│   ├── pojk_ekyc_regulations.md
│   └── sop_fraud_handling.md
├── templates/                           # WebRTC e-KYC portal (index.html), admin dashboard & login UI
├── tests/
│   └── test_security_and_rag.py         # Unit & FastAPI integration suite (FAISS, MediaPipe, Kemendagri, RBAC)
└── .env.example                         # Environment variable template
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

`setup_assets.py` downloads Google's official `models/face_landmarker.task` and builds the local FAISS index in `data/faiss_store/`.

### 3. Run Server

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- Applicant Verification UI: `http://127.0.0.1:8000/`
- Admin Compliance Dashboard: `http://127.0.0.1:8000/login` -> `/admin`

---

## Core API Endpoints

| Method & Path | Auth | Description |
| :--- | :--- | :--- |
| `POST /api/verify` (alias `/api/v1/verify-ktp`) | Public Applicant | Runs e-KTP OCR, MediaPipe 3-stage liveness, FaceNet 512-D match, ELA & NIK checks, saves audit record & dispatches async HMAC webhook |
| `POST /api/download-certificate` | Applicant / Audit | Generates QR-stamped ReportLab audit PDF |
| `POST /api/auth/login` | Public Form | Issues signed HTTP-only HMAC admin cookie |
| `POST /api/chat/rag` | Admin Cookie (`401` otherwise) | Queries FAISS + TF-IDF Compliance RAG with OJK/UU PDP clause citations, injection defense & PII isolation |
| `GET /api/admin/records` & `/metrics` | Admin Cookie | Lists masked audit records & aggregate operational counters |
| `GET /api/admin/export-csv` | Admin Cookie | Exports sanitized compliance CSV report |
| `POST /api/admin/webhook-config` | Admin Cookie | Updates and pings target Core Banking webhook URL |

---

## Verification & Automated Tests

Run the full automated unit and FastAPI integration test suite:

```bash
python -m unittest discover -s tests -v
```

Latest verified test coverage in [`tests/test_security_and_rag.py`](tests/test_security_and_rag.py):
- `test_persistent_faiss_dense_and_semantic_synonym_rag`: Validates persistent `IndexFlatIP`, paraphrases/synonyms without literal keyword overlap, `BLOCKED_INJECTION`, and out-of-scope `INSUFFICIENT_EVIDENCE`.
- `test_official_ojk_and_uupdp_clause_citations`: Verifies explicit `POJK No. 8 Tahun 2023 Pasal 21` / `Pasal 63`, `POJK No. 12/POJK.01/2017`, `POJK No. 11/POJK.03/2022 Pasal 54(2)`, and `UU No. 27 Tahun 2022` clause citations across both the RAG answer and indexed PDF.
- `test_rag_isolates_customer_pii_from_cloud_llm`: Proves individual customer lookups stay `ALLOWED_LOCAL_ONLY` (`pii_sent_to_cloud_llm=False`) even when `GEMINI_API_KEY` is populated.
- `test_mediapipe_landmarker_loaded_and_ear_mar_validation`: Enforces `STATIC_FRAME_CLONE`, `LANDMARK_BLINK_NOT_DETECTED`, `LANDMARK_MOUTH_NOT_DETECTED`, and `ACTIVE_3STAGE_LANDMARK_VERIFIED`.
- `test_full_national_kemendagri_dataset`: Verifies `38` provinces, `514` regencies/cities, `>= 7,000` districts, and rejection of fabricated/mismatched NIK prefixes.
- `test_webhook_signing_and_zero_raw_nik`: Confirms 64-hex `HMAC-SHA256` signatures and zero unmasked NIK exposure.
- `test_fastapi_rag_requires_auth_and_responds_cleanly`: Verifies `401` enforcement on `/api/chat/rag`, session cookie login, and ELA policy retrieval.

---

## Author

**Muhamad Ilham** — Applied AI & Machine Learning Engineer ([Portfolio](https://portofolio-ilham-henna.vercel.app/) | [GitHub](https://github.com/ilhamword))
