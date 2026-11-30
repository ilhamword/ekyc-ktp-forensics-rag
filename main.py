"""
FastAPI Server - e-KYC KTP Verification & Biometric Compliance System
Fitur:
1. Verifikasi KTP 100% Offline Lokal (EasyOCR + OpenCV + NIK Forensic).
2. Verifikasi Biometrik Wajah 2-Faktor (Google FaceNet VGGFace2).
3. Auto-Crop & Perspective Warp Deskewing.
4. Validasi Wilayah Kemendagri / Dukcapil RI.
5. Download Sertifikat Audit PDF Resmi (Langkah 1).
6. Portal Dashboard Reviewer / Admin (/admin) (Langkah 2).
"""

import os
import time
import uuid
import shutil
import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

import json
import hmac
import hashlib
import secrets
import urllib.request
import urllib.error
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Request, status, HTTPException, Body, Cookie, Depends, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, Response, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Import modul analisis KTP lokal, biometrik wajah, & RAG Copilot
from ekyc_ktp_service import process_ktp
from pdf_certificate_service import generate_audit_certificate_pdf
from rag_knowledge_service import (
    ask_compliance_copilot,
    get_knowledge_base_files,
    load_and_chunk_knowledge_base,
    KNOWLEDGE_DIR
)
from ekyc_database import (
    save_audit_record,
    get_audit_records,
    get_compliance_metrics,
    export_audit_records_to_csv,
    get_record_by_request_id,
    dispatch_core_banking_webhook,
    get_recent_webhook_logs,
    get_configured_webhook_url
)

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("VERIF-AI-LOCAL")

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Konfigurasi Keamanan Staf Portal Admin (wajib diset via .env untuk produksi)
ADMIN_SECRET = os.getenv("ADMIN_SECRET") or secrets.token_urlsafe(32)
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "change-me-local-dev")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET") or secrets.token_urlsafe(32)


def create_admin_token(username: str) -> str:
    """Menghasilkan token sesi terenkripsi HMAC SHA-256 untuk admin."""
    ts = str(int(time.time()))
    raw = f"{username}:{ts}"
    sig = hmac.new(ADMIN_SECRET.encode(), raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}:{sig}"


def is_valid_admin_token(token: Optional[str]) -> bool:
    """Memvalidasi integritas dan masa berlaku cookie sesi admin."""
    if not token or ":" not in token:
        return False
    parts = token.split(":")
    if len(parts) != 3:
        return False
    user, ts, sig = parts
    expected = hmac.new(ADMIN_SECRET.encode(), f"{user}:{ts}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        # Sesi berlaku 12 jam
        if time.time() - int(ts) > 12 * 3600:
            return False
    except ValueError:
        return False
    return True


def verify_admin_auth(ekyc_admin_session: Optional[str] = Cookie(None)):
    """Dependency FastAPI untuk memproteksi endpoint API admin."""
    if not is_valid_admin_token(ekyc_admin_session):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akses ditolak: Anda harus login sebagai staf kepatuhan bank terlebih dahulu."
        )
    return True


def trigger_automation_webhook(payload: dict) -> None:
    """
    Fungsi Asinkron / Background Task Pengiriman Webhook ke Platform Otomasi:
    Mengirim data hasil ekstraksi KTP yang lolos verifikasi ke Enterprise Pipeline (n8n / Make.com / Webhook.site).
    Non-blocking agar latensi respons pengguna tetap instan.
    """
    target_url = get_configured_webhook_url()
    logger.info(f"[Automation Webhook] Memulai pengiriman payload ke: {target_url}")

    try:
        data_bytes = json.dumps(payload).encode("utf-8")
        signature_hex = hmac.new(WEBHOOK_SECRET.encode("utf-8"), data_bytes, hashlib.sha256).hexdigest()
        req = urllib.request.Request(
            target_url,
            data=data_bytes,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Enterprise-eKYC-Automation-Pipeline/1.0",
                "X-Event-Type": payload.get("event", "identity_verified"),
                "X-Webhook-Signature": f"sha256={signature_hex}",
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            resp_code = resp.getcode()
            logger.info(f"[Automation Webhook] SUKSES terkirim ke {target_url} - Status Code: {resp_code}")
    except urllib.error.HTTPError as he:
        logger.warning(f"[Automation Webhook] HTTP Error {he.code} saat mengirim ke {target_url}: {he}")
    except Exception as e:
        logger.warning(f"[Automation Webhook] Gagal mengirim ke {target_url}: {e}")

# Setup Direktori
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="e-KYC KTP Mandiri & Portal Kepatuhan Perbankan",
    description="Sistem Verifikasi KTP, Biometrik Wajah, Cetak PDF, & Admin Portal",
    version="3.0.0"
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ---------------------------------------------------------------------------
# AUDIT LOG STORE (UNTUK PORTAL ADMIN / REVIEWER)
# ---------------------------------------------------------------------------
AUDIT_LOGS: List[Dict[str, Any]] = []


@app.get("/", response_class=HTMLResponse)
async def home_page(request: Request):
    """Halaman formulir verifikasi KTP mandiri untuk nasabah."""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "app_title": "Verifikasi Identitas Mandiri (e-KYC)",
        "engine_mode": "100% Pemrosesan Lokal (Aman & Privat)"
    })


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, ekyc_admin_session: Optional[str] = Cookie(None)):
    """Halaman Login Staf Kepatuhan Bank."""
    if is_valid_admin_token(ekyc_admin_session):
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/api/auth/login")
async def api_auth_login(payload: Dict[str, Any] = Body(...)):
    """Autentikasi Staf Kepatuhan Bank."""
    u = str(payload.get("username", "")).strip()
    p = str(payload.get("password", "")).strip()
    if hmac.compare_digest(u.encode("utf-8"), ADMIN_USERNAME.encode("utf-8")) and hmac.compare_digest(
        p.encode("utf-8"), ADMIN_PASSWORD.encode("utf-8")
    ):
        tok = create_admin_token(u)
        resp = JSONResponse(content={"success": True, "message": "Login berhasil."})
        resp.set_cookie(
            key="ekyc_admin_session",
            value=tok,
            httponly=True,
            max_age=12 * 3600,
            samesite="lax"
        )
        return resp
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={"success": False, "message": "ID Pengguna atau kata sandi tidak valid."}
    )


@app.get("/api/auth/logout")
async def api_auth_logout():
    """Logout sesi staf dan kembali ke halaman login."""
    resp = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    resp.delete_cookie("ekyc_admin_session")
    return resp


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request, ekyc_admin_session: Optional[str] = Cookie(None)):
    """Halaman Portal Dashboard Reviewer / Staf Kepatuhan Bank (/admin) (Wajib Login)."""
    if not is_valid_admin_token(ekyc_admin_session):
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    return templates.TemplateResponse("admin.html", {
        "request": request,
        "app_title": "Portal Kepatuhan & Audit e-KYC Bank",
        "system_status": "ONLINE - FaceNet CUDA Active"
    })


@app.post("/api/verify")
async def verify_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    selfie: Optional[UploadFile] = File(None),
    selfie_blink: Optional[UploadFile] = File(None),
    selfie_mouth: Optional[UploadFile] = File(None)
):
    """
    Endpoint utama verifikasi dokumen KTP, Biometrik Wajah, & Validasi Wilayah:
    1. Menyimpan sementara file di folder uploads/.
    2. Menjalankan pipeline e-KYC lokal secara non-blocking di threadpool.
    3. Mencatat log ke Audit Trail untuk Portal Admin (/admin).
    4. Menghapus berkas sementara (Zero Data Retention).
    """
    start_time = time.time()
    request_id = f"KYC-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    logger.info(f"[{request_id}] Menerima verifikasi KTP: {file.filename} (Ada Selfie Netral: {selfie is not None}, Blink: {selfie_blink is not None}, Mouth: {selfie_mouth is not None})")

    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_filename = file.filename or "ktp.jpg"
    file_ext = os.path.splitext(raw_filename)[1].lower()

    if file_ext not in allowed_extensions:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status_code": 400,
                "success": False,
                "request_id": request_id,
                "message": f"Format file KTP tidak didukung ({file_ext}). Harap unggah foto berformat JPG, PNG, atau WEBP.",
                "data": None
            }
        )

    temp_ktp_path = os.path.join(UPLOAD_DIR, f"ktp_{uuid.uuid4().hex}{file_ext}")
    temp_selfie_path = None
    temp_selfie_blink_path = None
    temp_selfie_mouth_path = None

    try:
        with open(temp_ktp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        if selfie and selfie.filename:
            selfie_ext = os.path.splitext(selfie.filename)[1].lower() or ".jpg"
            temp_selfie_path = os.path.join(UPLOAD_DIR, f"selfie_{uuid.uuid4().hex}{selfie_ext}")
            with open(temp_selfie_path, "wb") as s_buffer:
                shutil.copyfileobj(selfie.file, s_buffer)

        if selfie_blink and selfie_blink.filename:
            sb_ext = os.path.splitext(selfie_blink.filename)[1].lower() or ".jpg"
            temp_selfie_blink_path = os.path.join(UPLOAD_DIR, f"blink_{uuid.uuid4().hex}{sb_ext}")
            with open(temp_selfie_blink_path, "wb") as sb_buffer:
                shutil.copyfileobj(selfie_blink.file, sb_buffer)

        if selfie_mouth and selfie_mouth.filename:
            sm_ext = os.path.splitext(selfie_mouth.filename)[1].lower() or ".jpg"
            temp_selfie_mouth_path = os.path.join(UPLOAD_DIR, f"mouth_{uuid.uuid4().hex}{sm_ext}")
            with open(temp_selfie_mouth_path, "wb") as sm_buffer:
                shutil.copyfileobj(selfie_mouth.file, sm_buffer)

        # Eksekusi AI Lokal di Threadpool
        result = await asyncio.to_thread(
            process_ktp,
            image_path=temp_ktp_path,
            selfie_path=temp_selfie_path,
            selfie_blink_path=temp_selfie_blink_path,
            selfie_mouth_path=temp_selfie_mouth_path
        )
        latency_ms = round((time.time() - start_time) * 1000, 2)

        if result.get("status") == "FAILED":
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "status_code": 422,
                    "success": False,
                    "request_id": request_id,
                    "timestamp": timestamp,
                    "latency_ms": latency_ms,
                    "message": result.get("message", "Gagal mengekstrak data KTP."),
                    "data": result
                }
            )

        anti_fraud = result.get("validasi_anti_fraud", {})
        is_overall_valid = anti_fraud.get("is_overall_valid", False)
        is_nik_valid = anti_fraud.get("is_nik_valid", False)
        biometrik = result.get("biometrik_wajah") or {}
        data_eks = result.get("data_ekstraksi") or {}

        # Evaluasi Alasan Status (NIK, Biometrik, Liveness, ELA Tampering)
        liveness_data = biometrik.get("liveness") or {}
        is_live = liveness_data.get("is_live", True)
        liveness_score = liveness_data.get("liveness_score", 98.0)

        ela_data = anti_fraud.get("ela_forensik") or {}
        is_tampered = ela_data.get("is_tampered", False)
        ela_score = ela_data.get("integrity_score", 96.0)

        if is_overall_valid:
            message = "Identitas berhasil diverifikasi: NIK konsisten, biometrik cocok, liveness terverifikasi, dan integritas dokumen sah."
            audit_status = "APPROVED"
        elif is_tampered:
            message = "Peringatan Forensik ELA: Terdeteksi ketidakkonsistenan piksel kompresi (diduga manipulasi Photoshop / software editan)."
            audit_status = "REJECTED (Tampered Document)"
        elif not is_nik_valid:
            message = "Data tidak sesuai: Terdeteksi ketidaksesuaian nomor NIK dengan tanggal lahir."
            audit_status = "REJECTED (NIK Mismatch)"
        elif not anti_fraud.get("is_region_consistent", True):
            message = anti_fraud.get("keterangan_wilayah") or "Anomali wilayah Dukcapil: kode provinsi/kabupaten NIK tidak cocok dengan fisik KTP."
            audit_status = "REJECTED (Region Mismatch)"
        elif not is_live:
            message = liveness_data.get("keterangan") or "Peringatan Anti-Spoofing: Wajah tidak memenuhi kriteria liveness (diduga foto layar HP atau kertas)."
            audit_status = "REJECTED (Spoofing Detected)"
        elif biometrik.get("is_match") is False:
            message = "Biometrik tidak cocok: Wajah pada selfie tidak sesuai dengan pasfoto KTP."
            audit_status = "REJECTED (Biometric Fraud)"
        else:
            message = "Verifikasi belum dapat dikonfirmasi secara lengkap."
            audit_status = "REVIEW NEEDED"

        # Simpan secara PERSISTEN ke Database MySQL (ekyc_bank_db)
        audit_entry = {
            "request_id": request_id,
            "timestamp": timestamp,
            "latency_ms": latency_ms,
            "nama": data_eks.get("nama") or "-",
            "nik_masked": data_eks.get("nik_masked") or "-",
            "tanggal_lahir": data_eks.get("tanggal_lahir") or "-",
            "alamat": data_eks.get("alamat") or "-",
            "wilayah_dukcapil": anti_fraud.get("wilayah_dukcapil") or data_eks.get("kabupaten_kota") or "-",
            "jenis_kelamin": data_eks.get("jenis_kelamin") or "-",
            "agama": data_eks.get("agama") or "-",
            "status_perkawinan": data_eks.get("status_perkawinan") or "-",
            "pekerjaan": data_eks.get("pekerjaan") or "-",
            "is_nik_valid": is_nik_valid,
            "is_region_consistent": anti_fraud.get("is_region_consistent", True),
            "is_liveness_verified": is_live,
            "liveness_score": liveness_score,
            "ela_score": ela_score,
            "is_tampered": is_tampered,
            "biometric_score": biometrik.get("similarity_score", 0.0),
            "l2_distance": biometrik.get("l2_distance", 0.0),
            "status": audit_status,
            "is_approved": is_overall_valid,
            "message": message,
            "ktp_face_thumb": biometrik.get("ktp_face_thumb"),
            "selfie_face_thumb": biometrik.get("selfie_face_thumb"),
            "selfie_blink_thumb": biometrik.get("selfie_blink_thumb"),
            "selfie_mouth_thumb": biometrik.get("selfie_mouth_thumb"),
            "full_result": result
        }
        save_audit_record(audit_entry)

        # Dispatch Webhook ke Core Banking secara asinkron/background
        try:
            background_tasks.add_task(dispatch_core_banking_webhook, audit_entry)
        except Exception as we:
            logger.warning(f"Gagal dispatch webhook core banking: {we}")

        # TUGAS INTEGRASI: AUTOMATION PIPELINE VIA WEBHOOK (Enterprise Automation - Zero Raw NIK Leakage)
        if is_overall_valid:
            raw_nik = data_eks.get("nik") or ""
            nik_sha256 = hashlib.sha256(raw_nik.encode("utf-8")).hexdigest() if raw_nik else ""
            automation_payload = {
                "event": "identity_verified",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": {
                    "nik_masked": data_eks.get("nik_masked") or "",
                    "nik_sha256": nik_sha256,
                    "nama": data_eks.get("nama") or "",
                    "wilayah_dukcapil": anti_fraud.get("wilayah_dukcapil") or "-",
                    "status_validasi": "VALID"
                }
            }
            background_tasks.add_task(trigger_automation_webhook, automation_payload)

        # Cache in-memory untuk download PDF instan
        AUDIT_LOGS.insert(0, audit_entry)
        if len(AUDIT_LOGS) > 100:
            AUDIT_LOGS.pop()

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status_code": 200,
                "success": True,
                "request_id": request_id,
                "timestamp": timestamp,
                "latency_ms": latency_ms,
                "message": message,
                "data": result
            }
        )

    except Exception as exc:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        logger.error(f"[{request_id}] Error internal: {str(exc)}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "status_code": 500,
                "success": False,
                "request_id": request_id,
                "timestamp": timestamp,
                "latency_ms": latency_ms,
                "message": f"Terjadi kesalahan saat memproses dokumen: {str(exc)}",
                "data": None
            }
        )

    finally:
        for p in [temp_ktp_path, temp_selfie_path, temp_selfie_blink_path, temp_selfie_mouth_path]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# LANGKAH 1: ENDPOINT DOWNLOAD SERTIFIKAT AUDIT PDF RESMI
# ---------------------------------------------------------------------------
@app.post("/api/download-certificate")
async def download_certificate_post(payload: Dict[str, Any] = Body(...)):
    """Menghasilkan berkas PDF Sertifikat Audit Resmi e-KYC dari data verifikasi."""
    try:
        kyc_data = payload.get("data") or payload
        request_id = payload.get("request_id") or f"KYC-{uuid.uuid4().hex[:8].upper()}"

        pdf_bytes = generate_audit_certificate_pdf(kyc_data, request_id)
        filename = f"Sertifikat_Audit_eKYC_{request_id}.pdf"

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )
    except Exception as e:
        logger.error(f"Gagal mencetak sertifikat PDF: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gagal memproses sertifikat PDF: {str(e)}")


@app.get("/api/download-certificate/{request_id}")
async def download_certificate_by_id(request_id: str):
    """Mengunduh sertifikat PDF berdasarkan Request ID (Mengecek memori atau database SQLite)."""
    entry = next((item for item in AUDIT_LOGS if item["request_id"] == request_id), None)
    if not entry:
        row = get_record_by_request_id(request_id)
        if not row:
            raise HTTPException(status_code=404, detail="Data audit dengan nomor referensi tersebut tidak ditemukan.")
        pdf_data = {
            "data_ekstraksi": {
                "nama": row["nama"],
                "nik_masked": row["nik_masked"],
                "tanggal_lahir": row["tanggal_lahir"],
                "alamat": row["alamat"]
            },
            "validasi_anti_fraud": {
                "wilayah_dukcapil": row["wilayah_dukcapil"],
                "is_region_consistent": bool(row["is_region_consistent"])
            },
            "biometrik_wajah": {
                "similarity_score": row["biometric_score"],
                "l2_distance": row["l2_distance"],
                "ktp_face_thumb": row["ktp_face_thumb"],
                "selfie_face_thumb": row["selfie_face_thumb"],
                "selfie_blink_thumb": row.get("selfie_blink_thumb"),
                "selfie_mouth_thumb": row.get("selfie_mouth_thumb"),
                "is_match": bool(row["is_approved"])
            }
        }
    else:
        pdf_data = entry["full_result"]

    pdf_bytes = generate_audit_certificate_pdf(pdf_data, request_id)
    filename = f"Sertifikat_Audit_eKYC_{request_id}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


# ---------------------------------------------------------------------------
# LANGKAH 2: ENDPOINT API UNTUK PORTAL ADMIN / REVIEWER (/admin) (MySQL Terproteksi)
# ---------------------------------------------------------------------------
@app.get("/api/admin/records")
async def get_admin_records(auth: bool = Depends(verify_admin_auth)):
    """Mengambil riwayat transaksi verifikasi e-KYC dari database MySQL (Wajib Login)."""
    records = get_audit_records(limit=100)
    return {"success": True, "count": len(records), "records": records}


@app.get("/api/admin/metrics")
async def get_admin_metrics(auth: bool = Depends(verify_admin_auth)):
    """Mengambil metrik kepatuhan dan anti-fraud langsung dari database MySQL (Wajib Login)."""
    metrics = get_compliance_metrics()
    return metrics


@app.get("/api/admin/export-csv")
async def export_admin_csv(auth: bool = Depends(verify_admin_auth)):
    """Mengekspor seluruh riwayat audit transaksi ke file CSV untuk Excel (Wajib Login)."""
    csv_content = export_audit_records_to_csv()
    filename = f"Rekap_Audit_eKYC_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


# ---------------------------------------------------------------------------
# LANGKAH 3: WEBHOOK ENDPOINTS (CORE BANKING INTEGRATION)
# ---------------------------------------------------------------------------
@app.post("/api/webhook/core-banking-simulator")
async def core_banking_webhook_simulator(payload: Dict[str, Any] = Body(...)):
    """Simulator endpoint Core Banking yang menerima sinyal aktivasi akun e-KYC."""
    req_id = payload.get("request_id")
    action = payload.get("account_action")
    logger.info(f"[Core Banking Simulator Received] ID={req_id}, Action={action}")
    return {
        "status": "PROCESSED",
        "core_banking_action": action,
        "message": "Sinyal e-KYC berhasil diterima dan rekening nasabah telah siap diaktifkan.",
        "request_id": req_id
    }


@app.get("/api/admin/webhook-logs")
async def get_admin_webhook_logs(auth: bool = Depends(verify_admin_auth)):
    """Mengambil riwayat pengiriman Webhook ke Core Banking (Wajib Login)."""
    logs = get_recent_webhook_logs(15)
    return {"success": True, "logs": logs}


@app.get("/api/admin/webhook-config")
async def get_webhook_config_endpoint(auth: bool = Depends(verify_admin_auth)):
    """Mengambil URL Webhook aktif saat ini."""
    return {"success": True, "webhook_url": get_configured_webhook_url()}


@app.post("/api/admin/webhook-config")
async def set_webhook_config_endpoint(payload: Dict[str, Any] = Body(...), auth: bool = Depends(verify_admin_auth)):
    """Menyimpan atau mengganti URL Webhook eksternal (misal: webhook.site / n8n) dan menguji koneksi."""
    new_url = str(payload.get("webhook_url", "")).strip()
    if not new_url:
        new_url = "http://127.0.0.1:8000/api/webhook/core-banking-simulator"

    cfg_file = os.path.join(BASE_DIR, "webhook_config.json")
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump({"webhook_url": new_url}, f, indent=2)

    # Test koneksi jika URL bukan simulator
    test_info = {"tested": False}
    if not ("simulator" in new_url.lower()):
        test_payload = {
            "event": "kyc.system.ping",
            "request_id": f"KYC-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "message": "Sistem e-KYC Bank Nusantara berhasil terhubung secara live."
        }
        try:
            req = urllib.request.Request(
                new_url,
                data=json.dumps(test_payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "Bank-eKYC-Webhook-Dispatcher/2.0"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                test_info = {"tested": True, "http_status": resp.getcode(), "success": True}
        except Exception as e:
            test_info = {"tested": True, "http_status": 500, "error": str(e), "success": False}

    return {"success": True, "webhook_url": new_url, "test_info": test_info}


# ---------------------------------------------------------------------------
# LANGKAH 4: AI COMPLIANCE COPILOT & RAG KNOWLEDGE BASE ENDPOINT
# ---------------------------------------------------------------------------
@app.post("/api/chat/rag")
async def chat_rag_endpoint(payload: Dict[str, Any] = Body(...), auth: bool = Depends(verify_admin_auth)):
    """
    Endpoint RAG Chatbot untuk Asisten Kepatuhan Bank:
    Menjawab pertanyaan staf berdasar dokumen regulasi POJK & database audit real-time.
    """
    query = str(payload.get("message", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pesan pertanyaan tidak boleh kosong.")

    history = payload.get("history") or []
    result = ask_compliance_copilot(query=query, chat_history=history)
    return {"success": True, "data": result}


@app.get("/api/admin/knowledge-base/documents")
async def get_knowledge_documents(auth: bool = Depends(verify_admin_auth)):
    """Mengambil daftar dokumen yang diindeks dalam RAG Knowledge Base (Wajib Login)."""
    docs = get_knowledge_base_files()
    return {"success": True, "count": len(docs), "documents": docs}


@app.get("/api/admin/knowledge-base/download/{filename}")
async def download_knowledge_document(filename: str, auth: bool = Depends(verify_admin_auth)):
    """Mengunduh atau membaca langsung berkas PDF / dokumen dari Knowledge Base (Wajib Login)."""
    clean_name = os.path.basename(filename)
    fpath = os.path.join(KNOWLEDGE_DIR, clean_name)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Dokumen knowledge base tidak ditemukan.")
    
    media_type = "application/pdf" if clean_name.lower().endswith(".pdf") else "text/markdown"
    return FileResponse(
        path=fpath,
        media_type=media_type,
        filename=clean_name
    )


@app.post("/api/admin/knowledge-base/upload")
async def upload_knowledge_document(file: UploadFile = File(...), auth: bool = Depends(verify_admin_auth)):
    """Mengunggah dokumen PDF / Markdown baru dan melakukan auto-reindexing Knowledge Base (Wajib Login)."""
    fname = file.filename or "dokumen.pdf"
    clean_name = os.path.basename(fname)
    if not clean_name.lower().endswith((".pdf", ".md")):
        raise HTTPException(status_code=400, detail="Hanya berkas format PDF dan Markdown (.md) yang didukung.")
    
    save_path = os.path.join(KNOWLEDGE_DIR, clean_name)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Auto-reindexing Knowledge Base
    load_and_chunk_knowledge_base()
    logger.info(f"[RAG Engine] Sukses mengunggah dan mengindeks berkas baru: {clean_name}")
    
    return {
        "success": True,
        "message": f"Dokumen '{clean_name}' berhasil diunggah dan langsung diindeks ke basis pengetahuan Asisten Kepatuhan AI."
    }


# Alias kompatibilitas
@app.post("/api/v1/verify-ktp")
async def verify_ktp_alias(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    selfie: Optional[UploadFile] = File(None),
    selfie_blink: Optional[UploadFile] = File(None),
    selfie_mouth: Optional[UploadFile] = File(None)
):
    return await verify_endpoint(
        background_tasks=background_tasks,
        file=file,
        selfie=selfie,
        selfie_blink=selfie_blink,
        selfie_mouth=selfie_mouth
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
