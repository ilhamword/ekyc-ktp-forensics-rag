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
from fastapi import FastAPI, UploadFile, File, Form, Request, status, HTTPException, Body, Cookie, Depends, BackgroundTasks, Header
from fastapi.responses import HTMLResponse, JSONResponse, Response, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Import modul Auth RBAC / Entra ID, Provider Pattern, analisis KTP, & RAG Copilot
from auth_service import (
    AuthPrincipal,
    Role,
    STAFF_PORTAL_ROLES,
    authenticate_local_credentials,
    create_local_session_token,
    get_auth_settings,
    is_staff_kyc_gate_enabled,
    is_staff_kyc_verified,
    list_env_accounts_summary,
    make_permission_dependency,
    parse_local_session_token,
    register_local_applicant,
    resolve_principal_from_request,
)
from providers.base import get_provider_registry_status
from dukcapil_wilayah import parse_nik_region
from ekyc_ktp_service import process_ktp, evaluate_liveness_probe_bytes
from pdf_certificate_service import generate_audit_certificate_pdf, generate_qr_base64
from rag_knowledge_service import (
    ask_compliance_copilot,
    ask_customer_assistant,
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
    save_diagnostic_report,
    update_audit_review_decision,
    dispatch_core_banking_webhook,
    get_recent_webhook_logs,
    get_configured_webhook_url,
    list_registered_users,
    update_registered_user_access,
    get_registered_user_by_username,
    get_customer_audit_records,
    has_approved_kyc,
    derive_virtual_account,
    mask_nik_value,
    hash_nik_value,
)
from hermes_diagnostic_agent import (
    run_hermes_diagnosis,
    build_kyc_result_from_audit_row,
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


def create_admin_token(username: str, role: Role | str = Role.SYSTEM_ADMIN) -> str:
    """Menghasilkan token sesi terenkripsi HMAC SHA-256 dengan klaim role RBAC."""
    return create_local_session_token(username=username, role=role, secret=ADMIN_SECRET)


def is_valid_admin_token(token: Optional[str]) -> bool:
    """Memvalidasi integritas dan masa berlaku cookie sesi staf."""
    principal = parse_local_session_token(token=token, secret=ADMIN_SECRET)
    return principal is not None and principal.has_permission("admin:portal")


require_verify_submit = make_permission_dependency("verify:submit", lambda: ADMIN_SECRET)
require_staff_portal = make_permission_dependency("admin:portal", lambda: ADMIN_SECRET)
require_records_read = make_permission_dependency("records:read", lambda: ADMIN_SECRET)
require_metrics_read = make_permission_dependency("metrics:read", lambda: ADMIN_SECRET)
require_diagnose = make_permission_dependency("records:diagnose", lambda: ADMIN_SECRET)
require_reviewer = make_permission_dependency("records:review", lambda: ADMIN_SECRET)
require_rag_query = make_permission_dependency("rag:query", lambda: ADMIN_SECRET)
require_knowledge_read = make_permission_dependency("knowledge:read", lambda: ADMIN_SECRET)
require_knowledge_write = make_permission_dependency("knowledge:write", lambda: ADMIN_SECRET)
require_csv_export = make_permission_dependency("records:export_csv", lambda: ADMIN_SECRET)
require_webhook_logs = make_permission_dependency("webhook:read_logs", lambda: ADMIN_SECRET)
require_system_admin = make_permission_dependency("webhook:configure", lambda: ADMIN_SECRET)
require_providers_read = make_permission_dependency("providers:read", lambda: ADMIN_SECRET)
require_users_manage = make_permission_dependency("users:manage", lambda: ADMIN_SECRET)


def verify_admin_auth(principal: AuthPrincipal = Depends(require_staff_portal)) -> str:
    """Kompatibilitas dependency untuk staf portal terautentikasi."""
    return principal.username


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


def _mask_person_name(name: Optional[str]) -> str:
    """Menyamarkan nama pemilik kredensial untuk tampilan verifikasi publik sesuai prinsip UU PDP."""
    cleaned = " ".join(str(name or "").split()).strip()
    if not cleaned or cleaned == "-":
        return "-"
    masked_parts = []
    for part in cleaned.split(" "):
        if len(part) <= 1:
            masked_parts.append(part)
        elif len(part) == 2:
            masked_parts.append(part[0] + "*")
        else:
            masked_parts.append(part[0] + ("*" * (len(part) - 2)) + part[-1])
    return " ".join(masked_parts)


def build_customer_dashboard_state(principal: AuthPrincipal, base_url: str = "") -> Dict[str, Any]:
    """Menyusun status Verifikasi KYC Pass, bukti QR publik, dan riwayat pengajuan pengguna."""
    user_profile = get_registered_user_by_username(principal.username) or {}
    account_nik = user_profile.get("nik")
    nik_masked = user_profile.get("nik_masked") or mask_nik_value(account_nik)
    full_name = user_profile.get("full_name") or principal.username

    records = get_customer_audit_records(
        username=principal.username,
        nik=account_nik,
        limit=20,
        scope="all" if principal.role in STAFF_PORTAL_ROLES else "applicant",
    )
    approved_rec = next(
        (r for r in records if r.get("is_approved") or str(r.get("status") or "").upper() == "APPROVED"),
        None,
    )

    region_label = "-"
    if account_nik:
        reg_info = parse_nik_region(account_nik)
        region_label = reg_info.get("formatted_region") or "-"
    elif records:
        region_label = records[0].get("wilayah") or "-"
        if nik_masked == "-" and records[0].get("nik_masked"):
            nik_masked = records[0]["nik_masked"]

    base_clean = base_url.rstrip("/") if base_url else ""

    if approved_rec:
        approved_request_id = approved_rec["request_id"]
        stage = 3
        status_code = "APPROVED"
        status_label = "KYC Pass Aktif (Terverifikasi)"
        can_submit_kyc = False
        public_verify_path = f"/verify/{approved_request_id}"
        public_verify_url = f"{base_clean}{public_verify_path}" if base_clean else public_verify_path
        qr_data_uri = generate_qr_base64(public_verify_url, box_size=4)
        verified_at = approved_rec.get("timestamp") or "-"
        biometric_score = round(float(approved_rec.get("biometric_score") or 0.0), 1)
        liveness_score = round(float(approved_rec.get("liveness_score") or 0.0), 1)
        if full_name == principal.username and approved_rec.get("nama") not in (None, "", "-"):
            full_name = approved_rec["nama"]
        if nik_masked == "-" and approved_rec.get("nik_masked"):
            nik_masked = approved_rec["nik_masked"]
        if region_label == "-" and approved_rec.get("wilayah"):
            region_label = approved_rec["wilayah"]
    elif records:
        latest_status = str(records[0].get("status") or "").upper()
        stage = 2
        if "REVIEW" in latest_status:
            status_code = "MANUAL_REVIEW"
            status_label = "Dalam Tinjauan Petugas"
        else:
            status_code = "REJECTED"
            status_label = "Perlu Verifikasi Ulang"
        can_submit_kyc = True
        approved_request_id = None
        public_verify_path = None
        public_verify_url = None
        qr_data_uri = None
        verified_at = None
        biometric_score = round(float(records[0].get("biometric_score") or 0.0), 1)
        liveness_score = round(float(records[0].get("liveness_score") or 0.0), 1)
    else:
        stage = 1
        status_code = "PENDING_KYC"
        status_label = "Menunggu Verifikasi e-KYC"
        can_submit_kyc = True
        approved_request_id = None
        public_verify_path = None
        public_verify_url = None
        qr_data_uri = None
        verified_at = None
        biometric_score = 0.0
        liveness_score = 0.0

    history_items = []
    for r in records:
        diag = r.get("diagnostic_report") if isinstance(r.get("diagnostic_report"), dict) else {}
        history_items.append({
            "request_id": r["request_id"],
            "timestamp": r.get("timestamp", "-"),
            "status": r.get("status", "-"),
            "is_approved": bool(r.get("is_approved")),
            "biometric_score": r.get("biometric_score", 0.0),
            "liveness_score": r.get("liveness_score", 0.0),
            "message": r.get("message", "-"),
            "reviewer_notes": r.get("reviewer_notes") or "",
            "nik_masked": r.get("nik_masked") or nik_masked,
            "wilayah": r.get("wilayah") or region_label,
            "primary_root_cause_code": diag.get("primary_root_cause_code") or "",
            "recommended_action_label": diag.get("recommended_action_label") or "",
            "public_verify_path": f"/verify/{r['request_id']}",
        })

    return {
        "username": principal.username,
        "full_name": full_name,
        "nik_masked": nik_masked,
        "region_label": region_label,
        "stage": stage,
        "status_code": status_code,
        "status_label": status_label,
        "is_kyc_verified": bool(approved_rec),
        "can_submit_kyc": can_submit_kyc,
        "pass_id": approved_request_id or "BELUM_TERBIT",
        "verified_at": verified_at,
        "biometric_score": biometric_score,
        "liveness_score": liveness_score,
        "public_verify_path": public_verify_path,
        "public_verify_url": public_verify_url,
        "qr_data_uri": qr_data_uri,
        "approved_request_id": approved_request_id,
        "history": history_items,
    }


@app.get("/", response_class=HTMLResponse)
async def home_page(
    request: Request,
    authorization: Optional[str] = Header(None),
    ekyc_admin_session: Optional[str] = Cookie(None),
):
    """Halaman depan VerifID Indonesia (Landing Page publik saat anonim, Dashboard KYC Pass & e-KYC saat login)."""
    principal = resolve_principal_from_request(
        secret=ADMIN_SECRET,
        authorization=authorization,
        session_cookie=ekyc_admin_session,
    )
    base_url = str(request.base_url).rstrip("/")
    if principal is None:
        sample_verify_url = f"{base_url}/verify/KYC-SAMPLE-01"
        return templates.TemplateResponse("index.html", {
            "request": request,
            "app_title": "VerifID Indonesia | Platform Verifikasi Identitas & Kepatuhan e-KYC",
            "engine_mode": "100% Pemrosesan Lokal (Aman & Privat)",
            "current_user": None,
            "customer_dashboard": None,
            "sample_qr_data_uri": generate_qr_base64(sample_verify_url, box_size=4),
        })

    dashboard = build_customer_dashboard_state(principal, base_url=base_url)
    staff_kyc_pending = bool(
        principal.has_permission("admin:portal")
        and is_staff_kyc_gate_enabled()
        and not is_staff_kyc_verified(principal)
    )
    return templates.TemplateResponse("index.html", {
        "request": request,
        "app_title": "VerifID Indonesia | Dashboard Verifikasi Identitas e-KYC",
        "engine_mode": "100% Pemrosesan Lokal (Aman & Privat)",
        "current_user": principal.to_dict(),
        "customer_dashboard": dashboard,
        "staff_kyc_pending": staff_kyc_pending,
        "notice": str(request.query_params.get("notice") or ""),
        "sample_qr_data_uri": None,
    })


@app.get("/verify/{ref_id}", response_class=HTMLResponse, name="public_verify_pass")
async def public_verify_pass(request: Request, ref_id: str):
    """Halaman bukti verifikasi publik (Zero-PII) yang terbuka saat QR Code KYC Pass atau PDF dipindai."""
    clean_ref = (ref_id or "").strip()
    row = get_record_by_request_id(clean_ref) if clean_ref else None
    if not row:
        return templates.TemplateResponse(
            "verify_public.html",
            {
                "request": request,
                "app_title": f"Bukti Verifikasi {clean_ref or '-'} | VerifID Indonesia",
                "found": False,
                "ref_id": clean_ref or "-",
                "verify_data": None,
            },
            status_code=status.HTTP_404_NOT_FOUND,
        )

    raw_status = str(row.get("status") or "").upper()
    is_approved = bool(row.get("is_approved")) or raw_status == "APPROVED"
    if is_approved:
        status_code = "APPROVED"
        status_label = "Terverifikasi Sah (KYC Pass Aktif)"
    elif "REVIEW" in raw_status:
        status_code = "MANUAL_REVIEW"
        status_label = "Dalam Tinjauan Petugas Kepatuhan"
    else:
        status_code = "REJECTED"
        status_label = "Tidak Lolos Verifikasi"

    wilayah = row.get("wilayah_dukcapil") or row.get("wilayah") or "-"
    nik_masked = row.get("nik_masked") or "-"
    timestamp_str = row.get("timestamp") or "-"
    digest_seed = f"{clean_ref}|{timestamp_str}|{row.get('nik_sha256') or nik_masked}|{status_code}"
    verification_digest = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:16].upper()
    current_verify_url = str(request.url)

    verify_data = {
        "ref_id": row.get("request_id") or clean_ref,
        "status_code": status_code,
        "raw_status": row.get("status") or status_code,
        "status_label": status_label,
        "is_approved": is_approved,
        "timestamp": timestamp_str,
        "wilayah_dukcapil": wilayah,
        "nik_masked": nik_masked,
        "holder_masked": _mask_person_name(row.get("nama")),
        "biometric_score": round(float(row.get("biometric_score") or 0.0), 1),
        "liveness_score": round(float(row.get("liveness_score") or 0.0), 1),
        "ela_score": round(float(row.get("ela_score") or 0.0), 1),
        "verification_digest": verification_digest,
        "qr_data_uri": generate_qr_base64(current_verify_url, box_size=4),
    }

    return templates.TemplateResponse("verify_public.html", {
        "request": request,
        "app_title": f"Bukti Verifikasi {verify_data['ref_id']} | VerifID Indonesia",
        "found": True,
        "ref_id": verify_data["ref_id"],
        "verify_data": verify_data,
    })


@app.get("/api/customer/dashboard")
async def api_customer_dashboard(
    request: Request,
    principal: AuthPrincipal = Depends(require_verify_submit),
):
    """Mengembalikan ringkasan status Verifikasi KYC Pass, QR publik, dan riwayat e-KYC pengguna."""
    return {
        "success": True,
        "dashboard": build_customer_dashboard_state(principal, base_url=str(request.base_url).rstrip("/")),
    }


@app.get("/api/customer/certificate/{request_id}")
async def download_customer_certificate_by_id(
    request: Request,
    request_id: str,
    principal: AuthPrincipal = Depends(require_verify_submit),
):
    """Mengunduh sertifikat audit PDF milik pengguna yang sedang login (terkunci per kepemilikan akun/NIK)."""
    row = get_record_by_request_id(request_id)
    if not row:
        raise HTTPException(status_code=404, detail="Data verifikasi tidak ditemukan.")

    user_profile = get_registered_user_by_username(principal.username) or {}
    user_nik_hash = hash_nik_value(user_profile.get("nik")) if user_profile.get("nik") else ""
    is_owner = (
        (row.get("owner_username") == principal.username)
        or (user_nik_hash and row.get("nik_sha256") == user_nik_hash)
        or principal.has_permission("records:read")
    )
    if not is_owner:
        raise HTTPException(status_code=403, detail="Akses ditolak: sertifikat ini bukan milik akun Anda.")

    pdf_data = {
        "data_ekstraksi": {
            "nama": row.get("nama") or "-",
            "nik_masked": row.get("nik_masked") or "-",
            "tanggal_lahir": row.get("tanggal_lahir") or "-",
            "alamat": row.get("alamat") or "-",
        },
        "validasi_anti_fraud": {
            "wilayah_dukcapil": row.get("wilayah_dukcapil") or "-",
            "is_region_consistent": bool(row.get("is_region_consistent")),
        },
        "biometrik_wajah": {
            "similarity_score": row.get("biometric_score") or 0.0,
            "l2_distance": row.get("l2_distance") or 0.0,
            "ktp_face_thumb": row.get("ktp_face_thumb"),
            "selfie_face_thumb": row.get("selfie_face_thumb"),
            "selfie_blink_thumb": row.get("selfie_blink_thumb"),
            "selfie_mouth_thumb": row.get("selfie_mouth_thumb"),
            "is_match": bool(row.get("is_approved")),
        },
    }
    verify_url = str(request.url_for("public_verify_pass", ref_id=request_id))
    pdf_bytes = generate_audit_certificate_pdf(pdf_data, request_id, verify_url=verify_url)
    filename = f"Sertifikat_Audit_eKYC_{request_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _post_login_redirect_target(principal: AuthPrincipal) -> str:
    """Menentukan halaman tujuan login sesuai role RBAC dan status verifikasi KYC staf."""
    if not principal.has_permission("admin:portal"):
        return "/"
    if is_staff_kyc_gate_enabled() and not is_staff_kyc_verified(principal):
        return "/?notice=staff_kyc_required"
    return "/admin"


@app.get("/login", response_class=HTMLResponse)
async def login_page(
    request: Request,
    authorization: Optional[str] = Header(None),
    ekyc_admin_session: Optional[str] = Cookie(None),
):
    """Halaman Login Portal e-KYC (Nasabah & Staf Kepatuhan Bank / Local RBAC / Entra ID)."""
    principal = resolve_principal_from_request(
        secret=ADMIN_SECRET,
        authorization=authorization,
        session_cookie=ekyc_admin_session,
    )
    if principal is not None:
        return RedirectResponse(url=_post_login_redirect_target(principal), status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/api/auth/login")
async def api_auth_login(payload: Dict[str, Any] = Body(...)):
    """Autentikasi RBAC Lokal (menghasilkan cookie sesi terenkripsi dengan role)."""
    settings = get_auth_settings()
    if settings["auth_provider"] == "entra_id":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mode AUTH_PROVIDER=entra_id aktif: silakan autentikasi dengan Bearer JWT Microsoft Entra ID.",
        )

    u = str(payload.get("username", "")).strip()
    p = str(payload.get("password", "")).strip()
    principal = authenticate_local_credentials(
        username=u,
        password=p,
        default_admin_user=ADMIN_USERNAME,
        default_admin_pass=ADMIN_PASSWORD,
    )
    if principal is not None:
        tok = create_admin_token(principal.username, role=principal.role)
        redirect_url = _post_login_redirect_target(principal)
        resp = JSONResponse(
            content={
                "success": True,
                "message": "Login berhasil.",
                "user": principal.to_dict(),
                "redirect_url": redirect_url,
            }
        )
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


@app.post("/api/auth/register")
async def api_auth_register(payload: Dict[str, Any] = Body(...)):
    """Pendaftaran akun nasabah baru (role terkunci ke applicant) dan auto-login."""
    settings = get_auth_settings()
    if settings["auth_provider"] == "entra_id":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mode AUTH_PROVIDER=entra_id aktif: registrasi dilakukan melalui Microsoft Entra ID.",
        )

    u = str(payload.get("username", "")).strip()
    p = str(payload.get("password", "")).strip()
    full_name = str(payload.get("full_name", "")).strip()
    nik = str(payload.get("nik", "")).strip()

    try:
        principal = register_local_applicant(
            username=u,
            password=p,
            full_name=full_name,
            default_admin_user=ADMIN_USERNAME,
            default_admin_pass=ADMIN_PASSWORD,
            nik=nik,
        )
    except ValueError as e:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"success": False, "message": str(e)},
        )

    user_dict = principal.to_dict()
    user_dict["nik_masked"] = mask_nik_value(nik)
    tok = create_admin_token(principal.username, role=principal.role)
    resp = JSONResponse(
        content={
            "success": True,
            "message": "Akun nasabah berhasil dibuat.",
            "user": user_dict,
            "redirect_url": "/",
        }
    )
    resp.set_cookie(
        key="ekyc_admin_session",
        value=tok,
        httponly=True,
        max_age=12 * 3600,
        samesite="lax",
    )
    return resp


@app.get("/api/public/nik-region")
async def api_public_nik_region(prefix: str = ""):
    """Deteksi otomatis Provinsi, Kabupaten/Kota, dan Kecamatan Kemendagri dari >= 6 digit awal NIK."""
    digits = "".join(c for c in str(prefix or "").strip() if c.isdigit())
    if len(digits) < 6:
        return {
            "valid": False,
            "prefix": digits,
            "provinsi": None,
            "kabupaten_kota": None,
            "kecamatan": None,
            "formatted_region": None,
            "message": "Masukkan minimal 6 digit awal NIK.",
        }
    reg = parse_nik_region(digits[:6])
    is_valid = bool(reg.get("is_region_valid"))
    return {
        "valid": is_valid,
        "prefix": digits[:6],
        "provinsi": reg.get("provinsi") if is_valid else None,
        "kabupaten_kota": reg.get("kabupaten_kota") if is_valid else None,
        "kecamatan": reg.get("kecamatan") if is_valid else None,
        "formatted_region": reg.get("formatted_region") if is_valid else None,
        "message": reg.get("formatted_region") if is_valid else "Kode wilayah Kemendagri tidak terdaftar.",
    }


@app.get("/api/auth/me")
async def api_auth_me(
    authorization: Optional[str] = Header(None),
    ekyc_admin_session: Optional[str] = Cookie(None),
):
    """Mengembalikan identitas & role RBAC pengguna yang sedang aktif."""
    principal = resolve_principal_from_request(
        secret=ADMIN_SECRET,
        authorization=authorization,
        session_cookie=ekyc_admin_session,
    )
    if principal is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Belum terautentikasi.")
    user_info = principal.to_dict()
    user_info["staff_kyc_gate_enabled"] = is_staff_kyc_gate_enabled()
    user_info["is_kyc_verified"] = is_staff_kyc_verified(principal)
    return {"success": True, "user": user_info}


@app.get("/api/auth/entra/config")
async def api_auth_entra_config():
    """Mengembalikan status konfigurasi Microsoft Entra ID OIDC non-rahasia."""
    settings = get_auth_settings()
    return {
        "auth_provider": settings["auth_provider"],
        "entra_configured": settings["entra_configured"],
        "supported_roles": [r.value for r in Role],
    }


@app.get("/api/auth/logout")
async def api_auth_logout():
    """Logout sesi staf dan kembali ke halaman login."""
    resp = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    resp.delete_cookie("ekyc_admin_session")
    return resp


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(
    request: Request,
    authorization: Optional[str] = Header(None),
    ekyc_admin_session: Optional[str] = Cookie(None),
):
    """Halaman Portal Dashboard Reviewer / Staf Kepatuhan Bank (/admin) (Wajib Role Staf)."""
    principal = resolve_principal_from_request(
        secret=ADMIN_SECRET,
        authorization=authorization,
        session_cookie=ekyc_admin_session,
    )
    if principal is None or not principal.has_permission("admin:portal"):
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    if is_staff_kyc_gate_enabled() and not is_staff_kyc_verified(principal):
        return RedirectResponse(url="/?notice=staff_kyc_required", status_code=status.HTTP_303_SEE_OTHER)

    return templates.TemplateResponse("admin.html", {
        "request": request,
        "app_title": "VerifID Indonesia | Portal Kepatuhan & Audit e-KYC",
        "system_status": "ONLINE - FaceNet CUDA Active"
    })


@app.post("/api/liveness/probe")
async def liveness_probe_endpoint(
    file: UploadFile = File(...),
    stage: str = Form("neutral"),
    neutral_ear: Optional[float] = Form(None),
    neutral_mar: Optional[float] = Form(None),
    neutral_blink: Optional[float] = Form(None),
    neutral_jaw: Optional[float] = Form(None),
    neutral_smile: Optional[float] = Form(None),
    principal: AuthPrincipal = Depends(require_verify_submit),
):
    """Endpoint ringan real-time untuk mengecek landmark kedipan & buka mulut via MediaPipe."""
    raw_bytes = await file.read()
    res = await asyncio.to_thread(
        evaluate_liveness_probe_bytes,
        raw_bytes,
        stage,
        neutral_ear,
        neutral_mar,
        neutral_blink,
        neutral_jaw,
        neutral_smile,
    )
    return {"success": True, **res}


@app.post("/api/verify")
async def verify_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    selfie: Optional[UploadFile] = File(None),
    selfie_blink: Optional[UploadFile] = File(None),
    selfie_mouth: Optional[UploadFile] = File(None),
    principal: AuthPrincipal = Depends(require_verify_submit),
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

    logger.info(f"[{request_id}] Menerima verifikasi KTP oleh '{principal.username}' ({principal.role}): {file.filename} (Ada Selfie Netral: {selfie is not None}, Blink: {selfie_blink is not None}, Mouth: {selfie_mouth is not None})")

    user_profile = get_registered_user_by_username(principal.username) or {}
    account_nik = user_profile.get("nik")
    is_staff_account = principal.role in STAFF_PORTAL_ROLES
    kyc_scope = "staff" if is_staff_account else "applicant"
    if has_approved_kyc(
        username=principal.username,
        nik=None if is_staff_account else account_nik,
        scope="all" if is_staff_account else "applicant",
    ):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "status_code": 409,
                "success": False,
                "code": "ALREADY_APPROVED",
                "request_id": request_id,
                "timestamp": timestamp,
                "message": "Akun atau NIK Anda sudah berstatus APPROVED. Pengajuan verifikasi ganda tidak diperbolehkan.",
                "data": None,
            },
        )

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
        decision_tier = anti_fraud.get("decision_tier")
        review_reasons = anti_fraud.get("review_reasons") or []
        is_overall_valid = anti_fraud.get("is_overall_valid", False)
        is_nik_valid = anti_fraud.get("is_nik_valid", False)
        biometrik = result.get("biometrik_wajah") or {}
        data_eks = result.get("data_ekstraksi") or {}
        quality_gate = anti_fraud.get("quality_gate") or {}
        telemetry = result.get("telemetry") or {}

        ocr_nik_digits = "".join(ch for ch in str(data_eks.get("nik") or "") if ch.isdigit())
        if len(ocr_nik_digits) == 16 and has_approved_kyc(username=None, nik=ocr_nik_digits, scope=kyc_scope):
            dup_message = (
                "NIK pada foto KTP ini sudah dipakai verifikasi staf aktif pada akun petugas lain."
                if is_staff_account
                else "NIK pada foto KTP ini sudah berstatus APPROVED pada akun pengguna lain. Kebijakan 1 KTP untuk 1 akun pengguna melarang verifikasi ganda."
            )
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={
                    "status_code": 409,
                    "success": False,
                    "code": "ALREADY_APPROVED",
                    "request_id": request_id,
                    "timestamp": timestamp,
                    "latency_ms": latency_ms,
                    "message": dup_message,
                    "data": None,
                },
            )

        nik_account_mismatch = bool(account_nik and ocr_nik_digits and ocr_nik_digits != account_nik)
        if account_nik:
            anti_fraud["nik_account_match"] = not nik_account_mismatch
            if nik_account_mismatch:
                anti_fraud.setdefault("hard_failures", []).append("NIK_ACCOUNT_MISMATCH")
                anti_fraud["is_overall_valid"] = False
                anti_fraud["decision_tier"] = "REJECTED"
                is_overall_valid = False
                decision_tier = "REJECTED"

        # Evaluasi Alasan Status (APPROVED vs MANUAL_REVIEW vs REJECTED)
        liveness_data = biometrik.get("liveness") or {}
        is_live = liveness_data.get("is_live", True)
        liveness_score = liveness_data.get("liveness_score", 98.0)

        ela_data = anti_fraud.get("ela_forensik") or {}
        is_tampered = ela_data.get("is_tampered", False)
        ela_score = ela_data.get("integrity_score", 96.0)

        if nik_account_mismatch:
            message = "Penolakan Keamanan (NIK_ACCOUNT_MISMATCH): NIK pada foto KTP berbeda dengan NIK 16-digit yang terdaftar pada akun Anda."
            audit_status = "REJECTED (NIK_ACCOUNT_MISMATCH)"
            decision_tier = "REJECTED"
        elif is_overall_valid or decision_tier == "APPROVED":
            message = "Identitas berhasil diverifikasi: NIK konsisten, kualitas citra baik, biometrik cocok, liveness terverifikasi, dan integritas dokumen sah."
            audit_status = "APPROVED"
            decision_tier = "APPROVED"
        elif decision_tier == "MANUAL_REVIEW":
            reason_summary = "; ".join(review_reasons) if review_reasons else "Indikator berada di zona abu-abu."
            message = f"Perlu Tinjauan Manual Petugas (MANUAL REVIEW): {reason_summary}"
            audit_status = "MANUAL_REVIEW"
        elif is_tampered:
            message = "Peringatan Forensik ELA: Terdeteksi ketidakkonsistenan piksel kompresi (diduga manipulasi Photoshop / software editan)."
            audit_status = "REJECTED (Tampered Document)"
            decision_tier = "REJECTED"
        elif not is_nik_valid:
            message = "Data tidak sesuai: Terdeteksi ketidaksesuaian nomor NIK dengan tanggal lahir."
            audit_status = "REJECTED (NIK Mismatch)"
            decision_tier = "REJECTED"
        elif not anti_fraud.get("is_region_consistent", True):
            message = anti_fraud.get("keterangan_wilayah") or "Anomali wilayah Dukcapil: kode provinsi/kabupaten NIK tidak cocok dengan fisik KTP."
            audit_status = "REJECTED (Region Mismatch)"
            decision_tier = "REJECTED"
        elif not is_live:
            message = liveness_data.get("keterangan") or "Peringatan Anti-Spoofing: Wajah tidak memenuhi kriteria liveness (diduga foto layar HP atau kertas)."
            audit_status = "REJECTED (Spoofing Detected)"
            decision_tier = "REJECTED"
        elif biometrik.get("is_match") is False:
            message = "Biometrik tidak cocok: Wajah pada selfie tidak sesuai dengan pasfoto KTP."
            audit_status = "REJECTED (Biometric Fraud)"
            decision_tier = "REJECTED"
        else:
            message = "Verifikasi belum dapat dikonfirmasi secara lengkap."
            audit_status = "MANUAL_REVIEW"
            decision_tier = "MANUAL_REVIEW"

        # Jalankan Hermes Diagnostic & Investigation Agent otomatis untuk kasus MANUAL_REVIEW / REJECTED
        diagnostic_report = None
        if decision_tier in ("MANUAL_REVIEW", "REJECTED"):
            try:
                diagnostic_report = await asyncio.to_thread(
                    run_hermes_diagnosis,
                    kyc_result=result,
                    decision_tier=decision_tier,
                    audit_status=audit_status,
                    request_id=request_id,
                )
            except Exception as diag_err:
                logger.warning(f"[{request_id}] Hermes Diagnostic Agent gagal: {diag_err}")

        # Simpan secara PERSISTEN ke Database MySQL / SQLite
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
            "quality_gate": quality_gate,
            "telemetry": telemetry,
            "diagnostic_report": diagnostic_report,
            "owner_username": principal.username,
            "owner_role": principal.role.value,
            "nik_sha256": hash_nik_value(ocr_nik_digits or account_nik),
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
                "decision_tier": decision_tier,
                "status": audit_status,
                "code": "NIK_ACCOUNT_MISMATCH" if nik_account_mismatch else decision_tier,
                "message": message,
                "quality_gate": quality_gate,
                "telemetry": telemetry,
                "diagnostic_report": diagnostic_report,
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
async def download_certificate_post(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    principal: AuthPrincipal = Depends(require_verify_submit),
):
    """Menghasilkan berkas PDF Sertifikat Audit Resmi e-KYC dari data verifikasi."""
    try:
        kyc_data = payload.get("data") or payload
        request_id = payload.get("request_id") or f"KYC-{uuid.uuid4().hex[:8].upper()}"
        verify_url = str(request.url_for("public_verify_pass", ref_id=request_id))

        pdf_bytes = generate_audit_certificate_pdf(kyc_data, request_id, verify_url=verify_url)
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
async def download_certificate_by_id(
    request: Request,
    request_id: str,
    principal: AuthPrincipal = Depends(require_records_read),
):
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

    verify_url = str(request.url_for("public_verify_pass", ref_id=request_id))
    pdf_bytes = generate_audit_certificate_pdf(pdf_data, request_id, verify_url=verify_url)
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
async def get_admin_records(principal: AuthPrincipal = Depends(require_records_read)):
    """Mengambil riwayat transaksi verifikasi e-KYC dari database MySQL (Role: Reviewer / Compliance / Admin)."""
    records = get_audit_records(limit=100)
    return {"success": True, "count": len(records), "records": records}


@app.get("/api/admin/metrics")
async def get_admin_metrics(principal: AuthPrincipal = Depends(require_metrics_read)):
    """Mengambil metrik kepatuhan dan anti-fraud langsung dari database MySQL (Role: Reviewer / Compliance / Admin)."""
    metrics = get_compliance_metrics()
    return metrics


@app.get("/api/admin/providers/status")
async def get_admin_providers_status(principal: AuthPrincipal = Depends(require_providers_read)):
    """Mengembalikan status aktif Auth, LLM, OCR, & Hermes Provider Pattern."""
    return {"success": True, "providers": get_provider_registry_status()}


@app.get("/api/admin/export-csv")
async def export_admin_csv(principal: AuthPrincipal = Depends(require_csv_export)):
    """Mengekspor seluruh riwayat audit transaksi ke file CSV untuk Excel (Role: Compliance / Admin)."""
    csv_content = export_audit_records_to_csv()
    filename = f"Rekap_Audit_eKYC_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


@app.post("/api/admin/records/{request_id}/diagnose")
async def diagnose_audit_record(request_id: str, principal: AuthPrincipal = Depends(require_diagnose)):
    """Menjalankan ulang Hermes Diagnostic & Investigation Agent pada record audit (Role: Reviewer / Compliance / Admin)."""
    cached = next((item for item in AUDIT_LOGS if item["request_id"] == request_id), None)
    if cached and cached.get("full_result"):
        kyc_res = cached["full_result"]
        status_str = cached.get("status")
        tier = (kyc_res.get("validasi_anti_fraud") or {}).get("decision_tier")
    else:
        row = get_record_by_request_id(request_id)
        if not row:
            raise HTTPException(status_code=404, detail="Data audit tidak ditemukan.")
        kyc_res = build_kyc_result_from_audit_row(row)
        status_str = row.get("status")
        tier = (kyc_res.get("validasi_anti_fraud") or {}).get("decision_tier")

    report = await asyncio.to_thread(
        run_hermes_diagnosis,
        kyc_result=kyc_res,
        decision_tier=tier,
        audit_status=status_str,
        request_id=request_id,
    )
    save_diagnostic_report(request_id, report)
    if cached is not None:
        cached["diagnostic_report"] = report
    return {"success": True, "request_id": request_id, "diagnostic_report": report}


@app.post("/api/admin/records/{request_id}/review")
async def review_audit_record(
    request_id: str,
    background_tasks: BackgroundTasks,
    payload: Dict[str, Any] = Body(...),
    principal: AuthPrincipal = Depends(require_reviewer),
):
    """Menyimpan keputusan Manual Review staf kepatuhan (APPROVED / REJECTED) dan memicu webhook Core Banking (Role: Reviewer / Admin)."""
    decision = str(payload.get("decision", "")).strip().upper()
    notes = str(payload.get("notes", "")).strip()
    if decision not in ("APPROVED", "REJECTED"):
        raise HTTPException(status_code=400, detail="Parameter 'decision' wajib bernilai 'APPROVED' atau 'REJECTED'.")

    updated = update_audit_review_decision(
        request_id=request_id,
        decision=decision,
        reviewer=principal.username,
        notes=notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Data audit tidak ditemukan.")

    for item in AUDIT_LOGS:
        if item.get("request_id") == request_id:
            item["status"] = updated["status"]
            item["is_approved"] = updated["is_approved"]
            item["message"] = updated["message"]
            item["reviewed_by"] = updated.get("reviewed_by")
            item["reviewed_at"] = updated.get("reviewed_at")
            item["reviewer_notes"] = updated.get("reviewer_notes")
            break

    try:
        webhook_entry = dict(updated, wilayah_dukcapil=updated.get("wilayah", "-"))
        background_tasks.add_task(dispatch_core_banking_webhook, webhook_entry)
    except Exception as we:
        logger.warning(f"Gagal dispatch webhook pasca manual review {request_id}: {we}")

    return {"success": True, "record": updated}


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
async def get_admin_webhook_logs(principal: AuthPrincipal = Depends(require_webhook_logs)):
    """Mengambil riwayat pengiriman Webhook ke Core Banking (Role: Compliance / Admin)."""
    logs = get_recent_webhook_logs(15)
    return {"success": True, "logs": logs}


@app.get("/api/admin/webhook-config")
async def get_webhook_config_endpoint(principal: AuthPrincipal = Depends(require_system_admin)):
    """Mengambil URL Webhook aktif saat ini (Role: System Admin)."""
    return {"success": True, "webhook_url": get_configured_webhook_url()}


@app.post("/api/admin/webhook-config")
async def set_webhook_config_endpoint(payload: Dict[str, Any] = Body(...), principal: AuthPrincipal = Depends(require_system_admin)):
    """Menyimpan atau mengganti URL Webhook eksternal (Role: System Admin)."""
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
@app.post("/api/customer/chat/rag")
async def customer_chat_rag_endpoint(payload: Dict[str, Any] = Body(...), principal: AuthPrincipal = Depends(require_verify_submit)):
    """
    Endpoint RAG Asisten Pengguna Terbatas (Semua akun login, Zero Cross-User PII):
    Hanya melayani tanya-jawab panduan/regulasi POJK & UU PDP serta cek status pengajuan akun sendiri.
    """
    query = str(payload.get("message", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pesan pertanyaan tidak boleh kosong.")

    history = payload.get("history") or []
    result = await asyncio.to_thread(
        ask_customer_assistant,
        query=query,
        chat_history=history,
        principal=principal,
    )
    return {"success": True, "data": result}


@app.post("/api/chat/rag")
async def chat_rag_endpoint(payload: Dict[str, Any] = Body(...), principal: AuthPrincipal = Depends(require_rag_query)):
    """
    Endpoint RAG Chatbot untuk Asisten Kepatuhan Bank (Role: Compliance Officer / System Admin):
    Menjawab pertanyaan staf (mendukung bahasa santai & riwayat percakapan) serta safe agent tools berbasis RBAC.
    """
    query = str(payload.get("message", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pesan pertanyaan tidak boleh kosong.")

    history = payload.get("history") or []
    auto_execute = bool(payload.get("auto_execute", False))
    result = await asyncio.to_thread(
        ask_compliance_copilot,
        query=query,
        chat_history=history,
        principal=principal,
        auto_execute=auto_execute,
    )
    return {"success": True, "data": result}


@app.get("/api/admin/knowledge-base/documents")
async def get_knowledge_documents(principal: AuthPrincipal = Depends(require_knowledge_read)):
    """Mengambil daftar dokumen yang diindeks dalam RAG Knowledge Base (Role: Compliance / Admin)."""
    docs = get_knowledge_base_files()
    return {"success": True, "count": len(docs), "documents": docs}


@app.get("/api/admin/knowledge-base/download/{filename}")
async def download_knowledge_document(filename: str, principal: AuthPrincipal = Depends(require_knowledge_read)):
    """Mengunduh atau membaca langsung berkas PDF / dokumen dari Knowledge Base (Role: Compliance / Admin)."""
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
async def upload_knowledge_document(file: UploadFile = File(...), principal: AuthPrincipal = Depends(require_knowledge_write)):
    """Mengunggah dokumen PDF / Markdown baru dan melakukan auto-reindexing Knowledge Base (Role: Compliance / Admin)."""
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
        "message": f"Dokumen '{clean_name}' berhasil diunggah dan langsung diindeks ke basis pengetahuan kepatuhan."
    }


@app.get("/api/admin/users")
async def list_admin_users(principal: AuthPrincipal = Depends(require_users_manage)):
    """Mengambil daftar akun terdaftar (database) & akun bawaan (.env) (Khusus System Admin)."""
    registered = list_registered_users()
    system_accounts = list_env_accounts_summary(ADMIN_USERNAME, ADMIN_PASSWORD)
    return {
        "success": True,
        "system_accounts": system_accounts,
        "registered_users": registered,
        "available_roles": [r.value for r in Role],
    }


@app.post("/api/admin/users/{username}/access")
async def update_admin_user_access(
    username: str,
    payload: Dict[str, Any] = Body(...),
    principal: AuthPrincipal = Depends(require_users_manage),
):
    """Mengubah role (applicant/kyc_reviewer/compliance_officer/system_admin) atau status aktif user terdaftar."""
    role_raw = payload.get("role")
    is_active_raw = payload.get("is_active")
    role_val = str(role_raw).strip() if role_raw is not None else None
    is_active_val = bool(is_active_raw) if is_active_raw is not None else None

    env_usernames = {acc["username"] for acc in list_env_accounts_summary(ADMIN_USERNAME, ADMIN_PASSWORD)}
    if username.strip() in env_usernames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Akun bawaan .env dikelola lewat konfigurasi environment server.",
        )

    try:
        updated = update_registered_user_access(
            username=username,
            role=role_val,
            is_active=is_active_val,
        )
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err))

    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Akun pengguna tidak ditemukan.")
    return {"success": True, "user": updated}


# Alias kompatibilitas
@app.post("/api/v1/verify-ktp")
async def verify_ktp_alias(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    selfie: Optional[UploadFile] = File(None),
    selfie_blink: Optional[UploadFile] = File(None),
    selfie_mouth: Optional[UploadFile] = File(None),
    principal: AuthPrincipal = Depends(require_verify_submit),
):
    return await verify_endpoint(
        background_tasks=background_tasks,
        file=file,
        selfie=selfie,
        selfie_blink=selfie_blink,
        selfie_mouth=selfie_mouth,
        principal=principal,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
