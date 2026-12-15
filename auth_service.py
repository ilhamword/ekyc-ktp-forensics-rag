"""
Enterprise Authentication & 4-Role RBAC Service
Mendukung pola Dual Auth Provider:
1. `local` / `hybrid`: Signed HMAC-SHA256 session cookie dengan 4 role RBAC.
2. `entra_id` / `hybrid`: Validasi JWT OIDC & JWKS resmi Microsoft Entra ID
   (menggunakan PyJWT + RS256 public key discovery + mapping App Roles).

4 Role RBAC:
- applicant          : Portal publik nasabah (/api/verify, download sertifikat milik sendiri)
- kyc_reviewer       : Akses /admin, audit records, metrics, diagnosa Hermes, & keputusan MANUAL_REVIEW
- compliance_officer : Akses /admin, RAG Compliance Copilot, Knowledge Base, CSV export, & webhook logs
- system_admin       : Akses penuh termasuk konfigurasi webhook & status/switching provider
"""

from __future__ import annotations

import os
import hmac
import time
import hashlib
import logging
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set

import jwt
from dotenv import load_dotenv
from fastapi import Cookie, Header, HTTPException, status

import dukcapil_wilayah
import ekyc_database

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

logger = logging.getLogger("eKYC-Auth-RBAC")


class Role(str, Enum):
    APPLICANT = "applicant"
    KYC_REVIEWER = "kyc_reviewer"
    COMPLIANCE_OFFICER = "compliance_officer"
    SYSTEM_ADMIN = "system_admin"


STAFF_PORTAL_ROLES: Set[Role] = {
    Role.KYC_REVIEWER,
    Role.COMPLIANCE_OFFICER,
    Role.SYSTEM_ADMIN,
}

PERMISSION_MATRIX: Dict[str, Set[Role]] = {
    "verify:submit": {Role.APPLICANT, Role.KYC_REVIEWER, Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "admin:portal": STAFF_PORTAL_ROLES,
    "records:read": STAFF_PORTAL_ROLES,
    "metrics:read": STAFF_PORTAL_ROLES,
    "records:diagnose": STAFF_PORTAL_ROLES,
    "records:review": {Role.KYC_REVIEWER, Role.SYSTEM_ADMIN},
    "rag:query": {Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "knowledge:read": {Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "knowledge:write": {Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "records:export_csv": {Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "webhook:read_logs": {Role.COMPLIANCE_OFFICER, Role.SYSTEM_ADMIN},
    "webhook:configure": {Role.SYSTEM_ADMIN},
    "providers:read": STAFF_PORTAL_ROLES,
    "providers:configure": {Role.SYSTEM_ADMIN},
    "users:manage": {Role.SYSTEM_ADMIN},
}

_ENTRA_ROLE_MAP: Dict[str, Role] = {
    "applicant": Role.APPLICANT,
    "kyc.applicant": Role.APPLICANT,
    "kyc_reviewer": Role.KYC_REVIEWER,
    "kyc.reviewer": Role.KYC_REVIEWER,
    "reviewer": Role.KYC_REVIEWER,
    "compliance_officer": Role.COMPLIANCE_OFFICER,
    "compliance.officer": Role.COMPLIANCE_OFFICER,
    "compliance_analyst": Role.COMPLIANCE_OFFICER,
    "system_admin": Role.SYSTEM_ADMIN,
    "system.admin": Role.SYSTEM_ADMIN,
    "admin": Role.SYSTEM_ADMIN,
}

_JWKS_CLIENTS: Dict[str, jwt.PyJWKClient] = {}


@dataclass
class AuthPrincipal:
    username: str
    role: Role
    auth_provider: str
    email: Optional[str] = None
    subject: Optional[str] = None
    tenant_id: Optional[str] = None

    def has_permission(self, permission: str) -> bool:
        allowed = PERMISSION_MATRIX.get(permission, set())
        return self.role in allowed

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["role"] = self.role.value
        d["permissions"] = sorted(
            perm for perm, roles in PERMISSION_MATRIX.items() if self.role in roles
        )
        return d


def get_auth_settings() -> Dict[str, Any]:
    """Membaca konfigurasi auth lokal & Microsoft Entra ID secara dinamis dari env."""
    provider = (os.getenv("AUTH_PROVIDER") or "hybrid").strip().lower()
    if provider not in ("local", "entra_id", "hybrid"):
        provider = "hybrid"

    tenant_id = (os.getenv("AZURE_TENANT_ID") or "").strip()
    client_id = (os.getenv("AZURE_CLIENT_ID") or "").strip()
    audience = (os.getenv("AZURE_AUDIENCE") or client_id).strip()
    issuer = (
        os.getenv("AZURE_ENTRA_ISSUER")
        or (f"https://login.microsoftonline.com/{tenant_id}/v2.0" if tenant_id else "")
    ).strip()
    jwks_url = (
        os.getenv("AZURE_JWKS_URL")
        or (f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys" if tenant_id else "")
    ).strip()

    return {
        "auth_provider": provider,
        "entra_configured": bool(tenant_id and client_id),
        "tenant_id": tenant_id,
        "client_id": client_id,
        "audience": audience,
        "issuer": issuer,
        "jwks_url": jwks_url,
    }


def _get_local_users(
    default_admin_user: str,
    default_admin_pass: str,
) -> Dict[str, tuple[str, Role]]:
    """
    Menyusun akun lokal dari environment variable:
    - ADMIN_USERNAME / ADMIN_PASSWORD -> system_admin
    - REVIEWER_USERNAME / REVIEWER_PASSWORD -> kyc_reviewer (aktif bila password diisi)
    - COMPLIANCE_USERNAME / COMPLIANCE_PASSWORD -> compliance_officer (aktif bila password diisi)
    - APPLICANT_USERNAME / APPLICANT_PASSWORD -> applicant (aktif bila password diisi)
    """
    users: Dict[str, tuple[str, Role]] = {}
    adm_u = (os.getenv("ADMIN_USERNAME") or default_admin_user).strip()
    adm_p = (os.getenv("ADMIN_PASSWORD") or default_admin_pass).strip()
    if adm_u and adm_p:
        users[adm_u] = (adm_p, Role.SYSTEM_ADMIN)

    role_env_specs = [
        ("REVIEWER_USERNAME", "REVIEWER_PASSWORD", Role.KYC_REVIEWER),
        ("COMPLIANCE_USERNAME", "COMPLIANCE_PASSWORD", Role.COMPLIANCE_OFFICER),
        ("APPLICANT_USERNAME", "APPLICANT_PASSWORD", Role.APPLICANT),
    ]
    for u_key, p_key, role in role_env_specs:
        u_val = (os.getenv(u_key) or "").strip()
        p_val = (os.getenv(p_key) or "").strip()
        if u_val and p_val:
            users[u_val] = (p_val, role)

    return users


def list_env_accounts_summary(
    default_admin_user: str,
    default_admin_pass: str,
) -> List[Dict[str, Any]]:
    """Mengembalikan ringkasan akun bawaan .env tanpa menyertakan kata sandi."""
    users = _get_local_users(default_admin_user, default_admin_pass)
    return [
        {
            "username": uname,
            "full_name": "Akun Bawaan Konfigurasi",
            "role": role.value,
            "is_active": True,
            "source": "env",
        }
        for uname, (_, role) in users.items()
    ]


def authenticate_local_credentials(
    username: str,
    password: str,
    default_admin_user: str,
    default_admin_pass: str,
) -> Optional[AuthPrincipal]:
    """Memverifikasi kredensial lokal (.env staff/applicant atau user terdaftar di database)."""
    u = str(username or "").strip()
    p = str(password or "").strip()
    users = _get_local_users(default_admin_user, default_admin_pass)
    if u in users:
        expected_pw, role = users[u]
        if hmac.compare_digest(p.encode("utf-8"), expected_pw.encode("utf-8")):
            return AuthPrincipal(
                username=u,
                role=role,
                auth_provider="local",
                subject=f"local:{u}",
            )
        return None

    reg = ekyc_database.verify_registered_user(u, p)
    if reg is not None:
        try:
            reg_role = Role(str(reg.get("role") or Role.APPLICANT.value))
        except ValueError:
            reg_role = Role.APPLICANT
        return AuthPrincipal(
            username=reg["username"],
            role=reg_role,
            auth_provider="local",
            subject=f"registered:{reg['username']}",
        )
    return None


def register_local_applicant(
    username: str,
    password: str,
    full_name: str,
    default_admin_user: str,
    default_admin_pass: str,
    nik: str = "",
) -> AuthPrincipal:
    """Mendaftarkan akun nasabah baru (`applicant`) dengan NIK 16-digit valid Kemendagri & unik di database."""
    import re as _re

    clean_name = str(full_name or "").strip()
    if len(clean_name) < 2:
        raise ValueError("Nama lengkap wajib diisi (minimal 2 karakter).")

    clean_u = str(username or "").strip()
    if not _re.match(r"^[a-zA-Z0-9_.@+\-]{3,64}$", clean_u):
        raise ValueError("Email atau username harus 3-64 karakter (huruf, angka, @, _, ., atau -).")
    if len(str(password or "")) < 6:
        raise ValueError("Kata sandi minimal 6 karakter.")

    nik_check = dukcapil_wilayah.validate_nik_structure(nik)
    if not nik_check.get("is_valid"):
        raise ValueError(str(nik_check.get("reason") or "NIK 16 digit tidak valid."))

    reserved = _get_local_users(default_admin_user, default_admin_pass)
    if clean_u in reserved:
        raise ValueError("Username sudah dipakai oleh akun sistem.")

    if ekyc_database.has_approved_kyc(nik=nik_check["nik"], scope="applicant"):
        raise ValueError("NIK sudah terdaftar dan terverifikasi pada akun pengguna lain.")

    created = ekyc_database.create_applicant_user(
        clean_u,
        password,
        full_name=clean_name,
        nik=nik_check["nik"],
    )
    return AuthPrincipal(
        username=created["username"],
        role=Role.APPLICANT,
        auth_provider="local",
        subject=f"registered:{created['username']}",
    )


def create_local_session_token(
    username: str,
    role: Role | str,
    secret: str,
) -> str:
    """Menghasilkan cookie sesi HMAC-SHA256 berformat `username:role:ts:sig`."""
    role_val = role.value if isinstance(role, Role) else str(role)
    ts = str(int(time.time()))
    raw = f"{username}:{role_val}:{ts}"
    sig = hmac.new(secret.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}:{sig}"


def parse_local_session_token(
    token: Optional[str],
    secret: str,
    max_age_sec: int = 12 * 3600,
) -> Optional[AuthPrincipal]:
    """
    Memvalidasi token sesi lokal:
    - Format v2: `username:role:ts:sig`
    - Kompatibilitas v1: `username:ts:sig` (dianggap `system_admin`)
    """
    if not token or ":" not in token:
        return None
    parts = token.split(":")
    if len(parts) == 4:
        user, role_str, ts, sig = parts
        raw = f"{user}:{role_str}:{ts}"
    elif len(parts) == 3:
        user, ts, sig = parts
        role_str = Role.SYSTEM_ADMIN.value
        raw = f"{user}:{ts}"
    else:
        return None

    expected = hmac.new(secret.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        if time.time() - int(ts) > max_age_sec:
            return None
        role = Role(role_str)
    except ValueError:
        return None

    return AuthPrincipal(
        username=user,
        role=role,
        auth_provider="local",
        subject=f"local:{user}",
    )


def map_entra_roles(claims: Dict[str, Any]) -> Role:
    """Memetakan claim `roles` / `scp` dari token Microsoft Entra ID ke 4 Role e-KYC."""
    raw_roles = claims.get("roles") or []
    if isinstance(raw_roles, str):
        raw_roles = [raw_roles]

    priority = [Role.SYSTEM_ADMIN, Role.COMPLIANCE_OFFICER, Role.KYC_REVIEWER, Role.APPLICANT]
    mapped: Set[Role] = set()
    for r in raw_roles:
        norm = str(r).strip().lower()
        if norm in _ENTRA_ROLE_MAP:
            mapped.add(_ENTRA_ROLE_MAP[norm])

    for p in priority:
        if p in mapped:
            return p
    return Role.APPLICANT


def _get_jwks_client(jwks_url: str) -> jwt.PyJWKClient:
    if jwks_url not in _JWKS_CLIENTS:
        _JWKS_CLIENTS[jwks_url] = jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)
    return _JWKS_CLIENTS[jwks_url]


def verify_entra_id_jwt(bearer_token: str) -> AuthPrincipal:
    """
    Memvalidasi JWT Microsoft Entra ID (RS256 via JWKS, audience, issuer, exp)
    dan mengembalikan AuthPrincipal dengan role RBAC terpetakan.
    """
    settings = get_auth_settings()
    if not settings["entra_configured"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Microsoft Entra ID belum dikonfigurasi (AZURE_TENANT_ID / AZURE_CLIENT_ID kosong).",
        )

    try:
        jwks_client = _get_jwks_client(settings["jwks_url"])
        signing_key = jwks_client.get_signing_key_from_jwt(bearer_token)
        claims = jwt.decode(
            bearer_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=settings["audience"],
            issuer=settings["issuer"],
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWTError as exc:
        logger.warning("Validasi token Entra ID gagal: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Token Microsoft Entra ID tidak valid atau kedaluwarsa: {exc}",
        )
    except Exception as exc:
        logger.warning("Gagal mengambil JWKS Entra ID: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Layanan JWKS Microsoft Entra ID tidak dapat dijangkau: {exc}",
        )

    role = map_entra_roles(claims)
    username = (
        claims.get("preferred_username")
        or claims.get("upn")
        or claims.get("name")
        or claims.get("email")
        or claims.get("sub")
        or "entra-user"
    )
    return AuthPrincipal(
        username=str(username),
        role=role,
        auth_provider="entra_id",
        email=claims.get("email") or claims.get("preferred_username"),
        subject=str(claims.get("sub") or ""),
        tenant_id=str(claims.get("tid") or settings["tenant_id"]),
    )


def resolve_principal_from_request(
    secret: str,
    authorization: Optional[str] = None,
    session_cookie: Optional[str] = None,
) -> Optional[AuthPrincipal]:
    """
    Menentukan AuthPrincipal dari header Bearer (Entra ID) atau cookie sesi lokal
    sesuai mode AUTH_PROVIDER (`local` | `entra_id` | `hybrid`).
    """
    settings = get_auth_settings()
    mode = settings["auth_provider"]

    bearer_token: Optional[str] = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer_token = authorization.split(" ", 1)[1].strip()

    if bearer_token and mode in ("entra_id", "hybrid"):
        return verify_entra_id_jwt(bearer_token)

    if mode == "entra_id":
        return None

    if session_cookie:
        return parse_local_session_token(session_cookie, secret)

    return None


def is_staff_kyc_gate_enabled() -> bool:
    """Mengembalikan True bila akun staf wajib terverifikasi e-KYC sebelum mengakses portal /admin."""
    raw = (os.getenv("REQUIRE_STAFF_KYC") or "false").strip().lower()
    return raw in ("1", "true", "yes", "on")


def is_staff_kyc_verified(principal: Optional[AuthPrincipal]) -> bool:
    """Memeriksa apakah akun staf sudah memiliki minimal 1 record e-KYC APPROVED."""
    if principal is None:
        return False
    profile = ekyc_database.get_registered_user_by_username(principal.username) or {}
    return bool(ekyc_database.has_approved_kyc(username=principal.username, nik=profile.get("nik")))


def make_permission_dependency(permission: str, secret_getter: Any):
    """Membuat dependency FastAPI untuk menegakkan RBAC per-permission dan gerbang KYC staf."""

    def _dependency(
        authorization: Optional[str] = Header(None),
        ekyc_admin_session: Optional[str] = Cookie(None),
    ) -> AuthPrincipal:
        principal = resolve_principal_from_request(
            secret=secret_getter(),
            authorization=authorization,
            session_cookie=ekyc_admin_session,
        )
        if principal is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Akses ditolak: Anda harus login terlebih dahulu (Local RBAC atau Microsoft Entra ID).",
            )
        if not principal.has_permission(permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Forbidden (RBAC): Role '{principal.role.value}' tidak memiliki izin "
                    f"'{permission}'."
                ),
            )
        if (
            permission != "verify:submit"
            and principal.role in STAFF_PORTAL_ROLES
            and is_staff_kyc_gate_enabled()
            and not is_staff_kyc_verified(principal)
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "STAFF_KYC_REQUIRED: Akun staf wajib menyelesaikan verifikasi e-KTP dan "
                    "liveness 3 tahap terlebih dahulu di halaman utama."
                ),
            )
        return principal

    return _dependency
