"""
Modul Database e-KYC Kepatuhan & Audit Trail (MySQL Engine + Webhook)
Terhubung langsung ke server MySQL lokal:
- Database : ekyc_bank_db
- Host     : 127.0.0.1:3306 (konfigurasi via MYSQL_HOST / MYSQL_PORT)
- User     : dikonfigurasi via MYSQL_USER / MYSQL_PASSWORD (.env)
- Tables   : audit_records, webhook_logs
- Fallback : SQLite (ekyc_audit.db)
"""

import os
import json
import hmac
import hashlib
import secrets
import sqlite3
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import urllib.request
import urllib.error

import pymysql
import pymysql.cursors

logger = logging.getLogger("eKYC-Database")

# Konfigurasi Koneksi MySQL
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DB", "ekyc_bank_db"),
    "charset": "utf8mb4",
    "cursorclass": pymysql.cursors.DictCursor,
    "connect_timeout": 3
}

SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ekyc_audit.db")
WEBHOOK_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webhook_config.json")
_PROCESS_WEBHOOK_SECRET = secrets.token_urlsafe(32)


def get_configured_webhook_url() -> str:
    """Membaca URL target webhook aktif dari webhook_config.json atau environment variable."""
    if os.path.exists(WEBHOOK_CONFIG_FILE):
        try:
            with open(WEBHOOK_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("webhook_url"):
                    return data["webhook_url"]
        except Exception:
            pass
    return os.getenv("CORE_BANKING_WEBHOOK_URL") or os.getenv("WEBHOOK_URL") or "http://127.0.0.1:8000/api/webhook/core-banking-simulator"


DEFAULT_WEBHOOK_URL = get_configured_webhook_url()


def is_mysql_available() -> bool:
    """Mengecek apakah server MySQL aktif dan dapat diakses."""
    try:
        cfg = dict(MYSQL_CONFIG)
        cfg.pop("database", None)
        conn = pymysql.connect(**cfg)
        conn.close()
        return True
    except Exception:
        return False


def get_mysql_connection() -> pymysql.connections.Connection:
    """Membuka koneksi ke MySQL database ekyc_bank_db."""
    return pymysql.connect(**MYSQL_CONFIG)


def get_sqlite_connection() -> sqlite3.Connection:
    """Membuka koneksi ke SQLite sebagai fallback."""
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


ALLOWED_USER_ROLES = {"applicant", "kyc_reviewer", "compliance_officer", "system_admin"}


def _clean_nik_digits(nik: Optional[str]) -> str:
    return "".join(ch for ch in str(nik or "").strip() if ch.isdigit())


def mask_nik_value(nik: Optional[str]) -> str:
    clean = _clean_nik_digits(nik)
    if len(clean) == 16:
        return f"{clean[:6]}******{clean[-4:]}"
    return "-"


def hash_nik_value(nik: Optional[str]) -> str:
    clean = _clean_nik_digits(nik)
    if len(clean) != 16:
        return ""
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


def derive_virtual_account(seed_key: str) -> str:
    """Menghasilkan Nomor Rekening Virtual NusaBank Digital yang konsisten dan unik (format 8801-XXXX-XXXX-XXXX)."""
    digest = hashlib.sha256(str(seed_key or "nusabank").encode("utf-8")).hexdigest()
    digits = "".join(str(int(ch, 16) % 10) for ch in digest[:12])
    return f"8801-{digits[0:4]}-{digits[4:8]}-{digits[8:12]}"


def init_db() -> str:
    """Inisialisasi tabel audit_records dan webhook_logs di MySQL (atau SQLite fallback)."""
    if is_mysql_available():
        try:
            cfg_no_db = dict(MYSQL_CONFIG)
            cfg_no_db.pop("database", None)
            conn_root = pymysql.connect(**cfg_no_db)
            with conn_root.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CONFIG['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;")
            conn_root.commit()
            conn_root.close()

            conn = get_mysql_connection()
            with conn.cursor() as cursor:
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_records (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    request_id VARCHAR(50) UNIQUE NOT NULL,
                    timestamp VARCHAR(50) NOT NULL,
                    latency_ms FLOAT NOT NULL DEFAULT 0.0,
                    nama VARCHAR(255) NOT NULL,
                    nik_masked VARCHAR(50) NOT NULL,
                    tanggal_lahir VARCHAR(50),
                    alamat TEXT,
                    wilayah_dukcapil VARCHAR(255),
                    jenis_kelamin VARCHAR(50) DEFAULT '-',
                    agama VARCHAR(50) DEFAULT '-',
                    status_perkawinan VARCHAR(50) DEFAULT '-',
                    pekerjaan VARCHAR(100) DEFAULT '-',
                    is_nik_valid TINYINT(1) NOT NULL DEFAULT 0,
                    is_region_consistent TINYINT(1) NOT NULL DEFAULT 0,
                    is_liveness_verified TINYINT(1) NOT NULL DEFAULT 1,
                    liveness_score FLOAT NOT NULL DEFAULT 98.0,
                    ela_score FLOAT NOT NULL DEFAULT 96.0,
                    is_tampered TINYINT(1) NOT NULL DEFAULT 0,
                    biometric_score FLOAT NOT NULL DEFAULT 0.0,
                    l2_distance FLOAT NOT NULL DEFAULT 0.0,
                    status VARCHAR(50) NOT NULL,
                    is_approved TINYINT(1) NOT NULL DEFAULT 0,
                    message TEXT,
                    ktp_face_thumb LONGTEXT,
                    selfie_face_thumb LONGTEXT,
                    selfie_blink_thumb LONGTEXT,
                    selfie_mouth_thumb LONGTEXT,
                    quality_gate_json LONGTEXT,
                    telemetry_json LONGTEXT,
                    diagnostic_report_json LONGTEXT,
                    owner_username VARCHAR(64) NULL,
                    owner_role VARCHAR(32) NULL,
                    nik_sha256 VARCHAR(64) NULL,
                    reviewed_by VARCHAR(100),
                    reviewed_at VARCHAR(50),
                    reviewer_notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_request_id (request_id),
                    INDEX idx_owner_username (owner_username),
                    INDEX idx_nik_sha256 (nik_sha256),
                    INDEX idx_created_at (created_at DESC)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
                """)

                # Migrasi otomatis jika tabel lama sudah ada
                for col, col_type in [
                    ("selfie_blink_thumb", "LONGTEXT"),
                    ("selfie_mouth_thumb", "LONGTEXT"),
                    ("quality_gate_json", "LONGTEXT"),
                    ("telemetry_json", "LONGTEXT"),
                    ("diagnostic_report_json", "LONGTEXT"),
                    ("owner_username", "VARCHAR(64) NULL"),
                    ("owner_role", "VARCHAR(32) NULL"),
                    ("nik_sha256", "VARCHAR(64) NULL"),
                    ("reviewed_by", "VARCHAR(100)"),
                    ("reviewed_at", "VARCHAR(50)"),
                    ("reviewer_notes", "TEXT"),
                ]:
                    try:
                        cursor.execute(f"ALTER TABLE audit_records ADD COLUMN {col} {col_type};")
                    except Exception:
                        pass

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS webhook_logs (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    request_id VARCHAR(50) NOT NULL,
                    event VARCHAR(50) NOT NULL,
                    target_url VARCHAR(255) NOT NULL,
                    http_status INT NOT NULL,
                    payload TEXT,
                    response_body TEXT,
                    delivered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_req (request_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
                """)

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS ekyc_users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(64) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    full_name VARCHAR(150) DEFAULT '',
                    nik VARCHAR(16) NULL UNIQUE,
                    role VARCHAR(32) NOT NULL DEFAULT 'applicant',
                    is_active TINYINT(1) NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
                """)
                for user_alter in [
                    "ALTER TABLE ekyc_users ADD COLUMN is_active TINYINT(1) NOT NULL DEFAULT 1;",
                    "ALTER TABLE ekyc_users ADD COLUMN nik VARCHAR(16) NULL;",
                    "UPDATE ekyc_users SET nik = NULL WHERE nik = '';",
                    "CREATE UNIQUE INDEX idx_ekyc_users_nik ON ekyc_users(nik);",
                ]:
                    try:
                        cursor.execute(user_alter)
                    except Exception:
                        pass
            conn.commit()
            conn.close()
            logger.info(f"Database e-KYC Aktif: MySQL ({MYSQL_CONFIG['database']} @ {MYSQL_CONFIG['host']}:{MYSQL_CONFIG['port']})")
            return "MySQL"
        except Exception as e:
            logger.warning(f"Gagal inisialisasi MySQL, beralih ke SQLite fallback: {e}")

    # Fallback SQLite
    conn_sq = get_sqlite_connection()
    with conn_sq:
        conn_sq.execute("""
        CREATE TABLE IF NOT EXISTS audit_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            nama TEXT NOT NULL,
            nik_masked TEXT NOT NULL,
            tanggal_lahir TEXT,
            alamat TEXT,
            wilayah_dukcapil TEXT,
            jenis_kelamin TEXT DEFAULT '-',
            agama TEXT DEFAULT '-',
            status_perkawinan TEXT DEFAULT '-',
            pekerjaan TEXT DEFAULT '-',
            is_nik_valid INTEGER NOT NULL DEFAULT 0,
            is_region_consistent INTEGER NOT NULL DEFAULT 0,
            is_liveness_verified INTEGER NOT NULL DEFAULT 1,
            liveness_score REAL NOT NULL DEFAULT 98.0,
            ela_score REAL NOT NULL DEFAULT 96.0,
            is_tampered INTEGER NOT NULL DEFAULT 0,
            biometric_score REAL NOT NULL DEFAULT 0.0,
            l2_distance REAL NOT NULL DEFAULT 0.0,
            status TEXT NOT NULL,
            is_approved INTEGER NOT NULL DEFAULT 0,
            message TEXT,
            ktp_face_thumb TEXT,
            selfie_face_thumb TEXT,
            selfie_blink_thumb TEXT,
            selfie_mouth_thumb TEXT,
            quality_gate_json TEXT,
            telemetry_json TEXT,
            diagnostic_report_json TEXT,
            owner_username TEXT,
            owner_role TEXT,
            nik_sha256 TEXT,
            reviewed_by TEXT,
            reviewed_at TEXT,
            reviewer_notes TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)

        # Migrasi kolom jika tabel SQLite lama sudah terbentuk
        for col in [
            "selfie_blink_thumb",
            "selfie_mouth_thumb",
            "quality_gate_json",
            "telemetry_json",
            "diagnostic_report_json",
            "owner_username",
            "owner_role",
            "nik_sha256",
            "reviewed_by",
            "reviewed_at",
            "reviewer_notes",
        ]:
            try:
                conn_sq.execute(f"ALTER TABLE audit_records ADD COLUMN {col} TEXT;")
            except Exception:
                pass

        conn_sq.execute("""
        CREATE TABLE IF NOT EXISTS webhook_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            event TEXT NOT NULL,
            target_url TEXT NOT NULL,
            http_status INTEGER NOT NULL,
            payload TEXT,
            response_body TEXT,
            delivered_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)

        conn_sq.execute("""
        CREATE TABLE IF NOT EXISTS ekyc_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT DEFAULT '',
            nik TEXT UNIQUE,
            role TEXT NOT NULL DEFAULT 'applicant',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)
        for sq_stmt in [
            "ALTER TABLE ekyc_users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1;",
            "ALTER TABLE ekyc_users ADD COLUMN nik TEXT;",
            "UPDATE ekyc_users SET nik = NULL WHERE nik = '';",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_ekyc_users_nik ON ekyc_users(nik);",
        ]:
            try:
                conn_sq.execute(sq_stmt)
            except Exception:
                pass
    conn_sq.close()
    logger.info("Database e-KYC Aktif: SQLite Fallback")
    return "SQLite"


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt, hex_digest = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
        return hmac.compare_digest(dk.hex(), hex_digest)
    except Exception:
        return False


def create_applicant_user(
    username: str,
    password: str,
    full_name: str = "",
    nik: Optional[str] = None,
) -> Dict[str, Any]:
    """Mendaftarkan akun nasabah baru dengan NIK 16-digit unik (terkunci UNIQUE di DB)."""
    clean_user = str(username or "").strip()
    clean_name = str(full_name or "").strip()
    clean_nik = _clean_nik_digits(nik)
    nik_val: Optional[str] = clean_nik if clean_nik else None
    pw_hash = _hash_password(password)

    conn = None
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            for alter_stmt in [
                "ALTER TABLE ekyc_users ADD COLUMN nik VARCHAR(16) NULL;",
                "UPDATE ekyc_users SET nik = NULL WHERE nik = '';",
                "CREATE UNIQUE INDEX idx_ekyc_users_nik ON ekyc_users(nik);",
            ]:
                try:
                    cursor.execute(alter_stmt)
                except Exception:
                    pass
            cursor.execute("SELECT id FROM ekyc_users WHERE username = %s LIMIT 1;", (clean_user,))
            if cursor.fetchone():
                raise ValueError("Email atau username sudah terdaftar.")
            if nik_val:
                cursor.execute("SELECT id FROM ekyc_users WHERE nik = %s LIMIT 1;", (nik_val,))
                if cursor.fetchone():
                    raise ValueError("NIK sudah terdaftar, silakan masuk.")
            cursor.execute(
                "INSERT INTO ekyc_users (username, password_hash, full_name, nik, role, is_active) VALUES (%s, %s, %s, %s, 'applicant', 1);",
                (clean_user, pw_hash, clean_name, nik_val),
            )
        conn.commit()
        return {
            "username": clean_user,
            "full_name": clean_name,
            "nik_masked": mask_nik_value(nik_val),
            "role": "applicant",
            "is_active": True,
        }
    except ValueError:
        raise
    except pymysql.err.IntegrityError as ie:
        err_msg = str(ie).lower()
        if "nik" in err_msg:
            raise ValueError("NIK sudah terdaftar, silakan masuk.")
        raise ValueError("Email atau username sudah terdaftar.")
    except Exception:
        conn_sq = get_sqlite_connection()
        try:
            with conn_sq:
                conn_sq.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ekyc_users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        full_name TEXT DEFAULT '',
                        nik TEXT UNIQUE,
                        role TEXT NOT NULL DEFAULT 'applicant',
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                for sq_stmt in [
                    "ALTER TABLE ekyc_users ADD COLUMN nik TEXT;",
                    "UPDATE ekyc_users SET nik = NULL WHERE nik = '';",
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ekyc_users_nik ON ekyc_users(nik);",
                ]:
                    try:
                        conn_sq.execute(sq_stmt)
                    except Exception:
                        pass
                cur = conn_sq.execute("SELECT id FROM ekyc_users WHERE username = ? LIMIT 1;", (clean_user,))
                if cur.fetchone():
                    raise ValueError("Email atau username sudah terdaftar.")
                if nik_val:
                    cur_nik = conn_sq.execute("SELECT id FROM ekyc_users WHERE nik = ? LIMIT 1;", (nik_val,))
                    if cur_nik.fetchone():
                        raise ValueError("NIK sudah terdaftar, silakan masuk.")
                try:
                    conn_sq.execute(
                        "INSERT INTO ekyc_users (username, password_hash, full_name, nik, role, is_active) VALUES (?, ?, ?, ?, 'applicant', 1);",
                        (clean_user, pw_hash, clean_name, nik_val),
                    )
                except sqlite3.IntegrityError as sq_err:
                    if "nik" in str(sq_err).lower():
                        raise ValueError("NIK sudah terdaftar, silakan masuk.")
                    raise ValueError("Email atau username sudah terdaftar.")
            return {
                "username": clean_user,
                "full_name": clean_name,
                "nik_masked": mask_nik_value(nik_val),
                "role": "applicant",
                "is_active": True,
            }
        finally:
            conn_sq.close()
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def get_registered_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    """Mengambil profil user terdaftar (termasuk NIK terikat akun untuk validasi silang e-KYC internal)."""
    clean_user = str(username or "").strip()
    if not clean_user:
        return None
    row_dict: Optional[Dict[str, Any]] = None
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users WHERE username = %s LIMIT 1;",
                (clean_user,),
            )
            row = cursor.fetchone()
        conn.close()
        row_dict = dict(row) if row else None
    except Exception:
        try:
            conn_sq = get_sqlite_connection()
            cur = conn_sq.cursor()
            cur.execute(
                "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users WHERE username = ? LIMIT 1;",
                (clean_user,),
            )
            row = cur.fetchone()
            conn_sq.close()
            row_dict = dict(row) if row else None
        except Exception:
            row_dict = None

    if not row_dict:
        return None
    raw_nik = _clean_nik_digits(row_dict.get("nik"))
    return {
        "id": row_dict.get("id"),
        "username": row_dict.get("username"),
        "full_name": row_dict.get("full_name") or "",
        "nik": raw_nik if len(raw_nik) == 16 else None,
        "nik_masked": mask_nik_value(raw_nik),
        "role": str(row_dict.get("role") or "applicant"),
        "is_active": bool(row_dict.get("is_active", 1)),
    }


def verify_registered_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Memverifikasi kredensial akun terdaftar dari database MySQL / SQLite (menghormati role & status aktif)."""
    clean_user = str(username or "").strip()
    if not clean_user or not password:
        return None
    row_dict: Optional[Dict[str, Any]] = None
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT username, password_hash, full_name, nik, role, is_active FROM ekyc_users WHERE username = %s LIMIT 1;",
                (clean_user,),
            )
            row = cursor.fetchone()
        conn.close()
        row_dict = dict(row) if row else None
    except Exception:
        try:
            conn_sq = get_sqlite_connection()
            cur = conn_sq.cursor()
            cur.execute(
                "SELECT username, password_hash, full_name, nik, role, is_active FROM ekyc_users WHERE username = ? LIMIT 1;",
                (clean_user,),
            )
            row = cur.fetchone()
            conn_sq.close()
            row_dict = dict(row) if row else None
        except Exception:
            row_dict = None

    if not row_dict or not bool(row_dict.get("is_active", 1)):
        return None
    if not _verify_password(password, str(row_dict.get("password_hash") or "")):
        return None
    role_val = str(row_dict.get("role") or "applicant").strip()
    if role_val not in ALLOWED_USER_ROLES:
        role_val = "applicant"
    return {
        "username": row_dict["username"],
        "full_name": row_dict.get("full_name") or "",
        "nik_masked": mask_nik_value(row_dict.get("nik")),
        "role": role_val,
        "is_active": True,
    }


def _format_user_row(row: Any) -> Dict[str, Any]:
    d = dict(row)
    created_raw = d.get("created_at")
    return {
        "id": d.get("id"),
        "username": d.get("username"),
        "full_name": d.get("full_name") or "",
        "nik_masked": mask_nik_value(d.get("nik")),
        "role": str(d.get("role") or "applicant"),
        "is_active": bool(d.get("is_active", 1)),
        "source": "database",
        "created_at": str(created_raw) if created_raw is not None else "",
    }


def list_registered_users(limit: int = 200) -> List[Dict[str, Any]]:
    """Mengambil daftar akun terdaftar di database untuk panel manajemen akses admin."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users ORDER BY id DESC LIMIT %s;",
                (limit,),
            )
            rows = cursor.fetchall()
        conn.close()
        return [_format_user_row(r) for r in rows]
    except Exception:
        conn_sq = get_sqlite_connection()
        cur = conn_sq.cursor()
        cur.execute(
            "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users ORDER BY id DESC LIMIT ?;",
            (limit,),
        )
        rows = cur.fetchall()
        conn_sq.close()
        return [_format_user_row(r) for r in rows]


def update_registered_user_access(
    username: str,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Memperbarui role dan/atau status aktif akun terdaftar (khusus System Admin)."""
    clean_user = str(username or "").strip()
    if not clean_user:
        return None
    if role is not None and role not in ALLOWED_USER_ROLES:
        raise ValueError(f"Role tidak valid: {role}. Pilihan: {', '.join(sorted(ALLOWED_USER_ROLES))}")
    if role is None and is_active is None:
        raise ValueError("Minimal sertakan parameter 'role' atau 'is_active'.")

    def _build_update(placeholder: str) -> tuple[str, list[Any]]:
        sets: list[str] = []
        params: list[Any] = []
        if role is not None:
            sets.append(f"role = {placeholder}")
            params.append(role)
        if is_active is not None:
            sets.append(f"is_active = {placeholder}")
            params.append(1 if is_active else 0)
        params.append(clean_user)
        return f"UPDATE ekyc_users SET {', '.join(sets)} WHERE username = {placeholder};", params

    conn = None
    try:
        conn = get_mysql_connection()
        updated = None
        with conn.cursor() as cursor:
            cursor.execute("SELECT id FROM ekyc_users WHERE username = %s LIMIT 1;", (clean_user,))
            if cursor.fetchone():
                sql, params = _build_update("%s")
                cursor.execute(sql, tuple(params))
                cursor.execute(
                    "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users WHERE username = %s LIMIT 1;",
                    (clean_user,),
                )
                updated = cursor.fetchone()
        conn.commit()
        return _format_user_row(updated) if updated else None
    except ValueError:
        raise
    except Exception:
        conn_sq = get_sqlite_connection()
        try:
            updated = None
            with conn_sq:
                cur = conn_sq.execute("SELECT id FROM ekyc_users WHERE username = ? LIMIT 1;", (clean_user,))
                if cur.fetchone():
                    sql, params = _build_update("?")
                    conn_sq.execute(sql, tuple(params))
                    updated = conn_sq.execute(
                        "SELECT id, username, full_name, nik, role, is_active, created_at FROM ekyc_users WHERE username = ? LIMIT 1;",
                        (clean_user,),
                    ).fetchone()
            return _format_user_row(updated) if updated else None
        finally:
            conn_sq.close()
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _safe_json_loads(raw_val: Any) -> Optional[Dict[str, Any]]:
    if not raw_val:
        return None
    if isinstance(raw_val, dict):
        return raw_val
    try:
        parsed = json.loads(raw_val)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _row_to_audit_record(row: Any) -> Dict[str, Any]:
    r = dict(row)
    return {
        "request_id": r["request_id"],
        "timestamp": r["timestamp"],
        "latency_ms": r["latency_ms"],
        "nama": r["nama"],
        "nik_masked": r["nik_masked"],
        "tanggal_lahir": r["tanggal_lahir"],
        "alamat": r["alamat"],
        "wilayah": r["wilayah_dukcapil"],
        "jenis_kelamin": r.get("jenis_kelamin", "-"),
        "agama": r.get("agama", "-"),
        "status_perkawinan": r.get("status_perkawinan", "-"),
        "pekerjaan": r.get("pekerjaan", "-"),
        "is_nik_valid": bool(r["is_nik_valid"]),
        "is_region_consistent": bool(r["is_region_consistent"]),
        "is_liveness_verified": bool(r["is_liveness_verified"]),
        "liveness_score": r["liveness_score"],
        "ela_score": r.get("ela_score", 96.0),
        "is_tampered": bool(r.get("is_tampered", 0)),
        "biometric_score": r["biometric_score"],
        "l2_distance": r["l2_distance"],
        "status": r["status"],
        "is_approved": bool(r["is_approved"]),
        "message": r["message"],
        "ktp_face_thumb": r["ktp_face_thumb"],
        "selfie_face_thumb": r["selfie_face_thumb"],
        "selfie_blink_thumb": r.get("selfie_blink_thumb"),
        "selfie_mouth_thumb": r.get("selfie_mouth_thumb"),
        "quality_gate": _safe_json_loads(r.get("quality_gate_json")),
        "telemetry": _safe_json_loads(r.get("telemetry_json")),
        "diagnostic_report": _safe_json_loads(r.get("diagnostic_report_json")),
        "owner_username": r.get("owner_username"),
        "owner_role": r.get("owner_role"),
        "nik_sha256": r.get("nik_sha256"),
        "reviewed_by": r.get("reviewed_by"),
        "reviewed_at": r.get("reviewed_at"),
        "reviewer_notes": r.get("reviewer_notes"),
    }


def save_audit_record(data: Dict[str, Any]) -> int:
    """Menyimpan satu transaksi audit ke MySQL (dengan fallback SQLite)."""
    qg_raw = data.get("quality_gate")
    tel_raw = data.get("telemetry")
    diag_raw = data.get("diagnostic_report")
    clean_params = {
        "request_id": str(data.get("request_id") or ""),
        "timestamp": str(data.get("timestamp") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
        "latency_ms": float(data.get("latency_ms", 0.0)),
        "nama": str(data.get("nama", "-")),
        "nik_masked": str(data.get("nik_masked", "-")),
        "tanggal_lahir": str(data.get("tanggal_lahir", "-")),
        "alamat": str(data.get("alamat", "-")),
        "wilayah_dukcapil": str(data.get("wilayah_dukcapil", "-")),
        "jenis_kelamin": str(data.get("jenis_kelamin", "-")),
        "agama": str(data.get("agama", "-")),
        "status_perkawinan": str(data.get("status_perkawinan", "-")),
        "pekerjaan": str(data.get("pekerjaan", "-")),
        "is_nik_valid": 1 if data.get("is_nik_valid") else 0,
        "is_region_consistent": 1 if data.get("is_region_consistent") else 0,
        "is_liveness_verified": 1 if data.get("is_liveness_verified", True) else 0,
        "liveness_score": float(data.get("liveness_score", 98.0)),
        "ela_score": float(data.get("ela_score", 96.0)),
        "is_tampered": 1 if data.get("is_tampered") else 0,
        "biometric_score": float(data.get("biometric_score", 0.0)),
        "l2_distance": float(data.get("l2_distance", 0.0)),
        "status": str(data.get("status", "MANUAL_REVIEW")),
        "is_approved": 1 if data.get("is_approved") else 0,
        "message": str(data.get("message", "-")),
        "ktp_face_thumb": data.get("ktp_face_thumb"),
        "selfie_face_thumb": data.get("selfie_face_thumb"),
        "selfie_blink_thumb": data.get("selfie_blink_thumb"),
        "selfie_mouth_thumb": data.get("selfie_mouth_thumb"),
        "quality_gate_json": json.dumps(qg_raw) if isinstance(qg_raw, dict) else qg_raw,
        "telemetry_json": json.dumps(tel_raw) if isinstance(tel_raw, dict) else tel_raw,
        "diagnostic_report_json": json.dumps(diag_raw) if isinstance(diag_raw, dict) else diag_raw,
        "owner_username": data.get("owner_username"),
        "owner_role": data.get("owner_role"),
        "nik_sha256": data.get("nik_sha256"),
        "reviewed_by": data.get("reviewed_by"),
        "reviewed_at": data.get("reviewed_at"),
        "reviewer_notes": data.get("reviewer_notes"),
    }

    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            for col_name, col_def in [("owner_username", "VARCHAR(64) NULL"), ("owner_role", "VARCHAR(32) NULL"), ("nik_sha256", "VARCHAR(64) NULL")]:
                try:
                    cursor.execute(f"ALTER TABLE audit_records ADD COLUMN {col_name} {col_def};")
                except Exception:
                    pass
            sql = """
            INSERT INTO audit_records (
                request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
                alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
                is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
                ela_score, is_tampered, biometric_score, l2_distance,
                status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
                selfie_blink_thumb, selfie_mouth_thumb, quality_gate_json, telemetry_json,
                diagnostic_report_json, owner_username, owner_role, nik_sha256, reviewed_by, reviewed_at, reviewer_notes
            ) VALUES (
                %(request_id)s, %(timestamp)s, %(latency_ms)s, %(nama)s, %(nik_masked)s, %(tanggal_lahir)s,
                %(alamat)s, %(wilayah_dukcapil)s, %(jenis_kelamin)s, %(agama)s, %(status_perkawinan)s, %(pekerjaan)s,
                %(is_nik_valid)s, %(is_region_consistent)s, %(is_liveness_verified)s, %(liveness_score)s,
                %(ela_score)s, %(is_tampered)s, %(biometric_score)s, %(l2_distance)s,
                %(status)s, %(is_approved)s, %(message)s, %(ktp_face_thumb)s, %(selfie_face_thumb)s,
                %(selfie_blink_thumb)s, %(selfie_mouth_thumb)s, %(quality_gate_json)s, %(telemetry_json)s,
                %(diagnostic_report_json)s, %(owner_username)s, %(owner_role)s, %(nik_sha256)s, %(reviewed_by)s, %(reviewed_at)s, %(reviewer_notes)s
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                is_approved = VALUES(is_approved),
                message = VALUES(message),
                selfie_blink_thumb = VALUES(selfie_blink_thumb),
                selfie_mouth_thumb = VALUES(selfie_mouth_thumb),
                quality_gate_json = VALUES(quality_gate_json),
                telemetry_json = VALUES(telemetry_json),
                diagnostic_report_json = VALUES(diagnostic_report_json),
                owner_username = COALESCE(owner_username, VALUES(owner_username)),
                owner_role = COALESCE(owner_role, VALUES(owner_role)),
                nik_sha256 = COALESCE(nik_sha256, VALUES(nik_sha256));
            """
            cursor.execute(sql, clean_params)
            rec_id = cursor.lastrowid
        conn.commit()
        conn.close()
        logger.info(f"Audit log berhasil disimpan di MySQL: {clean_params['request_id']}")
        return rec_id

    except Exception as err:
        logger.warning(f"Gagal menyimpan ke MySQL ({err}), beralih ke SQLite fallback...")
        conn_sq = get_sqlite_connection()
        with conn_sq:
            for col_name in ("owner_username", "owner_role", "nik_sha256"):
                try:
                    conn_sq.execute(f"ALTER TABLE audit_records ADD COLUMN {col_name} TEXT;")
                except Exception:
                    pass
            sql_sq = """
            INSERT INTO audit_records (
                request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
                alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
                is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
                ela_score, is_tampered, biometric_score, l2_distance,
                status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
                selfie_blink_thumb, selfie_mouth_thumb, quality_gate_json, telemetry_json,
                diagnostic_report_json, owner_username, owner_role, nik_sha256, reviewed_by, reviewed_at, reviewer_notes
            ) VALUES (
                :request_id, :timestamp, :latency_ms, :nama, :nik_masked, :tanggal_lahir,
                :alamat, :wilayah_dukcapil, :jenis_kelamin, :agama, :status_perkawinan, :pekerjaan,
                :is_nik_valid, :is_region_consistent, :is_liveness_verified, :liveness_score,
                :ela_score, :is_tampered, :biometric_score, :l2_distance,
                :status, :is_approved, :message, :ktp_face_thumb, :selfie_face_thumb,
                :selfie_blink_thumb, :selfie_mouth_thumb, :quality_gate_json, :telemetry_json,
                :diagnostic_report_json, :owner_username, :owner_role, :nik_sha256, :reviewed_by, :reviewed_at, :reviewer_notes
            )
            ON CONFLICT(request_id) DO UPDATE SET
                status = excluded.status,
                is_approved = excluded.is_approved,
                message = excluded.message,
                selfie_blink_thumb = excluded.selfie_blink_thumb,
                selfie_mouth_thumb = excluded.selfie_mouth_thumb,
                quality_gate_json = excluded.quality_gate_json,
                telemetry_json = excluded.telemetry_json,
                diagnostic_report_json = excluded.diagnostic_report_json,
                owner_username = COALESCE(owner_username, excluded.owner_username),
                owner_role = COALESCE(owner_role, excluded.owner_role),
                nik_sha256 = COALESCE(nik_sha256, excluded.nik_sha256);
            """
            cursor_sq = conn_sq.execute(sql_sq, clean_params)
            rec_id = cursor_sq.lastrowid
        conn_sq.close()
        return rec_id


_AUDIT_SELECT_COLS = """
    request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
    alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
    is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
    ela_score, is_tampered, biometric_score, l2_distance,
    status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
    selfie_blink_thumb, selfie_mouth_thumb, quality_gate_json, telemetry_json,
    diagnostic_report_json, owner_username, owner_role, nik_sha256, reviewed_by, reviewed_at, reviewer_notes
"""


_STAFF_ROLE_NAMES = {"kyc_reviewer", "compliance_officer", "system_admin"}


def _is_staff_audit_record(record: Dict[str, Any]) -> bool:
    """Menentukan apakah record audit dimiliki akun internal staf/admin atau nasabah (`applicant`)."""
    o_role = str(record.get("owner_role") or "").strip().lower()
    if o_role in _STAFF_ROLE_NAMES:
        return True
    if o_role == "applicant":
        return False

    o_user = str(record.get("owner_username") or "").strip()
    if not o_user:
        return False
    env_staff_users = {
        str(os.getenv(key) or default).strip()
        for key, default in (("ADMIN_USERNAME", "admin"), ("REVIEWER_USERNAME", ""), ("COMPLIANCE_USERNAME", ""))
        if str(os.getenv(key) or default).strip()
    }
    if o_user in env_staff_users:
        return True
    reg = get_registered_user_by_username(o_user)
    return bool(reg and str(reg.get("role") or "").strip().lower() in _STAFF_ROLE_NAMES)


def get_customer_audit_records(
    username: Optional[str] = None,
    nik: Optional[str] = None,
    limit: int = 25,
    scope: str = "all",
) -> List[Dict[str, Any]]:
    """Mengambil riwayat pengajuan e-KYC milik nasabah/staf sesuai scope ('all' | 'applicant' | 'staff')."""
    clean_user = str(username or "").strip()
    nik_hash = hash_nik_value(nik) if nik else ""
    if not clean_user and not nik_hash:
        return []

    clauses: List[str] = []
    params: List[Any] = []
    if clean_user:
        clauses.append("owner_username = %s")
        params.append(clean_user)
    if nik_hash:
        clauses.append("nik_sha256 = %s")
        params.append(nik_hash)
    where_sql = " OR ".join(clauses)
    fetch_limit = max(limit * 3, 60) if scope in ("applicant", "staff") else limit

    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                f"SELECT {_AUDIT_SELECT_COLS} FROM audit_records WHERE ({where_sql}) ORDER BY id DESC LIMIT %s;",
                tuple([*params, fetch_limit]),
            )
            rows = cursor.fetchall()
        conn.close()
        parsed = [_row_to_audit_record(r) for r in rows]
    except Exception:
        where_sq = where_sql.replace("%s", "?")
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        cursor_sq.execute(
            f"SELECT {_AUDIT_SELECT_COLS} FROM audit_records WHERE ({where_sq}) ORDER BY id DESC LIMIT ?;",
            tuple([*params, fetch_limit]),
        )
        rows = cursor_sq.fetchall()
        conn_sq.close()
        parsed = [_row_to_audit_record(r) for r in rows]

    if scope == "applicant":
        parsed = [r for r in parsed if not _is_staff_audit_record(r)]
    elif scope == "staff":
        parsed = [r for r in parsed if _is_staff_audit_record(r)]
    return parsed[:limit]


def has_approved_kyc(
    username: Optional[str] = None,
    nik: Optional[str] = None,
    scope: str = "all",
) -> Optional[Dict[str, Any]]:
    """Mengecek apakah akun/NIK sudah berstatus APPROVED dalam scope tertentu ('all' | 'applicant' | 'staff')."""
    rows = get_customer_audit_records(username=username, nik=nik, limit=25, scope=scope)
    for r in rows:
        if r.get("is_approved") or str(r.get("status") or "").upper() == "APPROVED":
            return r
    return None


def get_audit_records(limit: int = 100) -> List[Dict[str, Any]]:
    """Mengambil daftar riwayat transaksi dari MySQL (atau SQLite)."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                f"SELECT {_AUDIT_SELECT_COLS} FROM audit_records ORDER BY id DESC LIMIT %s;",
                (limit,),
            )
            rows = cursor.fetchall()
        conn.close()
        return [_row_to_audit_record(r) for r in rows]

    except Exception as err:
        logger.warning(f"Gagal mengambil dari MySQL ({err}), membaca dari SQLite fallback...")
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        cursor_sq.execute(
            f"SELECT {_AUDIT_SELECT_COLS} FROM audit_records ORDER BY id DESC LIMIT ?;",
            (limit,),
        )
        rows = cursor_sq.fetchall()
        conn_sq.close()
        return [_row_to_audit_record(r) for r in rows]


def get_record_by_request_id(request_id: str) -> Optional[Dict[str, Any]]:
    """Mencari satu data audit berdasarkan Request ID."""
    row_dict: Optional[Dict[str, Any]] = None
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM audit_records WHERE request_id = %s LIMIT 1;", (request_id,))
            row = cursor.fetchone()
        conn.close()
        row_dict = dict(row) if row else None
    except Exception:
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        cursor_sq.execute("SELECT * FROM audit_records WHERE request_id = ? LIMIT 1;", (request_id,))
        row = cursor_sq.fetchone()
        conn_sq.close()
        row_dict = dict(row) if row else None

    if not row_dict:
        return None
    row_dict["quality_gate"] = _safe_json_loads(row_dict.get("quality_gate_json"))
    row_dict["telemetry"] = _safe_json_loads(row_dict.get("telemetry_json"))
    row_dict["diagnostic_report"] = _safe_json_loads(row_dict.get("diagnostic_report_json"))
    return row_dict


def save_diagnostic_report(request_id: str, diagnostic_report: Dict[str, Any]) -> bool:
    """Menyimpan atau memperbarui laporan investigasi Hermes pada record audit."""
    payload = json.dumps(diagnostic_report)
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "UPDATE audit_records SET diagnostic_report_json = %s WHERE request_id = %s;",
                (payload, request_id),
            )
            updated = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return updated
    except Exception:
        conn_sq = get_sqlite_connection()
        with conn_sq:
            cur = conn_sq.execute(
                "UPDATE audit_records SET diagnostic_report_json = ? WHERE request_id = ?;",
                (payload, request_id),
            )
            updated = cur.rowcount > 0
        conn_sq.close()
        return updated


def update_audit_review_decision(
    request_id: str,
    decision: str,
    reviewer: str,
    notes: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Memperbarui status audit setelah keputusan Manual Review oleh staf kepatuhan bank.
    decision: 'APPROVED' atau 'REJECTED'.
    """
    norm = str(decision or "").strip().upper()
    if norm not in ("APPROVED", "REJECTED"):
        raise ValueError("Decision must be 'APPROVED' or 'REJECTED'.")

    new_status = "APPROVED" if norm == "APPROVED" else "REJECTED (Manual Review)"
    is_approved_val = 1 if norm == "APPROVED" else 0
    reviewed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    clean_notes = str(notes or "").strip()
    decision_note = (
        f"[Manual Review oleh {reviewer} @ {reviewed_at}: {new_status}]"
        + (f" Catatan: {clean_notes}" if clean_notes else "")
    )

    existing = get_record_by_request_id(request_id)
    if not existing:
        return None
    prev_msg = str(existing.get("message") or "").strip()
    base_msg = prev_msg.split("\n[Manual Review oleh ")[0].strip()
    new_message = f"{base_msg}\n{decision_note}".strip()

    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE audit_records
                SET status = %s, is_approved = %s, message = %s,
                    reviewed_by = %s, reviewed_at = %s, reviewer_notes = %s
                WHERE request_id = %s;
                """,
                (new_status, is_approved_val, new_message, reviewer, reviewed_at, clean_notes, request_id),
            )
        conn.commit()
        conn.close()
    except Exception:
        conn_sq = get_sqlite_connection()
        with conn_sq:
            conn_sq.execute(
                """
                UPDATE audit_records
                SET status = ?, is_approved = ?, message = ?,
                    reviewed_by = ?, reviewed_at = ?, reviewer_notes = ?
                WHERE request_id = ?;
                """,
                (new_status, is_approved_val, new_message, reviewer, reviewed_at, clean_notes, request_id),
            )
        conn_sq.close()

    updated_raw = get_record_by_request_id(request_id)
    return _row_to_audit_record(updated_raw) if updated_raw else None


def _compute_metrics_from_cursor(cursor: Any, db_engine: str) -> Dict[str, Any]:
    """Menghitung metrik kepatuhan termasuk APPROVED, MANUAL_REVIEW, dan REJECTED."""
    cursor.execute("SELECT COUNT(*) AS total FROM audit_records;")
    row_tot = cursor.fetchone()
    total = row_tot["total"] if isinstance(row_tot, dict) else row_tot[0]

    if total == 0:
        return {
            "total_verifications": 0,
            "approved_count": 0,
            "manual_review_count": 0,
            "rejected_count": 0,
            "approval_rate": "0%",
            "fraud_blocked": 0,
            "avg_latency_ms": 0.0,
            "db_engine": db_engine,
        }

    cursor.execute("SELECT COUNT(*) AS approved FROM audit_records WHERE is_approved = 1;")
    r_app = cursor.fetchone()
    approved = r_app["approved"] if isinstance(r_app, dict) else r_app[0]

    cursor.execute("SELECT COUNT(*) AS manual_rev FROM audit_records WHERE status IN ('MANUAL_REVIEW', 'REVIEW NEEDED');")
    r_man = cursor.fetchone()
    manual_review = r_man["manual_rev"] if isinstance(r_man, dict) else r_man[0]

    cursor.execute("SELECT COUNT(*) AS fraud FROM audit_records WHERE status LIKE '%REJECTED%';")
    r_fr = cursor.fetchone()
    fraud = r_fr["fraud"] if isinstance(r_fr, dict) else r_fr[0]

    cursor.execute("SELECT AVG(latency_ms) AS avg_lat FROM audit_records;")
    r_lat = cursor.fetchone()
    raw_lat = r_lat["avg_lat"] if isinstance(r_lat, dict) else r_lat[0]
    avg_lat = round(raw_lat or 0.0, 1)

    approval_rate = f"{round((approved / total) * 100, 1)}%"
    return {
        "total_verifications": total,
        "approved_count": approved,
        "manual_review_count": manual_review,
        "rejected_count": fraud,
        "approval_rate": approval_rate,
        "fraud_blocked": fraud,
        "avg_latency_ms": avg_lat,
        "db_engine": db_engine,
    }


def get_compliance_metrics() -> Dict[str, Any]:
    """Menghitung metrik kepatuhan langsung dari database MySQL (dengan fallback SQLite)."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            metrics = _compute_metrics_from_cursor(cursor, "MySQL (ekyc_bank_db)")
        conn.close()
        return metrics
    except Exception as err:
        logger.warning(f"Gagal hitung metrik dari MySQL ({err}), menggunakan SQLite fallback...")
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        metrics = _compute_metrics_from_cursor(cursor_sq, "SQLite (Fallback)")
        conn_sq.close()
        return metrics


# ===========================================================================
# MODUL WEBHOOK INTEGRASI CORE BANKING
# ===========================================================================
def save_webhook_log(request_id: str, event: str, target_url: str, http_status: int, payload: str, response_body: str) -> None:
    """Menyimpan riwayat pengiriman sinyal Webhook ke Core Banking."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
            INSERT INTO webhook_logs (request_id, event, target_url, http_status, payload, response_body)
            VALUES (%s, %s, %s, %s, %s, %s);
            """, (request_id, event, target_url, http_status, payload[:2000], response_body[:1000]))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Gagal simpan webhook log: {e}")


def get_recent_webhook_logs(limit: int = 10) -> List[Dict[str, Any]]:
    """Mengambil riwayat pengiriman webhook terakhir."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
            SELECT id, request_id, event, target_url, http_status, response_body, delivered_at
            FROM webhook_logs ORDER BY id DESC LIMIT %s;
            """, (limit,))
            rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def dispatch_core_banking_webhook(audit_entry: Dict[str, Any], webhook_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Mengirimkan Sinyal Webhook HTTP POST ke Core Banking / CRM Nasabah:
    Memberitahukan apakah akun nasabah dapat langsung diaktivasi secara otomatis.
    """
    target = webhook_url or get_configured_webhook_url()
    status_upper = str(audit_entry.get("status") or "").upper()
    if audit_entry.get("is_approved"):
        event_type = "kyc.verified.approved"
        account_action = "ACTIVATE_SAVINGS_ACCOUNT"
    elif "MANUAL_REVIEW" in status_upper or "REVIEW" in status_upper:
        event_type = "kyc.verified.manual_review"
        account_action = "HOLD_FOR_MANUAL_REVIEW"
    else:
        event_type = "kyc.verified.rejected"
        account_action = "BLOCK_ACCOUNT_OPENING"

    payload = {
        "event": event_type,
        "request_id": audit_entry.get("request_id"),
        "timestamp": audit_entry.get("timestamp"),
        "account_action": account_action,
        "customer": {
            "nama": audit_entry.get("nama"),
            "nik_masked": audit_entry.get("nik_masked"),
            "wilayah": audit_entry.get("wilayah_dukcapil"),
            "jenis_kelamin": audit_entry.get("jenis_kelamin"),
            "pekerjaan": audit_entry.get("pekerjaan")
        },
        "compliance_score": {
            "biometric_score": audit_entry.get("biometric_score"),
            "liveness_score": audit_entry.get("liveness_score"),
            "ela_integrity_score": audit_entry.get("ela_score", 96.0),
            "status": audit_entry.get("status")
        }
    }

    payload_json = json.dumps(payload)
    webhook_secret = os.getenv("WEBHOOK_SECRET") or _PROCESS_WEBHOOK_SECRET
    signature_hex = hmac.new(
        webhook_secret.encode("utf-8"),
        payload_json.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    http_status = 200
    resp_text = "OK (Simulated Dispatch)"

    is_simulator = ("simulator" in target.lower()) or target.endswith("/simulator")
    if target and not is_simulator:
        try:
            req = urllib.request.Request(
                target,
                data=payload_json.encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "Bank-eKYC-Webhook-Dispatcher/2.0",
                    "X-eKYC-Event": event_type,
                    "X-Webhook-Signature": f"sha256={signature_hex}",
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=3) as response:
                http_status = response.getcode()
                resp_text = response.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            http_status = e.code
            resp_text = str(e)
        except Exception as e:
            http_status = 504
            resp_text = f"Connection Error: {str(e)}"
    else:
        # Simulasi Internal Core Banking Simulator (Respon Cepat Tanpa Deadlock Port Lokal)
        http_status = 200
        action = payload.get("account_action")
        req_id = payload.get("request_id")
        resp_text = json.dumps({
            "status": "PROCESSED",
            "core_banking_action": action,
            "message": "Sinyal e-KYC berhasil diterima dan rekening nasabah telah siap diaktifkan.",
            "request_id": req_id
        })
        logger.info(f"[Core Banking Simulator Dispatch] ID={req_id}, Action={action}, Status=200 OK")

    save_webhook_log(
        request_id=audit_entry.get("request_id", ""),
        event=event_type,
        target_url=target,
        http_status=http_status,
        payload=payload_json,
        response_body=resp_text
    )

    return {
        "success": bool(http_status in [200, 201, 202]),
        "http_status": http_status,
        "event": event_type,
        "target_url": target,
        "response": resp_text
    }


def export_audit_records_to_csv() -> str:
    """Mengekspor data riwayat transaksi lengkap dari MySQL ke CSV."""
    records = get_audit_records(limit=500)
    lines = ["Ref_ID,Waktu_Audit,Nama_Nasabah,NIK,Jenis_Kelamin,Agama,Status_Perkawinan,Pekerjaan,Wilayah_Dukcapil,Skor_Biometrik,Skor_Liveness,Skor_ELA,Status_Keputusan,Lolos,Alasan"]
    for r in records:
        escaped_name = f'"{r["nama"]}"'
        escaped_wilayah = f'"{r["wilayah"]}"'
        escaped_msg = f'"{r["message"]}"'
        line = f'{r["request_id"]},{r["timestamp"]},{escaped_name},{r["nik_masked"]},{r.get("jenis_kelamin","-")},{r.get("agama","-")},{r.get("status_perkawinan","-")},{r.get("pekerjaan","-")},{escaped_wilayah},{r["biometric_score"]}%,{r["liveness_score"]}%,{r.get("ela_score",96.0)}%,{r["status"]},{r["is_approved"]},{escaped_msg}'
        lines.append(line)

    return "\n".join(lines)


# Inisialisasi awal saat modul dimuat
active_engine = init_db()
