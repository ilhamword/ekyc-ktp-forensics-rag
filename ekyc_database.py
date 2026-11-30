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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_request_id (request_id),
                    INDEX idx_created_at (created_at DESC)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
                """)

                # Migrasi otomatis jika tabel lama sudah ada
                for col in ["selfie_blink_thumb", "selfie_mouth_thumb"]:
                    try:
                        cursor.execute(f"ALTER TABLE audit_records ADD COLUMN {col} LONGTEXT;")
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
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)

        # Migrasi kolom jika tabel SQLite lama sudah terbentuk
        for col in ["selfie_blink_thumb", "selfie_mouth_thumb"]:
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
    conn_sq.close()
    logger.info("Database e-KYC Aktif: SQLite Fallback")
    return "SQLite"


def save_audit_record(data: Dict[str, Any]) -> int:
    """Menyimpan satu transaksi audit ke MySQL (dengan fallback SQLite)."""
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
        "status": str(data.get("status", "REVIEW")),
        "is_approved": 1 if data.get("is_approved") else 0,
        "message": str(data.get("message", "-")),
        "ktp_face_thumb": data.get("ktp_face_thumb"),
        "selfie_face_thumb": data.get("selfie_face_thumb"),
        "selfie_blink_thumb": data.get("selfie_blink_thumb"),
        "selfie_mouth_thumb": data.get("selfie_mouth_thumb")
    }

    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            sql = """
            INSERT INTO audit_records (
                request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
                alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
                is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
                ela_score, is_tampered, biometric_score, l2_distance,
                status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
                selfie_blink_thumb, selfie_mouth_thumb
            ) VALUES (
                %(request_id)s, %(timestamp)s, %(latency_ms)s, %(nama)s, %(nik_masked)s, %(tanggal_lahir)s,
                %(alamat)s, %(wilayah_dukcapil)s, %(jenis_kelamin)s, %(agama)s, %(status_perkawinan)s, %(pekerjaan)s,
                %(is_nik_valid)s, %(is_region_consistent)s, %(is_liveness_verified)s, %(liveness_score)s,
                %(ela_score)s, %(is_tampered)s, %(biometric_score)s, %(l2_distance)s,
                %(status)s, %(is_approved)s, %(message)s, %(ktp_face_thumb)s, %(selfie_face_thumb)s,
                %(selfie_blink_thumb)s, %(selfie_mouth_thumb)s
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                is_approved = VALUES(is_approved),
                message = VALUES(message),
                selfie_blink_thumb = VALUES(selfie_blink_thumb),
                selfie_mouth_thumb = VALUES(selfie_mouth_thumb);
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
            sql_sq = """
            INSERT INTO audit_records (
                request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
                alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
                is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
                ela_score, is_tampered, biometric_score, l2_distance,
                status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
                selfie_blink_thumb, selfie_mouth_thumb
            ) VALUES (
                :request_id, :timestamp, :latency_ms, :nama, :nik_masked, :tanggal_lahir,
                :alamat, :wilayah_dukcapil, :jenis_kelamin, :agama, :status_perkawinan, :pekerjaan,
                :is_nik_valid, :is_region_consistent, :is_liveness_verified, :liveness_score,
                :ela_score, :is_tampered, :biometric_score, :l2_distance,
                :status, :is_approved, :message, :ktp_face_thumb, :selfie_face_thumb,
                :selfie_blink_thumb, :selfie_mouth_thumb
            )
            ON CONFLICT(request_id) DO UPDATE SET
                status = excluded.status,
                is_approved = excluded.is_approved,
                message = excluded.message,
                selfie_blink_thumb = excluded.selfie_blink_thumb,
                selfie_mouth_thumb = excluded.selfie_mouth_thumb;
            """
            cursor_sq = conn_sq.execute(sql_sq, clean_params)
            rec_id = cursor_sq.lastrowid
        conn_sq.close()
        return rec_id


def get_audit_records(limit: int = 100) -> List[Dict[str, Any]]:
    """Mengambil daftar riwayat transaksi dari MySQL (atau SQLite)."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
            SELECT 
                request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
                alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
                is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
                ela_score, is_tampered, biometric_score, l2_distance,
                status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
                selfie_blink_thumb, selfie_mouth_thumb
            FROM audit_records
            ORDER BY id DESC
            LIMIT %s;
            """, (limit,))
            rows = cursor.fetchall()
        conn.close()

        results = []
        for r in rows:
            results.append({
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
                "selfie_mouth_thumb": r.get("selfie_mouth_thumb")
            })
        return results

    except Exception as err:
        logger.warning(f"Gagal mengambil dari MySQL ({err}), membaca dari SQLite fallback...")
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        cursor_sq.execute("""
        SELECT 
            request_id, timestamp, latency_ms, nama, nik_masked, tanggal_lahir,
            alamat, wilayah_dukcapil, jenis_kelamin, agama, status_perkawinan, pekerjaan,
            is_nik_valid, is_region_consistent, is_liveness_verified, liveness_score,
            ela_score, is_tampered, biometric_score, l2_distance,
            status, is_approved, message, ktp_face_thumb, selfie_face_thumb,
            selfie_blink_thumb, selfie_mouth_thumb
        FROM audit_records
        ORDER BY id DESC
        LIMIT ?;
        """, (limit,))
        rows = cursor_sq.fetchall()
        conn_sq.close()

        results = []
        for r in rows:
            results.append({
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
                "selfie_mouth_thumb": r.get("selfie_mouth_thumb")
            })
        return results


def get_record_by_request_id(request_id: str) -> Optional[Dict[str, Any]]:
    """Mencari satu data audit berdasarkan Request ID."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT * FROM audit_records WHERE request_id = %s LIMIT 1;", (request_id,))
            row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None
    except Exception:
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()
        cursor_sq.execute("SELECT * FROM audit_records WHERE request_id = ? LIMIT 1;", (request_id,))
        row = cursor_sq.fetchone()
        conn_sq.close()
        return dict(row) if row else None


def get_compliance_metrics() -> Dict[str, Any]:
    """Menghitung metrik kepatuhan langsung dari database MySQL."""
    try:
        conn = get_mysql_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS total FROM audit_records;")
            total = cursor.fetchone()["total"]

            if total == 0:
                conn.close()
                return {
                    "total_verifications": 0,
                    "approved_count": 0,
                    "rejected_count": 0,
                    "approval_rate": "0%",
                    "fraud_blocked": 0,
                    "avg_latency_ms": 0.0,
                    "db_engine": "MySQL (ekyc_bank_db)"
                }

            cursor.execute("SELECT COUNT(*) AS approved FROM audit_records WHERE is_approved = 1;")
            approved = cursor.fetchone()["approved"]

            cursor.execute("SELECT COUNT(*) AS rejected FROM audit_records WHERE is_approved = 0;")
            rejected = cursor.fetchone()["rejected"]

            cursor.execute("SELECT COUNT(*) AS fraud FROM audit_records WHERE status LIKE '%REJECTED%';")
            fraud = cursor.fetchone()["fraud"]

            cursor.execute("SELECT AVG(latency_ms) AS avg_lat FROM audit_records;")
            avg_lat = round(cursor.fetchone()["avg_lat"] or 0.0, 1)

        conn.close()
        approval_rate = f"{round((approved / total) * 100, 1)}%"

        return {
            "total_verifications": total,
            "approved_count": approved,
            "rejected_count": rejected,
            "approval_rate": approval_rate,
            "fraud_blocked": fraud,
            "avg_latency_ms": avg_lat,
            "db_engine": "MySQL (ekyc_bank_db)"
        }

    except Exception as err:
        logger.warning(f"Gagal hitung metrik dari MySQL ({err}), menggunakan SQLite fallback...")
        conn_sq = get_sqlite_connection()
        cursor_sq = conn_sq.cursor()

        cursor_sq.execute("SELECT COUNT(*) AS total FROM audit_records;")
        total = cursor_sq.fetchone()["total"]

        if total == 0:
            conn_sq.close()
            return {
                "total_verifications": 0,
                "approved_count": 0,
                "rejected_count": 0,
                "approval_rate": "0%",
                "fraud_blocked": 0,
                "avg_latency_ms": 0.0,
                "db_engine": "SQLite (Fallback)"
            }

        cursor_sq.execute("SELECT COUNT(*) AS approved FROM audit_records WHERE is_approved = 1;")
        approved = cursor_sq.fetchone()["approved"]

        cursor_sq.execute("SELECT COUNT(*) AS rejected FROM audit_records WHERE is_approved = 0;")
        rejected = cursor_sq.fetchone()["rejected"]

        cursor_sq.execute("SELECT COUNT(*) AS fraud FROM audit_records WHERE status LIKE '%REJECTED%';")
        fraud = cursor_sq.fetchone()["fraud"]

        cursor_sq.execute("SELECT AVG(latency_ms) AS avg_lat FROM audit_records;")
        avg_lat = round(cursor_sq.fetchone()["avg_lat"] or 0.0, 1)

        conn_sq.close()
        approval_rate = f"{round((approved / total) * 100, 1)}%"

        return {
            "total_verifications": total,
            "approved_count": approved,
            "rejected_count": rejected,
            "approval_rate": approval_rate,
            "fraud_blocked": fraud,
            "avg_latency_ms": avg_lat,
            "db_engine": "SQLite (Fallback)"
        }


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
    event_type = "kyc.verified.approved" if audit_entry.get("is_approved") else "kyc.verified.rejected"
    
    payload = {
        "event": event_type,
        "request_id": audit_entry.get("request_id"),
        "timestamp": audit_entry.get("timestamp"),
        "account_action": "ACTIVATE_SAVINGS_ACCOUNT" if audit_entry.get("is_approved") else "HOLD_FOR_MANUAL_REVIEW",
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
