"""
Modul Database Wilayah Kemendagri / Dukcapil Indonesia (Nasional Lengkap)
Memuat seluruh hierarki administratif Kepmendagri dari data/kemendagri_wilayah.json:
- Digit 1-2: Kode Provinsi (38 Provinsi Resmi RI)
- Digit 3-4: Kode Kabupaten / Kota (514 Kab/Kota Se-Indonesia)
- Digit 5-6: Kode Kecamatan (7.285 Kecamatan Resmi Dukcapil)
Mendeteksi anomali pemalsuan KTP (Address & Region Spoofing Detection).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("eKYC-Dukcapil-Wilayah")

_DATA_FILE = Path(__file__).resolve().parent / "data" / "kemendagri_wilayah.json"

# Fallback minimal provinsi bila berkas JSON hilang
_FALLBACK_PROVINSI: Dict[str, str] = {
    "11": "ACEH", "12": "SUMATERA UTARA", "13": "SUMATERA BARAT", "14": "RIAU",
    "15": "JAMBI", "16": "SUMATERA SELATAN", "17": "BENGKULU", "18": "LAMPUNG",
    "19": "KEPULAUAN BANGKA BELITUNG", "21": "KEPULAUAN RIAU", "31": "DKI JAKARTA",
    "32": "JAWA BARAT", "33": "JAWA TENGAH", "34": "DI YOGYAKARTA", "35": "JAWA TIMUR",
    "36": "BANTEN", "51": "BALI", "52": "NUSA TENGGARA BARAT", "53": "NUSA TENGGARA TIMUR",
    "61": "KALIMANTAN BARAT", "62": "KALIMANTAN TENGAH", "63": "KALIMANTAN SELATAN",
    "64": "KALIMANTAN TIMUR", "65": "KALIMANTAN UTARA", "71": "SULAWESI UTARA",
    "72": "SULAWESI TENGAH", "73": "SULAWESI SELATAN", "74": "SULAWESI TENGGARA",
    "75": "GORONTALO", "76": "SULAWESI BARAT", "81": "MALUKU", "82": "MALUKU UTARA",
    "91": "PAPUA", "92": "PAPUA BARAT", "93": "PAPUA SELATAN", "94": "PAPUA TENGAH",
    "95": "PAPUA PEGUNUNGAN", "96": "PAPUA BARAT DAYA",
}


def _load_kemendagri_dataset() -> tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Memuat seluruh master kode 38 Provinsi, 514 Kab/Kota, & 7.285 Kecamatan dari JSON."""
    if _DATA_FILE.exists():
        try:
            payload = json.loads(_DATA_FILE.read_text(encoding="utf-8"))
            provs = {str(k): str(v).upper() for k, v in payload.get("provinsi", {}).items()}
            kabs = {str(k): str(v).upper() for k, v in payload.get("kabkota", {}).items()}
            kecs = {str(k): str(v).upper() for k, v in payload.get("kecamatan", {}).items()}
            if len(provs) >= 34 and len(kabs) >= 500:
                return provs, kabs, kecs
        except Exception as exc:
            logger.warning("Gagal memuat kemendagri_wilayah.json: %s", exc)
    return dict(_FALLBACK_PROVINSI), {}, {}


KODE_PROVINSI, KODE_KABKOTA, KODE_KECAMATAN = _load_kemendagri_dataset()


def get_dataset_stats() -> Dict[str, int]:
    """Mengembalikan jumlah entitas wilayah nasional aktif di memori."""
    return {
        "provinsi": len(KODE_PROVINSI),
        "kabkota": len(KODE_KABKOTA),
        "kecamatan": len(KODE_KECAMATAN),
    }


def parse_nik_region(nik: str) -> Dict[str, Any]:
    """
    Membedah 6 digit pertama NIK menjadi data wilayah administratif Kemendagri lengkap:
    - Digit 1-2: Provinsi (38 Provinsi)
    - Digit 1-4: Kabupaten / Kota (514 Kab/Kota)
    - Digit 1-6: Kecamatan (7.285 Kecamatan)
    """
    clean_nik = "".join(c for c in str(nik).strip() if c.isdigit())
    if len(clean_nik) < 6:
        return {
            "is_region_valid": False,
            "kode_provinsi": None,
            "provinsi": "TIDAK DIKETAHUI",
            "kode_kabkota": None,
            "kabupaten_kota": "TIDAK DIKETAHUI",
            "kode_kecamatan": None,
            "kecamatan": None,
            "formatted_region": "-",
        }

    prov_code = clean_nik[:2]
    kab_code = clean_nik[:4]
    kec_code = clean_nik[:6]

    prov_name = KODE_PROVINSI.get(prov_code)
    kab_name = KODE_KABKOTA.get(kab_code)
    kec_name = KODE_KECAMATAN.get(kec_code)

    # Validasi hierarki resmi Kemendagri: provinsi + kab/kota harus terdaftar (dan kecamatan bila kamus lengkap termuat)
    is_valid = bool(prov_name)
    if KODE_KABKOTA:
        is_valid = is_valid and bool(kab_name)
    if KODE_KECAMATAN:
        is_valid = is_valid and bool(kec_name)

    prov_display = prov_name or f"PROVINSI TIDAK TERDAFTAR ({prov_code})"
    kab_display = kab_name or f"KAB/KOTA TIDAK TERDAFTAR ({kab_code})"

    parts = []
    if kec_name:
        parts.append(f"Kec. {kec_name.title()}")
    if kab_name:
        parts.append(kab_name.title())
    if prov_name:
        parts.append(prov_name.title())

    formatted = ", ".join(parts) if parts else f"Kode Wilayah Tidak Terdaftar ({kec_code})"

    return {
        "is_region_valid": is_valid,
        "kode_provinsi": prov_code,
        "provinsi": prov_display,
        "kode_kabkota": kab_code,
        "kabupaten_kota": kab_display,
        "kode_kecamatan": kec_code,
        "kecamatan": kec_name,
        "formatted_region": formatted,
    }


def verify_region_consistency(
    nik: str,
    provinsi_fisik: Optional[str] = None,
    kabupaten_fisik: Optional[str] = None,
    alamat_fisik: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Forensik Anti-Fraud Kemendagri Penuh:
    Mengecek validitas kode wilayah NIK terhadap 38 Provinsi / 514 Kab-Kota / 7.285 Kecamatan
    serta konsistensinya dengan teks wilayah pada fisik KTP.
    """
    reg_info = parse_nik_region(nik)
    if not reg_info["is_region_valid"]:
        return {
            "is_region_consistent": False,
            "region_info": reg_info,
            "keterangan": "Kode wilayah 6-digit NIK (Provinsi/Kab/Kecamatan) tidak terdaftar pada master Kemendagri.",
        }

    prov_nik = reg_info["provinsi"].upper()
    kab_nik = reg_info["kabupaten_kota"].upper()
    kec_nik = (reg_info["kecamatan"] or "").upper()

    combined_physical = " ".join([
        str(provinsi_fisik or "").upper(),
        str(kabupaten_fisik or "").upper(),
        str(alamat_fisik or "").upper(),
    ])
    for kw in ["PROVINSI", "KABUPATEN", "KOTA", "KAB.", "KECAMATAN", "KEC.", "DESA", "KELURAHAN"]:
        combined_physical = combined_physical.replace(kw, "")

    prov_clean = prov_nik.replace("DAERAH KHUSUS IBUKOTA", "DKI").replace("DAERAH ISTIMEWA", "DI")
    prov_words = [w for w in prov_clean.split() if len(w) > 2]
    prov_match = any(word in combined_physical for word in prov_words) if prov_words else True

    kab_clean = kab_nik.replace("KABUPATEN", "").replace("KOTA", "").strip()
    kab_words = [w for w in kab_clean.split() if len(w) > 2]
    kab_match = any(word in combined_physical for word in kab_words) if kab_words else False

    kec_match = bool(kec_nik and (kec_nik in combined_physical))

    has_prov_text = bool(provinsi_fisik and str(provinsi_fisik).strip() not in ("", "-"))
    has_kab_text = bool(kabupaten_fisik and str(kabupaten_fisik).strip() not in ("", "-"))

    if has_prov_text and not prov_match:
        is_consistent = False
    elif has_kab_text and not kab_match:
        is_consistent = False
    elif combined_physical.strip():
        is_consistent = prov_match or kab_match or kec_match
    else:
        is_consistent = reg_info["is_region_valid"]

    if is_consistent:
        keterangan = f"Wilayah NIK Kemendagri ({reg_info['formatted_region']}) sinkron dengan teks fisik KTP."
    else:
        keterangan = (
            f"Peringatan Anomali Wilayah: NIK terdaftar di {reg_info['formatted_region']}, "
            "namun fisik KTP mencantumkan wilayah berbeda."
        )

    return {
        "is_region_consistent": is_consistent,
        "region_info": reg_info,
        "keterangan": keterangan,
    }


def validate_nik_structure(nik: str) -> Dict[str, Any]:
    """
    Memvalidasi format 16-digit NIK, kode tanggal lahir (+40 perempuan),
    nomor seri non-nol, serta validitas kode wilayah 6-digit Kemendagri.
    """
    clean_nik = "".join(c for c in str(nik or "").strip() if c.isdigit())
    if len(clean_nik) != 16:
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": "-",
            "reason": "NIK wajib terdiri dari tepat 16 digit angka.",
        }

    reg_info = parse_nik_region(clean_nik)
    if not reg_info.get("is_region_valid"):
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
            "region": reg_info,
            "reason": f"Kode wilayah 6-digit NIK ({clean_nik[:6]}) tidak terdaftar pada master Kemendagri.",
        }

    try:
        dd_raw = int(clean_nik[6:8])
        mm = int(clean_nik[8:10])
    except ValueError:
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
            "region": reg_info,
            "reason": "Format tanggal lahir pada digit ke-7 sampai ke-10 NIK tidak valid.",
        }

    is_female = 41 <= dd_raw <= 71
    is_male = 1 <= dd_raw <= 31
    if not (is_male or is_female) or not (1 <= mm <= 12):
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
            "region": reg_info,
            "reason": "Kode tanggal atau bulan lahir pada NIK berada di luar rentang kalender yang sah.",
        }

    day = dd_raw - 40 if is_female else dd_raw
    max_days = {
        1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30,
        7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
    }
    if day > max_days.get(mm, 31):
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
            "region": reg_info,
            "reason": "Tanggal lahir yang dikodekan dalam NIK tidak valid untuk bulan tersebut.",
        }

    if clean_nik[12:16] == "0000":
        return {
            "is_valid": False,
            "nik": clean_nik,
            "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
            "region": reg_info,
            "reason": "Nomor urut pendaftaran NIK (4 digit terakhir) tidak valid.",
        }

    return {
        "is_valid": True,
        "nik": clean_nik,
        "nik_masked": f"{clean_nik[:6]}******{clean_nik[-4:]}",
        "gender": "Perempuan" if is_female else "Laki-laki",
        "region": reg_info,
        "reason": f"NIK valid terdaftar pada wilayah {reg_info['formatted_region']}.",
    }


if __name__ == "__main__":
    stats = get_dataset_stats()
    print(f"=== DATASET KEMENDAGRI AKTIF: {stats} ===")
    for sample_nik in ["3171010101900001", "5171010101950001", "9301010101990001"]:
        info = parse_nik_region(sample_nik)
        print(sample_nik, "->", info["formatted_region"], "| Valid:", info["is_region_valid"])
