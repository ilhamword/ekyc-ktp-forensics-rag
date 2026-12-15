"""
Hermes Diagnostic & Investigation Agent (On-Premise / PII-Safe)

Menjalankan investigasi akar masalah (Root Cause Analysis) secara terstruktur
ketika verifikasi e-KYC berstatus MANUAL_REVIEW atau REJECTED:
1. Tool `inspect_signal_quality`: membedakan kendala akuisisi (glare laminasi,
   blur, pencahayaan ekstrem, kegagalan deskew) dari kecurangan dokumen.
2. Tool `inspect_identity_and_region_forensics`: mengevaluasi integritas ELA,
   konsistensi matematis NIK 16-digit (+40 female offset), dan master Kemendagri.
3. Tool `inspect_biometric_and_liveness`: membedakan zona abu-abu biometrik
   (0.62 < L2 <= 0.85), screen replay (2D FFT Moire), clone frame, & passive spoof.
4. Tool `query_compliance_rag`: menarik SOP & klausul resmi POJK/UU PDP secara
   lokal tanpa mengirim PII ke Cloud LLM.
"""

from __future__ import annotations

import os
import re
import json
import time
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

import rag_knowledge_service

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

logger = logging.getLogger("Hermes-Diagnostic-Agent")

_ALLOWED_ACTIONS = {
    "REQUEST_RECAPTURE",
    "MANUAL_APPROVE_CANDIDATE",
    "ESCALATE_FRAUD_REVIEW",
    "REJECT_AND_WATCHLIST",
}
_ALLOWED_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
_REQUIRED_OLLAMA_KEYS = {
    "primary_root_cause_code",
    "severity",
    "recommended_action",
    "recommended_action_label",
    "summary",
    "confidence",
}


def _get_ollama_config() -> Dict[str, Any]:
    """Membaca konfigurasi Ollama lokal dari environment (.env)."""
    base_url = (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
    model = (os.getenv("OLLAMA_MODEL") or "hermes3:3b").strip() or "hermes3:3b"
    try:
        num_gpu = int((os.getenv("OLLAMA_NUM_GPU") or "-1").strip())
        if num_gpu < -1:
            num_gpu = -1
    except ValueError:
        num_gpu = -1
    try:
        timeout_sec = float((os.getenv("OLLAMA_TIMEOUT_SECONDS") or "10.0").strip())
        timeout_sec = max(1.0, min(30.0, timeout_sec))
    except ValueError:
        timeout_sec = 10.0
    keep_alive = (os.getenv("OLLAMA_KEEP_ALIVE") or "2m").strip() or "2m"
    return {
        "base_url": base_url,
        "model": model,
        "num_gpu": num_gpu,
        "timeout_sec": timeout_sec,
        "keep_alive": keep_alive,
    }


def _tool_inspect_signal_quality(kyc_result: Dict[str, Any]) -> Dict[str, Any]:
    """Tool 1: Inspeksi kualitas citra KTP, glare, blur, dan kelengkapan ekstraksi OCR."""
    t0 = time.perf_counter()
    anti_fraud = kyc_result.get("validasi_anti_fraud") or {}
    qg = anti_fraud.get("quality_gate") or {}
    auto_crop = kyc_result.get("auto_crop") or {}
    eks = kyc_result.get("data_ekstraksi") or {}

    findings: List[Dict[str, Any]] = []
    glare_sev = str(qg.get("glare_severity", "LOW")).upper()
    glare_ratio = float(qg.get("glare_ratio", 0.0) or 0.0)
    blur_sev = str(qg.get("blur_severity", "LOW")).upper()
    blur_var = float(qg.get("blur_laplacian_var", 0.0) or 0.0)

    if glare_sev in ("MODERATE", "HIGH"):
        findings.append({
            "category": "IMAGE_QUALITY",
            "code": "KTP_LAMINATION_GLARE",
            "severity": "HIGH" if glare_sev == "HIGH" else "MEDIUM",
            "evidence": (
                f"Terdeteksi pantulan kilau cahaya (glare {glare_sev}) pada {glare_ratio * 100:.1f}% "
                f"area kartu KTP (blob maks {float(qg.get('glare_max_blob_ratio', 0.0)) * 100:.1f}%)."
            ),
        })

    if qg.get("is_blurry") or blur_sev in ("MODERATE", "HIGH"):
        findings.append({
            "category": "IMAGE_QUALITY",
            "code": "KTP_MOTION_OR_FOCUS_BLUR",
            "severity": "HIGH" if blur_sev == "HIGH" else "MEDIUM",
            "evidence": f"Ketajaman KTP rendah (Laplacian variance={blur_var}, tingkat={blur_sev}).",
        })

    if qg.get("is_overexposed") or qg.get("is_underexposed"):
        findings.append({
            "category": "IMAGE_QUALITY",
            "code": "KTP_EXPOSURE_ANOMALY",
            "severity": "MEDIUM",
            "evidence": (
                f"Pencahayaan KTP tidak optimal (mean_brightness={qg.get('mean_brightness', '-')}, "
                f"overexposed={bool(qg.get('is_overexposed'))}, underexposed={bool(qg.get('is_underexposed'))})."
            ),
        })

    if qg.get("is_low_resolution"):
        findings.append({
            "category": "IMAGE_QUALITY",
            "code": "LOW_RESOLUTION_INPUT",
            "severity": "MEDIUM",
            "evidence": f"Resolusi gambar terlalu kecil ({qg.get('width', 0)}x{qg.get('height', 0)}px).",
        })

    nik_val = str(eks.get("nik") or eks.get("nik_masked") or "")
    nama_val = str(eks.get("nama") or "")
    if not nik_val or "TIDAK TERBACA" in nik_val.upper():
        findings.append({
            "category": "OCR_EXTRACTION",
            "code": "OCR_NIK_UNREADABLE",
            "severity": "HIGH",
            "evidence": "16-digit NIK gagal diekstrak dari citra KTP oleh engine OCR.",
        })
    if not nama_val or nama_val == "-" or "TIDAK TERDETEKSI" in nama_val.upper():
        findings.append({
            "category": "OCR_EXTRACTION",
            "code": "OCR_NAME_INCOMPLETE",
            "severity": "LOW",
            "evidence": "Field Nama pada KTP tidak terbaca lengkap oleh OCR.",
        })

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tool": "inspect_signal_quality",
        "status": "ISSUE_FOUND" if findings else "CLEAN",
        "duration_ms": duration_ms,
        "summary": (
            f"Ditemukan {len(findings)} isu sinyal/OCR pada citra KTP."
            if findings
            else f"Kualitas citra KTP memadai (Quality Score={qg.get('quality_score', '-')}, Deskewed={bool(auto_crop.get('is_deskewed'))})."
        ),
        "observations": {
            "quality_verdict": qg.get("verdict"),
            "quality_score": qg.get("quality_score"),
            "glare_severity": glare_sev,
            "blur_severity": blur_sev,
            "is_deskewed": bool(auto_crop.get("is_deskewed")),
        },
        "findings": findings,
    }


def _tool_inspect_identity_and_region_forensics(kyc_result: Dict[str, Any]) -> Dict[str, Any]:
    """Tool 2: Inspeksi forensik manipulasi ELA, konsistensi NIK-DoB, dan wilayah Kemendagri."""
    t0 = time.perf_counter()
    anti_fraud = kyc_result.get("validasi_anti_fraud") or {}
    ela = anti_fraud.get("ela_forensik") or {}
    eks = kyc_result.get("data_ekstraksi") or {}

    findings: List[Dict[str, Any]] = []

    if ela.get("is_tampered"):
        findings.append({
            "category": "DOCUMENT_FORENSICS",
            "code": "DOCUMENT_TAMPERING_ELA",
            "severity": "CRITICAL",
            "evidence": (
                f"ELA mendeteksi anomali kompresi piksel (integrity_score={ela.get('integrity_score', '-')}%, "
                f"verdict={ela.get('verdict', 'SUSPECTED_TAMPERING')}). Indikasi manipulasi digital."
            ),
        })

    if anti_fraud.get("is_nik_valid") is False:
        nik_digits = "".join(ch for ch in str(eks.get("nik") or eks.get("nik_masked") or "") if ch.isdigit())
        if len(nik_digits) == 16 or (eks.get("nik_masked") and "*" in str(eks.get("nik_masked"))):
            findings.append({
                "category": "IDENTITY_CONSISTENCY",
                "code": "NIK_DOB_MISMATCH",
                "severity": "HIGH",
                "evidence": str(
                    anti_fraud.get("keterangan")
                    or f"NIK (DoB={anti_fraud.get('tanggal_lahir_nik')}) tidak sinkron dengan tanggal lahir fisik ({anti_fraud.get('tanggal_lahir_fisik')})."
                ),
            })

    if anti_fraud.get("is_region_consistent") is False:
        findings.append({
            "category": "IDENTITY_CONSISTENCY",
            "code": "KEMENDAGRI_REGION_MISMATCH",
            "severity": "HIGH",
            "evidence": str(
                anti_fraud.get("keterangan_wilayah")
                or f"Kode wilayah 6-digit NIK ({anti_fraud.get('wilayah_dukcapil', '-')}) tidak cocok dengan teks wilayah fisik KTP."
            ),
        })

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tool": "inspect_identity_and_region_forensics",
        "status": "ISSUE_FOUND" if findings else "CLEAN",
        "duration_ms": duration_ms,
        "summary": (
            f"Ditemukan {len(findings)} anomali forensik dokumen/NIK/wilayah."
            if findings
            else "Integritas ELA, konsistensi NIK-DoB, dan wilayah Kemendagri terverifikasi bersih."
        ),
        "observations": {
            "ela_is_tampered": bool(ela.get("is_tampered", False)),
            "ela_integrity_score": ela.get("integrity_score"),
            "is_nik_valid": anti_fraud.get("is_nik_valid"),
            "is_region_consistent": anti_fraud.get("is_region_consistent"),
            "wilayah_dukcapil": anti_fraud.get("wilayah_dukcapil"),
        },
        "findings": findings,
    }


def _tool_inspect_biometric_and_liveness(kyc_result: Dict[str, Any]) -> Dict[str, Any]:
    """Tool 3: Inspeksi biometrik FaceNet/ArcFace, zona abu-abu L2, 2D FFT Moire, dan Active Liveness."""
    t0 = time.perf_counter()
    bio = kyc_result.get("biometrik_wajah") or {}
    liveness = bio.get("liveness") or {}
    active_seq = liveness.get("active_sequence") or {}

    findings: List[Dict[str, Any]] = []
    l2_dist = bio.get("l2_distance")
    sim_score = bio.get("similarity_score")
    liveness_verdict = str(liveness.get("verdict") or "")
    active_verdict = str(active_seq.get("verdict") or "")

    if liveness.get("moire_detected") or liveness_verdict == "SUSPECTED_SCREEN_REPLAY":
        findings.append({
            "category": "LIVENESS_SPOOF",
            "code": "SCREEN_REPLAY_MOIRE",
            "severity": "CRITICAL",
            "evidence": (
                f"Analisis 2D FFT mendeteksi pola grid piksel layar (fft_peak_spike={liveness.get('fft_peak_spike', '-')}, "
                f"high_freq_ratio={liveness.get('fft_high_freq_ratio', '-')})."
            ),
        })
    elif active_verdict == "STATIC_FRAME_CLONE":
        findings.append({
            "category": "LIVENESS_SPOOF",
            "code": "STATIC_FRAME_CLONE",
            "severity": "CRITICAL",
            "evidence": f"3 frame Active Liveness terdeteksi identik/kloning (min_frame_diff={active_seq.get('min_frame_diff', '-')}).",
        })
    elif active_verdict in ("LANDMARK_BLINK_NOT_DETECTED", "LANDMARK_MOUTH_NOT_DETECTED", "NO_FACIAL_MOTION"):
        findings.append({
            "category": "LIVENESS_CHALLENGE",
            "code": active_verdict,
            "severity": "HIGH",
            "evidence": str(active_seq.get("keterangan") or f"Tantangan Active Liveness gagal ({active_verdict})."),
        })
    elif liveness.get("is_live") is False:
        findings.append({
            "category": "LIVENESS_SPOOF",
            "code": "PASSIVE_LIVENESS_SPOOF",
            "severity": "HIGH",
            "evidence": (
                f"Passive liveness gagal (score={liveness.get('liveness_score', '-')}%, "
                f"laplacian={liveness.get('laplacian_var', '-')}, skin_ratio={liveness.get('skin_ratio', '-')})."
            ),
        })
    elif liveness.get("liveness_score") is not None and float(liveness.get("liveness_score", 98.0)) < 78.0:
        findings.append({
            "category": "LIVENESS_BORDERLINE",
            "code": "PASSIVE_LIVENESS_BORDERLINE",
            "severity": "MEDIUM",
            "evidence": f"Skor passive liveness berada di zona borderline ({liveness.get('liveness_score')}% < 78.0%).",
        })

    gray_thr = float(bio.get("gray_zone_l2_threshold") or 0.62)
    pass_thr = float(bio.get("match_l2_threshold") or 0.85)

    if bio.get("is_match") is False:
        findings.append({
            "category": "BIOMETRIC_MATCH",
            "code": "BIOMETRIC_IDENTITY_MISMATCH",
            "severity": "HIGH",
            "evidence": (
                f"Wajah selfie tidak cocok dengan pasfoto KTP (similarity={sim_score}%, L2={l2_dist}, batas <= {pass_thr:.2f})."
            ),
        })
    elif bio.get("is_match") is True and l2_dist is not None and float(l2_dist) > gray_thr:
        findings.append({
            "category": "BIOMETRIC_BORDERLINE",
            "code": "BIOMETRIC_GRAY_ZONE",
            "severity": "MEDIUM",
            "evidence": (
                f"Kemiripan biometrik masuk zona abu-abu review manual (L2={float(l2_dist):.4f} > {gray_thr:.2f}, batas <= {pass_thr:.2f}; "
                f"similarity={sim_score}%)."
            ),
        })

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tool": "inspect_biometric_and_liveness",
        "status": "ISSUE_FOUND" if findings else "CLEAN",
        "duration_ms": duration_ms,
        "summary": (
            f"Ditemukan {len(findings)} catatan pada biometrik wajah atau uji liveness."
            if findings
            else f"Biometrik cocok (L2={l2_dist}, score={sim_score}%) dan seluruh uji liveness lolos."
        ),
        "observations": {
            "is_match": bio.get("is_match"),
            "l2_distance": l2_dist,
            "similarity_score": sim_score,
            "is_live": liveness.get("is_live"),
            "liveness_verdict": liveness_verdict or None,
            "moire_detected": bool(liveness.get("moire_detected", False)),
            "active_sequence_verdict": active_verdict or None,
        },
        "findings": findings,
    }


def _build_rag_query_from_findings(findings: List[Dict[str, Any]]) -> str:
    """Menyusun query bebas-PII untuk menarik regulasi POJK/UU PDP & SOP penanganan."""
    codes = {f["code"] for f in findings}
    topics: List[str] = ["POJK 8 2023 verifikasi elektronik non tatap muka"]

    if "DOCUMENT_TAMPERING_ELA" in codes:
        topics.append("manipulasi digital ELA photoshop rejected tampered document")
    if codes & {"SCREEN_REPLAY_MOIRE", "STATIC_FRAME_CLONE", "PASSIVE_LIVENESS_SPOOF", "LANDMARK_BLINK_NOT_DETECTED", "LANDMARK_MOUTH_NOT_DETECTED"}:
        topics.append("anti spoofing liveness layar kamera kedipan mata")
    if codes & {"BIOMETRIC_IDENTITY_MISMATCH", "BIOMETRIC_GRAY_ZONE"}:
        topics.append("ambang batas FaceNet L2 distance 0.62 0.85 biometrik")
    if codes & {"NIK_DOB_MISMATCH", "KEMENDAGRI_REGION_MISMATCH"}:
        topics.append("validasi NIK tanggal lahir Dukcapil Kemendagri")
    if codes & {"KTP_LAMINATION_GLARE", "KTP_MOTION_OR_FOCUS_BLUR", "OCR_NIK_UNREADABLE"}:
        topics.append("SOP review manual eskalasi fraud audit trail UU PDP")

    return " ".join(topics)


def _tool_query_compliance_rag(findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tool 4: Query lokal ke Knowledge Base regulasi POJK/UU PDP/SOP (Zero PII Leakage)."""
    t0 = time.perf_counter()
    query = _build_rag_query_from_findings(findings)
    chunks = rag_knowledge_service.retrieve_relevant_chunks(query, top_k=3)
    clauses = rag_knowledge_service.extract_legal_clauses(chunks)

    if not clauses:
        clauses = [
            "POJK No. 8 Tahun 2023 Pasal 21",
            "POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)",
            "UU No. 27 Tahun 2022 (UU PDP) Pasal 4 ayat (2) huruf b",
        ]

    sources = [f"{c['source']} ({c['section']})" for c in chunks]
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tool": "query_compliance_rag",
        "status": "RETRIEVED" if chunks else "DEFAULT_CLAUSES",
        "duration_ms": duration_ms,
        "summary": f"Menarik {len(clauses)} sitasi regulasi dari {len(chunks)} chunk Knowledge Base (lokal, zero PII).",
        "observations": {
            "query_pii_free": True,
            "chunks_retrieved": len(chunks),
            "clauses_found": clauses,
            "sources": sources,
        },
        "clauses": clauses,
        "sources": sources,
    }


def _select_primary_recommendation(
    findings: List[Dict[str, Any]],
    decision_tier: str,
) -> Dict[str, Any]:
    """Menentukan akar masalah utama, tingkat keparahan, dan aksi yang disarankan bagi reviewer."""
    priority_order = [
        "DOCUMENT_TAMPERING_ELA",
        "SCREEN_REPLAY_MOIRE",
        "STATIC_FRAME_CLONE",
        "PASSIVE_LIVENESS_SPOOF",
        "BIOMETRIC_IDENTITY_MISMATCH",
        "NIK_DOB_MISMATCH",
        "KEMENDAGRI_REGION_MISMATCH",
        "LANDMARK_BLINK_NOT_DETECTED",
        "LANDMARK_MOUTH_NOT_DETECTED",
        "NO_FACIAL_MOTION",
        "KTP_LAMINATION_GLARE",
        "KTP_MOTION_OR_FOCUS_BLUR",
        "OCR_NIK_UNREADABLE",
        "BIOMETRIC_GRAY_ZONE",
        "PASSIVE_LIVENESS_BORDERLINE",
        "KTP_EXPOSURE_ANOMALY",
        "LOW_RESOLUTION_INPUT",
        "OCR_NAME_INCOMPLETE",
    ]
    by_code = {f["code"]: f for f in findings}
    primary = None
    for code in priority_order:
        if code in by_code:
            primary = by_code[code]
            break
    if primary is None and findings:
        primary = findings[0]

    code = primary["code"] if primary else "GENERAL_REVIEW_REQUIRED"

    action_map: Dict[str, Dict[str, Any]] = {
        "DOCUMENT_TAMPERING_ELA": {
            "severity": "CRITICAL",
            "action": "REJECT_AND_WATCHLIST",
            "label": "Tolak Permanen & Eskalasi Fraud (Dugaan Manipulasi Digital ELA)",
            "confidence": 0.96,
        },
        "SCREEN_REPLAY_MOIRE": {
            "severity": "CRITICAL",
            "action": "ESCALATE_FRAUD_REVIEW",
            "label": "Tolak & Investigasi Spoofing (Terdeteksi Pola Layar FFT Moiré)",
            "confidence": 0.95,
        },
        "STATIC_FRAME_CLONE": {
            "severity": "CRITICAL",
            "action": "ESCALATE_FRAUD_REVIEW",
            "label": "Tolak & Blokir Sesi (Kloning Frame / Bypass Kamera)",
            "confidence": 0.97,
        },
        "PASSIVE_LIVENESS_SPOOF": {
            "severity": "HIGH",
            "action": "ESCALATE_FRAUD_REVIEW",
            "label": "Tolak & Periksa Ulang Bukti Liveness (Indikasi Foto Cetak/Layar)",
            "confidence": 0.91,
        },
        "BIOMETRIC_IDENTITY_MISMATCH": {
            "severity": "HIGH",
            "action": "REJECT_AND_WATCHLIST",
            "label": "Tolak Verifikasi (Wajah Tidak Cocok dengan Pasfoto KTP)",
            "confidence": 0.94,
        },
        "NIK_DOB_MISMATCH": {
            "severity": "HIGH",
            "action": "ESCALATE_FRAUD_REVIEW",
            "label": "Tolak Verifikasi (Konflik Matematis NIK vs Tanggal Lahir KTP)",
            "confidence": 0.95,
        },
        "KEMENDAGRI_REGION_MISMATCH": {
            "severity": "HIGH",
            "action": "ESCALATE_FRAUD_REVIEW",
            "label": "Tolak Verifikasi (Anomali Wilayah 6-Digit NIK Kemendagri)",
            "confidence": 0.93,
        },
        "LANDMARK_BLINK_NOT_DETECTED": {
            "severity": "MEDIUM",
            "action": "REQUEST_RECAPTURE",
            "label": "Minta Ulangi Uji Liveness (Kedipan Mata Tidak Terdeteksi)",
            "confidence": 0.88,
        },
        "LANDMARK_MOUTH_NOT_DETECTED": {
            "severity": "MEDIUM",
            "action": "REQUEST_RECAPTURE",
            "label": "Minta Ulangi Uji Liveness (Gerakan Mulut/Senyum Tidak Terdeteksi)",
            "confidence": 0.88,
        },
        "KTP_LAMINATION_GLARE": {
            "severity": "MEDIUM",
            "action": "REQUEST_RECAPTURE",
            "label": "Minta Foto Ulang KTP Tanpa Flash / Pantulan Glare Laminasi",
            "confidence": 0.90,
        },
        "KTP_MOTION_OR_FOCUS_BLUR": {
            "severity": "MEDIUM",
            "action": "REQUEST_RECAPTURE",
            "label": "Minta Foto Ulang KTP Lebih Tajam & Tidak Blur",
            "confidence": 0.89,
        },
        "OCR_NIK_UNREADABLE": {
            "severity": "MEDIUM",
            "action": "REQUEST_RECAPTURE",
            "label": "Minta Foto Ulang KTP (Area NIK Tidak Terbaca Jelas)",
            "confidence": 0.87,
        },
        "BIOMETRIC_GRAY_ZONE": {
            "severity": "MEDIUM",
            "action": "MANUAL_APPROVE_CANDIDATE",
            "label": "Bandingkan Pasfoto KTP vs Selfie Secara Manual (Skor Borderline 0.62 < L2 <= 0.85)",
            "confidence": 0.84,
        },
        "PASSIVE_LIVENESS_BORDERLINE": {
            "severity": "MEDIUM",
            "action": "MANUAL_APPROVE_CANDIDATE",
            "label": "Tinjau Pencahayaan Selfie & Frame Liveness 3-Tahap",
            "confidence": 0.82,
        },
    }

    rec = action_map.get(
        code,
        {
            "severity": "HIGH" if decision_tier == "REJECTED" else "MEDIUM",
            "action": "ESCALATE_FRAUD_REVIEW" if decision_tier == "REJECTED" else "MANUAL_APPROVE_CANDIDATE",
            "label": "Tinjauan Manual Staf Kepatuhan Sebelum Keputusan Final",
            "confidence": 0.80,
        },
    )

    return {
        "primary_code": code,
        "primary_evidence": primary["evidence"] if primary else "Indikator memerlukan verifikasi manual.",
        **rec,
    }


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Mengurai string JSON dari output Ollama dan memvalidasi kontrak skema terstruktur."""
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama JSON output must be a JSON object.")

    missing = _REQUIRED_OLLAMA_KEYS - set(parsed.keys())
    if missing:
        raise ValueError(f"Missing required JSON keys from Ollama: {sorted(missing)}")

    code = str(parsed["primary_root_cause_code"]).strip().upper()
    if not re.match(r"^[A-Z0-9_]{3,64}$", code):
        raise ValueError(f"Invalid primary_root_cause_code: {code}")

    severity = str(parsed["severity"]).strip().upper()
    if severity not in _ALLOWED_SEVERITIES:
        raise ValueError(f"Invalid severity: {severity}")

    action = str(parsed["recommended_action"]).strip().upper()
    if action not in _ALLOWED_ACTIONS:
        raise ValueError(f"Invalid recommended_action: {action}")

    label = str(parsed["recommended_action_label"]).strip()
    summary = str(parsed["summary"]).strip()
    if not label or not summary:
        raise ValueError("Empty recommended_action_label or summary.")

    conf = float(parsed["confidence"])
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"Confidence out of range [0, 1]: {conf}")

    return {
        "primary_code": code,
        "severity": severity,
        "action": action,
        "label": label,
        "summary": summary,
        "confidence": round(conf, 3),
    }


def _synthesize_with_ollama_hermes3(
    decision_tier: str,
    findings: List[Dict[str, Any]],
    step1: Dict[str, Any],
    step2: Dict[str, Any],
    step3: Dict[str, Any],
    step4: Dict[str, Any],
    policy_baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Hybrid LLM Synthesis via Ollama lokal (/api/chat) dengan structured JSON output
    dan timeout singkat (default 4.5 detik). Mengirim HANYA sinyal teknis & sitasi RAG (Zero PII).
    """
    cfg = _get_ollama_config()
    t0 = time.perf_counter()

    # Konteks bebas-PII ketat (tidak ada nama, NIK, tanggal lahir, alamat, maupun gambar)
    s2_obs = dict(step2.get("observations") or {})
    s2_obs.pop("wilayah_dukcapil", None)
    sanitized_context = {
        "decision_tier": decision_tier,
        "policy_baseline": {
            "primary_root_cause_code": (policy_baseline or {}).get("primary_code"),
            "severity": (policy_baseline or {}).get("severity"),
            "recommended_action": (policy_baseline or {}).get("action"),
        } if policy_baseline else {},
        "detected_finding_codes": [
            {
                "category": f.get("category"),
                "code": f.get("code"),
                "severity": f.get("severity"),
            }
            for f in findings
        ],
        "signal_observations": {
            "quality_and_ocr": step1.get("observations") or {},
            "document_and_nik_flags": s2_obs,
            "biometric_and_liveness": step3.get("observations") or {},
        },
        "regulatory_clauses": step4.get("clauses") or [],
        "rag_sources": step4.get("sources") or [],
    }

    system_prompt = (
        "Anda adalah Hermes Diagnostic & Investigation Agent untuk audit kepatuhan e-KYC perbankan Indonesia.\n"
        "Analisis sinyal teknis bebas-PII berikut (wajib mematuhi policy_baseline bila tersedia) dan keluarkan HANYA objek JSON valid dengan tepat 6 key:\n"
        "- primary_root_cause_code: ikuti policy_baseline.primary_root_cause_code (atau pilih kode paling kritis dari detected_finding_codes)\n"
        "- severity: ikuti policy_baseline.severity (salah satu dari [\"LOW\", \"MEDIUM\", \"HIGH\", \"CRITICAL\"])\n"
        "- recommended_action: ikuti policy_baseline.recommended_action (salah satu dari [\"REQUEST_RECAPTURE\", \"MANUAL_APPROVE_CANDIDATE\", \"ESCALATE_FRAUD_REVIEW\", \"REJECT_AND_WATCHLIST\"])\n"
        "- recommended_action_label: kalimat aksi singkat dalam bahasa Indonesia untuk petugas bank\n"
        "- summary: ringkasan akar masalah & tindak lanjut dalam bahasa Indonesia (maks 2-3 kalimat) yang merujuk regulatory_clauses\n"
        "- confidence: angka desimal antara 0.0 sampai 1.0"
    )

    payload = {
        "model": cfg["model"],
        "stream": False,
        "format": "json",
        "keep_alive": cfg["keep_alive"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(sanitized_context, ensure_ascii=False)},
        ],
        "options": {
            "temperature": 0.1,
            "num_gpu": cfg["num_gpu"],
            "num_ctx": 2048,
        },
    }

    endpoint = f"{cfg['base_url']}/api/chat"
    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=cfg["timeout_sec"]) as resp:
            raw_body = resp.read().decode("utf-8")

        outer = json.loads(raw_body)
        content = (
            (outer.get("message") or {}).get("content")
            if isinstance(outer, dict)
            else None
        )
        if not content:
            raise ValueError("Missing message.content in Ollama response.")

        validated = _extract_json_object(content)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "result": validated,
            "model": cfg["model"],
            "latency_ms": latency_ms,
            "error": None,
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "[Hermes Hybrid] Ollama (%s) tidak tersedia/invalid (%s: %s) -> deterministic_fallback (%.2f ms)",
            cfg["model"],
            type(exc).__name__,
            exc,
            latency_ms,
        )
        return {
            "ok": False,
            "result": None,
            "model": cfg["model"],
            "latency_ms": latency_ms,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_hermes_diagnosis(
    kyc_result: Dict[str, Any],
    decision_tier: Optional[str] = None,
    audit_status: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Menjalankan Hermes Diagnostic & Investigation Agent secara end-to-end.
    Otomatis melakukan Root Cause Analysis saat kasus berstatus MANUAL_REVIEW atau REJECTED
    dengan pola Hybrid Inference (Ollama hermes3 JSON + deterministic fallback).
    """
    t_start = time.perf_counter()
    anti_fraud = kyc_result.get("validasi_anti_fraud") or {}
    tier = (decision_tier or anti_fraud.get("decision_tier") or "").upper()
    if not tier:
        tier = "APPROVED" if anti_fraud.get("is_overall_valid") else "MANUAL_REVIEW"

    if tier == "APPROVED":
        return {
            "agent_name": "Hermes Diagnostic & Investigation Agent v1.0",
            "request_id": request_id,
            "decision_tier": tier,
            "audit_status": audit_status or "APPROVED",
            "triggered": False,
            "inference_mode": "not_required",
            "inference_model": None,
            "inference_latency_ms": 0.0,
            "fallback_reason": None,
            "primary_root_cause_code": "NONE_APPROVED",
            "severity": "NONE",
            "recommended_action": "AUTO_APPROVED",
            "recommended_action_label": "Lolos Otomatis — Tidak Diperlukan Investigasi Lanjutan",
            "confidence": 0.99,
            "summary": "Seluruh pemeriksaan kualitas citra, forensik NIK, liveness, dan biometrik lulus ambang batas otomatis.",
            "findings": [],
            "regulatory_clauses": ["POJK No. 8 Tahun 2023 Pasal 21"],
            "rag_sources": [],
            "investigation_trace": [],
            "pii_sent_to_cloud_llm": False,
            "total_diagnosis_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    # Jalankan 3 tool inspeksi forensik lokal
    step1 = _tool_inspect_signal_quality(kyc_result)
    step2 = _tool_inspect_identity_and_region_forensics(kyc_result)
    step3 = _tool_inspect_biometric_and_liveness(kyc_result)

    all_findings: List[Dict[str, Any]] = []
    all_findings.extend(step1["findings"])
    all_findings.extend(step2["findings"])
    all_findings.extend(step3["findings"])

    # Jalankan tool 4: Tarik regulasi & SOP dari local RAG (zero PII)
    step4 = _tool_query_compliance_rag(all_findings)

    # Sintesis Hybrid Neuro-Simbolik: kebijakan prioritas & severity dijaga aturan deterministik,
    # narasi investigasi & rekomendasi disintesis oleh Ollama lokal (hermes3) dengan fallback otomatis.
    det_rec = _select_primary_recommendation(all_findings, tier)
    ollama_res = _synthesize_with_ollama_hermes3(
        decision_tier=tier,
        findings=all_findings,
        step1=step1,
        step2=step2,
        step3=step3,
        step4=step4,
        policy_baseline=det_rec,
    )

    clauses_preview = ", ".join(step4["clauses"][:3])
    if ollama_res["ok"] and ollama_res["result"]:
        synth = ollama_res["result"]
        has_det_finding = det_rec["primary_code"] != "GENERAL_REVIEW_REQUIRED"
        primary_code = det_rec["primary_code"] if has_det_finding else synth["primary_code"]
        severity = det_rec["severity"] if has_det_finding else synth["severity"]
        recommended_action = det_rec["action"] if has_det_finding else synth["action"]
        recommended_action_label = synth["label"]
        confidence = synth["confidence"]
        summary = synth["summary"]
        inference_mode = "ollama_hermes3"
        fallback_reason = None
    else:
        primary_code = det_rec["primary_code"]
        severity = det_rec["severity"]
        recommended_action = det_rec["action"]
        recommended_action_label = det_rec["label"]
        confidence = det_rec["confidence"]
        summary = (
            f"[{tier}] Akar masalah utama: {det_rec['primary_code']}. "
            f"{det_rec['primary_evidence']} "
            f"Rekomendasi Hermes: {det_rec['label']}. "
            f"(Rujukan kepatuhan: {clauses_preview})."
        )
        inference_mode = "deterministic_fallback"
        fallback_reason = ollama_res.get("error")

    trace = [
        {
            "step": 1,
            "tool": step1["tool"],
            "status": step1["status"],
            "duration_ms": step1["duration_ms"],
            "summary": step1["summary"],
            "observations": step1["observations"],
        },
        {
            "step": 2,
            "tool": step2["tool"],
            "status": step2["status"],
            "duration_ms": step2["duration_ms"],
            "summary": step2["summary"],
            "observations": step2["observations"],
        },
        {
            "step": 3,
            "tool": step3["tool"],
            "status": step3["status"],
            "duration_ms": step3["duration_ms"],
            "summary": step3["summary"],
            "observations": step3["observations"],
        },
        {
            "step": 4,
            "tool": step4["tool"],
            "status": step4["status"],
            "duration_ms": step4["duration_ms"],
            "summary": step4["summary"],
            "observations": step4["observations"],
        },
    ]

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    logger.info(
        "[Hermes Agent] Diagnosis selesai untuk %s: mode=%s, root_cause=%s, action=%s (%.2f ms)",
        request_id or "-",
        inference_mode,
        primary_code,
        recommended_action,
        total_ms,
    )

    return {
        "agent_name": "Hermes Diagnostic & Investigation Agent v1.0",
        "request_id": request_id,
        "decision_tier": tier,
        "audit_status": audit_status or tier,
        "triggered": True,
        "inference_mode": inference_mode,
        "inference_model": ollama_res.get("model"),
        "inference_latency_ms": ollama_res.get("latency_ms", 0.0),
        "fallback_reason": fallback_reason,
        "primary_root_cause_code": primary_code,
        "severity": severity,
        "recommended_action": recommended_action,
        "recommended_action_label": recommended_action_label,
        "confidence": confidence,
        "summary": summary,
        "findings": all_findings,
        "regulatory_clauses": step4["clauses"],
        "rag_sources": step4["sources"],
        "investigation_trace": trace,
        "pii_sent_to_cloud_llm": False,
        "total_diagnosis_ms": total_ms,
    }


def build_kyc_result_from_audit_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merekonstruksi struktur `kyc_result` dari baris database `audit_records`
    untuk menjalankan diagnosa ulang pada data historis tanpa foto mentah (Zero Data Retention).
    """
    status_str = str(row.get("status") or "")
    is_approved = bool(row.get("is_approved"))
    tier = "APPROVED" if is_approved else ("MANUAL_REVIEW" if "REVIEW" in status_str.upper() else "REJECTED")

    return {
        "status": "SUCCESS",
        "auto_crop": {"is_deskewed": False},
        "data_ekstraksi": {
            "nik_masked": row.get("nik_masked"),
            "nama": row.get("nama"),
            "tanggal_lahir": row.get("tanggal_lahir"),
        },
        "validasi_anti_fraud": {
            "decision_tier": tier,
            "is_overall_valid": is_approved,
            "is_nik_valid": bool(row.get("is_nik_valid")),
            "is_region_consistent": bool(row.get("is_region_consistent")),
            "wilayah_dukcapil": row.get("wilayah_dukcapil") or row.get("wilayah") or "-",
            "quality_gate": row.get("quality_gate") or {},
            "ela_forensik": {
                "is_tampered": bool(row.get("is_tampered")),
                "integrity_score": row.get("ela_score", 96.0),
                "verdict": "SUSPECTED_TAMPERING" if row.get("is_tampered") else "GENUINE_CARD",
            },
            "keterangan": row.get("message"),
        },
        "biometrik_wajah": {
            "is_match": False if "BIOMETRIC" in status_str.upper() else (True if float(row.get("biometric_score") or 0) > 0 else None),
            "similarity_score": row.get("biometric_score", 0.0),
            "l2_distance": row.get("l2_distance", 0.0),
            "liveness": {
                "is_live": bool(row.get("is_liveness_verified", True)),
                "liveness_score": row.get("liveness_score", 98.0),
                "moire_detected": "MOIRE" in str(row.get("message") or "").upper() or "SCREEN" in str(row.get("message") or "").upper(),
                "verdict": "SUSPECTED_SPOOF" if not bool(row.get("is_liveness_verified", True)) else "REAL_HUMAN",
            },
        },
    }
