"""
Quantitative Evaluation & Benchmark Harness for e-KYC Verification Pipeline

Measures:
1. Biometric verification FAR, FRR, EER, and per-pair inference latency
   across swappable backbones (`arcface_onnx` CPU vs `facenet` CUDA/CPU).
2. OCR Character Error Rate (CER via Levenshtein distance) and 16-digit NIK
   exact match accuracy on Indonesian KTP cards.
3. Per-stage latency breakdown (p50, p95, mean ms) including Quality Gate,
   4-point Deskew, EasyOCR, Kemendagri NIK Forensics, 2D FFT Passive Liveness,
   JPEG ELA, and Hermes Diagnostic Agent.

Usage:
    python benchmarks/evaluate_pipeline.py
    python benchmarks/evaluate_pipeline.py --backends arcface_onnx,facenet --pairs 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import dukcapil_wilayah
import ekyc_ktp_service
import hermes_diagnostic_agent


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(pred: str, truth: str) -> float:
    """Character Error Rate = edit_distance(pred, truth) / max(len(truth), 1)."""
    p = " ".join(str(pred or "").upper().split())
    t = " ".join(str(truth or "").upper().split())
    if not t:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, t) / float(len(t))


def _percentile_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "count": len(values),
    }


def _generate_distinct_synthetic_face(identity_id: int, size: int = 220) -> np.ndarray:
    """Generate structurally distinct synthetic faces for reproducible calibration."""
    rng = np.random.default_rng(1000 + identity_id * 37)
    bg_b = int(rng.integers(110, 175))
    bg_g = int(rng.integers(140, 200))
    bg_r = int(rng.integers(180, 235))
    img = np.full((size, size, 3), (bg_b, bg_g, bg_r), dtype=np.uint8)

    cx, cy = size // 2, size // 2 + 4
    rx = int(rng.integers(46, 68))
    ry = int(rng.integers(64, 86))
    skin = (
        int(rng.integers(95, 165)),
        int(rng.integers(125, 185)),
        int(rng.integers(165, 228)),
    )
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, skin, -1)

    # Distinct hair block
    hair_color = (int(rng.integers(15, 65)), int(rng.integers(15, 65)), int(rng.integers(20, 75)))
    hair_h = int(rng.integers(24, 52))
    cv2.ellipse(img, (cx, cy - ry + 12), (rx + 4, hair_h), 0, 180, 360, hair_color, -1)

    eye_dx = int(rng.integers(20, 32))
    eye_y = int(cy - rng.integers(14, 24))
    eye_r = int(rng.integers(5, 10))
    cv2.circle(img, (cx - eye_dx, eye_y), eye_r, (20, 20, 25), -1)
    cv2.circle(img, (cx + eye_dx, eye_y), eye_r, (20, 20, 25), -1)

    # Eyebrows
    brow_thick = int(rng.integers(2, 6))
    cv2.line(img, (cx - eye_dx - 12, eye_y - 12), (cx - eye_dx + 12, eye_y - 10 - (identity_id % 5)), hair_color, brow_thick)
    cv2.line(img, (cx + eye_dx - 12, eye_y - 10 - (identity_id % 5)), (cx + eye_dx + 12, eye_y - 12), hair_color, brow_thick)

    # Optional glasses for odd IDs
    if identity_id % 2 == 1:
        cv2.rectangle(img, (cx - eye_dx - 14, eye_y - 10), (cx - eye_dx + 14, eye_y + 10), (25, 25, 30), 2)
        cv2.rectangle(img, (cx + eye_dx - 14, eye_y - 10), (cx + eye_dx + 14, eye_y + 10), (25, 25, 30), 2)
        cv2.line(img, (cx - eye_dx + 14, eye_y), (cx + eye_dx - 14, eye_y), (25, 25, 30), 2)

    # Nose + optional mustache + mouth
    nose_len = int(rng.integers(16, 30))
    cv2.line(img, (cx, eye_y + 4), (cx + int(rng.integers(-4, 5)), eye_y + nose_len), (70, 90, 125), int(rng.integers(2, 5)))
    if identity_id % 3 == 0:
        cv2.rectangle(img, (cx - 18, eye_y + nose_len + 4), (cx + 18, eye_y + nose_len + 10), hair_color, -1)
    mouth_w = int(rng.integers(14, 28))
    cv2.ellipse(img, (cx, cy + int(rng.integers(24, 38))), (mouth_w, int(rng.integers(5, 11))), 0, 0, 180, (65, 65, 115), 3)

    return cv2.GaussianBlur(img, (3, 3), 0.7)


def _perturb_genuine_selfie(face: np.ndarray, seed: int) -> np.ndarray:
    """Apply realistic camera variation (slight tilt, brightness shift, JPEG compression) to same-person face."""
    rng = np.random.default_rng(seed)
    h, w = face.shape[:2]
    angle = float(rng.uniform(-5.0, 5.0))
    scale = float(rng.uniform(0.95, 1.05))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    warped = cv2.warpAffine(face, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    delta = int(rng.integers(-12, 13))
    lit = np.clip(warped.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    _, enc = cv2.imencode(".jpg", lit, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _make_synthetic_ktp_card(
    nik: str,
    nama: str,
    dob_ktp: str,
    provinsi: str,
    kabupaten: str,
    alamat: str,
    face_crop: np.ndarray,
) -> np.ndarray:
    """Render a clean 1280x808 Indonesian KTP-layout synthetic card for OCR & pipeline evaluation."""
    card = np.full((808, 1280, 3), (235, 218, 182), dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 2.5, card.shape).astype(np.int16)
    card = np.clip(card.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    dark = (20, 20, 20)
    cv2.putText(card, f"PROVINSI {provinsi}", (350, 62), font, 1.1, dark, 3)
    cv2.putText(card, kabupaten, (380, 108), font, 1.0, dark, 3)

    rows = [
        ("NIK", f": {nik}", 185, 1.15, 3),
        ("Nama", f": {nama}", 255, 0.9, 2),
        ("Tempat/Tgl Lahir", f": JAKARTA, {dob_ktp}", 308, 0.85, 2),
        ("Jenis Kelamin", ": LAKI-LAKI", 358, 0.85, 2),
        ("Alamat", f": {alamat}", 410, 0.85, 2),
        ("RT/RW", ": 001/002", 462, 0.85, 2),
        ("Kel/Desa", ": GAMBIR", 514, 0.85, 2),
        ("Kecamatan", ": GAMBIR", 566, 0.85, 2),
        ("Agama", ": ISLAM", 618, 0.85, 2),
        ("Status Perkawinan", ": BELUM KAWIN", 670, 0.85, 2),
        ("Pekerjaan", ": KARYAWAN SWASTA", 722, 0.85, 2),
    ]
    for label, val, y, sc, th in rows:
        cv2.putText(card, label, (55, y), font, sc, dark, th)
        cv2.putText(card, val, (335, y), font, sc, dark, th)

    # Embed pasfoto on right side (x > 74% -> x=940..1210)
    pasfoto = cv2.resize(face_crop, (250, 310), interpolation=cv2.INTER_AREA)
    card[175:485, 955:1205] = pasfoto
    return cv2.GaussianBlur(card, (3, 3), 0.6)


def _compute_far_frr_eer(
    genuine_scores: List[float],
    impostor_scores: List[float],
    configured_threshold: float,
) -> Dict[str, Any]:
    """Compute FAR, FRR, TAR at configured cosine threshold, plus EER across threshold sweep."""
    if not genuine_scores or not impostor_scores:
        return {"far": None, "frr": None, "eer": None}

    n_gen = len(genuine_scores)
    n_imp = len(impostor_scores)
    frr_cfg = sum(1 for s in genuine_scores if s < configured_threshold) / float(n_gen)
    far_cfg = sum(1 for s in impostor_scores if s >= configured_threshold) / float(n_imp)

    best_diff = 999.0
    eer_val = 0.0
    eer_thr = 0.0
    for thr in np.linspace(-0.2, 0.99, 240):
        frr = sum(1 for s in genuine_scores if s < thr) / float(n_gen)
        far = sum(1 for s in impostor_scores if s >= thr) / float(n_imp)
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            eer_val = (far + frr) / 2.0
            eer_thr = float(thr)

    return {
        "configured_cosine_threshold": configured_threshold,
        "far_pct": round(far_cfg * 100.0, 2),
        "frr_pct": round(frr_cfg * 100.0, 2),
        "tar_pct": round((1.0 - frr_cfg) * 100.0, 2),
        "eer_pct": round(eer_val * 100.0, 2),
        "eer_cosine_threshold": round(eer_thr, 3),
        "genuine_cosine_mean": round(float(np.mean(genuine_scores)), 4),
        "impostor_cosine_mean": round(float(np.mean(impostor_scores)), 4),
        "cosine_margin": round(float(np.mean(genuine_scores) - np.mean(impostor_scores)), 4),
    }


def benchmark_biometrics(backends: List[str], num_pairs: int) -> Dict[str, Any]:
    """Benchmark FAR/FRR/EER & per-pair latency sequentially for requested backends."""
    faces = [_generate_distinct_synthetic_face(i) for i in range(num_pairs + 2)]
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        # Prepare pairs on disk
        genuine_files: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        impostor_files: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        for idx in range(num_pairs):
            f_base = faces[idx]
            f_gen = _perturb_genuine_selfie(f_base, seed=500 + idx)
            f_imp = faces[(idx + 1) % len(faces)]

            p_a = os.path.join(tmpdir, f"a_{idx}.jpg")
            p_g = os.path.join(tmpdir, f"g_{idx}.jpg")
            p_i = os.path.join(tmpdir, f"i_{idx}.jpg")
            cv2.imwrite(p_a, f_base, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            cv2.imwrite(p_g, f_gen, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(p_i, f_imp, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            genuine_files.append((p_a, p_g, f_base, f_gen))
            impostor_files.append((p_a, p_i, f_base, f_imp))

        for backend in backends:
            b_norm = backend.strip().lower()
            env_ovr = {"FACE_BACKEND": b_norm}
            thresholds = ekyc_ktp_service._get_face_backend_thresholds(b_norm)
            gen_cos: List[float] = []
            imp_cos: List[float] = []
            latencies: List[float] = []
            aligned_hits = 0
            total_runs = 0
            actual_backend = b_norm

            with patch.dict(os.environ, env_ovr, clear=False):
                # Warmup 1 call so singleton load time isn't skewed into p50/p95
                with patch.object(ekyc_ktp_service, "crop_face", side_effect=[genuine_files[0][2], genuine_files[0][3]]):
                    warm = ekyc_ktp_service.compare_biometric_faces(genuine_files[0][0], genuine_files[0][1])
                    actual_backend = warm.get("biometric_backend", b_norm)

                for p_a, p_g, fa, fg in genuine_files:
                    t0 = time.perf_counter()
                    with patch.object(ekyc_ktp_service, "crop_face", side_effect=[fa, fg]):
                        res = ekyc_ktp_service.compare_biometric_faces(p_a, p_g)
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    gen_cos.append(float(res.get("cosine_similarity", 0.0)))
                    aligned_hits += 1 if res.get("face_aligned") else 0
                    total_runs += 1

                for p_a, p_i, fa, fi in impostor_files:
                    t0 = time.perf_counter()
                    with patch.object(ekyc_ktp_service, "crop_face", side_effect=[fa, fi]):
                        res = ekyc_ktp_service.compare_biometric_faces(p_a, p_i)
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    imp_cos.append(float(res.get("cosine_similarity", 0.0)))
                    aligned_hits += 1 if res.get("face_aligned") else 0
                    total_runs += 1

            metrics = _compute_far_frr_eer(gen_cos, imp_cos, thresholds["pass_cosine_min"])
            results[b_norm] = {
                "resolved_backend": actual_backend,
                "num_genuine_pairs": len(genuine_files),
                "num_impostor_pairs": len(impostor_files),
                "alignment_rate_pct": round(aligned_hits / float(max(total_runs, 1)) * 100.0, 1),
                "latency": _percentile_stats(latencies),
                **metrics,
            }

    return results


def benchmark_ocr_and_stages() -> Dict[str, Any]:
    """Benchmark EasyOCR CER, NIK Exact Match, and per-stage latency across synthetic KTP cards."""
    samples = [
        {
            "nik": "3171010101900001",
            "nama": "BUDI SANTOSO",
            "dob_ktp": "01-01-1990",
            "dob_iso": "1990-01-01",
            "provinsi": "DKI JAKARTA",
            "kabupaten": "KOTA ADMINISTRASI JAKARTA PUSAT",
            "alamat": "JL MERDEKA BARAT NO 10",
        },
        {
            "nik": "5171011505950002",
            "nama": "I MADE PUTRA",
            "dob_ktp": "15-05-1995",
            "dob_iso": "1995-05-15",
            "provinsi": "BALI",
            "kabupaten": "KOTA DENPASAR",
            "alamat": "JL GAJAH MADA NO 22",
        },
        {
            "nik": "3273012008920003",
            "nama": "SITI NURHALIZA",
            "dob_ktp": "20-08-1992",
            "dob_iso": "1992-08-20",
            "provinsi": "JAWA BARAT",
            "kabupaten": "KOTA BANDUNG",
            "alamat": "JL ASIA AFRIKA NO 45",
        },
        {
            "nik": "3578011011880004",
            "nama": "AGUS PRATAMA",
            "dob_ktp": "10-11-1988",
            "dob_iso": "1988-11-10",
            "provinsi": "JAWA TIMUR",
            "kabupaten": "KOTA SURABAYA",
            "alamat": "JL TUNJUNGAN NO 88",
        },
    ]

    cer_nik_list: List[float] = []
    cer_nama_list: List[float] = []
    nik_exact_hits = 0
    stage_timings: Dict[str, List[float]] = {
        "deskew_ms": [],
        "quality_gate_ms": [],
        "ocr_ms": [],
        "nik_forensics_ms": [],
        "passive_fft_liveness_ms": [],
        "ela_ms": [],
        "hermes_deterministic_ms": [],
    }

    # Warmup EasyOCR & RAG embedding model once before timing per-stage latency
    ekyc_ktp_service.get_ocr_reader()
    import rag_knowledge_service
    rag_knowledge_service.get_embedding_model()

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, s in enumerate(samples):
            face = _generate_distinct_synthetic_face(idx + 50)
            ktp_img = _make_synthetic_ktp_card(
                nik=s["nik"],
                nama=s["nama"],
                dob_ktp=s["dob_ktp"],
                provinsi=s["provinsi"],
                kabupaten=s["kabupaten"],
                alamat=s["alamat"],
                face_crop=face,
            )
            ktp_path = os.path.join(tmpdir, f"ktp_{idx}.jpg")
            cv2.imwrite(ktp_path, ktp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            t0 = time.perf_counter()
            deskewed_img, enhanced_gray, left_roi, _ = ekyc_ktp_service.preprocess_image(ktp_path)
            stage_timings["deskew_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            qg = ekyc_ktp_service.assess_ktp_image_quality(deskewed_img)
            stage_timings["quality_gate_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            reader = ekyc_ktp_service.get_ocr_reader()
            ocr_res = reader.readtext(left_roi, detail=1)
            extracted = ekyc_ktp_service.extract_ktp_entities(ocr_res)
            stage_timings["ocr_ms"].append((time.perf_counter() - t0) * 1000.0)

            pred_nik = extracted.get("nik") or ""
            pred_nama = extracted.get("nama") or ""
            cer_nik_list.append(compute_cer(pred_nik, s["nik"]))
            cer_nama_list.append(compute_cer(pred_nama, s["nama"]))
            if pred_nik == s["nik"]:
                nik_exact_hits += 1

            t0 = time.perf_counter()
            ekyc_ktp_service.validate_nik_forensic(pred_nik, extracted.get("tanggal_lahir"), extracted.get("raw_lines"))
            dukcapil_wilayah.verify_region_consistency(pred_nik, s["provinsi"], s["kabupaten"], s["alamat"])
            stage_timings["nik_forensics_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            ekyc_ktp_service.check_face_liveness(face)
            stage_timings["passive_fft_liveness_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            ekyc_ktp_service.detect_image_tampering_ela(ktp_path)
            stage_timings["ela_ms"].append((time.perf_counter() - t0) * 1000.0)

            # Time Hermes deterministic path cleanly
            t0 = time.perf_counter()
            mock_res = {
                "status": "SUCCESS",
                "data_ekstraksi": {"nik": pred_nik, "nama": pred_nama, "tanggal_lahir": s["dob_iso"]},
                "validasi_anti_fraud": {
                    "decision_tier": "MANUAL_REVIEW",
                    "is_overall_valid": False,
                    "is_nik_valid": True,
                    "is_region_consistent": True,
                    "quality_gate": qg,
                    "ela_forensik": {"is_tampered": False, "integrity_score": 96.0},
                },
                "biometrik_wajah": {"is_match": True, "l2_distance": 0.96, "similarity_score": 68.0, "liveness": {"is_live": True, "liveness_score": 90.0}},
            }
            with patch.object(hermes_diagnostic_agent, "_synthesize_with_ollama_hermes3", return_value={"ok": False, "error": "benchmark_det", "model": "hermes3:3b", "latency_ms": 0.0}):
                hermes_diagnostic_agent.run_hermes_diagnosis(mock_res, decision_tier="MANUAL_REVIEW", request_id=f"BENCH-{idx}")
            stage_timings["hermes_deterministic_ms"].append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_ktp_samples": len(samples),
        "nik_exact_match_pct": round(nik_exact_hits / float(len(samples)) * 100.0, 2),
        "nik_cer_pct": round(float(np.mean(cer_nik_list)) * 100.0, 2),
        "nama_cer_pct": round(float(np.mean(cer_nama_list)) * 100.0, 2),
        "combined_ocr_cer_pct": round(float(np.mean(cer_nik_list + cer_nama_list)) * 100.0, 2),
        "stage_latency_ms": {k: _percentile_stats(v) for k, v in stage_timings.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark e-KYC FAR/FRR/EER, OCR CER, and Stage Latencies")
    parser.add_argument("--backends", default="arcface_onnx,facenet", help="Comma-separated biometric backends to evaluate")
    parser.add_argument("--pairs", type=int, default=10, help="Number of genuine + impostor synthetic pairs")
    parser.add_argument(
        "--output-json",
        default=str(PROJECT_ROOT / "benchmarks" / "benchmark_results.json"),
        help="Path to write JSON benchmark report",
    )
    args = parser.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    hw = ekyc_ktp_service._get_hardware_telemetry()

    print("=== e-KYC Pipeline Quantitative Benchmark ===")
    print(f"Dataset Type : synthetic_calibration_suite (pairs={args.pairs} genuine + {args.pairs} impostor)")
    print(f"Hardware     : {hw}")

    bio_report = benchmark_biometrics(backends=backends, num_pairs=args.pairs)
    ocr_stage_report = benchmark_ocr_and_stages()

    report = {
        "dataset_type": "synthetic_calibration_suite",
        "hardware": hw,
        "biometric_benchmarks": bio_report,
        "ocr_and_stage_benchmarks": ocr_stage_report,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- Biometric Results ---")
    for b_name, info in bio_report.items():
        print(
            f"[{b_name} -> {info['resolved_backend']}] "
            f"EER={info['eer_pct']}% (thr={info['eer_cosine_threshold']}) | "
            f"FAR@cfg={info['far_pct']}% | FRR@cfg={info['frr_pct']}% | "
            f"Margin={info['cosine_margin']} (Gen={info['genuine_cosine_mean']}, Imp={info['impostor_cosine_mean']}) | "
            f"p50={info['latency']['p50_ms']}ms | p95={info['latency']['p95_ms']}ms"
        )

    print("\n--- OCR & Stage Latency Results ---")
    print(
        f"NIK Exact Match={ocr_stage_report['nik_exact_match_pct']}% | "
        f"NIK CER={ocr_stage_report['nik_cer_pct']}% | "
        f"Nama CER={ocr_stage_report['nama_cer_pct']}% | "
        f"Combined CER={ocr_stage_report['combined_ocr_cer_pct']}%"
    )
    for st, stats in ocr_stage_report["stage_latency_ms"].items():
        print(f"  - {st}: mean={stats['mean_ms']}ms, p50={stats['p50_ms']}ms, p95={stats['p95_ms']}ms")

    print(f"\nSaved JSON report -> {out_path}")


if __name__ == "__main__":
    main()
