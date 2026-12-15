"""Stage 1 tests: Image Quality Gate, 2D FFT Moire passive liveness, MANUAL_REVIEW triaging, and telemetry."""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ekyc_database
import ekyc_ktp_service
import pdf_certificate_service
import main as ekyc_main


def _make_synthetic_ktp(width: int = 800, height: int = 500) -> np.ndarray:
    """Create a clean light-blue synthetic KTP card with sharp text."""
    img = np.full((height, width, 3), (230, 210, 175), dtype=np.uint8)
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 3, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.putText(img, "PROVINSI DKI JAKARTA", (120, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.putText(img, "NIK : 3171010101900001", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2)
    cv2.putText(img, "Nama : BUDI SANTOSO", (40, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def _make_synthetic_face(size: int = 240) -> np.ndarray:
    """Create a skin-toned synthetic face crop in BGR for passive liveness checks."""
    img = np.full((size, size, 3), (140, 165, 205), dtype=np.uint8)  # YCrCb skin-like BGR
    cv2.ellipse(img, (120, 125), (70, 90), 0, 0, 360, (145, 172, 215), -1)
    cv2.rectangle(img, (72, 92), (108, 114), (35, 35, 35), 3)
    cv2.rectangle(img, (132, 92), (168, 114), (35, 35, 35), 3)
    cv2.line(img, (108, 102), (132, 102), (35, 35, 35), 3)
    cv2.circle(img, (90, 103), 7, (25, 25, 25), -1)
    cv2.circle(img, (150, 103), 7, (25, 25, 25), -1)
    cv2.ellipse(img, (120, 165), (25, 8), 0, 0, 180, (90, 95, 130), 3)
    for x in range(55, 185, 6):
        cv2.line(img, (x, 25), (x + 3, 55), (30, 30, 30), 2)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


class _FakeOcrReader:
    def readtext(self, _img, detail=1):
        return [
            ([[20, 15], [300, 15], [300, 38], [20, 38]], "PROVINSI DKI JAKARTA", 0.99),
            ([[20, 42], [350, 42], [350, 66], [20, 66]], "KOTA JAKARTA PUSAT", 0.98),
            ([[20, 80], [420, 80], [420, 106], [20, 106]], "NIK : 3171010101900001", 0.99),
            ([[20, 115], [350, 115], [350, 140], [20, 115]], "Nama : BUDI SANTOSO", 0.97),
            ([[20, 150], [400, 150], [400, 175], [20, 175]], "Tempat/Tgl Lahir : JAKARTA, 01-01-1990", 0.96),
            ([[20, 185], [360, 185], [360, 210], [20, 210]], "Alamat : JL MERDEKA NO 10", 0.95),
        ]


class Stage1QualityAndForensicsTests(unittest.TestCase):
    def test_ktp_quality_gate_clean_blur_glare_and_low_res(self) -> None:
        clean = _make_synthetic_ktp()
        q_clean = ekyc_ktp_service.assess_ktp_image_quality(clean)
        self.assertEqual(q_clean["verdict"], "PASS")
        self.assertFalse(q_clean["is_blurry"])
        self.assertEqual(q_clean["glare_severity"], "LOW")
        self.assertGreaterEqual(q_clean["quality_score"], 95.0)

        severe_blur = cv2.GaussianBlur(clean, (21, 21), 5.0)
        q_blur = ekyc_ktp_service.assess_ktp_image_quality(severe_blur)
        self.assertTrue(q_blur["is_blurry"])
        self.assertEqual(q_blur["blur_severity"], "HIGH")
        self.assertIn("SEVERE_BLUR", q_blur["issues"])
        self.assertEqual(q_blur["verdict"], "FAIL_QUALITY")

        mod_glare = clean.copy()
        cv2.circle(mod_glare, (350, 220), 90, (254, 254, 254), -1)
        mod_glare = cv2.GaussianBlur(mod_glare, (5, 5), 1.0)
        q_mod = ekyc_ktp_service.assess_ktp_image_quality(mod_glare)
        self.assertEqual(q_mod["glare_severity"], "MODERATE")
        self.assertIn("MODERATE_GLARE", q_mod["issues"])

        high_glare = clean.copy()
        cv2.circle(high_glare, (380, 220), 140, (255, 255, 255), -1)
        high_glare = cv2.GaussianBlur(high_glare, (15, 15), 4.0)
        q_high = ekyc_ktp_service.assess_ktp_image_quality(high_glare)
        self.assertTrue(q_high["has_severe_glare"])
        self.assertEqual(q_high["glare_severity"], "HIGH")
        self.assertIn("HIGH_GLARE", q_high["issues"])

        tiny = cv2.resize(clean, (200, 120))
        q_tiny = ekyc_ktp_service.assess_ktp_image_quality(tiny)
        self.assertTrue(q_tiny["is_low_resolution"])
        self.assertIn("LOW_RESOLUTION", q_tiny["issues"])

    def test_passive_liveness_fft_moire_detects_screen_replay(self) -> None:
        face = _make_synthetic_face()
        live_res = ekyc_ktp_service.check_face_liveness(face)
        self.assertTrue(live_res["is_live"])
        self.assertFalse(live_res["moire_detected"])
        self.assertEqual(live_res["verdict"], "REAL_HUMAN")

        yy, xx = np.ogrid[:face.shape[0], :face.shape[1]]
        moire_wave = (18.0 * np.sin(2.0 * np.pi * (xx * 0.7 + yy * 0.7) / 4.0))[..., None]
        replay_face = np.clip(face.astype(np.float32) + moire_wave, 0, 255).astype(np.uint8)
        spoof_res = ekyc_ktp_service.check_face_liveness(replay_face)
        self.assertFalse(spoof_res["is_live"])
        self.assertTrue(spoof_res["moire_detected"])
        self.assertEqual(spoof_res["verdict"], "SUSPECTED_SCREEN_REPLAY")
        self.assertGreaterEqual(spoof_res["fft_peak_spike"], 2.85)

        # Smooth indoor laptop webcam skin (laplacian ~ 15-28) should pass REAL_HUMAN
        smooth_webcam = cv2.GaussianBlur(face, (7, 7), 1.6)
        smooth_res = ekyc_ktp_service.check_face_liveness(smooth_webcam)
        self.assertGreaterEqual(smooth_res["laplacian_var"], 10.0)
        self.assertLess(smooth_res["laplacian_var"], 30.0)
        self.assertTrue(smooth_res["is_live"])
        self.assertEqual(smooth_res["verdict"], "REAL_HUMAN")
        self.assertGreaterEqual(smooth_res["liveness_score"], 78.0)

        # Extremely blurry/flat printed cutout (< 10 laplacian) stays rejected as SUSPECTED_SPOOF
        flat_spoof = cv2.GaussianBlur(face, (35, 35), 14.0)
        flat_res = ekyc_ktp_service.check_face_liveness(flat_spoof)
        self.assertLess(flat_res["laplacian_var"], 10.0)
        self.assertFalse(flat_res["is_live"])
        self.assertEqual(flat_res["verdict"], "SUSPECTED_SPOOF")

    def test_process_ktp_manual_review_gray_zone_and_telemetry(self) -> None:
        ktp = _make_synthetic_ktp()
        face = _make_synthetic_face()

        with tempfile.TemporaryDirectory() as tmpdir:
            ktp_path = os.path.join(tmpdir, "ktp.jpg")
            selfie_path = os.path.join(tmpdir, "selfie.jpg")
            cv2.imwrite(ktp_path, ktp, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(selfie_path, face, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            borderline_bio = {
                "is_match": True,
                "similarity_score": 74.1,
                "l2_distance": 0.72,
                "cosine_similarity": 0.71,
                "status_label": "Wajah Cocok (Borderline)",
                "ktp_face_thumb": None,
                "selfie_face_thumb": None,
                "liveness": {
                    "is_live": True,
                    "liveness_score": 92.0,
                    "moire_detected": False,
                    "verdict": "REAL_HUMAN",
                    "keterangan": "OK",
                },
            }
            confident_bio = dict(borderline_bio, similarity_score=93.5, l2_distance=0.45, cosine_similarity=0.88)

            with patch.object(ekyc_ktp_service, "get_ocr_reader", return_value=_FakeOcrReader()):
                with patch.object(ekyc_ktp_service, "compare_biometric_faces", return_value=borderline_bio):
                    res_review = ekyc_ktp_service.process_ktp(ktp_path, selfie_path=selfie_path)

                with patch.object(ekyc_ktp_service, "compare_biometric_faces", return_value=confident_bio):
                    res_approved = ekyc_ktp_service.process_ktp(ktp_path, selfie_path=selfie_path)

        af_rev = res_review["validasi_anti_fraud"]
        self.assertEqual(af_rev["decision_tier"], "MANUAL_REVIEW")
        self.assertFalse(af_rev["is_overall_valid"])
        self.assertTrue(any("0.62" in r for r in af_rev["review_reasons"]))

        lat = res_review["telemetry"]["stage_latency_ms"]
        for key in (
            "deskew_ms",
            "quality_gate_ms",
            "ocr_ms",
            "nik_forensics_ms",
            "biometric_ms",
            "liveness_ms",
            "ela_ms",
            "total_pipeline_ms",
        ):
            self.assertIn(key, lat)
            self.assertGreaterEqual(lat[key], 0.0)

        af_app = res_approved["validasi_anti_fraud"]
        self.assertEqual(af_app["decision_tier"], "APPROVED")
        self.assertTrue(af_app["is_overall_valid"])

    def test_database_and_webhook_manual_review_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "test_ekyc.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        engine = ekyc_database.init_db()
                        self.assertEqual(engine, "SQLite")

                        entry = {
                            "request_id": "KYC-STAGE1-MR",
                            "timestamp": "2026-12-15 01:20:00 UTC",
                            "latency_ms": 145.2,
                            "nama": "BUDI SYNTHETIC",
                            "nik_masked": "317101******0001",
                            "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                            "is_nik_valid": True,
                            "is_region_consistent": True,
                            "is_liveness_verified": True,
                            "liveness_score": 91.5,
                            "ela_score": 97.2,
                            "is_tampered": False,
                            "biometric_score": 74.1,
                            "l2_distance": 0.72,
                            "status": "MANUAL_REVIEW",
                            "is_approved": False,
                            "message": "Perlu tinjauan manual L2 > 0.62",
                            "quality_gate": {"verdict": "PASS", "quality_score": 99.0},
                            "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 145.2}},
                        }
                        ekyc_database.save_audit_record(entry)
                        rows = ekyc_database.get_audit_records(limit=5)
                        self.assertEqual(len(rows), 1)
                        self.assertEqual(rows[0]["status"], "MANUAL_REVIEW")
                        self.assertEqual(rows[0]["quality_gate"]["verdict"], "PASS")
                        self.assertEqual(rows[0]["telemetry"]["hardware"]["device"], "cpu")

                        metrics = ekyc_database.get_compliance_metrics()
                        self.assertEqual(metrics["total_verifications"], 1)
                        self.assertEqual(metrics["manual_review_count"], 1)
                        self.assertEqual(metrics["approved_count"], 0)
                        self.assertEqual(metrics["rejected_count"], 0)

                        wh = ekyc_database.dispatch_core_banking_webhook(
                            entry, webhook_url="http://127.0.0.1:8000/api/webhook/core-banking-simulator"
                        )
                        self.assertTrue(wh["success"])
                        self.assertEqual(wh["event"], "kyc.verified.manual_review")
                        self.assertIn("HOLD_FOR_MANUAL_REVIEW", wh["response"])

    def test_verify_endpoint_returns_manual_review_tier_and_telemetry(self) -> None:
        fake_result = {
            "status": "SUCCESS",
            "message": "OK",
            "auto_crop": {"is_deskewed": False, "deskewed_ktp_thumb": None},
            "data_ekstraksi": {
                "nik": "3171010101900001",
                "nik_masked": "317101******0001",
                "nama": "BUDI SYNTHETIC",
                "tanggal_lahir": "1990-01-01",
                "alamat": "JL MERDEKA",
                "kabupaten_kota": "KOTA JAKARTA PUSAT",
            },
            "validasi_anti_fraud": {
                "decision_tier": "MANUAL_REVIEW",
                "hard_failures": [],
                "review_reasons": ["Jarak biometrik berada di zona abu-abu (L2=0.7200 > 0.62, batas <= 0.85)."],
                "is_nik_valid": True,
                "is_overall_valid": False,
                "is_region_consistent": True,
                "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                "quality_gate": {"verdict": "PASS", "quality_score": 99.0},
                "ela_forensik": {"is_tampered": False, "integrity_score": 98.0},
            },
            "biometrik_wajah": {
                "is_match": True,
                "similarity_score": 74.1,
                "l2_distance": 0.72,
                "liveness": {"is_live": True, "liveness_score": 91.5, "moire_detected": False},
            },
            "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 110.0}},
        }

        client = TestClient(ekyc_main.app)
        with patch.dict(
            os.environ,
            {
                "AUTH_PROVIDER": "hybrid",
                "APPLICANT_USERNAME": "stage1_app",
                "APPLICANT_PASSWORD": "stage1-pass-123",
            },
            clear=False,
        ):
            login_resp = client.post(
                "/api/auth/login",
                json={"username": "stage1_app", "password": "stage1-pass-123"},
            )
            self.assertEqual(login_resp.status_code, 200)
            with patch.object(ekyc_main, "process_ktp", return_value=fake_result):
                with patch.object(ekyc_main, "save_audit_record", return_value=1):
                    with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                        resp = client.post(
                            "/api/verify",
                            files={"file": ("ktp.jpg", io.BytesIO(b"fake-jpg-bytes"), "image/jpeg")},
                        )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["decision_tier"], "MANUAL_REVIEW")
        self.assertEqual(body["status"], "MANUAL_REVIEW")
        self.assertEqual(body["quality_gate"]["verdict"], "PASS")
        self.assertEqual(body["telemetry"]["stage_latency_ms"]["total_pipeline_ms"], 110.0)

    def test_extract_ktp_entities_status_perkawinan_and_pekerjaan_ocr_edge_cases(self) -> None:
        def make_ocr(rows):
            out = []
            for idx, text in enumerate(rows):
                y = 40 + idx * 35
                bbox = [[20, y], [320, y], [320, y + 18], [20, y + 18]]
                out.append((bbox, text, 0.95))
            return out

        # Case 1: Split label "Status Perkawinan :" followed by "BELUM KAWIN" + joined "PELAJARMAHASISWA"
        parsed_unmarried = ekyc_ktp_service.extract_ktp_entities(
            make_ocr([
                "PROVINSI JAWA BARAT",
                "NIK : 3203120101020015",
                "Nama : MUHAMAD ILHAM",
                "Status Perkawinan :",
                "BELUM KAWIN",
                "Pekerjaan : PELAJARMAHASISWA",
            ])
        )
        self.assertEqual(parsed_unmarried["status_perkawinan"], "BELUM KAWIN")
        self.assertEqual(parsed_unmarried["pekerjaan"], "PELAJAR/MAHASISWA")

        # Case 2: Minor OCR typo "BELUN KAWIN"
        parsed_typo = ekyc_ktp_service.extract_ktp_entities(
            make_ocr([
                "Status Perkawinan : BELUN KAWIN",
                "Pekerjaan : BELUMTIDAK BEKERJA",
            ])
        )
        self.assertEqual(parsed_typo["status_perkawinan"], "BELUM KAWIN")
        self.assertEqual(parsed_typo["pekerjaan"], "BELUM/TIDAK BEKERJA")

        # Case 3: Genuine married KTP still detects "KAWIN"
        parsed_married = ekyc_ktp_service.extract_ktp_entities(
            make_ocr([
                "Status Perkawinan : KAWIN",
                "Pekerjaan : KARYAWAN SWASTA",
            ])
        )
        self.assertEqual(parsed_married["status_perkawinan"], "KAWIN")
        self.assertEqual(parsed_married["pekerjaan"], "KARYAWAN SWASTA")

        # QR helper and template JS sanity (zero Jinja syntax inside <script> blocks)
        qr_uri = pdf_certificate_service.generate_qr_base64("https://verifid.local/verify/KYC-TEST")
        self.assertTrue(qr_uri.startswith("data:image/png;base64,"))
        import re as _re
        for html_file in (PROJECT_ROOT / "templates").glob("*.html"):
            txt = html_file.read_text(encoding="utf-8")
            for block in _re.findall(r"<script[^>]*>([\s\S]*?)</script>", txt):
                self.assertNotIn("{{", block, f"Jinja {{ found inside <script> of {html_file.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
