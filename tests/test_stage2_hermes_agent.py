"""Stage 2 tests: Hermes Diagnostic & Investigation Agent and /admin Manual Review workflow."""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ekyc_database
import hermes_diagnostic_agent
import main as ekyc_main


def _base_kyc_result() -> dict:
    return {
        "status": "SUCCESS",
        "auto_crop": {"is_deskewed": True},
        "data_ekstraksi": {
            "nik": "3171010101900001",
            "nik_masked": "317101******0001",
            "nama": "BUDI SYNTHETIC",
            "tanggal_lahir": "1990-01-01",
        },
        "validasi_anti_fraud": {
            "decision_tier": "APPROVED",
            "is_overall_valid": True,
            "is_nik_valid": True,
            "is_region_consistent": True,
            "wilayah_dukcapil": "Kec. Gambir, Kota Administrasi Jakarta Pusat, DKI Jakarta",
            "quality_gate": {
                "verdict": "PASS",
                "quality_score": 99.0,
                "width": 1280,
                "height": 808,
                "is_low_resolution": False,
                "blur_laplacian_var": 210.0,
                "blur_severity": "LOW",
                "is_blurry": False,
                "glare_ratio": 0.0,
                "glare_max_blob_ratio": 0.0,
                "glare_severity": "LOW",
                "has_severe_glare": False,
                "mean_brightness": 185.0,
                "is_underexposed": False,
                "is_overexposed": False,
            },
            "ela_forensik": {
                "is_tampered": False,
                "integrity_score": 97.5,
                "verdict": "GENUINE_CARD",
            },
        },
        "biometrik_wajah": {
            "is_match": True,
            "similarity_score": 92.4,
            "l2_distance": 0.48,
            "liveness": {
                "is_live": True,
                "liveness_score": 95.0,
                "laplacian_var": 120.0,
                "skin_ratio": 0.45,
                "fft_high_freq_ratio": 0.66,
                "fft_peak_spike": 1.75,
                "moire_detected": False,
                "verdict": "REAL_HUMAN",
            },
        },
    }


class Stage2HermesDiagnosticTests(unittest.TestCase):
    def test_hermes_distinguishes_glare_screen_replay_ela_and_gray_zone(self) -> None:
        # 1. Approved -> lightweight skip
        ok_rep = hermes_diagnostic_agent.run_hermes_diagnosis(_base_kyc_result(), decision_tier="APPROVED", request_id="KYC-OK")
        self.assertFalse(ok_rep["triggered"])
        self.assertEqual(ok_rep["primary_root_cause_code"], "NONE_APPROVED")

        # 2. KTP Lamination Glare -> REQUEST_RECAPTURE
        glare_res = _base_kyc_result()
        glare_res["validasi_anti_fraud"]["decision_tier"] = "MANUAL_REVIEW"
        glare_res["validasi_anti_fraud"]["is_overall_valid"] = False
        glare_res["validasi_anti_fraud"]["quality_gate"].update({
            "verdict": "FAIL_QUALITY",
            "glare_severity": "HIGH",
            "has_severe_glare": True,
            "glare_ratio": 0.21,
            "glare_max_blob_ratio": 0.16,
        })
        glare_rep = hermes_diagnostic_agent.run_hermes_diagnosis(glare_res, decision_tier="MANUAL_REVIEW", request_id="KYC-GLARE")
        self.assertTrue(glare_rep["triggered"])
        self.assertEqual(glare_rep["primary_root_cause_code"], "KTP_LAMINATION_GLARE")
        self.assertEqual(glare_rep["recommended_action"], "REQUEST_RECAPTURE")
        self.assertEqual(len(glare_rep["investigation_trace"]), 4)
        self.assertFalse(glare_rep["pii_sent_to_cloud_llm"])
        self.assertTrue(any("POJK" in c for c in glare_rep["regulatory_clauses"]))

        # 3. Screen Replay Moire -> ESCALATE_FRAUD_REVIEW
        moire_res = _base_kyc_result()
        moire_res["validasi_anti_fraud"]["decision_tier"] = "REJECTED"
        moire_res["validasi_anti_fraud"]["is_overall_valid"] = False
        moire_res["biometrik_wajah"]["liveness"].update({
            "is_live": False,
            "liveness_score": 38.0,
            "moire_detected": True,
            "fft_peak_spike": 4.12,
            "verdict": "SUSPECTED_SCREEN_REPLAY",
        })
        moire_rep = hermes_diagnostic_agent.run_hermes_diagnosis(moire_res, decision_tier="REJECTED", request_id="KYC-MOIRE")
        self.assertEqual(moire_rep["primary_root_cause_code"], "SCREEN_REPLAY_MOIRE")
        self.assertEqual(moire_rep["severity"], "CRITICAL")
        self.assertEqual(moire_rep["recommended_action"], "ESCALATE_FRAUD_REVIEW")

        # 4. ELA Tampering -> REJECT_AND_WATCHLIST
        ela_res = _base_kyc_result()
        ela_res["validasi_anti_fraud"]["decision_tier"] = "REJECTED"
        ela_res["validasi_anti_fraud"]["is_overall_valid"] = False
        ela_res["validasi_anti_fraud"]["ela_forensik"].update({
            "is_tampered": True,
            "integrity_score": 58.0,
            "verdict": "SUSPECTED_TAMPERING",
        })
        ela_rep = hermes_diagnostic_agent.run_hermes_diagnosis(ela_res, decision_tier="REJECTED", request_id="KYC-ELA")
        self.assertEqual(ela_rep["primary_root_cause_code"], "DOCUMENT_TAMPERING_ELA")
        self.assertEqual(ela_rep["recommended_action"], "REJECT_AND_WATCHLIST")

        # 5. Biometric Gray Zone -> MANUAL_APPROVE_CANDIDATE
        gz_res = _base_kyc_result()
        gz_res["validasi_anti_fraud"]["decision_tier"] = "MANUAL_REVIEW"
        gz_res["validasi_anti_fraud"]["is_overall_valid"] = False
        gz_res["biometrik_wajah"].update({"l2_distance": 0.72, "similarity_score": 74.1})
        gz_rep = hermes_diagnostic_agent.run_hermes_diagnosis(gz_res, decision_tier="MANUAL_REVIEW", request_id="KYC-GZ")
        self.assertEqual(gz_rep["primary_root_cause_code"], "BIOMETRIC_GRAY_ZONE")
        self.assertEqual(gz_rep["recommended_action"], "MANUAL_APPROVE_CANDIDATE")

    def test_verify_endpoint_attaches_hermes_diagnosis_on_manual_review(self) -> None:
        gz_res = _base_kyc_result()
        gz_res["validasi_anti_fraud"]["decision_tier"] = "MANUAL_REVIEW"
        gz_res["validasi_anti_fraud"]["is_overall_valid"] = False
        gz_res["validasi_anti_fraud"]["review_reasons"] = [
            "Jarak biometrik berada di zona abu-abu (L2=0.7200 > 0.62, batas <= 0.85)."
        ]
        gz_res["biometrik_wajah"].update({"l2_distance": 0.72, "similarity_score": 74.1})
        gz_res["telemetry"] = {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 95.0}}

        client = TestClient(ekyc_main.app)
        with patch.dict(
            os.environ,
            {
                "AUTH_PROVIDER": "hybrid",
                "APPLICANT_USERNAME": "stage2_app",
                "APPLICANT_PASSWORD": "stage2-pass-123",
            },
            clear=False,
        ):
            login_resp = client.post(
                "/api/auth/login",
                json={"username": "stage2_app", "password": "stage2-pass-123"},
            )
            self.assertEqual(login_resp.status_code, 200)
            with patch.object(ekyc_main, "process_ktp", return_value=gz_res):
                with patch.object(ekyc_main, "save_audit_record", return_value=1):
                    with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                        resp = client.post(
                            "/api/verify",
                            files={"file": ("ktp.jpg", io.BytesIO(b"fake-jpg"), "image/jpeg")},
                        )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        diag = body.get("diagnostic_report")
        self.assertIsNotNone(diag)
        self.assertTrue(diag["triggered"])
        self.assertEqual(diag["primary_root_cause_code"], "BIOMETRIC_GRAY_ZONE")
        self.assertEqual(len(diag["investigation_trace"]), 4)
        self.assertFalse(diag["pii_sent_to_cloud_llm"])

    def test_admin_diagnose_and_manual_review_decision_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "hermes_review_test.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        ekyc_database.save_audit_record({
                            "request_id": "KYC-HERMES-01",
                            "timestamp": "2026-12-15 01:30:00 UTC",
                            "latency_ms": 180.0,
                            "nama": "SITI SYNTHETIC",
                            "nik_masked": "317101******0001",
                            "tanggal_lahir": "1992-04-12",
                            "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                            "is_nik_valid": True,
                            "is_region_consistent": True,
                            "is_liveness_verified": True,
                            "liveness_score": 91.0,
                            "ela_score": 97.0,
                            "is_tampered": False,
                            "biometric_score": 73.5,
                            "l2_distance": 0.74,
                            "status": "MANUAL_REVIEW",
                            "is_approved": False,
                            "message": "Borderline L2 distance",
                            "quality_gate": {"verdict": "WARN_QUALITY", "glare_severity": "MODERATE", "glare_ratio": 0.08},
                        })

                        with patch.dict(os.environ, {"REQUIRE_STAFF_KYC": "false"}, clear=False):
                            client = TestClient(ekyc_main.app)
                            unauth = client.post("/api/admin/records/KYC-HERMES-01/review", json={"decision": "APPROVED"})
                            self.assertEqual(unauth.status_code, 401)

                            login = client.post(
                                "/api/auth/login",
                                json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                            )
                            self.assertEqual(login.status_code, 200)

                            diag_resp = client.post("/api/admin/records/KYC-HERMES-01/diagnose")
                            self.assertEqual(diag_resp.status_code, 200)
                            diag_body = diag_resp.json()["diagnostic_report"]
                            self.assertEqual(diag_body["primary_root_cause_code"], "KTP_LAMINATION_GLARE")

                            with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}) as mock_wh:
                                rev_resp = client.post(
                                    "/api/admin/records/KYC-HERMES-01/review",
                                    json={"decision": "APPROVED", "notes": "Glare ringan namun wajah & NIK valid"},
                                )
                            self.assertEqual(rev_resp.status_code, 200)
                            rec = rev_resp.json()["record"]
                            self.assertEqual(rec["status"], "APPROVED")
                            self.assertTrue(rec["is_approved"])
                            self.assertEqual(rec["reviewed_by"], ekyc_main.ADMIN_USERNAME)
                            self.assertIn("Glare ringan", rec["reviewer_notes"])
                            self.assertTrue(mock_wh.called)

                            persisted = ekyc_database.get_record_by_request_id("KYC-HERMES-01")
                            self.assertEqual(persisted["status"], "APPROVED")
                            self.assertIsNotNone(persisted["diagnostic_report"])

    def test_hybrid_inference_ollama_hermes3_structured_json_and_zero_pii(self) -> None:
        glare_res = _base_kyc_result()
        glare_res["data_ekstraksi"].update({
            "nik": "3171019999880001",
            "nik_masked": "317101******0001",
            "nama": "BUDI RAHASIA PRIBADI",
        })
        glare_res["validasi_anti_fraud"]["decision_tier"] = "MANUAL_REVIEW"
        glare_res["validasi_anti_fraud"]["is_overall_valid"] = False
        glare_res["validasi_anti_fraud"]["quality_gate"].update({
            "verdict": "FAIL_QUALITY",
            "glare_severity": "HIGH",
            "has_severe_glare": True,
            "glare_ratio": 0.22,
            "glare_max_blob_ratio": 0.14,
        })

        captured_requests = []

        class _FakeOllamaResp:
            def __init__(self, body_bytes: bytes) -> None:
                self._body = body_bytes

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        ollama_json_content = json.dumps({
            "primary_root_cause_code": "KTP_LAMINATION_GLARE",
            "severity": "MEDIUM",
            "recommended_action": "REQUEST_RECAPTURE",
            "recommended_action_label": "Minta Nasabah Foto Ulang KTP Tanpa Flash",
            "summary": "Pantulan glare tinggi pada laminasi KTP tanpa indikasi manipulasi ELA. Sesuai POJK No. 8 Tahun 2023 Pasal 21, minta foto ulang tanpa kilau cahaya.",
            "confidence": 0.93,
        })
        outer_resp = json.dumps({"message": {"role": "assistant", "content": ollama_json_content}}).encode("utf-8")

        def _fake_urlopen(req, timeout=None):
            captured_requests.append((req, timeout))
            return _FakeOllamaResp(outer_resp)

        with patch.dict(
            os.environ,
            {
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
                "OLLAMA_MODEL": "hermes3",
                "OLLAMA_NUM_GPU": "18",
                "OLLAMA_TIMEOUT_SECONDS": "4.5",
            },
            clear=False,
        ):
            with patch.object(hermes_diagnostic_agent.urllib.request, "urlopen", side_effect=_fake_urlopen):
                report = hermes_diagnostic_agent.run_hermes_diagnosis(
                    glare_res, decision_tier="MANUAL_REVIEW", request_id="KYC-OLLAMA-01"
                )

        self.assertEqual(len(captured_requests), 1)
        req_obj, req_timeout = captured_requests[0]
        self.assertEqual(req_obj.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(req_timeout, 4.5)

        raw_sent = req_obj.data.decode("utf-8")
        sent_json = json.loads(raw_sent)
        self.assertEqual(sent_json["model"], "hermes3")
        self.assertEqual(sent_json["format"], "json")
        self.assertEqual(sent_json["options"]["num_gpu"], 18)
        self.assertIn("keep_alive", sent_json)

        # Verifikasi konfigurasi default ramah RTX 3050 6GB + RAM 12GB (hermes3:3b, num_gpu=-1, keep_alive=2m)
        with patch.dict(os.environ, {"OLLAMA_MODEL": "hermes3:3b", "OLLAMA_NUM_GPU": "-1", "OLLAMA_TIMEOUT_SECONDS": "10.0", "OLLAMA_KEEP_ALIVE": "2m"}, clear=False):
            cfg_3b = hermes_diagnostic_agent._get_ollama_config()
            self.assertEqual(cfg_3b["model"], "hermes3:3b")
            self.assertEqual(cfg_3b["num_gpu"], -1)
            self.assertEqual(cfg_3b["timeout_sec"], 10.0)
            self.assertEqual(cfg_3b["keep_alive"], "2m")

        # Verifikasi strict Zero PII pada payload ke Ollama
        self.assertNotIn("BUDI RAHASIA PRIBADI", raw_sent)
        self.assertNotIn("3171019999880001", raw_sent)
        self.assertNotIn("317101******0001", raw_sent)

        self.assertEqual(report["inference_mode"], "ollama_hermes3")
        self.assertEqual(report["inference_model"], "hermes3")
        self.assertIsNone(report["fallback_reason"])
        self.assertEqual(report["primary_root_cause_code"], "KTP_LAMINATION_GLARE")
        self.assertEqual(report["severity"], "MEDIUM")
        self.assertEqual(report["recommended_action"], "REQUEST_RECAPTURE")
        self.assertEqual(report["confidence"], 0.93)
        self.assertEqual(len(report["investigation_trace"]), 4)
        self.assertFalse(report["pii_sent_to_cloud_llm"])

    def test_hybrid_inference_deterministic_fallback_on_error_timeout_and_bad_json(self) -> None:
        glare_res = _base_kyc_result()
        glare_res["validasi_anti_fraud"]["decision_tier"] = "MANUAL_REVIEW"
        glare_res["validasi_anti_fraud"]["is_overall_valid"] = False
        glare_res["validasi_anti_fraud"]["quality_gate"].update({
            "verdict": "FAIL_QUALITY",
            "glare_severity": "HIGH",
            "has_severe_glare": True,
            "glare_ratio": 0.20,
            "glare_max_blob_ratio": 0.15,
        })

        # 1. Ollama offline / connection refused
        with patch.object(
            hermes_diagnostic_agent.urllib.request,
            "urlopen",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            rep_down = hermes_diagnostic_agent.run_hermes_diagnosis(
                glare_res, decision_tier="MANUAL_REVIEW", request_id="KYC-FB-DOWN"
            )
        self.assertEqual(rep_down["inference_mode"], "deterministic_fallback")
        self.assertIn("URLError", rep_down["fallback_reason"])
        self.assertEqual(rep_down["primary_root_cause_code"], "KTP_LAMINATION_GLARE")
        self.assertEqual(rep_down["recommended_action"], "REQUEST_RECAPTURE")

        # 2. Ollama timeout
        with patch.object(
            hermes_diagnostic_agent.urllib.request,
            "urlopen",
            side_effect=TimeoutError("Read timed out"),
        ):
            rep_timeout = hermes_diagnostic_agent.run_hermes_diagnosis(
                glare_res, decision_tier="MANUAL_REVIEW", request_id="KYC-FB-TO"
            )
        self.assertEqual(rep_timeout["inference_mode"], "deterministic_fallback")
        self.assertIn("TimeoutError", rep_timeout["fallback_reason"])
        self.assertEqual(rep_timeout["primary_root_cause_code"], "KTP_LAMINATION_GLARE")

        # 3. Ollama returns invalid / non-compliant JSON schema
        class _BadJsonResp:
            def read(self) -> bytes:
                return json.dumps({
                    "message": {
                        "content": json.dumps({
                            "primary_root_cause_code": "KTP_LAMINATION_GLARE",
                            "severity": "INVALID_SEV",
                            "recommended_action": "UNKNOWN_ACTION",
                        })
                    }
                }).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with patch.object(
            hermes_diagnostic_agent.urllib.request,
            "urlopen",
            return_value=_BadJsonResp(),
        ):
            rep_bad = hermes_diagnostic_agent.run_hermes_diagnosis(
                glare_res, decision_tier="MANUAL_REVIEW", request_id="KYC-FB-JSON"
            )
        self.assertEqual(rep_bad["inference_mode"], "deterministic_fallback")
        self.assertIn("ValueError", rep_bad["fallback_reason"])
        self.assertEqual(rep_bad["primary_root_cause_code"], "KTP_LAMINATION_GLARE")
        self.assertEqual(rep_bad["recommended_action"], "REQUEST_RECAPTURE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
