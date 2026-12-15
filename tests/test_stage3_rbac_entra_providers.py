"""Stage 3 tests: 4-Role RBAC, Microsoft Entra ID RS256 JWT validation, & Azure AI/ML Provider Pattern."""

import io
import json
import os
import sys
import tempfile
import time
import urllib.error
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jwt
import numpy as np
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import auth_service
import ekyc_database
import main as ekyc_main
import rag_knowledge_service
from providers import llm_providers, ocr_providers


class Stage3RbacAndAzureProvidersTests(unittest.TestCase):
    def test_local_4_role_rbac_enforcement_matrix(self) -> None:
        env_users = {
            "AUTH_PROVIDER": "hybrid",
            "REQUIRE_STAFF_KYC": "false",
            "REVIEWER_USERNAME": "rev_user",
            "REVIEWER_PASSWORD": "rev-pass-123",
            "COMPLIANCE_USERNAME": "comp_user",
            "COMPLIANCE_PASSWORD": "comp-pass-123",
            "APPLICANT_USERNAME": "app_user",
            "APPLICANT_PASSWORD": "app-pass-123",
        }
        with patch.dict(os.environ, env_users, clear=False):
            # 1. Applicant: blocked from /admin APIs with 403
            c_app = TestClient(ekyc_main.app)
            r = c_app.post("/api/auth/login", json={"username": "app_user", "password": "app-pass-123"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["user"]["role"], "applicant")
            self.assertEqual(c_app.get("/api/admin/records").status_code, 403)
            self.assertEqual(c_app.post("/api/chat/rag", json={"message": "POJK?"}).status_code, 403)
            self.assertEqual(c_app.get("/api/admin/webhook-config").status_code, 403)

            # 2. KYC Reviewer: can read metrics/records & review, blocked from RAG/CSV/webhook-config
            c_rev = TestClient(ekyc_main.app)
            r = c_rev.post("/api/auth/login", json={"username": "rev_user", "password": "rev-pass-123"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["user"]["role"], "kyc_reviewer")
            with patch.object(ekyc_main, "get_compliance_metrics", return_value={"total_verifications": 0}):
                self.assertEqual(c_rev.get("/api/admin/metrics").status_code, 200)
            with patch.object(ekyc_main, "update_audit_review_decision", return_value={"request_id": "X", "status": "APPROVED", "is_approved": True, "message": "OK"}):
                with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                    self.assertEqual(c_rev.post("/api/admin/records/X/review", json={"decision": "APPROVED"}).status_code, 200)
            self.assertEqual(c_rev.post("/api/chat/rag", json={"message": "POJK?"}).status_code, 403)
            self.assertEqual(c_rev.get("/api/admin/export-csv").status_code, 403)
            self.assertEqual(c_rev.get("/api/admin/webhook-config").status_code, 403)

            # 3. Compliance Officer: can query RAG & export CSV, blocked from review & webhook-config
            c_comp = TestClient(ekyc_main.app)
            r = c_comp.post("/api/auth/login", json={"username": "comp_user", "password": "comp-pass-123"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["user"]["role"], "compliance_officer")
            self.assertEqual(c_comp.post("/api/chat/rag", json={"message": "kalau foto KTP diedit bagaimana aturannya?"}).status_code, 200)
            with patch.object(ekyc_main, "export_audit_records_to_csv", return_value="Ref_ID\n"):
                self.assertEqual(c_comp.get("/api/admin/export-csv").status_code, 200)
            self.assertEqual(c_comp.post("/api/admin/records/X/review", json={"decision": "APPROVED"}).status_code, 403)
            self.assertEqual(c_comp.get("/api/admin/webhook-config").status_code, 403)

            # 4. System Admin: full access
            c_adm = TestClient(ekyc_main.app)
            r = c_adm.post(
                "/api/auth/login",
                json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["user"]["role"], "system_admin")
            self.assertEqual(c_adm.get("/api/admin/webhook-config").status_code, 200)
            self.assertEqual(c_adm.get("/api/admin/providers/status").status_code, 200)

    def test_entra_id_rs256_jwt_jwks_verification_and_role_mapping(self) -> None:
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_key = private_key.public_key()
        other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        tenant_id = "11111111-2222-3333-4444-555555555555"
        client_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        issuer = f"https://login.microsoftonline.com/{tenant_id}/v2.0"

        def _sign_token(roles, exp_offset=300, aud=client_id, key=private_key):
            now = int(time.time())
            return jwt.encode(
                {
                    "sub": "entra-oid-999",
                    "tid": tenant_id,
                    "preferred_username": "auditor@banknusantara.onmicrosoft.com",
                    "aud": aud,
                    "iss": issuer,
                    "iat": now,
                    "exp": now + exp_offset,
                    "roles": roles,
                },
                key,
                algorithm="RS256",
                headers={"kid": "test-kid-1"},
            )

        fake_jwk_client = SimpleNamespace(
            get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key)
        )

        entra_env = {
            "AUTH_PROVIDER": "entra_id",
            "REQUIRE_STAFF_KYC": "false",
            "AZURE_TENANT_ID": tenant_id,
            "AZURE_CLIENT_ID": client_id,
            "AZURE_AUDIENCE": client_id,
            "AZURE_ENTRA_ISSUER": issuer,
        }
        client = TestClient(ekyc_main.app)

        with patch.dict(os.environ, entra_env, clear=False):
            with patch.object(auth_service, "_get_jwks_client", return_value=fake_jwk_client):
                # Local cookie login disabled when AUTH_PROVIDER=entra_id
                local_attempt = client.post(
                    "/api/auth/login",
                    json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                )
                self.assertEqual(local_attempt.status_code, 400)

                # Valid Reviewer JWT
                rev_tok = _sign_token(["KYC.Reviewer"])
                me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {rev_tok}"})
                self.assertEqual(me_resp.status_code, 200)
                self.assertEqual(me_resp.json()["user"]["auth_provider"], "entra_id")
                self.assertEqual(me_resp.json()["user"]["role"], "kyc_reviewer")

                # Reviewer blocked from compliance RAG
                self.assertEqual(
                    client.post(
                        "/api/chat/rag",
                        json={"message": "POJK?"},
                        headers={"Authorization": f"Bearer {rev_tok}"},
                    ).status_code,
                    403,
                )

                # Valid Compliance Officer JWT -> RAG allowed
                comp_tok = _sign_token(["Compliance.Officer"])
                rag_resp = client.post(
                    "/api/chat/rag",
                    json={"message": "kalau foto KTP diedit bagaimana aturannya?"},
                    headers={"Authorization": f"Bearer {comp_tok}"},
                )
                self.assertEqual(rag_resp.status_code, 200)

                # Expired, wrong-signature, and wrong-audience JWT -> 401
                for bad_tok in (
                    _sign_token(["System.Admin"], exp_offset=-60),
                    _sign_token(["System.Admin"], key=other_key),
                    _sign_token(["System.Admin"], aud="wrong-client-id"),
                ):
                    bad_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_tok}"})
                    self.assertEqual(bad_resp.status_code, 401)

    def test_azure_openai_llm_provider_and_zero_pii_fallback(self) -> None:
        azure_env = {
            "LLM_PROVIDER": "azure_openai",
            "AZURE_OPENAI_ENDPOINT": "https://my-ekyc-oai.openai.azure.com",
            "AZURE_OPENAI_API_KEY": "fake-azure-oai-key",
            "AZURE_OPENAI_DEPLOYMENT": "gpt-4o-mini-ekyc",
            "AZURE_OPENAI_API_VERSION": "2024-06-01",
        }
        captured_urls = []

        class _FakeAzureOaiResp:
            def read(self) -> bytes:
                return json.dumps({
                    "choices": [
                        {
                            "message": {
                                "content": "Berdasarkan POJK No. 8 Tahun 2023 Pasal 21, e-KYC non-tatap muka wajib 2 faktor."
                            }
                        }
                    ]
                }).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def _fake_urlopen(req, timeout=None):
            captured_urls.append(req.full_url)
            return _FakeAzureOaiResp()

        with patch.dict(os.environ, azure_env, clear=False):
            with patch.object(llm_providers.urllib.request, "urlopen", side_effect=_fake_urlopen):
                res = rag_knowledge_service.ask_compliance_copilot(
                    "apa dasar hukum POJK No. 8 Tahun 2023 untuk verifikasi elektronik?"
                )

        self.assertEqual(len(captured_urls), 1)
        self.assertIn("openai/deployments/gpt-4o-mini-ekyc/chat/completions", captured_urls[0])
        self.assertEqual(res["provider_id"], "azure_openai")
        self.assertIn("Azure OpenAI", res["engine"])
        self.assertFalse(res["pii_sent_to_cloud_llm"])

        # Fallback to LocalDeterministicLLMProvider when Azure OpenAI errors out
        with patch.dict(os.environ, azure_env, clear=False):
            with patch.object(
                llm_providers.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("Azure unreachable"),
            ):
                fb_res = rag_knowledge_service.ask_compliance_copilot(
                    "kalau foto KTP diedit bagaimana aturannya?"
                )
        self.assertEqual(fb_res["provider_id"], "local")
        self.assertIn("Local Vector RAG Engine", fb_res["engine"])
        self.assertFalse(fb_res["pii_sent_to_cloud_llm"])

    def test_azure_document_intelligence_ocr_pii_gate_and_fallback(self) -> None:
        fake_reader = lambda: None
        base_env = {
            "OCR_PROVIDER": "azure_doc_intel",
            "AZURE_DOC_INTEL_ENDPOINT": "https://my-doc-intel.cognitiveservices.azure.com",
            "AZURE_DOC_INTEL_KEY": "fake-doc-key",
            "AZURE_DOC_INTEL_ALLOW_PII": "false",
        }
        with patch.dict(os.environ, base_env, clear=False):
            resolved = ocr_providers.resolve_ocr_provider(fake_reader)
            self.assertEqual(resolved.provider_id, "local_easyocr")

        opt_in_env = dict(base_env, AZURE_DOC_INTEL_ALLOW_PII="true")

        class _PostResp:
            headers = {"Operation-Location": "https://my-doc-intel.cognitiveservices.azure.com/ops/123"}

            def read(self) -> bytes:
                return b"{}"

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class _PollResp:
            def read(self) -> bytes:
                return json.dumps({
                    "status": "succeeded",
                    "analyzeResult": {
                        "pages": [
                            {
                                "lines": [
                                    {"content": "PROVINSI DKI JAKARTA", "polygon": [10, 10, 200, 10, 200, 30, 10, 30]},
                                    {"content": "NIK : 3171010101900001", "polygon": [10, 50, 250, 50, 250, 70, 10, 70]},
                                    {"content": "Nama : BUDI SYNTHETIC", "polygon": [10, 80, 220, 80, 220, 100, 10, 100]},
                                ]
                            }
                        ]
                    },
                }).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        dummy_img = np.zeros((100, 160, 3), dtype=np.uint8)
        with patch.dict(os.environ, opt_in_env, clear=False):
            with patch.object(ocr_providers.urllib.request, "urlopen", side_effect=[_PostResp(), _PollResp()]):
                lines, provider_id = ocr_providers.extract_ktp_lines_with_provider(
                    reader_factory=fake_reader,
                    left_roi=dummy_img,
                    enhanced_gray=dummy_img[:, :, 0],
                    deskewed_img=dummy_img,
                )
        self.assertEqual(provider_id, "azure_doc_intel")
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[1][1], "NIK : 3171010101900001")

    def test_mandatory_customer_login_and_applicant_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "auth_users_test.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        with patch.dict(os.environ, {"AUTH_PROVIDER": "hybrid", "REQUIRE_STAFF_KYC": "false"}, clear=False):
                            anon = TestClient(ekyc_main.app)

                            # 1. Anonymous user visiting / gets public VerifID Indonesia landing page (200)
                            home_anon = anon.get("/", follow_redirects=False)
                            self.assertEqual(home_anon.status_code, 200)
                            self.assertIn("VerifID Indonesia", home_anon.text)
                            self.assertIn("Verified KYC Pass", home_anon.text)
                            self.assertIn("/login?mode=register", home_anon.text)
                            self.assertIn("#alur-verifikasi", home_anon.text)
                            self.assertIn("lucide.createIcons()", home_anon.text)
                            self.assertIn("Schibsted Grotesk", home_anon.text)
                            self.assertNotIn("btnStartLiveness", home_anon.text)

                            # 2. Anonymous verification, customer dashboard & certificate calls return 401; /admin redirects to /login
                            self.assertEqual(anon.get("/admin", follow_redirects=False).status_code, 303)
                            self.assertEqual(
                                anon.post("/api/verify", files={"file": ("ktp.jpg", io.BytesIO(b"x"), "image/jpeg")}).status_code,
                                401,
                            )
                            self.assertEqual(
                                anon.post("/api/v1/verify-ktp", files={"file": ("ktp.jpg", io.BytesIO(b"x"), "image/jpeg")}).status_code,
                                401,
                            )
                            self.assertEqual(anon.get("/api/customer/dashboard").status_code, 401)
                            self.assertEqual(anon.get("/api/customer/certificate/KYC-TEST").status_code, 401)
                            self.assertEqual(anon.post("/api/download-certificate", json={"request_id": "X"}).status_code, 401)
                            self.assertEqual(anon.get("/api/download-certificate/KYC-TEST").status_code, 401)

                            # 3. Registration rejects reserved staff username, short password, or invalid/missing NIK
                            bad_reserved = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": ekyc_main.ADMIN_USERNAME,
                                    "password": "valid-password-123",
                                    "full_name": "Impostor Admin",
                                    "nik": "3171010101900001",
                                },
                            )
                            self.assertEqual(bad_reserved.status_code, 400)

                            bad_short = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": "nasabah1",
                                    "password": "123",
                                    "full_name": "Short",
                                    "nik": "3171010101900001",
                                },
                            )
                            self.assertEqual(bad_short.status_code, 400)

                            bad_missing_nik = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": "nasabah.nonik",
                                    "password": "valid-password-123",
                                    "full_name": "Tanpa NIK",
                                },
                            )
                            self.assertEqual(bad_missing_nik.status_code, 400)

                            # 4. Self-registration succeeds -> locked to applicant with masked NIK & redirected to /
                            c_reg = TestClient(ekyc_main.app)
                            reg_resp = c_reg.post(
                                "/api/auth/register",
                                json={
                                    "username": "budi.nasabah",
                                    "password": "nasabah-pass-123",
                                    "full_name": "Budi Nasabah",
                                    "nik": "3171010101900001",
                                },
                            )
                            self.assertEqual(reg_resp.status_code, 200)
                            reg_body = reg_resp.json()
                            self.assertTrue(reg_body["success"])
                            self.assertEqual(reg_body["user"]["role"], "applicant")
                            self.assertEqual(reg_body["user"]["nik_masked"], "317101******0001")
                            self.assertEqual(reg_body["redirect_url"], "/")

                            # 5. Authenticated applicant sees Dashboard at /, /login redirects to /, /admin redirects to /login
                            home_auth = c_reg.get("/", follow_redirects=False)
                            self.assertEqual(home_auth.status_code, 200)
                            self.assertIn("budi.nasabah", home_auth.text)
                            self.assertIn("account-progress-bar", home_auth.text)
                            self.assertIn("kyc-pass-card", home_auth.text)
                            self.assertIn("const btnStartLiveness", home_auth.text)
                            self.assertIn("/api/liveness/probe", home_auth.text)
                            self.assertIn("lucide.createIcons()", home_auth.text)
                            self.assertIn("/api/auth/logout", home_auth.text)

                            login_while_app = c_reg.get("/login", follow_redirects=False)
                            self.assertEqual(login_while_app.status_code, 303)
                            self.assertEqual(login_while_app.headers["location"], "/")

                            admin_while_app = c_reg.get("/admin", follow_redirects=False)
                            self.assertEqual(admin_while_app.status_code, 303)
                            self.assertEqual(admin_while_app.headers["location"], "/login")

                            # 6. Authenticated applicant can submit /api/verify & POST /api/download-certificate
                            fake_ok = {
                                "status": "SUCCESS",
                                "message": "OK",
                                "auto_crop": {"is_deskewed": False, "deskewed_ktp_thumb": None},
                                "data_ekstraksi": {
                                    "nik": "3171010101900001",
                                    "nik_masked": "317101******0001",
                                    "nama": "BUDI NASABAH",
                                    "tanggal_lahir": "1990-01-01",
                                    "alamat": "JL MERDEKA",
                                    "kabupaten_kota": "KOTA JAKARTA PUSAT",
                                },
                                "validasi_anti_fraud": {
                                    "decision_tier": "AUTO_APPROVED",
                                    "hard_failures": [],
                                    "review_reasons": [],
                                    "is_nik_valid": True,
                                    "is_overall_valid": True,
                                    "is_region_consistent": True,
                                    "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                                    "quality_gate": {"verdict": "PASS", "quality_score": 99.0},
                                    "ela_forensik": {"is_tampered": False, "integrity_score": 98.0},
                                },
                                "biometrik_wajah": {
                                    "is_match": True,
                                    "similarity_score": 92.0,
                                    "l2_distance": 0.45,
                                    "liveness": {"is_live": True, "liveness_score": 95.0, "moire_detected": False},
                                },
                                "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 80.0}},
                            }
                            with patch.object(ekyc_main, "process_ktp", return_value=fake_ok):
                                with patch.object(ekyc_main, "save_audit_record", return_value=1):
                                    with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                                        v_resp = c_reg.post(
                                            "/api/verify",
                                            files={"file": ("ktp.jpg", io.BytesIO(b"fake-jpg"), "image/jpeg")},
                                        )
                            self.assertEqual(v_resp.status_code, 200)

                            cert_post = c_reg.post(
                                "/api/download-certificate",
                                json={"request_id": "KYC-APP-1", "data": fake_ok},
                            )
                            self.assertEqual(cert_post.status_code, 200)
                            self.assertEqual(cert_post.headers["content-type"], "application/pdf")

                            # Applicant blocked from reading stored certificates by ID (requires records:read)
                            self.assertEqual(c_reg.get("/api/download-certificate/KYC-APP-1").status_code, 403)

                            # 7. Logout clears cookie, / returns public landing page, protected routes require login
                            logout_resp = c_reg.get("/api/auth/logout", follow_redirects=False)
                            self.assertEqual(logout_resp.status_code, 303)
                            self.assertEqual(logout_resp.headers["location"], "/login")
                            after_logout_home = c_reg.get("/", follow_redirects=False)
                            self.assertEqual(after_logout_home.status_code, 200)
                            self.assertIn("VerifID Indonesia", after_logout_home.text)
                            self.assertNotIn("budi.nasabah", after_logout_home.text)
                            self.assertEqual(c_reg.get("/api/customer/dashboard").status_code, 401)
                            self.assertEqual(c_reg.get("/admin", follow_redirects=False).status_code, 303)

                            # 8. Re-login with DB registered credentials redirects to /; staff login redirects to /admin
                            relogin = c_reg.post(
                                "/api/auth/login",
                                json={"username": "budi.nasabah", "password": "nasabah-pass-123"},
                            )
                            self.assertEqual(relogin.status_code, 200)
                            self.assertEqual(relogin.json()["user"]["role"], "applicant")
                            self.assertEqual(relogin.json()["redirect_url"], "/")

                            c_staff = TestClient(ekyc_main.app)
                            staff_login = c_staff.post(
                                "/api/auth/login",
                                json={
                                    "username": ekyc_main.ADMIN_USERNAME,
                                    "password": ekyc_main.ADMIN_PASSWORD,
                                },
                            )
                            self.assertEqual(staff_login.status_code, 200)
                            self.assertEqual(staff_login.json()["redirect_url"], "/admin")
                            login_while_staff = c_staff.get("/login", follow_redirects=False)
                            self.assertEqual(login_while_staff.status_code, 303)
                            self.assertEqual(login_while_staff.headers["location"], "/admin")

    def test_admin_user_role_promotion_and_activation_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "admin_user_mgmt_test.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        env_cfg = {
                            "AUTH_PROVIDER": "hybrid",
                            "REQUIRE_STAFF_KYC": "false",
                            "REVIEWER_USERNAME": "reviewer_env",
                            "REVIEWER_PASSWORD": "reviewer-pass-123",
                        }
                        with patch.dict(os.environ, env_cfg, clear=False):
                            # 1. Register nasabah account
                            c_user = TestClient(ekyc_main.app)
                            r_reg = c_user.post(
                                "/api/auth/register",
                                json={
                                    "username": "andi.nasabah",
                                    "password": "user-pass-123",
                                    "full_name": "Andi Wijaya",
                                    "nik": "5171010101950001",
                                },
                            )
                            self.assertEqual(r_reg.status_code, 200)
                            self.assertEqual(r_reg.json()["user"]["role"], "applicant")

                            # 2. Applicant and Reviewer are blocked from user management (403)
                            self.assertEqual(c_user.get("/api/admin/users").status_code, 403)
                            c_rev = TestClient(ekyc_main.app)
                            c_rev.post("/api/auth/login", json={"username": "reviewer_env", "password": "reviewer-pass-123"})
                            self.assertEqual(c_rev.get("/api/admin/users").status_code, 403)
                            self.assertEqual(
                                c_rev.post("/api/admin/users/andi.nasabah/access", json={"role": "kyc_reviewer"}).status_code,
                                403,
                            )

                            # 3. System Admin can list users and see registered + .env accounts without passwords
                            c_adm = TestClient(ekyc_main.app)
                            self.assertEqual(
                                c_adm.post(
                                    "/api/auth/login",
                                    json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                                ).status_code,
                                200,
                            )
                            list_resp = c_adm.get("/api/admin/users")
                            self.assertEqual(list_resp.status_code, 200)
                            list_data = list_resp.json()
                            self.assertTrue(any(u["username"] == "andi.nasabah" for u in list_data["registered_users"]))
                            self.assertTrue(any(u["username"] == ekyc_main.ADMIN_USERNAME for u in list_data["system_accounts"]))
                            self.assertNotIn("password", json.dumps(list_data).lower())

                            # 4. System Admin promotes registered applicant to kyc_reviewer -> user logs in directly to /admin
                            promo = c_adm.post(
                                "/api/admin/users/andi.nasabah/access",
                                json={"role": "kyc_reviewer"},
                            )
                            self.assertEqual(promo.status_code, 200)
                            self.assertEqual(promo.json()["user"]["role"], "kyc_reviewer")

                            c_promoted = TestClient(ekyc_main.app)
                            login_promo = c_promoted.post(
                                "/api/auth/login",
                                json={"username": "andi.nasabah", "password": "user-pass-123"},
                            )
                            self.assertEqual(login_promo.status_code, 200)
                            self.assertEqual(login_promo.json()["user"]["role"], "kyc_reviewer")
                            self.assertEqual(login_promo.json()["redirect_url"], "/admin")
                            self.assertEqual(c_promoted.get("/admin", follow_redirects=False).status_code, 200)

                            # 5. Deactivating account blocks subsequent logins (401), reactivating restores access
                            deact = c_adm.post("/api/admin/users/andi.nasabah/access", json={"is_active": False})
                            self.assertEqual(deact.status_code, 200)
                            self.assertFalse(deact.json()["user"]["is_active"])

                            c_deact = TestClient(ekyc_main.app)
                            self.assertEqual(
                                c_deact.post("/api/auth/login", json={"username": "andi.nasabah", "password": "user-pass-123"}).status_code,
                                401,
                            )

                            react = c_adm.post("/api/admin/users/andi.nasabah/access", json={"is_active": True})
                            self.assertEqual(react.status_code, 200)
                            self.assertTrue(react.json()["user"]["is_active"])
                            self.assertEqual(
                                c_deact.post("/api/auth/login", json={"username": "andi.nasabah", "password": "user-pass-123"}).status_code,
                                200,
                            )

                            # 6. Guards for invalid role, missing user, and .env account protection
                            self.assertEqual(
                                c_adm.post("/api/admin/users/andi.nasabah/access", json={"role": "super_hacker"}).status_code,
                                400,
                            )
                            self.assertEqual(
                                c_adm.post("/api/admin/users/nonexistent_user/access", json={"role": "applicant"}).status_code,
                                404,
                            )
                            self.assertEqual(
                                c_adm.post(f"/api/admin/users/{ekyc_main.ADMIN_USERNAME}/access", json={"role": "applicant"}).status_code,
                                400,
                            )

                            # 7. UI templates enforce Clean Institutional Banking / antislop and preserve key DOM hooks
                            anon_ui = TestClient(ekyc_main.app)
                            login_html = anon_ui.get("/login").text
                            self.assertNotIn("SISTEM TERPROTEKSI 256-BIT", login_html)
                            self.assertNotIn("Auth Provider:", login_html)
                            self.assertNotIn("Demo Nasabah:", login_html)
                            self.assertNotIn("pl-9.5", login_html)
                            self.assertIn('id="auth-heading"', login_html)
                            self.assertIn('id="tab-login"', login_html)
                            self.assertIn('id="tab-register"', login_html)
                            self.assertIn('id="reg-nik"', login_html)
                            self.assertIn('id="reg-nik-region-badge"', login_html)
                            self.assertIn('/api/public/nik-region', login_html)
                            self.assertIn('lg:grid-cols-2', login_html)

                            admin_html = c_adm.get("/admin").text
                            self.assertIn('id="hermes-inference-badge"', admin_html)
                            self.assertIn('id="admin-sidebar"', admin_html)
                            self.assertIn('id="detail-drawer-panel"', admin_html)
                            self.assertIn('id="view-analytics"', admin_html)
                            self.assertIn('id="view-playground"', admin_html)

                            landing_html = anon_ui.get("/").text
                            self.assertIn('id="sim-btn-valid"', landing_html)
                            self.assertIn('id="sim-btn-glare"', landing_html)
                            self.assertIn('id="sim-btn-spoof"', landing_html)
                            self.assertIn('id="api-json-preview"', landing_html)

    def test_unique_nik_registration_mismatch_and_approved_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "unique_nik_kyc_test.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        with patch.dict(os.environ, {"AUTH_PROVIDER": "hybrid", "REQUIRE_STAFF_KYC": "false"}, clear=False):
                            anon = TestClient(ekyc_main.app)

                            # 1b. Public NIK 6-digit region prefix lookup returns Kemendagri hierarchy
                            reg_ok = anon.get("/api/public/nik-region?prefix=317101")
                            self.assertEqual(reg_ok.status_code, 200)
                            self.assertTrue(reg_ok.json()["valid"])
                            self.assertIn("JAKARTA", reg_ok.json()["provinsi"])
                            self.assertIsNotNone(reg_ok.json()["kabupaten_kota"])
                            self.assertIsNotNone(reg_ok.json()["kecamatan"])

                            reg_bad = anon.get("/api/public/nik-region?prefix=999999")
                            self.assertEqual(reg_bad.status_code, 200)
                            self.assertFalse(reg_bad.json()["valid"])

                            reg_short = anon.get("/api/public/nik-region?prefix=3171")
                            self.assertEqual(reg_short.status_code, 200)
                            self.assertFalse(reg_short.json()["valid"])

                            # 1. Invalid Kemendagri region code & invalid calendar date must be rejected
                            bad_region = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": "bad.region",
                                    "password": "password-123",
                                    "full_name": "Bad Region",
                                    "nik": "9999990101900001",
                                },
                            )
                            self.assertEqual(bad_region.status_code, 400)

                            bad_date = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": "bad.date",
                                    "password": "password-123",
                                    "full_name": "Bad Date",
                                    "nik": "3171019999900001",
                                },
                            )
                            self.assertEqual(bad_date.status_code, 400)

                            # 2. First customer registers with valid Kemendagri 16-digit NIK -> succeeds
                            c_owner = TestClient(ekyc_main.app)
                            reg_a = c_owner.post(
                                "/api/auth/register",
                                json={
                                    "username": "sari.kusuma@mail.test",
                                    "password": "password-123",
                                    "full_name": "Sari Kusuma",
                                    "nik": "3171014101920001",  # female +40 day code (01-01-1992) Jakarta Pusat
                                },
                            )
                            self.assertEqual(reg_a.status_code, 200)
                            self.assertEqual(reg_a.json()["user"]["nik_masked"], "317101******0001")

                            # 3. Second customer trying the same NIK must be rejected (anti-double NIK)
                            dup_nik = anon.post(
                                "/api/auth/register",
                                json={
                                    "username": "impostor.sari",
                                    "password": "password-123",
                                    "full_name": "Impostor Sari",
                                    "nik": "3171014101920001",
                                },
                            )
                            self.assertEqual(dup_nik.status_code, 400)
                            self.assertIn("NIK sudah terdaftar", dup_nik.json()["message"])

                            # Register second valid customer for cross-account isolation checks later
                            c_other = TestClient(ekyc_main.app)
                            reg_b = c_other.post(
                                "/api/auth/register",
                                json={
                                    "username": "rizky.pratama",
                                    "password": "password-123",
                                    "full_name": "Rizky Pratama",
                                    "nik": "9301010101990001",
                                },
                            )
                            self.assertEqual(reg_b.status_code, 200)

                            # 4. Initial dashboard shows unissued KYC Pass & stage 1 (Akun NIK Terdaftar)
                            dash_init = c_owner.get("/api/customer/dashboard")
                            self.assertEqual(dash_init.status_code, 200)
                            d0 = dash_init.json()["dashboard"]
                            self.assertFalse(d0["is_kyc_verified"])
                            self.assertEqual(d0["pass_id"], "BELUM_TERBIT")
                            self.assertIsNone(d0["qr_data_uri"])
                            self.assertEqual(d0["status_code"], "PENDING_KYC")
                            self.assertTrue(d0["can_submit_kyc"])
                            self.assertEqual(d0["stage"], 1)

                            # 5. Uploading a KTP whose OCR NIK != account NIK triggers REJECTED (NIK_ACCOUNT_MISMATCH)
                            mismatch_payload = {
                                "status": "SUCCESS",
                                "message": "OK",
                                "auto_crop": {"is_deskewed": False, "deskewed_ktp_thumb": None},
                                "data_ekstraksi": {
                                    "nik": "5171010101950001",  # Bali NIK != registered 3171014101920001
                                    "nik_masked": "517101******0001",
                                    "nama": "ORANG LAIN",
                                    "tanggal_lahir": "1995-01-01",
                                    "alamat": "JL DENPASAR",
                                    "kabupaten_kota": "KOTA DENPASAR",
                                },
                                "validasi_anti_fraud": {
                                    "decision_tier": "AUTO_APPROVED",
                                    "hard_failures": [],
                                    "review_reasons": [],
                                    "is_nik_valid": True,
                                    "is_overall_valid": True,
                                    "is_region_consistent": True,
                                    "wilayah_dukcapil": "Kota Denpasar, Bali",
                                    "quality_gate": {"verdict": "PASS", "quality_score": 98.0},
                                    "ela_forensik": {"is_tampered": False, "integrity_score": 97.0},
                                },
                                "biometrik_wajah": {
                                    "is_match": True,
                                    "similarity_score": 91.0,
                                    "l2_distance": 0.42,
                                    "liveness": {"is_live": True, "liveness_score": 95.0, "moire_detected": False},
                                },
                                "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 90.0}},
                            }
                            with patch.object(ekyc_main, "process_ktp", return_value=mismatch_payload):
                                with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                                    mismatch_resp = c_owner.post(
                                        "/api/verify",
                                        files={"file": ("ktp_other.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                    )
                            self.assertEqual(mismatch_resp.status_code, 200)
                            mismatch_data = mismatch_resp.json()
                            mismatch_req_id = mismatch_data["request_id"]
                            self.assertEqual(mismatch_data["code"], "NIK_ACCOUNT_MISMATCH")
                            self.assertEqual(mismatch_data["status"], "REJECTED (NIK_ACCOUNT_MISMATCH)")
                            self.assertEqual(mismatch_data["decision_tier"], "REJECTED")
                            self.assertIn("NIK_ACCOUNT_MISMATCH", mismatch_data["data"]["validasi_anti_fraud"]["hard_failures"])
                            self.assertFalse(mismatch_data["data"]["validasi_anti_fraud"]["is_overall_valid"])
                            self.assertFalse(mismatch_data["data"]["validasi_anti_fraud"]["nik_account_match"])

                            # Dashboard records the rejected attempt and still allows re-submission
                            dash_after_rej = c_owner.get("/api/customer/dashboard").json()["dashboard"]
                            self.assertFalse(dash_after_rej["is_kyc_verified"])
                            self.assertEqual(dash_after_rej["status_code"], "REJECTED")
                            self.assertTrue(dash_after_rej["can_submit_kyc"])
                            self.assertEqual(dash_after_rej["stage"], 2)
                            self.assertEqual(len(dash_after_rej["history"]), 1)
                            self.assertIn("NIK_ACCOUNT_MISMATCH", dash_after_rej["history"][0]["message"])

                            # 6. Submitting matching KTP -> AUTO_APPROVED unlocks Verified KYC Pass, QR & PDF download
                            matched_payload = {
                                "status": "SUCCESS",
                                "message": "OK",
                                "auto_crop": {"is_deskewed": False, "deskewed_ktp_thumb": None},
                                "data_ekstraksi": {
                                    "nik": "3171014101920001",
                                    "nik_masked": "317101******0001",
                                    "nama": "SARI KUSUMA",
                                    "tanggal_lahir": "1992-01-01",
                                    "alamat": "JL THAMRIN",
                                    "kabupaten_kota": "KOTA JAKARTA PUSAT",
                                },
                                "validasi_anti_fraud": {
                                    "decision_tier": "AUTO_APPROVED",
                                    "hard_failures": [],
                                    "review_reasons": [],
                                    "is_nik_valid": True,
                                    "is_overall_valid": True,
                                    "is_region_consistent": True,
                                    "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                                    "quality_gate": {"verdict": "PASS", "quality_score": 99.0},
                                    "ela_forensik": {"is_tampered": False, "integrity_score": 98.0},
                                },
                                "biometrik_wajah": {
                                    "is_match": True,
                                    "similarity_score": 95.0,
                                    "l2_distance": 0.35,
                                    "liveness": {"is_live": True, "liveness_score": 97.0, "moire_detected": False},
                                },
                                "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 75.0}},
                            }
                            with patch.object(ekyc_main, "process_ktp", return_value=matched_payload):
                                with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                                    ok_resp = c_owner.post(
                                        "/api/verify",
                                        files={"file": ("ktp_sari.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                    )
                            self.assertEqual(ok_resp.status_code, 200)
                            approved_req_id = ok_resp.json()["request_id"]

                            dash_approved = c_owner.get("/api/customer/dashboard").json()["dashboard"]
                            self.assertTrue(dash_approved["is_kyc_verified"])
                            self.assertEqual(dash_approved["status_code"], "APPROVED")
                            self.assertFalse(dash_approved["can_submit_kyc"])
                            self.assertEqual(dash_approved["stage"], 3)
                            self.assertEqual(dash_approved["pass_id"], approved_req_id)
                            self.assertEqual(dash_approved["public_verify_path"], f"/verify/{approved_req_id}")
                            self.assertTrue(dash_approved["qr_data_uri"].startswith("data:image/png;base64,"))
                            self.assertEqual(dash_approved["approved_request_id"], approved_req_id)

                            # Logged-in dashboard HTML shows active KYC Pass, QR link & PDF button
                            owner_dash_html = c_owner.get("/").text
                            self.assertIn(f"/verify/{approved_req_id}", owner_dash_html)
                            self.assertIn("btn-dashboard-pdf", owner_dash_html)
                            self.assertNotIn("8801-", owner_dash_html)

                            # Customer can download own PDF certificate; another applicant is denied (403)
                            own_pdf = c_owner.get(f"/api/customer/certificate/{approved_req_id}")
                            self.assertEqual(own_pdf.status_code, 200)
                            self.assertEqual(own_pdf.headers["content-type"], "application/pdf")
                            self.assertEqual(
                                c_other.get(f"/api/customer/certificate/{approved_req_id}").status_code,
                                403,
                            )

                            # 7. Public Verification Proof Endpoint (/verify/{ref_id}) works without auth & enforces Zero-PII
                            pub_ok = anon.get(f"/verify/{approved_req_id}")
                            self.assertEqual(pub_ok.status_code, 200)
                            self.assertIn(approved_req_id, pub_ok.text)
                            self.assertIn("TERVERIFIKASI SAH (APPROVED)", pub_ok.text)
                            self.assertIn("317101******0001", pub_ok.text)
                            self.assertIn("Kota Jakarta Pusat, DKI Jakarta", pub_ok.text)
                            self.assertIn("S**I K****A", pub_ok.text)
                            self.assertIn("data:image/png;base64,", pub_ok.text)
                            self.assertNotIn("3171014101920001", pub_ok.text)
                            self.assertNotIn("JL THAMRIN", pub_ok.text)
                            self.assertNotIn("SARI KUSUMA", pub_ok.text)

                            pub_rej = anon.get(f"/verify/{mismatch_req_id}")
                            self.assertEqual(pub_rej.status_code, 200)
                            self.assertIn("TIDAK TERVERIFIKASI (REJECTED)", pub_rej.text)

                            pub_missing = anon.get("/verify/KYC-DOES-NOT-EXIST")
                            self.assertEqual(pub_missing.status_code, 404)
                            self.assertIn("Bukti Verifikasi Tidak Ditemukan", pub_missing.text)

                            # 8. Submitting again after APPROVED is blocked (409 ALREADY_APPROVED)
                            with patch.object(ekyc_main, "process_ktp", return_value=matched_payload):
                                blocked_resp = c_owner.post(
                                    "/api/verify",
                                    files={"file": ("ktp_sari2.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                )
                            self.assertEqual(blocked_resp.status_code, 409)
                            self.assertEqual(blocked_resp.json()["code"], "ALREADY_APPROVED")

                            # 9. Static VerifID / Stripe-Identity & antislop verification across UI templates & DESIGN.md
                            for rel in (
                                "DESIGN.md",
                                "templates/index.html",
                                "templates/login.html",
                                "templates/admin.html",
                                "templates/verify_public.html",
                            ):
                                text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
                                self.assertNotIn("\u2014", text, f"Em dash found in {rel}")
                                self.assertNotIn("NusaBank", text, f"Simulated bank brand found in {rel}")
                                self.assertIn("Schibsted Grotesk", text, f"Missing Schibsted Grotesk in {rel}")
                                if rel.endswith(".html"):
                                    self.assertIn("lucide.createIcons()", text, f"Missing global Lucide init in {rel}")
                                    for ch_ord in range(0x1F300, 0x1FAFF):
                                        self.assertNotIn(chr(ch_ord), text, f"Emoji U+{ch_ord:X} found in {rel}")

    def test_mandatory_staff_kyc_verification_gate_and_daylight_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "staff_kyc_gate_test.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        env_cfg = {
                            "AUTH_PROVIDER": "hybrid",
                            "REQUIRE_STAFF_KYC": "true",
                            "REVIEWER_USERNAME": "rev_gated",
                            "REVIEWER_PASSWORD": "rev-gated-pass-123",
                        }
                        with patch.dict(os.environ, env_cfg, clear=False):
                            # 1. Unverified system_admin and kyc_reviewer are redirected to /?notice=staff_kyc_required
                            c_adm = TestClient(ekyc_main.app)
                            adm_login = c_adm.post(
                                "/api/auth/login",
                                json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                            )
                            self.assertEqual(adm_login.status_code, 200)
                            self.assertEqual(adm_login.json()["redirect_url"], "/?notice=staff_kyc_required")

                            me_unverified = c_adm.get("/api/auth/me").json()
                            self.assertTrue(me_unverified["user"]["staff_kyc_gate_enabled"])
                            self.assertFalse(me_unverified["user"]["is_kyc_verified"])

                            portal_blocked = c_adm.get("/admin", follow_redirects=False)
                            self.assertEqual(portal_blocked.status_code, 303)
                            self.assertEqual(portal_blocked.headers["location"], "/?notice=staff_kyc_required")

                            api_blocked = c_adm.get("/api/admin/metrics")
                            self.assertEqual(api_blocked.status_code, 403)
                            self.assertIn("STAFF_KYC_REQUIRED", api_blocked.json()["detail"])
                            self.assertEqual(c_adm.post("/api/chat/rag", json={"message": "POJK?"}).status_code, 403)

                            dash_notice = c_adm.get("/?notice=staff_kyc_required")
                            self.assertEqual(dash_notice.status_code, 200)
                            self.assertIn('id="staff-kyc-notice"', dash_notice.text)
                            self.assertIn('id="customer-copilot-container"', dash_notice.text)

                            # 2. Once admin completes APPROVED e-KYC, portal & admin APIs unlock cleanly
                            ekyc_database.save_audit_record({
                                "request_id": "KYC-ADMIN-SELF",
                                "owner_username": ekyc_main.ADMIN_USERNAME,
                                "timestamp": "2026-12-15 14:00:00 UTC",
                                "latency_ms": 640.0,
                                "nama": "ADMIN TERVERIFIKASI",
                                "nik_masked": "317101******0099",
                                "tanggal_lahir": "1990-01-01",
                                "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                                "is_nik_valid": True,
                                "is_region_consistent": True,
                                "is_liveness_verified": True,
                                "liveness_score": 96.0,
                                "ela_score": 99.0,
                                "is_tampered": False,
                                "biometric_score": 91.5,
                                "l2_distance": 0.42,
                                "status": "APPROVED",
                                "is_approved": True,
                                "message": "Identitas staf terverifikasi valid.",
                            })
                            self.assertTrue(c_adm.get("/api/auth/me").json()["user"]["is_kyc_verified"])
                            self.assertEqual(c_adm.get("/admin", follow_redirects=False).status_code, 200)
                            self.assertEqual(c_adm.get("/api/admin/metrics").status_code, 200)
                            relogin_adm = c_adm.post(
                                "/api/auth/login",
                                json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                            )
                            self.assertEqual(relogin_adm.json()["redirect_url"], "/admin")

                            # 3. Daylight UI & RBAC gating checks on templates
                            admin_html = c_adm.get("/admin").text
                            for dark_marker in ("#141716", "#0B1120", "#0F172A"):
                                self.assertNotIn(dark_marker, admin_html)
                            self.assertIn('id="copilot-auto-exec-wrap"', admin_html)
                            self.assertIn("perms.includes('rag:query')", admin_html)
                            self.assertIn("perms.includes('records:review')", admin_html)

    def test_same_ktp_allowed_for_admin_and_one_user_but_blocked_for_two_users(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "admin_plus_user_same_ktp.db")
            with patch.object(ekyc_database, "SQLITE_PATH", tmp_db):
                with patch.object(ekyc_database, "is_mysql_available", return_value=False):
                    with patch.object(ekyc_database, "get_mysql_connection", side_effect=RuntimeError("Force SQLite")):
                        ekyc_database.init_db()
                        env_cfg = {
                            "AUTH_PROVIDER": "hybrid",
                            "REQUIRE_STAFF_KYC": "true",
                        }
                        with patch.dict(os.environ, env_cfg, clear=False):
                            ktp_payload = {
                                "status": "SUCCESS",
                                "message": "OK",
                                "auto_crop": {"is_deskewed": False, "deskewed_ktp_thumb": None},
                                "data_ekstraksi": {
                                    "nik": "3171014101920001",
                                    "nik_masked": "317101******0001",
                                    "nama": "SARI KUSUMA",
                                    "tanggal_lahir": "1992-01-01",
                                    "alamat": "JL THAMRIN",
                                    "kabupaten_kota": "KOTA JAKARTA PUSAT",
                                },
                                "validasi_anti_fraud": {
                                    "decision_tier": "AUTO_APPROVED",
                                    "hard_failures": [],
                                    "review_reasons": [],
                                    "is_nik_valid": True,
                                    "is_overall_valid": True,
                                    "is_region_consistent": True,
                                    "wilayah_dukcapil": "Kota Jakarta Pusat, DKI Jakarta",
                                    "quality_gate": {"verdict": "PASS", "quality_score": 99.0},
                                    "ela_forensik": {"is_tampered": False, "integrity_score": 98.0},
                                },
                                "biometrik_wajah": {
                                    "is_match": True,
                                    "similarity_score": 95.5,
                                    "l2_distance": 0.34,
                                    "liveness": {"is_live": True, "liveness_score": 96.0, "moire_detected": False},
                                },
                                "telemetry": {"hardware": {"device": "cpu"}, "stage_latency_ms": {"total_pipeline_ms": 70.0}},
                            }

                            # 1. Admin verifies first with KTP 3171014101920001 -> APPROVED & unlocks /admin
                            c_adm = TestClient(ekyc_main.app)
                            self.assertEqual(
                                c_adm.post(
                                    "/api/auth/login",
                                    json={"username": ekyc_main.ADMIN_USERNAME, "password": ekyc_main.ADMIN_PASSWORD},
                                ).status_code,
                                200,
                            )
                            with patch.object(ekyc_main, "process_ktp", return_value=ktp_payload):
                                with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                                    adm_ver = c_adm.post(
                                        "/api/verify",
                                        files={"file": ("ktp_admin.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                    )
                            self.assertEqual(adm_ver.status_code, 200, adm_ver.text)
                            adm_req = adm_ver.json()["request_id"]
                            self.assertEqual(ekyc_database.get_record_by_request_id(adm_req)["owner_role"], "system_admin")
                            self.assertEqual(c_adm.get("/admin", follow_redirects=False).status_code, 200)

                            # 2. 1 Customer user can STILL register & verify with the SAME KTP
                            c_u1 = TestClient(ekyc_main.app)
                            reg_u1 = c_u1.post(
                                "/api/auth/register",
                                json={
                                    "username": "user_satu",
                                    "password": "user-satu-pass-123",
                                    "full_name": "Sari Kusuma",
                                    "nik": "3171014101920001",
                                },
                            )
                            self.assertEqual(reg_u1.status_code, 200, reg_u1.text)
                            # Customer dashboard must NOT inherit admin's staff pass
                            dash_u1_before = c_u1.get("/api/customer/dashboard").json()["dashboard"]
                            self.assertFalse(dash_u1_before["is_kyc_verified"])
                            self.assertEqual(dash_u1_before["stage"], 1)

                            with patch.object(ekyc_main, "process_ktp", return_value=ktp_payload):
                                with patch.object(ekyc_main, "dispatch_core_banking_webhook", return_value={"success": True}):
                                    ver_u1 = c_u1.post(
                                        "/api/verify",
                                        files={"file": ("ktp_u1.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                    )
                            self.assertEqual(ver_u1.status_code, 200, ver_u1.text)
                            u1_req = ver_u1.json()["request_id"]
                            self.assertEqual(ekyc_database.get_record_by_request_id(u1_req)["owner_role"], "applicant")
                            self.assertTrue(c_u1.get("/api/customer/dashboard").json()["dashboard"]["is_kyc_verified"])

                            # 3. A SECOND customer user using the SAME KTP MUST be rejected (both register & legacy submit)
                            c_u2 = TestClient(ekyc_main.app)
                            reg_u2_dup = c_u2.post(
                                "/api/auth/register",
                                json={
                                    "username": "user_dua",
                                    "password": "user-dua-pass-123",
                                    "full_name": "Sari Kloning",
                                    "nik": "3171014101920001",
                                },
                            )
                            self.assertEqual(reg_u2_dup.status_code, 400)

                            ekyc_database.create_applicant_user("legacy_u2", "legacy-pass-123", full_name="Legacy Two", nik=None)
                            self.assertEqual(
                                c_u2.post("/api/auth/login", json={"username": "legacy_u2", "password": "legacy-pass-123"}).status_code,
                                200,
                            )
                            with patch.object(ekyc_main, "process_ktp", return_value=ktp_payload):
                                ver_u2_blocked = c_u2.post(
                                    "/api/verify",
                                    files={"file": ("ktp_u2.jpg", io.BytesIO(b"fake-ktp"), "image/jpeg")},
                                )
                            self.assertEqual(ver_u2_blocked.status_code, 409)
                            self.assertEqual(ver_u2_blocked.json()["code"], "ALREADY_APPROVED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
