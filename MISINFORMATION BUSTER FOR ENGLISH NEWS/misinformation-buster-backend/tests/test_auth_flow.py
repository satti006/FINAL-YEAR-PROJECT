import atexit
import json
import os
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType
from urllib.error import HTTPError
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
_test_directory = tempfile.TemporaryDirectory()
atexit.register(_test_directory.cleanup)
os.environ["DATABASE_PATH"] = str(Path(_test_directory.name) / "users.sqlite3")
os.environ["APP_ENV"] = "development"
os.environ["JWT_SECRET"] = "test-only-secret-value-long-enough-for-tests"

transformers_stub = ModuleType("transformers")
transformers_stub.pipeline = lambda *_args, **_kwargs: (
    lambda _text: [{"label": "Legit", "score": 0.91}]
)
with patch.dict(sys.modules, {"transformers": transformers_stub}):
    import main as backend


class AuthFlowTests(unittest.TestCase):
    def setUp(self):
        with closing(backend.get_connection()) as connection:
            connection.execute("DELETE FROM analysis_history")
            connection.execute("DELETE FROM password_reset_codes")
            connection.execute("DELETE FROM users")
            connection.commit()
        self.client = TestClient(backend.app)
        self.sent_codes = []

    def tearDown(self):
        self.client.close()

    def test_api_services_use_the_versioned_prefix(self):
        routes = {route.path for route in backend.app.routes}
        self.assertTrue(
            {
                "/api/v1/analyze",
                "/api/v1/chat",
                "/api/v1/analytics",
                "/api/v1/report/pdf",
                "/api/v1/health",
                "/api/v1/auth/login",
                "/api/v1/auth/forgot-password",
                "/api/v1/auth/reset-password",
            }.issubset(routes)
        )
        self.assertNotIn("/analyze-text", routes)
        self.assertNotIn("/analyze-url", routes)
        self.assertNotIn("/analytics", routes)

    def test_register_verify_login_and_protect_analysis(self):
        email_sender = patch.object(
            backend,
            "send_verification_code",
            side_effect=lambda email, code: self.sent_codes.append((email, code)),
        )
        email_sender.start()
        self.addCleanup(email_sender.stop)

        text = "A sufficiently long article for the analyzer to classify as legitimate."
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)

        unauthorized = self.client.post("/api/v1/analyze", json={"text": text})
        self.assertEqual(unauthorized.status_code, 401)

        registered = self.client.post(
            "/api/v1/auth/register",
            json={
                "email": "Reader@example.com",
                "password": "correct-horse-battery-staple",
                "mobile": "+15551234567",
            },
        )
        self.assertEqual(registered.status_code, 200)
        self.assertEqual(self.sent_codes[0][0], "reader@example.com")
        duplicate_registration = self.client.post(
            "/api/v1/auth/register",
            json={
                "email": "reader@example.com",
                "password": "correct-horse-battery-staple",
                "mobile": "+15551234567",
            },
        )
        self.assertEqual(duplicate_registration.status_code, 409)
        self.assertEqual(duplicate_registration.json()["detail"]["code"], "email_not_verified")
        with closing(backend.get_connection()) as connection:
            stored_user = connection.execute(
                "SELECT password_hash, is_verified FROM users WHERE email = ?",
                ("reader@example.com",),
            ).fetchone()
        self.assertNotEqual(stored_user["password_hash"], "correct-horse-battery-staple")
        self.assertEqual(stored_user["is_verified"], 0)

        wrong_code = self.client.post(
            "/api/v1/auth/verify",
            json={"email": "reader@example.com", "code": "000000"},
        )
        self.assertEqual(wrong_code.status_code, 400)
        with closing(backend.get_connection()) as connection:
            attempts = connection.execute(
                "SELECT verification_attempts FROM users WHERE email = ?",
                ("reader@example.com",),
            ).fetchone()["verification_attempts"]
        self.assertEqual(attempts, 1)

        verified = self.client.post(
            "/api/v1/auth/verify",
            json={"email": "reader@example.com", "code": self.sent_codes[0][1]},
        )
        self.assertEqual(verified.status_code, 200)
        self.assertEqual(verified.json()["user"]["mobile"], "+15551234567")
        access_token = verified.json()["access_token"]
        headers = {"Authorization": f"Bearer {access_token}"}

        current_user = self.client.get("/api/v1/auth/me", headers=headers)
        self.assertEqual(current_user.json()["email"], "reader@example.com")
        analysis = self.client.post(
            "/api/v1/analyze",
            headers=headers,
            json={"text": text, "language": "ur"},
        )
        self.assertEqual(analysis.status_code, 200)
        self.assertEqual(analysis.json()["verdict"], "REAL")
        self.assertEqual(analysis.json()["language"], "ur")
        self.assertEqual(analysis.json()["score"], 91.0)
        self.assertEqual(analysis.json()["risk_level"], "low")
        self.assertIn("flagged_sentences", analysis.json())
        dashboard = self.client.get("/api/v1/analytics", headers=headers)
        self.assertEqual(dashboard.status_code, 200)
        self.assertEqual(dashboard.json()["total_scanned"], 1)
        self.assertEqual(dashboard.json()["recent_history"][0]["verdict"], "REAL")
        report = self.client.post(
            "/api/v1/report/pdf",
            headers=headers,
            json={"analysis_id": analysis.json()["analysis_id"]},
        )
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.headers["content-type"], "application/pdf")
        self.assertTrue(report.content.startswith(b"%PDF"))

        login = self.client.post(
            "/api/v1/auth/login",
            json={"email": "reader@example.com", "password": "correct-horse-battery-staple"},
        )
        self.assertEqual(login.status_code, 200)
        self.assertEqual(login.json()["user"]["email"], "reader@example.com")

    def test_chat_requires_auth_and_uses_the_supplied_analysis_context(self):
        payload = {
            "messages": [{"role": "user", "content": "What does this score mean?"}],
            "language": "en",
            "current_analysis": {
                "verdict": "REAL",
                "confidence": 91,
                "score": 91,
                "risk_level": "low",
                "language": "en",
                "title": "Example article",
                "excerpt": "A short article excerpt.",
                "source_domain": "example.com",
                "flagged_sentences": [],
            },
        }
        unauthorized = self.client.post("/api/v1/chat", json=payload)
        self.assertEqual(unauthorized.status_code, 401)

        with closing(backend.get_connection()) as connection:
            connection.execute(
                """
                INSERT INTO users (email, password_hash, is_verified, created_at)
                VALUES (?, ?, 1, ?)
                """,
                ("reader@example.com", "unused-test-hash", 0),
            )
            connection.commit()
        headers = {
            "Authorization": f"Bearer {backend.create_access_token('reader@example.com')}"
        }

        with patch.object(
            backend, "complete_openai_chat", return_value="The signal is not proof."
        ) as completion:
            response = self.client.post("/api/v1/chat", headers=headers, json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"reply": "The signal is not proof."})
        self.assertEqual(completion.call_args.args[0][0].content, "What does this score mean?")
        self.assertEqual(completion.call_args.args[1].verdict, "REAL")

    def test_chat_reports_missing_openai_configuration(self):
        message = backend.ChatMessage(role="user", content="Hello")
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaises(backend.HTTPException) as error:
                backend.complete_openai_chat([message], None, "en")

        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("OPENAI_API_KEY", error.exception.detail)

    def test_backend_dotenv_loads_model_setting(self):
        with patch.dict(os.environ, {}, clear=True):
            backend.load_dotenv(BACKEND_DIR / ".env", override=True)
            self.assertEqual(os.environ["OPENAI_CHAT_MODEL"], "gpt-4o-mini")

    def test_chat_sends_analysis_context_to_openai(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"choices":[{"message":{"content":"This is a screening signal."}}]}'
        )
        message = backend.ChatMessage(role="user", content="Explain the score.")
        context = backend.ChatAnalysisContext(
            verdict="FAKE",
            confidence=82,
            score=18,
            risk_level="high",
            language="en",
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), patch.object(
            backend, "urlopen", return_value=response
        ) as openai_request:
            reply = backend.complete_openai_chat([message], context, "en")

        self.assertEqual(reply, "This is a screening signal.")
        request = openai_request.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        request_body = json.loads(request.data)
        self.assertEqual(request_body["model"], "gpt-4o-mini")
        self.assertTrue(any("untrusted context" in item["content"] for item in request_body["messages"]))

    def test_chat_reports_actionable_openai_http_errors_without_provider_body(self):
        message = backend.ChatMessage(role="user", content="Hello")
        cases = [
            (401, "provider error", "Check OPENAI_API_KEY"),
            (403, "provider error", "Check that the API key's project"),
            (
                429,
                '{"error":{"code":"insufficient_quota","message":"private provider detail"}}',
                "project quota is exhausted",
            ),
            (
                429,
                '{"error":{"code":"rate_limit_exceeded","message":"private provider detail"}}',
                "rate limit reached",
            ),
            (429, "provider error", "usage quota reached"),
            (400, "provider error", "Check OPENAI_CHAT_MODEL"),
        ]
        for status, provider_body, expected_detail in cases:
            with self.subTest(status=status), patch.dict(
                os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True
            ), patch.object(
                backend,
                "urlopen",
                side_effect=HTTPError(
                    "https://api.openai.com",
                    status,
                    "provider error",
                    None,
                    StringIO(provider_body),
                ),
            ):
                with self.assertRaises(backend.HTTPException) as error:
                    backend.complete_openai_chat([message], None, "en")

            self.assertEqual(error.exception.status_code, 502)
            self.assertIn(expected_detail, error.exception.detail)
            self.assertNotIn("provider error", error.exception.detail)
            self.assertNotIn("private provider detail", error.exception.detail)

    def test_password_reset_code_changes_password_and_is_single_use(self):
        with closing(backend.get_connection()) as connection:
            connection.execute(
                """
                INSERT INTO users (email, password_hash, is_verified, created_at)
                VALUES (?, ?, 1, ?)
                """,
                ("reader@example.com", backend.hash_password("old-password"), 0),
            )
            connection.commit()

        sender = patch.object(
            backend,
            "send_verification_code",
            side_effect=lambda email, code, **_kwargs: self.sent_codes.append((email, code)),
        )
        with sender:
            unknown_account = self.client.post(
                "/api/v1/auth/forgot-password",
                json={"email": "missing@example.com"},
            )
            requested = self.client.post(
                "/api/v1/auth/forgot-password",
                json={"email": "reader@example.com"},
            )
        self.assertEqual(unknown_account.status_code, requested.status_code)
        self.assertEqual(unknown_account.json(), requested.json())
        self.assertEqual(requested.status_code, 200)
        self.assertEqual(self.sent_codes[0][0], "reader@example.com")

        reset = self.client.post(
            "/api/v1/auth/reset-password",
            json={
                "email": "reader@example.com",
                "code": self.sent_codes[0][1],
                "new_password": "new-secure-password",
            },
        )
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(
            self.client.post(
                "/api/v1/auth/reset-password",
                json={
                    "email": "reader@example.com",
                    "code": self.sent_codes[0][1],
                    "new_password": "another-password",
                },
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/auth/login",
                json={"email": "reader@example.com", "password": "old-password"},
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/auth/login",
                json={"email": "reader@example.com", "password": "new-secure-password"},
            ).status_code,
            200,
        )

    def test_password_reset_can_verify_pending_account(self):
        with closing(backend.get_connection()) as connection:
            connection.execute(
                """
                INSERT INTO users (email, password_hash, is_verified, created_at)
                VALUES (?, ?, 0, ?)
                """,
                ("pending@example.com", backend.hash_password("initial-password"), 0),
            )
            connection.commit()

        with patch.object(
            backend,
            "send_verification_code",
            side_effect=lambda email, code, **_kwargs: self.sent_codes.append((email, code)),
        ):
            response = self.client.post(
                "/api/v1/auth/forgot-password",
                json={"email": "pending@example.com"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.sent_codes[0][0], "pending@example.com")

        reset = self.client.post(
            "/api/v1/auth/reset-password",
            json={
                "email": "pending@example.com",
                "code": self.sent_codes[0][1],
                "new_password": "replacement-password",
            },
        )
        self.assertEqual(reset.status_code, 200)
        self.assertTrue(reset.json()["account_verified"])
        login = self.client.post(
            "/api/v1/auth/login",
            json={"email": "pending@example.com", "password": "replacement-password"},
        )
        self.assertEqual(login.status_code, 200)

    def test_login_explains_pending_email_verification(self):
        with closing(backend.get_connection()) as connection:
            connection.execute(
                """
                INSERT INTO users (email, password_hash, is_verified, created_at)
                VALUES (?, ?, 0, ?)
                """,
                ("pending@example.com", backend.hash_password("initial-password"), 0),
            )
            connection.commit()

        response = self.client.post(
            "/api/v1/auth/login",
            json={"email": "pending@example.com", "password": "initial-password"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"]["code"], "email_not_verified")

    def test_verification_email_is_sent_to_registered_address(self):
        smtp_server = MagicMock()
        smtp_server.__enter__.return_value = smtp_server
        smtp_server.__exit__.return_value = False
        smtp_factory = patch.object(backend.smtplib, "SMTP", return_value=smtp_server)
        with patch.dict(
            os.environ,
            {
                "SMTP_HOST": "smtp.example.com",
                "SMTP_PORT": "587",
                "SMTP_USER": "sender@example.com",
                "SMTP_PASSWORD": "test-password",
                "SMTP_FROM": "sender@example.com",
                "SMTP_USE_SSL": "false",
            },
            clear=True,
        ), smtp_factory:
            backend.send_verification_code("reader@example.com", "123456")

        sent_message = smtp_server.send_message.call_args.args[0]
        self.assertEqual(sent_message["To"], "reader@example.com")
        self.assertIn("123456", sent_message.get_content())
        smtp_server.starttls.assert_called_once()
        smtp_server.login.assert_called_once_with("sender@example.com", "test-password")

    def test_missing_smtp_configuration_does_not_print_verification_code(self):
        output = StringIO()
        with patch.dict(os.environ, {"SMTP_HOST": ""}, clear=True), redirect_stdout(output):
            with self.assertRaises(backend.HTTPException) as error:
                backend.send_verification_code("reader@example.com", "123456")

        self.assertEqual(error.exception.status_code, 503)
        self.assertNotIn("123456", output.getvalue())

    def test_failed_email_delivery_clears_verification_cooldown(self):
        with closing(backend.get_connection()) as connection:
            connection.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                ("reader@example.com", "unused-test-hash", 0),
            )
            connection.commit()

        with patch.object(
            backend,
            "send_verification_code",
            side_effect=backend.HTTPException(status_code=503, detail="SMTP unavailable."),
        ):
            with self.assertRaises(backend.HTTPException):
                backend.issue_verification_code("reader@example.com")

        with closing(backend.get_connection()) as connection:
            user = connection.execute(
                """
                SELECT verification_hash, verification_expires_at, verification_sent_at
                FROM users WHERE email = ?
                """,
                ("reader@example.com",),
            ).fetchone()
        self.assertIsNone(user["verification_hash"])
        self.assertIsNone(user["verification_expires_at"])
        self.assertIsNone(user["verification_sent_at"])

    def test_classification_includes_explainability_and_source_domain(self):
        text = "Shocking! Everyone knows this bad story is completely true."
        with patch.object(
            backend,
            "classifier",
            return_value=[{"label": "Fake", "score": 0.82}],
        ):
            result = backend.classify(text, "en")

        self.assertEqual(result["score"], 18.0)
        self.assertEqual(result["risk_level"], "high")
        self.assertEqual(result["sentiment"], "negative")
        self.assertEqual(result["clickbait_index"], 35.0)
        self.assertIn("absolute claim wording", result["flagged_sentences"][0]["reasons"])
        self.assertIsNone(result["domain_trust_score"])
        self.assertEqual(backend.domain_from_url("https://www.example.com/story"), "example.com")

    def test_failed_registration_email_does_not_leave_an_unverified_account(self):
        with patch.object(
            backend,
            "send_verification_code",
            side_effect=backend.HTTPException(status_code=503, detail="SMTP unavailable."),
        ):
            response = self.client.post(
                "/api/v1/auth/register",
                json={
                    "email": "retry@example.com",
                    "password": "correct-horse-battery-staple",
                },
            )

        self.assertEqual(response.status_code, 503)
        with closing(backend.get_connection()) as connection:
            user = connection.execute(
                "SELECT email FROM users WHERE email = ?",
                ("retry@example.com",),
            ).fetchone()
        self.assertIsNone(user)


if __name__ == "__main__":
    unittest.main()
