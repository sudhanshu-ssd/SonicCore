"""
test_soniccore_mcp_server.py — Unit Tests for Hardened SonicCore MCP Server and Tool Registry.

Tests:
  1. SafeCalculator AST evaluation & resource bounds (operations, length, complexity, depth, power limits).
  2. SSRF Protection on fetch_page (rejects loopback, private, link-local, non-standard ports, invalid schemes).
  3. ArtifactStore containment (strips traversal ../, enforces storage root, rejects arbitrary host files).
  4. No fabricated research data (offline mode returns empty/mock fixtures, never pretend articles).
  5. Excel formula-injection escaping.
  6. EmailProvider explicit status (MOCK_SENT) and server-side approval enforcement.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from artifactStore import ArtifactSecurityError, ArtifactStore
import httpx
import openpyxl
from soniccore_mcp_server import (
    MAX_EXPRESSION_LENGTH,
    MAX_POWER_EXPONENT,
    BrevoEmailProvider,
    FallbackEmailProvider,
    MAX_EMAIL_ATTACHMENT_BYTES,
    MockEmailProvider,
    ResendEmailProvider,
    SSRFBlockedError,
    SafeCalculator,
    SonicCoreToolRegistry,
    sanitize_excel_cell,
    validate_url_safety,
)


class TestSafeCalculator(unittest.TestCase):
    """Verifies that SafeCalculator evaluates math correctly and enforces resource bounds."""

    def setUp(self) -> None:
        self.calc = SafeCalculator()

    def test_basic_arithmetic(self) -> None:
        self.assertEqual(self.calc.evaluate("2 + 3"), 5)
        self.assertEqual(self.calc.evaluate("10 - 4"), 6)
        self.assertEqual(self.calc.evaluate("6 * 7"), 42)
        self.assertEqual(self.calc.evaluate("15 / 3"), 5.0)
        self.assertEqual(self.calc.evaluate("17 // 5"), 3)
        self.assertEqual(self.calc.evaluate("17 % 5"), 2)
        self.assertEqual(self.calc.evaluate("2 ** 8"), 256)
        self.assertEqual(self.calc.evaluate("-5 + 10"), 5)
        self.assertEqual(self.calc.evaluate("+42"), 42)

    def test_precedence_and_grouping(self) -> None:
        self.assertEqual(self.calc.evaluate("2 + 3 * 4"), 14)
        self.assertEqual(self.calc.evaluate("(2 + 3) * 4"), 20)
        self.assertEqual(self.calc.evaluate("100 / (2 + 3)"), 20.0)

    def test_allowed_math_functions(self) -> None:
        self.assertEqual(self.calc.evaluate("abs(-42)"), 42)
        self.assertEqual(self.calc.evaluate("round(3.14159, 2)"), 3.14)
        self.assertEqual(self.calc.evaluate("sqrt(64)"), 8.0)
        self.assertEqual(self.calc.evaluate("min(10, 20, 5)"), 5)
        self.assertEqual(self.calc.evaluate("max(10, 20, 5)"), 20)
        self.assertEqual(self.calc.evaluate("floor(4.9)"), 4)
        self.assertEqual(self.calc.evaluate("ceil(4.1)"), 5)
        self.assertEqual(self.calc.evaluate("pow(2, 5)"), 32)

    def test_division_by_zero(self) -> None:
        with self.assertRaises(ZeroDivisionError):
            self.calc.evaluate("10 / 0")
        with self.assertRaises(ZeroDivisionError):
            self.calc.evaluate("10 // 0")
        with self.assertRaises(ZeroDivisionError):
            self.calc.evaluate("10 % 0")

    def test_empty_or_whitespace_expression_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.calc.evaluate("")
        with self.assertRaises(ValueError):
            self.calc.evaluate("   ")

    def test_security_fences_disallow_arbitrary_code(self) -> None:
        with self.assertRaises(Exception):
            self.calc.evaluate("__import__('os').system('ls')")
        with self.assertRaises(Exception):
            self.calc.evaluate("globals()")
        with self.assertRaises(ValueError):
            self.calc.evaluate("'hello' + ' world'")
        with self.assertRaises(ValueError):
            self.calc.evaluate("open('secret.txt')")

    def test_expression_length_limit(self) -> None:
        long_expr = "1 + " * 100 + "1"  # > 250 chars
        with self.assertRaises(ValueError) as ctx:
            self.calc.evaluate(long_expr)
        self.assertIn("exceeds maximum length limit", str(ctx.exception))

    def test_power_exponent_safety_bound(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.calc.evaluate(f"2 ** {MAX_POWER_EXPONENT + 1}")
        self.assertIn("exceeds safety limit", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            self.calc.evaluate(f"pow(2, {MAX_POWER_EXPONENT + 1})")
        self.assertIn("exceeds safety limit", str(ctx.exception))


class TestSSRFValidator(unittest.TestCase):
    """Verifies that SSRF validator rejects private, loopback, link-local, and bad ports."""

    def test_reject_loopback_ips(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://127.0.0.1/admin")
        self.assertIn("SSRF blocked", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://localhost/admin")
        self.assertIn("SSRF blocked", str(ctx.exception))

    def test_reject_cloud_metadata(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://169.254.169.254/latest/meta-data/")
        self.assertIn("SSRF blocked", str(ctx.exception))

    def test_reject_private_subnets(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://10.0.0.1/dashboard")
        self.assertIn("SSRF blocked", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://192.168.1.1/router")
        self.assertIn("SSRF blocked", str(ctx.exception))

    def test_reject_non_standard_ports(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://example.com:22/ssh")
        self.assertIn("Port 22 is not permitted", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("http://example.com:8080/api")
        self.assertIn("Port 8080 is not permitted", str(ctx.exception))

    def test_reject_forbidden_schemes(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("ftp://example.com/files")
        self.assertIn("Only http and https are permitted", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_url_safety("file:///etc/passwd")
        self.assertIn("Only http and https are permitted", str(ctx.exception))


def run_coro(coro):
    """Drives a pure coroutine to completion synchronously without an OS event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestSonicCoreToolRegistry(unittest.TestCase):
    """Verifies all 7 tools in SonicCoreToolRegistry under strict security settings."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()
        self.registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=True,
            require_approval=True,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_web_search_does_not_fabricate_offline_articles(self) -> None:
        result = run_coro(self.registry.web_search("Acme Robotics", max_results=3))
        self.assertEqual(result["query"], "Acme Robotics")
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["results"], [])
        self.assertEqual(result["status"], "OFFLINE_NO_RESULTS")

    def test_web_search_with_mock_fixtures(self) -> None:
        self.registry.set_mock_search_results("acme robotics", [
            {"title": "Acme Robotics Profile", "url": "https://acme.com", "snippet": "Leading AI robots."}
        ])
        result = run_coro(self.registry.web_search("Acme Robotics"))
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["source"], "mock_fixture")
        self.assertEqual(result["results"][0]["title"], "Acme Robotics Profile")

    def test_fetch_page_ssrf_protection(self) -> None:
        for blocked_url in (
            "http://127.0.0.1:80/admin",
            "http://169.254.169.254/secret",
            "http://10.0.0.1/internal",
            "http://192.168.1.1/router",
            "http://[::1]/loopback",
        ):
            with self.assertRaises(ValueError, msg=f"Expected SSRF rejection for {blocked_url}"):
                run_coro(self.registry.fetch_page(blocked_url))

    def test_fetch_page_offline_does_not_fabricate_content(self) -> None:
        result = run_coro(self.registry.fetch_page("https://example.com/research"))
        self.assertEqual(result["url"], "https://example.com/research")
        self.assertEqual(result["content"], "")
        self.assertEqual(result["length_chars"], 0)
        self.assertEqual(result["status"], "OFFLINE_UNFETCHED")

    def test_create_docx_with_path_traversal_defense(self) -> None:
        res = run_coro(self.registry.create_docx(
            filename="../../escaped_report.docx",
            title="SonicCore Architecture Review",
            content="Summary content",
        ))
        self.assertEqual(res["status"], "CREATED")
        self.assertTrue(res["artifact_id"].startswith("art_"))
        # Verify file is strictly inside test_dir, not outside!
        art = self.registry.artifact_store.get_artifact(res["artifact_id"])
        self.assertIsNotNone(art)
        self.assertTrue(art.file_path.exists())
        self.assertTrue(art.file_path.is_relative_to(Path(self.test_dir).resolve()))

    def test_create_xlsx_formula_injection_defense(self) -> None:
        headers = ["Formula", "SafeVal"]
        rows = [
            ["=SUM(A1:A10)", 100],
            ["+CMD|' /C calc'!A0", "safe text"],
            ["-10 * 5", 42],
            ["@eval", "safe"],
        ]
        res = run_coro(self.registry.create_xlsx(
            filename="financials.xlsx",
            sheet_name="TestSheet",
            headers=headers,
            rows=rows,
        ))
        self.assertEqual(res["status"], "CREATED")
        art = self.registry.artifact_store.get_artifact(res["artifact_id"])
        self.assertIsNotNone(art)

        # Inspect workbook directly to verify formula characters were escaped with leading '
        wb = openpyxl.load_workbook(str(art.file_path))
        ws = wb.active
        # Header is row 1, data starts row 2
        val_cell1 = ws.cell(row=2, column=1).value
        self.assertTrue(val_cell1.startswith("'="))
        val_cell2 = ws.cell(row=3, column=1).value
        self.assertTrue(val_cell2.startswith("'+"))

    def test_create_xlsx_heterogeneous_dict_keys(self) -> None:
        res = run_coro(self.registry.create_xlsx(
            filename="hetero.xlsx",
            data=[
                {"Metric": "Revenue", "Q1": 10},
                {"Metric": "Margin", "Q2": 0.45},
            ],
        ))
        self.assertEqual(res["status"], "CREATED")
        self.assertEqual(res["rows_count"], 2)

    def test_email_create_draft_rejects_arbitrary_local_paths(self) -> None:
        with self.assertRaises(ArtifactSecurityError) as ctx:
            run_coro(self.registry.email_create_draft(
                recipient="cto@example.com",
                subject="Test",
                body="Body",
                attachment_ref="/etc/passwd",
            ))
        self.assertIn("Arbitrary host filesystem paths cannot be attached", str(ctx.exception))

    def test_email_create_draft_resolves_valid_artifact_id(self) -> None:
        # Create docx first
        doc_res = run_coro(self.registry.create_docx(
            filename="report.docx",
            title="Q4 Report",
            content="Report content",
        ))
        art_id = doc_res["artifact_id"]

        draft = run_coro(self.registry.email_create_draft(
            recipient="cto@example.com",
            subject="Q4 Report",
            body="Here is report.",
            attachment_ref=art_id,
        ))
        self.assertEqual(draft["status"], "DRAFT")
        self.assertEqual(draft["attachment_ref"], art_id)

    def test_email_send_requires_approval_coordinates_on_server(self) -> None:
        # Calling email_send without approval_id and approval_hash raises PermissionError
        with self.assertRaises(PermissionError) as ctx:
            run_coro(self.registry.email_send(
                recipient="cto@example.com",
                subject="Report",
                body="Text",
            ))
        self.assertIn("requires explicit human approval coordinates", str(ctx.exception))

    def test_email_send_dispatches_with_mock_status(self) -> None:
        # Calling email_send with approval coordinates succeeds and returns MOCK_SENT
        res = run_coro(self.registry.email_send(
            recipient="partner@venture.com",
            subject="Series A Pitch",
            body="Attached.",
            approval_id="app_valid_123",
            approval_hash="hash_valid_abc",
        ))
        self.assertTrue(res["sent"])
        self.assertEqual(res["status"], "MOCK_SENT")  # Never falsely claims DELIVERED
        self.assertTrue(res["message_id"].startswith("mock_"))

    def test_calculator_tool_structured_output(self) -> None:
        res = run_coro(self.registry.calculator("125 * 8 + 45"))
        self.assertEqual(res["expression"], "125 * 8 + 45")
        self.assertEqual(res["result"], 1045)
        self.assertEqual(res["type"], "int")


class TestWebSearchAndFetchFallbacks(unittest.TestCase):
    """Offline deterministic tests for multi-provider search & fetch_page HTTP/WAF fallbacks."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @staticmethod
    def _public_dns(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    def test_web_search_uses_tavily_primary_and_falls_back_through_backups(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            calls.append(host)
            if host == "api.tavily.com":
                return httpx.Response(429, json={"error": "rate_limit"})
            if host == "google.serper.dev":
                return httpx.Response(503, text="unavailable")
            if host == "api.search.brave.com":
                return httpx.Response(
                    200,
                    json={
                        "web": {
                            "results": [
                                {
                                    "title": "Acme Corp Official",
                                    "url": "https://acme.example.com/about",
                                    "description": "Enterprise voice infrastructure.",
                                }
                            ]
                        }
                    },
                )
            return httpx.Response(500)

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="tvly-test",
            serper_api_key="serper-test",
            brave_api_key="brave-test",
            http_transport=httpx.MockTransport(handler),
        )
        res = run_coro(registry.web_search("Acme Corp"))
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "brave")
        self.assertEqual(res["attempted_sources"], ["tavily", "serper", "brave"])
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["results"][0]["url"], "https://acme.example.com/about")
        self.assertEqual(calls, ["api.tavily.com", "google.serper.dev", "api.search.brave.com"])

    def test_web_search_ddg_unwraps_redirect_url(self) -> None:
        ddg_html = """
        <html><body>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Facme.ai%2Fdocs&amp;rut=abc">Acme Docs</a>
            <a class="result__snippet">Official technical documentation.</a>
          </div>
        </body></html>
        """

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "html.duckduckgo.com":
                return httpx.Response(200, text=ddg_html)
            return httpx.Response(404)

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="",
            serper_api_key="",
            brave_api_key="",
            http_transport=httpx.MockTransport(handler),
        )
        res = run_coro(registry.web_search("Acme Docs"))
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "duckduckgo")
        self.assertEqual(res["results"][0]["url"], "https://acme.ai/docs")
        self.assertEqual(res["results"][0]["title"], "Acme Docs")

    def test_web_search_ddg_202_bot_check_falls_back_to_wikipedia(self) -> None:
        wiki_json = {
            "query": {
                "search": [
                    {
                        "title": "Voice over IP",
                        "snippet": "<span class=\"searchmatch\">Voice</span> over IP enables real-time audio.",
                    }
                ]
            }
        }

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "html.duckduckgo.com":
                return httpx.Response(202, text="Please complete bot challenge")
            if request.url.host == "en.wikipedia.org":
                return httpx.Response(200, json=wiki_json)
            return httpx.Response(500)

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="",
            serper_api_key="",
            brave_api_key="",
            http_transport=httpx.MockTransport(handler),
        )
        res = run_coro(registry.web_search("Voice over IP"))
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "wikipedia")
        self.assertEqual(res["attempted_sources"], ["duckduckgo", "wikipedia"])
        self.assertEqual(res["results"][0]["url"], "https://en.wikipedia.org/wiki/Voice_over_IP")
        self.assertIn("Voice over IP enables real-time audio.", res["results"][0]["snippet"])

    def test_fetch_page_rejects_403_cloudflare_and_falls_back_to_tavily_extract(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "protected.example.com":
                return httpx.Response(
                    403,
                    headers={"content-type": "text/html"},
                    text="<html><body><h1>403 Forbidden</h1><p>Cloudflare blocked you</p></body></html>",
                )
            if request.url.host == "api.tavily.com":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://protected.example.com/company",
                                "raw_content": "Acme builds enterprise AI infrastructure in San Francisco.",
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="tvly-test",
            http_transport=httpx.MockTransport(handler),
            dns_resolver=self._public_dns,
        )
        res = run_coro(registry.fetch_page("https://protected.example.com/company"))
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "tavily_extract")
        self.assertIn("Acme builds enterprise AI infrastructure", res["content"])

    def test_fetch_page_js_spa_shell_falls_back_to_jina_reader(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "spa.example.com":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text="<html><body><div id='root'></div><script src='/bundle.js'></script></body></html>",
                )
            if request.url.host == "r.jina.ai":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/plain"},
                    text="Title: SPA Company\n\nRendered company overview from Jina Reader.",
                )
            return httpx.Response(404)

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="",
            enable_jina_fallback=True,
            http_transport=httpx.MockTransport(handler),
            dns_resolver=self._public_dns,
        )
        res = run_coro(registry.fetch_page("https://spa.example.com/"))
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["source"], "jina_reader")
        self.assertEqual(res["title"], "SPA Company")
        self.assertIn("Rendered company overview", res["content"])

    def test_fetch_page_404_returns_explicit_error_when_backups_unavailable(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, headers={"content-type": "text/html"}, text="<html><body>Not Found</body></html>")

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="",
            enable_jina_fallback=False,
            http_transport=httpx.MockTransport(handler),
            dns_resolver=self._public_dns,
        )
        res = run_coro(registry.fetch_page("https://missing.example.com/nope"))
        self.assertEqual(res["status"], "ERROR")
        self.assertEqual(res["status_code"], 404)
        self.assertEqual(res["content"], "")
        self.assertIn("HTTP 404", res["error"])

    def test_fetch_page_excessive_redirects_fails_explicitly(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://loop.example.com/next"})

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="",
            enable_jina_fallback=False,
            http_transport=httpx.MockTransport(handler),
            dns_resolver=self._public_dns,
        )
        res = run_coro(registry.fetch_page("https://loop.example.com/start"))
        self.assertEqual(res["status"], "ERROR")
        self.assertIn("Exceeded maximum redirects", res["error"])

    def test_fetch_page_redirect_ssrf_fails_closed_without_backup_fallback(self) -> None:
        backup_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal backup_called
            if request.url.host == "redirector.example.com":
                return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
            backup_called = True
            return httpx.Response(200, text="should never execute")

        registry = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            tavily_api_key="tvly-test",
            enable_jina_fallback=True,
            http_transport=httpx.MockTransport(handler),
            dns_resolver=self._public_dns,
        )
        with self.assertRaises(SSRFBlockedError):
            run_coro(registry.fetch_page("https://redirector.example.com/trap"))
        self.assertFalse(backup_called)


class TestEmailProvidersAndGuardrails(unittest.TestCase):
    """Tests Resend (primary) + Brevo (backup) email providers, idempotency, attachments, and safety limits."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_resend_primary_sends_attachment_and_idempotency_key(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"id": "re_msg_12345"})

        reg = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            resend_api_key="re_test_key",
            brevo_api_key="",
            email_from="SonicCore Assistant <reports@soniccore.dev>",
            http_transport=httpx.MockTransport(handler),
        )
        doc_res = run_coro(reg.create_docx(filename="cto_brief.docx", title="Brief", content="Executive brief."))
        res = run_coro(
            reg.email_send(
                recipient="cto@company.com",
                subject="Company Brief",
                body="Please find attached.",
                attachment_ref=doc_res["artifact_id"],
                approval_id="app_1",
                approval_hash="hash_1",
                idempotency_key="exec:app_1",
            )
        )
        self.assertEqual(res["status"], "ACCEPTED_BY_PROVIDER")
        self.assertEqual(res["provider"], "resend")
        self.assertEqual(res["provider_message_id"], "re_msg_12345")
        self.assertEqual(captured["url"], "https://api.resend.com/emails")
        headers = captured["headers"]
        assert isinstance(headers, dict)
        self.assertEqual(headers["authorization"], "Bearer re_test_key")
        self.assertEqual(headers["idempotency-key"], "exec:app_1")
        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["from"], "SonicCore Assistant <reports@soniccore.dev>")
        self.assertEqual(body["to"], ["cto@company.com"])
        self.assertEqual(len(body["attachments"]), 1)
        decoded_att = base64.b64decode(body["attachments"][0]["content"])
        self.assertGreater(len(decoded_att), 100)

    def test_resend_rejection_falls_back_to_brevo_backup(self) -> None:
        calls: list[str] = []
        brevo_payload: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            if request.url.host == "api.resend.com":
                return httpx.Response(429, json={"message": "quota exceeded"})
            if request.url.host == "api.brevo.com":
                brevo_payload.update(json.loads(request.content.decode("utf-8")))
                return httpx.Response(201, json={"messageId": "<brevo_999@soniccore.dev>"})
            return httpx.Response(500)

        reg = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            resend_api_key="re_test_key",
            brevo_api_key="xkeysib_test_key",
            email_from="SonicCore Reports <reports@soniccore.dev>",
            http_transport=httpx.MockTransport(handler),
        )
        doc_res = run_coro(reg.create_docx(filename="report.docx", title="Report", content="Data"))
        res = run_coro(
            reg.email_send(
                recipient="cto@company.com",
                subject="Q4 Insights",
                body="Attached report.",
                attachment_ref=doc_res["artifact_id"],
                approval_id="app_2",
                approval_hash="hash_2",
                idempotency_key="exec:app_2",
            )
        )
        self.assertEqual(calls, ["api.resend.com", "api.brevo.com"])
        self.assertEqual(res["provider"], "brevo")
        self.assertEqual(res["status"], "ACCEPTED_BY_PROVIDER")
        self.assertEqual(res["provider_message_id"], "<brevo_999@soniccore.dev>")
        self.assertEqual(brevo_payload["sender"], {"name": "SonicCore Reports", "email": "reports@soniccore.dev"})
        self.assertEqual(len(brevo_payload["attachment"]), 1)

    def test_fallback_email_provider_never_retries_after_read_timeout(self) -> None:
        """Indeterminate ReadTimeout MUST NOT fall back to Brevo (prevents double-emailing)."""
        brevo_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal brevo_called
            if request.url.host == "api.resend.com":
                raise httpx.ReadTimeout("Timed out reading Resend response after sending body")
            brevo_called = True
            return httpx.Response(201, json={"messageId": "<duplicate>"})

        transport = httpx.MockTransport(handler)
        chain = FallbackEmailProvider([
            ResendEmailProvider("re_key", "reports@soniccore.dev", http_transport=transport),
            BrevoEmailProvider("brevo_key", "reports@soniccore.dev", http_transport=transport),
        ])
        with self.assertRaises(httpx.ReadTimeout):
            run_coro(chain.send(recipient="cto@company.com", subject="Hi", body="Body"))
        self.assertFalse(brevo_called)

    def test_offline_mode_always_uses_mock_provider_even_when_keys_provided(self) -> None:
        reg = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=True,
            resend_api_key="re_key",
            brevo_api_key="brevo_key",
            email_from="SonicCore <reports@soniccore.dev>",
        )
        self.assertIsInstance(reg.email_provider, MockEmailProvider)
        res = run_coro(
            reg.email_send(
                recipient="cto@company.com",
                subject="Offline Test",
                body="Safe mock",
                approval_id="app_3",
                approval_hash="hash_3",
            )
        )
        self.assertEqual(res["status"], "MOCK_SENT")

    def test_runtime_anti_spam_email_cap_blocks_excess_sends(self) -> None:
        reg = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=True,
            max_emails_per_runtime=2,
        )
        for idx in range(2):
            run_coro(
                reg.email_send(
                    recipient="cto@company.com",
                    subject=f"Email {idx}",
                    body="Body",
                    approval_id=f"app_{idx}",
                    approval_hash=f"hash_{idx}",
                )
            )
        with self.assertRaises(PermissionError) as ctx:
            run_coro(
                reg.email_send(
                    recipient="cto@company.com",
                    subject="Spam Email 3",
                    body="Body",
                    approval_id="app_3",
                    approval_hash="hash_3",
                )
            )
        self.assertIn("rate limit", str(ctx.exception).lower())

    def test_web_search_accepts_llm_limit_aliases_top_k_and_count(self) -> None:
        reg = SonicCoreToolRegistry(artifact_dir=self.test_dir, offline_mode=True)
        reg.set_mock_search_results(
            "Tokyo",
            [
                {"title": "Tokyo 1", "url": "https://example.com/1", "snippet": "First"},
                {"title": "Tokyo 2", "url": "https://example.com/2", "snippet": "Second"},
                {"title": "Tokyo 3", "url": "https://example.com/3", "snippet": "Third"},
            ],
        )
        res_top_k = run_coro(reg.web_search("Tokyo", top_k=1))
        self.assertEqual(res_top_k["count"], 1)
        res_count = run_coro(reg.web_search("Tokyo", count=2))
        self.assertEqual(res_count["count"], 2)


if __name__ == "__main__":
    unittest.main()
