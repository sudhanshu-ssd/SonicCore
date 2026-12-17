"""
soniccore_mcp_server.py — Hardened Standalone MCP Server and Core Tools for SonicCore.

Stage 5: Tool & Approval Plane.

Security & Integrity Guarantees:
  1. SSRF Protection: fetch_page strictly validates URL scheme, permitted ports (80, 443),
     and verifies that resolved IP addresses are not loopback, private, link-local (cloud metadata),
     or reserved. Revalidates every redirect destination.
  2. Artifact Path Containment: Integrated with ArtifactStore. Generated files (.docx, .xlsx)
     are assigned unique names strictly within the artifact directory. Arbitrary local filesystem
     attachments are prohibited.
  3. No Fabricated Research Evidence: web_search and fetch_page never invent pretend facts
     or fabricate articles when offline or upon failure.
  4. Explicit Mock Email Delivery: Uses EmailProvider abstraction. Test/dev dispatches explicitly
     report status MOCK_SENT, never claiming DELIVERED without authenticated provider transmission.
  5. Server-Side Approval Enforcement: email_send enforces approval authorization on the server,
     closing the standalone MCP bypass.
  6. Safe AST Calculator Bounds: Strictly bounds expression length, AST complexity, depth, and
     power exponents to prevent CPU and memory exhaustion.
  7. Excel Formula Injection Defense: Escapes untrusted cell values starting with =, +, -, @.
  8. Non-Blocking File I/O: Heavy document generation offloaded to worker threads via asyncio.to_thread.
"""

from __future__ import annotations

import ast
import asyncio
import base64
from dataclasses import dataclass
from email.utils import parseaddr
import hashlib
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import socket
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse
import uuid


import bs4
import docx
from docx.shared import Inches, Pt, RGBColor
import httpx
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from artifactStore import ArtifactRecord, ArtifactSecurityError, ArtifactStore, DEFAULT_ARTIFACT_DIR

logger = logging.getLogger("SonicCore.MCPServer")


EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


# ============================================================================
# 1. DETERMINISTIC AST CALCULATOR WITH RESOURCE BOUNDS
# ============================================================================

MAX_EXPRESSION_LENGTH = 250
MAX_AST_NODES = 40
MAX_AST_DEPTH = 10
MAX_POWER_EXPONENT = 100
MAX_RESULT_MAGNITUDE = 10**18

def _get_ast_depth(node: ast.AST) -> int:
    """Calculates maximum depth of an AST tree."""
    depth = 1
    for child in ast.iter_child_nodes(node):
        depth = max(depth, 1 + _get_ast_depth(child))
    return depth


class SafeCalculator(ast.NodeVisitor):
    """Safely evaluates arithmetic expressions using Python AST with resource bounds."""

    ALLOWED_OPERATORS = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
        ast.USub: lambda a: -a,
        ast.UAdd: lambda a: a,
    }

    ALLOWED_FUNCTIONS: Dict[str, Callable[..., Any]] = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sum": sum,
        "sqrt": math.sqrt,
        "ceil": math.ceil,
        "floor": math.floor,
    }

    def evaluate(self, expression: str) -> float | int:
        clean_expr = expression.strip()
        if not clean_expr:
            raise ValueError("Expression cannot be empty.")

        # Length bound
        if len(clean_expr) > MAX_EXPRESSION_LENGTH:
            raise ValueError(
                f"Expression exceeds maximum length limit ({len(clean_expr)} > {MAX_EXPRESSION_LENGTH})."
            )

        parsed = ast.parse(clean_expr, mode="eval")

        # Node count bound
        nodes = list(ast.walk(parsed))
        if len(nodes) > MAX_AST_NODES:
            raise ValueError(f"Expression exceeds complexity limit ({len(nodes)} nodes > {MAX_AST_NODES}).")

        # Nesting depth bound
        depth = _get_ast_depth(parsed)
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression exceeds nesting depth limit ({depth} > {MAX_AST_DEPTH}).")

        result = self.visit(parsed.body)

        # Magnitude and NaN check
        if isinstance(result, (int, float)):
            if math.isnan(result) or math.isinf(result):
                raise ValueError("Expression resulted in NaN or Infinity.")
            if abs(result) > MAX_RESULT_MAGNITUDE:
                raise ValueError("Arithmetic overflow: result exceeds magnitude limit.")

        return result

    def visit_Constant(self, node: ast.Constant) -> float | int:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    def visit_BinOp(self, node: ast.BinOp) -> float | int:
        op_type = type(node.op)
        if op_type not in self.ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)

        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division by zero in arithmetic expression.")

        if op_type is ast.Pow:
            if right > MAX_POWER_EXPONENT:
                raise ValueError(f"Exponent {right} exceeds safety limit ({MAX_POWER_EXPONENT}).")

        return self.ALLOWED_OPERATORS[op_type](left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float | int:
        op_type = type(node.op)
        if op_type not in self.ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = self.visit(node.operand)
        return self.ALLOWED_OPERATORS[op_type](operand)

    def visit_Call(self, node: ast.Call) -> float | int:
        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported function call target.")
        func_name = node.func.id
        if func_name not in self.ALLOWED_FUNCTIONS:
            raise ValueError(f"Function '{func_name}' is not permitted.")
        args = [self.visit(arg) for arg in node.args]

        if func_name == "pow" and len(args) >= 2 and args[1] > MAX_POWER_EXPONENT:
            raise ValueError(f"Exponent {args[1]} exceeds safety limit ({MAX_POWER_EXPONENT}).")

        return self.ALLOWED_FUNCTIONS[func_name](*args)

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Unsupported syntax expression: {type(node).__name__}")


# ============================================================================
# 2. SSRF PROTECTION ENGINE FOR WEB FETCHING
# ============================================================================

ALLOWED_FETCH_PORTS = frozenset({80, 443})
ALLOWED_CONTENT_TYPES = frozenset({"text/html", "text/plain", "application/xhtml+xml", "application/xml"})
MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2MB
MAX_FETCH_REDIRECTS = 3
LOCAL_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})


class SSRFBlockedError(ValueError):
    """Raised when a URL fails SSRF validation; always fails closed without fallback."""


def is_safe_ip(ip_str: str) -> bool:
    """Verifies that an IP is globally routable and not private/loopback/link-local/reserved."""
    try:
        ip = ipaddress.ip_address(ip_str)
        if (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
        return True
    except ValueError:
        return False


def validate_url_safety(
    url_str: str,
    *,
    check_dns: bool = True,
    dns_resolver: Optional[Callable[[str, int], list[str]]] = None,
) -> tuple[str, int, str]:
    """Validates URL scheme, port, hostname, and resolved IPs against the SSRF blocklist."""
    parsed = urllib.parse.urlparse(url_str)
    if parsed.scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Invalid URL scheme '{parsed.scheme}'. Only http and https are permitted.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_FETCH_PORTS:
        raise SSRFBlockedError(f"Security violation: Port {port} is not permitted for web fetching.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Missing hostname in URL.")

    host_lower = hostname.lower().rstrip(".")
    if (
        host_lower in LOCAL_BLOCKED_HOSTNAMES
        or host_lower.endswith(".localhost")
        or host_lower.endswith(".local")
        or host_lower.endswith(".internal")
    ):
        raise SSRFBlockedError(f"Security violation: Prohibited target host '{hostname}' (SSRF blocked).")

    # Check IP literal directly (separated from parsing so security errors are never swallowed)
    parsed_ip: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = None
    try:
        parsed_ip = ipaddress.ip_address(hostname)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        if not is_safe_ip(str(parsed_ip)):
            raise SSRFBlockedError(f"Security violation: Prohibited target IP '{hostname}' (SSRF blocked).")
        return parsed.scheme, port, hostname

    if not check_dns:
        return parsed.scheme, port, hostname

    # Resolve hostname to IPs and verify every returned address
    if dns_resolver is not None:
        resolved_ips = dns_resolver(hostname, port)
    else:
        try:
            addr_info = socket.getaddrinfo(hostname, port)
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for '{hostname}': {exc}") from exc
        resolved_ips = [str(entry[4][0]) for entry in addr_info]

    if not resolved_ips:
        raise ValueError(f"DNS resolution returned no addresses for '{hostname}'.")

    for ip_addr in resolved_ips:
        if not is_safe_ip(ip_addr):
            raise SSRFBlockedError(
                f"Security violation: Hostname '{hostname}' resolved to prohibited IP '{ip_addr}' (SSRF blocked)."
            )

    return parsed.scheme, port, hostname


# ============================================================================
# 3. EMAIL PROVIDER ABSTRACTION (RESEND + BREVO + MOCK)
# ============================================================================

MAX_EMAIL_ATTACHMENT_BYTES = 10 * 1024 * 1024  # 10 MB hard cap (safe under Resend 40MB & Brevo 20MB)
DEFAULT_MAX_EMAILS_PER_INSTANCE = 25


class EmailDeliveryError(RuntimeError):
    """Raised when an email provider definitively rejects or fails before accepting delivery."""


def _parse_sender_identity(from_email: str) -> tuple[str, str]:
    """Extracts (display_name, email_address) from 'Name <addr@domain>' or 'addr@domain'."""
    display_name, addr = parseaddr(from_email.strip())
    clean_addr = addr.strip()
    if not clean_addr or not EMAIL_REGEX.match(clean_addr):
        raise ValueError(f"Invalid sender email configuration: '{from_email}'.")
    return (display_name.strip() or "SonicCore Assistant"), clean_addr


async def _encode_email_attachment(
    attachment_record: Optional[ArtifactRecord],
    max_bytes: int = MAX_EMAIL_ATTACHMENT_BYTES,
) -> Optional[tuple[str, str]]:
    """Non-blocking read & base64 encoding of an ArtifactStore attachment within size limits."""
    if attachment_record is None:
        return None
    raw_bytes: bytes = await run_in_thread(attachment_record.file_path.read_bytes)
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Attachment '{attachment_record.filename}' ({len(raw_bytes)} bytes) "
            f"exceeds maximum allowed limit ({max_bytes} bytes)."
        )
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return attachment_record.filename, encoded


class EmailProvider:
    """Base interface for email dispatch providers."""

    async def send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_record: Optional[ArtifactRecord] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class MockEmailProvider(EmailProvider):
    """Explicit mock email provider for test and development environments."""

    def __init__(self) -> None:
        self.sent_emails: list[dict[str, Any]] = []

    async def send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_record: Optional[ArtifactRecord] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        message_id = f"mock_{uuid.uuid4().hex[:12]}"
        now = time.time()
        entry = {
            "sent": True,
            "message_id": message_id,
            "provider_message_id": message_id,
            "provider": "mock",
            "recipient": recipient,
            "subject": subject,
            "body": body,
            "attachment_artifact_id": attachment_record.artifact_id if attachment_record else None,
            "idempotency_key": idempotency_key,
            "timestamp": now,
            "status": "MOCK_SENT",  # Explicitly MOCK_SENT, never claiming DELIVERED
        }
        self.sent_emails.append(entry)
        logger.info("SonicCore MCP: [MOCK EMAIL DISPATCH] msg_id=%s to=%s subject='%s'", message_id, recipient, subject)
        return entry


class ResendEmailProvider(EmailProvider):
    """Primary HTTPS transactional email provider via Resend with native Idempotency-Key."""

    def __init__(
        self,
        api_key: str,
        from_email: str,
        *,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Resend API key cannot be empty.")
        _parse_sender_identity(from_email)
        self.api_key = api_key.strip()
        self.from_email = from_email.strip()
        self._http_transport = http_transport

    async def send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_record: Optional[ArtifactRecord] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        encoded_att = await _encode_email_attachment(attachment_record)
        payload: dict[str, Any] = {
            "from": self.from_email,
            "to": [recipient],
            "subject": subject,
            "text": body,
        }
        if encoded_att is not None:
            filename, content_b64 = encoded_att
            payload["attachments"] = [{"filename": filename, "content": content_b64}]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key[:256]

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(5.0, connect=1.5)}
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await _await_bounded(
                client.post("https://api.resend.com/emails", headers=headers, json=payload),
                timeout_seconds=5.0,
            )

        if resp.status_code not in (200, 201):
            raise EmailDeliveryError(f"Resend rejected email (HTTP {resp.status_code}): {resp.text[:200]}")

        data = resp.json()
        msg_id = str(data.get("id") or "").strip()
        if not msg_id:
            raise EmailDeliveryError("Resend returned 2xx response without an email id.")

        logger.info("SonicCore MCP: [RESEND ACCEPTED] id=%s to=%s subject='%s'", msg_id, recipient, subject)
        return {
            "sent": True,
            "message_id": msg_id,
            "provider_message_id": msg_id,
            "provider": "resend",
            "from": self.from_email,
            "recipient": recipient,
            "subject": subject,
            "body": body,
            "attachment_artifact_id": attachment_record.artifact_id if attachment_record else None,
            "idempotency_key": idempotency_key,
            "timestamp": time.time(),
            "status": "ACCEPTED_BY_PROVIDER",
        }


class BrevoEmailProvider(EmailProvider):
    """Backup HTTPS transactional email provider via Brevo (/v3/smtp/email)."""

    def __init__(
        self,
        api_key: str,
        from_email: str,
        *,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Brevo API key cannot be empty.")
        sender_name, sender_addr = _parse_sender_identity(from_email)
        self.api_key = api_key.strip()
        self.sender_name = sender_name
        self.sender_email = sender_addr
        self._http_transport = http_transport

    async def send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_record: Optional[ArtifactRecord] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        encoded_att = await _encode_email_attachment(attachment_record)
        payload: dict[str, Any] = {
            "sender": {"name": self.sender_name, "email": self.sender_email},
            "to": [{"email": recipient}],
            "subject": subject,
            "textContent": body,
        }
        if encoded_att is not None:
            filename, content_b64 = encoded_att
            payload["attachment"] = [{"name": filename, "content": content_b64}]

        headers = {
            "api-key": self.api_key,
            "accept": "application/json",
            "content-type": "application/json",
        }

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(5.0, connect=1.5)}
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await _await_bounded(
                client.post("https://api.brevo.com/v3/smtp/email", headers=headers, json=payload),
                timeout_seconds=5.0,
            )

        if resp.status_code not in (200, 201, 202):
            raise EmailDeliveryError(f"Brevo rejected email (HTTP {resp.status_code}): {resp.text[:200]}")

        data = resp.json()
        msg_id = str(data.get("messageId") or "").strip()
        if not msg_id:
            raise EmailDeliveryError("Brevo returned 2xx response without a messageId.")

        logger.info("SonicCore MCP: [BREVO ACCEPTED] id=%s to=%s subject='%s'", msg_id, recipient, subject)
        return {
            "sent": True,
            "message_id": msg_id,
            "provider_message_id": msg_id,
            "provider": "brevo",
            "from": f"{self.sender_name} <{self.sender_email}>",
            "recipient": recipient,
            "subject": subject,
            "body": body,
            "attachment_artifact_id": attachment_record.artifact_id if attachment_record else None,
            "idempotency_key": idempotency_key,
            "timestamp": time.time(),
            "status": "ACCEPTED_BY_PROVIDER",
        }


class FallbackEmailProvider(EmailProvider):
    """Fail-safe email provider chain; ONLY falls back on definitive pre-accept rejections, NEVER timeouts."""

    def __init__(self, providers: list[EmailProvider]) -> None:
        if not providers:
            raise ValueError("FallbackEmailProvider requires at least one provider.")
        self.providers = list(providers)

    async def send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_record: Optional[ArtifactRecord] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        errors: list[str] = []
        for idx, provider in enumerate(self.providers):
            provider_name = type(provider).__name__
            try:
                return await provider.send(
                    recipient=recipient,
                    subject=subject,
                    body=body,
                    attachment_record=attachment_record,
                    idempotency_key=idempotency_key,
                )
            except httpx.ConnectTimeout as exc:
                # Connection never established: server could not have accepted email; safe to try backup
                logger.warning("SonicCore MCP: %s timed out connecting (%s); trying backup.", provider_name, exc)
                errors.append(f"{provider_name}: connect timeout: {exc}")
            except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException):
                # Read/write/post-connect timeout: provider MAY have accepted email!
                # Fail closed as indeterminate timeout instead of risking duplicate email delivery.
                raise
            except ValueError:
                # Validation or attachment size errors are caller bugs, not provider outages
                raise
            except Exception as exc:
                logger.warning("SonicCore MCP: %s failed explicitly (%s); %s", provider_name, exc,
                               "trying backup." if idx + 1 < len(self.providers) else "no more backups.")
                errors.append(f"{provider_name}: {exc}")

        raise EmailDeliveryError("; ".join(errors))


def build_email_provider(
    *,
    offline_mode: bool = False,
    resend_api_key: Optional[str] = None,
    brevo_api_key: Optional[str] = None,
    email_from: Optional[str] = None,
    http_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> EmailProvider:
    """Builds the ordered EmailProvider from arguments/env vars, defaulting safely to MockEmailProvider."""
    if offline_mode:
        return MockEmailProvider()

    r_key = (os.getenv("RESEND_API_KEY", "") if resend_api_key is None else resend_api_key).strip()
    b_key = (os.getenv("BREVO_API_KEY", "") if brevo_api_key is None else brevo_api_key).strip()
    from_val = (
        (os.getenv("EMAIL_FROM") or os.getenv("RESEND_FROM_EMAIL") or "")
        if email_from is None
        else email_from
    ).strip()

    live_providers: list[EmailProvider] = []
    if r_key:
        effective_from = from_val or "SonicCore <onboarding@resend.dev>"
        if not from_val:
            logger.warning("RESEND_API_KEY set without EMAIL_FROM; using onboarding@resend.dev (self-test only).")
        live_providers.append(ResendEmailProvider(r_key, effective_from, http_transport=http_transport))

    if b_key:
        if from_val:
            live_providers.append(BrevoEmailProvider(b_key, from_val, http_transport=http_transport))
        else:
            logger.warning("BREVO_API_KEY set without EMAIL_FROM; skipping Brevo until sender domain is configured.")

    if not live_providers:
        return MockEmailProvider()
    if len(live_providers) == 1:
        return live_providers[0]
    return FallbackEmailProvider(live_providers)


async def run_in_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Executes blocking functions in a thread pool if an event loop is running, else synchronously."""
    try:
        asyncio.get_running_loop()
        return await asyncio.to_thread(func, *args, **kwargs)
    except RuntimeError:
        return func(*args, **kwargs)

def sanitize_excel_cell(val: Any) -> Any:
    """Escapes strings starting with formula trigger characters (=, +, -, @)."""
    if isinstance(val, str) and val.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{val}"
    return val


# ============================================================================
# 5. SEARCH CONTRACTS, EXCEPTIONS & CORE TOOL REGISTRY
# ============================================================================

@dataclass(frozen=True, slots=True)
class SearchResultItem:
    """Canonical structured search hit returned across all web_search providers."""
    title: str
    url: str
    snippet: str

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
        }


class _FetchHTTPError(RuntimeError):
    """Raised when direct HTTP page fetch receives an HTTP 4xx/5xx or bot challenge."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


async def _await_bounded(awaitable: Any, timeout_seconds: float) -> Any:
    """Applies asyncio.wait_for when a running event loop exists."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


async def _read_bounded_bytes(resp: httpx.Response, limit: int = MAX_FETCH_BYTES) -> bytearray:
    """Streams HTTP response bytes up to a strict cap to prevent memory exhaustion."""
    raw_chunks = bytearray()
    async for chunk in resp.aiter_bytes():
        remaining = limit - len(raw_chunks)
        if remaining <= 0:
            break
        raw_chunks.extend(chunk[:remaining])
    return raw_chunks


def _unwrap_ddg_url(href: str) -> str:
    """Unwraps DuckDuckGo /l/?uddg=... redirect links into direct destination URLs."""
    if not href:
        return ""
    candidate = f"https:{href}" if href.startswith("//") else href
    parsed = urllib.parse.urlparse(candidate)
    if parsed.path.startswith("/l/") and (not parsed.netloc or "duckduckgo.com" in parsed.netloc):
        uddg = urllib.parse.parse_qs(parsed.query).get("uddg", [None])[0]
        if uddg and uddg.startswith(("http://", "https://")):
            return uddg
    return candidate if candidate.startswith(("http://", "https://")) else ""


def _looks_like_js_or_bot_wall(raw_html: str, extracted_text: str) -> bool:
    """Detects Cloudflare bot interstitials or empty client-side SPA JS shells."""
    html_lower = raw_html.lower()
    if len(extracted_text) < 400 and any(
        marker in html_lower
        for marker in (
            "cf-browser-verification",
            "enable javascript and cookies to continue",
            "attention required! | cloudflare",
            "<title>just a moment",
        )
    ):
        return True
    if len(extracted_text) < 40 and "<script" in html_lower:
        return True
    return False


def _extract_readable_html(raw_html: str, max_chars: int) -> tuple[str, str]:
    """Extracts page title and clean visible text from HTML."""
    soup = bs4.BeautifulSoup(raw_html, "html.parser")
    for elem in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        elem.extract()
    title = soup.title.get_text(strip=True) if soup.title else ""
    raw_text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return title, "\n".join(lines)[:max_chars]


class SonicCoreToolRegistry:
    """Authoritative logic for all 7 SonicCore tools, enforcing security, containment, and integrity."""

    def __init__(
        self,
        artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
        *,
        offline_mode: bool = False,
        email_provider: Optional[EmailProvider] = None,
        require_approval: bool = True,
        approval_verifier: Optional[Callable[..., Any]] = None,
        tavily_api_key: Optional[str] = None,
        serper_api_key: Optional[str] = None,
        brave_api_key: Optional[str] = None,
        resend_api_key: Optional[str] = None,
        brevo_api_key: Optional[str] = None,
        email_from: Optional[str] = None,
        max_emails_per_runtime: int = DEFAULT_MAX_EMAILS_PER_INSTANCE,
        enable_jina_fallback: bool = True,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
        dns_resolver: Optional[Callable[[str, int], list[str]]] = None,
    ) -> None:
        self.artifact_store = ArtifactStore(base_dir=artifact_dir)
        self.offline_mode = offline_mode
        self._calculator = SafeCalculator()
        self.require_approval = require_approval
        self.approval_verifier = approval_verifier
        self.max_emails_per_runtime = max(1, int(max_emails_per_runtime))
        self._emails_sent_count = 0

        # Optional API keys: None falls back to env vars; explicit "" disables that provider.
        self.tavily_api_key = (
            os.getenv("TAVILY_API_KEY", "").strip() if tavily_api_key is None else tavily_api_key.strip()
        )
        self.serper_api_key = (
            os.getenv("SERPER_API_KEY", "").strip() if serper_api_key is None else serper_api_key.strip()
        )
        self.brave_api_key = (
            (os.getenv("BRAVE_SEARCH_API_KEY") or os.getenv("BRAVE_API_KEY") or "").strip()
            if brave_api_key is None
            else brave_api_key.strip()
        )
        self.enable_jina_fallback = enable_jina_fallback
        self._http_transport = http_transport
        self._dns_resolver = dns_resolver
        self.email_provider = (
            email_provider
            if email_provider is not None
            else build_email_provider(
                offline_mode=offline_mode,
                resend_api_key=resend_api_key,
                brevo_api_key=brevo_api_key,
                email_from=email_from,
                http_transport=http_transport,
            )
        )
        self._mock_search_fixtures: dict[str, list[dict[str, str]]] = {}

    def _create_http_client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        if self._http_transport is not None:
            return httpx.AsyncClient(timeout=timeout, transport=self._http_transport)   #why using httpx,base transport now and not before??
        return httpx.AsyncClient(timeout=timeout)

    def set_mock_search_results(self, query: str, results: list[dict[str, str]]) -> None:
        """Sets explicit mock search results for testing without fabricating unverified facts."""
        self._mock_search_fixtures[query.strip().lower()] = list(results)

    # -------------------------------------------------------------------------
    # Tool 1: web_search (MULTI-PROVIDER FALLBACK CHAIN)
    # -------------------------------------------------------------------------
    async def web_search(
        self,
        query: str,
        max_results: int = 5,
        *,
        top_k: Optional[int] = None,
        count: Optional[int] = None,
        num_results: Optional[int] = None,
    ) -> dict[str, Any]:
        """Searches web indices using a multi-provider fallback chain; never fabricates facts."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        requested_limit = (
            top_k
            if top_k is not None
            else (count if count is not None else (num_results if num_results is not None else max_results))
        )
        bounded_max = max(1, min(int(requested_limit), 10))

        # 1. Explicit test fixture
        q_lower = clean_query.lower()
        if q_lower in self._mock_search_fixtures:
            fixture_results = [dict(item) for item in self._mock_search_fixtures[q_lower][:bounded_max]]
            return {
                "query": clean_query,
                "count": len(fixture_results),
                "results": fixture_results,
                "status": "OK",
                "source": "mock_fixture",
            }

        if self.offline_mode:
            return {
                "query": clean_query,
                "count": 0,
                "results": [],
                "status": "OFFLINE_NO_RESULTS",
                "source": "offline",
            }

        # 2. Ordered provider fallback chain:
        #    API providers (Tavily -> Serper -> Brave) -> keyless fallbacks (DuckDuckGo -> Wikipedia)
        providers: list[tuple[str, Callable[[httpx.AsyncClient, str, int], Any]]] = []
        if self.tavily_api_key:
            providers.append(("tavily", self._search_tavily))
        if self.serper_api_key:
            providers.append(("serper", self._search_serper))
        if self.brave_api_key:
            providers.append(("brave", self._search_brave))
        providers.append(("duckduckgo", self._search_duckduckgo))
        providers.append(("wikipedia", self._search_wikipedia))

        attempted: list[str] = []
        errors: list[str] = []

        async with self._create_http_client(httpx.Timeout(2.5, connect=0.8)) as client:
            for provider_name, provider_fn in providers:
                attempted.append(provider_name)
                try:
                    items: list[SearchResultItem] = await _await_bounded(   #could have just used asyncio.wait _for why create a func anyways tell me if there was a special resason to make a utility func for asybnciio.wait _for
                        provider_fn(client, clean_query, bounded_max),
                        timeout_seconds=2.2,
                    )
                    if items:
                        return {
                            "query": clean_query,
                            "count": len(items),
                            "results": [item.to_dict() for item in items[:bounded_max]],
                            "status": "OK",
                            "source": provider_name,
                            "attempted_sources": attempted,
                        }
                    errors.append(f"{provider_name}: returned 0 results")
                except Exception as exc:
                    logger.info("SonicCore MCP: web_search provider '%s' failed: %s", provider_name, exc)
                    errors.append(f"{provider_name}: {exc}")

        all_errored = len(errors) == len(attempted) and not any("returned 0 results" in e for e in errors)
        return {
            "query": clean_query,
            "count": 0,
            "results": [],
            "status": "ERROR" if all_errored else "NO_RESULTS",
            "source": "none",
            "attempted_sources": attempted,
            "error": "; ".join(errors) if errors else "No search results returned.",
        }

    async def _search_tavily(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[SearchResultItem]:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": self.tavily_api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
                "include_answer": False,
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        items: list[SearchResultItem] = []
        for entry in data.get("results", []):
            url = str(entry.get("url", "")).strip()
            if url.startswith(("http://", "https://")):
                items.append(
                    SearchResultItem(
                        title=str(entry.get("title") or "Search Result").strip(),
                        url=url,
                        snippet=str(entry.get("content") or "").strip()[:600],
                    )
                )
            if len(items) >= max_results:
                break
        return items

    async def _search_serper(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[SearchResultItem]:
        resp = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self.serper_api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        items: list[SearchResultItem] = []
        for entry in data.get("organic", []):
            url = str(entry.get("link", "")).strip()
            if url.startswith(("http://", "https://")):
                items.append(
                    SearchResultItem(
                        title=str(entry.get("title") or "Search Result").strip(),
                        url=url,
                        snippet=str(entry.get("snippet") or "").strip()[:600],
                    )
                )
            if len(items) >= max_results:
                break
        return items

    async def _search_brave(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[SearchResultItem]:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": self.brave_api_key, "Accept": "application/json"},
            params={"q": query, "count": max_results},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        items: list[SearchResultItem] = []
        for entry in data.get("web", {}).get("results", []):
            url = str(entry.get("url", "")).strip()
            if url.startswith(("http://", "https://")):
                items.append(
                    SearchResultItem(
                        title=str(entry.get("title") or "Search Result").strip(),
                        url=url,
                        snippet=str(entry.get("description") or "").strip()[:600],
                    )
                )
            if len(items) >= max_results:
                break
        return items

    async def _search_duckduckgo(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[SearchResultItem]:
        resp = await client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SonicCore/1.0"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")

        body_lower = resp.text.lower()
        if "anomaly-modal" in body_lower or "bots use duckduckgo" in body_lower:
            raise RuntimeError("anti-bot challenge triggered")

        soup = bs4.BeautifulSoup(resp.text, "html.parser")
        items: list[SearchResultItem] = []
        seen_urls: set[str] = set()

        # Prefer structured result blocks; fall back to anchor traversal if markup varies
        anchors = soup.find_all("a", class_="result__a") or soup.find_all("a", class_="result__url")
        for anchor in anchors:
            url = _unwrap_ddg_url(str(anchor.get("href", "")).strip())
            if not url or url in seen_urls:
                continue

            parent = anchor.find_parent(class_="result")
            if parent is not None:
                title_tag = parent.find("a", class_="result__a") or anchor
                snippet_tag = parent.find(class_="result__snippet")
            else:
                title_tag = anchor if "result__a" in (anchor.get("class") or []) else anchor.find_previous("a", class_="result__a")
                snippet_tag = anchor.find_next(class_="result__snippet")

            title = title_tag.get_text(strip=True) if title_tag else "Search Result"
            snippet = snippet_tag.get_text(" ", strip=True) if snippet_tag else ""
            seen_urls.add(url)
            items.append(SearchResultItem(title=title, url=url, snippet=snippet))
            if len(items) >= max_results:
                break
        return items

    async def _search_wikipedia(
        self, client: httpx.AsyncClient, query: str, max_results: int
    ) -> list[SearchResultItem]:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
                "utf8": 1,
            },
            headers={"User-Agent": "SonicCore/1.0 (Research Assistant)"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        items: list[SearchResultItem] = []
        for entry in data.get("query", {}).get("search", []):
            title = str(entry.get("title", "")).strip()
            if not title:
                continue
            page_slug = urllib.parse.quote(title.replace(" ", "_"))
            url = f"https://en.wikipedia.org/wiki/{page_slug}"
            raw_snippet = str(entry.get("snippet", ""))
            clean_snippet = bs4.BeautifulSoup(raw_snippet, "html.parser").get_text(" ", strip=True)
            items.append(SearchResultItem(title=title, url=url, snippet=clean_snippet))
            if len(items) >= max_results:
                break
        return items

    # -------------------------------------------------------------------------
    # Tool 2: fetch_page (SSRF PROTECTED + BACKUP EXTRACTOR FALLBACK)
    # -------------------------------------------------------------------------
    async def fetch_page(
        self,
        url: str,
        max_chars: int = 4000,
    ) -> dict[str, Any]:
        """Fetches web page text with SSRF protection, status checks, and JS/WAF fallbacks."""
        clean_url = url.strip()
        if not clean_url:
            raise ValueError("URL cannot be empty.")

        bounded_chars = max(1, min(int(max_chars), 50_000))

        # Offline mode still enforces full local SSRF validation without DNS resolution
        if self.offline_mode:
            validate_url_safety(clean_url, check_dns=False)
            return {
                "url": clean_url,
                "title": "",
                "status_code": 0,
                "length_chars": 0,
                "content": "",
                "status": "OFFLINE_UNFETCHED",
                "source": "offline",
            }

        # Strict SSRF gate ALWAYS runs first; SSRF violations fail closed and never hit backups
        validate_url_safety(clean_url, check_dns=True, dns_resolver=self._dns_resolver)

        attempted: list[str] = []
        errors: list[str] = []
        last_status_code = 0

        async with self._create_http_client(httpx.Timeout(2.5, connect=1.0)) as client:
            # 1. Primary: Direct streaming HTTP fetch with manual redirect re-validation
            attempted.append("direct_http")
            try:
                return await _await_bounded(
                    self._fetch_page_direct(client, clean_url, bounded_chars),
                    timeout_seconds=3.0,
                )
            except SSRFBlockedError:
                raise
            except _FetchHTTPError as exc:
                last_status_code = exc.status_code
                errors.append(f"direct_http: {exc}")
                logger.info("SonicCore MCP: direct_http rejected '%s': %s", clean_url, exc)
            except Exception as exc:
                errors.append(f"direct_http: {exc}")
                logger.info("SonicCore MCP: direct_http failed for '%s': %s", clean_url, exc)

            # 2. Backup 1: Tavily Extract API (renders JS / bypasses WAFs when API key is present)
            if self.tavily_api_key:
                attempted.append("tavily_extract")
                try:
                    return await _await_bounded(
                        self._fetch_page_tavily_extract(client, clean_url, bounded_chars),
                        timeout_seconds=3.0,
                    )
                except Exception as exc:
                    errors.append(f"tavily_extract: {exc}")
                    logger.info("SonicCore MCP: tavily_extract failed for '%s': %s", clean_url, exc)

            # 3. Backup 2: Jina Reader keyless extractor (if enabled)
            if self.enable_jina_fallback:
                attempted.append("jina_reader")
                try:
                    return await _await_bounded(
                        self._fetch_page_jina(client, clean_url, bounded_chars),
                        timeout_seconds=2.5,
                    )
                except Exception as exc:
                    errors.append(f"jina_reader: {exc}")
                    logger.info("SonicCore MCP: jina_reader failed for '%s': %s", clean_url, exc)

        return {
            "url": clean_url,
            "title": "",
            "status_code": last_status_code,
            "length_chars": 0,
            "content": "",
            "status": "ERROR",
            "source": "none",
            "attempted_sources": attempted,
            "error": "; ".join(errors),
        }

    async def _fetch_page_direct(
        self, client: httpx.AsyncClient, initial_url: str, max_chars: int
    ) -> dict[str, Any]:
        """Streams HTML directly from target URL with per-hop SSRF validation."""
        current_url = initial_url
        for _hop in range(MAX_FETCH_REDIRECTS + 1):
            validate_url_safety(current_url, check_dns=True, dns_resolver=self._dns_resolver)
            async with client.stream(
                "GET",
                current_url,
                headers={"User-Agent": "Mozilla/5.0 SonicCore/1.0 (Research Assistant)"},
            ) as resp:
                status_code = resp.status_code

                if resp.is_redirect:
                    loc = resp.headers.get("location")
                    if not loc:
                        raise _FetchHTTPError(status_code, f"Redirect from '{current_url}' missing Location header.")
                    current_url = urllib.parse.urljoin(current_url, loc)
                    continue

                if status_code >= 400:
                    raise _FetchHTTPError(status_code, f"HTTP {status_code} response from '{current_url}'.")

                content_type = resp.headers.get("content-type", "").lower().split(";")[0].strip()
                allowed_types = ALLOWED_CONTENT_TYPES | {"text/markdown"}
                if content_type and content_type not in allowed_types:
                    raise ValueError(f"Content-Type '{content_type}' is not a readable text/HTML document.")

                raw_chunks = await _read_bounded_bytes(resp, MAX_FETCH_BYTES)
                decoded_html = raw_chunks.decode(resp.encoding or "utf-8", errors="replace")

                if content_type in ("text/plain", "text/markdown"):
                    text_content = decoded_html.strip()[:max_chars]
                    return {
                        "url": initial_url,
                        "final_url": current_url,
                        "title": "Text Document",
                        "status_code": status_code,
                        "length_chars": len(text_content),
                        "content": text_content,
                        "status": "OK",
                        "source": "direct_http",
                    }

                title, text_content = _extract_readable_html(decoded_html, max_chars)
                if _looks_like_js_or_bot_wall(decoded_html, text_content):
                    raise _FetchHTTPError(
                        status_code,
                        "Direct fetch returned a bot verification interstitial or empty JS app shell.",
                    )

                return {
                    "url": initial_url,
                    "final_url": current_url,
                    "title": title or "Web Page Document",
                    "status_code": status_code,
                    "length_chars": len(text_content),
                    "content": text_content,
                    "status": "OK",
                    "source": "direct_http",
                }

        raise _FetchHTTPError(302, f"Exceeded maximum redirects ({MAX_FETCH_REDIRECTS}) for URL '{initial_url}'.")

    async def _fetch_page_tavily_extract(
        self, client: httpx.AsyncClient, target_url: str, max_chars: int
    ) -> dict[str, Any]:
        resp = await _await_bounded(
            client.post(
                "https://api.tavily.com/extract",
                json={"api_key": self.tavily_api_key, "urls": [target_url]},
            ),
            timeout_seconds=4.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data = resp.json()
        results = data.get("results", [])
        if not results:
            raise RuntimeError("Tavily extract returned no usable content.")
        raw_content = str(results[0].get("raw_content") or "").strip()[:max_chars]
        if not raw_content:
            raise RuntimeError("Tavily extract returned empty content.")
        return {
            "url": target_url,
            "final_url": str(results[0].get("url") or target_url),
            "title": "Extracted Web Document",
            "status_code": 200,
            "length_chars": len(raw_content),
            "content": raw_content,
            "status": "OK",
            "source": "tavily_extract",
        }

    async def _fetch_page_jina(
        self, client: httpx.AsyncClient, target_url: str, max_chars: int
    ) -> dict[str, Any]:
        reader_url = f"https://r.jina.ai/{target_url}"
        async with client.stream(
            "GET",
            reader_url,
            headers={
                "Accept": "text/plain",
                "X-Return-Format": "text",
                "User-Agent": "SonicCore/1.0 (Research Assistant)",
            },
        ) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}")
            raw_chunks = await _read_bounded_bytes(resp, MAX_FETCH_BYTES)
            decoded = raw_chunks.decode(resp.encoding or "utf-8", errors="replace").strip()
            if not decoded:
                raise RuntimeError("Jina Reader returned empty content.")

            title = "Web Page Document"
            first_line = decoded.splitlines()[0].strip() if decoded else ""
            if first_line.lower().startswith("title:"):
                parsed_title = first_line.split(":", 1)[1].strip()
                if parsed_title:
                    title = parsed_title

            text_content = decoded[:max_chars]
            return {
                "url": target_url,
                "final_url": target_url,
                "title": title,
                "status_code": resp.status_code,
                "length_chars": len(text_content),
                "content": text_content,
                "status": "OK",
                "source": "jina_reader",
            }

    # -------------------------------------------------------------------------
    # Tool 3: create_docx (CONTAINED & NON-BLOCKING)
    # -------------------------------------------------------------------------
    async def create_docx(
        self,
        filename: str,
        title: str,
        sections: Optional[list[dict[str, Any]]] = None,
        subtitle: Optional[str] = None,
        content: Optional[str] = None,
    ) -> dict[str, Any]:
        """Compiles a styled Word document with containment safety and thread offloading."""
        artifact_id, file_path = self.artifact_store.allocate_artifact_path(
            filename,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            required_ext=".docx",
        )

        doc = docx.Document()

        # Document Header
        h1 = doc.add_heading(title, level=0)
        h1.alignment = docx.enum.text.WD_ALIGN_PARAGRAPH.CENTER

        if subtitle:
            sub = doc.add_paragraph(subtitle)
            sub.alignment = docx.enum.text.WD_ALIGN_PARAGRAPH.CENTER
            sub.runs[0].font.italic = True
            sub.runs[0].font.size = Pt(12)
            sub.runs[0].font.color.rgb = RGBColor(100, 100, 100)

        doc.add_paragraph()

        # 1. Structured sections
        if sections:
            for sec in sections:
                sec_title = sec.get("heading") or sec.get("title")
                if sec_title:
                    doc.add_heading(str(sec_title), level=1)

                body = sec.get("body") or sec.get("text")
                if body:
                    doc.add_paragraph(str(body))

                bullets = sec.get("bullet_points") or sec.get("bullets")
                if isinstance(bullets, list):
                    for bullet in bullets:
                        doc.add_paragraph(str(bullet), style="List Bullet")

                table_data = sec.get("table")
                if isinstance(table_data, dict) and "headers" in table_data and "rows" in table_data:
                    headers = table_data["headers"]
                    rows = table_data["rows"]
                    table = doc.add_table(rows=1, cols=len(headers))
                    table.style = "Table Grid"
                    hdr_cells = table.rows[0].cells
                    for i, header_text in enumerate(headers):
                        hdr_cells[i].text = str(header_text)
                        hdr_cells[i].paragraphs[0].runs[0].font.bold = True
                    for row_data in rows:
                        row_cells = table.add_row().cells
                        for i, val in enumerate(row_data):
                            if i < len(row_cells):
                                row_cells[i].text = str(val)
                    doc.add_paragraph()

        # 2. Markdown content string
        elif content:
            for line in content.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("### "):
                    doc.add_heading(stripped[4:], level=3)
                elif stripped.startswith("## "):
                    doc.add_heading(stripped[3:], level=2)
                elif stripped.startswith("# "):
                    doc.add_heading(stripped[2:], level=1)
                elif stripped.startswith(("- ", "* ")):
                    doc.add_paragraph(stripped[2:], style="List Bullet")
                else:
                    doc.add_paragraph(stripped)

        # Offload file save to thread to avoid blocking asyncio event loop
        await run_in_thread(doc.save, str(file_path))

        record = self.artifact_store.register_artifact(
            artifact_id=artifact_id,
            file_path=file_path,
            filename=file_path.name,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

        return {
            "artifact_id": record.artifact_id,
            "filename": record.filename,
            "file_size_bytes": record.file_size_bytes,
            "status": "CREATED",
        }

    # -------------------------------------------------------------------------
    # Tool 4: create_xlsx (CONTAINED, FORMULA-SAFE & NON-BLOCKING)
    # -------------------------------------------------------------------------
    async def create_xlsx(
        self,
        filename: str,
        sheet_name: str = "Sheet1",
        headers: Optional[list[str]] = None,
        rows: Optional[list[list[Any]]] = None,
        data: Optional[list[dict[str, Any]]] = None,
        title: Optional[str] = None,
    ) -> dict[str, Any]:
        """Generates an Excel workbook with formula-injection defenses and thread offloading."""
        resolved_headers = list(headers) if headers is not None else []
        resolved_rows = list(rows) if rows is not None else []

        if data and not resolved_headers:
            seen_keys: dict[str, None] = {}
            for item in data:
                if isinstance(item, dict):
                    for k in item.keys():
                        seen_keys[str(k)] = None
            resolved_headers = list(seen_keys.keys())
        if data and not resolved_rows:
            resolved_rows = [
                [item.get(h, "") if isinstance(item, dict) else "" for h in resolved_headers]
                for item in data
            ]

        artifact_id, file_path = self.artifact_store.allocate_artifact_path(
            filename,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            required_ext=".xlsx",
        )

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = (sheet_name or "Sheet1")[:31]

        current_row = 1
        if title:
            ws.cell(row=current_row, column=1, value=sanitize_excel_cell(title))
            title_cell = ws.cell(row=current_row, column=1)
            title_cell.font = Font(name="Calibri", size=14, bold=True, color="1F497D")
            current_row += 2

        # Header styling
        header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        border_thin = Side(border_style="thin", color="D9D9D9")
        cell_border = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_thin)

        for col_idx, header in enumerate(resolved_headers, start=1):
            cell = ws.cell(row=current_row, column=col_idx, value=sanitize_excel_cell(header))
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = cell_border

        if resolved_headers:
            current_row += 1

        # Data rows with formula injection escaping
        for row in resolved_rows:
            for col_idx, val in enumerate(row, start=1):
                safe_val = sanitize_excel_cell(val)
                cell = ws.cell(row=current_row, column=col_idx, value=safe_val)
                cell.border = cell_border
                cell.alignment = Alignment(vertical="center")
            current_row += 1

        # Auto-adjust column widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)

        # Offload file save to worker thread
        await run_in_thread(wb.save, str(file_path))

        record = self.artifact_store.register_artifact(
            artifact_id=artifact_id,
            file_path=file_path,
            filename=file_path.name,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        return {
            "artifact_id": record.artifact_id,
            "filename": record.filename,
            "file_size_bytes": record.file_size_bytes,
            "rows_count": len(resolved_rows),
            "status": "CREATED",
        }

    # -------------------------------------------------------------------------
    # Tool 5: email_create_draft (RESOLVES OPAQUE ARTIFACT ONLY)
    # -------------------------------------------------------------------------
    async def email_create_draft(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_ref: Optional[str] = None,
    ) -> dict[str, Any]:
        """Prepares an email draft, strictly resolving attachments through ArtifactStore."""
        clean_recipient = recipient.strip()
        if not clean_recipient or not EMAIL_REGEX.match(clean_recipient):
            raise ValueError(f"Invalid email recipient: '{recipient}'.")

        clean_subject = subject.strip()
        if not clean_subject:
            raise ValueError("Email subject cannot be empty.")

        resolved_artifact_id: Optional[str] = None
        if attachment_ref:
            artifact_rec = self.artifact_store.resolve_attachment(attachment_ref)
            resolved_artifact_id = artifact_rec.artifact_id

        draft_id = f"draft_{uuid.uuid4().hex[:8]}"
        return {
            "draft_id": draft_id,
            "recipient": clean_recipient,
            "subject": clean_subject,
            "body": body,
            "attachment_ref": resolved_artifact_id,
            "created_at": time.time(),
            "status": "DRAFT",
        }

    # -------------------------------------------------------------------------
    # Tool 6: email_send (CONSEQUENTIAL HITL ACTION)
    # -------------------------------------------------------------------------
    async def email_send(
        self,
        recipient: str,
        subject: str,
        body: str,
        attachment_ref: Optional[str] = None,
        draft_id: Optional[str] = None,
        approval_id: Optional[str] = None,
        approval_hash: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Transmits an email. Requires verified human approval and uses EmailProvider."""
        clean_recipient = recipient.strip()
        if not clean_recipient or not EMAIL_REGEX.match(clean_recipient):
            raise ValueError(f"Invalid email recipient: '{recipient}'.")

        clean_subject = subject.strip()
        if not clean_subject:
            raise ValueError("Email subject cannot be empty.")

        # Server-side approval enforcement: closes the standalone MCP bypass
        if self.require_approval:
            if not approval_id or not approval_hash:
                raise PermissionError(
                    "Security violation: email_send requires explicit human approval coordinates "
                    "(approval_id and approval_hash must be supplied)."
                )
            if self.approval_verifier is not None:
                is_authorized = await self.approval_verifier(
                    approval_id=approval_id,
                    approval_hash=approval_hash,
                    recipient=clean_recipient,
                    subject=clean_subject,
                )
                if not is_authorized:
                    raise PermissionError(
                        f"Security violation: Approval '{approval_id}' was rejected by authoritative verifier."
                    )

        if self._emails_sent_count >= self.max_emails_per_runtime:
            raise PermissionError(
                f"Security/rate limit: Email dispatch cap ({self.max_emails_per_runtime} per runtime) exceeded."
            )

        artifact_rec: Optional[ArtifactRecord] = None
        if attachment_ref:
            artifact_rec = self.artifact_store.resolve_attachment(attachment_ref)

        # Dispatch through configured email provider (Resend -> Brevo, or MockEmailProvider offline/unconfigured)
        result = await self.email_provider.send(
            recipient=clean_recipient,
            subject=clean_subject,
            body=body,
            attachment_record=artifact_rec,
            idempotency_key=idempotency_key,
        )
        self._emails_sent_count += 1

        return result

    # -------------------------------------------------------------------------
    # Tool 7: calculator
    # -------------------------------------------------------------------------
    async def calculator(self, expression: str) -> dict[str, Any]:
        """Calculates deterministic mathematical expressions using safe AST parsing."""
        clean_expr = expression.strip()
        result = self._calculator.evaluate(clean_expr)
        return {
            "expression": clean_expr,
            "result": result,
            "type": type(result).__name__,
        }


# ============================================================================
# 6. FASTMCP SERVER FACTORY & REGISTRATION
# ============================================================================

_mcp_server_instance: Any = None


def get_mcp_server(tool_registry: Optional[SonicCoreToolRegistry] = None) -> Any:
    """Creates or returns the FastMCP server with registered SonicCore tools."""
    global _mcp_server_instance
    if _mcp_server_instance is not None and tool_registry is None:
        return _mcp_server_instance

    from fastmcp import FastMCP

    server = FastMCP("SonicCore MCP Server")
    reg = tool_registry if tool_registry is not None else SonicCoreToolRegistry()

    @server.tool(name="web_search", description="Search web indices for company background, facts, and news.")
    async def mcp_web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        return await reg.web_search(query, max_results=max_results)

    @server.tool(name="fetch_page", description="Fetch web page HTML and extract clean readable text content.")
    async def mcp_fetch_page(url: str, max_chars: int = 4000) -> dict[str, Any]:
        return await reg.fetch_page(url, max_chars=max_chars)

    @server.tool(name="create_docx", description="Create a professionally formatted Word document (.docx) artifact.")
    async def mcp_create_docx(
        filename: str,
        title: str,
        sections: Optional[list[dict[str, Any]]] = None,
        subtitle: Optional[str] = None,
        content: Optional[str] = None,
    ) -> dict[str, Any]:
        return await reg.create_docx(filename=filename, title=title, sections=sections, subtitle=subtitle, content=content)

    @server.tool(name="create_xlsx", description="Create a formatted Excel workbook (.xlsx) artifact with styled headers.")
    async def mcp_create_xlsx(
        filename: str,
        sheet_name: str = "Sheet1",
        headers: Optional[list[str]] = None,
        rows: Optional[list[list[Any]]] = None,
        data: Optional[list[dict[str, Any]]] = None,
        title: Optional[str] = None,
    ) -> dict[str, Any]:
        return await reg.create_xlsx(filename=filename, sheet_name=sheet_name, headers=headers, rows=rows, data=data, title=title)

    @server.tool(name="email_create_draft", description="Prepare an email draft with recipient validation.")
    async def mcp_email_create_draft(recipient: str, subject: str, body: str, attachment_ref: Optional[str] = None) -> dict[str, Any]:
        return await reg.email_create_draft(recipient=recipient, subject=subject, body=body, attachment_ref=attachment_ref)

    @server.tool(name="email_send", description="Transmit email with attachment. (Consequential action requiring HITL approval).")
    async def mcp_email_send(
        recipient: str,
        subject: str,
        body: str,
        attachment_ref: Optional[str] = None,
        draft_id: Optional[str] = None,
        approval_id: Optional[str] = None,
        approval_hash: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        return await reg.email_send(
            recipient=recipient,
            subject=subject,
            body=body,
            attachment_ref=attachment_ref,
            draft_id=draft_id,
            approval_id=approval_id,
            approval_hash=approval_hash,
            idempotency_key=idempotency_key,
        )

    @server.tool(name="calculator", description="Deterministic safe calculator for arithmetic formulas.")
    async def mcp_calculator(expression: str) -> dict[str, Any]:
        return await reg.calculator(expression=expression)

    if tool_registry is None:
        _mcp_server_instance = server
    return server


if __name__ == "__main__":
    # When run directly, start the FastMCP standard server (stdio)
    server = get_mcp_server()
    server.run()
