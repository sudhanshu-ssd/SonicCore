"""
server.py — FastAPI Control & Telemetry Plane for SonicCore.

Stage 7: Live Backend, Guest Document Upload, X-Ray WebSocket & Voice Signaling.

Architecture & Security Design:
  - Guest-Friendly Demo Access: Visitors can start sessions, upload company context docs,
    converse via REST/WebSocket/LiveKit, inspect live X-Ray telemetry, and download
    artifacts without mandatory OAuth registration (`guest_demo_user` fallback + scoped sessions).
  - Transactional Outbox Bridge: Registers an `"xray_events"` handler on TransactionalOutbox
    to broadcast every committed DB state transition reliably to `/ws/xray/{session_id}`.
  - Safe File Ingestion & Contained Downloads: Enforces size caps and extension allowlists
    on knowledge uploads, and serves generated `.docx`/`.xlsx` files strictly through
    ArtifactStore containment verification.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable
from contextlib import asynccontextmanager
import hashlib
import hmac
import io
import json
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any, Optional
import uuid

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except Exception:
    pass

import docx
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from artifactStore import ArtifactSecurityError, DEFAULT_ARTIFACT_DIR
from database import ArtifactORM, DocumentORM, RuntimeEventORM
from outbox import OutboxMessage
from runtimeOrchestrator import (
    ProactiveNotice,
    RuntimeConfig,
    SonicCoreRuntime,
    TurnOutcome,
    build_soniccore_runtime,
)
from voiceBridge import LiveKitVoiceBridge

logger = logging.getLogger("SonicCore.Server")

MAX_KNOWLEDGE_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB   #should we increase this 2 mb seems so small 
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".csv", ".json", ".log", ".docx", ".pdf"})


# ============================================================================
# 1. REQUEST / RESPONSE SCHEMAS
# ============================================================================

class SessionCreateRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, max_length=128)
    user_id: Optional[str] = Field(default=None, max_length=128)


class TurnRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=4000)
    was_interruption: bool = False
    user_id: Optional[str] = Field(default=None, max_length=128)
    client_turn_id: Optional[str] = Field(default=None, max_length=128)


class InterruptRequest(BaseModel):
    reason: str = Field(default="User interrupted active playback", max_length=256)


class ResetTaskScopeRequest(BaseModel):
    reason: str = Field(default="User reset active task scope", max_length=256)
    clear_context: bool = False


class ApprovalActionRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    decision: str = Field(..., min_length=4, max_length=16)


class CancelTaskRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    reason: str = Field(default="User cancelled task", max_length=256)


class KnowledgeQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(default="global", max_length=128)
    top_k: int = Field(default=3, ge=1, le=10)


class LiveKitTokenRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    participant_name: str = Field(default="visitor", max_length=128)
    auto_connect_agent: bool = True


# ============================================================================
# 2. REAL-TIME OUTBOX & SESSION WEBSOCKET HUB
# ============================================================================

class RealtimeEventHub:
    """Routes TransactionalOutbox `xray_events` and live notices to WebSocket clients."""

    def __init__(self, *, send_timeout_seconds: float = 2.0) -> None:
        self._xray_clients: dict[str, set[WebSocket]] = {}
        self._session_clients: dict[str, set[WebSocket]] = {}
        self._socket_locks: dict[WebSocket, asyncio.Lock] = {}
        self._send_timeout_seconds = max(0.1, send_timeout_seconds)
        self._lock = asyncio.Lock()

    async def register_xray(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._xray_clients.setdefault(session_id, set()).add(ws)
            self._socket_locks.setdefault(ws, asyncio.Lock())

    async def unregister_xray(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            peers = self._xray_clients.get(session_id)
            if peers is not None:
                peers.discard(ws)
                if not peers:
                    self._xray_clients.pop(session_id, None)
            self._cleanup_socket_lock_locked(ws)

    async def register_session(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._session_clients.setdefault(session_id, set()).add(ws)
            self._socket_locks.setdefault(ws, asyncio.Lock())

    async def unregister_session(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            peers = self._session_clients.get(session_id)
            if peers is not None:
                peers.discard(ws)
                if not peers:
                    self._session_clients.pop(session_id, None)
            self._cleanup_socket_lock_locked(ws)

    def _cleanup_socket_lock_locked(self, ws: WebSocket) -> None:
        still_used = any(ws in s for s in self._xray_clients.values()) or any(
            ws in s for s in self._session_clients.values()
        )
        if not still_used:
            self._socket_locks.pop(ws, None)

    async def send_ws_json(self, ws: WebSocket, message: dict[str, Any]) -> bool:
        """Serialized, bounded-timeout WebSocket JSON send."""
        async with self._lock:
            ws_lock = self._socket_locks.setdefault(ws, asyncio.Lock())
        try:
            async with ws_lock:
                await asyncio.wait_for(
                    ws.send_json(message),
                    timeout=self._send_timeout_seconds,
                )
            return True
        except Exception:
            return False

    async def _send_to_sockets(self, sockets: list[WebSocket], message: dict[str, Any]) -> list[WebSocket]:
        dead: list[WebSocket] = []
        for ws in sockets:
            ok = await self.send_ws_json(ws, message)
            if not ok:
                dead.append(ws)
        return dead   # are we just returning dead web sockets here?

    async def _retire_dead_sockets(self, dead: list[WebSocket]) -> None:
        for ws in dead:
            try:
                await asyncio.wait_for(ws.close(code=1011), timeout=0.25)
            except Exception:
                pass

    async def broadcast_xray(self, session_id: str, envelope: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._xray_clients.get(session_id, set())) + list(self._xray_clients.get("*", set()))
        if not targets:
            return
        dead = await self._send_to_sockets(targets, envelope)   # ok what is dead why are we using this , you gotta explain these 2 broadcast func to me 
        if dead:
            async with self._lock:
                for key in (session_id, "*"):
                    peers = self._xray_clients.get(key)
                    if peers:
                        for d in dead:
                            peers.discard(d)
                for d in dead:
                    self._cleanup_socket_lock_locked(d)
            await self._retire_dead_sockets(dead)

    async def broadcast_session(self, session_id: str, envelope: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._session_clients.get(session_id, set()))
        if not targets:
            return
        dead = await self._send_to_sockets(targets, envelope)
        if dead:
            async with self._lock:
                peers = self._session_clients.get(session_id)
                if peers:
                    for d in dead:
                        peers.discard(d) # ok is dead is data that couldnt be sent for some reson so we are discarding it ??or what what is peers.diiscard?
                for d in dead:
                    self._cleanup_socket_lock_locked(d)
            await self._retire_dead_sockets(dead)

    async def handle_outbox_message(self, msg: OutboxMessage) -> None:
        """TransactionalOutbox subscriber callback forwarding durable events to X-Ray UI."""
        envelope = {
            "source": "outbox",
            "outbox_id": msg.outbox_id,
            "session_id": msg.session_id,
            "aggregate_type": msg.aggregate_type,
            "aggregate_id": msg.aggregate_id,
            "event_type": msg.event_type,
            "payload": msg.payload,
            "idempotency_key": msg.idempotency_key,
            "attempts": msg.attempts,
            "created_at": msg.created_at,
        }
        await self.broadcast_xray(msg.session_id, envelope)

    async def handle_proactive_notice(self, notice: ProactiveNotice) -> None:
        """Forwards proactive agent prompts & task completions to active session sockets."""
        payload: dict[str, Any] = {
            "type": "proactive_notice",
            "session_id": notice.session_id,
            "turn_id": notice.turn_id,
            "conversation_revision": notice.conversation_revision,
            "notice_type": notice.notice_type,
            "spoken_text": notice.spoken_text,
            "task_id": notice.task_id,
            "artifact_id": notice.artifact_id,
            "created_at": notice.created_at,
        }
        if notice.approval_request is not None:
            payload["approval_request"] = {
                "approval_id": notice.approval_request.approval_id,
                "task_id": notice.approval_request.task_id,
                "action_name": notice.approval_request.action_name,
                "summary": notice.approval_request.summary,
                "expires_at": notice.approval_request.expires_at,
            }
        await self.broadcast_session(notice.session_id, payload)

    async def handle_voice_ui_event(self, session_id: str, payload: dict[str, Any]) -> None:
        """Forwards real-time voice transcripts and Talker chunks directly to `/ws/session`."""
        await self.broadcast_session(session_id, payload)


# ============================================================================
# 3. DOCUMENT EXTRACTION & SERIALIZATION HELPERS
# ============================================================================

def _extract_docx_text(raw_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(raw_bytes))
    parts: list[str] = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            parts.append(txt)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _extract_pdf_text(raw_bytes: bytes) -> str:
    try:
        import pypdf  # type: ignore[import-not-found]
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))  # now the million dollar qurstin of tabular data inpdf ??lol i meaan yeah rag is not the main part so yeah but how good is pdfreader ?
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except ImportError:
        raise HTTPException(
            status_code=415,
            detail="PDF parsing requires optional 'pypdf' dependency; please upload .txt, .md, or .docx.",
        )


async def _read_bounded_upload(uploaded: Any, max_bytes: int) -> bytes:
    """Streams an upload in 64KB chunks, failing fast before buffering oversized payloads."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await uploaded.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def extract_uploaded_text(filename: str, raw_bytes: bytes) -> str:
    """Safely extracts plain text from bounded uploaded knowledge documents."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_KNOWLEDGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds {MAX_KNOWLEDGE_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    ext = Path(filename or "document.txt").suffix.lower() or ".txt"
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )

    if ext == ".docx":
        text = await asyncio.to_thread(_extract_docx_text, raw_bytes)  # ??? to thread ??why thread and not bg task ?
    elif ext == ".pdf":
        text = await asyncio.to_thread(_extract_pdf_text, raw_bytes)
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="No readable text content found in uploaded document.")
    if ext == ".pdf" and len(cleaned) < 20:
        raise HTTPException(
            status_code=422,
            detail="PDF yielded insufficient readable text; scanned image PDFs require OCR before indexing.",
        )
    return cleaned


def _serialize_turn_outcome(outcome: TurnOutcome) -> dict[str, Any]:
    return {
        "session_id": outcome.session_id,
        "turn_id": outcome.turn_id,
        "conversation_revision": outcome.conversation_revision,
        "decision_type": outcome.decision.decision_type.value if outcome.decision else None,
        "spoken_text": outcome.spoken_text,
        "stale_dropped": outcome.stale_dropped,
        "was_interrupted": outcome.was_interrupted,
        "superseded_task_ids": list(outcome.superseded_task_ids),
        "latency_ms": round(outcome.latency_ms, 2),
        "created_task": (
            {
                "task_id": outcome.created_task.task_id,
                "tool_name": outcome.created_task.tool_name,
                "status": outcome.created_task.status.value,
                "intent_summary": outcome.created_task.intent_summary,
                "conversation_revision": outcome.created_task.conversation_revision,
            }
            if outcome.created_task
            else None
        ),
        "cancelled_task_id": outcome.cancelled_task.task_id if outcome.cancelled_task else None,
        "approval_result_status": outcome.approval_result.status.value if outcome.approval_result else None,
        "rag": (
            {
                "hits": len(outcome.rag_result.passages),
                "latency_ms": round(outcome.rag_result.latency_ms, 2),
                "skipped_by_gate": outcome.rag_result.skipped_by_gate,
                "timed_out": outcome.rag_result.timed_out,
                "cache_hit": outcome.rag_result.cache_hit,
            }
            if outcome.rag_result
            else None
        ),
    }


def _resolve_user_id(request_user_id: Optional[str], header_user_id: Optional[str]) -> str:
    candidate = (request_user_id or header_user_id or "").strip()
    return candidate or "guest_demo_user"


# ============================================================================
# 4. FASTAPI APPLICATION FACTORY
# ============================================================================

def create_app(
    *,
    database_url: Optional[str] = None,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    offline_mode: bool = False,
    outbox_poll_interval: float = 0.05,
    runtime_config: Optional[RuntimeConfig] = None,
    runtime_factory: Optional[Callable[[], SonicCoreRuntime]] = None,
    auth_secret: Optional[str] = None,
    operator_token: Optional[str] = None,
) -> FastAPI:
    """Creates and configures the SonicCore FastAPI application."""
    hub = RealtimeEventHub()
    resolved_secret = (
        (auth_secret or os.getenv("SONICCORE_AUTH_SECRET") or "").strip().encode("utf-8")
        or secrets.token_bytes(32)
    )
    resolved_operator_token = (
        (operator_token or os.getenv("SONICCORE_OPERATOR_TOKEN") or "").strip()
        or secrets.token_urlsafe(24)
    )

    def _sign_session_token(session_id: str, user_id: str) -> str:
        payload = {
            "sid": session_id,
            "uid": user_id,
            "iat": int(time.time()),
        }
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(resolved_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def _verify_session_token(token: Optional[str]) -> Optional[dict[str, Any]]:
        if not token or "." not in token:
            return None
        b64, sig = token.split(".", 1)
        if not b64 or not sig:
            return None
        expected_sig = hmac.new(resolved_secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        try:
            padded = b64 + ("=" * (-len(b64) % 4))
            decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(decoded, dict) or not isinstance(decoded.get("sid"), str):
            return None
        iat = decoded.get("iat")
        if not isinstance(iat, (int, float)) or (time.time() - float(iat)) > 604800:
            return None
        return decoded

    def _extract_bearer_token(headers: Any) -> Optional[str]:
        auth_header = headers.get("Authorization") or headers.get("authorization") or ""
        if isinstance(auth_header, str) and auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip() or None
        return None

    def _is_operator(headers: Any, query_params: Any) -> bool:
        candidates = [
            headers.get("X-Operator-Token") or headers.get("x-operator-token"),
            query_params.get("operator_token") if query_params is not None else None,
            _extract_bearer_token(headers),
        ]
        for cand in candidates:
            if isinstance(cand, str) and cand.strip() and hmac.compare_digest(cand.strip(), resolved_operator_token):
                return True
        return False

    def _get_session_claims(headers: Any, query_params: Any) -> Optional[dict[str, Any]]:
        candidates = [
            headers.get("X-Session-Token") or headers.get("x-session-token"),
            _extract_bearer_token(headers),
            query_params.get("token") if query_params is not None else None,
        ]
        for cand in candidates:
            if isinstance(cand, str) and cand.strip():
                claims = _verify_session_token(cand.strip())
                if claims is not None:
                    return claims
        return None

    def _authorize_session_status(session_id: str, headers: Any, query_params: Any) -> tuple[bool, int]:
        if _is_operator(headers, query_params):
            return True, 200
        claims = _get_session_claims(headers, query_params)
        if claims is None:
            return False, 401
        if claims.get("sid") != session_id:
            return False, 403
        return True, 200

    def _require_session_auth(session_id: str, request: Request) -> None:
        ok, code = _authorize_session_status(session_id, request.headers, request.query_params)
        if not ok:
            detail = "Invalid or missing session token." if code == 401 else "Token is not authorized for this session."
            raise HTTPException(status_code=code, detail=detail)

    def _require_operator_auth(request: Request) -> None:
        if not _is_operator(request.headers, request.query_params):
            raise HTTPException(status_code=403, detail="Operator credentials required.")

    def _require_any_authenticated_caller(request: Request) -> None:
        if _is_operator(request.headers, request.query_params):
            return
        if _get_session_claims(request.headers, request.query_params) is not None:
            return
        raise HTTPException(status_code=401, detail="Valid session or operator token required.")

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        resolved_offline = offline_mode or (
            os.getenv("SONICCORE_OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes"}
        )
        if runtime_factory is not None:
            rt = runtime_factory()
        else:
            rt = build_soniccore_runtime(
                database_url=database_url,
                artifact_dir=artifact_dir,
                offline_mode=resolved_offline,
                runtime_config=runtime_config,
            )
        rt.outbox.poll_interval_seconds = max(0.05, outbox_poll_interval)
        rt.outbox.register_handler("xray_events", hub.handle_outbox_message)
        rt.orchestrator.add_proactive_listener(hub.handle_proactive_notice)
        rt.orchestrator.add_voice_ui_listener(hub.handle_voice_ui_event)
        await rt.start(start_outbox_relay=True)

        fastapi_app.state.runtime = rt   #hmm what ?fastapi app has runtime or hub method ,or what ?? what are these 2 line what do they do and how and why
        fastapi_app.state.hub = hub
        fastapi_app.state.operator_token = resolved_operator_token
        fastapi_app.state.ack_client_turns = {}
        voice_bridge = LiveKitVoiceBridge(rt)
        fastapi_app.state.voice_bridge = voice_bridge
        voice_prewarm_task: Optional[asyncio.Task[None]] = None
        if voice_bridge.is_configured():
            voice_prewarm_task = asyncio.create_task(
                voice_bridge.prewarm(),
                name="soniccore-voice-prewarm",
            )
        try:
            yield  # what and why
        finally:
            if voice_prewarm_task is not None and not voice_prewarm_task.done():
                voice_prewarm_task.cancel()
                await asyncio.gather(voice_prewarm_task, return_exceptions=True)
            await voice_bridge.aclose()
            await rt.aclose()

    app = FastAPI(
        title="SonicCore Runtime API",
        description="Interruption-Safe Voice Agent Execution Runtime & Live X-Ray Control Plane",
        version="0.7.0",
        lifespan=lifespan,
    )

    raw_origins = os.getenv("SONICCORE_CORS_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False if cors_origins == ["*"] else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_runtime(req_app: FastAPI) -> SonicCoreRuntime:
        rt: Optional[SonicCoreRuntime] = getattr(req_app.state, "runtime", None)
        if rt is None:
            raise HTTPException(status_code=503, detail="SonicCore runtime not initialized.")
        return rt

    # ------------------------------------------------------------------------
    # Health & Diagnostics
    # ------------------------------------------------------------------------

    @app.get("/health")
    async def health_check() -> dict[str, Any]:
        rt = _get_runtime(app)
        return {
            "status": "ok",
            "database_dialect": "postgres" if rt.db.is_postgres else "sqlite",
            "pgvector_enabled": rt.db.has_pgvector,
            "postgres_fts_enabled": rt.db.has_postgres_fts,
            "embedding_provider": type(rt.knowledge_service.embedding_provider).__name__,
            "email_provider": type(rt.tool_registry.email_provider).__name__,
            "active_sessions": len(rt.orchestrator._sessions),
            "outbox_running": rt.outbox._worker_task is not None and not rt.outbox._worker_task.done(),
        }

    # ------------------------------------------------------------------------
    # Session & Conversational Turns
    # ------------------------------------------------------------------------

    @app.post("/api/sessions")
    async def create_session(payload: SessionCreateRequest, request: Request) -> dict[str, Any]:
        rt = _get_runtime(app)
        requested_sid = (payload.session_id or "").strip() or None
        if requested_sid is not None:
            exists_in_mem = rt.orchestrator.get_session(requested_sid) is not None
            exists_in_db = (await rt.runtime_repo.get_session(requested_sid)) is not None
            if exists_in_mem or exists_in_db:
                ok, code = _authorize_session_status(requested_sid, request.headers, request.query_params)
                if not ok:
                    raise HTTPException(
                        status_code=403 if code in (401, 403) else code,
                        detail=f"Session '{requested_sid}' already exists; valid session token required.",
                    )

        uid = _resolve_user_id(payload.user_id, request.headers.get("X-User-Id"))
        state = await rt.orchestrator.create_or_load_session(requested_sid, user_id=uid)
        snap = await rt.orchestrator.get_session_snapshot_dict(state.session_id)
        result = snap or {"session_id": state.session_id, "user_id": state.user_id}
        result["session_token"] = _sign_session_token(state.session_id, state.user_id)
        return result

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        rt = _get_runtime(app)
        snap = await rt.orchestrator.get_session_snapshot_dict(session_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

        async with rt.db.session() as db_session:
            art_rows = (
                await db_session.execute(
                    select(ArtifactORM)
                    .where(ArtifactORM.session_id == session_id)
                    .order_by(ArtifactORM.created_at.desc())
                )
            ).scalars().all()
            snap["artifacts"] = [
                {
                    "artifact_id": a.artifact_id,
                    "filename": a.filename,
                    "mime_type": a.mime_type,
                    "file_size_bytes": a.file_size_bytes,
                    "task_id": a.task_id,
                    "created_at": a.created_at,
                }
                for a in art_rows
            ]
            doc_rows = (
                await db_session.execute(
                    select(DocumentORM)
                    .where(DocumentORM.scope_session_id == session_id)
                    .order_by(DocumentORM.created_at.desc())
                )
            ).scalars().all()
            snap["documents"] = [
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "scope_session_id": d.scope_session_id,
                    "chunk_count": d.chunk_count,
                    "deduplicated": False,
                }
                for d in doc_rows
            ]
        ack_map: dict[str, list[str]] = getattr(app.state, "ack_client_turns", {})
        snap["acknowledged_client_turn_ids"] = list(ack_map.get(session_id, ()))
        return snap

    @app.get("/api/sessions/{session_id}/events")
    async def get_session_events(
        session_id: str,
        request: Request,
        limit: int = 100,
        since_sequence: int = 0,
    ) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        rt = _get_runtime(app)
        bounded_limit = max(1, min(limit, 500))
        min_seq = max(0, since_sequence)
        async with rt.db.session() as db_session:
            rows = (
                await db_session.execute(
                    select(RuntimeEventORM)
                    .where(
                        RuntimeEventORM.session_id == session_id,
                        RuntimeEventORM.event_sequence > min_seq,
                    )
                    .order_by(RuntimeEventORM.event_sequence.asc())
                    .limit(bounded_limit)
                )
            ).scalars().all()
        return {
            "session_id": session_id,
            "count": len(rows),
            "events": [
                {
                    "event_id": r.event_id,
                    "sequence": r.event_sequence,
                    "event_type": r.event_type,
                    "turn_id": r.turn_id,
                    "conversation_revision": r.conversation_revision,
                    "task_id": r.task_id,
                    "payload": dict(r.payload_json or {}),
                    "occurred_at": r.occurred_at,
                }
                for r in rows
            ],
        }

    def _record_ack_client_turn(session_id: str, client_turn_id: Optional[str]) -> Optional[str]:
        clean = (client_turn_id or "").strip()[:128]
        if not clean:
            return None
        ack_map: dict[str, list[str]] = getattr(app.state, "ack_client_turns", {})
        items = ack_map.setdefault(session_id, [])
        if clean not in items:
            items.append(clean)
            if len(items) > 100:
                del items[:-100]
        return clean

    @app.post("/api/sessions/{session_id}/turn")
    async def submit_turn(session_id: str, payload: TurnRequest, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        rt = _get_runtime(app)
        clean_ctid = _record_ack_client_turn(session_id, payload.client_turn_id)
        outcome = await rt.orchestrator.process_turn(
            session_id=session_id,
            transcript=payload.transcript,
            was_interruption=payload.was_interruption,
        )
        serialized = _serialize_turn_outcome(outcome)
        if clean_ctid is not None:
            serialized["client_turn_id"] = clean_ctid
        return serialized

    @app.post("/api/sessions/{session_id}/interrupt")
    async def interrupt_output(session_id: str, payload: InterruptRequest, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        rt = _get_runtime(app)
        gen_id = await rt.orchestrator.interrupt_output(session_id, reason=payload.reason)
        snap = await rt.orchestrator.get_session_snapshot_dict(session_id)
        return {
            "session_id": session_id,
            "generation_id": gen_id,
            "conversation_revision": snap["conversation_revision"] if snap else 0,
            "superseded_task_ids": [],
        }

    @app.post("/api/sessions/{session_id}/reset")
    async def reset_task_scope(session_id: str, payload: ResetTaskScopeRequest, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        rt = _get_runtime(app)
        superseded = await rt.orchestrator.reset_task_scope(
            session_id,
            reason=payload.reason,
            clear_context=payload.clear_context,
        )
        snap = await rt.orchestrator.get_session_snapshot_dict(session_id)
        return {
            "session_id": session_id,
            "conversation_revision": snap["conversation_revision"] if snap else 0,
            "clear_context": payload.clear_context,
            "superseded_task_ids": [t.task_id for t in superseded],
        }

    # ------------------------------------------------------------------------
    # HITL Approvals & Task Cancellation
    # ------------------------------------------------------------------------

    @app.post("/api/approvals/{approval_id}")
    async def resolve_approval(
        approval_id: str,
        payload: ApprovalActionRequest,
        request: Request,
    ) -> dict[str, Any]:
        _require_session_auth(payload.session_id, request)
        rt = _get_runtime(app)
        try:
            res = await rt.orchestrator.resolve_approval(
                session_id=payload.session_id,
                approval_id=approval_id,
                decision=payload.decision,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {
            "approval_id": approval_id,
            "task_id": res.task_id,
            "status": res.status.value,
            "receipt": {
                "tool_call_id": res.receipt.tool_call_id,
                "tool_name": res.receipt.tool_name,
                "summary": res.receipt.summary,
                "success": res.receipt.success,
                "output_ref": res.receipt.output_ref,
            },
            "output": res.output,
        }

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(
        task_id: str,
        payload: CancelTaskRequest,
        request: Request,
    ) -> dict[str, Any]:
        _require_session_auth(payload.session_id, request)
        rt = _get_runtime(app)
        cancelled = await rt.orchestrator.cancel_task(
            session_id=payload.session_id,
            task_id=task_id,
            reason=payload.reason,
        )
        if cancelled is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return {
            "task_id": cancelled.task_id,
            "status": cancelled.status.value,
            "error": cancelled.error,
        }

    # ------------------------------------------------------------------------
    # Hybrid RAG Knowledge Upload & Query
    # ------------------------------------------------------------------------

    @app.post("/api/knowledge/upload")
    async def upload_knowledge(request: Request) -> dict[str, Any]:
        """Accepts multipart file upload (.txt/.md/.docx/.pdf) OR JSON text payload."""
        rt = _get_runtime(app)
        content_type = (request.headers.get("content-type") or "").lower()

        if "multipart/form-data" in content_type:
            form = await request.form()
            try:
                uploaded = form.get("file")
                scope = str(form.get("scope_session_id") or "global").strip() or "global"
                if scope == "global":
                    _require_operator_auth(request)
                else:
                    _require_session_auth(scope, request)
                raw_title = str(form.get("title") or "").strip()

                if uploaded is not None and hasattr(uploaded, "read"):
                    filename = getattr(uploaded, "filename", None) or "upload.txt"
                    raw_bytes = await _read_bounded_upload(uploaded, MAX_KNOWLEDGE_UPLOAD_BYTES)
                    text_content = await extract_uploaded_text(filename, raw_bytes)
                    title = raw_title or Path(filename).stem
                    source_type = "upload"
                else:
                    text_content = str(form.get("content") or "").strip()
                    if not text_content:
                        raise HTTPException(status_code=400, detail="Provide either 'file' or 'content' text.")
                    if len(text_content.encode("utf-8")) > MAX_KNOWLEDGE_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded content exceeds {MAX_KNOWLEDGE_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                        )
                    title = raw_title or "Visitor Knowledge Note"
                    source_type = "text"
            finally:
                await form.close()
        else:
            raw_body = await request.body()
            if len(raw_body) > MAX_KNOWLEDGE_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Request body exceeds {MAX_KNOWLEDGE_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                )
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                raise HTTPException(status_code=400, detail="Expected multipart form upload or JSON body.")
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")
            scope = str(body.get("scope_session_id") or "global").strip() or "global"
            if scope == "global":
                _require_operator_auth(request)
            else:
                _require_session_auth(scope, request)
            title = str(body.get("title") or "").strip() or "Visitor Knowledge Note"
            text_content = str(body.get("content") or "").strip()
            source_type = str(body.get("source_type") or "upload").strip() or "upload"
            if not text_content:
                raise HTTPException(status_code=400, detail="Field 'content' cannot be empty.")

        summary = await rt.knowledge_service.ingest_document(
            title=title,
            content=text_content,
            scope_session_id=scope,
            source_type=source_type,
        )
        return {
            "doc_id": summary.doc_id,
            "title": summary.title,
            "scope_session_id": summary.scope_session_id,
            "chunk_count": summary.chunk_count,
            "deduplicated": summary.deduplicated,
        }

    @app.post("/api/knowledge/query")
    async def query_knowledge(payload: KnowledgeQueryRequest, request: Request) -> dict[str, Any]:
        if payload.session_id == "global":
            _require_any_authenticated_caller(request)
        else:
            _require_session_auth(payload.session_id, request)
        rt = _get_runtime(app)
        res = await rt.knowledge_service.retrieve(
            query=payload.query,
            session_id=payload.session_id,
            top_k=payload.top_k,
            timeout_seconds=2.0,
        )
        return {
            "passages": res.passages,
            "latency_ms": round(res.latency_ms, 2),
            "skipped_by_gate": res.skipped_by_gate,
            "timed_out": res.timed_out,
            "cache_hit": res.cache_hit,
            "filtered_count": res.filtered_count,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "rrf_score": round(c.rrf_score, 4),
                    "dense_score": round(c.dense_score, 4),
                    "bm25_score": round(c.bm25_score, 4),
                    "scope_session_id": c.scope_session_id,
                }
                for c in res.chunks
            ],
        }

    # ------------------------------------------------------------------------
    # Contained Artifact Download
    # ------------------------------------------------------------------------

    @app.get("/api/artifacts/{artifact_id}")
    async def download_artifact(artifact_id: str, request: Request) -> FileResponse:
        rt = _get_runtime(app)
        store = rt.tool_registry.artifact_store
        db_row = await rt.runtime_repo.get_artifact(artifact_id)
        if db_row is not None:
            _require_session_auth(db_row.session_id, request)
            resolved_path = Path(db_row.storage_path).resolve()
            filename = db_row.filename
            mime_type = db_row.mime_type
        else:
            rec = store.get_artifact(artifact_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Artifact '{artifact_id}' not found.")
            _require_operator_auth(request)
            resolved_path = rec.file_path.resolve()
            filename = rec.filename
            mime_type = rec.mime_type

        try:
            store._verify_containment(resolved_path)
        except ArtifactSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

        if not resolved_path.exists():
            raise HTTPException(status_code=404, detail=f"Artifact file missing on disk for '{artifact_id}'.")

        return FileResponse(
            path=str(resolved_path),
            filename=filename,
            media_type=mime_type,
        )

    # ------------------------------------------------------------------------
    # Outbox Dead-Letter Operations (Operator Only)
    # ------------------------------------------------------------------------

    @app.get("/api/outbox/dead-letters")
    async def list_dead_letters(request: Request, limit: int = 50) -> dict[str, Any]:
        _require_operator_auth(request)
        rt = _get_runtime(app)
        rows = await rt.outbox.list_dead_letters(limit=max(1, min(limit, 200)))
        return {
            "count": len(rows),
            "dead_letters": [
                {
                    "outbox_id": r.outbox_id,
                    "session_id": r.session_id,
                    "event_type": r.event_type,
                    "attempts": r.attempts,
                    "last_error": r.last_error,
                    "failure_history": list(r.failure_history_json or []),
                }
                for r in rows
            ],
        }

    @app.post("/api/outbox/dead-letters/{outbox_id}/requeue")
    async def requeue_dead_letter(
        outbox_id: str,
        request: Request,
        operator: str = "demo_operator",
    ) -> dict[str, Any]:
        _require_operator_auth(request)
        rt = _get_runtime(app)
        ok = await rt.outbox.requeue_dead_letter(outbox_id, requested_by=operator)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Dead-letter '{outbox_id}' not found.")
        return {"outbox_id": outbox_id, "requeued": True, "requested_by": operator}

    # ------------------------------------------------------------------------
    # LiveKit WebRTC Token Helper
    # ------------------------------------------------------------------------

    @app.post("/api/livekit/token")
    async def create_livekit_token(payload: LiveKitTokenRequest, request: Request) -> dict[str, Any]:
        _require_session_auth(payload.session_id, request)
        lk_url = os.getenv("LIVEKIT_URL", "").strip()
        lk_key = os.getenv("LIVEKIT_API_KEY", "").strip()
        lk_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
        if not lk_url or not lk_key or not lk_secret:
            raise HTTPException(
                status_code=503,
                detail="LiveKit signaling not configured (set LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET).",
            )
        from livekit import api  # Imported lazily cleanly

        identity = f"{payload.participant_name}_{uuid.uuid4().hex[:6]}"
        token = (
            api.AccessToken(lk_key, lk_secret)
            .with_identity(identity)
            .with_grants(api.VideoGrants(room_join=True, room=payload.session_id))
            .to_jwt()
        )
        voice_connected = False
        voice_error: Optional[str] = None
        bridge: Optional[LiveKitVoiceBridge] = getattr(app.state, "voice_bridge", None)
        if payload.auto_connect_agent and bridge is not None:
            try:
                await bridge.ensure_session_voice(payload.session_id, force_refresh=True)
                voice_connected = True
            except Exception as exc:
                voice_error = str(exc)
                logger.warning("LiveKit agent auto-join failed for %s: %s", payload.session_id, exc)

        return {
            "livekit_url": lk_url,
            "room": payload.session_id,
            "identity": identity,
            "token": token,
            "agent_connected": voice_connected,
            "agent_error": voice_error,
        }

    @app.post("/api/livekit/{session_id}/disconnect")
    async def disconnect_livekit_agent(session_id: str, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        bridge: Optional[LiveKitVoiceBridge] = getattr(app.state, "voice_bridge", None)
        disconnected = await bridge.disconnect_session(session_id) if bridge is not None else False
        return {"session_id": session_id, "disconnected": disconnected}

    @app.get("/api/livekit/{session_id}/status")
    async def get_livekit_voice_status(session_id: str, request: Request) -> dict[str, Any]:
        _require_session_auth(session_id, request)
        bridge: Optional[LiveKitVoiceBridge] = getattr(app.state, "voice_bridge", None)
        if bridge is None:
            return {
                "session_id": session_id,
                "agent_connected": False,
                "outbound_ready": False,
                "mic_subscribed": False,
                "pipeline_streaming": False,
                "voice_ready": False,
            }
        return bridge.get_session_voice_status(session_id)

    # ------------------------------------------------------------------------
    # Live WebSocket Endpoints (/ws/session/{session_id} & /ws/xray/{session_id})
    # ------------------------------------------------------------------------

    @app.websocket("/ws/xray/{session_id}")
    async def xray_session_ws(websocket: WebSocket, session_id: str) -> None:
        ok, code = _authorize_session_status(session_id, websocket.headers, websocket.query_params)
        if not ok:
            await websocket.close(code=4403 if code == 403 else 4401)
            return
        await websocket.accept()
        await hub.register_xray(session_id, websocket)
        try:
            await hub.send_ws_json(
                websocket,
                {
                    "type": "xray_connected",
                    "session_id": session_id,
                    "connected_at": time.time(),
                },
            )
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict) and str(msg.get("type") or "").strip().lower() == "ping":
                        await hub.send_ws_json(websocket, {"type": "pong", "ts": time.time()})
                except Exception:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            await hub.unregister_xray(session_id, websocket)

    @app.websocket("/ws/xray")
    async def xray_global_ws(websocket: WebSocket) -> None:
        if not _is_operator(websocket.headers, websocket.query_params):
            await websocket.close(code=4403)
            return
        await websocket.accept()
        await hub.register_xray("*", websocket)
        try:
            await hub.send_ws_json(
                websocket,
                {
                    "type": "xray_connected",
                    "session_id": "*",
                    "connected_at": time.time(),
                },
            )
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict) and str(msg.get("type") or "").strip().lower() == "ping":
                        await hub.send_ws_json(websocket, {"type": "pong", "ts": time.time()})
                except Exception:
                    pass
        except WebSocketDisconnect:
            pass
        finally:
            await hub.unregister_xray("*", websocket)

    @app.websocket("/ws/session/{session_id}")
    async def interactive_session_ws(websocket: WebSocket, session_id: str) -> None:
        ok, code = _authorize_session_status(session_id, websocket.headers, websocket.query_params)
        if not ok:
            await websocket.close(code=4403 if code == 403 else 4401)
            return
        rt = _get_runtime(app)
        await websocket.accept()
        await hub.register_session(session_id, websocket)

        await rt.orchestrator.create_or_load_session(session_id)
        snap = await rt.orchestrator.get_session_snapshot_dict(session_id)
        if snap is not None:
            ack_map: dict[str, list[str]] = getattr(app.state, "ack_client_turns", {})
            snap["acknowledged_client_turn_ids"] = list(ack_map.get(session_id, ()))
        await hub.send_ws_json(websocket, {"type": "session_snapshot", "snapshot": snap})

        async def _stream_delta(delta: str) -> None:
            await hub.send_ws_json(
                websocket,
                {
                    "type": "speech_chunk",
                    "session_id": session_id,
                    "delta": delta,
                },
            )

        active_ws_turns: set[asyncio.Task[None]] = set()

        async def _run_ws_turn(
            transcript: str,
            was_interruption: bool,
            client_turn_id: Optional[str],
        ) -> None:
            try:
                outcome = await rt.orchestrator.process_turn(
                    session_id=session_id,
                    transcript=transcript,
                    was_interruption=was_interruption,
                    on_speech_chunk=_stream_delta,
                )
                serialized = _serialize_turn_outcome(outcome)
                if client_turn_id is not None:
                    serialized["client_turn_id"] = client_turn_id
                await hub.send_ws_json(
                    websocket,
                    {
                        "type": "turn_outcome",
                        "outcome": serialized,
                    },
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("WebSocket turn execution failed for %s: %s", session_id, exc)
                await hub.send_ws_json(websocket, {"type": "error", "error": str(exc)})

        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    frame = json.loads(raw_text)
                except Exception:
                    await hub.send_ws_json(websocket, {"type": "error", "error": "Invalid JSON frame."})
                    continue
                if not isinstance(frame, dict):
                    await hub.send_ws_json(websocket, {"type": "error", "error": "Frame must be a JSON object."})
                    continue
                msg_type = str(frame.get("type") or "").strip().lower()

                if msg_type == "ping":
                    await hub.send_ws_json(websocket, {"type": "pong", "ts": time.time()})

                elif msg_type == "turn":
                    transcript = str(frame.get("transcript") or "").strip()
                    if not transcript:
                        await hub.send_ws_json(websocket, {"type": "error", "error": "Empty transcript."})
                        continue
                    raw_ctid = frame.get("client_turn_id")
                    clean_ctid = _record_ack_client_turn(
                        session_id,
                        str(raw_ctid) if isinstance(raw_ctid, str) else None,
                    )
                    if clean_ctid is not None:
                        await hub.send_ws_json(
                            websocket,
                            {"type": "turn_ack", "client_turn_id": clean_ctid},
                        )
                    t = asyncio.create_task(
                        _run_ws_turn(transcript, bool(frame.get("was_interruption", False)), clean_ctid),
                        name=f"ws-turn-{session_id}",
                    )
                    active_ws_turns.add(t)
                    t.add_done_callback(active_ws_turns.discard)

                elif msg_type == "interrupt":
                    try:
                        reason = str(frame.get("reason") or "Client requested output interrupt")
                        gen_id = await rt.orchestrator.interrupt_output(session_id, reason=reason)
                        await hub.send_ws_json(
                            websocket,
                            {
                                "type": "interrupted",
                                "generation_id": gen_id,
                            },
                        )
                    except Exception as exc:
                        await hub.send_ws_json(websocket, {"type": "error", "error": str(exc)})

                elif msg_type == "reset":
                    try:
                        reason = str(frame.get("reason") or "Client requested task scope reset")
                        clear_ctx = bool(frame.get("clear_context", False))
                        superseded = await rt.orchestrator.reset_task_scope(
                            session_id,
                            reason=reason,
                            clear_context=clear_ctx,
                        )
                        await hub.send_ws_json(
                            websocket,
                            {
                                "type": "reset_completed",
                                "clear_context": clear_ctx,
                                "superseded_task_ids": [t.task_id for t in superseded],
                            },
                        )
                    except Exception as exc:
                        await hub.send_ws_json(websocket, {"type": "error", "error": str(exc)})

                elif msg_type == "approval":
                    try:
                        app_id = str(frame.get("approval_id") or "").strip()
                        decision = str(frame.get("decision") or "").strip()
                        res = await rt.orchestrator.resolve_approval(session_id, app_id, decision)
                        await hub.send_ws_json(
                            websocket,
                            {
                                "type": "approval_resolved",
                                "approval_id": app_id,
                                "task_id": res.task_id,
                                "status": res.status.value,
                            },
                        )
                    except Exception as exc:
                        await hub.send_ws_json(websocket, {"type": "error", "error": str(exc)})

                elif msg_type == "cancel_task":
                    try:
                        task_id = str(frame.get("task_id") or "").strip()
                        reason = str(frame.get("reason") or "Client cancelled task")
                        cancelled = await rt.orchestrator.cancel_task(session_id, task_id, reason=reason)
                        await hub.send_ws_json(
                            websocket,
                            {
                                "type": "task_cancelled",
                                "task_id": task_id,
                                "status": cancelled.status.value if cancelled else "NOT_FOUND",
                            },
                        )
                    except Exception as exc:
                        await hub.send_ws_json(websocket, {"type": "error", "error": str(exc)})

                else:
                    await hub.send_ws_json(
                        websocket,
                        {"type": "error", "error": f"Unknown message type: {msg_type!r}"},
                    )

        except WebSocketDisconnect:
            pass
        finally:
            for t in list(active_ws_turns):
                if not t.done():
                    t.cancel()
            if active_ws_turns:
                await asyncio.gather(*list(active_ws_turns), return_exceptions=True)
            await hub.unregister_session(session_id, websocket)

    # Serve compiled Stage 8 Mission Control UI when built (`npm --prefix frontend run build`)
    dist_dir = Path(__file__).resolve().parent / "frontend" / "dist"
    index_html = dist_dir / "index.html"
    if index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/")
        async def serve_frontend_index() -> FileResponse:
            return FileResponse(str(index_html))

    return app


app = create_app()
# ok  1 confusion our backend uses webrtc but why web sockets here ??like tell me where are we using websockets and where are we using webrtc , and isnt webrtc faster ?so what to do ????