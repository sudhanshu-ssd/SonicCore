"""
database.py — Async Database Engine, Session Management, and Relational + Vector Schema for SonicCore.

Stage 6: Persistence & Reliability Plane.

Design & Architectural Guarantees:
  1. Unified PostgreSQL 16 + SQLite Portability:
     Supports production PostgreSQL (`postgresql+asyncpg://...`) with connection pooling,
     pgvector + GIN full-text extensions, AND zero-config async SQLite (`sqlite+aiosqlite://...`)
     for deterministic offline unit/integration testing using the exact same ORM models.
  2. Double-Precision Timestamps:
     Uses IEEE 754 64-bit `Double` for UTC epoch timestamps so Postgres never truncates
     timestamp precision like 32-bit `REAL` would.
  3. Complete Audit & Idempotency Schema:
     Persists sessions, messages, tasks, approvals, persistent `tool_executions`
     (unique `idempotency_key` + external provider reference), `tool_receipts`,
     `artifacts`, `runtime_events`, `outbox_events`, `memories`, and Hybrid RAG
     (`documents` + `document_chunks`).
  4. Safe Transaction Boundaries:
     Audio egress never blocks on DB writes; `DatabaseManager.session()` commits cleanly
     on success and rolls back automatically on exceptions.
"""
# what is GIN with pgvector ?


from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import asyncio
import logging
import os
import time
import uuid
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Double,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.pool import NullPool, StaticPool

logger = logging.getLogger("SonicCore.Database")

DEFAULT_DATABASE_URL = "sqlite+aiosqlite:///./soniccore.db"  


# ============================================================================
# 1. DECLARATIVE BASE & ORM MODELS
# ============================================================================

class Base(DeclarativeBase):
    """Base class for all SonicCore persistent entities."""


class SessionORM(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True, default="guest_demo_user")
    conversation_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    turn_id: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rolling_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    started_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    ended_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)


class MessageORM(Base):
    __tablename__ = "messages"

    message_id: Mapped[str] = mapped_column(String(128), primary_key=True, default=lambda: f"msg_{uuid.uuid4().hex[:12]}")
    session_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    turn_id: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    was_interrupted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)


class TaskORM(Base):
    __tablename__ = "tasks"

    task_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True
    )
    turn_id: Mapped[int] = mapped_column(Integer, nullable=False)
    conversation_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    intent_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    arguments_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    started_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    completed_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)


class ApprovalORM(Base):
    __tablename__ = "approvals"

    approval_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)   #why isnt this foreign key here 
    conversation_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    action_name: Mapped[str] = mapped_column(String(128), nullable=False)
    parameters_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    action_arguments_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING", index=True)
    claim_idempotency_key: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    denial_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    expires_at: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    claimed_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)


class ToolExecutionORM(Base):
    """Persistent idempotency & crash-recovery ledger for consequential and stateful tools."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_tool_executions_idempotency_key"),
    )

    execution_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"execrec_{uuid.uuid4().hex[:12]}"
    )
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    arguments_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    task_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    approval_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="DISPATCHING", index=True)
    started_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    completed_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    external_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    external_provider_reference: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)   
    result_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reconciliation_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict) #what this + above 4 lines of column what all those ??


class ToolReceiptORM(Base):
    __tablename__ = "tool_receipts"

    receipt_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"rcpt_{uuid.uuid4().hex[:12]}"
    )
    tool_call_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    task_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    output_ref: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)


class ArtifactORM(Base):
    __tablename__ = "artifacts"

    artifact_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    task_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(256), nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_checksum: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)


class RuntimeEventORM(Base):
    __tablename__ = "runtime_events"

    event_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"evt_{uuid.uuid4().hex[:12]}"
    )
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    event_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=0)   # sequence???why?nd what?
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    turn_id: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    conversation_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    task_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    occurred_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)


class OutboxEventORM(Base):  #wow you gtg tell me about all these new columns and their purpose
    """Transactional Outbox table ensuring atomic state + event emission without dual-write races."""

    __tablename__ = "outbox_events"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_outbox_events_idempotency_key"),
        Index("ix_outbox_pending_schedule", "status", "next_attempt_at", "locked_until"),
    )

    outbox_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"outbox_{uuid.uuid4().hex[:12]}"
    )
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    aggregate_type: Mapped[str] = mapped_column(String(64), nullable=False)
    aggregate_id: Mapped[str] = mapped_column(String(128), nullable=False)
    destination_topic: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING", index=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    next_attempt_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    locked_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    claim_token: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    locked_until: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    failure_history_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    requeued_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    last_requeued_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)
    dispatched_at: Mapped[Optional[float]] = mapped_column(Double, nullable=True)


class MemoryORM(Base):
    __tablename__ = "memories"

    memory_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"mem_{uuid.uuid4().hex[:12]}"
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    fact_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="preference")
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)


class DocumentORM(Base):
    """Ingested document header for Voice-Bounded Hybrid RAG."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("scope_session_id", "content_hash", name="uq_documents_scope_content_hash"),
    )

    doc_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"doc_{uuid.uuid4().hex[:12]}"
    )
    scope_session_id: Mapped[str] = mapped_column(String(128), nullable=False, default="global", index=True)#scope session id ???whst is that ?
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False, default="upload")
    source_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)

    chunks: Mapped[list["DocumentChunkORM"]] = relationship(  #yay finally a relationship
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunkORM(Base):
    """Chunked text + vector embedding for Hybrid Dense+BM25 RRF retrieval."""

    __tablename__ = "document_chunks"

    chunk_id: Mapped[str] = mapped_column(
        String(128), primary_key=True, default=lambda: f"chk_{uuid.uuid4().hex[:12]}"
    )
    doc_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False, index=True
    )
    scope_session_id: Mapped[str] = mapped_column(String(128), nullable=False, default="global", index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tokens_approx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_json: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[float] = mapped_column(Double, nullable=False, default=time.time)

    document: Mapped[DocumentORM] = relationship(back_populates="chunks")

# where are the embeddings physiaclly stored ?yk like previous project used faiss index 

# ============================================================================
# 2. ASYNC DATABASE ENGINE & SESSION MANAGER
# ============================================================================

def normalize_database_url(raw_url: Optional[str] = None) -> str:
    """Normalizes Postgres or SQLite URLs to async SQLAlchemy driver URLs."""
    url = (raw_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://"):]
    if url.startswith("postgresql://") and "+asyncpg" not in url:
        return "postgresql+asyncpg://" + url[len("postgresql://"):]
    if url.startswith("sqlite:///") and "+aiosqlite" not in url:
        return "sqlite+aiosqlite:///" + url[len("sqlite:///"):]
    return url


class DatabaseManager:
    """Manages async SQLAlchemy engine lifecycle, schema bootstrap, and transaction boundaries."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        *,
        echo: bool = False,
        pool_size: int = 5,
        max_overflow: int = 10,
    ) -> None:
        self.database_url = normalize_database_url(database_url)
        self.is_sqlite = self.database_url.startswith("sqlite")
        self.is_postgres = self.database_url.startswith("postgresql")

        engine_kwargs: dict[str, Any] = {"echo": echo}
        if self.is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in self.database_url:
                engine_kwargs["poolclass"] = StaticPool
            else:
                engine_kwargs["poolclass"] = NullPool
        else:
            engine_kwargs["pool_pre_ping"] = True
            engine_kwargs["pool_size"] = pool_size
            engine_kwargs["max_overflow"] = max_overflow

        self.engine: AsyncEngine = create_async_engine(self.database_url, **engine_kwargs)
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        self._sqlite_locks: dict[int, asyncio.Lock] = {}
        self.has_pgvector: bool = False
        self.has_postgres_fts: bool = False

    def _get_sqlite_lock(self) -> Optional[asyncio.Lock]:
        if not self.is_sqlite:
            return None
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        lock = self._sqlite_locks.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            self._sqlite_locks[loop_id] = lock
        return lock

    async def init_models(self, *, enable_pgvector: bool = True) -> None:
        """Creates database tables and optional PostgreSQL pgvector / FTS indexes."""
        async with self.engine.begin() as conn:
            pgvector_ok = False
            if self.is_postgres and enable_pgvector:
                try:
                    await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    pgvector_ok = True
                except Exception as exc:
                    logger.warning("DatabaseManager: pgvector extension init skipped (%s)", exc)

            await conn.run_sync(Base.metadata.create_all)

            if self.is_sqlite:  # so is sqlite is like a backup or what cuz are we intializing only one of them(lite or postgres?)
                await conn.execute(text("PRAGMA foreign_keys=ON"))
                if ":memory:" not in self.database_url:
                    await conn.execute(text("PRAGMA journal_mode=WAL"))
                await conn.execute(text("PRAGMA synchronous=NORMAL"))
                await conn.execute(text("PRAGMA busy_timeout=5000"))
            elif self.is_postgres:
                if pgvector_ok:
                    try:
                        await conn.execute(text("ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding_vec vector"))
                        self.has_pgvector = True
                    except Exception as exc:
                        logger.warning("DatabaseManager: pgvector column init skipped (%s)", exc)

                try:
                    await conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts "
                            "ON document_chunks USING GIN (to_tsvector('english', content))"
                        )
                    )
                    self.has_postgres_fts = True
                except Exception as exc:
                    logger.warning("DatabaseManager: Postgres GIN FTS index init skipped (%s)", exc)  #still confused about some things in this func maybe talk about in pre depployed review 

    @asynccontextmanager
    async def _noop_lock(self) -> AsyncIterator[None]:
        yield

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yields an async transactional session, auto-committing or rolling back cleanly."""
        lock_cm = self._get_sqlite_lock()
        async with (lock_cm if lock_cm is not None else self._noop_lock()):
            async with self.session_factory() as db_session:
                try:
                    yield db_session
                    await db_session.commit()
                except Exception:
                    await db_session.rollback()
                    raise

    async def close(self) -> None:
        """Disposes underlying database connection pools gracefully."""
        await self.engine.dispose()

