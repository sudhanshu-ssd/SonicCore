"""
repositories.py — Durable Async Repositories, Atomic HITL Approvals & Execution Ledger for SonicCore.

Stage 6: Persistence & Reliability Plane.

Guarantees:
  1. Atomic Transactional Outbox Emission:
     State transitions (messages, tasks, approvals, execution outcomes) and outbox event rows
     are committed inside the exact same DB transaction (`emit_outbox_event_in_tx`).
  2. Single-Owner Atomic Approval Claims:
     Uses conditional SQL `UPDATE ... WHERE status='PENDING' AND claim_idempotency_key IS NULL`
     inside transactions (with SELECT ... FOR UPDATE on Postgres) so concurrent workers or retries
     can NEVER claim the same approval twice.
  3. Persistent `tool_executions` Ledger (Crash-Safe Idempotency):
     Enforces `UNIQUE(idempotency_key)` in SQL, records `external_provider_reference`, and
     conservatively transitions stale in-flight consequential executions to `OUTCOME_UNKNOWN`.
  4. Safe Idempotent Inserts via Savepoints:
     Uses `begin_nested()` savepoints when handling unique-key collisions so an idempotency hit
     never corrupts an active PostgreSQL transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Optional
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from approvalManager import ClaimStatus, PendingAction
from artifactStore import ArtifactRecord
from contracts import (
    ApprovalRequest,
    ApprovalStatus,
    MessageRecord,
    TaskRecord,
    TaskStatus,
    ToolReceipt,
)

from database import (
    ApprovalORM,
    ArtifactORM,
    DatabaseManager,
    MemoryORM,
    MessageORM,
    OutboxEventORM,
    RuntimeEventORM,
    SessionORM,
    TaskORM,
    ToolExecutionORM,
    ToolReceiptORM,
)

logger = logging.getLogger("SonicCore.Repositories")

_TERMINAL_TASK_STATUS_VALUES = frozenset({
    TaskStatus.SUCCEEDED.value,
    TaskStatus.FAILED.value,
    TaskStatus.CANCELLED.value,
    TaskStatus.SUPERSEDED.value,
    TaskStatus.OUTCOME_UNKNOWN.value,
})


# ============================================================================
# 1. PERSISTENT EXECUTION LEDGER DTOs
# ============================================================================

@dataclass(frozen=True, slots=True)
class ToolExecutionRecord:
    """Read-only snapshot of a persistent `tool_executions` row."""
    execution_id: str
    idempotency_key: str
    tool_name: str
    arguments_hash: str
    task_id: str
    session_id: str
    approval_id: Optional[str]
    status: str
    started_at: float
    completed_at: Optional[float] = None
    external_provider: Optional[str] = None
    external_provider_reference: Optional[str] = None
    result_json: Optional[Any] = None
    error_message: Optional[str] = None
    reconciliation_metadata: Optional[dict[str, Any]] = None


@dataclass(frozen=True, slots=True)
class ExecutionAcquireResult:
    """Outcome of attempting to claim persistent ownership of a tool execution."""
    outcome: str  # "ACQUIRED" | "ALREADY_SUCCEEDED" | "IN_FLIGHT" | "OUTCOME_UNKNOWN" | "PREVIOUSLY_FAILED"
    record: ToolExecutionRecord


def _execution_orm_to_record(row: ToolExecutionORM) -> ToolExecutionRecord:
    return ToolExecutionRecord(
        execution_id=row.execution_id,
        idempotency_key=row.idempotency_key,
        tool_name=row.tool_name,
        arguments_hash=row.arguments_hash,
        task_id=row.task_id,
        session_id=row.session_id,
        approval_id=row.approval_id,
        status=row.status,
        started_at=row.started_at,
        completed_at=row.completed_at,
        external_provider=row.external_provider,
        external_provider_reference=row.external_provider_reference,
        result_json=row.result_json,
        error_message=row.error_message,
        reconciliation_metadata=dict(row.reconciliation_metadata_json or {}),
    )


def _approval_orm_to_contract(row: ApprovalORM) -> ApprovalRequest:
    return ApprovalRequest(
        approval_id=row.approval_id,
        task_id=row.task_id,
        session_id=row.session_id,
        conversation_revision=row.conversation_revision,
        action_name=row.action_name,
        parameters_hash=row.parameters_hash,
        summary=row.summary,
        status=ApprovalStatus(row.status),
        created_at=row.created_at,
        expires_at=row.expires_at,
    )


# ============================================================================
# 2. RUNTIME & OUTBOX REPOSITORY
# ============================================================================

class RuntimeRepository:
    """Durable persistence repository for sessions, messages, tasks, artifacts, receipts, and outbox events."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    async def _ensure_session_in_tx(
        self,
        db_session: AsyncSession,
        session_id: str,
        user_id: str = "guest_demo_user",
    ) -> SessionORM:
        existing = await db_session.get(SessionORM, session_id)
        if existing is not None:
            return existing
        created = SessionORM(
            session_id=session_id,
            user_id=user_id,
            started_at=time.time(),
            status="ACTIVE",
        )
        db_session.add(created)  # ok in hydraserve i use sqlalchemy and database as dependency injection to manipulate database tables and updating,fetching something so this is new ,is this how we normally communicate with db without dependecny injection and fastapi,sqlalchemy,wait 'add' and 'flush' i also did that in hydraserve regardless of sqlalchemy maybe i am tripping 
        await db_session.flush()
        return created

    async def emit_outbox_event_in_tx(
        self,
        db_session: AsyncSession,
        *,
        session_id: str,
        aggregate_type: str,
        aggregate_id: str,
        destination_topic: str,
        event_type: str,
        payload: dict[str, Any],
        idempotency_key: str,
        max_attempts: int = 5,
    ) -> Optional[OutboxEventORM]:
        """Writes an OutboxEventORM inside the active transaction, safely handling idempotent duplicates."""
        existing = (
            await db_session.execute(
                select(OutboxEventORM).where(OutboxEventORM.idempotency_key == idempotency_key)
            )   # ok yeah thats how i used to communicate in hydraserve ,same exactly just in hydraserve db was 'Depends[<something i forgo> ,Asyncsession]
        ).scalar_one_or_none()

        if existing is not None:
            return existing

        event_row = OutboxEventORM(
            outbox_id=f"outbox_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            destination_topic=destination_topic,
            event_type=event_type,
            payload_json=dict(payload),
            idempotency_key=idempotency_key,
            status="PENDING",
            attempts=0,
            max_attempts=max_attempts,
            next_attempt_at=time.time(),
            created_at=time.time(),
        )
        try:
            async with db_session.begin_nested():
                db_session.add(event_row)
                await db_session.flush()
            return event_row
        except IntegrityError:
            stmt = select(OutboxEventORM).where(OutboxEventORM.idempotency_key == idempotency_key)
            return (await db_session.execute(stmt)).scalar_one_or_none()

    async def upsert_session(
        self,
        session_id: str,
        *,
        user_id: Optional[str] = None,
        conversation_revision: Optional[int] = None,
        turn_id: Optional[int] = None,
        rolling_summary: Optional[str] = None,
        status: Optional[str] = None,
        ended_at: Optional[float] = None,
    ) -> SessionORM:
        async with self.db.session() as db_session:
            row = await db_session.get(SessionORM, session_id)  # ok tell me why on some places we using .get and why on other we using proper session.execute(Select(...)) thing ?
            if row is None:
                row = SessionORM(
                    session_id=session_id,
                    user_id=user_id or "guest_demo_user",
                    conversation_revision=conversation_revision or 0,
                    turn_id=turn_id or 0,
                    rolling_summary=rolling_summary or "",
                    status=status or "ACTIVE",
                    started_at=time.time(),
                    ended_at=ended_at,
                )
                db_session.add(row)
            else:
                if user_id is not None:
                    row.user_id = user_id
                if conversation_revision is not None and conversation_revision >= row.conversation_revision:
                    row.conversation_revision = conversation_revision
                if turn_id is not None and turn_id >= row.turn_id:
                    row.turn_id = turn_id
                if rolling_summary is not None:
                    row.rolling_summary = rolling_summary
                if status is not None:
                    row.status = status
                if ended_at is not None:
                    row.ended_at = ended_at
            await db_session.flush()
            return row

    async def get_session(self, session_id: str) -> Optional[SessionORM]:
        async with self.db.session() as db_session:
            return await db_session.get(SessionORM, session_id)

    async def append_message(
        self,
        msg: MessageRecord,
        *,
        emit_outbox: bool = True,
    ) -> MessageORM:
        async with self.db.session() as db_session:
            await self._ensure_session_in_tx(db_session, msg.session_id)
            row = await db_session.get(MessageORM, msg.message_id)
            if row is None:
                row = MessageORM(
                    message_id=msg.message_id,
                    session_id=msg.session_id,
                    turn_id=msg.turn_id,
                    role=msg.role,
                    content=msg.content,
                    was_interrupted=msg.was_interrupted,
                    created_at=msg.timestamp,
                )
                db_session.add(row)
                if emit_outbox:
                    await self.emit_outbox_event_in_tx(
                        db_session,
                        session_id=msg.session_id,
                        aggregate_type="message",
                        aggregate_id=msg.message_id,
                        destination_topic="xray_events",
                        event_type="MESSAGE_COMMITTED",
                        payload={
                            "message_id": msg.message_id,
                            "turn_id": msg.turn_id,
                            "role": msg.role,
                            "was_interrupted": msg.was_interrupted,
                        },
                        idempotency_key=f"outbox:msg:{msg.message_id}",
                    )
            return row

    async def list_messages(self, session_id: str, limit: int = 100) -> list[MessageRecord]:
        async with self.db.session() as db_session:
            stmt = (
                select(MessageORM)
                .where(MessageORM.session_id == session_id)
                .order_by(MessageORM.created_at.asc())
                .limit(limit)
            )
            rows = (await db_session.execute(stmt)).scalars().all()
            return [
                MessageRecord(
                    message_id=r.message_id,
                    session_id=r.session_id,
                    role=r.role,
                    content=r.content,
                    turn_id=r.turn_id,
                    was_interrupted=r.was_interrupted,
                    timestamp=r.created_at,
                )
                for r in rows
            ]

    async def upsert_task(
        self,
        task: TaskRecord,
        *,
        result_summary: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> TaskORM:
        async with self.db.session() as db_session:
            row, _transitioned = await self._upsert_task_in_tx(
                db_session,
                task,
                result_summary=result_summary,
                emit_outbox=emit_outbox,
            )
            await db_session.flush()
            return row

    async def _upsert_task_in_tx(
        self,
        db_session: AsyncSession,
        task: TaskRecord,
        *,
        result_summary: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> tuple[TaskORM, bool]:
        await self._ensure_session_in_tx(db_session, task.session_id)
        row = await db_session.get(TaskORM, task.task_id)
        if row is None:
            row = TaskORM(
                task_id=task.task_id,
                session_id=task.session_id,
                turn_id=task.turn_id,
                conversation_revision=task.conversation_revision,
                tool_name=task.tool_name,
                intent_summary=task.intent_summary,
                status=task.status.value,
                arguments_json=dict(task.arguments),
                result_summary=result_summary,
                error=task.error,
                created_at=task.created_at,
                started_at=task.started_at,
                completed_at=task.completed_at,
            )
            db_session.add(row)
        else:
            # Enforce legal lifecycle transitions: never resurrect a terminal task row
            if row.status in _TERMINAL_TASK_STATUS_VALUES:
                return row, False
            row.status = task.status.value
            row.started_at = task.started_at if task.started_at is not None else row.started_at
            row.completed_at = task.completed_at if task.completed_at is not None else row.completed_at
            row.error = task.error if task.error is not None else row.error
            if result_summary is not None:
                row.result_summary = result_summary

        if emit_outbox:
            await self.emit_outbox_event_in_tx(
                db_session,
                session_id=task.session_id,
                aggregate_type="task",
                aggregate_id=task.task_id,
                destination_topic="xray_events",
                event_type=f"TASK_{task.status.value}",
                payload={
                    "task_id": task.task_id,
                    "tool_name": task.tool_name,
                    "status": task.status.value,
                    "conversation_revision": task.conversation_revision,
                    "turn_id": task.turn_id,
                },
                idempotency_key=f"outbox:task:{task.task_id}:{task.status.value}",
            )
        return row, True

    async def atomic_supersede_tasks(
        self,
        *,
        session_id: str,
        tasks: list[TaskRecord],
        reason: str = "",
        emit_outbox: bool = True,
    ) -> list[str]:
        """Atomically persists terminal SUPERSEDED/CANCELLED tasks and expires their PENDING approvals."""
        if not tasks:
            return []
        task_ids = [t.task_id for t in tasks]
        async with self.db.session() as db_session:
            for t in tasks:
                await self._upsert_task_in_tx(
                    db_session,
                    t,
                    result_summary=reason or t.error,
                    emit_outbox=emit_outbox,
                )
            pending_stmt = select(ApprovalORM.approval_id).where(
                ApprovalORM.session_id == session_id,
                ApprovalORM.task_id.in_(task_ids),
                ApprovalORM.status == ApprovalStatus.PENDING.value,
            )
            exp_ids = list((await db_session.execute(pending_stmt)).scalars().all())
            if exp_ids:
                await db_session.execute(
                    update(ApprovalORM)
                    .where(
                        ApprovalORM.approval_id.in_(exp_ids),
                        ApprovalORM.status == ApprovalStatus.PENDING.value,
                    )
                    .values(status=ApprovalStatus.EXPIRED.value)
                )
            await db_session.flush()
            return exp_ids

    async def atomic_reset_task_scope(
        self,
        *,
        session_id: str,
        new_revision: int,
        turn_id: int,
        superseded_tasks: list[TaskRecord],
        emit_outbox: bool = True,
    ) -> list[str]:
        """Commits session revision bump, task supersessions, and approval expirations in ONE transaction."""
        async with self.db.session() as db_session:
            row = await self._ensure_session_in_tx(db_session, session_id)
            if new_revision > row.conversation_revision:
                row.conversation_revision = new_revision
            if turn_id > row.turn_id:
                row.turn_id = turn_id

            for t in superseded_tasks:
                await self._upsert_task_in_tx(
                    db_session,
                    t,
                    result_summary=t.error,
                    emit_outbox=emit_outbox,
                )

            pending_stmt = select(ApprovalORM.approval_id).where(
                ApprovalORM.session_id == session_id,
                ApprovalORM.conversation_revision < new_revision,
                ApprovalORM.status == ApprovalStatus.PENDING.value,
            )
            exp_ids = list((await db_session.execute(pending_stmt)).scalars().all())
            if exp_ids:
                await db_session.execute(
                    update(ApprovalORM)
                    .where(
                        ApprovalORM.approval_id.in_(exp_ids),
                        ApprovalORM.status == ApprovalStatus.PENDING.value,
                    )
                    .values(status=ApprovalStatus.EXPIRED.value)
                )

            if emit_outbox:
                await self.emit_outbox_event_in_tx(
                    db_session,
                    session_id=session_id,
                    aggregate_type="session",
                    aggregate_id=session_id,
                    destination_topic="xray_events",
                    event_type="TASK_SCOPE_RESET",
                    payload={
                        "new_revision": new_revision,
                        "superseded_task_ids": [t.task_id for t in superseded_tasks],
                        "expired_approval_ids": exp_ids,
                    },
                    idempotency_key=f"outbox:scope_reset:{session_id}:{new_revision}",
                )
            await db_session.flush()
            return exp_ids

    async def list_tasks(self, session_id: str) -> list[TaskRecord]:
        async with self.db.session() as db_session:
            stmt = (
                select(TaskORM)
                .where(TaskORM.session_id == session_id)
                .order_by(TaskORM.created_at.asc())
            )
            rows = (await db_session.execute(stmt)).scalars().all()
            return [
                TaskRecord(
                    task_id=r.task_id,
                    session_id=r.session_id,
                    turn_id=r.turn_id,
                    conversation_revision=r.conversation_revision,
                    tool_name=r.tool_name,
                    arguments=dict(r.arguments_json or {}),
                    status=TaskStatus(r.status),
                    intent_summary=r.intent_summary,
                    created_at=r.created_at,
                    started_at=r.started_at,
                    completed_at=r.completed_at,
                    error=r.error,
                )
                for r in rows
            ]

    async def list_recent_receipts(self, session_id: str, limit: int = 30) -> list[ToolReceipt]:
        async with self.db.session() as db_session:
            stmt = (
                select(ToolReceiptORM)
                .where(ToolReceiptORM.session_id == session_id)
                .order_by(ToolReceiptORM.created_at.desc())
                .limit(limit)
            )
            rows = list((await db_session.execute(stmt)).scalars().all())
            rows.reverse()
            return [
                ToolReceipt(
                    tool_call_id=r.tool_call_id,
                    tool_name=r.tool_name,
                    summary=r.summary,
                    success=r.success,
                    output_ref=r.output_ref,
                    timestamp=r.created_at,
                )
                for r in rows
            ]

    async def get_max_event_sequence(self, session_id: str) -> int:
        async with self.db.session() as db_session:
            stmt = select(func.max(RuntimeEventORM.event_sequence)).where(
                RuntimeEventORM.session_id == session_id
            )
            val = (await db_session.execute(stmt)).scalar_one_or_none()
            return int(val or 0)

    async def get_task(self, task_id: str) -> Optional[TaskRecord]:
        async with self.db.session() as db_session:
            row = await db_session.get(TaskORM, task_id)
            if row is None:
                return None
            return TaskRecord(
                task_id=row.task_id,
                session_id=row.session_id,
                turn_id=row.turn_id,
                conversation_revision=row.conversation_revision,
                tool_name=row.tool_name,
                arguments=dict(row.arguments_json or {}),
                status=TaskStatus(row.status),
                intent_summary=row.intent_summary,
                created_at=row.created_at,
                started_at=row.started_at,
                completed_at=row.completed_at,
                error=row.error,
            )

    async def save_tool_receipt(
        self,
        session_id: str,
        receipt: ToolReceipt,
        task_id: Optional[str] = None,
    ) -> ToolReceiptORM:
        async with self.db.session() as db_session:
            row = ToolReceiptORM(
                receipt_id=f"rcpt_{uuid.uuid4().hex[:12]}",
                tool_call_id=receipt.tool_call_id,
                session_id=session_id,
                task_id=task_id,
                tool_name=receipt.tool_name,
                summary=receipt.summary,
                success=receipt.success,
                output_ref=receipt.output_ref,
                created_at=receipt.timestamp,
            )
            db_session.add(row)
            await db_session.flush()
            return row

    async def save_artifact(
        self,
        artifact: ArtifactRecord,
        *,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        sha256_checksum: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> ArtifactORM:
        async with self.db.session() as db_session:
            existing = await db_session.get(ArtifactORM, artifact.artifact_id)
            if existing is not None:
                return existing
            row = ArtifactORM(
                artifact_id=artifact.artifact_id,
                session_id=session_id,
                task_id=task_id,
                filename=artifact.filename,
                storage_path=str(artifact.file_path),
                mime_type=artifact.mime_type,
                file_size_bytes=artifact.file_size_bytes,
                sha256_checksum=sha256_checksum,
                created_at=artifact.created_at,
            )
            db_session.add(row)
            if emit_outbox and session_id:
                await self.emit_outbox_event_in_tx(
                    db_session,
                    session_id=session_id,
                    aggregate_type="artifact",
                    aggregate_id=artifact.artifact_id,
                    destination_topic="xray_events",
                    event_type="ARTIFACT_CREATED",
                    payload={
                        "artifact_id": artifact.artifact_id,
                        "filename": artifact.filename,
                        "mime_type": artifact.mime_type,
                        "file_size_bytes": artifact.file_size_bytes,
                    },
                    idempotency_key=f"outbox:art:{artifact.artifact_id}",
                )
            await db_session.flush()
            return row

    async def get_artifact(self, artifact_id: str) -> Optional[ArtifactORM]:
        async with self.db.session() as db_session:
            return await db_session.get(ArtifactORM, artifact_id)

    async def list_artifacts(self, session_id: Optional[str] = None) -> list[ArtifactORM]:
        async with self.db.session() as db_session:
            stmt = select(ArtifactORM).order_by(ArtifactORM.created_at.asc())
            if session_id is not None:
                stmt = stmt.where(ArtifactORM.session_id == session_id)
            return list((await db_session.execute(stmt)).scalars().all())

    async def add_memory(
        self,
        user_id: str,
        fact_text: str,
        *,
        category: str = "preference",
        session_id: Optional[str] = None,
    ) -> MemoryORM:
        async with self.db.session() as db_session:
            row = MemoryORM(
                memory_id=f"mem_{uuid.uuid4().hex[:12]}",
                user_id=user_id,
                session_id=session_id,
                fact_text=fact_text.strip(),
                category=category,
                created_at=time.time(),
            )
            db_session.add(row)
            await db_session.flush()
            return row

    async def get_user_memories(self, user_id: str, limit: int = 20) -> list[str]:
        async with self.db.session() as db_session:
            stmt = (
                select(MemoryORM.fact_text)
                .where(MemoryORM.user_id == user_id)
                .order_by(MemoryORM.created_at.desc())
                .limit(limit)
            )
            return list((await db_session.execute(stmt)).scalars().all())

    async def record_runtime_event(
        self,
        *,
        session_id: str,
        event_sequence: int,
        event_type: str,
        turn_id: int,
        conversation_revision: int,
        payload: dict[str, Any],
        task_id: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> RuntimeEventORM:
        async with self.db.session() as db_session:
            evt_id = f"evt_{uuid.uuid4().hex[:12]}"
            row = RuntimeEventORM(
                event_id=evt_id,
                session_id=session_id,
                event_sequence=event_sequence,
                event_type=event_type,
                turn_id=turn_id,
                conversation_revision=conversation_revision,
                task_id=task_id,
                payload_json=dict(payload),
                occurred_at=time.time(),
            )
            db_session.add(row)
            if emit_outbox:
                await self.emit_outbox_event_in_tx(
                    db_session,
                    session_id=session_id,
                    aggregate_type="runtime_event",
                    aggregate_id=evt_id,
                    destination_topic="xray_events",
                    event_type=event_type,
                    payload={
                        "event_id": evt_id,
                        "sequence": event_sequence,
                        "turn_id": turn_id,
                        "conversation_revision": conversation_revision,
                        "task_id": task_id,
                        **payload,
                    },
                    idempotency_key=f"outbox:evt:{evt_id}",
                )
            await db_session.flush()
            return row


# ============================================================================
# 3. DURABLE HITL APPROVAL REPOSITORY
# ============================================================================

class DurableApprovalRepository:
    """PostgreSQL/SQLite persistent HITL approval store matching ApprovalManager semantics."""

    def __init__(self, db: DatabaseManager, *, outbox_repo: Optional[RuntimeRepository] = None) -> None:
        self.db = db
        self.outbox_repo = outbox_repo or RuntimeRepository(db)

    async def persist_pending(self, pending_action: PendingAction, *, emit_outbox: bool = True) -> None:    #for things we are ingesting in db ,cant we just use a convention of calling those func as save_<that orm>?we are saving that approval in this one?wait but we are saving after t=checking it exists 
        req = pending_action.approval_request
        async with self.db.session() as db_session:
            existing = await db_session.get(ApprovalORM, req.approval_id)
            if existing is not None:
                if existing.parameters_hash != req.parameters_hash or existing.task_id != pending_action.task_id:
                    raise ValueError(f"Conflicting duplicate approval_id '{req.approval_id}'.")
                return

            row = ApprovalORM(
                approval_id=req.approval_id,
                task_id=pending_action.task_id,
                session_id=req.session_id,
                conversation_revision=req.conversation_revision,
                action_name=pending_action.action_name,
                parameters_hash=req.parameters_hash,
                action_arguments_json=dict(pending_action.action_arguments),
                summary=req.summary,
                status=ApprovalStatus.PENDING.value,
                created_at=req.created_at,
                expires_at=req.expires_at,
            )
            db_session.add(row)
            if emit_outbox:
                await self.outbox_repo.emit_outbox_event_in_tx(
                    db_session,
                    session_id=req.session_id,
                    aggregate_type="approval",
                    aggregate_id=req.approval_id,
                    destination_topic="xray_events",
                    event_type="TASK_APPROVAL_REQUESTED",
                    payload={
                        "approval_id": req.approval_id,
                        "task_id": pending_action.task_id,
                        "action": pending_action.action_name,
                        "summary": req.summary,
                    },
                    idempotency_key=f"outbox:app_pending:{req.approval_id}",
                )
            await db_session.flush()

    async def get_pending(self, approval_id: str) -> Optional[PendingAction]:
        async with self.db.session() as db_session:
            row = await db_session.get(ApprovalORM, approval_id)
            if row is None or row.status != ApprovalStatus.PENDING.value:
                return None
            return PendingAction(
                task_id=row.task_id,
                approval_request=_approval_orm_to_contract(row),
                action_name=row.action_name,
                action_arguments=dict(row.action_arguments_json or {}),
            )

    async def get_approval(self, approval_id: str) -> Optional[ApprovalRequest]:
        async with self.db.session() as db_session:
            row = await db_session.get(ApprovalORM, approval_id)
            return _approval_orm_to_contract(row) if row is not None else None

    async def approve_and_claim(
        self,
        approval_id: str,
        idempotency_key: str,
        *,
        emit_outbox: bool = True,
    ) -> ClaimStatus:
        """Atomically claims a PENDING approval in SQL, ensuring exactly-once ownership."""
        now = time.time()
        async with self.db.session() as db_session:
            stmt = select(ApprovalORM).where(ApprovalORM.approval_id == approval_id)
            if self.db.is_postgres:
                stmt = stmt.with_for_update()  
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return ClaimStatus.REJECTED

            if row.claim_idempotency_key is not None:
                return (
                    ClaimStatus.ALREADY_CLAIMED
                    if row.claim_idempotency_key == idempotency_key
                    else ClaimStatus.REJECTED
                )

            if row.status != ApprovalStatus.PENDING.value:
                return ClaimStatus.REJECTED

            if row.expires_at > 0 and now > row.expires_at:
                row.status = ApprovalStatus.EXPIRED.value
                await db_session.flush()
                return ClaimStatus.REJECTED

            # Conditional atomic compare-and-set update
            upd = (
                update(ApprovalORM)
                .where(
                    ApprovalORM.approval_id == approval_id,
                    ApprovalORM.status == ApprovalStatus.PENDING.value,
                    ApprovalORM.claim_idempotency_key.is_(None),
                )
                .values(
                    status=ApprovalStatus.APPROVED.value,
                    claim_idempotency_key=idempotency_key,
                    claimed_at=now,
                )
            )
            res = await db_session.execute(upd)
            if res.rowcount != 1:
                refreshed = await db_session.get(ApprovalORM, approval_id)
                if refreshed and refreshed.claim_idempotency_key == idempotency_key:
                    return ClaimStatus.ALREADY_CLAIMED
                return ClaimStatus.REJECTED

            if emit_outbox:
                await self.outbox_repo.emit_outbox_event_in_tx(
                    db_session,
                    session_id=row.session_id,
                    aggregate_type="approval",
                    aggregate_id=approval_id,
                    destination_topic="xray_events",
                    event_type="APPROVAL_CLAIMED",
                    payload={
                        "approval_id": approval_id,
                        "task_id": row.task_id,
                        "action": row.action_name,
                        "idempotency_key": idempotency_key,
                    },
                    idempotency_key=f"outbox:app_claim:{approval_id}",
                )
            return ClaimStatus.NEWLY_CLAIMED

    async def verify_authorization(
        self,
        approval_id: str,
        task_id: str,
        session_id: str,
        conversation_revision: int,
        action_name: str,
        parameters_hash: str,
        idempotency_key: Optional[str] = None,
    ) -> bool:
        """Read-only 7-coordinate authorization check matching ApprovalManager."""
        async with self.db.session() as db_session:
            row = await db_session.get(ApprovalORM, approval_id)
            if row is None or row.status != ApprovalStatus.APPROVED.value:
                return False
            if (
                row.task_id != task_id
                or row.session_id != session_id
                or row.conversation_revision != conversation_revision
                or row.action_name != action_name
                or row.parameters_hash != parameters_hash
            ):
                return False
            if idempotency_key is not None and row.claim_idempotency_key != idempotency_key:
                return False
            return True

    async def record_denial(self, approval_id: str, reason: str = "") -> bool:
        async with self.db.session() as db_session:
            upd = (
                update(ApprovalORM)
                .where(ApprovalORM.approval_id == approval_id, ApprovalORM.status == ApprovalStatus.PENDING.value)
                .values(status=ApprovalStatus.DENIED.value, denial_reason=reason)
            )
            res = await db_session.execute(upd)
            return (res.rowcount or 0) == 1

    async def record_expiration(self, approval_id: str) -> bool:
        async with self.db.session() as db_session:
            upd = (
                update(ApprovalORM)
                .where(ApprovalORM.approval_id == approval_id, ApprovalORM.status == ApprovalStatus.PENDING.value)
                .values(status=ApprovalStatus.EXPIRED.value)
            )
            res = await db_session.execute(upd)
            return (res.rowcount or 0) == 1

    async def expire_for_task(self, task_id: str) -> list[str]:
        async with self.db.session() as db_session:
            stmt = select(ApprovalORM.approval_id).where(
                ApprovalORM.task_id == task_id,
                ApprovalORM.status == ApprovalStatus.PENDING.value,
            )
            ids = list((await db_session.execute(stmt)).scalars().all())
            if not ids:
                return []
            await db_session.execute(
                update(ApprovalORM)
                .where(ApprovalORM.approval_id.in_(ids), ApprovalORM.status == ApprovalStatus.PENDING.value)
                .values(status=ApprovalStatus.EXPIRED.value)
            )
            return ids

    async def list_pending_actions(self, session_id: str) -> list[PendingAction]:
        """Returns all active PENDING approval envelopes for a session during restart recovery."""
        async with self.db.session() as db_session:
            stmt = (
                select(ApprovalORM)
                .where(
                    ApprovalORM.session_id == session_id,
                    ApprovalORM.status == ApprovalStatus.PENDING.value,
                )
                .order_by(ApprovalORM.created_at.asc())
            )
            rows = (await db_session.execute(stmt)).scalars().all()
            return [
                PendingAction(
                    task_id=row.task_id,
                    approval_request=_approval_orm_to_contract(row),
                    action_name=row.action_name,
                    action_arguments=dict(row.action_arguments_json or {}),
                )
                for row in rows
            ]


# ============================================================================
# 4. DURABLE TOOL EXECUTION LEDGER (`tool_executions`)
# ============================================================================

class DurableExecutionLedger:
    """PostgreSQL/SQLite persistent execution ledger supporting crash recovery & reconciliation."""

    def __init__(self, db: DatabaseManager, *, outbox_repo: Optional[RuntimeRepository] = None) -> None:
        self.db = db
        self.outbox_repo = outbox_repo or RuntimeRepository(db)

    async def try_acquire_execution(
        self,
        *,
        idempotency_key: str,
        tool_name: str,
        arguments_hash: str,
        task_id: str,
        session_id: str,
        approval_id: Optional[str] = None,
    ) -> ExecutionAcquireResult:
        """Atomically claims persistent execution ownership via UNIQUE(idempotency_key)."""
        async with self.db.session() as db_session:
            row = ToolExecutionORM(
                execution_id=f"execrec_{uuid.uuid4().hex[:12]}",
                idempotency_key=idempotency_key,
                tool_name=tool_name,
                arguments_hash=arguments_hash,
                task_id=task_id,
                session_id=session_id,
                approval_id=approval_id,
                status="DISPATCHING",
                started_at=time.time(),
            )
            try:
                async with db_session.begin_nested():
                    db_session.add(row)
                    await db_session.flush()
                return ExecutionAcquireResult(outcome="ACQUIRED", record=_execution_orm_to_record(row))
            except IntegrityError:
                stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
                existing = (await db_session.execute(stmt)).scalar_one()
                if existing.tool_name != tool_name or existing.arguments_hash != arguments_hash:
                    raise ValueError(
                        f"Idempotency conflict: key '{idempotency_key}' was already registered for "
                        f"tool '{existing.tool_name}' with different arguments."
                    )

                rec = _execution_orm_to_record(existing)
                if existing.status == "SUCCEEDED":
                    return ExecutionAcquireResult(outcome="ALREADY_SUCCEEDED", record=rec)
                if existing.status == "OUTCOME_UNKNOWN":
                    return ExecutionAcquireResult(outcome="OUTCOME_UNKNOWN", record=rec)
                if existing.status in ("DISPATCHING", "IN_FLIGHT"):
                    return ExecutionAcquireResult(outcome="IN_FLIGHT", record=rec)
                return ExecutionAcquireResult(outcome="PREVIOUSLY_FAILED", record=rec)

    async def mark_succeeded(
        self,
        idempotency_key: str,
        *,
        result_json: Any,
        external_provider: Optional[str] = None,
        external_provider_reference: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> Optional[ToolExecutionRecord]:
        now = time.time()
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            row.status = "SUCCEEDED"
            row.completed_at = now
            row.result_json = result_json
            row.external_provider = external_provider
            row.external_provider_reference = external_provider_reference
            row.error_message = None

            if emit_outbox:
                await self.outbox_repo.emit_outbox_event_in_tx(
                    db_session,
                    session_id=row.session_id,
                    aggregate_type="tool_execution",
                    aggregate_id=row.execution_id,
                    destination_topic="xray_events",
                    event_type="TOOL_EXECUTION_SUCCEEDED",
                    payload={
                        "idempotency_key": idempotency_key,
                        "tool_name": row.tool_name,
                        "external_provider": external_provider,
                        "external_provider_reference": external_provider_reference,
                    },
                    idempotency_key=f"outbox:exec_ok:{idempotency_key}",
                )
            await db_session.flush()
            return _execution_orm_to_record(row)

    async def mark_failed(
        self,
        idempotency_key: str,
        *,
        error_message: str,
        external_provider: Optional[str] = None,
        emit_outbox: bool = True,
    ) -> Optional[ToolExecutionRecord]:
        now = time.time()
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            row.status = "FAILED"
            row.completed_at = now
            row.error_message = error_message[:2000]
            if external_provider is not None:
                row.external_provider = external_provider

            if emit_outbox:
                await self.outbox_repo.emit_outbox_event_in_tx(
                    db_session,
                    session_id=row.session_id,
                    aggregate_type="tool_execution",
                    aggregate_id=row.execution_id,
                    destination_topic="xray_events",
                    event_type="TOOL_EXECUTION_FAILED",
                    payload={
                        "idempotency_key": idempotency_key,
                        "tool_name": row.tool_name,
                        "error": row.error_message,
                    },
                    idempotency_key=f"outbox:exec_fail:{idempotency_key}",
                )
            await db_session.flush()
            return _execution_orm_to_record(row)

    async def mark_outcome_unknown(
        self,
        idempotency_key: str,
        *,
        error_message: str,
        reconciliation_metadata: Optional[dict[str, Any]] = None,
        emit_outbox: bool = True,
    ) -> Optional[ToolExecutionRecord]:
        now = time.time()
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            row.status = "OUTCOME_UNKNOWN"
            row.completed_at = now
            row.error_message = error_message[:2000]
            if reconciliation_metadata:
                merged = dict(row.reconciliation_metadata_json or {})
                merged.update(reconciliation_metadata)
                row.reconciliation_metadata_json = merged

            if emit_outbox:
                await self.outbox_repo.emit_outbox_event_in_tx(
                    db_session,
                    session_id=row.session_id,
                    aggregate_type="tool_execution",
                    aggregate_id=row.execution_id,
                    destination_topic="xray_events",
                    event_type="TOOL_EXECUTION_OUTCOME_UNKNOWN",
                    payload={
                        "idempotency_key": idempotency_key,
                        "tool_name": row.tool_name,
                        "approval_id": row.approval_id,
                        "error": row.error_message,
                    },
                    idempotency_key=f"outbox:exec_unk:{idempotency_key}",
                )
            await db_session.flush()
            return _execution_orm_to_record(row)

    async def reconcile_outcome(
        self,
        idempotency_key: str,
        *,
        resolved_status: str,
        external_provider: Optional[str] = None,
        external_provider_reference: Optional[str] = None,
        result_json: Optional[Any] = None,
        notes: str = "",
    ) -> Optional[ToolExecutionRecord]:
        """Reconciles an OUTCOME_UNKNOWN execution once provider status is verified externally."""
        if resolved_status not in ("SUCCEEDED", "FAILED"):
            raise ValueError("resolved_status must be 'SUCCEEDED' or 'FAILED'.")
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            row.status = resolved_status
            row.completed_at = time.time()
            if external_provider is not None:
                row.external_provider = external_provider
            if external_provider_reference is not None:
                row.external_provider_reference = external_provider_reference
            if result_json is not None:
                row.result_json = result_json
            meta = dict(row.reconciliation_metadata_json or {})
            meta.update({"reconciled_at": row.completed_at, "reconciled_status": resolved_status, "notes": notes})  #ok reconcliation is just outcome unknown to known outcome once external provider give an outcome ?roght?
            row.reconciliation_metadata_json = meta
            await db_session.flush()
            return _execution_orm_to_record(row)

    async def get_execution(self, idempotency_key: str) -> Optional[ToolExecutionRecord]:
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(ToolExecutionORM.idempotency_key == idempotency_key)
            row = (await db_session.execute(stmt)).scalar_one_or_none()
            return _execution_orm_to_record(row) if row is not None else None

    async def recover_stale_in_flight(
        self,
        stale_after_seconds: float = 30.0,
        *,
        consequential_tools: frozenset[str] = frozenset({"email_send"}),
    ) -> list[str]:
        """On crash recovery, transitions abandoned DISPATCHING executions safely."""
        cutoff = time.time() - stale_after_seconds
        recovered_keys: list[str] = []
        async with self.db.session() as db_session:
            stmt = select(ToolExecutionORM).where(
                ToolExecutionORM.status.in_(("DISPATCHING", "IN_FLIGHT")),
                ToolExecutionORM.started_at <= cutoff,
            )
            rows = (await db_session.execute(stmt)).scalars().all()
            now = time.time()
            for row in rows:
                if row.tool_name in consequential_tools:
                    row.status = "OUTCOME_UNKNOWN"
                    row.error_message = "Process restarted mid-dispatch; outcome indeterminate."
                else:
                    row.status = "FAILED"
                    row.error_message = "Process restarted mid-execution."
                row.completed_at = now
                meta = dict(row.reconciliation_metadata_json or {})
                meta["recovered_after_crash_at"] = now
                row.reconciliation_metadata_json = meta
                recovered_keys.append(row.idempotency_key)
        return recovered_keys


# ok you could have told me this jsut containes objects and instances to talk with db lol just classes and func for talking to db thats it ,i was overwhelmed for nothing