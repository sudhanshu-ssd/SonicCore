"""
outbox.py — Three-Phase Lease-Fenced Transactional Outbox Relay for SonicCore.

Stage 6: Persistence & Reliability Plane.

Reliability & Safety Architecture (At-Least-Once Delivery):
  1. Strict Separation of DB Locks from Network I/O (3-Phase Dispatch):
       - Transaction A (Claim): Reclaims expired PROCESSING leases, selects due
         PENDING events for registered topics, increments `attempts` BEFORE delivery,
         stamps `status='PROCESSING'`, `locked_by`, `claim_token`, and `locked_until`,
         and COMMITS immediately.
       - Outside Any Transaction (Deliver): Invokes downstream handlers with zero DB
         row locks or SQLite session locks held — handlers may safely call other
         repositories on the same DatabaseManager without deadlocking.
       - Transaction B (Finalize): Updates `status='DISPATCHED'`, `PENDING` (bounded
         jittered backoff), or `DEAD_LETTER`, strictly fenced by `claim_token` so slow
         stale workers cannot overwrite reclaimed leases.
  2. Crash-Safe Poison-Pill Accounting:
     Because `attempts` is incremented & committed in Transaction A before invoking the
     handler, repeated mid-handler process crashes still reach `max_attempts` and
     transition safely to `DEAD_LETTER` upon lease reclamation.
  3. Idempotent Consumer Guidance:
     Delivery semantics are at-least-once. Consumers should deduplicate on
     `message.outbox_id` or `message.idempotency_key`.
  4. Graceful Shutdown:
     `aclose()` stops scheduling new batches and lets an active in-flight batch finish
     and finalize cleanly within `shutdown_timeout_seconds`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import random
import time
from typing import Any, Awaitable, Callable, Optional
import uuid

from sqlalchemy import select, update

from database import DatabaseManager, OutboxEventORM

logger = logging.getLogger("SonicCore.Outbox")


@dataclass(frozen=True, slots=True)
class OutboxMessage:
    """Immutable outbox event payload handed to topic handlers."""
    outbox_id: str
    session_id: str
    aggregate_type: str
    aggregate_id: str
    destination_topic: str
    event_type: str
    payload: dict[str, Any]
    idempotency_key: str
    attempts: int
    created_at: float
    claim_token: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ClaimedOutboxItem:
    """Internal lease-bound claim produced by Transaction A."""
    message: OutboxMessage
    claim_token: str
    attempts: int
    max_attempts: int
    prior_history: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class OutboxDispatchStats:
    """Telemetry returned by a single relay polling cycle."""
    processed: int = 0
    dispatched: int = 0
    retried: int = 0
    dead_lettered: int = 0
    stale_fenced: int = 0
    leases_reclaimed: int = 0
    leases_dead_lettered: int = 0


OutboxHandler = Callable[[OutboxMessage], Awaitable[None]]


async def _await_bounded(awaitable: Any, timeout_seconds: float) -> Any:
    if timeout_seconds <= 0:
        return await awaitable
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


class TransactionalOutbox:
    """Three-phase lease-fenced relay dispatching committed OutboxEventORM rows."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        worker_id: Optional[str] = None,
        handlers: Optional[dict[str, OutboxHandler]] = None,
        poll_interval_seconds: float = 0.25,
        batch_size: int = 50,
        lease_seconds: float = 30.0,
        handler_timeout_seconds: float = 10.0,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 60.0,
        jitter_ratio: float = 0.2,
        shutdown_timeout_seconds: float = 5.0,
    ) -> None:
        self.db = db
        self.worker_id = worker_id or f"worker_{uuid.uuid4().hex[:8]}"
        self._handlers: dict[str, OutboxHandler] = dict(handlers or {})
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self.batch_size = max(1, batch_size)
        self.lease_seconds = max(0.05, lease_seconds)
        self.handler_timeout_seconds = max(0.0, handler_timeout_seconds)
        self.base_backoff_seconds = max(0.0, base_backoff_seconds)
        self.max_backoff_seconds = max(self.base_backoff_seconds, max_backoff_seconds)
        self.jitter_ratio = max(0.0, min(jitter_ratio, 0.5))
        self.shutdown_timeout_seconds = max(0.1, shutdown_timeout_seconds)

        self._worker_task: Optional[asyncio.Task[None]] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._closed = False

    def register_handler(self, topic: str, handler: OutboxHandler) -> None:
        """Registers an async subscriber handler for a destination topic (or '*' wildcard)."""
        self._handlers[topic] = handler

    def _compute_backoff_seconds(self, attempt_number: int) -> float:
        raw = self.base_backoff_seconds * (2 ** max(0, attempt_number - 1))
        capped = min(self.max_backoff_seconds, raw)
        if capped <= 0.0 or self.jitter_ratio <= 0.0:
            return capped
        low = 1.0 - self.jitter_ratio
        high = 1.0 + self.jitter_ratio
        return capped * random.uniform(low, high)

    async def dispatch_batch(self, now: Optional[float] = None) -> OutboxDispatchStats:
        """Executes one complete 3-phase cycle: Claim (TX A) -> Deliver -> Finalize (TX B)."""
        current_time = now if now is not None else time.time()

        # Phase 1: Short Claim Transaction (reclaims expired leases & commits attempts += 1)
        claimed, leases_reclaimed, leases_dead_lettered = await self._claim_batch(current_time)

        if not claimed:
            return OutboxDispatchStats(
                leases_reclaimed=leases_reclaimed,
                leases_dead_lettered=leases_dead_lettered,
            )

        # Phase 2 & 3: Deliver completely outside DB locks, then Finalize with claim_token fencing
        dispatched = 0
        retried = 0
        dead_lettered = 0
        stale_fenced = 0

        for item in claimed:
            handler = self._handlers.get(item.message.destination_topic) or self._handlers.get("*")
            if handler is None:
                # Handler was unregistered between Claim and Deliver: release lease without failing payload
                ok = await self._release_missing_handler(item, current_time)
                if ok:
                    retried += 1
                else:
                    stale_fenced += 1
                continue

            error_text: Optional[str] = None
            try:
                await _await_bounded(handler(item.message), timeout_seconds=self.handler_timeout_seconds)
            except (TimeoutError, asyncio.TimeoutError):
                error_text = (
                    f"Handler timed out after {self.handler_timeout_seconds:.2f}s "
                    "(side effect outcome indeterminate; consumer must deduplicate on retry)"
                )
            except Exception as exc:
                error_text = str(exc)[:1000]

            outcome = await self._finalize_claim(item, error_text=error_text)
            if outcome == "DISPATCHED":
                dispatched += 1
            elif outcome == "RETRIED":
                retried += 1
            elif outcome == "DEAD_LETTERED":
                dead_lettered += 1
            elif outcome == "STALE_FENCED":
                stale_fenced += 1

        return OutboxDispatchStats(
            processed=len(claimed),
            dispatched=dispatched,
            retried=retried,
            dead_lettered=dead_lettered,
            stale_fenced=stale_fenced,
            leases_reclaimed=leases_reclaimed,
            leases_dead_lettered=leases_dead_lettered,
        )

    async def _claim_batch(
        self, current_time: float
    ) -> tuple[list[ClaimedOutboxItem], int, int]:
        """Transaction A: reclaims expired PROCESSING leases and claims due PENDING rows."""
        claimed_items: list[ClaimedOutboxItem] = []
        leases_reclaimed = 0
        leases_dead_lettered = 0

        async with self.db.session() as db_session:
            # Step A1: Reclaim expired PROCESSING leases from crashed/stalled workers
            expired_stmt = select(OutboxEventORM).where(
                OutboxEventORM.status == "PROCESSING",
                OutboxEventORM.locked_until <= current_time,
            )
            if self.db.is_postgres:
                expired_stmt = expired_stmt.with_for_update(skip_locked=True)

            expired_rows = (await db_session.execute(expired_stmt)).scalars().all()
            for row in expired_rows:
                history = list(row.failure_history_json or [])
                history.append({
                    "attempt": row.attempts,
                    "worker_id": row.locked_by,
                    "error": "Worker lease expired before finalization (crash or hang)",
                    "at": current_time,
                })
                row.failure_history_json = history
                row.locked_by = None
                row.claim_token = None
                row.locked_until = None
                if row.attempts >= row.max_attempts:
                    row.status = "DEAD_LETTER"
                    row.last_error = "Worker lease expired after reaching max_attempts."
                    leases_dead_lettered += 1
                    logger.error(
                        "TransactionalOutbox: Dead-lettered expired lease %s after %d attempts.",
                        row.outbox_id,
                        row.attempts,
                    )
                else:
                    row.status = "PENDING"
                    row.next_attempt_at = current_time
                    row.last_error = "Worker lease expired; reclaimed for retry."
                    leases_reclaimed += 1
                    logger.warning(
                        "TransactionalOutbox: Reclaimed expired lease %s (attempt %d/%d).",
                        row.outbox_id,
                        row.attempts,
                        row.max_attempts,
                    )

            # Flush lease reclamation cleanly before claiming eligible PENDING rows
            if expired_rows:
                await db_session.flush()

            # Step A2: Select due PENDING events matching subscribed handlers
            if not self._handlers:
                return [], leases_reclaimed, leases_dead_lettered

            stmt = select(OutboxEventORM).where(
                OutboxEventORM.status == "PENDING",
                OutboxEventORM.next_attempt_at <= current_time,
            )
            if "*" not in self._handlers:
                stmt = stmt.where(OutboxEventORM.destination_topic.in_(list(self._handlers.keys())))

            stmt = stmt.order_by(OutboxEventORM.created_at.asc()).limit(self.batch_size)
            if self.db.is_postgres:
                stmt = stmt.with_for_update(skip_locked=True)

            candidates = (await db_session.execute(stmt)).scalars().all()
            for row in candidates:
                claim_token = f"claim_{uuid.uuid4().hex[:12]}"
                next_attempts = row.attempts + 1
                lease_expiry = current_time + self.lease_seconds

                upd = (
                    update(OutboxEventORM)
                    .where(
                        OutboxEventORM.outbox_id == row.outbox_id,
                        OutboxEventORM.status == "PENDING",
                    )
                    .values(
                        status="PROCESSING",
                        locked_by=self.worker_id,
                        claim_token=claim_token,
                        locked_until=lease_expiry,
                        attempts=next_attempts,
                    )
                )
                res = await db_session.execute(upd)
                if res.rowcount != 1:
                    continue  # Claimed concurrently by another worker

                msg = OutboxMessage(
                    outbox_id=row.outbox_id,
                    session_id=row.session_id,
                    aggregate_type=row.aggregate_type,
                    aggregate_id=row.aggregate_id,
                    destination_topic=row.destination_topic,
                    event_type=row.event_type,
                    payload=dict(row.payload_json or {}),
                    idempotency_key=row.idempotency_key,
                    attempts=next_attempts,
                    created_at=row.created_at,
                    claim_token=claim_token,
                )
                claimed_items.append(
                    ClaimedOutboxItem(
                        message=msg,
                        claim_token=claim_token,
                        attempts=next_attempts,
                        max_attempts=row.max_attempts,
                        prior_history=list(row.failure_history_json or []),
                    )
                )

        return claimed_items, leases_reclaimed, leases_dead_lettered

    async def _release_missing_handler(self, item: ClaimedOutboxItem, current_time: float) -> bool:
        """Releases claim cleanly if handler vanished mid-dispatch without consuming retry budget."""
        backoff = max(0.1, self.poll_interval_seconds)
        async with self.db.session() as db_session:
            upd = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.outbox_id == item.message.outbox_id,
                    OutboxEventORM.status == "PROCESSING",
                    OutboxEventORM.claim_token == item.claim_token,
                )
                .values(
                    status="PENDING",
                    attempts=max(0, item.attempts - 1),
                    locked_by=None,
                    claim_token=None,
                    locked_until=None,
                    next_attempt_at=current_time + backoff,
                    last_error=f"Waiting for subscriber on topic '{item.message.destination_topic}'",
                )
            )
            res = await db_session.execute(upd)
            return (res.rowcount or 0) == 1

    async def _finalize_claim(
        self,
        item: ClaimedOutboxItem,
        *,
        error_text: Optional[str],
    ) -> str:
        """Transaction B: atomically finalizes DISPATCHED, PENDING retry, or DEAD_LETTER fenced by claim_token."""
        now = time.time()
        async with self.db.session() as db_session:
            if error_text is None:
                upd = (
                    update(OutboxEventORM)
                    .where(
                        OutboxEventORM.outbox_id == item.message.outbox_id,
                        OutboxEventORM.status == "PROCESSING",
                        OutboxEventORM.claim_token == item.claim_token,
                    )
                    .values(
                        status="DISPATCHED",
                        dispatched_at=now,
                        last_error=None,
                        locked_by=None,
                        claim_token=None,
                        locked_until=None,
                    )
                )
                res = await db_session.execute(upd)
                if (res.rowcount or 0) != 1:
                    logger.warning(
                        "TransactionalOutbox: Stale finalize fenced for %s (worker=%s, token=%s)",
                        item.message.outbox_id,
                        self.worker_id,
                        item.claim_token,
                    )
                    return "STALE_FENCED"
                return "DISPATCHED"

            history = list(item.prior_history)
            history.append({
                "attempt": item.attempts,
                "worker_id": self.worker_id,
                "error": error_text,
                "at": now,
            })

            if item.attempts >= item.max_attempts:
                target_status = "DEAD_LETTER"
                next_at = now
                outcome = "DEAD_LETTERED"
                logger.error(
                    "TransactionalOutbox: Dead-lettered event %s (topic=%s) after %d attempts: %s",
                    item.message.outbox_id,
                    item.message.destination_topic,
                    item.attempts,
                    error_text,
                )
            else:
                backoff = self._compute_backoff_seconds(item.attempts)
                target_status = "PENDING"
                next_at = now + backoff
                outcome = "RETRIED"
                logger.warning(
                    "TransactionalOutbox: Retry %d/%d for %s in %.2fs: %s",
                    item.attempts,
                    item.max_attempts,
                    item.message.outbox_id,
                    backoff,
                    error_text,
                )

            upd = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.outbox_id == item.message.outbox_id,
                    OutboxEventORM.status == "PROCESSING",
                    OutboxEventORM.claim_token == item.claim_token,
                )
                .values(
                    status=target_status,
                    next_attempt_at=next_at,
                    last_error=error_text,
                    failure_history_json=history,
                    locked_by=None,
                    claim_token=None,
                    locked_until=None,
                )
            )
            res = await db_session.execute(upd)
            if (res.rowcount or 0) != 1:
                logger.warning(
                    "TransactionalOutbox: Stale failure finalize fenced for %s (worker=%s, token=%s)",
                    item.message.outbox_id,
                    self.worker_id,
                    item.claim_token,
                )
                return "STALE_FENCED"
            return outcome

    async def list_dead_letters(self, limit: int = 50) -> list[OutboxEventORM]:
        async with self.db.session() as db_session:
            stmt = (
                select(OutboxEventORM)
                .where(OutboxEventORM.status == "DEAD_LETTER")
                .order_by(OutboxEventORM.created_at.desc())
                .limit(limit)
            )
            return list((await db_session.execute(stmt)).scalars().all())

    async def requeue_dead_letter(
        self,
        outbox_id: str,
        *,
        requeued_by: str = "operator",
        reset_attempts: bool = True,
    ) -> bool:
        """Moves a DEAD_LETTER row back to PENDING while preserving original failure history."""
        now = time.time()
        async with self.db.session() as db_session:
            row = await db_session.get(OutboxEventORM, outbox_id)
            if row is None or row.status != "DEAD_LETTER":
                return False
            history = list(row.failure_history_json or [])
            history.append({
                "event": "REQUEUED_FROM_DEAD_LETTER",
                "requeued_by": requeued_by,
                "previous_attempts": row.attempts,
                "previous_error": row.last_error,
                "at": now,
            })
            row.failure_history_json = history
            row.status = "PENDING"
            row.requeued_by = requeued_by
            row.last_requeued_at = now
            row.locked_by = None
            row.claim_token = None
            row.locked_until = None
            row.next_attempt_at = now
            if reset_attempts:
                row.attempts = 0
            else:
                row.max_attempts = max(row.max_attempts, row.attempts + 1)
            return True

    def start(self) -> None:
        """Starts the background relay loop when running inside an asyncio event loop."""
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._closed = False
        self._stop_event = asyncio.Event()
        self._worker_task = asyncio.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        assert self._stop_event is not None
        while not self._closed:
            try:
                stats = await self.dispatch_batch()
                if not self._closed and stats.processed >= self.batch_size:
                    continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("TransactionalOutbox: Relay cycle error: %s", exc)

            if self._closed:
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_seconds)
                break  # Stop event triggered cleanly
            except asyncio.TimeoutError:
                continue

    async def aclose(self) -> None:
        """Stops new polling cleanly and lets the active in-flight batch finish within shutdown_timeout_seconds."""
        self._closed = True
        if self._stop_event is not None:
            self._stop_event.set()
        if self._worker_task is not None and not self._worker_task.done():
            try:
                await asyncio.wait_for(self._worker_task, timeout=self.shutdown_timeout_seconds)
            except asyncio.TimeoutError:
                logger.warning(
                    "TransactionalOutbox: Active batch did not finish within %.1fs shutdown grace; cancelling.",
                    self.shutdown_timeout_seconds,
                )
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
        self._worker_task = None
