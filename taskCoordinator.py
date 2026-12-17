"""
taskCoordinator.py — Hardened background task lifecycle, concurrency, and invalidation engine.

Authority:
  Part of Stage 4 (Task Execution Plane).
  Orchestrates the asynchronous execution of multi-step Reasoner tasks while
  strictly upholding the following invariants:

Invariants & Architectural Guarantees:
  1. Authoritative Task Identity:
     Generates deterministic, cryptographically collision-resistant UUIDs (task_<uuid4_hex>)
     for all tasks. Never trusts client/Talker-supplied IDs.
  2. Strict Concurrency Management:
     Enforces per-session (max_concurrent_tasks_per_session) and global (max_global_concurrent_tasks)
     execution capacity. Excess tasks transition to QUEUED status and are drained
     via fair round-robin scheduling across sessions.
  3. Single-Owner Approval Protocol:
     Acts as the sole orchestrator of HITL approval transitions. Pending actions are durably
     persisted with exact canonical arguments (prohibiting caller overrides).
     Atomic claims are routed through ApprovalManager (approve_and_claim for APPROVE,
     record_denial for DENY).
  4. Non-Bypassable Scheduler:
     Direct dispatch of QUEUED or WAITING_APPROVAL tasks outside the scheduler is rejected.
     Approval resumption respects execution capacity limits, awaiting capacity rather than
     bypassing concurrency ceilings.
  5. Dynamic Post-Execution Freshness Barrier (ResultGate):
     Immediately before evaluating ResultGate, fetches the latest authoritative TaskRecord
     and session revision to guarantee terminal-state protection and prevent resurrection.
  6. Cooperative Cancellation & Monotonic Revision Bumps:
     Non-monotonic revision bumps are rejected. Valid revision increments cooperatively cancel
     active tasks, expire pending approvals, and supersede queued items.
  7. Hard Execution Deadlines & Uncertain External Side Effects:
     Enforces task_timeout_seconds. Resumed consequential actions that time out are conservatively
     classified as OUTCOME_UNKNOWN rather than blind failures.
"""

from __future__ import annotations

import asyncio
from collections import deque
import copy
from dataclasses import replace
import logging
import time
from typing import Any, Awaitable, Callable, Optional, TypeVar
import uuid

from approvalManager import ClaimStatus, PendingAction
from contracts import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    ContextSnapshot,
    TaskProposal,
    TaskRecord,
    TaskResult,
    TaskStatus,
    ToolReceipt,
)
from resultGate import GateDecision, ResultGate

logger = logging.getLogger("SonicCore.TaskCoordinator")

T = TypeVar("T")

# Type alias for Reasoner execution function
ReasonerCallable = Callable[
    [TaskRecord, Optional[ContextSnapshot], Optional[Callable[[], bool]]],
    Awaitable[TaskResult],
]

# Type alias for Reasoner resume function
ReasonerResumer = Callable[
    [TaskRecord, ApprovalRequest, dict[str, Any], Optional[Callable[[], bool]]],
    Awaitable[TaskResult],
]

TERMINAL_STATUSES = frozenset({
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.SUPERSEDED,
    TaskStatus.OUTCOME_UNKNOWN,
})


class TaskCoordinator:
    """Coordinates lifecycle, concurrency, revision invalidation, and execution of background tasks."""

    def __init__(
        self,
        reasoner: Any,
        result_gate: Optional[ResultGate] = None,
        approval_manager: Optional[Any] = None,
        *,
        max_concurrent_tasks_per_session: int = 3,
        max_global_concurrent_tasks: int = 10,
        task_timeout_seconds: float = 60.0,
        require_durable_approvals: bool = False,
        on_task_started: Optional[Callable[[TaskRecord], None]] = None,
        on_task_completed: Optional[Callable[[TaskResult, GateDecision], None]] = None,
        on_task_superseded: Optional[Callable[[TaskRecord, str], None]] = None,
        on_approval_requested: Optional[Callable[[TaskRecord, ApprovalRequest], None]] = None,
    ) -> None:
        """Initializes TaskCoordinator with strict configuration validation."""
        if max_concurrent_tasks_per_session < 1:
            raise ValueError(f"max_concurrent_tasks_per_session must be >= 1, got {max_concurrent_tasks_per_session}")
        if max_global_concurrent_tasks < 1:
            raise ValueError(f"max_global_concurrent_tasks must be >= 1, got {max_global_concurrent_tasks}")
        if max_concurrent_tasks_per_session > max_global_concurrent_tasks:
            raise ValueError(
                f"max_concurrent_tasks_per_session ({max_concurrent_tasks_per_session}) cannot exceed "
                f"max_global_concurrent_tasks ({max_global_concurrent_tasks})"
            )
        if task_timeout_seconds <= 0:
            raise ValueError(f"task_timeout_seconds must be > 0, got {task_timeout_seconds}")

        self.reasoner = reasoner
        self.result_gate = result_gate if result_gate is not None else ResultGate()
        self.approval_manager = approval_manager
        self.max_concurrent_tasks_per_session = max_concurrent_tasks_per_session
        self.max_global_concurrent_tasks = max_global_concurrent_tasks
        self.task_timeout_seconds = task_timeout_seconds
        self.require_durable_approvals = require_durable_approvals

        # Lifecycle callbacks
        self.on_task_started = on_task_started
        self.on_task_completed = on_task_completed
        self.on_task_superseded = on_task_superseded
        self.on_approval_requested = on_approval_requested

        # Internal registries
        self._tasks: dict[str, TaskRecord] = {}
        self._session_tasks: dict[str, set[str]] = {}
        self._session_revisions: dict[str, int] = {}
        self._cancellation_tokens: dict[str, bool] = {}
        self._in_flight_tasks: set[str] = set()
        self._running_asyncio_tasks: dict[str, asyncio.Task[TaskResult]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._queued_tasks: dict[str, list[tuple[TaskRecord, Optional[ContextSnapshot]]]] = {}

        # Fair round-robin scheduling structures
        self._session_order: deque[str] = deque()
        self._capacity_waiters: list[tuple[str, asyncio.Future[None]]] = []

        # Approval management & audit trail
        self._pending_approvals: dict[str, PendingAction] = {}
        self._archived_approvals: dict[str, ApprovalRequest] = {}

    # =========================================================================
    # 1. TASK PROPOSAL INGESTION & REGISTRATION
    # =========================================================================

    def accept_proposal(
        self,
        proposal: TaskProposal,
        session_id: str,
        turn_id: int,
        conversation_revision: int,
    ) -> TaskRecord:
        """Validates a TaskProposal and registers an authoritative TaskRecord in CREATED status.
        
        Guarantees:
          - Rejects malformed proposals (empty tool_name or invalid arguments).
          - Enforces revision freshness: rejects proposals matching older revisions.
          - Produces authoritative collision-free task_id (task_<uuid4_hex>).
          - Performs defensive deepcopy of arguments to protect against external mutation.
          - Initializes task strictly in CREATED status.
        """
        # 1. Structural validation
        if not proposal.tool_name or not isinstance(proposal.tool_name, str) or not proposal.tool_name.strip():
            raise ValueError("TaskProposal must contain a non-empty tool_name.")

        if not isinstance(proposal.arguments, dict):
            raise ValueError(f"TaskProposal arguments must be a dict, got {type(proposal.arguments).__name__}.")

        if not session_id or not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if turn_id < 0:
            raise ValueError(f"turn_id must be non-negative, got {turn_id}.")

        if conversation_revision < 0:
            raise ValueError(f"conversation_revision must be non-negative, got {conversation_revision}.")

        # 2. Revision freshness check against known session state (defaults to proposal rev on new session)
        current_session_rev = self._session_revisions.get(session_id, conversation_revision)
        if conversation_revision < current_session_rev:
            raise ValueError(
                f"Cannot accept stale proposal: proposal revision {conversation_revision} < "
                f"authoritative session revision {current_session_rev}."
            )

        # Track authoritative revision
        self._session_revisions[session_id] = max(current_session_rev, conversation_revision)

        # 3. Identity allocation & registration
        task_id = f"task_{uuid.uuid4().hex}"
        task_record = TaskRecord(
            task_id=task_id,
            session_id=session_id,
            turn_id=turn_id,
            conversation_revision=conversation_revision,
            tool_name=proposal.tool_name.strip(),
            arguments=copy.deepcopy(proposal.arguments),
            status=TaskStatus.CREATED,
            created_at=time.time(),
            intent_summary=proposal.intent_summary or f"Execute {proposal.tool_name}",
        )

        self._tasks[task_id] = task_record
        if session_id not in self._session_tasks:
            self._session_tasks[session_id] = set()
            self._queued_tasks[session_id] = []
            if session_id not in self._session_order:
                self._session_order.append(session_id)
        self._session_tasks[session_id].add(task_id)

        logger.info(
            "TaskCoordinator: Registered authoritative task %s for session %s (rev=%d, tool=%s)",
            task_id,
            session_id,
            conversation_revision,
            proposal.tool_name,
        )
        return task_record

    # =========================================================================
    # 2. CONCURRENCY SCHEDULING & DISPATCH
    # =========================================================================

    def _get_active_execution_count(self, session_id: Optional[str] = None) -> int:
        """Counts tasks that are actively claimed (in-flight or marked RUNNING)."""
        active_ids = set(self._in_flight_tasks)
        for tid, t in self._tasks.items():
            if t.status == TaskStatus.RUNNING:
                active_ids.add(tid)

        if session_id is None:
            return len(active_ids)
        return sum(
            1 for tid in active_ids
            if tid in self._tasks and self._tasks[tid].session_id == session_id
        )

    def _can_schedule_task(self, session_id: str) -> bool:
        """Checks whether global and per-session capacity limits allow starting a task."""
        if self._get_active_execution_count() >= self.max_global_concurrent_tasks:
            return False
        if self._get_active_execution_count(session_id) >= self.max_concurrent_tasks_per_session:
            return False
        return True

    def schedule_task(
        self,
        task_id: str,
        context: Optional[ContextSnapshot] = None,
    ) -> TaskRecord:
        """Schedules a task for execution, subject to global and session concurrency limits."""
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")

        if task.status != TaskStatus.CREATED:
            raise ValueError(f"Cannot schedule task '{task_id}' in status {task.status.value}.")

        # Guard: Context snapshot revision agreement before any state mutation
        if context is not None and context.conversation_revision != task.conversation_revision:
            raise ValueError(
                f"ContextSnapshot revision {context.conversation_revision} does not match "
                f"task revision {task.conversation_revision}."
            )

        session_id = task.session_id

        if not self._can_schedule_task(session_id):
            # Concurrency limit reached -> transition to QUEUED
            task = replace(task, status=TaskStatus.QUEUED)
            self._tasks[task_id] = task
            self._queued_tasks[session_id].append((task, context))
            if session_id not in self._session_order:
                self._session_order.append(session_id)
            logger.info(
                "TaskCoordinator: Concurrency limit reached (active=%d). Task %s QUEUED.",
                self._get_active_execution_count(session_id),
                task_id,
            )
            return task

        # Capacity available -> transition to RUNNING and spawn execution
        return self._start_task_execution(task, context)

    def _start_task_execution(
        self,
        task: TaskRecord,
        context: Optional[ContextSnapshot] = None,
    ) -> TaskRecord:
        """Transitions task to RUNNING and spawns background execution."""
        task_id = task.task_id
        updated_task = replace(task, status=TaskStatus.RUNNING, started_at=time.time())
        self._tasks[task_id] = updated_task

        if self.on_task_started:   
            try:
                self.on_task_started(updated_task)
            except Exception as exc:
                logger.error("Error in on_task_started callback: %s", exc)

        # In asyncio environments, spawn background task if a loop is running
        try:
            loop = asyncio.get_running_loop()
            async_task = loop.create_task(self.dispatch_task(task_id, context))
            self._running_asyncio_tasks[task_id] = async_task
            async_task.add_done_callback(lambda _t: self._running_asyncio_tasks.pop(task_id, None))
        except RuntimeError:
            # No running event loop (e.g. caller is awaiting dispatch_task directly or in sync driver)
            pass

        return updated_task

    # =========================================================================
    # 3. ASYNC TASK DISPATCH & EXECUTION ENGINE
    # =========================================================================

    async def dispatch_task(
        self,
        task_id: str,
        context: Optional[ContextSnapshot] = None,
    ) -> TaskResult:
        """Asynchronously runs the task through Reasoner, bounded by ResultGate.
        
        Guarantees:
          - Enforces single-execution claim: rejects duplicate concurrent dispatch.
          - Rejects dispatch of terminal tasks.
          - Rejects manual dispatch bypass for QUEUED or WAITING_APPROVAL tasks.
          - Validates ContextSnapshot revision matches task revision.
          - Injects cooperative cancellation check bound to session revision.
          - Wraps with hard execution deadline (task_timeout_seconds).
          - Evaluates ResultGate using latest authoritative task record and session revision.
          - Drains global queued tasks fairly upon completion.
        """
        # Guard 1: Single-execution claim
        if task_id in self._in_flight_tasks:
            raise RuntimeError(f"Task '{task_id}' is already executing in-flight.")

        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")

        # Guard 2: Reject dispatch of terminal tasks
        if task.status in TERMINAL_STATUSES:
            raise ValueError(f"Cannot dispatch task '{task_id}' in terminal status {task.status.value}.")

        # Guard 3: Reject manual dispatch bypass of scheduler and approval boundaries
        if task.status == TaskStatus.QUEUED:
            raise ValueError(
                f"Cannot dispatch task '{task_id}' in status QUEUED directly. "
                "Task must be scheduled and dequeued via schedule_task() / _drain_queues()."
            )
        if task.status == TaskStatus.WAITING_APPROVAL:
            raise ValueError(
                f"Cannot dispatch task '{task_id}' in status WAITING_APPROVAL directly. "
                "Must use resume_approved_task() to authorize resumption."
            )

        session_id = task.session_id

        # Guard 4: If task is in CREATED, ensure concurrency capacity is respected
        if task.status == TaskStatus.CREATED:
            if not self._can_schedule_task(session_id):
                raise RuntimeError(
                    f"Cannot dispatch task '{task_id}': concurrency limit reached. "
                    "Use schedule_task() to queue."
                )
            task = replace(task, status=TaskStatus.RUNNING, started_at=task.started_at or time.time())
            self._tasks[task_id] = task
            if self.on_task_started:
                try:
                    self.on_task_started(task)
                except Exception as exc:
                    logger.error("Error in on_task_started callback: %s", exc)

        # Guard 5: Context snapshot revision agreement
        if context is not None and context.conversation_revision != task.conversation_revision:
            raise ValueError(
                f"ContextSnapshot revision {context.conversation_revision} does not match "
                f"task revision {task.conversation_revision}."
            )

        self._in_flight_tasks.add(task_id)

        try:
            # Cooperative cancellation check
            def is_cancelled() -> bool:
                if self._cancellation_tokens.get(task_id, False):
                    return True
                curr_rev = self._session_revisions.get(session_id, task.conversation_revision)
                return curr_rev > task.conversation_revision

            raw_result: TaskResult
            try:
                if is_cancelled():
                    raw_result = self._make_cancelled_result(task, "Task cancelled prior to execution.")
                else:
                    raw_result = await self._execute_with_reasoner(task, context, is_cancelled)

            except asyncio.CancelledError:
                raw_result = self._make_cancelled_result(task, "Task execution cancelled via asyncio.")
            except asyncio.TimeoutError:
                logger.warning("TaskCoordinator: Task %s timed out after %.1fs", task_id, self.task_timeout_seconds)
                raw_result = self._make_timeout_result(task, is_resumed_action=False)
            except Exception as exc:
                logger.exception("TaskCoordinator: Unhandled exception during task %s: %s", task_id, exc)
                raw_result = self._make_failed_result(task, f"Unhandled execution error: {exc}")

            # Post-execution ResultGate evaluation (fetches dynamically updated latest revision and authoritative task)
            latest_rev = self._session_revisions.get(session_id, task.conversation_revision)
            latest_task = self._tasks[task_id]
            gate_decision = self.result_gate.evaluate(
                raw_result,
                current_revision=latest_rev,
                session_id=session_id,
                expected_task=latest_task,
            )

            final_result = await self._apply_gate_decision(latest_task, raw_result, gate_decision)
            return final_result

        finally:
            self._in_flight_tasks.discard(task_id)
            self._wake_capacity_waiters()
            self._drain_queues()

    async def _execute_with_reasoner(
        self,
        task: TaskRecord,
        context: Optional[ContextSnapshot],
        is_cancelled: Callable[[], bool],
    ) -> TaskResult:
        """Invokes Reasoner.execute_task bounded by task_timeout_seconds."""
        if hasattr(self.reasoner, "execute_task"):
            coro = self.reasoner.execute_task(task, context=context, is_cancelled=is_cancelled)
        elif callable(self.reasoner):
            coro = self.reasoner(task, context, is_cancelled)
        else:
            raise TypeError(f"Reasoner {type(self.reasoner)} does not provide execute_task.")

        has_loop = False
        try:
            asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False

        if has_loop and self.task_timeout_seconds > 0:
            return await asyncio.wait_for(coro, timeout=self.task_timeout_seconds)
        return await coro

    # =========================================================================
    # 4. RESULT GATE APPLICATION & STATE TRANSITIONS
    # =========================================================================

    async def _apply_gate_decision(
        self,
        task: TaskRecord,
        raw_result: TaskResult,
        gate_decision: GateDecision,
    ) -> TaskResult:
        """Applies GateDecision to internal registries and notifies observers."""
        task_id = task.task_id
        now = time.time()
        
        # Always read latest authoritative task to prevent overwriting cancellation
        current_authoritative = self._tasks.get(task_id, task)

        if gate_decision.is_accepted:
            effective_result = raw_result
            if effective_result.status == TaskStatus.WAITING_APPROVAL:
                # HITL Pause: record durable PendingAction envelope
                updated_task = replace(
                    current_authoritative,
                    status=TaskStatus.WAITING_APPROVAL,
                    completed_at=None,
                )
                self._tasks[task_id] = updated_task
                if effective_result.approval_request:
                    app_req = effective_result.approval_request
                    
                    # Extract exact action arguments from result output as a deepcopy
                    action_args: dict[str, Any] = {}
                    if isinstance(effective_result.output, dict):
                        action_args = effective_result.output.get("arguments", {})

                    pending_action = PendingAction(
                        task_id=task_id,
                        approval_request=app_req,
                        action_name=app_req.action_name,
                        action_arguments=copy.deepcopy(action_args),
                    )
                    self._pending_approvals[app_req.approval_id] = pending_action
                    
                    # Durably persist to ApprovalManager BEFORE notifying the observer
                    if self.approval_manager is not None and hasattr(self.approval_manager, "persist_pending"):
                        res = self.approval_manager.persist_pending(pending_action)
                        if asyncio.iscoroutine(res):
                            await res

                    # Notify HITL observer ONLY AFTER successful durable persistence!
                    if self.on_approval_requested:
                        try:
                            self.on_approval_requested(updated_task, app_req)
                        except Exception as exc:
                            logger.error("Error in on_approval_requested callback: %s", exc)

                return effective_result
            else:
                # Terminal Completion (SUCCEEDED, FAILED, CANCELLED, OUTCOME_UNKNOWN)
                updated_task = replace(
                    current_authoritative,
                    status=effective_result.status,
                    completed_at=now,
                    error=None if effective_result.status == TaskStatus.SUCCEEDED else str(effective_result.output),
                )
                self._tasks[task_id] = updated_task

                if self.on_task_completed:
                    try:
                        self.on_task_completed(effective_result, gate_decision)
                    except Exception as exc:
                        logger.error("Error in on_task_completed callback: %s", exc)

                return effective_result

        elif gate_decision.is_superseded:

            effective_result = gate_decision.sanitized_result or raw_result
            
            # Maintain explicit cancellation if task was explicitly cancelled
            target_status = TaskStatus.SUPERSEDED
            if current_authoritative.status == TaskStatus.CANCELLED:
                target_status = TaskStatus.CANCELLED

            updated_task = replace(
                current_authoritative,
                status=target_status,
                completed_at=current_authoritative.completed_at or now,
                error=current_authoritative.error or gate_decision.reason,
            )
            self._tasks[task_id] = updated_task

            if self.on_task_superseded:
                try:
                    self.on_task_superseded(updated_task, gate_decision.reason)
                except Exception as exc:
                    logger.error("Error in on_task_superseded callback: %s", exc)

            if self.on_task_completed:
                try:
                    self.on_task_completed(effective_result, gate_decision)
                except Exception as exc:
                    logger.error("Error in on_task_completed callback: %s", exc)

            return effective_result

        else:
            # GateStatus.REJECTED
            updated_task = replace(
                current_authoritative,
                status=TaskStatus.FAILED,
                completed_at=now,
                error=gate_decision.reason,
            )
            self._tasks[task_id] = updated_task

            rejected_result = TaskResult(
                task_id=task.task_id,
                session_id=task.session_id,
                turn_id=task.turn_id,
                conversation_revision=task.conversation_revision,
                tool_name=task.tool_name,
                output={"error": gate_decision.reason},
                receipt=ToolReceipt(
                    tool_call_id="gate_rejected",
                    tool_name=task.tool_name,
                    summary=f"Rejected by ResultGate: {gate_decision.reason}",
                    success=False,
                ),
                status=TaskStatus.FAILED,
                intent_summary=task.intent_summary,
            )

            if self.on_task_completed:
                try:
                    self.on_task_completed(rejected_result, gate_decision)
                except Exception as exc:
                    logger.error("Error in on_task_completed callback: %s", exc)

            return rejected_result

    # =========================================================================
    # 5. ATOMIC REVISION BUMP & CANCELLATION
    # =========================================================================

    def handle_revision_bump(self, session_id: str, new_revision: int) -> list[TaskRecord]:
        """Atomic Invalidation: Cancels and supersedes tasks when revision bumps monotonically."""
        current_highest = self._session_revisions.get(session_id, 0)
        if new_revision <= current_highest:
            logger.warning(
                "TaskCoordinator: Ignoring non-monotonic revision bump for session %s (new=%d <= current=%d)",
                session_id,
                new_revision,
                current_highest,
            )
            return []

        self._session_revisions[session_id] = new_revision
        superseded_tasks: list[TaskRecord] = []
        task_ids = list(self._session_tasks.get(session_id, set()))

        # 1. Prune and invalidate queued tasks
        queued_items = self._queued_tasks.get(session_id, [])
        valid_queued: list[tuple[TaskRecord, Optional[ContextSnapshot]]] = []
        for q_task, q_ctx in queued_items:
            if q_task.conversation_revision < new_revision:
                sup_task = replace(
                    q_task,
                    status=TaskStatus.SUPERSEDED,
                    completed_at=time.time(),
                    error=f"Superseded by revision {new_revision} while queued",
                )
                self._tasks[q_task.task_id] = sup_task
                superseded_tasks.append(sup_task)
                if self.on_task_superseded:
                    try:
                        self.on_task_superseded(sup_task, f"Superseded by revision {new_revision} while queued")
                    except Exception as exc:
                        logger.error("Error in on_task_superseded callback: %s", exc)
            else:
                valid_queued.append((q_task, q_ctx))
        self._queued_tasks[session_id] = valid_queued

        # 2. Invalidate active and running tasks cooperatively
        for tid in task_ids:
            task = self._tasks.get(tid)
            if not task:
                continue

            if task.conversation_revision < new_revision:
                if task.status in (
                    TaskStatus.CREATED,
                    TaskStatus.RUNNING,
                    TaskStatus.WAITING_APPROVAL,
                ):
                    # Flag cooperative cancellation token
                    self._cancellation_tokens[tid] = True

                    # Authoritatively expire pending approvals for this task
                    self._expire_approvals_for_task(tid)

                    sup_task = replace(
                        task,
                        status=TaskStatus.SUPERSEDED,
                        completed_at=time.time(),
                        error=f"Superseded by conversation revision {new_revision}",
                    )
                    self._tasks[tid] = sup_task
                    superseded_tasks.append(sup_task)

                    if self.on_task_superseded:
                        try:
                            self.on_task_superseded(sup_task, f"Conversation revision bumped to {new_revision}")
                        except Exception as exc:
                            logger.error("Error in on_task_superseded callback: %s", exc)

        logger.info(
            "TaskCoordinator: Handled revision bump to %d for session %s. Superseded %d tasks.",
            new_revision,
            session_id,
            len(superseded_tasks),
        )
        return superseded_tasks

    def cancel_task(self, task_id: str, reason: str = "Explicit cancellation") -> Optional[TaskRecord]:
        """Explicitly cancels a single task by ID."""
        return self._terminate_task_with_status(
            task_id,
            target_status=TaskStatus.CANCELLED,
            reason=reason,
        )

    def supersede_task(self, task_id: str, reason: str = "Superseded by newer intent") -> Optional[TaskRecord]:
        """Atomically marks a single task SUPERSEDED (replaced by a newer task) and expires its approvals."""
        return self._terminate_task_with_status(
            task_id,
            target_status=TaskStatus.SUPERSEDED,
            reason=reason,
        )

    def _terminate_task_with_status(
        self,
        task_id: str,
        *,
        target_status: TaskStatus,
        reason: str,
    ) -> Optional[TaskRecord]:
        task = self._tasks.get(task_id)
        if not task:
            return None

        if task.status in TERMINAL_STATUSES:
            return task  # Already terminal

        self._cancellation_tokens[task_id] = True

        session_id = task.session_id
        if session_id in self._queued_tasks:
            self._queued_tasks[session_id] = [
                (t, ctx) for (t, ctx) in self._queued_tasks[session_id] if t.task_id != task_id
            ]

        # Authoritatively expire pending approvals
        self._expire_approvals_for_task(task_id)

        terminated_task = replace(
            task,
            status=target_status,
            completed_at=time.time(),
            error=reason,
        )
        self._tasks[task_id] = terminated_task

        self._wake_capacity_waiters()
        self._drain_queues()
        return terminated_task

    # =========================================================================
    # 6. APPROVAL RESUMPTION PROTOCOL
    # =========================================================================

    async def resume_approved_task(
        self,
        task_id: str,
        approval_decision: ApprovalDecision,
        current_revision: int,
    ) -> TaskResult:
        """Atomically consumes a pending approval and resumes execution."""
        # Guard 1: Single-execution claim
        if task_id in self._in_flight_tasks:
            raise RuntimeError(f"Task '{task_id}' is already executing in-flight.")

        task = self._tasks.get(task_id)
        if not task:
            raise KeyError(f"Task '{task_id}' not found.")

        if task.status != TaskStatus.WAITING_APPROVAL:
            raise ValueError(
                f"Cannot resume task '{task_id}' in status {task.status.value}. Expected WAITING_APPROVAL."
            )

        session_id = task.session_id

        # Guard 2: Revision freshness check against BOTH session history and caller argument
        curr_sess_rev = self._session_revisions.get(session_id, task.conversation_revision)
        if task.conversation_revision != current_revision or task.conversation_revision < curr_sess_rev:
            raise ValueError(
                f"Cannot resume stale task: task revision {task.conversation_revision} != "
                f"caller revision {current_revision} (authoritative session revision: {curr_sess_rev})."
            )

        # Guard 3: Strict decision validation
        decision_str = approval_decision.decision.strip().upper()
        if decision_str not in {"APPROVE", "DENY"}:
            raise ValueError(f"Invalid approval decision '{approval_decision.decision}'. Expected 'APPROVE' or 'DENY'.")

        # Guard 4: Validate binding BEFORE consuming
        approval_id = approval_decision.approval_id
        pending_action = self._pending_approvals.get(approval_id)
        if pending_action is None:
            raise ValueError(f"Approval '{approval_id}' not found or already consumed.")

        if pending_action.task_id != task_id:
            raise ValueError(
                f"Approval '{approval_id}' is bound to task {pending_action.task_id}, not {task_id}."
            )

        base_req = pending_action.approval_request

        # Guard 5: Expiration check BEFORE consumption
        now = time.time()
        if base_req.expires_at > 0 and now > base_req.expires_at:
            self._pending_approvals.pop(approval_id, None)
            expired_req = replace(base_req, status=ApprovalStatus.EXPIRED)
            self._archived_approvals[approval_id] = expired_req
            if self.approval_manager is not None and hasattr(self.approval_manager, "record_expiration"):
                try:
                    await self.approval_manager.record_expiration(approval_id)
                except Exception as exc:
                    logger.error("Error recording expiration in ApprovalManager: %s", exc)
            logger.warning("TaskCoordinator: Approval %s for task %s expired at %.1f (now=%.1f)", approval_id, task_id, base_req.expires_at, now)
            raise ValueError(f"Approval request '{approval_id}' has expired and cannot be resumed.")

        # Guard 6: Fail closed when durable approvals are required and no manager is injected
        if self.require_durable_approvals and self.approval_manager is None:
            raise RuntimeError("Durable approvals required but no ApprovalManager is configured.")

        # =====================================================================
        # HANDLE USER DENIAL (Record denial without claiming approval)
        # =====================================================================
        if decision_str == "DENY":
            self._pending_approvals.pop(approval_id, None)
            logger.info("TaskCoordinator: User DENIED approval %s for task %s", approval_id, task_id)
            denied_req = replace(base_req, status=ApprovalStatus.DENIED)
            self._archived_approvals[approval_id] = denied_req
            if self.approval_manager is not None and hasattr(self.approval_manager, "record_denial"):
                try:
                    await self.approval_manager.record_denial(approval_id, reason="User denied authorization")
                except Exception as exc:
                    logger.error("Error recording denial in ApprovalManager: %s", exc)

            denied_result = TaskResult(
                task_id=task.task_id,
                session_id=task.session_id,
                turn_id=task.turn_id,
                conversation_revision=task.conversation_revision,
                tool_name=task.tool_name,
                output={"status": "denied", "action_name": pending_action.action_name},
                receipt=ToolReceipt(
                    tool_call_id=base_req.approval_id,
                    tool_name=pending_action.action_name,
                    summary=f"Action '{pending_action.action_name}' cancelled (user denied authorization)",
                    success=False,
                ),
                status=TaskStatus.CANCELLED,
                intent_summary=task.intent_summary,
            )

            latest_rev = self._session_revisions.get(session_id, current_revision)
            latest_task = self._tasks.get(task_id, task)
            gate_decision = self.result_gate.evaluate(
                denied_result,
                current_revision=latest_rev,
                session_id=session_id,
                expected_task=latest_task,
            )
            final_res = await self._apply_gate_decision(latest_task, denied_result, gate_decision)
            self._wake_capacity_waiters()
            self._drain_queues()
            return final_res

        # =====================================================================
        # HANDLE USER APPROVAL (Reserve capacity first, then claim atomically)
        # =====================================================================
        
        # 1. Enforce execution capacity limits BEFORE burning one-time approval claim token
        if not self._can_schedule_task(session_id):
            await self._wait_for_capacity(session_id)

        # 2. Post-capacity race check: verify task and revision did not change while waiting for slot
        curr_sess_rev = self._session_revisions.get(session_id, task.conversation_revision)
        if curr_sess_rev > task.conversation_revision:
            logger.info("TaskCoordinator: Revision bumped while awaiting capacity for task %s", task_id)
            raw_res = self._make_cancelled_result(task, f"Session revision bumped to {curr_sess_rev} while awaiting capacity")
            gate_dec = self.result_gate.evaluate(raw_res, current_revision=curr_sess_rev, session_id=session_id, expected_task=self._tasks.get(task_id, task))
            return await self._apply_gate_decision(self._tasks.get(task_id, task), raw_res, gate_dec)

        latest_task = self._tasks.get(task_id, task)
        if latest_task.status in TERMINAL_STATUSES:
            logger.info("TaskCoordinator: Task %s was terminated while awaiting capacity", task_id)
            raw_res = self._make_cancelled_result(task, f"Task was {latest_task.status.value} while awaiting capacity")
            gate_dec = self.result_gate.evaluate(raw_res, current_revision=curr_sess_rev, session_id=session_id, expected_task=latest_task)
            return await self._apply_gate_decision(latest_task, raw_res, gate_dec)

        # 3. Atomically claim via ApprovalManager BEFORE consuming local pending entry
        # so unexpected transient errors do not prematurely discard the record.
        if self.approval_manager is not None:
            idempotency_key = f"exec:{approval_id}"
            if hasattr(self.approval_manager, "approve_and_claim"):
                claim_res = await self.approval_manager.approve_and_claim(approval_id, idempotency_key=idempotency_key)
                if isinstance(claim_res, ClaimStatus):
                    if claim_res == ClaimStatus.ALREADY_CLAIMED:
                        self._pending_approvals.pop(approval_id, None)
                        raise RuntimeError(
                            f"Approval '{approval_id}' has already been claimed for execution (key: {idempotency_key}). Duplicate execution prevented."
                        )
                    elif claim_res != ClaimStatus.NEWLY_CLAIMED:
                        self._pending_approvals.pop(approval_id, None)
                        raise ValueError(f"Approval '{approval_id}' cannot be claimed (status: {claim_res.value}).")
                elif not claim_res:
                    self._pending_approvals.pop(approval_id, None)
                    raise ValueError(f"Approval '{approval_id}' already consumed or invalid in ApprovalManager.")
            elif hasattr(self.approval_manager, "consume_approved"):
                claimed = await self.approval_manager.consume_approved(approval_id, idempotency_key=idempotency_key)
                if not claimed:
                    self._pending_approvals.pop(approval_id, None)
                    raise ValueError(f"Approval '{approval_id}' already consumed or invalid in ApprovalManager.")

        # 4. Consume from local pending store once claim succeeded
        self._pending_approvals.pop(approval_id, None)

        logger.info("TaskCoordinator: User APPROVED %s for task %s", approval_id, task_id)
        approved_req = replace(base_req, status=ApprovalStatus.APPROVED)
        self._archived_approvals[approval_id] = approved_req

        # Exact persisted action arguments (prohibiting unauthorized parameter overrides)
        effective_args = copy.deepcopy(pending_action.action_arguments)

        # Update task back to RUNNING before delegating to Reasoner
        updated_task = replace(task, status=TaskStatus.RUNNING)
        self._tasks[task_id] = updated_task
        self._in_flight_tasks.add(task_id)

        try:
            # Cooperative cancellation check
            def is_cancelled() -> bool:
                if self._cancellation_tokens.get(task_id, False):
                    return True
                curr_rev = self._session_revisions.get(session_id, task.conversation_revision)
                return curr_rev > task.conversation_revision

            raw_result: TaskResult
            try:
                if is_cancelled():
                    raw_result = self._make_cancelled_result(task, "Task cancelled prior to resumed execution.")
                else:
                    raw_result = await self._resume_with_reasoner(
                        task, approved_req, effective_args, is_cancelled
                    )
            except asyncio.CancelledError:
                raw_result = self._make_cancellation_result(
                    task,
                    TaskStatus.OUTCOME_UNKNOWN,
                    "Resumed action cancelled in-flight (external side effect uncertain).",
                )
            except asyncio.TimeoutError:
                logger.warning("TaskCoordinator: Resumed task %s timed out after %.1fs", task_id, self.task_timeout_seconds)
                raw_result = self._make_timeout_result(task, is_resumed_action=True)
            except Exception as exc:
                logger.exception("TaskCoordinator: Error resuming task %s: %s", task_id, exc)
                raw_result = self._make_failed_result(task, f"Resumption error: {exc}")

            # Post-execution ResultGate evaluation with dynamically fetched latest revision and task
            latest_rev = self._session_revisions.get(session_id, current_revision)
            latest_task = self._tasks[task_id]
            gate_decision = self.result_gate.evaluate(
                raw_result,
                current_revision=latest_rev,
                session_id=session_id,
                expected_task=latest_task,
            )

            final_result = await self._apply_gate_decision(latest_task, raw_result, gate_decision)  
            return final_result

        finally:
            self._in_flight_tasks.discard(task_id)
            self._wake_capacity_waiters()
            self._drain_queues()

    async def _wait_for_capacity(self, session_id: str) -> None:
        """Asynchronously waits until global and per-session capacity allows scheduling."""
        has_loop = False
        try:
            loop = asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False

        if not has_loop:
            if not self._can_schedule_task(session_id):
                raise RuntimeError(
                    f"Concurrency limit reached for session {session_id} and no event loop to await capacity."
                )
            return

        while not self._can_schedule_task(session_id):
            fut: asyncio.Future[None] = loop.create_future()
            self._capacity_waiters.append((session_id, fut))
            try:
                await fut
            except asyncio.CancelledError:
                if (session_id, fut) in self._capacity_waiters:
                    self._capacity_waiters.remove((session_id, fut))
                raise

    def _wake_capacity_waiters(self) -> None:
        """Wakes up any pending capacity waiters whose sessions now have available capacity."""
        if not self._capacity_waiters:
            return
        remaining: list[tuple[str, asyncio.Future[None]]] = []
        for sid, fut in self._capacity_waiters:
            if not fut.done() and self._can_schedule_task(sid):
                fut.set_result(None)
            elif not fut.done():
                remaining.append((sid, fut))
        self._capacity_waiters = remaining

    async def _resume_with_reasoner(
        self,
        task: TaskRecord,
        app_req: ApprovalRequest,
        effective_args: dict[str, Any],
        is_cancelled: Callable[[], bool],
    ) -> TaskResult:
        """Invokes Reasoner.resume_approved_task bounded by task_timeout_seconds."""
        if hasattr(self.reasoner, "resume_approved_task"):
            coro = self.reasoner.resume_approved_task(
                task,
                approval_req=app_req,
                approved_arguments=effective_args,
                is_cancelled=is_cancelled,
            )
        else:
            raise TypeError(f"Reasoner {type(self.reasoner)} does not provide resume_approved_task.")

        has_loop = False
        try:
            asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False

        if has_loop and self.task_timeout_seconds > 0:
            return await asyncio.wait_for(coro, timeout=self.task_timeout_seconds)
        return await coro

    # =========================================================================
    # 7. CONCURRENCY QUEUE MANAGEMENT
    # =========================================================================

    def _drain_queues(self) -> list[TaskRecord]:
        """Pops and launches queued tasks across sessions while capacity permits (fair round-robin)."""
        started: list[TaskRecord] = []

        # Ensure all active session keys are represented in the round-robin deque
        for sid in self._queued_tasks.keys():
            if sid not in self._session_order:
                self._session_order.append(sid)

        while self._get_active_execution_count() < self.max_global_concurrent_tasks:
            # Find sessions with queued tasks that haven't hit their per-session limit
            eligible_sessions = [
                sid for sid in self._session_order
                if self._queued_tasks.get(sid) and self._get_active_execution_count(sid) < self.max_concurrent_tasks_per_session
            ]
            if not eligible_sessions:
                break

            # Rotate deque to ensure fair round-robin scheduling across sessions
            self._session_order.rotate(-1)

            dispatched_in_pass = False
            for sid in eligible_sessions:
                if self._get_active_execution_count() >= self.max_global_concurrent_tasks:
                    break
                if self._get_active_execution_count(sid) >= self.max_concurrent_tasks_per_session:
                    continue
                if not self._queued_tasks.get(sid):
                    continue

                next_task, next_ctx = self._queued_tasks[sid].pop(0)
                curr_rev = self._session_revisions.get(sid, next_task.conversation_revision)
                if next_task.conversation_revision < curr_rev:
                    sup_task = replace(
                        next_task,
                        status=TaskStatus.SUPERSEDED,
                        completed_at=time.time(),
                        error=f"Superseded by revision {curr_rev} while in queue",
                    )
                    self._tasks[next_task.task_id] = sup_task
                    if self.on_task_superseded:
                        try:
                            self.on_task_superseded(sup_task, f"Superseded by revision {curr_rev} while in queue")
                        except Exception as exc:
                            logger.error("Error in on_task_superseded callback: %s", exc)
                    continue

                logger.info(
                    "TaskCoordinator: Draining queue. Starting task %s for session %s.",
                    next_task.task_id,
                    sid,
                )
                started_task = self._start_task_execution(next_task, next_ctx)
                started.append(started_task)
                dispatched_in_pass = True

            if not dispatched_in_pass:
                break

        return started

    def _expire_approvals_for_task(self, task_id: str) -> None:
        """Authoritatively marks any pending approvals for a task as EXPIRED."""
        for app_id, pending in list(self._pending_approvals.items()):
            if pending.task_id == task_id:
                self._pending_approvals.pop(app_id, None)
                expired_req = replace(pending.approval_request, status=ApprovalStatus.EXPIRED)
                self._archived_approvals[app_id] = expired_req
                if self.approval_manager is not None:
                    if hasattr(self.approval_manager, "record_expiration_sync"):
                        try:
                            self.approval_manager.record_expiration_sync(app_id)
                        except Exception as exc:
                            logger.error("Error syncing expiration in ApprovalManager: %s", exc)
                    elif hasattr(self.approval_manager, "record_expiration"):
                        try:
                            loop = asyncio.get_running_loop()
                            t = loop.create_task(self.approval_manager.record_expiration(app_id))
                            self._background_tasks.add(t)
                            t.add_done_callback(self._background_tasks.discard)
                        except RuntimeError:
                            logger.warning(
                                "TaskCoordinator: Could not asynchronously expire approval %s (no running loop).",
                                app_id,
                            )
                logger.info("TaskCoordinator: Expired pending approval %s for task %s", app_id, task_id)

    async def aclose(self) -> None:
        """Cancels in-flight tasks, clears capacity waiters, and drains background tasks cleanly."""
        for tid in list(self._tasks.keys()):
            self._cancellation_tokens[tid] = True

        for _, fut in list(self._capacity_waiters):
            if not fut.done():
                fut.cancel()
        self._capacity_waiters.clear()

        tasks_to_drain: list[asyncio.Task[Any]] = []
        for t in list(self._running_asyncio_tasks.values()):
            if not t.done():
                t.cancel()
            tasks_to_drain.append(t)
        self._running_asyncio_tasks.clear()

        for t in list(self._background_tasks):
            tasks_to_drain.append(t)

        if tasks_to_drain:
            await asyncio.gather(*tasks_to_drain, return_exceptions=True)
        self._background_tasks.clear()

    # =========================================================================
    # 8. RESULT SYNTHESIS HELPERS
    # =========================================================================

    def _make_cancelled_result(self, task: TaskRecord, reason: str) -> TaskResult:
        return self._make_cancellation_result(task, TaskStatus.CANCELLED, reason)

    def _make_cancellation_result(self, task: TaskRecord, status: TaskStatus, reason: str) -> TaskResult:
        receipt = ToolReceipt(
            tool_call_id="interrupted",
            tool_name=task.tool_name,
            summary=f"Cancelled: {reason}",
            success=False,
        )
        return TaskResult(
            task_id=task.task_id,
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=task.conversation_revision,
            tool_name=task.tool_name,
            output={"cancelled": True, "reason": reason},
            receipt=receipt,
            status=status,
            intent_summary=task.intent_summary,
        )

    def _make_timeout_result(self, task: TaskRecord, is_resumed_action: bool) -> TaskResult:
        status = TaskStatus.OUTCOME_UNKNOWN if is_resumed_action else TaskStatus.FAILED
        summary = (
            f"Timeout after {self.task_timeout_seconds}s on external consequential action (side-effect uncertain)."
            if is_resumed_action
            else f"Task exceeded hard execution timeout ({self.task_timeout_seconds}s)."
        )
        receipt = ToolReceipt(
            tool_call_id="timeout",
            tool_name=task.tool_name,
            summary=summary,
            success=False,
        )
        return TaskResult(
            task_id=task.task_id,
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=task.conversation_revision,
            tool_name=task.tool_name,
            output={"timeout": True, "status": status.value, "error": summary},
            receipt=receipt,
            status=status,
            intent_summary=task.intent_summary,
        )

    def _make_failed_result(self, task: TaskRecord, error_msg: str) -> TaskResult:
        receipt = ToolReceipt(
            tool_call_id="execution_error",
            tool_name=task.tool_name,
            summary=error_msg[:120],
            success=False,
        )
        return TaskResult(
            task_id=task.task_id,
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=task.conversation_revision,
            tool_name=task.tool_name,
            output={"error": error_msg},
            receipt=receipt,
            status=TaskStatus.FAILED,
            intent_summary=task.intent_summary,
        )

    # =========================================================================
    # 9. PUBLIC STATE INSPECTION (TELEMETRY & QUERY)
    # =========================================================================

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        return self._tasks.get(task_id)

    def get_session_tasks(self, session_id: str) -> list[TaskRecord]:
        task_ids = self._session_tasks.get(session_id, set())
        return [self._tasks[tid] for tid in task_ids if tid in self._tasks]

    def get_active_tasks(self, session_id: str) -> list[TaskRecord]:
        """Returns non-terminal active tasks for a session."""
        return [
            t for t in self.get_session_tasks(session_id)
            if t.status not in TERMINAL_STATUSES
        ]

    def get_queued_tasks(self, session_id: str) -> list[TaskRecord]:
        return [t for t, _ in self._queued_tasks.get(session_id, [])]

    def get_pending_action(self, approval_id: str) -> Optional[PendingAction]:
        """Returns a defensive copy of the pending action envelope."""
        pending = self._pending_approvals.get(approval_id)
        if pending is None:
            return None
        return replace(
            pending,
            action_arguments=copy.deepcopy(pending.action_arguments),
        )

    def get_pending_approval(self, approval_id: str) -> Optional[ApprovalRequest]:
        """Retrieves a pending approval request if still active and unconsumed."""
        if approval_id in self._pending_approvals:
            return self._pending_approvals[approval_id].approval_request
        return None

    def get_approval(self, approval_id: str) -> Optional[ApprovalRequest]:
        if approval_id in self._pending_approvals:
            return self._pending_approvals[approval_id].approval_request
        return self._archived_approvals.get(approval_id)

    def rehydrate_session_state(
        self,
        session_id: str,
        *,
        revision: int,
        tasks: list[TaskRecord],
        pending_actions: list[PendingAction],
    ) -> None:
        """Restores persisted session tasks and pending approvals after process restart."""
        prev_rev = self._session_revisions.get(session_id, 0)
        self._session_revisions[session_id] = max(prev_rev, revision)
        if session_id not in self._session_tasks:
            self._session_tasks[session_id] = set()
            self._queued_tasks[session_id] = []
            if session_id not in self._session_order:
                self._session_order.append(session_id)

        for t in tasks:
            if t.task_id not in self._tasks:
                self._tasks[t.task_id] = t
            self._session_tasks[session_id].add(t.task_id)

        for pending in pending_actions:
            app_id = pending.approval_request.approval_id
            if app_id not in self._pending_approvals and app_id not in self._archived_approvals:
                self._pending_approvals[app_id] = pending
