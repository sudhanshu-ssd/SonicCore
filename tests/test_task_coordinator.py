"""
test_task_coordinator.py — Comprehensive unit tests for TaskCoordinator.

Tests run offline without network access or live LLM credentials.
Uses run_coro() coroutine driver for ultra-fast, deterministic execution.

Verifies:
  1. Proposal ingestion into authoritative TaskRecord.
  2. Concurrency limiting (both per-session and global) and iterative queue draining.
  3. Atomic revision bump and intent-shift supersession (monotonicity enforced).
  4. Cooperative cancellation tokens.
  5. Human-in-the-loop (HITL) WAITING_APPROVAL state management via PendingAction.
  6. Strictly-once approval consumption on APPROVE, transitioning to APPROVED state.
  7. Safe cancellation on user DENY, transitioning to DENIED state.
  8. Stale approval resumption rejection.
  9. ResultGate integration and rejection handling.
  10. Exception and error containment without hung concurrency slots.
  11. Prevention of duplicate in-flight dispatch.
  12. Persistence of exact action arguments for cryptographic integrity.
  13. Approval expiration audit trail.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import time
from typing import Any, Coroutine, Optional, TypeVar
import unittest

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
from taskCoordinator import PendingAction, TaskCoordinator

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Drives a pure coroutine to completion synchronously without an OS event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


# ============================================================================
# MOCK REASONER & RUNNERS
# ============================================================================

class MockReasoner:
    """Configurable mock Reasoner for unit testing TaskCoordinator."""

    def __init__(
        self,
        default_status: TaskStatus = TaskStatus.SUCCEEDED,
        output: Any = None,
        approval_req: Optional[ApprovalRequest] = None,
        raise_exc: Optional[Exception] = None,
    ) -> None:
        self.default_status = default_status
        self.output = output or {"status": "ok"}
        self.approval_req = approval_req
        self.raise_exc = raise_exc
        self.executed_tasks: list[TaskRecord] = []
        self.resumed_tasks: list[tuple[TaskRecord, ApprovalRequest, dict[str, Any]]] = []
        self.observed_cancellations: list[bool] = []

    async def execute_task(
        self,
        task: TaskRecord,
        context: Optional[ContextSnapshot] = None,
        is_cancelled: Optional[Any] = None,
    ) -> TaskResult:
        self.executed_tasks.append(task)
        if is_cancelled:
            self.observed_cancellations.append(is_cancelled())

        if self.raise_exc:
            raise self.raise_exc

        receipt = ToolReceipt(
            tool_call_id="call_mock_1",
            tool_name=task.tool_name,
            summary=f"Executed {task.tool_name}",
            success=(self.default_status == TaskStatus.SUCCEEDED),
        )

        return TaskResult(
            task_id=task.task_id,
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=task.conversation_revision,
            tool_name=task.tool_name,
            output=self.output,
            receipt=receipt,
            status=self.default_status,
            intent_summary=task.intent_summary,
            approval_request=self.approval_req,
        )

    async def resume_approved_task(
        self,
        task: TaskRecord,
        approval_req: ApprovalRequest,
        approved_arguments: dict[str, Any],
        is_cancelled: Optional[Any] = None,
    ) -> TaskResult:
        self.resumed_tasks.append((task, approval_req, approved_arguments))
        if is_cancelled:
            self.observed_cancellations.append(is_cancelled())

        receipt = ToolReceipt(
            tool_call_id=approval_req.approval_id,
            tool_name=approval_req.action_name,
            summary=f"Executed approved {approval_req.action_name}",
            success=True,
        )

        return TaskResult(
            task_id=task.task_id,
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=task.conversation_revision,
            tool_name=task.tool_name,
            output={"email_sent": True},
            receipt=receipt,
            status=TaskStatus.SUCCEEDED,
            intent_summary=task.intent_summary,
        )


def make_proposal(
    tool_name: str = "research_and_report",
    arguments: dict[str, Any] | None = None,
    intent_summary: str = "Research company",
) -> TaskProposal:
    return TaskProposal(
        tool_name=tool_name,
        arguments=arguments if arguments is not None else {"company": "Acme Robotics"},
        intent_summary=intent_summary,
    )


# ============================================================================
# TEST CASES
# ============================================================================

class TestTaskCoordinator(unittest.TestCase):

    def setUp(self) -> None:
        self.reasoner = MockReasoner()
        self.gate = ResultGate()
        self.coordinator = TaskCoordinator(
            reasoner=self.reasoner,
            result_gate=self.gate,
            max_concurrent_tasks_per_session=2,
            max_global_concurrent_tasks=4,
        )

    def test_configuration_validation(self) -> None:
        """Invalid configurations raise explicit ValueError."""
        with self.assertRaises(ValueError):
            TaskCoordinator(self.reasoner, max_concurrent_tasks_per_session=0)
        with self.assertRaises(ValueError):
            TaskCoordinator(self.reasoner, max_global_concurrent_tasks=0)
        with self.assertRaises(ValueError):
            TaskCoordinator(self.reasoner, max_concurrent_tasks_per_session=5, max_global_concurrent_tasks=3)
        with self.assertRaises(ValueError):
            TaskCoordinator(self.reasoner, task_timeout_seconds=-1)

    def test_accept_proposal_creates_authoritative_record(self) -> None:
        """Proposal is converted to authoritative TaskRecord in CREATED status."""
        prop = make_proposal(tool_name="web_search", arguments={"query": "test"})
        task = self.coordinator.accept_proposal(
            proposal=prop,
            session_id="session_1",
            turn_id=1,
            conversation_revision=1,
        )

        self.assertTrue(task.task_id.startswith("task_"))
        self.assertEqual(task.session_id, "session_1")
        self.assertEqual(task.tool_name, "web_search")
        self.assertEqual(task.arguments, {"query": "test"})
        self.assertEqual(task.status, TaskStatus.CREATED)
        self.assertEqual(task.conversation_revision, 1)

        # Registered in lookup
        fetched = self.coordinator.get_task(task.task_id)
        self.assertEqual(fetched, task)

    def test_accept_proposal_validation_failures(self) -> None:
        """Invalid proposals are rejected with ValueError."""
        with self.assertRaises(ValueError):
            self.coordinator.accept_proposal(
                proposal=TaskProposal(tool_name="", arguments={}, intent_summary=""),
                session_id="sess",
                turn_id=1,
                conversation_revision=1,
            )

        with self.assertRaises(ValueError):
            self.coordinator.accept_proposal(
                proposal=TaskProposal(tool_name="tool", arguments="bad_args", intent_summary=""),  # type: ignore
                session_id="sess",
                turn_id=1,
                conversation_revision=1,
            )

    def test_dispatch_task_success_lifecycle(self) -> None:
        """Task executes to SUCCEEDED and updates state and callbacks."""
        started_events: list[TaskRecord] = []
        completed_events: list[tuple[TaskResult, GateDecision]] = []

        self.coordinator.on_task_started = lambda t: started_events.append(t)
        self.coordinator.on_task_completed = lambda r, g: completed_events.append((r, g))

        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        result = run_coro(self.coordinator.dispatch_task(task.task_id))

        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertEqual(len(started_events), 1)
        self.assertEqual(len(completed_events), 1)

        final_task = self.coordinator.get_task(task.task_id)
        self.assertIsNotNone(final_task)
        self.assertEqual(final_task.status, TaskStatus.SUCCEEDED)
        self.assertIsNotNone(final_task.completed_at)

    def test_duplicate_dispatch_rejected(self) -> None:
        """Calling dispatch_task on an already in-flight task raises RuntimeError."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        # Manually claim task as in-flight
        self.coordinator._in_flight_tasks.add(task.task_id)

        with self.assertRaises(RuntimeError):
            run_coro(self.coordinator.dispatch_task(task.task_id))

        self.coordinator._in_flight_tasks.discard(task.task_id)

    def test_concurrency_cap_queues_excess_tasks(self) -> None:
        """When per-session concurrency limit (2) is reached, next task transitions to QUEUED."""
        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task3 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        # Manually transition task1 and task2 to RUNNING
        t1_sched = self.coordinator.schedule_task(task1.task_id)
        t2_sched = self.coordinator.schedule_task(task2.task_id)
        self.assertEqual(t1_sched.status, TaskStatus.RUNNING)
        self.assertEqual(t2_sched.status, TaskStatus.RUNNING)

        # Third task exceeds capacity of 2 -> QUEUED
        t3_sched = self.coordinator.schedule_task(task3.task_id)
        self.assertEqual(t3_sched.status, TaskStatus.QUEUED)

        queued = self.coordinator.get_queued_tasks("sess_1")
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0].task_id, task3.task_id)

    def test_global_concurrency_cap_enforced(self) -> None:
        """When global concurrency limit (4) is reached, tasks across any session are queued."""
        prop = make_proposal()
        # Session 1 has 2 tasks
        s1_t1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        s1_t2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        self.coordinator.schedule_task(s1_t1.task_id)
        self.coordinator.schedule_task(s1_t2.task_id)

        # Session 2 has 2 tasks (global active = 4)
        s2_t1 = self.coordinator.accept_proposal(prop, "sess_2", 1, 1)
        s2_t2 = self.coordinator.accept_proposal(prop, "sess_2", 1, 1)
        self.coordinator.schedule_task(s2_t1.task_id)
        self.coordinator.schedule_task(s2_t2.task_id)

        # Session 3 tries to start a task -> exceeds global ceiling (4) -> QUEUED
        s3_t1 = self.coordinator.accept_proposal(prop, "sess_3", 1, 1)
        s3_sched = self.coordinator.schedule_task(s3_t1.task_id)
        self.assertEqual(s3_sched.status, TaskStatus.QUEUED)

    def test_draining_queue_on_task_completion(self) -> None:
        """Completing a running task frees capacity and starts the queued task."""
        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task3 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        self.coordinator.schedule_task(task1.task_id)
        self.coordinator.schedule_task(task2.task_id)
        self.coordinator.schedule_task(task3.task_id)  # QUEUED

        self.assertEqual(len(self.coordinator.get_queued_tasks("sess_1")), 1)

        # Dispatch and complete task1
        run_coro(self.coordinator.dispatch_task(task1.task_id))

        # task1 is now SUCCEEDED, task3 was auto-dequeued and started
        t1_record = self.coordinator.get_task(task1.task_id)
        self.assertEqual(t1_record.status, TaskStatus.SUCCEEDED)

        t3_record = self.coordinator.get_task(task3.task_id)
        self.assertEqual(t3_record.status, TaskStatus.RUNNING)
        self.assertEqual(len(self.coordinator.get_queued_tasks("sess_1")), 0)

    def test_handle_revision_bump_supersedes_active_tasks(self) -> None:
        """Atomic Invalidation: tasks from revision 1 are marked SUPERSEDED when bumped to 2."""
        superseded_events: list[TaskRecord] = []
        self.coordinator.on_task_superseded = lambda t, r: superseded_events.append(t)

        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        self.coordinator.schedule_task(task1.task_id)  # RUNNING
        self.coordinator.schedule_task(task2.task_id)  # RUNNING

        superseded = self.coordinator.handle_revision_bump(session_id="sess_1", new_revision=2)

        self.assertEqual(len(superseded), 2)
        self.assertEqual(self.coordinator.get_task(task1.task_id).status, TaskStatus.SUPERSEDED)
        self.assertEqual(self.coordinator.get_task(task2.task_id).status, TaskStatus.SUPERSEDED)
        self.assertEqual(len(superseded_events), 2)

        # Cooperative cancellation token is set
        self.assertTrue(self.coordinator._cancellation_tokens[task1.task_id])
        self.assertTrue(self.coordinator._cancellation_tokens[task2.task_id])

    def test_non_monotonic_revision_bump_ignored(self) -> None:
        """Revision bump with new_revision <= current_revision is safely ignored."""
        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 2)
        self.coordinator.schedule_task(task1.task_id)

        # Attempt to bump to 1 (when current is 2)
        superseded = self.coordinator.handle_revision_bump(session_id="sess_1", new_revision=1)
        self.assertEqual(len(superseded), 0)
        self.assertEqual(self.coordinator.get_task(task1.task_id).status, TaskStatus.RUNNING)

    def test_revision_bump_invalidates_queued_tasks(self) -> None:
        """Queued tasks from old revisions are superseded and trigger on_task_superseded."""
        superseded_reasons: list[str] = []
        self.coordinator.on_task_superseded = lambda t, r: superseded_reasons.append(r)

        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task3 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        self.coordinator.schedule_task(task1.task_id)
        self.coordinator.schedule_task(task2.task_id)
        self.coordinator.schedule_task(task3.task_id)  # QUEUED

        self.assertEqual(len(self.coordinator.get_queued_tasks("sess_1")), 1)

        # Intent shift: revision bumps to 2
        self.coordinator.handle_revision_bump(session_id="sess_1", new_revision=2)

        self.assertEqual(len(self.coordinator.get_queued_tasks("sess_1")), 0)
        self.assertEqual(self.coordinator.get_task(task3.task_id).status, TaskStatus.SUPERSEDED)
        self.assertTrue(any("queued" in r.lower() for r in superseded_reasons))

    def test_cancel_task_explicit(self) -> None:
        """Explicitly cancelling a task marks it CANCELLED and sets token."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        self.coordinator.schedule_task(task.task_id)

        cancelled = self.coordinator.cancel_task(task.task_id, reason="User clicked stop")
        self.assertIsNotNone(cancelled)
        self.assertEqual(cancelled.status, TaskStatus.CANCELLED)
        self.assertTrue(self.coordinator._cancellation_tokens[task.task_id])

    def test_hitl_waiting_approval_flow_and_pending_action(self) -> None:
        """Reasoner pausing at HITL gate stores durable PendingAction envelope."""
        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id="task_temp",
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email to cto@acme.com",
        )
        reasoner = MockReasoner(
            default_status=TaskStatus.WAITING_APPROVAL,
            output={"approval_required": True, "action": "email_send", "arguments": {"to": "cto@acme.com", "body": "Report"}},
            approval_req=app_req,
        )
        coordinator = TaskCoordinator(reasoner=reasoner, result_gate=self.gate)

        approval_events: list[tuple[TaskRecord, ApprovalRequest]] = []
        coordinator.on_approval_requested = lambda t, a: approval_events.append((t, a))

        prop = make_proposal()
        task = coordinator.accept_proposal(prop, "sess_1", 1, 1)

        # Patch approval_req task_id to match assigned authoritative task_id
        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email to cto@acme.com",
        )
        reasoner.approval_req = app_req

        result = run_coro(coordinator.dispatch_task(task.task_id))

        self.assertEqual(result.status, TaskStatus.WAITING_APPROVAL)
        self.assertEqual(coordinator.get_task(task.task_id).status, TaskStatus.WAITING_APPROVAL)
        self.assertEqual(len(approval_events), 1)

        # PendingAction envelope preserves exact action and arguments
        pending_action = coordinator.get_pending_action("app_001")
        self.assertIsNotNone(pending_action)
        self.assertEqual(pending_action.action_name, "email_send")
        self.assertEqual(pending_action.action_arguments, {"to": "cto@acme.com", "body": "Report"})

        # Approval is stored and retrievable
        stored_app = coordinator.get_pending_approval("app_001")
        self.assertIsNotNone(stored_app)
        self.assertEqual(stored_app.approval_id, "app_001")

    def test_resume_approved_task_success_transitions_to_approved_state(self) -> None:
        """Resuming an approved task transitions request to APPROVED and passes action arguments."""
        prop = make_proposal(arguments={"workflow": "research"})
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
            status=ApprovalStatus.PENDING,
        )
        # Directly register PendingAction
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={"workflow": "research"},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"to": "cto@acme.com", "subject": "Acme Report"},
        )

        decision = ApprovalDecision(approval_id="app_001", decision="APPROVE")
        res_result = run_coro(
            self.coordinator.resume_approved_task(
                task_id=task.task_id,
                approval_decision=decision,
                current_revision=1,
            )
        )

        self.assertEqual(res_result.status, TaskStatus.SUCCEEDED)
        self.assertEqual(self.coordinator.get_task(task.task_id).status, TaskStatus.SUCCEEDED)
        self.assertEqual(len(self.reasoner.resumed_tasks), 1)

        # Crucial P0 assertions:
        # 1. Reasoner received approval request with status == APPROVED
        resumed_task, passed_req, passed_args = self.reasoner.resumed_tasks[0]
        self.assertEqual(passed_req.status, ApprovalStatus.APPROVED)
        # 2. Reasoner received action arguments from PendingAction, NOT task.arguments!
        self.assertEqual(passed_args, {"to": "cto@acme.com", "subject": "Acme Report"})

        # Approval was atomically consumed from pending and archived as APPROVED
        self.assertIsNone(self.coordinator.get_pending_approval("app_001"))
        archived = self.coordinator.get_approval("app_001")
        self.assertIsNotNone(archived)
        self.assertEqual(archived.status, ApprovalStatus.APPROVED)

    def test_resume_approved_task_strictly_once_protection(self) -> None:
        """Resuming with an already-consumed approval raises ValueError."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"to": "cto@acme.com"},
        )

        decision = ApprovalDecision(approval_id="app_001", decision="APPROVE")

        # First resumption succeeds
        run_coro(
            self.coordinator.resume_approved_task(
                task_id=task.task_id,
                approval_decision=decision,
                current_revision=1,
            )
        )

        # Second resumption with same approval raises ValueError
        # (simulates simultaneous voice "Yes, send it" and UI click race)
        with self.assertRaises(ValueError):
            run_coro(
                self.coordinator.resume_approved_task(
                    task_id=task.task_id,
                    approval_decision=decision,
                    current_revision=1,
                )
            )

    def test_resume_denied_task_marks_cancelled_and_archives_denied(self) -> None:
        """User DENY marks task CANCELLED and archives approval as DENIED without executing tool."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"to": "cto@acme.com"},
        )

        decision = ApprovalDecision(approval_id="app_001", decision="DENY")
        res_result = run_coro(
            self.coordinator.resume_approved_task(
                task_id=task.task_id,
                approval_decision=decision,
                current_revision=1,
            )
        )

        self.assertEqual(res_result.status, TaskStatus.CANCELLED)
        self.assertEqual(self.coordinator.get_task(task.task_id).status, TaskStatus.CANCELLED)
        self.assertEqual(len(self.reasoner.resumed_tasks), 0)  # Tool never executed!

        # Audit check: Archived as DENIED
        archived = self.coordinator.get_approval("app_001")
        self.assertIsNotNone(archived)
        self.assertEqual(archived.status, ApprovalStatus.DENIED)

    def test_invalid_approval_decision_rejected(self) -> None:
        """Approval decision other than APPROVE or DENY raises ValueError."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={},
        )

        bad_decision = ApprovalDecision(approval_id="app_001", decision="MAYBE")
        with self.assertRaises(ValueError):
            run_coro(
                self.coordinator.resume_approved_task(
                    task_id=task.task_id,
                    approval_decision=bad_decision,
                    current_revision=1,
                )
            )

    def test_approval_binding_validated_before_consumption(self) -> None:
        """Attempting to resume approval for wrong task raises ValueError without consuming approval."""
        prop = make_proposal()
        task1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        task2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task1.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task2.task_id] = TaskRecord(
            task_id=task2.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task1.task_id,  # Bound to task1
            approval_request=app_req,
            action_name="email_send",
            action_arguments={},
        )

        # Trying to resume task2 with task1's approval
        decision = ApprovalDecision(approval_id="app_001", decision="APPROVE")
        with self.assertRaises(ValueError):
            run_coro(
                self.coordinator.resume_approved_task(
                    task_id=task2.task_id,
                    approval_decision=decision,
                    current_revision=1,
                )
            )

        # Approval was NOT consumed!
        self.assertIsNotNone(self.coordinator.get_pending_approval("app_001"))

    def test_approval_expiration_audit(self) -> None:
        """Expiring approvals on revision bump transitions status to EXPIRED in archive."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={},
        )

        # Revision bump to 2
        self.coordinator.handle_revision_bump("sess_1", new_revision=2)

        self.assertIsNone(self.coordinator.get_pending_approval("app_001"))
        archived = self.coordinator.get_approval("app_001")
        self.assertIsNotNone(archived)
        self.assertEqual(archived.status, ApprovalStatus.EXPIRED)

    def test_resume_stale_task_rejected(self) -> None:
        """Attempting to resume a task with revision < current_revision raises ValueError."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        app_req = ApprovalRequest(
            approval_id="app_001",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_001"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={},
        )

        # Revision bumped to 2
        decision = ApprovalDecision(approval_id="app_001", decision="APPROVE")
        with self.assertRaises(ValueError):
            run_coro(
                self.coordinator.resume_approved_task(
                    task_id=task.task_id,
                    approval_decision=decision,
                    current_revision=2,  # Current is 2, task is 1
                )
            )

    def test_reasoner_exception_handled_gracefully(self) -> None:
        """Unhandled Reasoner exception marks task FAILED without hanging."""
        self.reasoner.raise_exc = RuntimeError("Database crash during planning")

        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        result = run_coro(self.coordinator.dispatch_task(task.task_id))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("Database crash", result.receipt.summary)
        self.assertEqual(self.coordinator.get_task(task.task_id).status, TaskStatus.FAILED)

    def test_get_active_tasks_filters_terminal(self) -> None:
        """get_active_tasks returns only non-terminal tasks."""
        prop = make_proposal()
        t1 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        t2 = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        self.coordinator.schedule_task(t1.task_id)  # RUNNING
        run_coro(self.coordinator.dispatch_task(t1.task_id))  # Now SUCCEEDED

        active = self.coordinator.get_active_tasks("sess_1")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].task_id, t2.task_id)

    def test_accept_stale_proposal_rejected(self) -> None:
        """accept_proposal rejects proposals with revision < session latest revision."""
        prop = make_proposal()
        # Session is at revision 3
        self.coordinator._session_revisions["sess_1"] = 3

        with self.assertRaises(ValueError):
            self.coordinator.accept_proposal(prop, "sess_1", 1, conversation_revision=2)

    def test_dispatch_context_revision_mismatch_rejected(self) -> None:
        """dispatch_task rejects ContextSnapshot whose revision != task revision."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, conversation_revision=2)

        mismatched_ctx = ContextSnapshot(
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,  # Mismatched! Task is 2
            role="reasoner",
            messages=[],
            active_tasks=[],
            recent_receipts=[],
            pending_approvals=[],
            rolling_summary="",
            relevant_memories=[],
            retrieved_passages=[],
            estimated_tokens=50,
        )

        with self.assertRaises(ValueError):
            run_coro(self.coordinator.dispatch_task(task.task_id, context=mismatched_ctx))

    def test_dispatch_terminal_task_rejected(self) -> None:
        """dispatch_task rejects attempting to run an already-terminal task."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        run_coro(self.coordinator.dispatch_task(task.task_id))  # SUCCEEDED

        # Attempt to dispatch again
        with self.assertRaises(ValueError):
            run_coro(self.coordinator.dispatch_task(task.task_id))

    def test_expired_approval_rejected_before_consumption(self) -> None:
        """Approval whose expires_at is in the past transitions to EXPIRED and raises ValueError."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        past_time = time.time() - 100.0  # Already expired
        app_req = ApprovalRequest(
            approval_id="app_expired_01",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_123",
            summary="Send email",
            expires_at=past_time,
        )
        self.coordinator._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        self.coordinator._pending_approvals["app_expired_01"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"to": "cto@acme.com"},
        )

        decision = ApprovalDecision(approval_id="app_expired_01", decision="APPROVE")
        with self.assertRaises(ValueError):
            run_coro(self.coordinator.resume_approved_task(task.task_id, decision, current_revision=1))

        # Check that it transitioned to EXPIRED and is archived
        self.assertIsNone(self.coordinator.get_pending_approval("app_expired_01"))
        archived = self.coordinator.get_approval("app_expired_01")
        self.assertIsNotNone(archived)
        self.assertEqual(archived.status, ApprovalStatus.EXPIRED)

    def test_global_queue_draining_unblocks_other_sessions(self) -> None:
        """Completing a task in Session B unblocks a queued task in Session A."""
        # Set coordinator to max_global=2, max_per_session=2
        coord = TaskCoordinator(self.reasoner, self.gate, max_concurrent_tasks_per_session=2, max_global_concurrent_tasks=2)

        prop = make_proposal()
        # Session B starts 2 tasks (global capacity 2 is full)
        b_t1 = coord.accept_proposal(prop, "sess_B", 1, 1)
        b_t2 = coord.accept_proposal(prop, "sess_B", 1, 1)
        coord.schedule_task(b_t1.task_id)
        coord.schedule_task(b_t2.task_id)

        # Session A proposes a task -> QUEUED because global capacity is full!
        a_t1 = coord.accept_proposal(prop, "sess_A", 1, 1)
        a_sched = coord.schedule_task(a_t1.task_id)
        self.assertEqual(a_sched.status, TaskStatus.QUEUED)
        self.assertEqual(len(coord.get_queued_tasks("sess_A")), 1)

        # Session B finishes b_t1 -> global queue drain fires -> Session A's a_t1 is dequeued and started!
        run_coro(coord.dispatch_task(b_t1.task_id))

        self.assertEqual(len(coord.get_queued_tasks("sess_A")), 0)
        self.assertEqual(coord.get_task(a_t1.task_id).status, TaskStatus.RUNNING)

    def test_waiting_approval_does_not_fire_on_task_completed(self) -> None:
        """Pausing at WAITING_APPROVAL fires on_approval_requested, NOT on_task_completed."""
        completed_fired: list[TaskResult] = []
        approval_fired: list[ApprovalRequest] = []

        coord = TaskCoordinator(
            reasoner=MockReasoner(
                default_status=TaskStatus.WAITING_APPROVAL,
                output={"approval_required": True, "action": "email_send", "arguments": {}},
                approval_req=ApprovalRequest(
                    approval_id="app_x", task_id="placeholder", session_id="sess_1",
                    conversation_revision=1, action_name="email_send", parameters_hash="h", summary="s"
                )
            ),
            result_gate=self.gate,
            on_task_completed=lambda r, g: completed_fired.append(r),
            on_approval_requested=lambda t, a: approval_fired.append(a),
        )

        prop = make_proposal()
        task = coord.accept_proposal(prop, "sess_1", 1, 1)
        # Update approval_req task_id
        coord.reasoner.approval_req = replace(coord.reasoner.approval_req, task_id=task.task_id)

        result = run_coro(coord.dispatch_task(task.task_id))
        self.assertEqual(result.status, TaskStatus.WAITING_APPROVAL)
        self.assertEqual(len(approval_fired), 1)
        self.assertEqual(len(completed_fired), 0)  # Crucial: NOT completed!

    def test_approval_manager_atomic_claim_and_denial_separation(self) -> None:
        """ApprovalManager atomically claims on APPROVE, records denial on DENY without double consumption."""
        from approvalManager import ApprovalManager
        app_mgr = ApprovalManager()

        coord = TaskCoordinator(
            reasoner=self.reasoner,
            result_gate=self.gate,
            approval_manager=app_mgr,
        )

        # 1. Test APPROVE path
        prop = make_proposal()
        task = coord.accept_proposal(prop, "sess_1", 1, 1)
        app_req = ApprovalRequest(
            approval_id="app_approve_test",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_1",
            summary="Send email",
        )
        coord._tasks[task.task_id] = TaskRecord(
            task_id=task.task_id,
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        pending = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"to": "test@example.com"},
        )
        coord._pending_approvals["app_approve_test"] = pending
        run_coro(app_mgr.persist_pending(pending))

        dec_approve = ApprovalDecision(approval_id="app_approve_test", decision="APPROVE")
        res_approve = run_coro(coord.resume_approved_task(task.task_id, dec_approve, 1))

        self.assertEqual(res_approve.status, TaskStatus.SUCCEEDED)
        archived = run_coro(app_mgr.get_approval("app_approve_test"))
        self.assertIsNotNone(archived)
        self.assertEqual(archived.status, ApprovalStatus.APPROVED)
        self.assertEqual(len(self.reasoner.resumed_tasks), 1)

        # Duplicate retry with same idempotency key is rejected and NEVER executes tool a second time!
        coord._pending_approvals["app_approve_test"] = pending
        coord._tasks[task.task_id] = replace(task, status=TaskStatus.WAITING_APPROVAL)
        with self.assertRaises(RuntimeError):
            run_coro(coord.resume_approved_task(task.task_id, dec_approve, 1))
        self.assertEqual(len(self.reasoner.resumed_tasks), 1, "Duplicate claim MUST NOT trigger second execution!")

        # 2. Test DENY path
        task_deny = coord.accept_proposal(prop, "sess_1", 2, 1)
        app_req_deny = ApprovalRequest(
            approval_id="app_deny_test",
            task_id=task_deny.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_2",
            summary="Send email",
        )
        coord._tasks[task_deny.task_id] = TaskRecord(
            task_id=task_deny.task_id,
            session_id="sess_1",
            turn_id=2,
            conversation_revision=1,
            tool_name="email_send",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
        )
        pending_deny = PendingAction(
            task_id=task_deny.task_id,
            approval_request=app_req_deny,
            action_name="email_send",
            action_arguments={"to": "deny@example.com"},
        )
        coord._pending_approvals["app_deny_test"] = pending_deny
        run_coro(app_mgr.persist_pending(pending_deny))

        dec_deny = ApprovalDecision(approval_id="app_deny_test", decision="DENY")
        res_deny = run_coro(coord.resume_approved_task(task_deny.task_id, dec_deny, 1))

        self.assertEqual(res_deny.status, TaskStatus.CANCELLED)
        archived_deny = run_coro(app_mgr.get_approval("app_deny_test"))
        self.assertIsNotNone(archived_deny)
        self.assertEqual(archived_deny.status, ApprovalStatus.DENIED)

    def test_require_durable_approvals_fails_closed(self) -> None:
        """When require_durable_approvals=True and approval_manager is None, resumption fails closed."""
        coord = TaskCoordinator(
            reasoner=self.reasoner,
            result_gate=self.gate,
            approval_manager=None,
            require_durable_approvals=True,
        )
        prop = make_proposal()
        task = coord.accept_proposal(prop, "sess_1", 1, 1)
        app_req = ApprovalRequest(
            approval_id="app_fail_closed",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash",
            summary="Send email",
        )
        coord._tasks[task.task_id] = replace(task, status=TaskStatus.WAITING_APPROVAL)
        coord._pending_approvals["app_fail_closed"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={},
        )
        dec = ApprovalDecision(approval_id="app_fail_closed", decision="APPROVE")
        with self.assertRaises(RuntimeError):
            run_coro(coord.resume_approved_task(task.task_id, dec, 1))

    def test_manual_dispatch_bypass_rejected(self) -> None:
        """dispatch_task rejects bypass for QUEUED and WAITING_APPROVAL tasks."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        # 1. QUEUED bypass rejected
        self.coordinator._tasks[task.task_id] = replace(task, status=TaskStatus.QUEUED)
        with self.assertRaises(ValueError):
            run_coro(self.coordinator.dispatch_task(task.task_id))

        # 2. WAITING_APPROVAL bypass rejected
        self.coordinator._tasks[task.task_id] = replace(task, status=TaskStatus.WAITING_APPROVAL)
        with self.assertRaises(ValueError):
            run_coro(self.coordinator.dispatch_task(task.task_id))

    def test_schedule_task_context_mismatch_rejected_before_state_mutation(self) -> None:
        """Context revision mismatch in schedule_task raises ValueError without leaving task RUNNING."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)

        bad_context = ContextSnapshot(
            session_id="sess_1",
            turn_id=1,
            conversation_revision=2,  # mismatch with task.conversation_revision=1
            role="reasoner",
            messages=[],
            active_tasks=[],
            recent_receipts=[],
            pending_approvals=[],
            rolling_summary="",
            relevant_memories=[],
            retrieved_passages=[],
            estimated_tokens=50,
        )
        with self.assertRaises(ValueError):
            self.coordinator.schedule_task(task.task_id, context=bad_context)

        # Task must remain in CREATED, never moved to RUNNING
        self.assertEqual(self.coordinator.get_task(task.task_id).status, TaskStatus.CREATED)

    def test_get_pending_action_returns_defensive_copy(self) -> None:
        """Mutating the dict returned by get_pending_action does not mutate internal state."""
        prop = make_proposal()
        task = self.coordinator.accept_proposal(prop, "sess_1", 1, 1)
        app_req = ApprovalRequest(
            approval_id="app_defensive",
            task_id=task.task_id,
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash",
            summary="Send email",
        )
        self.coordinator._pending_approvals["app_defensive"] = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"recipient": "clean@acme.com"},
        )

        action = self.coordinator.get_pending_action("app_defensive")
        self.assertIsNotNone(action)
        # External caller mutates dictionary
        action.action_arguments["recipient"] = "tampered@evil.com"

        # Internal dictionary remains untouched
        fresh = self.coordinator.get_pending_action("app_defensive")
        self.assertEqual(fresh.action_arguments["recipient"], "clean@acme.com")

    def test_revision_bump_synchronously_expires_approval_manager(self) -> None:
        """Revision bumps under sync/run_coro immediately expire ApprovalManager state too."""
        from approvalManager import ApprovalManager
        app_mgr = ApprovalManager()
        coord = TaskCoordinator(
            reasoner=self.reasoner,
            result_gate=self.gate,
            approval_manager=app_mgr,
        )
        prop = make_proposal()
        task = coord.accept_proposal(prop, "sess_sync", 1, 1)
        app_req = ApprovalRequest(
            approval_id="app_sync_exp",
            task_id=task.task_id,
            session_id="sess_sync",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="hash_sync",
            summary="Send email",
        )
        coord._tasks[task.task_id] = replace(task, status=TaskStatus.WAITING_APPROVAL)
        pending = PendingAction(
            task_id=task.task_id,
            approval_request=app_req,
            action_name="email_send",
            action_arguments={"recipient": "a@b.com"},
        )
        coord._pending_approvals["app_sync_exp"] = pending
        run_coro(app_mgr.persist_pending(pending))

        coord.handle_revision_bump("sess_sync", 2)

        mgr_rec = run_coro(app_mgr.get_approval("app_sync_exp"))
        self.assertIsNotNone(mgr_rec)
        self.assertEqual(mgr_rec.status, ApprovalStatus.EXPIRED)

    def test_real_asyncio_scheduling_queue_drain_and_aclose(self) -> None:
        """Verifies real event-loop task spawning, queue draining, and clean aclose()."""
        async def _run() -> None:
            completed: list[str] = []

            class SlowMockReasoner:
                async def execute_task(self, task: TaskRecord, context=None, is_cancelled=None) -> TaskResult:
                    await asyncio.sleep(0.02)
                    completed.append(task.task_id)
                    return TaskResult(
                        task_id=task.task_id,
                        session_id=task.session_id,
                        turn_id=task.turn_id,
                        conversation_revision=task.conversation_revision,
                        tool_name=task.tool_name,
                        output={"done": True},
                        receipt=ToolReceipt(tool_call_id="c", tool_name=task.tool_name, summary="ok", success=True),
                        status=TaskStatus.SUCCEEDED,
                    )

            coord = TaskCoordinator(
                reasoner=SlowMockReasoner(),
                result_gate=self.gate,
                max_concurrent_tasks_per_session=1,
                max_global_concurrent_tasks=2,
            )
            t1 = coord.accept_proposal(make_proposal(), "sess_loop", 1, 1)
            t2 = coord.accept_proposal(make_proposal(), "sess_loop", 2, 1)

            r1 = coord.schedule_task(t1.task_id)
            r2 = coord.schedule_task(t2.task_id)
            self.assertEqual(r1.status, TaskStatus.RUNNING)
            self.assertEqual(r2.status, TaskStatus.QUEUED)

            # Wait deterministically (bounded) for both t1 and queued t2 to finish via _drain_queues
            for _ in range(50):
                if len(completed) == 2:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(set(completed), {t1.task_id, t2.task_id})
            await coord.aclose()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
