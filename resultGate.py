"""
resultGate.py — Strict race-condition fence and result freshness validator.

Authority:
  Part of Stage 4 (Task Execution Plane).
  Enforces the Atomic Invalidation Rule:
    A task result is ONLY accepted if its conversation revision exactly
    matches the session's authoritative conversation revision at evaluation time:
      task_result.conversation_revision == session.conversation_revision
    
    If result.conversation_revision < session.conversation_revision:
      The result is STALE / SUPERSEDED. It must NEVER mutate conversation
      history, emit speech to the user, or add receipts to active context.
      Operational truth (e.g. side-effect outcomes) is preserved in sanitized output.
    
    If result.conversation_revision > session.conversation_revision:
      The result violates temporal ordering (future revision anomaly)
      and is REJECTED.

Lifecycle & Identity Invariants:
  1. Full Identity Coordinate Validation:
     Enforces (task_id, session_id, turn_id, conversation_revision, tool_name) matches.
  2. Terminal State Protection:
     Prevents late results from resurrecting already-terminal tasks (SUCCEEDED, FAILED,
     CANCELLED, SUPERSEDED, OUTCOME_UNKNOWN).
  3. Strict Result Status Whitelisting:
     Only terminal/pausing statuses (SUCCEEDED, FAILED, CANCELLED, SUPERSEDED,
     OUTCOME_UNKNOWN, WAITING_APPROVAL) are accepted. RUNNING/QUEUED results are rejected.
  4. Comprehensive Approval Invariants:
     WAITING_APPROVAL results must carry an ApprovalRequest in PENDING status with
     matching coordinates and non-empty hash/action/id.

Thread/Async Safety:
  Pure functional validator with zero side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, Optional

from contracts import ApprovalRequest, ApprovalStatus, TaskRecord, TaskResult, TaskStatus, ToolReceipt

logger = logging.getLogger("SonicCore.ResultGate")

VALID_RESULT_STATUSES = frozenset({
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.SUPERSEDED,
    TaskStatus.OUTCOME_UNKNOWN,
    TaskStatus.WAITING_APPROVAL,
})

TERMINAL_STATUSES = frozenset({
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.SUPERSEDED,
    TaskStatus.OUTCOME_UNKNOWN,
})


class GateStatus(str, Enum):
    """Evaluation outcome from ResultGate."""
    ACCEPTED = "ACCEPTED"       # Fresh, valid result matching current revision
    SUPERSEDED = "SUPERSEDED"   # Stale result from an earlier revision (interrupted / intent shift)
    REJECTED = "REJECTED"       # Invalid result (future revision anomaly, session mismatch, or malformed)


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Immutable envelope returned by ResultGate upon evaluating a TaskResult."""
    status: GateStatus
    task_id: str
    session_id: str
    result_revision: int
    current_revision: int
    reason: str
    sanitized_result: Optional[TaskResult] = None
    audit_record: Optional[dict[str, Any]] = None  # Retained privately for reconciliation/audit

    @property
    def is_accepted(self) -> bool:
        return self.status == GateStatus.ACCEPTED

    @property
    def is_superseded(self) -> bool:
        return self.status == GateStatus.SUPERSEDED

    @property
    def is_rejected(self) -> bool:
        return self.status == GateStatus.REJECTED


class ResultGate:
    """Strict freshness validator and race-condition barrier for task execution results."""

    def evaluate(
        self,
        result: TaskResult,
        current_revision: int,
        session_id: Optional[str] = None,
        expected_task: Optional[TaskRecord] = None,
    ) -> GateDecision:
        """Validates a TaskResult against current session revision and identity invariants.
        
        Args:
            result: The completed TaskResult from Reasoner or tool execution.
            current_revision: Authoritative session revision at this evaluation instant.
            session_id: Optional expected session_id. If provided, enforces exact match.
            expected_task: Optional latest authoritative TaskRecord. If provided, verifies all
                           identity coordinates and enforces lifecycle terminality.
                           
        Returns:
            GateDecision containing GateStatus and a sanitized result envelope.
        """
        # 1. Structural integrity and coordinate validation
        if not result.task_id or not isinstance(result.task_id, str) or not result.task_id.strip():
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id or "",
                session_id=result.session_id or "",
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason="TaskResult contains empty or invalid task_id",
            )

        if not result.session_id or not isinstance(result.session_id, str) or not result.session_id.strip():
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id="",
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason="TaskResult contains empty or invalid session_id",
            )

        if not result.tool_name or not isinstance(result.tool_name, str) or not result.tool_name.strip():
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason="TaskResult contains empty or invalid tool_name",
            )

        if result.turn_id < 0 or result.conversation_revision < 0:
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason=f"TaskResult contains negative turn_id ({result.turn_id}) or conversation_revision ({result.conversation_revision})",
            )

        # 2. Status whitelisting & receipt validity
        if result.status not in VALID_RESULT_STATUSES:
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason=f"TaskResult status '{result.status}' is not a valid completion status (cannot be RUNNING, QUEUED, or CREATED)",
            )

        if result.receipt is None:
            logger.warning("ResultGate: Task %s has missing ToolReceipt", result.task_id)
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason="TaskResult missing required ToolReceipt",
            )

        if result.status == TaskStatus.SUCCEEDED and not result.receipt.success:
            logger.warning("ResultGate: Task %s marked SUCCEEDED but receipt indicates failure", result.task_id)
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason="TaskResult status is SUCCEEDED but ToolReceipt indicates failure",
            )

        # 3. Session ID invariant check
        if session_id is not None and result.session_id != session_id:
            logger.warning(
                "ResultGate: Session mismatch! result.session_id='%s' != expected='%s' (task=%s)",
                result.session_id,
                session_id,
                result.task_id,
            )
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason=f"Session mismatch: result session '{result.session_id}' != expected '{session_id}'",
            )

        # 4. Expected TaskRecord full coordinate check & lifecycle protection
        if expected_task is not None:
            # Full identity coordinates validation
            if result.task_id != expected_task.task_id:
                logger.warning("ResultGate: Task ID mismatch! result='%s' != expected='%s'", result.task_id, expected_task.task_id)
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Task ID mismatch: result task '{result.task_id}' != expected '{expected_task.task_id}'",
                )

            if result.session_id != expected_task.session_id:
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Session ID mismatch: result '{result.session_id}' != expected '{expected_task.session_id}'",
                )

            if result.turn_id != expected_task.turn_id:
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Turn ID mismatch: result '{result.turn_id}' != expected '{expected_task.turn_id}'",
                )

            if result.conversation_revision != expected_task.conversation_revision:
                logger.warning(
                    "ResultGate: Task revision mismatch! result.rev=%d != expected_task.rev=%d (task=%s)",
                    result.conversation_revision,
                    expected_task.conversation_revision,
                    result.task_id,
                )
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Task revision mismatch: result claims revision {result.conversation_revision} but task was assigned revision {expected_task.conversation_revision}",
                )

            if result.tool_name != expected_task.tool_name:
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Tool name mismatch: result '{result.tool_name}' != expected '{expected_task.tool_name}'",
                )

            # Lifecycle protection: Authoritative source task must be actively executing or paused
            if expected_task.status in (TaskStatus.CREATED, TaskStatus.QUEUED):
                logger.warning(
                    "ResultGate: Invalid lifecycle transition! Cannot accept execution result for task %s in non-executing status %s",
                    result.task_id,
                    expected_task.status.value,
                )
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"Cannot accept execution result for task in non-executing status {expected_task.status.value} (must be RUNNING or WAITING_APPROVAL)",
                )

            # Lifecycle protection: Prevent resurrecting already-terminal tasks
            if expected_task.status in TERMINAL_STATUSES:
                if expected_task.status in (TaskStatus.CANCELLED, TaskStatus.SUPERSEDED):
                    logger.info(
                        "ResultGate: Task %s was already %s in authoritative record. Marking result SUPERSEDED.",
                        result.task_id,
                        expected_task.status.value,
                    )
                    reason = f"Task {result.task_id} was already {expected_task.status.value}"
                    audit = {
                        "task_id": result.task_id,
                        "session_id": result.session_id,
                        "operational_status": result.status.value,
                        "operational_output": result.output,
                        "raw_receipt": result.receipt,
                    }
                    return GateDecision(
                        status=GateStatus.SUPERSEDED,
                        task_id=result.task_id,
                        session_id=result.session_id,
                        result_revision=result.conversation_revision,
                        current_revision=current_revision,
                        reason=reason,
                        sanitized_result=self._sanitize_superseded(result, reason),
                        audit_record=audit,
                    )
                else:
                    logger.warning(
                        "ResultGate: Late/duplicate execution rejected! Task %s is already terminal (%s).",
                        result.task_id,
                        expected_task.status.value,
                    )
                    return GateDecision(
                        status=GateStatus.REJECTED,
                        task_id=result.task_id,
                        session_id=result.session_id,
                        result_revision=result.conversation_revision,
                        current_revision=current_revision,
                        reason=f"Cannot accept result: Task {result.task_id} is already in terminal status {expected_task.status.value}",
                    )

        # 5. Atomic Invalidation: Conversation Revision Check
        if result.conversation_revision < current_revision:
            reason = (
                f"Stale result: task revision {result.conversation_revision} < "
                f"current session revision {current_revision}"
            )
            logger.info(
                "ResultGate: Quarantining stale task %s (result rev=%d < current rev=%d)",
                result.task_id,
                result.conversation_revision,
                current_revision,
            )
            audit = {
                "task_id": result.task_id,
                "session_id": result.session_id,
                "operational_status": result.status.value,
                "operational_output": result.output,
                "raw_receipt": result.receipt,
            }
            return GateDecision(
                status=GateStatus.SUPERSEDED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason=reason,
                sanitized_result=self._sanitize_superseded(result, reason),
                audit_record=audit,
            )

        if result.conversation_revision > current_revision:
            logger.error(
                "ResultGate: Temporal anomaly! Task %s claims future revision %d > current %d",
                result.task_id,
                result.conversation_revision,
                current_revision,
            )
            return GateDecision(
                status=GateStatus.REJECTED,
                task_id=result.task_id,
                session_id=result.session_id,
                result_revision=result.conversation_revision,
                current_revision=current_revision,
                reason=(
                    f"Temporal anomaly: task revision {result.conversation_revision} > "
                    f"current session revision {current_revision}"
                ),
            )

        # 6. Comprehensive Semantic Validation for WAITING_APPROVAL
        if result.status == TaskStatus.WAITING_APPROVAL:
            if result.approval_request is None:
                logger.warning("ResultGate: Task %s status is WAITING_APPROVAL but approval_request is None", result.task_id)
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason="Task status is WAITING_APPROVAL but approval_request is None",
                )

            app_req = result.approval_request
            if app_req.task_id != result.task_id or app_req.session_id != result.session_id:
                logger.warning("ResultGate: ApprovalRequest identity mismatch for task %s", result.task_id)
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"ApprovalRequest identity mismatch: app_req=({app_req.task_id}, {app_req.session_id}) != result=({result.task_id}, {result.session_id})",
                )

            if app_req.conversation_revision != result.conversation_revision:
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"ApprovalRequest revision {app_req.conversation_revision} != result revision {result.conversation_revision}",
                )

            if app_req.status != ApprovalStatus.PENDING:
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason=f"ApprovalRequest status must be PENDING when entering WAITING_APPROVAL, got {app_req.status}",
                )

            if not app_req.approval_id or not app_req.approval_id.strip():
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason="ApprovalRequest approval_id is empty or missing",
                )

            if not app_req.action_name or not app_req.action_name.strip():
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason="ApprovalRequest action_name is empty or missing",
                )

            if not app_req.parameters_hash or not app_req.parameters_hash.strip():
                return GateDecision(
                    status=GateStatus.REJECTED,
                    task_id=result.task_id,
                    session_id=result.session_id,
                    result_revision=result.conversation_revision,
                    current_revision=current_revision,
                    reason="ApprovalRequest parameters_hash is empty or missing",
                )

        # 7. Accepted Fresh Result
        reason = "Result is fresh and valid"
        if result.status == TaskStatus.OUTCOME_UNKNOWN:
            reason = "Result accepted with OUTCOME_UNKNOWN (external side effect uncertain)"

        return GateDecision(
            status=GateStatus.ACCEPTED,
            task_id=result.task_id,
            session_id=result.session_id,
            result_revision=result.conversation_revision,
            current_revision=current_revision,
            reason=reason,
            sanitized_result=result,
        )

    def is_fresh(self, result: TaskResult, current_revision: int) -> bool:
        """Fast boolean check for temporal revision freshness only.
        
        NOTE: This checks only result.conversation_revision == current_revision.
        It does not perform semantic validation or lifecycle checking.
        Use evaluate() for full gate decisions.
        """
        return result.conversation_revision == current_revision

    def _sanitize_superseded(
        self,
        result: TaskResult,
        reason: str = "Execution superseded by newer conversation revision",
    ) -> TaskResult:
        """Produces a sanitized immutable copy of TaskResult marked as SUPERSEDED.
        
        Preserves operational execution truth (operational_status, operational_output)
        for audit and external side-effect reconciliation, while quarantining the result
        from conversation context and stripping pending approvals.
        """
        superseded_receipt = ToolReceipt(
            tool_call_id=result.receipt.tool_call_id if result.receipt else "unknown",
            tool_name=result.receipt.tool_name if result.receipt else result.tool_name,
            summary=f"[SUPERSEDED] {result.receipt.summary if result.receipt else reason}",
            success=False,
            output_ref=None,
        )
        return TaskResult(
            task_id=result.task_id,
            session_id=result.session_id,
            turn_id=result.turn_id,
            conversation_revision=result.conversation_revision,
            tool_name=result.tool_name,
            output={
                "superseded": True,
                "reason": reason,
            },
            receipt=superseded_receipt,
            status=TaskStatus.SUPERSEDED,
            intent_summary=result.intent_summary,
            approval_request=None,
        )
