"""
test_result_gate.py — Unit tests for ResultGate race-condition fence.

Verifies:
  1. Fresh results matching current conversation revision are ACCEPTED.
  2. Stale results (result.revision < current_revision) are SUPERSEDED and sanitized.
  3. Future revision anomalies (result.revision > current_revision) are REJECTED.
  4. Session ID and Task ID mismatches are REJECTED.
  5. Full identity coordinate validation (turn_id, conversation_revision, tool_name) against expected_task.
  6. Lifecycle terminality enforcement:
     - Already CANCELLED or SUPERSEDED tasks result in GateStatus.SUPERSEDED with operational truth preserved.
     - Already SUCCEEDED, FAILED, or OUTCOME_UNKNOWN tasks reject late/duplicate executions.
  7. Status whitelisting (non-terminal/non-pausing statuses like RUNNING/QUEUED/CREATED rejected).
  8. Receipt consistency (SUCCEEDED result with failing receipt rejected).
  9. WAITING_APPROVAL invariants (requires valid PENDING ApprovalRequest with matching coordinates and non-empty hash/action/id).
  10. Stale WAITING_APPROVAL sanitization (strips pending approval).
  11. Operational truth preservation in sanitized superseded results.
  12. Structural integrity checks (empty ids, negative coordinates, missing receipts).
"""

from __future__ import annotations

import unittest
from contracts import (
    ApprovalRequest,
    ApprovalStatus,
    TaskRecord,
    TaskResult,
    TaskStatus,
    ToolReceipt,
)
from resultGate import GateDecision, GateStatus, ResultGate


def make_receipt(
    tool_name: str = "research_and_report",
    success: bool = True,
    summary: str = "Found 3 results",
) -> ToolReceipt:
    return ToolReceipt(
        tool_call_id="call_001",
        tool_name=tool_name,
        summary=summary,
        success=success,
    )


def make_result(
    task_id: str = "task_001",
    session_id: str = "session_xyz",
    turn_id: int = 1,
    revision: int = 1,
    tool_name: str = "research_and_report",
    status: TaskStatus = TaskStatus.SUCCEEDED,
    output: dict | None = None,
    receipt: ToolReceipt | None = None,
    approval_request: ApprovalRequest | None = None,
) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        session_id=session_id,
        turn_id=turn_id,
        conversation_revision=revision,
        tool_name=tool_name,
        output={"status": "completed"} if output is None else output,
        receipt=make_receipt(tool_name=tool_name) if receipt is None else receipt,
        status=status,
        intent_summary="Research task",
        approval_request=approval_request,
    )


def make_expected_task(
    task_id: str = "task_001",
    session_id: str = "session_xyz",
    turn_id: int = 1,
    revision: int = 1,
    tool_name: str = "research_and_report",
    status: TaskStatus = TaskStatus.RUNNING,
) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        session_id=session_id,
        turn_id=turn_id,
        conversation_revision=revision,
        tool_name=tool_name,
        arguments={"query": "test"},
        status=status,
    )


class TestResultGate(unittest.TestCase):

    def setUp(self) -> None:
        self.gate = ResultGate()

    # -------------------------------------------------------------------------
    # 1. Freshness & Revision Tests
    # -------------------------------------------------------------------------
    def test_fresh_result_accepted(self) -> None:
        """Result matching current session revision is accepted."""
        result = make_result(revision=1)
        decision = self.gate.evaluate(result, current_revision=1)

        self.assertTrue(decision.is_accepted)
        self.assertEqual(decision.status, GateStatus.ACCEPTED)
        self.assertEqual(decision.task_id, "task_001")
        self.assertIsNotNone(decision.sanitized_result)
        self.assertEqual(decision.sanitized_result.status, TaskStatus.SUCCEEDED)

    def test_stale_result_superseded(self) -> None:
        """Result with revision < current_revision is marked SUPERSEDED."""
        result = make_result(revision=1)
        decision = self.gate.evaluate(result, current_revision=2)

        self.assertTrue(decision.is_superseded)
        self.assertEqual(decision.status, GateStatus.SUPERSEDED)
        self.assertIn("Stale result", decision.reason)
        self.assertIsNotNone(decision.sanitized_result)
        self.assertEqual(decision.sanitized_result.status, TaskStatus.SUPERSEDED)
        self.assertIn("[SUPERSEDED]", decision.sanitized_result.receipt.summary)
        self.assertFalse(decision.sanitized_result.receipt.success)

    def test_future_revision_anomaly_rejected(self) -> None:
        """Result claiming a future revision is rejected as an anomaly."""
        result = make_result(revision=3)
        decision = self.gate.evaluate(result, current_revision=2)

        self.assertTrue(decision.is_rejected)
        self.assertEqual(decision.status, GateStatus.REJECTED)
        self.assertIn("Temporal anomaly", decision.reason)

    def test_is_fresh_helper(self) -> None:
        """is_fresh accurately reflects revision match."""
        result_rev1 = make_result(revision=1)
        self.assertTrue(self.gate.is_fresh(result_rev1, current_revision=1))
        self.assertFalse(self.gate.is_fresh(result_rev1, current_revision=2))

    # -------------------------------------------------------------------------
    # 2. Session ID & Task ID Validation
    # -------------------------------------------------------------------------
    def test_session_id_mismatch_rejected(self) -> None:
        """Result with mismatched session ID is rejected."""
        result = make_result(session_id="session_A")
        decision = self.gate.evaluate(result, current_revision=1, session_id="session_B")

        self.assertTrue(decision.is_rejected)
        self.assertEqual(decision.status, GateStatus.REJECTED)
        self.assertIn("Session mismatch", decision.reason)

    def test_task_id_mismatch_rejected(self) -> None:
        """Result task_id mismatching expected task record is rejected."""
        result = make_result(task_id="task_001")
        expected_task = make_expected_task(task_id="task_999")
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            session_id="session_xyz",
            expected_task=expected_task,
        )

        self.assertTrue(decision.is_rejected)
        self.assertIn("Task ID mismatch", decision.reason)

    # -------------------------------------------------------------------------
    # 3. Full Coordinate Validation against Expected TaskRecord
    # -------------------------------------------------------------------------
    def test_coordinate_session_id_mismatch_rejected(self) -> None:
        """Result session_id mismatching expected task session_id is rejected."""
        result = make_result(session_id="session_A")
        expected_task = make_expected_task(session_id="session_B")
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("Session ID mismatch", decision.reason)

    def test_coordinate_turn_id_mismatch_rejected(self) -> None:
        """Result turn_id mismatching expected task turn_id is rejected."""
        result = make_result(turn_id=1)
        expected_task = make_expected_task(turn_id=2)
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("Turn ID mismatch", decision.reason)

    def test_coordinate_task_revision_mismatch_rejected(self) -> None:
        """Result claiming revision different from assigned task revision is rejected."""
        result = make_result(revision=2)
        expected_task = make_expected_task(revision=1)
        # Even if current_revision is 2, result cannot forge an assigned revision
        decision = self.gate.evaluate(
            result,
            current_revision=2,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("Task revision mismatch", decision.reason)

    def test_coordinate_tool_name_mismatch_rejected(self) -> None:
        """Result tool_name mismatching expected task tool_name is rejected."""
        result = make_result(tool_name="create_docx")
        expected_task = make_expected_task(tool_name="web_search")
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("Tool name mismatch", decision.reason)

    # -------------------------------------------------------------------------
    # 4. Lifecycle Terminality Enforcement
    # -------------------------------------------------------------------------
    def test_already_cancelled_task_result_superseded(self) -> None:
        """Result for an already-cancelled task is marked SUPERSEDED."""
        result = make_result(task_id="task_001", revision=1, tool_name="research_and_report")
        expected_task = make_expected_task(
            task_id="task_001",
            revision=1,
            tool_name="research_and_report",
            status=TaskStatus.CANCELLED,
        )
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            session_id="session_xyz",
            expected_task=expected_task,
        )

        self.assertTrue(decision.is_superseded)
        self.assertIn("was already CANCELLED", decision.reason)

    def test_already_superseded_task_result_superseded(self) -> None:
        """Result for an already-superseded task remains SUPERSEDED."""
        result = make_result(task_id="task_001", revision=1, tool_name="research_and_report")
        expected_task = make_expected_task(
            task_id="task_001",
            revision=1,
            tool_name="research_and_report",
            status=TaskStatus.SUPERSEDED,
        )
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            session_id="session_xyz",
            expected_task=expected_task,
        )

        self.assertTrue(decision.is_superseded)
        self.assertIn("was already SUPERSEDED", decision.reason)

    def test_terminal_succeeded_task_rejected(self) -> None:
        """Late or duplicate result for already SUCCEEDED task is REJECTED."""
        result = make_result(task_id="task_001", revision=1)
        expected_task = make_expected_task(
            task_id="task_001",
            revision=1,
            status=TaskStatus.SUCCEEDED,
        )
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("already in terminal status SUCCEEDED", decision.reason)

    def test_terminal_failed_task_rejected(self) -> None:
        """Late or duplicate result for already FAILED task is REJECTED."""
        result = make_result(task_id="task_001", revision=1)
        expected_task = make_expected_task(
            task_id="task_001",
            revision=1,
            status=TaskStatus.FAILED,
        )
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("already in terminal status FAILED", decision.reason)

    def test_terminal_outcome_unknown_task_rejected(self) -> None:
        """Late result for already OUTCOME_UNKNOWN task is REJECTED."""
        result = make_result(task_id="task_001", revision=1)
        expected_task = make_expected_task(
            task_id="task_001",
            revision=1,
            status=TaskStatus.OUTCOME_UNKNOWN,
        )
        decision = self.gate.evaluate(
            result,
            current_revision=1,
            expected_task=expected_task,
        )
        self.assertTrue(decision.is_rejected)
        self.assertIn("already in terminal status OUTCOME_UNKNOWN", decision.reason)

    # -------------------------------------------------------------------------
    # 5. Status Whitelisting & Receipt Validity
    # -------------------------------------------------------------------------
    def test_running_status_rejected(self) -> None:
        """TaskResult claiming status=RUNNING is not a valid completion result."""
        result = make_result(status=TaskStatus.RUNNING)
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("not a valid completion status", decision.reason)

    def test_queued_status_rejected(self) -> None:
        """TaskResult claiming status=QUEUED is rejected."""
        result = make_result(status=TaskStatus.QUEUED)
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("not a valid completion status", decision.reason)

    def test_missing_receipt_rejected(self) -> None:
        """TaskResult missing required ToolReceipt is rejected."""
        result = TaskResult(
            task_id="task_001",
            session_id="session_xyz",
            turn_id=1,
            conversation_revision=1,
            tool_name="research_and_report",
            output={},
            receipt=None,  # type: ignore[arg-type]
            status=TaskStatus.SUCCEEDED,
            intent_summary="test",
        )
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("missing required ToolReceipt", decision.reason)

    def test_succeeded_status_with_failed_receipt_rejected(self) -> None:
        """SUCCEEDED result with a failed ToolReceipt is rejected for contradiction."""
        failed_receipt = make_receipt(success=False, summary="Execution failed with 500")
        result = make_result(
            status=TaskStatus.SUCCEEDED,
            receipt=failed_receipt,
        )
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("SUCCEEDED but ToolReceipt indicates failure", decision.reason)

    # -------------------------------------------------------------------------
    # 6. WAITING_APPROVAL Invariants
    # -------------------------------------------------------------------------
    def test_waiting_approval_missing_request_rejected(self) -> None:
        """WAITING_APPROVAL result without ApprovalRequest is rejected."""
        result = make_result(status=TaskStatus.WAITING_APPROVAL, approval_request=None)
        decision = self.gate.evaluate(result, current_revision=1)

        self.assertTrue(decision.is_rejected)
        self.assertIn("approval_request is None", decision.reason)

    def test_waiting_approval_identity_mismatch_rejected(self) -> None:
        """WAITING_APPROVAL result with mismatched ApprovalRequest identity is rejected."""
        req = ApprovalRequest(
            approval_id="app_123",
            task_id="WRONG_TASK",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
        )
        result = make_result(
            task_id="task_001",
            status=TaskStatus.WAITING_APPROVAL,
            approval_request=req,
        )
        decision = self.gate.evaluate(result, current_revision=1)

        self.assertTrue(decision.is_rejected)
        self.assertIn("identity mismatch", decision.reason)

    def test_waiting_approval_revision_mismatch_rejected(self) -> None:
        """WAITING_APPROVAL with ApprovalRequest revision mismatching result is rejected."""
        req = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=2,  # mismatch with result.conversation_revision=1
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
        )
        result = make_result(
            task_id="task_001",
            revision=1,
            status=TaskStatus.WAITING_APPROVAL,
            approval_request=req,
        )
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("ApprovalRequest revision", decision.reason)

    def test_waiting_approval_non_pending_status_rejected(self) -> None:
        """WAITING_APPROVAL with ApprovalRequest not in PENDING status is rejected."""
        req = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
            status=ApprovalStatus.APPROVED,  # must be PENDING when entering wait
        )
        result = make_result(
            task_id="task_001",
            status=TaskStatus.WAITING_APPROVAL,
            approval_request=req,
        )
        decision = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(decision.is_rejected)
        self.assertIn("status must be PENDING", decision.reason)

    def test_waiting_approval_empty_fields_rejected(self) -> None:
        """WAITING_APPROVAL with empty approval_id, action_name, or parameters_hash is rejected."""
        # Empty approval_id
        req_bad_id = ApprovalRequest(
            approval_id="  ",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
        )
        res_bad_id = make_result(status=TaskStatus.WAITING_APPROVAL, approval_request=req_bad_id)
        dec = self.gate.evaluate(res_bad_id, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("approval_id is empty", dec.reason)

        # Empty action_name
        req_bad_act = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="",
            parameters_hash="abc",
            summary="send email",
        )
        res_bad_act = make_result(status=TaskStatus.WAITING_APPROVAL, approval_request=req_bad_act)
        dec = self.gate.evaluate(res_bad_act, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("action_name is empty", dec.reason)

        # Empty parameters_hash
        req_bad_hash = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="",
            summary="send email",
        )
        res_bad_hash = make_result(status=TaskStatus.WAITING_APPROVAL, approval_request=req_bad_hash)
        dec = self.gate.evaluate(res_bad_hash, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("parameters_hash is empty", dec.reason)

    def test_waiting_approval_valid_accepted(self) -> None:
        """Valid WAITING_APPROVAL result is accepted."""
        req = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
        )
        result = make_result(
            task_id="task_001",
            status=TaskStatus.WAITING_APPROVAL,
            approval_request=req,
        )
        decision = self.gate.evaluate(result, current_revision=1)

        self.assertTrue(decision.is_accepted)
        self.assertEqual(decision.sanitized_result.status, TaskStatus.WAITING_APPROVAL)
        self.assertEqual(decision.sanitized_result.approval_request.approval_id, "app_123")

    def test_stale_waiting_approval_sanitizes_approval_request(self) -> None:
        """When WAITING_APPROVAL arrives stale, the pending approval request is stripped."""
        req = ApprovalRequest(
            approval_id="app_123",
            task_id="task_001",
            session_id="session_xyz",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash="abc",
            summary="send email",
        )
        result = make_result(
            task_id="task_001",
            revision=1,
            status=TaskStatus.WAITING_APPROVAL,
            approval_request=req,
        )
        # Session revision has bumped to 2
        decision = self.gate.evaluate(result, current_revision=2)

        self.assertTrue(decision.is_superseded)
        self.assertEqual(decision.sanitized_result.status, TaskStatus.SUPERSEDED)
        self.assertIsNone(decision.sanitized_result.approval_request)

    # -------------------------------------------------------------------------
    # 7. Operational Truth Preservation & Sanitization
    # -------------------------------------------------------------------------
    def test_outcome_unknown_accepted(self) -> None:
        """OUTCOME_UNKNOWN result is accepted and preserves status."""
        result = make_result(status=TaskStatus.OUTCOME_UNKNOWN)
        decision = self.gate.evaluate(result, current_revision=1)

        self.assertTrue(decision.is_accepted)
        self.assertEqual(decision.sanitized_result.status, TaskStatus.OUTCOME_UNKNOWN)
        self.assertIn("OUTCOME_UNKNOWN", decision.reason)

    def test_operational_truth_preserved_on_superseded(self) -> None:
        """Sanitized superseded results quarantine output while audit_record preserves operational truth."""
        raw_output = {"doc_path": "/tmp/report.docx", "bytes": 1024}
        result = make_result(
            task_id="task_001",
            revision=1,
            status=TaskStatus.SUCCEEDED,
            output=raw_output,
        )
        decision = self.gate.evaluate(result, current_revision=2)

        self.assertTrue(decision.is_superseded)
        sanitized = decision.sanitized_result
        self.assertIsNotNone(sanitized)
        self.assertEqual(sanitized.status, TaskStatus.SUPERSEDED)
        # Conversational output is clean and quarantined
        self.assertTrue(sanitized.output["superseded"])
        self.assertNotIn("operational_output", sanitized.output)
        self.assertIn("[SUPERSEDED]", sanitized.receipt.summary)
        self.assertFalse(sanitized.receipt.success)

        # Operational audit record is preserved privately on GateDecision
        self.assertIsNotNone(decision.audit_record)
        self.assertEqual(decision.audit_record["operational_status"], "SUCCEEDED")
        self.assertEqual(decision.audit_record["operational_output"], raw_output)

    def test_expected_task_created_status_rejected(self) -> None:
        """Execution result for a task still in CREATED status is REJECTED."""
        result = make_result(task_id="task_001", revision=1)
        expected_task = make_expected_task(task_id="task_001", revision=1, status=TaskStatus.CREATED)
        decision = self.gate.evaluate(result, current_revision=1, expected_task=expected_task)

        self.assertTrue(decision.is_rejected)
        self.assertIn("non-executing status CREATED", decision.reason)

    def test_expected_task_queued_status_rejected(self) -> None:
        """Execution result for a task still in QUEUED status is REJECTED."""
        result = make_result(task_id="task_001", revision=1)
        expected_task = make_expected_task(task_id="task_001", revision=1, status=TaskStatus.QUEUED)
        decision = self.gate.evaluate(result, current_revision=1, expected_task=expected_task)

        self.assertTrue(decision.is_rejected)
        self.assertIn("non-executing status QUEUED", decision.reason)

    # -------------------------------------------------------------------------
    # 8. Structural Integrity Checks
    # -------------------------------------------------------------------------
    def test_structural_empty_task_id_rejected(self) -> None:
        result = make_result(task_id="   ")
        dec = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("empty or invalid task_id", dec.reason)

    def test_structural_empty_session_id_rejected(self) -> None:
        result = make_result(session_id="")
        dec = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("empty or invalid session_id", dec.reason)

    def test_structural_empty_tool_name_rejected(self) -> None:
        result = make_result(tool_name="")
        dec = self.gate.evaluate(result, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("empty or invalid tool_name", dec.reason)

    def test_structural_negative_coordinates_rejected(self) -> None:
        res_neg_turn = make_result(turn_id=-1)
        dec = self.gate.evaluate(res_neg_turn, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("negative turn_id", dec.reason)

        res_neg_rev = make_result(revision=-1)
        dec = self.gate.evaluate(res_neg_rev, current_revision=1)
        self.assertTrue(dec.is_rejected)
        self.assertIn("conversation_revision", dec.reason)


if __name__ == "__main__":
    unittest.main()
