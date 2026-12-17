"""
test_approval_manager.py — Unit tests for the ApprovalManager authority plane.

Verifies:
  1. Persisting pending action stores record and approval request.
  2. Conflicting duplicate approval_ids are rejected with ValueError.
  3. Exactly-once atomic claims with ClaimStatus:
     - First claim with idempotency key returns ClaimStatus.NEWLY_CLAIMED.
     - Repeat claim with identical key returns ClaimStatus.ALREADY_CLAIMED (never executes twice!).
     - Second claim with conflicting key returns ClaimStatus.REJECTED.
  4. Non-PENDING approvals cannot be claimed (ClaimStatus.REJECTED).
  5. Expired approvals cannot be claimed and transition to EXPIRED.
  6. User denial atomically transitions record to DENIED, but cannot deny already APPROVED actions.
  7. Task invalidation expires all associated pending approvals.
"""

from __future__ import annotations

import time
from typing import Any, Coroutine, TypeVar
import unittest

from approvalManager import ApprovalManager, ClaimStatus, PendingAction
from contracts import ApprovalRequest, ApprovalStatus

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def make_pending(
    approval_id: str = "app_001",
    task_id: str = "task_001",
    session_id: str = "sess_1",
    revision: int = 1,
    action_name: str = "email_send",
    arguments: dict[str, Any] | None = None,
    expires_at: float = 0.0,
) -> PendingAction:
    req = ApprovalRequest(
        approval_id=approval_id,
        task_id=task_id,
        session_id=session_id,
        conversation_revision=revision,
        action_name=action_name,
        parameters_hash="param_hash_abc",
        summary=f"Authorize {action_name}",
        status=ApprovalStatus.PENDING,
        created_at=time.time(),
        expires_at=expires_at,
    )
    return PendingAction(
        task_id=task_id,
        approval_request=req,
        action_name=action_name,
        action_arguments={"recipient": "cto@acme.com"} if arguments is None else arguments,
    )


class TestApprovalManager(unittest.TestCase):

    def setUp(self) -> None:
        self.mgr = ApprovalManager()

    def test_persist_and_retrieve_pending(self) -> None:
        pending = make_pending()
        run_coro(self.mgr.persist_pending(pending))

        fetched_action = run_coro(self.mgr.get_pending("app_001"))
        self.assertIsNotNone(fetched_action)
        self.assertEqual(fetched_action.action_name, "email_send")
        self.assertEqual(fetched_action.action_arguments, {"recipient": "cto@acme.com"})

        fetched_req = run_coro(self.mgr.get_approval("app_001"))
        self.assertIsNotNone(fetched_req)
        self.assertEqual(fetched_req.status, ApprovalStatus.PENDING)

    def test_persist_conflicting_duplicate_id_rejected(self) -> None:
        p1 = make_pending(approval_id="app_dup", task_id="task_1")
        run_coro(self.mgr.persist_pending(p1))

        # Conflicting action with same approval_id but different task_id
        p2 = make_pending(approval_id="app_dup", task_id="task_2")
        with self.assertRaises(ValueError):
            run_coro(self.mgr.persist_pending(p2))

    def test_approve_and_claim_atomic_and_idempotent(self) -> None:
        pending = make_pending()
        run_coro(self.mgr.persist_pending(pending))

        # First claim with key_123 succeeds -> NEWLY_CLAIMED
        status = run_coro(self.mgr.approve_and_claim("app_001", "key_123"))
        self.assertEqual(status, ClaimStatus.NEWLY_CLAIMED)

        # Pending action is popped from pending registry
        self.assertIsNone(run_coro(self.mgr.get_pending("app_001")))

        # Stored request is APPROVED
        req = run_coro(self.mgr.get_approval("app_001"))
        self.assertIsNotNone(req)
        self.assertEqual(req.status, ApprovalStatus.APPROVED)

        # Repeat claim with same idempotency key returns ALREADY_CLAIMED (never execute twice!)
        repeat_status = run_coro(self.mgr.approve_and_claim("app_001", "key_123"))
        self.assertEqual(repeat_status, ClaimStatus.ALREADY_CLAIMED)

        # Duplicate claim with DIFFERENT key is rejected
        competing_status = run_coro(self.mgr.approve_and_claim("app_001", "different_key_456"))
        self.assertEqual(competing_status, ClaimStatus.REJECTED)

    def test_expired_approval_rejected(self) -> None:
        past_time = time.time() - 10.0
        pending = make_pending(approval_id="app_exp", expires_at=past_time)
        run_coro(self.mgr.persist_pending(pending))

        status = run_coro(self.mgr.approve_and_claim("app_exp", "key_exp"))
        self.assertEqual(status, ClaimStatus.REJECTED)

        req = run_coro(self.mgr.get_approval("app_exp"))
        self.assertIsNotNone(req)
        self.assertEqual(req.status, ApprovalStatus.EXPIRED)

    def test_record_denial_and_one_way_transition(self) -> None:
        pending = make_pending(approval_id="app_deny")
        run_coro(self.mgr.persist_pending(pending))

        recorded = run_coro(self.mgr.record_denial("app_deny", reason="User cancelled"))
        self.assertTrue(recorded)

        req = run_coro(self.mgr.get_approval("app_deny"))
        self.assertIsNotNone(req)
        self.assertEqual(req.status, ApprovalStatus.DENIED)

        # Claiming a DENIED approval is rejected
        claim_status = run_coro(self.mgr.approve_and_claim("app_deny", "key_after_deny"))
        self.assertEqual(claim_status, ClaimStatus.REJECTED)

        # Once an approval is APPROVED, it CANNOT be changed to DENIED (one-way state transition)
        p_app = make_pending(approval_id="app_to_approve")
        run_coro(self.mgr.persist_pending(p_app))
        run_coro(self.mgr.approve_and_claim("app_to_approve", "key_app"))
        deny_after_approved = run_coro(self.mgr.record_denial("app_to_approve", "Too late to deny"))
        self.assertFalse(deny_after_approved)
        self.assertEqual(run_coro(self.mgr.get_approval("app_to_approve")).status, ApprovalStatus.APPROVED)

    def test_expire_for_task(self) -> None:
        p1 = make_pending(approval_id="app_t1", task_id="task_99")
        p2 = make_pending(approval_id="app_t2", task_id="task_99")
        p3 = make_pending(approval_id="app_other", task_id="task_other")

        run_coro(self.mgr.persist_pending(p1))
        run_coro(self.mgr.persist_pending(p2))
        run_coro(self.mgr.persist_pending(p3))

        expired_ids = run_coro(self.mgr.expire_for_task("task_99"))
        self.assertCountEqual(expired_ids, ["app_t1", "app_t2"])

        self.assertEqual(run_coro(self.mgr.get_approval("app_t1")).status, ApprovalStatus.EXPIRED)
        self.assertEqual(run_coro(self.mgr.get_approval("app_t2")).status, ApprovalStatus.EXPIRED)
        # Other task unaffected
        self.assertEqual(run_coro(self.mgr.get_approval("app_other")).status, ApprovalStatus.PENDING)


if __name__ == "__main__":
    unittest.main()
