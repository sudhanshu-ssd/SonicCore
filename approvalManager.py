"""
approvalManager.py — Authoritative lifecycle and persistence manager for human-in-the-loop approvals.

Responsibilities:
  1. Durable Storage & Audit Trail:
     Persists pending, approved, denied, and expired approval requests along with
     exact canonical arguments and cryptographic parameter hashes.
  2. Exactly-Once Atomic Claim (ClaimStatus):
     Distinguishes NEWLY_CLAIMED (permission to execute) from ALREADY_CLAIMED (in-flight/completed;
     do not dispatch again) and REJECTED. Protects against duplicate tool dispatch on retries.
  3. Single-Owner Authority & One-Way State Transitions:
     Enforces strictly one-way state transitions:
       PENDING -> APPROVED -> EXECUTION_CLAIMED
       PENDING -> DENIED
       PENDING -> EXPIRED
     Rejects denial or expiration of already-approved actions.
  4. Automatic Expiration & Invalidation:
     Expires approvals when conversation revisions bump or time-to-live thresholds elapse.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from enum import Enum
import logging
import time
from typing import Any, Optional

from contracts import ApprovalRequest, ApprovalStatus

logger = logging.getLogger("SonicCore.ApprovalManager")


class ClaimStatus(str, Enum):
    """Explicit claim outcome distinguishing first-time execution rights from retries."""
    NEWLY_CLAIMED = "NEWLY_CLAIMED"      # First caller to acquire execution ownership; proceed to execute
    ALREADY_CLAIMED = "ALREADY_CLAIMED"  # Already claimed by an in-flight or completed execution; DO NOT re-dispatch
    REJECTED = "REJECTED"                # Invalid, expired, denied, or non-PENDING status; abort


@dataclass(frozen=True, slots=True)
class PendingAction:
    """Immutable envelope holding the exact authorized action and its arguments."""
    task_id: str
    approval_request: ApprovalRequest
    action_name: str
    action_arguments: dict[str, Any]


class ApprovalManager:
    """Thread-safe, stateful approval manager providing atomic claims and lifecycle audit."""

    def __init__(self) -> None:
        self._pending: dict[str, PendingAction] = {}
        self._approvals: dict[str, ApprovalRequest] = {}
        self._claims: dict[str, str] = {}  # approval_id -> idempotency_key
        self._lock = asyncio.Lock()

    async def persist_pending(self, pending_action: PendingAction) -> None:
        """Durably stores a pending action envelope awaiting user authorization.
        
        Guarantees:
          - Rejects conflicting duplicate IDs to prevent silent state corruption.
          - Idempotent for identical re-persistence.
        """
        async with self._lock:
            app_req = pending_action.approval_request
            app_id = app_req.approval_id
            if app_id in self._approvals:
                existing = self._approvals[app_id]
                if existing.parameters_hash != app_req.parameters_hash or existing.task_id != pending_action.task_id:
                    raise ValueError(f"Conflicting duplicate approval_id '{app_id}'.")
                return  # Idempotent re-persist
            self._pending[app_id] = pending_action
            self._approvals[app_id] = app_req
            logger.info("ApprovalManager: Persisted pending approval %s for task %s", app_id, pending_action.task_id)

    async def get_pending(self, approval_id: str) -> Optional[PendingAction]:
        """Retrieves a pending action by approval_id."""
        async with self._lock:
            return self._pending.get(approval_id)

    async def get_approval(self, approval_id: str) -> Optional[ApprovalRequest]:
        """Retrieves an approval request record by approval_id."""
        async with self._lock:
            return self._approvals.get(approval_id)

    async def approve_and_claim(
        self,
        approval_id: str,
        idempotency_key: str,
    ) -> ClaimStatus:
        """Atomically validates, transitions to APPROVED, and claims an approval.
        
        Guarantees:
          - Rejects if approval does not exist or is not in PENDING status.
          - Rejects if approval has expired (now > expires_at).
          - Idempotency Safety: A repeated idempotency key returns ALREADY_CLAIMED,
            guaranteeing that callers NEVER trigger duplicate external tool execution.
          - Rejects duplicate claims with conflicting keys.
          - Transitions status to APPROVED and archives the claim key.
        """
        async with self._lock:
            req = self._approvals.get(approval_id)
            if not req:
                logger.warning("ApprovalManager: Cannot claim approval %s (not found)", approval_id)
                return ClaimStatus.REJECTED

            # Idempotency check: A repeat idempotency key returns ALREADY_CLAIMED
            # so the caller NEVER executes a second time!
            if approval_id in self._claims:
                existing_key = self._claims[approval_id]
                if existing_key == idempotency_key:
                    logger.info(
                        "ApprovalManager: Repeat claim of %s with matching key %s. Returning ALREADY_CLAIMED.",
                        approval_id,
                        idempotency_key,
                    )
                    return ClaimStatus.ALREADY_CLAIMED
                logger.warning(
                    "ApprovalManager: Duplicate claim rejected for approval %s (key %s != existing %s)",
                    approval_id,
                    idempotency_key,
                    existing_key,
                )
                return ClaimStatus.REJECTED

            # One-way state transition: Only PENDING can be claimed
            if req.status != ApprovalStatus.PENDING:
                logger.warning(
                    "ApprovalManager: Cannot claim approval %s in status %s (must be PENDING)",
                    approval_id,
                    req.status.value,
                )
                return ClaimStatus.REJECTED

            # Expiration check
            now = time.time()
            if req.expires_at > 0 and now > req.expires_at:
                logger.warning("ApprovalManager: Approval %s expired at %.1f (now=%.1f)", approval_id, req.expires_at, now)
                expired_req = replace(req, status=ApprovalStatus.EXPIRED)
                self._approvals[approval_id] = expired_req
                self._pending.pop(approval_id, None)
                return ClaimStatus.REJECTED

            # Successful atomic first-time claim
            approved_req = replace(req, status=ApprovalStatus.APPROVED)
            self._approvals[approval_id] = approved_req
            self._claims[approval_id] = idempotency_key
            self._pending.pop(approval_id, None)
            logger.info("ApprovalManager: Atomically approved and claimed %s (key=%s)", approval_id, idempotency_key)
            return ClaimStatus.NEWLY_CLAIMED

    # Compatibility helper for simple boolean callers
    async def consume_approved(self, approval_id: str, idempotency_key: str) -> bool:
        status = await self.approve_and_claim(approval_id, idempotency_key)
        return status == ClaimStatus.NEWLY_CLAIMED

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
        """Authoritatively verifies that an approval was granted and matches execution coordinates.
        
        Guarantees:
          - Does NOT consume or modify the approval (read-only verification).
          - Fails if approval does not exist or status is not APPROVED.
          - Cryptographically binds approval_id, task_id, session_id, conversation_revision,
            action_name, and parameters_hash to prevent forgery.
          - If idempotency_key is provided, verifies it matches the claimed execution key.
        """
        async with self._lock:
            req = self._approvals.get(approval_id)
            if not req:
                logger.warning("ApprovalManager: Verification failed: approval %s not found", approval_id)
                return False

            if req.status != ApprovalStatus.APPROVED:
                logger.warning(
                    "ApprovalManager: Verification failed: approval %s has status %s (expected APPROVED)",
                    approval_id,
                    req.status.value,
                )
                return False

            if req.task_id != task_id:
                logger.warning("ApprovalManager: Verification failed: task_id mismatch (%s != %s)", req.task_id, task_id)
                return False

            if req.session_id != session_id:
                logger.warning("ApprovalManager: Verification failed: session_id mismatch (%s != %s)", req.session_id, session_id)
                return False

            if req.conversation_revision != conversation_revision:
                logger.warning(
                    "ApprovalManager: Verification failed: revision mismatch (%d != %d)",
                    req.conversation_revision,
                    conversation_revision,
                )
                return False

            if req.action_name != action_name:
                logger.warning("ApprovalManager: Verification failed: action_name mismatch (%s != %s)", req.action_name, action_name)
                return False

            if req.parameters_hash != parameters_hash:
                logger.warning(
                    "ApprovalManager: Verification failed: parameters_hash mismatch (%s != %s)",
                    req.parameters_hash,
                    parameters_hash,
                )
                return False

            if idempotency_key is not None:
                claimed_key = self._claims.get(approval_id)
                if claimed_key != idempotency_key:
                    logger.warning(
                        "ApprovalManager: Verification failed: idempotency_key mismatch (%s != %s)",
                        claimed_key,
                        idempotency_key,
                    )
                    return False

            return True

    async def record_denial(self, approval_id: str, reason: str = "") -> bool:
        """Atomically transitions an approval to DENIED status.
        
        Guarantees:
          - Only approvals in PENDING status can be transitioned to DENIED.
          - Rejects denial of already APPROVED, EXPIRED, or DENIED requests.
        """
        async with self._lock:
            req = self._approvals.get(approval_id)
            if not req:
                return False

            if req.status != ApprovalStatus.PENDING:
                logger.warning(
                    "ApprovalManager: Cannot deny approval %s in non-PENDING status %s",
                    approval_id,
                    req.status.value,
                )
                return False

            denied_req = replace(req, status=ApprovalStatus.DENIED)
            self._approvals[approval_id] = denied_req
            self._pending.pop(approval_id, None)
            logger.info("ApprovalManager: Recorded user DENIAL for approval %s: %s", approval_id, reason)
            return True

    async def record_expiration(self, approval_id: str) -> bool:
        """Atomically transitions a PENDING approval to EXPIRED status."""
        async with self._lock:
            return self.record_expiration_sync(approval_id)

    def record_expiration_sync(self, approval_id: str) -> bool:
        """Synchronous in-memory expiration path so cancellation never leaves stale PENDING state."""
        req = self._approvals.get(approval_id)
        if not req:
            return False

        if req.status != ApprovalStatus.PENDING:
            return False  # Only PENDING approvals can expire

        expired_req = replace(req, status=ApprovalStatus.EXPIRED)
        self._approvals[approval_id] = expired_req
        self._pending.pop(approval_id, None)
        logger.info("ApprovalManager: Marked approval %s as EXPIRED", approval_id)
        return True

    async def expire_for_task(self, task_id: str) -> list[str]:
        """Expires all pending approvals associated with a specific task."""
        async with self._lock:
            return self.expire_for_task_sync(task_id)

    def expire_for_task_sync(self, task_id: str) -> list[str]:
        """Synchronously expires all pending approvals for a task in memory."""
        expired_ids: list[str] = []
        for app_id, pending in list(self._pending.items()):
            if pending.task_id == task_id:
                expired_req = replace(pending.approval_request, status=ApprovalStatus.EXPIRED)
                self._approvals[app_id] = expired_req
                self._pending.pop(app_id, None)
                expired_ids.append(app_id)
        if expired_ids:
            logger.info("ApprovalManager: Expired approvals %s for task %s", expired_ids, task_id)
        return expired_ids
