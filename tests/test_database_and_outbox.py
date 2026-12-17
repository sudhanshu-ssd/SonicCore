"""
test_database_and_outbox.py — Stage 6 Tests for Database Schema, Repositories,
Durable Approval Claims, Persistent `tool_executions` Crash Recovery & Outbox Relay.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import tempfile
import time
import unittest

import httpx

from sqlalchemy import select
from approvalManager import ApprovalManager, ClaimStatus, PendingAction
from artifactStore import ArtifactRecord, ArtifactSecurityError, ArtifactStore
from contracts import (
    ApprovalRequest,
    ApprovalStatus,
    MessageRecord,
    TaskRecord,
    TaskStatus,
    ToolExecutionContext,
    ToolReceipt,
)
from database import DatabaseManager, OutboxEventORM, normalize_database_url
from outbox import OutboxMessage, TransactionalOutbox
from reasoner import compute_parameters_hash
from repositories import (
    DurableApprovalRepository,
    DurableExecutionLedger,
    RuntimeRepository,
)
from soniccore_mcp_server import SonicCoreToolRegistry
from toolRunner import SideEffectTimeoutError, ToolRunner


class TestDatabaseUrlNormalization(unittest.TestCase):
    def test_normalizes_postgres_and_sqlite_urls(self) -> None:
        self.assertEqual(
            normalize_database_url("postgres://u:p@host:5432/db"),
            "postgresql+asyncpg://u:p@host:5432/db",
        )
        self.assertEqual(
            normalize_database_url("postgresql://u:p@host:5432/db"),
            "postgresql+asyncpg://u:p@host:5432/db",
        )
        self.assertEqual(
            normalize_database_url("sqlite:///./local.db"),
            "sqlite+aiosqlite:///./local.db",
        )


class TestStage6PersistenceAndOutbox(unittest.TestCase):
    """End-to-end Stage 6 persistence tests backed by real async SQLAlchemy + aiosqlite."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_runtime_repository_persists_session_messages_tasks_artifacts_and_outbox(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)

                await repo.upsert_session("sess_1", user_id="cto_visitor", conversation_revision=1, turn_id=2)
                msg = MessageRecord(
                    message_id="msg_1",
                    session_id="sess_1",
                    role="user",
                    content="Research Acme Corp and email me the Word report.",
                    turn_id=1,
                )
                await repo.append_message(msg)

                task = TaskRecord(
                    task_id="task_1",
                    session_id="sess_1",
                    turn_id=1,
                    conversation_revision=1,
                    tool_name="research_and_report",
                    arguments={"query": "Acme Corp"},
                    status=TaskStatus.RUNNING,
                    intent_summary="Research Acme Corp",
                )
                await repo.upsert_task(task)

                store = ArtifactStore(base_dir=self.temp_dir)
                art_id, art_path = store.allocate_artifact_path("acme.docx", required_ext=".docx")
                art_path.write_bytes(b"fake-docx-binary")
                art_rec = store.register_artifact(art_id, art_path, art_path.name, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                await repo.save_artifact(art_rec, session_id="sess_1", task_id="task_1", sha256_checksum="abc123")
                await repo.add_memory("cto_visitor", "Prefers concise executive summaries.", session_id="sess_1")

                loaded_msgs = await repo.list_messages("sess_1")
                loaded_task = await repo.get_task("task_1")
                loaded_art = await repo.get_artifact(art_id)
                memories = await repo.get_user_memories("cto_visitor")

                self.assertEqual(len(loaded_msgs), 1)
                self.assertEqual(loaded_msgs[0].content, msg.content)
                self.assertIsNotNone(loaded_task)
                self.assertEqual(loaded_task.status, TaskStatus.RUNNING)
                self.assertIsNotNone(loaded_art)
                self.assertEqual(loaded_art.sha256_checksum, "abc123")
                self.assertEqual(memories, ["Prefers concise executive summaries."])

                # Verify outbox events were committed atomically alongside writes
                delivered: list[OutboxMessage] = []

                async def _on_event(evt: OutboxMessage) -> None:
                    delivered.append(evt)

                relay = TransactionalOutbox(db, handlers={"xray_events": _on_event})
                stats = await relay.dispatch_batch()
                self.assertEqual(stats.dispatched, 3)  # message + task + artifact
                self.assertEqual({e.event_type for e in delivered}, {"MESSAGE_COMMITTED", "TASK_RUNNING", "ARTIFACT_CREATED"})
            finally:
                await db.close()

        asyncio.run(_run())

    def test_durable_approval_atomic_concurrent_claim_and_expiration(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                approvals = DurableApprovalRepository(db)

                args = {"recipient": "cto@acme.com", "subject": "Report", "body": "Ready."}
                param_hash = compute_parameters_hash(
                    arguments=args,
                    action_name="email_send",
                    task_id="task_a",
                    session_id="sess_a",
                    conversation_revision=1,
                    turn_id=1,
                )
                pending = PendingAction(
                    task_id="task_a",
                    approval_request=ApprovalRequest(
                        approval_id="app_atomic_1",
                        task_id="task_a",
                        session_id="sess_a",
                        conversation_revision=1,
                        action_name="email_send",
                        parameters_hash=param_hash,
                        summary="Send email to cto@acme.com",
                        status=ApprovalStatus.PENDING,
                        expires_at=time.time() + 120,
                    ),
                    action_name="email_send",
                    action_arguments=args,
                )
                await approvals.persist_pending(pending)

                # Two callers race with different idempotency keys: strictly ONE wins NEWLY_CLAIMED
                r1, r2 = await asyncio.gather(
                    approvals.approve_and_claim("app_atomic_1", "exec:key_winner"),
                    approvals.approve_and_claim("app_atomic_1", "exec:key_loser"),
                )
                self.assertEqual(sorted([r1.value, r2.value]), ["NEWLY_CLAIMED", "REJECTED"])

                winner_key = "exec:key_winner" if r1 == ClaimStatus.NEWLY_CLAIMED else "exec:key_loser"
                repeat = await approvals.approve_and_claim("app_atomic_1", winner_key)
                self.assertEqual(repeat, ClaimStatus.ALREADY_CLAIMED)

                # Denial after approval is rejected (one-way transition)
                self.assertFalse(await approvals.record_denial("app_atomic_1", "Too late"))
                self.assertTrue(
                    await approvals.verify_authorization(
                        approval_id="app_atomic_1",
                        task_id="task_a",
                        session_id="sess_a",
                        conversation_revision=1,
                        action_name="email_send",
                        parameters_hash=param_hash,
                        idempotency_key=winner_key,
                    )
                )
            finally:
                await db.close()

        asyncio.run(_run())

    def test_tool_executions_survives_process_restart_without_double_email(self) -> None:
        async def _run() -> None:
            db_path = Path(self.temp_dir) / "crash_recovery.db"
            db = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
            db2 = DatabaseManager(f"sqlite+aiosqlite:///{db_path}")
            try:
                await db.init_models()
                ledger = DurableExecutionLedger(db)
                approval_mgr = ApprovalManager()

                send_calls = 0

                def resend_handler(request: httpx.Request) -> httpx.Response:
                    nonlocal send_calls
                    send_calls += 1
                    return httpx.Response(200, json={"id": "re_persist_123"})

                args = {"recipient": "cto@company.com", "subject": "Report", "body": "Body"}
                param_hash = compute_parameters_hash(
                    arguments=args,
                    action_name="email_send",
                    task_id="task_crash_1",
                    session_id="sess_crash",
                    conversation_revision=1,
                    turn_id=1,
                )
                await approval_mgr.persist_pending(
                    PendingAction(
                        task_id="task_crash_1",
                        approval_request=ApprovalRequest(
                            approval_id="app_crash_1",
                            task_id="task_crash_1",
                            session_id="sess_crash",
                            conversation_revision=1,
                            action_name="email_send",
                            parameters_hash=param_hash,
                            summary="Send report",
                            status=ApprovalStatus.PENDING,
                        ),
                        action_name="email_send",
                        action_arguments=args,
                    )
                )
                await approval_mgr.approve_and_claim("app_crash_1", "exec:crash_1")

                ctx = ToolExecutionContext(
                    session_id="sess_crash",
                    task_id="task_crash_1",
                    turn_id=1,
                    conversation_revision=1,
                    tool_name="email_send",
                    approval_id="app_crash_1",
                    approval_hash=param_hash,
                    idempotency_key="exec:crash_1",
                    is_approved_action=True,
                )

                # Process 1 executes email_send once
                reg1 = SonicCoreToolRegistry(
                    artifact_dir=self.temp_dir,
                    offline_mode=False,
                    resend_api_key="re_live",
                    brevo_api_key="",
                    email_from="SonicCore <reports@soniccore.dev>",
                    http_transport=httpx.MockTransport(resend_handler),
                )
                runner1 = ToolRunner(registry=reg1, approval_manager=approval_mgr, durable_ledger=ledger)
                res1 = await runner1.execute("email_send", args, execution_context=ctx)
                self.assertEqual(send_calls, 1)
                self.assertFalse(res1.was_cached)

                # Verify external provider reference was durably stored in tool_executions
                persisted = await ledger.get_execution("exec:crash_1")
                self.assertIsNotNone(persisted)
                self.assertEqual(persisted.status, "SUCCEEDED")
                self.assertEqual(persisted.external_provider, "resend")
                self.assertEqual(persisted.external_provider_reference, "re_persist_123")

                # Process 2 ("restarted" ToolRunner with empty in-memory cache!) tries the same idempotency_key
                ledger2 = DurableExecutionLedger(db2)
                reg2 = SonicCoreToolRegistry(
                    artifact_dir=self.temp_dir,
                    offline_mode=False,
                    resend_api_key="re_live",
                    brevo_api_key="",
                    email_from="SonicCore <reports@soniccore.dev>",
                    http_transport=httpx.MockTransport(resend_handler),
                )
                runner2 = ToolRunner(registry=reg2, approval_manager=approval_mgr, durable_ledger=ledger2)
                res2 = await runner2.execute("email_send", args, execution_context=ctx)

                # Must return cached DB outcome without hitting Resend again!
                self.assertTrue(res2.was_cached)
                self.assertEqual(send_calls, 1)
                self.assertEqual(res2.output["provider_message_id"], "re_persist_123")
            finally:
                await db.close()
                await db2.close()

        asyncio.run(_run())

    def test_stale_crash_recovery_and_timeout_reconciliation(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                ledger = DurableExecutionLedger(db)

                # Acquire persistent execution, then pretend process crashed mid-dispatch
                acq = await ledger.try_acquire_execution(
                    idempotency_key="exec:stale_email",
                    tool_name="email_send",
                    arguments_hash="h_abc",
                    task_id="t_stale",
                    session_id="s_stale",
                    approval_id="app_stale",
                )
                self.assertEqual(acq.outcome, "ACQUIRED")

                recovered = await ledger.recover_stale_in_flight(stale_after_seconds=-1.0)
                self.assertEqual(recovered, ["exec:stale_email"])

                rec = await ledger.get_execution("exec:stale_email")
                self.assertIsNotNone(rec)
                self.assertEqual(rec.status, "OUTCOME_UNKNOWN")

                # Re-acquiring must block automatic retry
                retry_acq = await ledger.try_acquire_execution(
                    idempotency_key="exec:stale_email",
                    tool_name="email_send",
                    arguments_hash="h_abc",
                    task_id="t_stale",
                    session_id="s_stale",
                )
                self.assertEqual(retry_acq.outcome, "OUTCOME_UNKNOWN")

                # Operator / webhook reconciliation confirms provider accepted it
                reconciled = await ledger.reconcile_outcome(
                    "exec:stale_email",
                    resolved_status="SUCCEEDED",
                    external_provider="resend",
                    external_provider_reference="re_confirmed_888",
                    notes="Confirmed via webhook",
                )
                self.assertIsNotNone(reconciled)
                self.assertEqual(reconciled.status, "SUCCEEDED")
                self.assertEqual(reconciled.external_provider_reference, "re_confirmed_888")
            finally:
                await db.close()

        asyncio.run(_run())

    def test_outbox_backoff_retry_and_dead_letter_recovery(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)

                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_dlq",
                        aggregate_type="task",
                        aggregate_id="task_dlq",
                        destination_topic="webhook_sync",
                        event_type="TASK_COMPLETED",
                        payload={"ok": True},
                        idempotency_key="outbox:dlq:1",
                        max_attempts=2,
                    )

                should_fail = True
                received: list[OutboxMessage] = []

                async def _flaky_handler(msg: OutboxMessage) -> None:
                    if should_fail:
                        raise ConnectionError("Downstream webhook unreachable")
                    received.append(msg)

                relay = TransactionalOutbox(
                    db,
                    handlers={"webhook_sync": _flaky_handler},
                    base_backoff_seconds=0.0,
                )

                # Attempt 1 fails -> retried
                s1 = await relay.dispatch_batch()
                self.assertEqual(s1.retried, 1)

                # Attempt 2 fails -> exceeds max_attempts=2 -> DEAD_LETTER
                s2 = await relay.dispatch_batch()
                self.assertEqual(s2.dead_lettered, 1)

                dlq = await relay.list_dead_letters()
                self.assertEqual(len(dlq), 1)

                # Requeue dead letter after downstream recovers
                should_fail = False
                self.assertTrue(await relay.requeue_dead_letter(dlq[0].outbox_id, requeued_by="admin_ops"))
                s3 = await relay.dispatch_batch()
                self.assertEqual(s3.dispatched, 1)
                self.assertEqual(len(received), 1)
                async with db.session() as check_s:
                    row = await check_s.get(OutboxEventORM, dlq[0].outbox_id)
                    self.assertEqual(row.requeued_by, "admin_ops")
                    self.assertGreaterEqual(len(row.failure_history_json), 3)
            finally:
                await db.close()

        asyncio.run(_run())

    def test_outbox_handler_writes_same_db_without_sqlite_deadlock(self) -> None:
        """Handler executes OUTSIDE DB transaction so calling RuntimeRepository never deadlocks SQLite lock."""
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)
                await repo.upsert_session("sess_nodl", user_id="cto_dl")

                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_nodl",
                        aggregate_type="task",
                        aggregate_id="t_nodl",
                        destination_topic="memory_sync",
                        event_type="TASK_SUCCEEDED",
                        payload={"fact": "Company uses AWS EKS"},
                        idempotency_key="outbox:nodl:1",
                    )

                async def _reentrant_handler(msg: OutboxMessage) -> None:
                    # Previously DEADLOCKED when dispatch_batch held db.session() open!
                    await repo.add_memory("cto_dl", msg.payload["fact"], session_id=msg.session_id)

                relay = TransactionalOutbox(db, handlers={"memory_sync": _reentrant_handler})
                stats = await asyncio.wait_for(relay.dispatch_batch(), timeout=2.0)
                self.assertEqual(stats.dispatched, 1)
                self.assertEqual(await repo.get_user_memories("cto_dl"), ["Company uses AWS EKS"])
            finally:
                await db.close()

        asyncio.run(_run())

    def test_outbox_crash_consumes_attempt_lease_recovery_and_poison_pill_dlq(self) -> None:
        """Crashing mid-handler after TX A claim still counts attempt and hits DEAD_LETTER at max_attempts."""
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)
                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_crash_ob",
                        aggregate_type="task",
                        aggregate_id="t_crash_ob",
                        destination_topic="xray_events",
                        event_type="CRASH_TEST",
                        payload={},
                        idempotency_key="outbox:crash:1",
                        max_attempts=2,
                    )

                seen: list[str] = []

                async def _ok_handler(msg: OutboxMessage) -> None:
                    seen.append(msg.outbox_id)

                # Simulate Worker A crashing RIGHT after Claim TX A (status='PROCESSING', attempts=1, expired lease)
                worker_a = TransactionalOutbox(db, worker_id="worker_A", handlers={"xray_events": _ok_handler}, lease_seconds=0.05)
                claimed, _, _ = await worker_a._claim_batch(time.time())
                self.assertEqual(len(claimed), 1)
                self.assertEqual(claimed[0].attempts, 1)

                # Worker B arrives after lease expiry -> reclaims expired lease and delivers attempt #2 -> DISPATCHED
                worker_b = TransactionalOutbox(db, worker_id="worker_B", handlers={"xray_events": _ok_handler}, lease_seconds=5.0)
                stats_b = await worker_b.dispatch_batch(now=time.time() + 1.0)
                self.assertEqual(stats_b.leases_reclaimed, 1)
                self.assertEqual(stats_b.dispatched, 1)
                self.assertEqual(len(seen), 1)

                # Second test: repeated crashes reaching max_attempts=2 dead-letter upon lease expiry
                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_crash_ob",
                        aggregate_type="task",
                        aggregate_id="t_poison",
                        destination_topic="xray_events",
                        event_type="POISON_CRASH",
                        payload={},
                        idempotency_key="outbox:poison:1",
                        max_attempts=2,
                    )
                t0 = time.time()
                c1, _, _ = await worker_a._claim_batch(t0)
                self.assertEqual(c1[0].attempts, 1)
                # Crash #1 expires -> reclaimed & Crash #2 consumes attempt 2/2
                c2, reclaimed_1, _ = await worker_a._claim_batch(t0 + 1.0)
                self.assertEqual(reclaimed_1, 1)
                self.assertEqual(c2[0].attempts, 2)
                # Crash #2 expires -> attempts (2) >= max_attempts (2) -> DEAD_LETTER automatically!
                c3, _, dlq_count = await worker_b._claim_batch(t0 + 2.0)
                self.assertEqual(dlq_count, 1)
                self.assertEqual(len(c3), 0)
                dlqs = await worker_b.list_dead_letters()
                self.assertEqual(len(dlqs), 1)
                self.assertEqual(dlqs[0].idempotency_key, "outbox:poison:1")
            finally:
                await db.close()

        asyncio.run(_run())

    def test_outbox_stale_claim_token_fenced_and_concurrent_workers(self) -> None:
        """Stale worker finishing after lease expiry cannot overwrite Worker B's finalized DISPATCHED state."""
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)
                async with db.session() as db_session:
                    for i in range(4):
                        await repo.emit_outbox_event_in_tx(
                            db_session,
                            session_id="sess_conc",
                            aggregate_type="task",
                            aggregate_id=f"t_{i}",
                            destination_topic="xray_events",
                            event_type="PING",
                            payload={"idx": i},
                            idempotency_key=f"outbox:conc:{i}",
                        )

                delivered_keys: list[str] = []

                async def _rec(msg: OutboxMessage) -> None:
                    delivered_keys.append(msg.idempotency_key)

                w1 = TransactionalOutbox(db, worker_id="w1", handlers={"xray_events": _rec}, lease_seconds=0.05)
                w2 = TransactionalOutbox(db, worker_id="w2", handlers={"xray_events": _rec}, lease_seconds=5.0)

                # Concurrent dispatch across two workers delivers all 4 cleanly
                s1, s2 = await asyncio.gather(w1.dispatch_batch(), w2.dispatch_batch())
                self.assertEqual(s1.dispatched + s2.dispatched, 4)
                self.assertEqual(len(set(delivered_keys)), 4)

                # Stale claim_token fencing test
                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_conc",
                        aggregate_type="task",
                        aggregate_id="t_fence",
                        destination_topic="xray_events",
                        event_type="FENCE",
                        payload={},
                        idempotency_key="outbox:fence:1",
                    )
                t0 = time.time()
                stale_claims, _, _ = await w1._claim_batch(t0)
                self.assertEqual(len(stale_claims), 1)
                # w2 reclaims expired lease and finalizes DISPATCHED
                stats_w2 = await w2.dispatch_batch(now=t0 + 1.0)
                self.assertEqual(stats_w2.dispatched, 1)
                # Delayed w1 finally wakes up and tries to finalize as FAILED with stale claim_token -> FENCED!
                fenced_outcome = await w1._finalize_claim(stale_claims[0], error_text="Delayed w1 error")
                self.assertEqual(fenced_outcome, "STALE_FENCED")
                async with db.session() as check_s:
                    row = await check_s.get(OutboxEventORM, stale_claims[0].message.outbox_id)
                    self.assertEqual(row.status, "DISPATCHED")
            finally:
                await db.close()

        asyncio.run(_run())

    def test_outbox_graceful_aclose_completes_active_batch(self) -> None:
        """aclose() stops new polling and lets an active in-flight delivery finalize cleanly."""
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)
                async with db.session() as db_session:
                    await repo.emit_outbox_event_in_tx(
                        db_session,
                        session_id="sess_grace",
                        aggregate_type="task",
                        aggregate_id="t_grace",
                        destination_topic="xray_events",
                        event_type="GRACE",
                        payload={},
                        idempotency_key="outbox:grace:1",
                    )

                started = asyncio.Event()
                completed = False

                async def _slow_handler(msg: OutboxMessage) -> None:
                    nonlocal completed
                    started.set()
                    await asyncio.sleep(0.08)
                    completed = True

                relay = TransactionalOutbox(
                    db,
                    handlers={"xray_events": _slow_handler},
                    poll_interval_seconds=0.05,
                    shutdown_timeout_seconds=2.0,
                )
                relay.start()
                await started.wait()
                # Initiate shutdown while handler is still mid-flight!
                await relay.aclose()
                self.assertTrue(completed)
                async with db.session() as check_s:
                    row = (await check_s.execute(
                        select(OutboxEventORM).where(OutboxEventORM.idempotency_key == "outbox:grace:1")
                    )).scalar_one()
                    self.assertEqual(row.status, "DISPATCHED")
            finally:
                await db.close()

        asyncio.run(_run())

    def test_artifact_store_hydrate_enforces_containment_and_existence(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                repo = RuntimeRepository(db)
                await repo.upsert_session("sess_a", user_id="u1")
                await repo.upsert_session("sess_b", user_id="u1")

                art_root = Path(self.temp_dir) / "artifacts"
                store1 = ArtifactStore(base_dir=art_root)
                art_id, art_path = store1.allocate_artifact_path("report.docx", required_ext=".docx")
                art_path.write_bytes(b"valid-docx-content")
                rec1 = store1.register_artifact(
                    art_id,
                    art_path,
                    art_path.name,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
                await repo.save_artifact(rec1, session_id="sess_a", task_id="task_a", emit_outbox=False)

                missing_id, missing_path = store1.allocate_artifact_path("ghost.docx", required_ext=".docx")
                missing_path.write_bytes(b"temporary")
                rec_missing = store1.register_artifact(
                    missing_id,
                    missing_path,
                    missing_path.name,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
                await repo.save_artifact(rec_missing, session_id="sess_b", task_id="task_b", emit_outbox=False)
                missing_path.unlink()

                sess_a_rows = await repo.list_artifacts(session_id="sess_a")
                all_rows = await repo.list_artifacts()
                self.assertEqual([r.artifact_id for r in sess_a_rows], [art_id])
                self.assertEqual(len(all_rows), 2)

                # Fresh ArtifactStore simulating server restart
                store2 = ArtifactStore(base_dir=art_root)
                self.assertTrue(
                    store2.hydrate_artifact(
                        ArtifactRecord(
                            artifact_id=sess_a_rows[0].artifact_id,
                            filename=sess_a_rows[0].filename,
                            file_path=Path(sess_a_rows[0].storage_path),
                            mime_type=sess_a_rows[0].mime_type,
                            file_size_bytes=sess_a_rows[0].file_size_bytes,
                            created_at=sess_a_rows[0].created_at,
                        )
                    )
                )
                self.assertEqual(store2.resolve_attachment(art_id).file_path, art_path.resolve())

                # Missing disk file is ignored cleanly
                self.assertFalse(store2.hydrate_artifact(rec_missing))

                # Path outside art_root is rejected with ArtifactSecurityError
                outside_file = Path(self.temp_dir) / "escape_probe.txt"
                outside_file.write_text("secret", encoding="utf-8")
                with self.assertRaises(ArtifactSecurityError):
                    store2.hydrate_artifact(
                        ArtifactRecord(
                            artifact_id="art_evil",
                            filename="escape_probe.txt",
                            file_path=outside_file,
                            mime_type="text/plain",
                            file_size_bytes=6,
                        )
                    )
            finally:
                await db.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
