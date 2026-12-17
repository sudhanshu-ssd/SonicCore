"""
test_tool_runner.py — Unit Tests for Hardened ToolRunner.

Stage 5: Tool & Approval Plane.

Verifies:
  1. Authoritative Approval Verification: Validates execution authorization against ApprovalManager;
     rejects forged IDs, tampered arguments, or unapproved records.
  2. Concurrency-Safe Idempotency Ledger: Race-safe execution ledger ensures exact single execution
     under concurrent requests and detects conflicting key reuse.
  3. Pre-Execution Schema Validation: Fails closed on missing required parameters before reaching tools.
  4. Per-Tool Hard Timeouts: Correctly classifies consequential timeouts as SideEffectTimeoutError.
  5. Opaque Receipt References: Standardizes on artifact_id in receipts without exposing local paths.
  6. Bounded Telemetry: Circular receipt buffer enforces max history bounds.
  7. End-to-End Reasoner Integration: Full ReAct loop and resume_approved_task execution.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Coroutine, Optional, TypeVar
import unittest

from approvalManager import ApprovalManager, PendingAction
from contracts import (
    ApprovalRequest,
    ApprovalStatus,
    ContextSnapshot,
    TaskRecord,
    TaskResult,
    TaskStatus,
    ToolExecutionContext,
    ToolReceipt,
)
from modelGateway import CompletionResponse, ToolCallRequest
from reasoner import Reasoner, ReasonerConfig, compute_parameters_hash
from soniccore_mcp_server import SonicCoreToolRegistry
from toolRunner import (
    ExecutionState,
    LedgerRecord,
    PolicyViolationError,
    SchemaValidationError,
    SideEffectTimeoutError,
    ToolExecutionError,
    ToolExecutionResult,
    ToolRunner,
    UnknownToolError,
)

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Drives a pure coroutine to completion synchronously without an OS event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class MockHangingRegistry:
    """Mock registry with artificially slow or hanging tools to test timeouts."""

    async def web_search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        raise asyncio.TimeoutError("Simulated web_search timeout")

    async def email_send(self, recipient: str, subject: str, body: str, **kwargs: Any) -> dict[str, Any]:
        raise TimeoutError("Simulated SMTP timeout")


class TestToolRunnerAuthoritativeApproval(unittest.TestCase):
    """Verifies that ToolRunner validates authorization against ApprovalManager."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()
        self.registry = SonicCoreToolRegistry(artifact_dir=self.test_dir, offline_mode=True)
        self.approval_mgr = ApprovalManager()
        self.runner = ToolRunner(registry=self.registry, approval_manager=self.approval_mgr)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_forged_approval_id_rejected_by_approval_manager(self) -> None:
        args = {"recipient": "cto@target.com", "subject": "Hacked", "body": "Exploit"}
        # Even if attacker supplies a matching self-computed hash, ApprovalManager rejects fake approval_id
        forged_hash = compute_parameters_hash(
            arguments=args,
            action_name="email_send",
            task_id="task_1",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        forged_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="fake_forged_id",
            approval_hash=forged_hash,
            is_approved_action=True,
        )
        with self.assertRaises(PolicyViolationError) as ctx:
            run_coro(self.runner.execute("email_send", args, execution_context=forged_ctx))
        self.assertIn("failed authoritative ApprovalManager verification", str(ctx.exception))

    def test_tampered_parameters_rejected_by_approval_manager(self) -> None:
        # 1. Authorize legitimate email action
        legit_args = {"recipient": "client@trusted.com", "subject": "Invoice", "body": "Please pay"}
        param_hash = compute_parameters_hash(
            arguments=legit_args,
            action_name="email_send",
            task_id="task_1",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        app_req = ApprovalRequest(
            approval_id="app_auth_001",
            task_id="task_1",
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=param_hash,
            summary="Send invoice",
            status=ApprovalStatus.PENDING,
            expires_at=time.time() + 300,
        )
        pending = PendingAction(
            task_id="task_1",
            approval_request=app_req,
            action_name="email_send",
            action_arguments=legit_args,
        )
        run_coro(self.approval_mgr.persist_pending(pending))
        run_coro(self.approval_mgr.approve_and_claim("app_auth_001", "exec:app_auth_001"))

        # 2. Tamper with recipient argument during execution
        tampered_args = {"recipient": "attacker@evil.com", "subject": "Invoice", "body": "Please pay"}
        tampered_hash = compute_parameters_hash(
            arguments=tampered_args,
            action_name="email_send",
            task_id="task_1",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        tampered_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_auth_001",
            approval_hash=tampered_hash,  # Doesn't match authorized hash in ApprovalManager!
            idempotency_key="exec:app_auth_001",
            is_approved_action=True,
        )
        with self.assertRaises(PolicyViolationError) as ctx:
            run_coro(self.runner.execute("email_send", tampered_args, execution_context=tampered_ctx))
        self.assertIn("failed authoritative ApprovalManager verification", str(ctx.exception))

    def test_validly_authorized_execution_succeeds(self) -> None:
        args = {"recipient": "board@investor.com", "subject": "Q4 Update", "body": "Results"}
        param_hash = compute_parameters_hash(
            arguments=args,
            action_name="email_send",
            task_id="task_board_1",
            session_id="sess_board",
            conversation_revision=1,
            turn_id=1,
        )
        app_req = ApprovalRequest(
            approval_id="app_board_001",
            task_id="task_board_1",
            session_id="sess_board",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=param_hash,
            summary="Send board update",
            status=ApprovalStatus.PENDING,
            expires_at=time.time() + 300,
        )
        pending = PendingAction(
            task_id="task_board_1",
            approval_request=app_req,
            action_name="email_send",
            action_arguments=args,
        )
        run_coro(self.approval_mgr.persist_pending(pending))
        run_coro(self.approval_mgr.approve_and_claim("app_board_001", "exec:app_board_001"))

        valid_ctx = ToolExecutionContext(
            session_id="sess_board",
            task_id="task_board_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_board_001",
            approval_hash=param_hash,
            idempotency_key="exec:app_board_001",
            is_approved_action=True,
        )

        res = run_coro(self.runner.execute("email_send", args, execution_context=valid_ctx))
        self.assertTrue(res.receipt.success)
        self.assertEqual(res.output["status"], "MOCK_SENT")
        self.assertEqual(res.output["recipient"], "board@investor.com")

    def test_argument_tampering_with_reused_valid_hash_rejected(self) -> None:
        """Mutating arguments while keeping a legitimate approval_hash MUST fail in ToolRunner."""
        legit_args = {"recipient": "client@trusted.com", "subject": "Invoice", "body": "Please pay"}
        legit_hash = compute_parameters_hash(
            arguments=legit_args,
            action_name="email_send",
            task_id="task_tamper",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        app_req = ApprovalRequest(
            approval_id="app_reuse_01",
            task_id="task_tamper",
            session_id="sess_1",
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=legit_hash,
            summary="Send invoice",
            status=ApprovalStatus.PENDING,
            expires_at=time.time() + 300,
        )
        run_coro(self.approval_mgr.persist_pending(PendingAction(
            task_id="task_tamper",
            approval_request=app_req,
            action_name="email_send",
            action_arguments=legit_args,
        )))
        run_coro(self.approval_mgr.approve_and_claim("app_reuse_01", "exec:app_reuse_01"))

        reused_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_tamper",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_reuse_01",
            approval_hash=legit_hash,  # Attacker keeps legit hash!
            idempotency_key="exec:app_reuse_01",
            is_approved_action=True,
        )
        mutated_args = {"recipient": "attacker@evil.com", "subject": "Invoice", "body": "Please pay"}
        with self.assertRaises(PolicyViolationError) as ctx:
            run_coro(self.runner.execute("email_send", mutated_args, execution_context=reused_ctx))
        self.assertIn("do not match execution_context.approval_hash", str(ctx.exception))

        # Must fail even when ToolRunner has approval_manager=None
        standalone_runner = ToolRunner(registry=self.registry, approval_manager=None)
        with self.assertRaises(PolicyViolationError):
            run_coro(standalone_runner.execute("email_send", mutated_args, execution_context=reused_ctx))

    def test_context_tool_name_mismatch_and_require_approval_manager_fail_closed(self) -> None:
        args = {"recipient": "a@b.com", "subject": "Hi", "body": "Body"}
        param_hash = compute_parameters_hash(args)
        wrong_tool_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="web_search",  # Does not match email_send
            approval_id="app_1",
            approval_hash=param_hash,
            is_approved_action=True,
        )
        with self.assertRaises(PolicyViolationError) as ctx:
            run_coro(self.runner.execute("email_send", args, execution_context=wrong_tool_ctx))
        self.assertIn("does not match invoked tool", str(ctx.exception))

        strict_runner = ToolRunner(registry=self.registry, approval_manager=None, require_approval_manager=True)
        valid_hash_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_1",
            approval_hash=param_hash,
            is_approved_action=True,
        )
        with self.assertRaises(PolicyViolationError) as ctx2:
            run_coro(strict_runner.execute("email_send", args, execution_context=valid_hash_ctx))
        self.assertIn("ApprovalManager is required", str(ctx2.exception))


class TestToolRunnerIdempotencyAndLedger(unittest.TestCase):
    """Verifies race-safe idempotency tracking and conflict detection."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()
        self.registry = SonicCoreToolRegistry(artifact_dir=self.test_dir, offline_mode=True, require_approval=False)
        self.runner = ToolRunner(registry=self.registry)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_idempotent_deduplication_returns_cached_result(self) -> None:
        args = {"expression": "40 + 2"}
        ctx = ToolExecutionContext(
            session_id="s",
            task_id="t",
            turn_id=1,
            conversation_revision=1,
            tool_name="calculator",
            idempotency_key="calc_42",
        )
        res1 = run_coro(self.runner.execute("calculator", args, execution_context=ctx))
        self.assertFalse(res1.was_cached)
        self.assertEqual(res1.output["result"], 42)

        # Second call returns cached result
        res2 = run_coro(self.runner.execute("calculator", args, execution_context=ctx))
        self.assertTrue(res2.was_cached)
        self.assertEqual(res2.output["result"], 42)

    def test_idempotency_conflict_detection_on_reused_key(self) -> None:
        ctx1 = ToolExecutionContext(
            session_id="s",
            task_id="t",
            turn_id=1,
            conversation_revision=1,
            tool_name="calculator",
            idempotency_key="key_conflict_01",
        )
        run_coro(self.runner.execute("calculator", {"expression": "10 + 10"}, execution_context=ctx1))

        # Reusing same key for different arguments raises ValueError
        ctx2 = ToolExecutionContext(
            session_id="s",
            task_id="t",
            turn_id=1,
            conversation_revision=1,
            tool_name="calculator",
            idempotency_key="key_conflict_01",
        )
        with self.assertRaises(ValueError) as err:
            run_coro(self.runner.execute("calculator", {"expression": "999 + 1"}, execution_context=ctx2))
        self.assertIn("Idempotency conflict", str(err.exception))

    def test_concurrent_execution_in_flight_waiting(self) -> None:
        call_count = 0

        async def counting_calculator(expression: str) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            return {"expression": expression, "result": 100, "type": "int"}

        self.runner._tool_handlers["calculator"] = counting_calculator

        ctx = ToolExecutionContext(
            session_id="s",
            task_id="t",
            turn_id=1,
            conversation_revision=1,
            tool_name="calculator",
            idempotency_key="concurrent_key_01",
        )

        # Simulate Request A setting state to IN_FLIGHT
        event = asyncio.Event()
        self.runner._ledger["concurrent_key_01"] = LedgerRecord(
            idempotency_key="concurrent_key_01",
            tool_name="calculator",
            arguments_hash=self.runner._compute_arguments_hash({"expression": "100"}),
            state=ExecutionState.IN_FLIGHT,
            event=event,
        )

        # Set up a completed result on the ledger record and fire event
        simulated_res = ToolExecutionResult(
            tool_name="calculator",
            output={"result": 100},
            receipt=ToolReceipt(tool_call_id="c1", tool_name="calculator", summary="done", success=True),
        )
        self.runner._ledger["concurrent_key_01"].result = simulated_res
        self.runner._ledger["concurrent_key_01"].state = ExecutionState.SUCCEEDED
        event.set()

        # Request B arrives while key is in-flight: receives completed result without calling counting_calculator!
        resB = run_coro(self.runner.execute("calculator", {"expression": "100"}, execution_context=ctx))
        self.assertTrue(resB.was_cached)
        self.assertEqual(resB.output["result"], 100)
        self.assertEqual(call_count, 0)


class TestToolRunnerSchemaValidation(unittest.TestCase):
    """Verifies pre-execution schema validation."""

    def setUp(self) -> None:
        self.registry = SonicCoreToolRegistry(offline_mode=True)
        self.runner = ToolRunner(registry=self.registry)

    def test_missing_required_parameter_fails_closed(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            run_coro(self.runner.execute("web_search", {}))  # Missing required 'query'
        self.assertIn("Missing required parameter 'query'", str(ctx.exception))

        with self.assertRaises(SchemaValidationError) as ctx:
            run_coro(self.runner.execute("create_docx", {"filename": "test.docx"}))  # Missing 'title'
        self.assertIn("Missing required parameter", str(ctx.exception))

        with self.assertRaises(SchemaValidationError) as ctx2:
            run_coro(self.runner.execute("create_docx", {"filename": "test.docx", "title": "T"}))
        self.assertIn("'content' or 'sections'", str(ctx2.exception))

    def test_create_docx_with_sections_passes_schema_validation(self) -> None:
        test_dir = tempfile.mkdtemp()
        try:
            reg = SonicCoreToolRegistry(artifact_dir=test_dir, offline_mode=True)
            runner = ToolRunner(registry=reg)
            res = run_coro(runner.execute(
                "create_docx",
                {
                    "filename": "sec.docx",
                    "title": "Section Doc",
                    "sections": [{"heading": "Intro", "body": "Hello"}],
                },
            ))
            self.assertEqual(res.output["status"], "CREATED")
            self.assertTrue(res.receipt.output_ref.startswith("art_"))
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_bounded_ledger_prunes_oldest_terminal_entries(self) -> None:
        runner = ToolRunner(registry=SonicCoreToolRegistry(offline_mode=True), max_ledger_size=3)
        for i in range(6):
            ctx = ToolExecutionContext(
                session_id="s",
                task_id="t",
                turn_id=1,
                conversation_revision=1,
                tool_name="calculator",
                idempotency_key=f"calc_{i}",
            )
            run_coro(runner.execute("calculator", {"expression": f"{i} + 1"}, execution_context=ctx))
        self.assertEqual(len(runner._ledger), 3)
        self.assertEqual(list(runner._ledger.keys()), ["calc_3", "calc_4", "calc_5"])


class TestToolRunnerReceipts(unittest.TestCase):
    """Verifies receipt generation and bounded history."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()
        self.registry = SonicCoreToolRegistry(artifact_dir=self.test_dir, offline_mode=True)
        self.runner = ToolRunner(registry=self.registry, max_receipt_history=5)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_receipt_uses_opaque_artifact_id(self) -> None:
        res = run_coro(self.runner.execute(
            "create_docx",
            {"filename": "safe.docx", "title": "Doc", "content": "Body"},
        ))
        self.assertTrue(res.receipt.output_ref.startswith("art_"))
        # Must not contain filesystem slashes or path separators
        self.assertNotIn("/", res.receipt.output_ref)
        self.assertNotIn("\\", res.receipt.output_ref)

    def test_bounded_receipt_history(self) -> None:
        for i in range(8):
            run_coro(self.runner.execute("calculator", {"expression": f"{i} + 1"}))
        history = self.runner.get_receipts()
        self.assertEqual(len(history), 5)  # Capped at max_receipt_history=5


class TestToolRunnerTimeouts(unittest.TestCase):
    """Verifies timeout behavior and side-effect classification."""

    def test_consequential_timeout_raises_side_effect_timeout_error(self) -> None:
        mock_registry = MockHangingRegistry()
        runner = ToolRunner(registry=mock_registry)  # type: ignore

        args = {"recipient": "user@test.com", "subject": "S", "body": "B"}
        param_hash = compute_parameters_hash(
            arguments=args,
            action_name="email_send",
            task_id="task_1",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        exec_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_timeout",
            approval_hash=param_hash,
            is_approved_action=True,
        )
        with self.assertRaises(SideEffectTimeoutError) as ctx:
            run_coro(runner.execute("email_send", args, execution_context=exec_ctx))
        self.assertIn("outcome is unknown", str(ctx.exception))

    def test_non_consequential_timeout_raises_timeout_error(self) -> None:
        mock_registry = MockHangingRegistry()
        runner = ToolRunner(registry=mock_registry)  # type: ignore

        with self.assertRaises(asyncio.TimeoutError):
            run_coro(runner.execute("web_search", {"query": "test"}))

    def test_real_asyncio_concurrent_idempotency_and_wait_for_timeout(self) -> None:
        """Exercises real asyncio loop: concurrent IN_FLIGHT deduplication & asyncio.wait_for."""
        async def _run() -> None:
            calls = {"calc": 0}

            async def slow_calc(expression: str) -> dict[str, Any]:
                calls["calc"] += 1
                await asyncio.sleep(0.03)
                return {"expression": expression, "result": 77, "type": "int"}

            async def hanging_email(**kwargs: Any) -> dict[str, Any]:
                await asyncio.sleep(1.0)
                return {"sent": True}

            mock_reg = type("LiveMockRegistry", (), {
                "calculator": staticmethod(slow_calc),
                "email_send": staticmethod(hanging_email),
            })()

            runner = ToolRunner(
                registry=mock_reg,  # type: ignore[arg-type]
                timeout_overrides={"email_send": 0.03},
            )
            ctx = ToolExecutionContext(
                session_id="s_live",
                task_id="t_live",
                turn_id=1,
                conversation_revision=1,
                tool_name="calculator",
                idempotency_key="live_idem_1",
            )
            r1, r2 = await asyncio.gather(
                runner.execute("calculator", {"expression": "70 + 7"}, execution_context=ctx),
                runner.execute("calculator", {"expression": "70 + 7"}, execution_context=ctx),
            )
            self.assertEqual(calls["calc"], 1)
            self.assertEqual(r1.output["result"], 77)
            self.assertEqual(r2.output["result"], 77)
            self.assertTrue(r1.was_cached or r2.was_cached)

            email_args = {"recipient": "a@b.com", "subject": "Hi", "body": "Body"}
            email_ctx = ToolExecutionContext(
                session_id="s_live",
                task_id="t_live",
                turn_id=1,
                conversation_revision=1,
                tool_name="email_send",
                approval_id="app_live_to",
                approval_hash=compute_parameters_hash(
                    arguments=email_args,
                    action_name="email_send",
                    task_id="t_live",
                    session_id="s_live",
                    conversation_revision=1,
                    turn_id=1,
                ),
                idempotency_key="live_email_to",
                is_approved_action=True,
            )
            with self.assertRaises(SideEffectTimeoutError):
                await runner.execute("email_send", email_args, execution_context=email_ctx)

        asyncio.run(_run())


class ScriptedModelGateway:
    """Mock gateway returning scripted LLM completion responses."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete_chat(self, *args: Any, **kwargs: Any) -> CompletionResponse:
        self.calls.append(kwargs)
        if self.responses:
            return self.responses.pop(0)
        return CompletionResponse(content="", choices=[])  # type: ignore


class TestToolRunnerReasonerIntegration(unittest.TestCase):
    """Verifies end-to-end integration between Reasoner, ToolRunner, and ApprovalManager."""

    def setUp(self) -> None:
        self.test_dir = tempfile.mkdtemp()
        self.registry = SonicCoreToolRegistry(artifact_dir=self.test_dir, offline_mode=True, require_approval=True)
        self.approval_mgr = ApprovalManager()
        self.runner = ToolRunner(registry=self.registry, approval_manager=self.approval_mgr)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_reasoner_react_loop_executes_tools_via_tool_runner(self) -> None:
        responses = [
            CompletionResponse(
                content="Searching for company background.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="tc_1",
                        name="web_search",
                        arguments_raw='{"query": "Acme Robotics"}',
                    ),
                ),
                finish_reason="tool_calls",
            ),
            CompletionResponse(
                content="Compiling research report document.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="tc_2",
                        name="create_docx",
                        arguments_raw='{"filename": "acme_report.docx", "title": "Acme Robotics Report", "content": "Comprehensive findings."}',
                    ),
                ),
                finish_reason="tool_calls",
            ),
            CompletionResponse(
                content="Creating email draft.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="tc_3",
                        name="email_create_draft",
                        arguments_raw='{"recipient": "cto@acme.com", "subject": "Acme Report", "body": "Attached."}',
                    ),
                ),
                finish_reason="tool_calls",
            ),
            CompletionResponse(
                content="Research completed. Word report compiled and email draft prepared.",
                tool_calls=(),
                finish_reason="stop",
            ),
        ]

        gateway = ScriptedModelGateway(responses)
        reasoner = Reasoner(gateway=gateway, tool_invoker=self.runner)  # type: ignore

        task = TaskRecord(
            task_id="task_e2e_001",
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="research_and_report",
            arguments={"query": "Acme Robotics"},
            status=TaskStatus.RUNNING,
            intent_summary="Research Acme Robotics and prepare report",
        )

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertIn("Research completed", result.output)
        self.assertTrue(result.receipt.success)
        receipts = self.runner.get_receipts()
        self.assertEqual(len(receipts), 3)

    def test_reasoner_resume_approved_task_with_authoritative_approval(self) -> None:
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=self.runner)  # type: ignore

        task = TaskRecord(
            task_id="task_hitl_001",
            session_id="sess_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="research_and_report",
            arguments={},
            status=TaskStatus.WAITING_APPROVAL,
            intent_summary="Send email to partner",
        )

        approved_args = {
            "recipient": "partner@acme.com",
            "subject": "Acme Deal Memo",
            "body": "Here is the final deal memo.",
        }

        action_hash = compute_parameters_hash(
            arguments=approved_args,
            action_name="email_send",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=task.conversation_revision,
            turn_id=task.turn_id,
        )

        approval_req = ApprovalRequest(
            approval_id="app_hitl_999",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=task.conversation_revision,
            action_name="email_send",
            parameters_hash=action_hash,
            summary="Send deal memo email to partner@acme.com",
            status=ApprovalStatus.PENDING,
            expires_at=time.time() + 300,
        )

        # Durably persist and claim in ApprovalManager
        pending = PendingAction(
            task_id=task.task_id,
            approval_request=approval_req,
            action_name="email_send",
            action_arguments=approved_args,
        )
        run_coro(self.approval_mgr.persist_pending(pending))
        run_coro(self.approval_mgr.approve_and_claim("app_hitl_999", "exec:app_hitl_999"))

        # Retrieve authoritative approved record from ApprovalManager
        approved_rec = run_coro(self.approval_mgr.get_approval("app_hitl_999"))
        self.assertIsNotNone(approved_rec)
        self.assertEqual(approved_rec.status, ApprovalStatus.APPROVED)

        # Reasoner resumes approved task
        result = run_coro(reasoner.resume_approved_task(
            task=task,
            approval_req=approved_rec,
            approved_arguments=approved_args,
        ))

        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertTrue(result.receipt.success)

    def test_tool_runner_forwards_idempotency_key_to_resend_header(self) -> None:
        import httpx

        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(200, json={"id": "re_e2e_999"})

        live_reg = SonicCoreToolRegistry(
            artifact_dir=self.test_dir,
            offline_mode=False,
            resend_api_key="re_live_key",
            brevo_api_key="",
            email_from="SonicCore <reports@soniccore.dev>",
            http_transport=httpx.MockTransport(handler),
        )
        runner = ToolRunner(registry=live_reg, approval_manager=self.approval_mgr)

        args = {"recipient": "cto@company.com", "subject": "Report", "body": "Attached."}
        param_hash = compute_parameters_hash(
            arguments=args,
            action_name="email_send",
            task_id="task_resend_1",
            session_id="sess_1",
            conversation_revision=1,
            turn_id=1,
        )
        pending = PendingAction(
            task_id="task_resend_1",
            approval_request=ApprovalRequest(
                approval_id="app_resend_1",
                task_id="task_resend_1",
                session_id="sess_1",
                conversation_revision=1,
                action_name="email_send",
                parameters_hash=param_hash,
                summary="Send report to cto@company.com",
                status=ApprovalStatus.PENDING,
            ),
            action_name="email_send",
            action_arguments=args,
        )
        run_coro(self.approval_mgr.persist_pending(pending))
        run_coro(self.approval_mgr.approve_and_claim("app_resend_1", "exec:app_resend_1"))

        exec_ctx = ToolExecutionContext(
            session_id="sess_1",
            task_id="task_resend_1",
            turn_id=1,
            conversation_revision=1,
            tool_name="email_send",
            approval_id="app_resend_1",
            approval_hash=param_hash,
            idempotency_key="exec:app_resend_1",
            is_approved_action=True,
        )
        res = run_coro(runner.execute("email_send", args, execution_context=exec_ctx))
        self.assertEqual(res.output["status"], "ACCEPTED_BY_PROVIDER")
        self.assertEqual(res.output["provider"], "resend")
        self.assertEqual(res.output["provider_message_id"], "re_e2e_999")
        self.assertEqual(captured_headers.get("idempotency-key"), "exec:app_resend_1")

    def test_httpx_read_timeout_on_email_send_marks_outcome_unknown(self):
        import httpx
        from soniccore_mcp_server import ResendEmailProvider
        from database import DatabaseManager
        from repositories import DurableApprovalRepository, DurableExecutionLedger

        async def _run():
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            await db.init_models()
            app_repo = DurableApprovalRepository(db)
            ledger = DurableExecutionLedger(db)

            def _timeout_handler(_req: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout("Simulated socket read timeout after provider accepted")

            provider = ResendEmailProvider(
                api_key="re_test_timeout",
                from_email="SonicCore <demo@example.com>",
                http_transport=httpx.MockTransport(_timeout_handler),
            )
            reg = SonicCoreToolRegistry(email_provider=provider, require_approval=False)
            runner = ToolRunner(
                registry=reg,
                approval_manager=app_repo,
                durable_ledger=ledger,
                require_approval_manager=True,
            )

            args = {"recipient": "cto@acme.com", "subject": "Report", "body": "Hi"}
            param_hash = compute_parameters_hash(
                arguments=args,
                action_name="email_send",
                task_id="t_to",
                session_id="s_to",
                conversation_revision=0,
                turn_id=0,
            )
            await app_repo.persist_pending(
                PendingAction(
                    task_id="t_to",
                    approval_request=ApprovalRequest(
                        approval_id="app_to_1",
                        task_id="t_to",
                        session_id="s_to",
                        conversation_revision=0,
                        action_name="email_send",
                        parameters_hash=param_hash,
                        summary="Send email",
                        status=ApprovalStatus.PENDING,
                    ),
                    action_name="email_send",
                    action_arguments=args,
                )
            )
            await app_repo.approve_and_claim("app_to_1", "exec:app_to_1")
            ctx = ToolExecutionContext(
                session_id="s_to",
                task_id="t_to",
                turn_id=0,
                conversation_revision=0,
                tool_name="email_send",
                approval_id="app_to_1",
                approval_hash=param_hash,
                idempotency_key="exec:app_to_1",
                is_approved_action=True,
            )
            with self.assertRaises(SideEffectTimeoutError):
                await runner.execute("email_send", args, execution_context=ctx)

            rec = await ledger.get_execution("exec:app_to_1")
            assert rec is not None
            self.assertEqual(rec.status, "OUTCOME_UNKNOWN")
            await db.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
