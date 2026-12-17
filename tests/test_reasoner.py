"""
test_reasoner.py — Comprehensive offline unit tests for Reasoner.

Tests run offline without Groq API keys or network access.
Uses a lightweight coroutine driver for ultra-fast, deterministic test execution.
"""

from __future__ import annotations

import hashlib
import json
import time
import unittest
from typing import Any, Coroutine, TypeVar

from contracts import (
    ApprovalRequest,
    ApprovalStatus,
    ContextSnapshot,
    MessageRecord,
    TaskRecord,
    TaskResult,
    TaskStatus,
)
from modelGateway import CompletionResponse, ToolCallRequest
from reasoner import Reasoner, ReasonerConfig, compute_parameters_hash

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Drives a pure mock coroutine to completion without needing an OS event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


# ============================================================================
# MOCK GATEWAY & TOOL INVOKER
# ============================================================================

class ScriptedModelGateway:
    """Returns scripted CompletionResponses in sequence on complete_chat()."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = list(responses)
        self.call_history: list[dict[str, Any]] = []

    async def complete_chat(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        temperature: float | None = None,
        parallel_tool_calls: bool | None = None,
        json_mode: bool = False,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.call_history.append({
            "messages": messages,
            "tools": tools,
            "parallel_tool_calls": parallel_tool_calls,
        })
        if not self._responses:
            raise RuntimeError("ScriptedModelGateway ran out of scripted responses")
        return self._responses.pop(0)


class MockToolInvoker:
    """Records tool calls and returns pre-configured outputs."""

    def __init__(self, return_map: dict[str, Any] | None = None) -> None:
        self.invocations: list[tuple[str, dict[str, Any]]] = []
        self.return_map = return_map or {}

    async def __call__(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.invocations.append((tool_name, arguments))
        if tool_name in self.return_map:
            val = self.return_map[tool_name]
            if isinstance(val, Exception):
                raise val
            return val
        return {"status": "ok"}


def make_task(
    tool_name: str = "research_and_report",
    arguments: dict[str, Any] | None = None,
    revision: int = 1,
) -> TaskRecord:
    return TaskRecord(
        task_id="task_001",
        session_id="session_xyz",
        turn_id=1,
        conversation_revision=revision,
        tool_name=tool_name,
        arguments=arguments or {"company": "Acme Robotics", "recipient_email": "cto@acme.com"},
        status=TaskStatus.RUNNING,
        intent_summary="Research Acme Robotics and compile a report",
    )


# ============================================================================
# TESTS
# ============================================================================

class TestReasoner(unittest.TestCase):

    def test_parameter_hash_is_deterministic(self):
        args1 = {"recipient": "cto@acme.com", "subject": "Report", "attachment_ref": "doc.docx"}
        args2 = {"subject": "Report", "attachment_ref": "doc.docx", "recipient": "cto@acme.com"}
        # Different key insertion order must produce identical canonical SHA-256 hash
        hash1 = compute_parameters_hash(args1)
        hash2 = compute_parameters_hash(args2)
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 64)

    def test_multi_step_workflow_succeeds(self):
        # 3-step sequence:
        # Step 1: Model calls web_search
        # Step 2: Model calls create_docx
        # Step 3: Model outputs final synthesis text (no tool calls)
        responses = [
            CompletionResponse(
                content="I will first search for Acme Robotics.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_search_1",
                        name="web_search",
                        arguments_raw='{"query": "Acme Robotics"}',
                    ),
                ),
            ),
            CompletionResponse(
                content="Now I will generate the research report.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_docx_1",
                        name="create_docx",
                        arguments_raw='{"title": "Acme Report", "content": "Findings...", "filename": "acme.docx"}',
                    ),
                ),
            ),
            CompletionResponse(
                content="Successfully researched Acme Robotics and generated Word report at acme.docx.",
                tool_calls=(),
            ),
        ]

        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker(
            return_map={
                "web_search": {"summary": "Acme Robotics designs commercial robots."},
                "create_docx": {"file_path": "/artifacts/acme.docx"},
            }
        )

        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task()

        result = run_coro(reasoner.execute_task(task))

        # Assertions
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertEqual(result.task_id, "task_001")
        self.assertEqual(result.conversation_revision, 1)
        self.assertEqual(result.intent_summary, "Research Acme Robotics and compile a report")
        self.assertIn("Successfully researched Acme Robotics", str(result.output))
        self.assertEqual(result.receipt.output_ref, "/artifacts/acme.docx")
        self.assertTrue(result.receipt.success)
        self.assertIsNone(result.approval_request)

        # Verify tool invoker was called in order
        self.assertEqual(len(invoker.invocations), 2)
        self.assertEqual(invoker.invocations[0][0], "web_search")
        self.assertEqual(invoker.invocations[0][1], {"query": "Acme Robotics"})
        self.assertEqual(invoker.invocations[1][0], "create_docx")

        # Verify parallel_tool_calls was False
        self.assertFalse(gateway.call_history[0]["parallel_tool_calls"])

    def test_hitl_tool_pauses_execution_and_creates_approval_request(self):
        # Model attempts to call email_send (consequential action)
        args_json = '{"recipient": "cto@acme.com", "subject": "Acme Report", "body": "Attached is the report.", "attachment_ref": "/artifacts/acme.docx"}'
        responses = [
            CompletionResponse(
                content="I've prepared the report. Now sending email.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_email_1",
                        name="email_send",
                        arguments_raw=args_json,
                    ),
                ),
            ),
        ]

        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()

        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task()

        result = run_coro(reasoner.execute_task(task))

        # Execution MUST pause before invoking tool
        self.assertEqual(result.status, TaskStatus.WAITING_APPROVAL)
        self.assertEqual(len(invoker.invocations), 0, "Consequential tool must NOT be executed without prior approval!")
        self.assertFalse(result.receipt.success, "Receipt for paused action must not claim success yet")
        self.assertIsNotNone(result.approval_request)

        approval = result.approval_request
        assert approval is not None
        self.assertEqual(approval.task_id, "task_001")
        self.assertEqual(approval.action_name, "email_send")
        self.assertEqual(approval.status, ApprovalStatus.PENDING)
        self.assertIn("cto@acme.com", approval.summary)

        # Cryptographic parameter hash binding (full envelope)
        parsed_args = json.loads(args_json)
        expected_hash = compute_parameters_hash(
            arguments=parsed_args,
            action_name="email_send",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=task.conversation_revision,
            turn_id=task.turn_id,
        )
        self.assertEqual(approval.parameters_hash, expected_hash)

    def test_resume_approved_task_succeeds(self):
        # Human approved the email_send action
        invoker = MockToolInvoker(return_map={"email_send": {"sent": True, "message_id": "msg_999"}})
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        approved_args = {
            "recipient": "cto@acme.com",
            "subject": "Acme Report",
            "body": "Here is the report.",
            "attachment_ref": "/artifacts/acme.docx",
        }
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(approved_args),
            summary="Send email to cto@acme.com",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() + 300,
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, approved_args))

        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertTrue(result.receipt.success)
        self.assertEqual(len(invoker.invocations), 1)
        self.assertEqual(invoker.invocations[0][0], "email_send")
        self.assertEqual(invoker.invocations[0][1], approved_args)

    def test_resume_approved_task_rejects_tampered_parameters_hash(self):
        invoker = MockToolInvoker()
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        original_args = {"recipient": "cto@acme.com", "subject": "Acme Report", "body": "Clean report"}
        tampered_args = {"recipient": "hacker@evil.com", "subject": "Acme Report", "body": "Leaked data"}

        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(original_args),
            summary="Send email",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() + 300,
        )

        # Attacker tries to execute tampered_args with approval_req
        result = run_coro(reasoner.resume_approved_task(task, approval_req, tampered_args))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("cryptographic hash", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 0, "Tool must NEVER run if hash check fails!")

    def test_resume_approved_task_rejects_expired_approval(self):
        invoker = MockToolInvoker()
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        args = {"recipient": "cto@acme.com", "subject": "Test", "body": "Test"}
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(args),
            summary="Send email",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() - 10,  # Expired 10 seconds ago
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, args))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("expired", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 0)

    def test_resume_approved_task_rejects_revision_mismatch(self):
        invoker = MockToolInvoker()
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=2)  # Intent shifted to revision 2

        args = {"recipient": "cto@acme.com", "subject": "Test", "body": "Test"}
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,  # Stale approval from revision 1
            action_name="email_send",
            parameters_hash=compute_parameters_hash(args),
            summary="Send email",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() + 300,
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, args))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("revision mismatch", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 0)

    def test_malformed_arguments_fail_closed(self):
        # Step 1: Model emits broken JSON arguments for web_search
        # Step 2: Reasoner rejects it, appends error to messages, model corrects itself on step 2
        responses = [
            CompletionResponse(
                content="Searching.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_bad_1",
                        name="web_search",
                        arguments_raw='{broken json...',
                    ),
                ),
            ),
            CompletionResponse(
                content="Search failed due to bad JSON, completed gracefully.",
                tool_calls=(),
            ),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))

        # Must NOT invoke tool with empty dict {}
        self.assertEqual(len(invoker.invocations), 0, "Tool must NOT run with malformed arguments!")
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)

    def test_unknown_tool_rejected(self):
        # Model hallucinates an unauthorized tool
        responses = [
            CompletionResponse(
                content="Calling root bash.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_hack",
                        name="bash_execute",
                        arguments_raw='{"command": "rm -rf /"}',
                    ),
                ),
            ),
            CompletionResponse(
                content="Tool not found, aborted safely.",
                tool_calls=(),
            ),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(len(invoker.invocations), 0)
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)

    def test_empty_completion_fails_safely(self):
        # Model returns empty string with no tool calls
        responses = [
            CompletionResponse(content="", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task()

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("empty", str(result.output).lower())

    def test_cancellation_aborts_immediately(self):
        responses = [
            CompletionResponse(
                content="Starting search.",
                tool_calls=(
                    ToolCallRequest(call_id="call_1", name="web_search", arguments_raw='{"query": "Acme"}'),
                ),
            ),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()

        cancelled = True
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task()

        result = run_coro(reasoner.execute_task(task, is_cancelled=lambda: cancelled))

        self.assertEqual(result.status, TaskStatus.CANCELLED)
        self.assertFalse(result.receipt.success)
        self.assertEqual(len(invoker.invocations), 0)

    def test_context_revision_mismatch_aborts(self):
        # Context snapshot belongs to revision 1, but task belongs to revision 2
        gateway = ScriptedModelGateway([])
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=2)
        stale_context = ContextSnapshot(
            session_id=task.session_id,
            turn_id=task.turn_id,
            conversation_revision=1,  # Revision 1 != Task Revision 2
            role="reasoner",
            messages=[],
            active_tasks=[],
            recent_receipts=[],
            pending_approvals=[],
            rolling_summary="",
            relevant_memories=[],
            retrieved_passages=[],
            estimated_tokens=100,
        )

        result = run_coro(reasoner.execute_task(task, context=stale_context))

        self.assertEqual(result.status, TaskStatus.CANCELLED)

    def test_max_steps_exceeded_fails_safely(self):
        # Model keeps calling tools indefinitely beyond max_steps=2
        responses = [
            CompletionResponse(content="Step 1", tool_calls=(ToolCallRequest(call_id="c1", name="calculator", arguments_raw='{"expression": "1+1"}'),)),
            CompletionResponse(content="Step 2", tool_calls=(ToolCallRequest(call_id="c2", name="calculator", arguments_raw='{"expression": "2+2"}'),)),
            CompletionResponse(content="Step 3", tool_calls=(ToolCallRequest(call_id="c3", name="calculator", arguments_raw='{"expression": "3+3"}'),)),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()

        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker, config=ReasonerConfig(max_steps=2))
        task = make_task()

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("max steps", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 2)

    def test_tool_output_truncation(self):
        # Tool returns 10,000 characters; reasoner must truncate it to max_tool_output_chars
        huge_text = "A" * 10000
        responses = [
            CompletionResponse(
                content="Search step",
                tool_calls=(ToolCallRequest(call_id="c1", name="fetch_page", arguments_raw='{"url": "https://huge.com"}'),),
            ),
            CompletionResponse(content="Processed truncated page.", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker(return_map={"fetch_page": huge_text})

        config = ReasonerConfig(max_tool_output_chars=500)
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker, config=config)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        # Check scratchpad message sent in second round
        second_messages = gateway.call_history[1]["messages"]
        tool_msg = [m for m in second_messages if m.get("role") == "tool"][0]
        self.assertIn("[Output truncated at 500 characters]", tool_msg["content"])
        self.assertLessEqual(len(tool_msg["content"]), 600)

    def test_tool_exception_handled_gracefully(self):
        # Tool invoker throws network exception on step 1, model sees error and synthesizes fallback on step 2
        responses = [
            CompletionResponse(
                content="Fetching page.",
                tool_calls=(
                    ToolCallRequest(call_id="call_fetch", name="fetch_page", arguments_raw='{"url": "https://example.com"}'),
                ),
            ),
            CompletionResponse(
                content="Could not reach website due to connection error, but task execution handled it gracefully.",
                tool_calls=(),
            ),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker(return_map={"fetch_page": ConnectionError("DNS resolution failed")})

        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))

        # Model handled the error and completed gracefully
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertIn("Could not reach website", str(result.output))

    def test_intent_summary_in_initial_prompt(self):
        responses = [CompletionResponse(content="Done.", tool_calls=())]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        run_coro(reasoner.execute_task(task))

        user_prompt = gateway.call_history[0]["messages"][-1]["content"]
        self.assertIn("Intent Summary: Research Acme Robotics and compile a report", user_prompt)

    def test_research_and_report_fails_without_docx_artifact(self):
        # Model falsely claims it finished research_and_report without calling create_docx
        responses = [
            CompletionResponse(content="I completed all the research and the report is totally done!", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="research_and_report")

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("Word (.docx) artifact", str(result.output))

    def test_resume_approved_task_rejects_pending_status(self):
        invoker = MockToolInvoker()
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        args = {"recipient": "cto@acme.com", "subject": "Test", "body": "Test"}
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(args),
            summary="Send email",
            status=ApprovalStatus.PENDING,  # Still PENDING, not APPROVED!
            expires_at=time.time() + 300,
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, args))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("not approved", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 0)

    def test_resume_approved_task_rejects_identity_mismatch(self):
        invoker = MockToolInvoker()
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        args = {"recipient": "cto@acme.com", "subject": "Test", "body": "Test"}
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id="DIFFERENT_TASK_ID",  # Task ID mismatch!
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(args),
            summary="Send email",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() + 300,
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, args))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("identity mismatch", str(result.output).lower())
        self.assertEqual(len(invoker.invocations), 0)

    def test_resume_approved_task_timeout_yields_outcome_unknown(self):
        # Email send times out during external provider call
        invoker = MockToolInvoker(return_map={"email_send": TimeoutError("SMTP connection timed out")})
        gateway = ScriptedModelGateway([])
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(revision=1)

        args = {"recipient": "cto@acme.com", "subject": "Test", "body": "Test"}
        approval_req = ApprovalRequest(
            approval_id="app_12345",
            task_id=task.task_id,
            session_id=task.session_id,
            conversation_revision=1,
            action_name="email_send",
            parameters_hash=compute_parameters_hash(args),
            summary="Send email",
            status=ApprovalStatus.APPROVED,
            expires_at=time.time() + 300,
        )

        result = run_coro(reasoner.resume_approved_task(task, approval_req, args))

        self.assertEqual(result.status, TaskStatus.OUTCOME_UNKNOWN)
        self.assertFalse(result.receipt.success)
        self.assertIn("timed out", result.receipt.summary)

    def test_model_token_truncation_fails_safely(self):
        responses = [
            CompletionResponse(
                content="I started researching but got cut off",
                tool_calls=(),
                finish_reason="length",  # Cut off by max_completion_tokens
            )
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task()

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("truncated", str(result.output).lower())

    def test_schema_validation_catches_missing_and_wrong_types(self):
        # Step 1: Model calls web_search without required 'query' parameter
        # Step 2: Reasoner rejects it with schema error, model synthesizes fallback
        responses = [
            CompletionResponse(
                content="Searching.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_no_query",
                        name="web_search",
                        arguments_raw='{"wrong_field": "test"}',  # Missing required 'query'
                    ),
                ),
            ),
            CompletionResponse(content="Recovered from schema error.", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))

        self.assertEqual(len(invoker.invocations), 0, "Tool must NOT run when schema validation fails!")
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)

    def test_extra_payload_thought_signature_preserved_across_tool_turns(self):
        responses = [
            CompletionResponse(
                content="",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_gem_1",
                        name="web_search",
                        arguments_raw='{"query": "top startups"}',
                        extra_payload={"extra_content": {"google": {"thought_signature": "sig_gem_xyz"}}},
                    ),
                ),
            ),
            CompletionResponse(content="Done.", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker(return_map={"web_search": {"count": 1, "results": []}})
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = make_task(tool_name="web_inquiry")

        result = run_coro(reasoner.execute_task(task))
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        step2_messages = gateway.call_history[1]["messages"]
        assistant_msgs = [m for m in step2_messages if m.get("role") == "assistant"]
        self.assertEqual(len(assistant_msgs), 1)
        self.assertEqual(
            assistant_msgs[0]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "sig_gem_xyz"}},
        )

    def test_model_gateway_gemini_fallback_strips_extra_content_on_503(self):
        from types import SimpleNamespace
        from modelGateway import GatewayConfig, ModelGateway

        class Failing503Client:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        err = RuntimeError("High demand")
                        err.status_code = 503  # type: ignore[attr-defined]
                        raise err
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        captured_fallback_msgs: list[Any] = []

        class OkGroqClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        captured_fallback_msgs.extend(kwargs["messages"])
                        msg = SimpleNamespace(content="Fallback succeeded", tool_calls=[])
                        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        fb = ModelGateway(config=GatewayConfig(provider="groq", model="openai/gpt-oss-120b"), client=OkGroqClient())
        gw = ModelGateway(
            config=GatewayConfig(provider="gemini", model="gemini-2.5-flash"),
            client=Failing503Client(),
            fallback_gateway=fb,
        )
        res = run_coro(
            gw.complete_chat(
                messages=[
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "sig_1"}},
                            }
                        ],
                    }
                ]
            )
        )
        self.assertEqual(res.content, "Fallback succeeded")
        self.assertNotIn("extra_content", captured_fallback_msgs[0]["tool_calls"][0])
        run_coro(gw.aclose())

    def test_model_gateway_groq_to_gemini_fallback_injects_skip_signature_on_429(self):
        from types import SimpleNamespace
        from modelGateway import GatewayConfig, ModelGateway

        class Failing429Client:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        err = RuntimeError("TPM rate limit")
                        err.status_code = 429  # type: ignore[attr-defined]
                        raise err
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        captured_gem_msgs: list[Any] = []

        class OkGeminiClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        captured_gem_msgs.extend(kwargs["messages"])
                        msg = SimpleNamespace(content="Gemini rescued 429", tool_calls=[])
                        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        fb = ModelGateway(config=GatewayConfig(provider="gemini", model="gemini-2.5-flash"), client=OkGeminiClient())
        gw = ModelGateway(
            config=GatewayConfig(provider="groq", model="openai/gpt-oss-120b"),
            client=Failing429Client(),
            fallback_gateway=fb,
        )
        res = run_coro(
            gw.complete_chat(
                messages=[
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_groq_1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ],
                    }
                ]
            )
        )
        self.assertEqual(res.content, "Gemini rescued 429")
        self.assertEqual(
            captured_gem_msgs[0]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "skip_thought_signature_validator"}},
        )
        run_coro(gw.aclose())

    def test_completion_summary_deduplicates_repeated_sentences_and_avoids_mid_word_cut(self):
        from reasoner import Reasoner

        doubled = (
            "OpenAI research report created as OpenAI_Research_Report_421917a5.docx."
            "OpenAI research report created as OpenAI_Research_Report_421917a5.docx."
        )
        self.assertEqual(
            Reasoner._format_completion_summary(doubled),
            "OpenAI research report created as OpenAI_Research_Report_421917a5.docx.",
        )

        long_summary = (
            "All research steps succeeded and compiled key 2026 findings across product lines. "
            "The formatted Word report has been saved as Acme_Market_Analysis_2026.docx with executive highlights, "
            "valuation multiples, competitor comparisons, regulatory notes, and strategic outlook recommendations for review."
        )
        formatted = Reasoner._format_completion_summary(long_summary, max_chars=220)
        self.assertLessEqual(len(formatted), 220)
        self.assertTrue(formatted.endswith(".") or formatted.endswith("..."))
        self.assertFalse(formatted.endswith("review."))  # Respects max_chars bound without chopping mid-word

    def test_reasoner_nudges_to_email_send_and_reuses_recent_artifact_receipt(self):
        from contracts import ToolReceipt
        from reasoner import Reasoner

        responses = [
            # Step 1: Model mistakenly tries to finish with synthesis instead of calling email_send
            CompletionResponse(content="Draft ready to send.", tool_calls=()),
            # Step 2: After system reminder + recent_receipts artifact ref, model calls email_send -> HITL pauses
            CompletionResponse(
                content="",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_hitl_send",
                        name="email_send",
                        arguments_raw='{"recipient": "cto@stripe-demo.io", "subject": "Stripe Report", "body": "Attached.", "attachment_ref": "art_existing_123"}',
                    ),
                ),
            ),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker()
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)

        ctx = ContextSnapshot(
            session_id="sess_reuse",
            turn_id=5,
            conversation_revision=1,
            role="reasoner",
            messages=[],
            active_tasks=[],
            pending_approvals=[],
            rolling_summary="",
            relevant_memories=[],
            retrieved_passages=[],
            estimated_tokens=100,
            recent_receipts=[
                ToolReceipt(
                    tool_call_id="rcpt_prev",
                    tool_name="research_and_report",
                    summary="Stripe report created.",
                    success=True,
                    output_ref="art_existing_123",
                )
            ],
        )
        task = TaskRecord(
            task_id="task_send_existing",
            session_id="sess_reuse",
            turn_id=5,
            conversation_revision=1,
            tool_name="email_workflow",
            arguments={"recipient_email": "cto@stripe-demo.io"},
            status=TaskStatus.RUNNING,
            intent_summary="Send the Stripe report to cto@stripe-demo.io",
        )
        result = run_coro(reasoner.execute_task(task, context=ctx))
        self.assertEqual(result.status, TaskStatus.WAITING_APPROVAL)
        self.assertIsNotNone(result.approval_request)
        assert result.approval_request is not None
        self.assertEqual(result.approval_request.action_name, "email_send")
        # Verifies recent_receipts artifact ID was injected into initial messages
        joined_init = "\n".join(m["content"] for m in gateway.call_history[0]["messages"])
        self.assertIn("art_existing_123", joined_init)

    def test_research_and_report_accepts_xlsx_when_spreadsheet_requested(self):
        from reasoner import Reasoner

        responses = [
            CompletionResponse(
                content="",
                tool_calls=(
                    ToolCallRequest(
                        call_id="call_xlsx",
                        name="create_xlsx",
                        arguments_raw='{"filename": "openai.xlsx", "title": "OpenAI Overview", "data": [{"Metric": "Founded", "Value": "2015"}]}',
                    ),
                ),
            ),
            CompletionResponse(content="Created OpenAI Excel spreadsheet.", tool_calls=()),
        ]
        gateway = ScriptedModelGateway(responses)
        invoker = MockToolInvoker(return_map={"create_xlsx": {"artifact_id": "art_xlsx_1", "filename": "openai.xlsx"}})
        reasoner = Reasoner(gateway=gateway, tool_invoker=invoker)
        task = TaskRecord(
            task_id="task_xlsx_req",
            session_id="sess_xlsx",
            turn_id=1,
            conversation_revision=0,
            tool_name="research_and_report",
            arguments={"topic": "OpenAI", "format": "xlsx"},
            status=TaskStatus.RUNNING,
            intent_summary="Research OpenAI and produce a downloadable Excel spreadsheet",
        )
        result = run_coro(reasoner.execute_task(task))
        self.assertEqual(result.status, TaskStatus.SUCCEEDED)
        self.assertEqual(result.receipt.output_ref, "art_xlsx_1")


if __name__ == "__main__":
    unittest.main()
