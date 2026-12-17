"""
test_talker.py — Comprehensive offline unit tests for contracts, ModelGateway, and Talker.

Covers all 9 ship-readiness scenarios:
  1. Normal conversational response (with speech_already_streamed tracking).
  2. Valid background task proposal (voice + task, and task-only).
  3. Clarification with no other spoken text (question pushed to TTS).
  4. Clarification with streamed lead-in text already present (question appended & streamed).
  5. Malformed and truncated (finish_reason="length") tool calls -> ERROR, never FINAL_RESPONSE.
  6. Unexpected multiple tool calls -> ERROR, never merged JSON.
  7. Cancellation during streaming -> closes stream in finally block.
  8. No duplicate speech delivery contract (speech_already_streamed True vs False).
  9. Stale response detection via conversation_revision stamped on ContextSnapshot & AgentDecision.
"""

from __future__ import annotations

import asyncio
import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Coroutine, TypeVar

if "groq" not in sys.modules:
    _mock_groq = types.ModuleType("groq")

    class _StubAsyncGroq:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    _mock_groq.AsyncGroq = _StubAsyncGroq
    sys.modules["groq"] = _mock_groq

from contracts import (
    AgentDecision,
    AgentDecisionType,
    ApprovalRequest,
    ApprovalStatus,
    MessageRecord,
    SessionState,
    TaskProposal,
    TaskRecord,
    TaskStatus,
)
from contextBuilder import ContextBuilder, ContextConfig
from modelGateway import CompletionResponse, GatewayConfig, ModelGateway, StreamChunk, ToolCallRequest
from talker import PROPOSE_TASK_TOOL, Talker

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Drives a pure mock coroutine to completion without needing an OS socket event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


# ============================================================================
# MOCK HELPERS
# ============================================================================

class MockStream:
    """Simulates a Groq AsyncStream with trackable close()."""

    def __init__(self, raw_chunks: list[Any]) -> None:
        self._raw_chunks = raw_chunks
        self.closed = False

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self):
        if self._idx >= len(self._raw_chunks):
            raise StopAsyncIteration
        item = self._raw_chunks[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        self.closed = True


class MockGroqClient:
    """Simulates AsyncGroq().chat.completions.create()."""

    def __init__(
        self,
        stream: MockStream | None = None,
        completion_text: str = "",
        completion_tool_calls: list[Any] | None = None,
        finish_reason: str = "stop",
        empty_choices: bool = False,
    ) -> None:
        self.last_kwargs: dict[str, Any] = {}
        self._stream = stream
        self._completion_text = completion_text
        self._completion_tool_calls = completion_tool_calls or []
        self._finish_reason = finish_reason
        self._empty_choices = empty_choices
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        if kwargs.get("stream"):
            return self._stream
        if self._empty_choices:
            return SimpleNamespace(choices=[])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=self._completion_text,
                        tool_calls=self._completion_tool_calls,
                    ),
                    finish_reason=self._finish_reason,
                )
            ]
        )

    async def close(self) -> None:
        self.closed = True


class MockModelGateway:
    """Simulates ModelGateway.stream_chat() with scripted StreamChunk sequences."""

    def __init__(self, chunks: list[StreamChunk]) -> None:
        self._chunks = chunks
        self.last_tools: Any = None
        self.last_parallel_tool_calls: Any = None

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        tools: Any = None,
        temperature: float | None = None,
        parallel_tool_calls: bool | None = None,
        timeout: float | None = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        self.last_tools = tools
        self.last_parallel_tool_calls = parallel_tool_calls
        for chunk in self._chunks:
            yield chunk


def make_state(content: str = "Hi", revision: int = 0) -> SessionState:
    state = SessionState(session_id="test_session", conversation_revision=revision)
    state.turn_id = 1
    state.history = [
        MessageRecord(
            message_id="m1",
            session_id="test_session",
            role="user",
            content=content,
            turn_id=1,
        )
    ]
    return state


# ============================================================================
# CONTRACT INVARIANT TESTS
# ============================================================================

class TestAgentDecisionInvariants(unittest.TestCase):

    def test_invariants_reject_invalid_envelopes(self):
        with self.assertRaises(ValueError):
            AgentDecision(decision_type=AgentDecisionType.FINAL_RESPONSE, spoken_text=None)
        with self.assertRaises(ValueError):
            AgentDecision(decision_type=AgentDecisionType.CLARIFICATION_REQUEST, spoken_text="Which email?", missing_field=None)
        with self.assertRaises(ValueError):
            AgentDecision(decision_type=AgentDecisionType.TASK_PROPOSAL, proposal=None)
        with self.assertRaises(ValueError):
            AgentDecision(
                decision_type=AgentDecisionType.RESPONSE_WITH_TASK,
                spoken_text=None,
                proposal=TaskProposal(tool_name="x", arguments={}, intent_summary="y"),
            )
        with self.assertRaises(ValueError):
            AgentDecision(decision_type=AgentDecisionType.ERROR, spoken_text="Oops", error=None)


# ============================================================================
# MODEL GATEWAY TESTS
# ============================================================================

class TestModelGateway(unittest.TestCase):

    def test_stream_chat_uses_max_completion_tokens_timeout_and_parallel_flag(self):
        raw_chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="On it.", tool_calls=None),
                        finish_reason=None,
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    function=SimpleNamespace(
                                        name="propose_background_task",
                                        arguments='{"tool_name": "research_and_report"}',
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ]
            ),
        ]
        stream = MockStream(raw_chunks)
        client = MockGroqClient(stream=stream)
        gw = ModelGateway(
            config=GatewayConfig(temperature=0.6, max_completion_tokens=512, timeout_seconds=12.5),
            client=client,
        )

        async def collect():
            out = []
            async for ch in gw.stream_chat(
                messages=[{"role": "user", "content": "hi"}],
                tools=[PROPOSE_TASK_TOOL],
                temperature=0.0,
                parallel_tool_calls=False,
            ):
                out.append(ch)
            return out

        chunks = run_coro(collect())
        self.assertEqual(client.last_kwargs["temperature"], 0.0)
        self.assertEqual(client.last_kwargs["max_completion_tokens"], 512)
        self.assertNotIn("max_tokens", client.last_kwargs)
        self.assertEqual(client.last_kwargs["timeout"], 12.5)
        self.assertIs(client.last_kwargs["parallel_tool_calls"], False)
        self.assertTrue(stream.closed)
        self.assertEqual(chunks[0].text_delta, "On it.")
        self.assertEqual(chunks[1].tool_call_index, 0)
        self.assertEqual(chunks[1].tool_call_name, "propose_background_task")
        self.assertEqual(chunks[2].tool_call_delta, '{"tool_name": "research_and_report"}')
        self.assertEqual(chunks[3].finish_reason, "tool_calls")

    def test_stream_chat_closes_stream_on_cancellation(self):
        raw_chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Token 1"), finish_reason=None)]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Token 2"), finish_reason=None)]
            ),
        ]
        stream = MockStream(raw_chunks)
        client = MockGroqClient(stream=stream)
        gw = ModelGateway(client=client)

        async def cancel_mid_stream():
            gen = gw.stream_chat(messages=[{"role": "user", "content": "hi"}])
            first = await gen.__anext__()
            self.assertEqual(first.text_delta, "Token 1")
            try:
                await gen.athrow(asyncio.CancelledError())
            except asyncio.CancelledError:
                pass

        run_coro(cancel_mid_stream())
        self.assertTrue(stream.closed, "HTTP stream must close on barge-in cancellation")

    def test_complete_chat_json_mode_and_empty_choices_safety(self):
        client = MockGroqClient(completion_text='{"ok": true}')
        gw = ModelGateway(client=client)

        result = run_coro(gw.complete_chat(messages=[{"role": "user", "content": "x"}], temperature=0.0, json_mode=True))
        self.assertIsInstance(result, CompletionResponse)
        self.assertEqual(result.content, '{"ok": true}')
        self.assertEqual(result.tool_calls, ())
        self.assertEqual(client.last_kwargs["temperature"], 0.0)
        self.assertEqual(client.last_kwargs["response_format"], {"type": "json_object"})

        # Empty choices should not raise IndexError
        empty_client = MockGroqClient(empty_choices=True)
        empty_gw = ModelGateway(client=empty_client)
        empty_resp = run_coro(empty_gw.complete_chat(messages=[{"role": "user", "content": "x"}]))
        self.assertEqual(empty_resp.content, "")
        self.assertEqual(empty_resp.finish_reason, "empty")

    def test_complete_chat_returns_tool_calls_for_reasoner(self):
        raw_tc = SimpleNamespace(
            id="call_abc123",
            function=SimpleNamespace(name="web_search", arguments='{"query": "Acme Robotics"}'),
        )
        client = MockGroqClient(
            completion_text="",
            completion_tool_calls=[raw_tc],
            finish_reason="tool_calls",
        )
        gw = ModelGateway(client=client)

        result = run_coro(
            gw.complete_chat(messages=[{"role": "user", "content": "research acme"}], tools=[{"type": "function"}])
        )
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(
            result.tool_calls[0],
            ToolCallRequest(call_id="call_abc123", name="web_search", arguments_raw='{"query": "Acme Robotics"}'),
        )

    def test_stream_chat_failover_to_fallback_on_429_before_first_chunk(self):
        class Failing429StreamClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        err = RuntimeError("TPM limit reached")
                        err.status_code = 429  # type: ignore[attr-defined]
                        raise err
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        captured_gem_msgs: list[dict[str, Any]] = []
        raw_fb_chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="On it now.", tool_calls=None), finish_reason=None)]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="", tool_calls=None), finish_reason="stop")]
            ),
        ]

        class OkGeminiStreamClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        captured_gem_msgs.extend(kwargs["messages"])
                        return MockStream(raw_fb_chunks)
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        fb = ModelGateway(
            config=GatewayConfig(provider="gemini", model="gemini-2.5-flash"),
            client=OkGeminiStreamClient(),
        )
        gw = ModelGateway(
            config=GatewayConfig(provider="groq", model="openai/gpt-oss-20b"),
            client=Failing429StreamClient(),
            fallback_gateway=fb,
        )

        async def collect():
            return [
                ch
                async for ch in gw.stream_chat(
                    messages=[
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "propose_background_task", "arguments": "{}"},
                                }
                            ],
                        },
                        {"role": "user", "content": "Continue"},
                    ]
                )
            ]

        chunks = run_coro(collect())
        self.assertEqual([c.text_delta for c in chunks if c.text_delta], ["On it now."])
        self.assertEqual(
            captured_gem_msgs[0]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "skip_thought_signature_validator"}},
        )
        run_coro(gw.aclose())

    def test_stream_chat_does_not_failover_after_yielding_chunk(self):
        class PartialCrashStream:
            def __init__(self):
                self._step = 0
                self.closed = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._step == 0:
                    self._step += 1
                    return SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Half spoken ", tool_calls=None), finish_reason=None)]
                    )
                err = RuntimeError("Mid-stream drop")
                err.status_code = 503  # type: ignore[attr-defined]
                raise err

            async def close(self):
                self.closed = True

        fb_called = {"yes": False}

        class UnusedFallback:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        fb_called["yes"] = True
                        return MockStream([])
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        partial_stream = PartialCrashStream()

        class PrimaryPartialClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs):
                        return partial_stream
                completions = _Completions()
            chat = _Chat()
            async def close(self):
                pass

        fb = ModelGateway(config=GatewayConfig(provider="gemini", model="gemini-2.5-flash"), client=UnusedFallback())
        gw = ModelGateway(config=GatewayConfig(provider="groq", model="openai/gpt-oss-20b"), client=PrimaryPartialClient(), fallback_gateway=fb)

        async def collect():
            out = []
            async for ch in gw.stream_chat(messages=[{"role": "user", "content": "hi"}]):
                out.append(ch)
            return out

        with self.assertRaises(RuntimeError):
            run_coro(collect())
        self.assertFalse(fb_called["yes"])
        self.assertTrue(partial_stream.closed)
        run_coro(gw.aclose())


# ============================================================================
# TALKER TESTS (ALL 9 SCENARIOS)
# ============================================================================

class TestTalker(unittest.TestCase):

    def setUp(self):
        self.builder = ContextBuilder(ContextConfig(max_tokens=2000))

    # 1. Normal conversational response + 8. speech_already_streamed
    def test_1_normal_conversation_and_no_duplicate_speech_flag(self):
        chunks = [
            StreamChunk(text_delta="Hello! "),
            StreamChunk(text_delta="How can I help "),
            StreamChunk(text_delta="you today?"),
            StreamChunk(finish_reason="stop"),
        ]
        gw = MockModelGateway(chunks)
        talker = Talker(gateway=gw, context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("Hi there"), on_speech_chunk=on_speech))

        self.assertIs(gw.last_parallel_tool_calls, False)
        self.assertEqual(decision.decision_type, AgentDecisionType.FINAL_RESPONSE)
        self.assertEqual(decision.spoken_text, "Hello! How can I help you today?")
        self.assertTrue(decision.speech_already_streamed)
        self.assertIsNone(decision.proposal)
        self.assertEqual(speech_chunks, ["Hello! ", "How can I help ", "you today?"])

        # Without callback, speech_already_streamed must be False so Orchestrator delivers it
        decision_no_cb = run_coro(talker.evaluate_turn(make_state("Hi there"), on_speech_chunk=None))
        self.assertFalse(decision_no_cb.speech_already_streamed)

    # 2. Valid background task proposal (including fragmented function name)
    def test_2_valid_background_task_proposal_with_fragmented_name(self):
        chunks = [
            StreamChunk(text_delta="I'll start "),
            StreamChunk(text_delta="researching Acme Robotics right now."),
            StreamChunk(tool_call_index=0, tool_call_name="propose_"),
            StreamChunk(tool_call_index=0, tool_call_name="background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"tool_name": "research_and_report", '),
            StreamChunk(tool_call_index=0, tool_call_delta='"arguments": {"company": "Acme Robotics", "recipient_email": "cto@acme.com"}, '),
            StreamChunk(tool_call_index=0, tool_call_delta='"intent_summary": "Research Acme Robotics, build docx report, and email it"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(
            talker.evaluate_turn(
                make_state("Research Acme Robotics and email me a Word doc"),
                on_speech_chunk=on_speech,
            )
        )

        self.assertEqual(decision.decision_type, AgentDecisionType.RESPONSE_WITH_TASK)
        self.assertEqual(decision.spoken_text, "I'll start researching Acme Robotics right now.")
        self.assertTrue(decision.speech_already_streamed)
        self.assertIsNotNone(decision.proposal)
        assert decision.proposal is not None
        self.assertEqual(decision.proposal.tool_name, "research_and_report")
        self.assertEqual(
            decision.proposal.arguments,
            {"company": "Acme Robotics", "recipient_email": "cto@acme.com"},
        )
        for chunk in speech_chunks:
            self.assertNotIn("{", chunk)

    def test_2b_task_only_without_speech(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta='{"tool_name": "document_workflow", "arguments": {"title": "Report"}, "intent_summary": "Build report"}',
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        decision = run_coro(talker.evaluate_turn(make_state("Build the doc")))
        self.assertEqual(decision.decision_type, AgentDecisionType.TASK_PROPOSAL)
        self.assertIsNone(decision.spoken_text)
        self.assertFalse(decision.speech_already_streamed)
        self.assertIsNotNone(decision.proposal)

    # 3. Clarification with NO other spoken text
    def test_3_clarification_silent_tool_call_speaks_question(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="request_clarification"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta='{"missing_field": "recipient_email", "question": "Which email address should I send it to?"}',
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("Email me the report"), on_speech_chunk=on_speech))

        self.assertEqual(decision.decision_type, AgentDecisionType.CLARIFICATION_REQUEST)
        self.assertEqual(decision.missing_field, "recipient_email")
        self.assertEqual(decision.spoken_text, "Which email address should I send it to?")
        self.assertTrue(decision.speech_already_streamed)
        self.assertEqual(speech_chunks, ["Which email address should I send it to?"])

    # 4. Clarification with streamed lead-in text already present (question MUST still be spoken!)
    def test_4_clarification_appends_question_when_lead_in_already_streamed(self):
        chunks = [
            StreamChunk(text_delta="I need one more detail."),
            StreamChunk(tool_call_index=0, tool_call_name="request_clarification"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta='{"missing_field": "recipient_email", "question": "What email address should I send the report to?"}',
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("Email the report"), on_speech_chunk=on_speech))

        self.assertEqual(decision.decision_type, AgentDecisionType.CLARIFICATION_REQUEST)
        self.assertEqual(decision.missing_field, "recipient_email")
        self.assertEqual(
            decision.spoken_text,
            "I need one more detail. What email address should I send the report to?",
        )
        self.assertEqual(
            speech_chunks,
            ["I need one more detail.", " What email address should I send the report to?"],
        )
        self.assertTrue(decision.speech_already_streamed)

    # 5a. Malformed tool call MUST produce ERROR (never silently downgrade to FINAL_RESPONSE)
    def test_5a_malformed_tool_call_returns_error_not_final_response(self):
        chunks = [
            StreamChunk(text_delta="I'm starting the research now."),
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"tool_name": "research_and_report", BROKEN_JSON'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("Search for Tesla"), on_speech_chunk=on_speech))

        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertEqual(decision.error, "malformed_task_proposal_json")
        self.assertIsNone(decision.proposal)
        self.assertTrue(decision.speech_already_streamed)
        # User must hear the honest correction after the premature acknowledgement
        self.assertEqual(len(speech_chunks), 2)
        self.assertIn("snag", speech_chunks[1])

    # 5b. Truncated tool call (finish_reason == "length") MUST produce ERROR
    def test_5b_truncated_tool_call_rejected_as_error(self):
        chunks = [
            StreamChunk(text_delta="Starting now."),
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta='{"tool_name": "research_and_report", "arguments": {}, "intent_summary": "x"}',
            ),
            StreamChunk(finish_reason="length"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        decision = run_coro(talker.evaluate_turn(make_state("Research everything")))
        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertEqual(decision.error, "truncated_tool_call_length_limit")
        self.assertIsNone(decision.proposal)

    # 6. Unexpected multiple tool calls MUST produce ERROR (never merge JSON)
    def test_6_unexpected_multiple_tool_calls_rejected_as_error(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"tool_name": "a", "arguments": {}, "intent_summary": "a"}'),
            StreamChunk(tool_call_index=1, tool_call_name="propose_background_task"),
            StreamChunk(tool_call_index=1, tool_call_delta='{"tool_name": "b", "arguments": {}, "intent_summary": "b"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        decision = run_coro(talker.evaluate_turn(make_state("Do two things")))
        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertIn("multiple_tool_calls_rejected", decision.error or "")
        self.assertIsNone(decision.proposal)

    # 9. Stale response detection via conversation_revision
    def test_9_stale_response_detected_via_conversation_revision(self):
        chunks = [
            StreamChunk(text_delta="Here is your answer."),
            StreamChunk(finish_reason="stop"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        state = make_state("Old question", revision=3)
        decision = run_coro(talker.evaluate_turn(state))

        # Suppose user barged in while Talker was running -> Orchestrator bumped state revision to 4
        state.conversation_revision = 4
        self.assertEqual(decision.conversation_revision, 3)
        self.assertNotEqual(decision.conversation_revision, state.conversation_revision)

    def test_empty_llm_response_fallback_streams_cleanly(self):
        chunks = [StreamChunk(finish_reason="stop")]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)

        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("..."), on_speech_chunk=on_speech))
        self.assertEqual(decision.decision_type, AgentDecisionType.FINAL_RESPONSE)
        self.assertIn("say that again", decision.spoken_text or "")
        self.assertTrue(decision.speech_already_streamed)
        self.assertEqual(len(speech_chunks), 1)

    def test_voice_approval_resolution_approves(self):
        chunks = [
            StreamChunk(text_delta="Sending "),
            StreamChunk(text_delta="that email now."),
            StreamChunk(tool_call_index=0, tool_call_name="resolve_pending_approval"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"approval_id": "app_001", "decision": "APPROVE"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Yes, please send it.")))

        self.assertEqual(decision.decision_type, AgentDecisionType.APPROVAL_RESOLUTION)
        self.assertIsNotNone(decision.approval_decision)
        assert decision.approval_decision is not None
        self.assertEqual(decision.approval_decision.approval_id, "app_001")
        self.assertEqual(decision.approval_decision.decision, "APPROVE")
        self.assertIn("Sending that email", decision.spoken_text or "")

    def test_voice_approval_resolution_denies(self):
        chunks = [
            StreamChunk(text_delta="Cancelled that."),
            StreamChunk(tool_call_index=0, tool_call_name="resolve_pending_approval"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"approval_id": "app_001", "decision": "DENY"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("No, don't send it.")))

        self.assertEqual(decision.decision_type, AgentDecisionType.APPROVAL_RESOLUTION)
        self.assertIsNotNone(decision.approval_decision)
        assert decision.approval_decision is not None
        self.assertEqual(decision.approval_decision.approval_id, "app_001")
        self.assertEqual(decision.approval_decision.decision, "DENY")

    def test_voice_task_cancellation_success(self):
        chunks = [
            StreamChunk(text_delta="Stopping that research now."),
            StreamChunk(tool_call_index=0, tool_call_name="cancel_background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"task_id": "task_feige_01", "reason": "User said stop"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Cancel the research on Kevin Feige.")))

        self.assertEqual(decision.decision_type, AgentDecisionType.TASK_CANCELLATION)
        self.assertEqual(decision.cancelled_task_id, "task_feige_01")
        self.assertEqual(decision.cancellation_reason, "User said stop")
        self.assertIn("Stopping that research", decision.spoken_text or "")

    def test_voice_task_cancellation_malformed_json_returns_error(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="cancel_background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"task_id": BROKEN_JSON'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Stop that task")))

        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertEqual(decision.error, "malformed_task_cancellation_json")

    def test_voice_task_cancellation_missing_task_id_returns_error(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="cancel_background_task"),
            StreamChunk(tool_call_index=0, tool_call_delta='{"reason": "no task id given"}'),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Stop that task")))

        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertEqual(decision.error, "malformed_task_cancellation_json")

    def test_proposal_parses_supersedes_task_ids_and_revision_bump(self):
        chunks = [
            StreamChunk(text_delta="Switching that to Tokyo travel now."),
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta=(
                    '{"tool_name": "research_and_report", '
                    '"arguments": {"topic": "Tokyo travel"}, '
                    '"intent_summary": "Research Tokyo travel instead of company report", '
                    '"supersedes_task_ids": [" task_old_1 ", "task_old_1", "task_old_2"], '
                    '"bumps_conversation_revision": true}'
                ),
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Actually research Tokyo travel instead")))

        self.assertEqual(decision.decision_type, AgentDecisionType.RESPONSE_WITH_TASK)
        assert decision.proposal is not None
        self.assertEqual(decision.proposal.supersedes_task_ids, ("task_old_1", "task_old_2"))
        self.assertTrue(decision.proposal.bumps_conversation_revision)

    def test_cancel_parses_optional_revision_bump(self):
        chunks = [
            StreamChunk(text_delta="Resetting everything now."),
            StreamChunk(tool_call_index=0, tool_call_name="cancel_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta='{"task_id": "task_1", "reason": "Full topic reset", "bumps_conversation_revision": true}',
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(make_state("Forget all that and start over")))

        self.assertEqual(decision.decision_type, AgentDecisionType.TASK_CANCELLATION)
        self.assertTrue(decision.bumps_conversation_revision)

    def test_decision_stamps_turn_id_and_rejects_non_strict_bool(self):
        state = make_state("Start fresh")
        state.turn_id = 4
        chunks = [
            StreamChunk(text_delta="Okay."),
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta=(
                    '{"tool_name": "web_research", "arguments": {"query": "test"}, '
                    '"intent_summary": "test", "bumps_conversation_revision": {"bogus": 1}}'
                ),
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        decision = run_coro(talker.evaluate_turn(state))

        self.assertEqual(decision.turn_id, 4)
        self.assertEqual(decision.decision_type, AgentDecisionType.ERROR)
        self.assertIsNone(decision.proposal)

    def test_propose_task_uses_model_spoken_acknowledgment_when_no_text_streamed(self):
        chunks = [
            StreamChunk(tool_call_index=0, tool_call_name="propose_background_task"),
            StreamChunk(
                tool_call_index=0,
                tool_call_delta=(
                    '{"spoken_acknowledgment": "The India travel report is underway now — '
                    'what else would you like to chat about?", '
                    '"tool_name": "research_and_report", '
                    '"arguments": {"topic": "India"}, '
                    '"intent_summary": "Create travel report about India"}'
                ),
            ),
            StreamChunk(finish_reason="tool_calls"),
        ]
        talker = Talker(gateway=MockModelGateway(chunks), context_builder=self.builder)
        speech_chunks: list[str] = []

        async def on_speech(text: str) -> None:
            speech_chunks.append(text)

        decision = run_coro(talker.evaluate_turn(make_state("Make India report"), on_speech_chunk=on_speech))
        self.assertEqual(decision.decision_type, AgentDecisionType.RESPONSE_WITH_TASK)
        self.assertEqual(
            decision.spoken_text,
            "The India travel report is underway now — what else would you like to chat about?",
        )
        self.assertTrue(decision.speech_already_streamed)
        self.assertEqual(speech_chunks, [decision.spoken_text])

    def test_talker_dynamically_scopes_approval_and_cancel_tools(self):
        # Empty session: exclude resolve_pending_approval & cancel_background_task so
        # smaller models do not hallucinate placeholder IDs like app_12345.
        gateway = MockModelGateway([
            StreamChunk(text_delta="Hey!"),
            StreamChunk(finish_reason="stop"),
        ])
        talker = Talker(gateway=gateway, context_builder=self.builder)
        run_coro(talker.evaluate_turn(make_state("Send the report to ceo@demo.io")))
        empty_tool_names = [t["function"]["name"] for t in (gateway.last_tools or [])]
        self.assertEqual(
            empty_tool_names,
            ["propose_background_task", "request_clarification"],
        )

        # Active task + pending approval: expose all 4 Talker tools.
        active_state = make_state("Approve and cancel")
        active_state.active_tasks["task_1"] = TaskRecord(
            task_id="task_1",
            session_id="test_session",
            turn_id=1,
            conversation_revision=0,
            tool_name="email_send",
            arguments={"to": "ceo@demo.io"},
            status=TaskStatus.WAITING_APPROVAL,
            intent_summary="Email report",
        )
        active_state.pending_approvals["app_real_99"] = ApprovalRequest(
            approval_id="app_real_99",
            task_id="task_1",
            session_id="test_session",
            conversation_revision=0,
            action_name="email_send",
            parameters_hash="hash_1",
            summary="Send report to ceo@demo.io",
            status=ApprovalStatus.PENDING,
        )
        gateway2 = MockModelGateway([
            StreamChunk(text_delta="Got it."),
            StreamChunk(finish_reason="stop"),
        ])
        talker2 = Talker(gateway=gateway2, context_builder=self.builder)
        run_coro(talker2.evaluate_turn(active_state))
        active_tool_names = [t["function"]["name"] for t in (gateway2.last_tools or [])]
        self.assertEqual(
            active_tool_names,
            [
                "propose_background_task",
                "request_clarification",
                "resolve_pending_approval",
                "cancel_background_task",
            ],
        )

    def test_model_gateway_fails_over_on_400_tool_validation_error(self):
        class ToolValidation400Client:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs: Any) -> Any:
                        async def _bad_stream():
                            err = RuntimeError(
                                "Tool call validation failed: attempted to call tool "
                                "'cancel_background_task' which was not in request.tools"
                            )
                            err.status_code = 400  # type: ignore[attr-defined]
                            raise err
                            yield None

                        return _bad_stream()

                completions = _Completions()

            chat = _Chat()

            async def close(self) -> None:
                pass

        class OkFallbackClient:
            class _Chat:
                class _Completions:
                    async def create(self, **kwargs: Any) -> Any:
                        async def _ok_stream():
                            yield SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(content="No active tasks are running right now.", tool_calls=None),
                                        finish_reason=None,
                                    )
                                ]
                            )
                            yield SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(content=None, tool_calls=None),
                                        finish_reason="stop",
                                    )
                                ]
                            )

                        return _ok_stream()

                completions = _Completions()

            chat = _Chat()

            async def close(self) -> None:
                pass

        fb = ModelGateway(config=GatewayConfig(provider="gemini", model="gemini-2.5-flash"), client=OkFallbackClient())
        gw = ModelGateway(
            config=GatewayConfig(provider="groq", model="openai/gpt-oss-20b"),
            client=ToolValidation400Client(),
            fallback_gateway=fb,
        )
        chunks = []

        async def _collect() -> None:
            async for ch in gw.stream_chat(messages=[{"role": "user", "content": "Cancel the task"}]):
                chunks.append(ch)

        run_coro(_collect())
        self.assertEqual("".join(c.text_delta or "" for c in chunks), "No active tasks are running right now.")


if __name__ == "__main__":
    unittest.main()
