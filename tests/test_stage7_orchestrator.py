"""
test_stage7_orchestrator.py — Integration tests for Stage 7 RuntimeOrchestrator & ConversationSummarizer.

Verifies without live API keys or network traffic:
  1. ConversationSummarizer incremental threshold compaction + RuntimeOrchestrator single-writer
     application + persistence into SessionORM.rolling_summary.
  2. Full CTO Demo Journey end-to-end (`build_soniccore_runtime(offline_mode=True)`):
     - Guest RAG knowledge ingestion -> Talker receives retrieved passages -> proposes background task.
     - Reasoner runs `web_search` -> `create_docx` (real .docx file in ArtifactStore + ArtifactORM) ->
       pauses at HITL `WAITING_APPROVAL` for `email_send`.
     - Proactive approval prompt emitted -> Turn 2 voice approval ("Yes, go ahead") ->
       DurableApprovalRepository claims atomically -> ToolRunner + SonicCoreToolRegistry verify ->
       MockEmailProvider dispatches `MOCK_SENT` -> DurableExecutionLedger records `SUCCEEDED`.
     - TransactionalOutbox relays committed `xray_events` reliably to subscriber listener.
  3. Revision-bump / Barge-in Isolation:
     - Voice turn streaming via `TurnHandler` (`runtime=orchestrator.handle_voice_turn`) + `OutputControl`
       with live `barge_in` cutting playback AND bumping `conversation_revision` AND superseding
       active Reasoner tasks + expiring pending approvals.
  4. Stale Talker Revision Fence:
     - If conversation_revision bumps while Talker is still generating, stale AgentDecision is
       discarded without launching tasks or polluting state.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from typing import Any, AsyncIterator
import unittest

from contracts import (
    AgentDecisionType,
    ApprovalStatus,
    MessageRecord,
    TaskStatus,
)
from conversationSummarizer import ConversationSummarizer, SummarizerConfig
from modelGateway import GatewayConfig, ModelGateway
from outputController import OutputControl
from runtimeOrchestrator import (
    ProactiveNotice,
    RuntimeConfig,
    build_soniccore_runtime,
)
from turnHandler import CommittedTurn


# ============================================================================
# OFFLINE SCRIPTED GROQ CLIENT DOUBLE
# ============================================================================

class ScriptedStream:
    def __init__(self, chunks: list[Any], delay_per_chunk: float = 0.0) -> None:
        self._chunks = chunks
        self._delay = delay_per_chunk
        self.closed = False

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self):
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        item = self._chunks[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        self.closed = True


def _stream_text_and_tool(
    spoken: str = "",
    tool_name: str | None = None,
    tool_args_json: str | None = None,
    finish_reason: str = "stop",
    delay: float = 0.0,
) -> ScriptedStream:
    chunks: list[Any] = []
    if spoken:
        # Split into 2 chunks to exercise true token streaming
        mid = max(1, len(spoken) // 2)
        for part in (spoken[:mid], spoken[mid:]):
            if part:
                chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part, tool_calls=None), finish_reason=None)]))
    if tool_name:
        chunks.append(
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    function=SimpleNamespace(name=tool_name, arguments=tool_args_json or "{}"),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ]
            )
        )
    chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason=finish_reason)]))
    return ScriptedStream(chunks, delay_per_chunk=delay)


def _completion_response(
    content: str = "",
    tool_calls: list[tuple[str, str, str]] | None = None,
    finish_reason: str = "stop",
) -> Any:
    tc_objs = []
    for call_id, name, args_json in (tool_calls or []):
        tc_objs.append(
            SimpleNamespace(
                id=call_id,
                function=SimpleNamespace(name=name, arguments=args_json),
            )
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tc_objs),
                finish_reason=finish_reason,
            )
        ]
    )


class ScriptedGroqClient:
    """Routes create(stream=True/False) against scripted queues cleanly."""

    def __init__(self) -> None:
        self.stream_queue: list[Any] = []
        self.complete_queue: list[Any] = []
        self.captured_calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.captured_calls.append(kwargs)
        if kwargs.get("stream"):
            if not self.stream_queue:
                raise RuntimeError("ScriptedGroqClient.stream_queue exhausted.")
            item = self.stream_queue.pop(0)
            if callable(item):
                return await item(kwargs)
            return item
        if not self.complete_queue:
            raise RuntimeError("ScriptedGroqClient.complete_queue exhausted.")
        item = self.complete_queue.pop(0)
        if callable(item):
            return await item(kwargs)
        return item

    async def close(self) -> None:
        return None


@dataclass(frozen=True)
class FakeFrame:
    text: str
    seq: int


class FakeAudioSource:
    def __init__(self) -> None:
        self.frames: list[FakeFrame] = []
        self.all_frames: list[FakeFrame] = []
        self.clear_calls = 0
        self.queued_duration = 0.0

    async def capture_frame(self, frame: FakeFrame) -> None:
        await asyncio.sleep(0)
        self.frames.append(frame)
        self.all_frames.append(frame)
        self.queued_duration = len(self.frames) * 0.02

    def clear_queue(self) -> None:
        self.clear_calls += 1
        self.frames.clear()
        self.queued_duration = 0.0


class FakeTTS:
    def __init__(self, delay: float = 0.015, frames_per_sentence: int = 16) -> None:
        self.spoken: list[str] = []
        self.delay = delay
        self.frames_per_sentence = frames_per_sentence
        self.closed = False

    async def text_to_audio(self, text: str) -> AsyncIterator[FakeFrame]:
        self.spoken.append(text)
        for i in range(self.frames_per_sentence):
            await asyncio.sleep(self.delay)
            yield FakeFrame(text=text, seq=i)

    async def aclose(self) -> None:
        self.closed = True


# ============================================================================
# STAGE 7 ORCHESTRATOR INTEGRATION TESTS
# ============================================================================

class TestStage7ConversationSummarizer(unittest.TestCase):
    def test_incremental_summarization_compacts_older_turns_and_preserves_budget(self) -> None:
        async def _run() -> None:
            client = ScriptedGroqClient()
            from modelGateway import GatewayConfig, ModelGateway

            gw = ModelGateway(GatewayConfig(api_key="test-key"), client=client)
            client.complete_queue.append(
                _completion_response(
                    "- Visitor is Priya from Acme Robotics (priya@acme.ai).\n- Requested Q4 expansion .docx report."
                )
            )
            summarizer = ConversationSummarizer(
                gateway=gw,
                config=SummarizerConfig(
                    trigger_messages=8,
                    keep_recent_messages=4,
                    min_new_messages_per_run=3,
                    offline_mode=False,
                ),
            )

            history = [
                MessageRecord(
                    message_id=f"m_{i}",
                    session_id="sess_sum",
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"Turn {i}: discussing Acme Robotics Q4 plan for priya@acme.ai.",
                    turn_id=i // 2,
                )
                for i in range(8)
            ]

            self.assertTrue(summarizer.should_summarize(history, already_summarized_count=0))
            update = await summarizer.summarize(
                session_id="sess_sum",
                conversation_revision=0,
                history=history,
                previous_summary="",
                already_summarized_count=0,
            )
            self.assertIsNotNone(update)
            assert update is not None
            self.assertEqual(update.summarized_until_count, 4)
            self.assertEqual(update.compacted_messages, 4)
            self.assertIn("priya@acme.ai", update.rolling_summary)

            # Should NOT trigger again until min_new_messages_per_run new aged turns appear
            self.assertFalse(summarizer.should_summarize(history, already_summarized_count=update.summarized_until_count))

            # Verify fallback when LLM call fails (adds 5 more turns so some Extra turns enter evictable slice)
            client.complete_queue.append(lambda _kw: (_ for _ in ()).throw(RuntimeError("Groq timeout")))
            history_more = history + [
                MessageRecord(message_id=f"m_{i}", session_id="sess_sum", role="user", content=f"Extra turn {i}", turn_id=i)
                for i in range(8, 15)
            ]
            fallback_update = await summarizer.summarize(
                session_id="sess_sum",
                conversation_revision=0,
                history=history_more,
                previous_summary=update.rolling_summary,
                already_summarized_count=update.summarized_until_count,
            )
            self.assertIsNotNone(fallback_update)
            assert fallback_update is not None
            self.assertIn("Extra turn", fallback_update.rolling_summary)
            await gw.aclose()

        asyncio.run(_run())


class TestStage7EndToEndRuntime(unittest.TestCase):
    def test_full_cto_demo_rag_research_docx_hitl_approval_email_and_outbox(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                db_url = f"sqlite+aiosqlite:///{(tmp_path / 'sonic_demo.db').as_posix()}"
                art_dir = tmp_path / "artifacts"

                talker_client = ScriptedGroqClient()
                reasoner_client = ScriptedGroqClient()

                rt = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=art_dir,
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False),
                    summarizer_config=SummarizerConfig(
                        trigger_messages=6,
                        keep_recent_messages=3,
                        min_new_messages_per_run=2,
                        offline_mode=True,
                    ),
                )
                rt.outbox.poll_interval_seconds = 0.05
                rt.tool_registry.set_mock_search_results(
                    "Acme Robotics overview",
                    [
                        {
                            "title": "Acme Robotics Series B",
                            "url": "https://example.com/acme",
                            "snippet": "Acme Robotics builds autonomous warehouse manipulators.",
                        }
                    ],
                )

                relayed_outbox: list[dict[str, Any]] = []
                proactive_notices: list[ProactiveNotice] = []

                async def _on_outbox(msg: Any) -> None:
                    relayed_outbox.append({"event_type": msg.event_type, "agg": msg.aggregate_type, "payload": msg.payload})

                async def _on_proactive(notice: ProactiveNotice) -> None:
                    proactive_notices.append(notice)

                rt.outbox.register_handler("xray_events", _on_outbox)
                rt.orchestrator.add_proactive_listener(_on_proactive)
                await rt.start(start_outbox_relay=True)

                try:
                    # 1. Visitor uploads private company brief into KnowledgeService
                    ing = await rt.knowledge_service.ingest_document(
                        title="Acme Robotics Internal Brief",
                        content="Acme Robotics headquarters is in Austin Texas. Key metric: 99.4% pick accuracy.",
                        scope_session_id="global",
                    )
                    self.assertGreaterEqual(ing.chunk_count, 1)

                    # Script Talker Turn 1: speaks immediate holding line + proposes research_and_report
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="On it — researching Acme Robotics and preparing your report.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "research_and_report", '
                                '"arguments": {"company": "Acme Robotics", "recipient_email": "cto@acme.com"}, '
                                '"intent_summary": "Research Acme Robotics, create .docx, and email cto@acme.com"}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )

                    # Script Reasoner steps:
                    # Step 1: web_search -> Step 2: create_docx -> Step 3: email_send (HITL pause!)
                    reasoner_client.complete_queue.extend([
                        _completion_response(
                            tool_calls=[("c1", "web_search", '{"query": "Acme Robotics overview", "max_results": 2}')],
                            finish_reason="tool_calls",
                        ),
                        _completion_response(
                            tool_calls=[
                                (
                                    "c2",
                                    "create_docx",
                                    '{"filename": "acme_report.docx", "title": "Acme Robotics Brief", '
                                    '"content": "# Summary\\n99.4% pick accuracy in Austin."}',
                                )
                            ],
                            finish_reason="tool_calls",
                        ),
                    ])

                    # We want step 3 to reference the dynamically generated artifact_id!
                    async def _dynamic_email_step(kwargs: dict[str, Any]) -> Any:
                        # Extract real artifact_id produced by step 2 from tool messages scratchpad
                        art_id = None
                        for m in reversed(kwargs["messages"]):
                            if m.get("role") == "tool" and "artifact_id" in str(m.get("content", "")):
                                import json as _json
                                parsed = _json.loads(m["content"])
                                art_id = parsed["artifact_id"]
                                break
                        assert art_id is not None and art_id.startswith("art_")
                        return _completion_response(
                            tool_calls=[
                                (
                                    "c3",
                                    "email_send",
                                    f'{{"recipient": "cto@acme.com", "subject": "Acme Robotics Brief", '
                                    f'"body": "Attached is the research report.", "attachment_ref": "{art_id}"}}',
                                )
                            ],
                            finish_reason="tool_calls",
                        )

                    reasoner_client.complete_queue.append(_dynamic_email_step)

                    # Execute Turn 1
                    t1 = await rt.orchestrator.process_turn(
                        session_id="sess_cto_1",
                        transcript="Research Acme Robotics, check our internal brief, make a Word report, and email cto@acme.com",
                    )
                    self.assertEqual(t1.decision.decision_type, AgentDecisionType.RESPONSE_WITH_TASK)  # type: ignore[union-attr]
                    self.assertIsNotNone(t1.created_task)
                    self.assertIsNotNone(t1.rag_result)
                    self.assertFalse(t1.rag_result.skipped_by_gate)  # type: ignore[union-attr]
                    self.assertGreater(len(t1.rag_result.passages), 0)  # type: ignore[union-attr]
                    # Confirm RAG passage actually reached Talker prompt
                    first_talker_msgs = talker_client.captured_calls[0]["messages"]
                    self.assertTrue(any("99.4% pick accuracy" in str(m.get("content", "")) for m in first_talker_msgs))

                    # Wait for background Reasoner to execute web_search + create_docx + pause at HITL email_send
                    await rt.orchestrator.wait_for_idle(timeout_seconds=5.0)
                    snap_paused = await rt.orchestrator.get_session_snapshot_dict("sess_cto_1")
                    assert snap_paused is not None
                    self.assertEqual(len(snap_paused["pending_approvals"]), 1)
                    pending_app = snap_paused["pending_approvals"][0]
                    app_id = pending_app["approval_id"]
                    self.assertEqual(pending_app["action_name"], "email_send")
                    self.assertTrue(any(n.notice_type == "APPROVAL_REQUIRED" for n in proactive_notices))

                    # Verify DB approval row is durably PENDING
                    db_app = await rt.approval_repo.get_approval(app_id)
                    self.assertIsNotNone(db_app)
                    assert db_app is not None
                    self.assertEqual(db_app.status, ApprovalStatus.PENDING)

                    # Script Turn 2: Visitor speaks voice approval using approval_id from ContextSnapshot
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Sending that email now.",
                            tool_name="resolve_pending_approval",
                            tool_args_json=f'{{"approval_id": "{app_id}", "decision": "APPROVE"}}',
                            finish_reason="tool_calls",
                        )
                    )

                    t2 = await rt.orchestrator.process_turn(
                        session_id="sess_cto_1",
                        transcript="Yes, go ahead and send it",
                    )
                    self.assertEqual(t2.decision.decision_type, AgentDecisionType.APPROVAL_RESOLUTION)  # type: ignore[union-attr]
                    self.assertIsNotNone(t2.approval_result)
                    assert t2.approval_result is not None
                    self.assertEqual(t2.approval_result.status, TaskStatus.SUCCEEDED)
                    self.assertEqual(t2.approval_result.output["result"]["status"], "MOCK_SENT")

                    await rt.orchestrator.wait_for_idle(timeout_seconds=5.0)

                    # Verify durable execution ledger & approved state in DB
                    exec_rec = await rt.execution_ledger.get_execution(f"exec:{app_id}")
                    self.assertIsNotNone(exec_rec)
                    assert exec_rec is not None
                    self.assertEqual(exec_rec.status, "SUCCEEDED")

                    db_app_after = await rt.approval_repo.get_approval(app_id)
                    assert db_app_after is not None
                    self.assertEqual(db_app_after.status, ApprovalStatus.APPROVED)

                    # Give outbox relay up to 1.0s deterministically to flush xray_events
                    for _ in range(40):
                        event_types = {e["event_type"] for e in relayed_outbox}
                        if {"MESSAGE_COMMITTED", "TASK_WAITING_APPROVAL", "TASK_APPROVAL_REQUESTED", "TOOL_EXECUTION_SUCCEEDED"}.issubset(event_types):
                            break
                        await asyncio.sleep(0.025)

                    event_types = {e["event_type"] for e in relayed_outbox}
                    self.assertIn("MESSAGE_COMMITTED", event_types)
                    self.assertIn("TASK_APPROVAL_REQUESTED", event_types)
                    self.assertIn("TOOL_EXECUTION_SUCCEEDED", event_types)

                    # Verify off-path rolling summarization kicked in once history reached >= 6 messages
                    final_snap = await rt.orchestrator.get_session_snapshot_dict("sess_cto_1")
                    assert final_snap is not None
                    self.assertTrue(len(final_snap["rolling_summary"]) > 0)
                    self.assertTrue(any(p.notice_type == "TASK_SUCCEEDED" for p in proactive_notices))
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_voice_barge_in_cuts_output_without_killing_active_tasks(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                db_url = f"sqlite+aiosqlite:///{(tmp_path / 'sonic_barge.db').as_posix()}"

                talker_client = ScriptedGroqClient()
                reasoner_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)

                audio_source = FakeAudioSource()
                fake_tts = FakeTTS(delay=0.015, frames_per_sentence=45)
                oc = OutputControl(audio_source=audio_source, tts=fake_tts)  # type: ignore[arg-type]
                rt.orchestrator.attach_voice_pipeline("sess_voice", output_control=oc)

                try:
                    # Background task in flight when user barges in with an unrelated side question
                    async def _slow_reasoner(_kw: dict[str, Any]) -> Any:
                        await asyncio.sleep(0.25)
                        return _completion_response(content="Done Acme research.", finish_reason="stop")

                    reasoner_client.complete_queue.append(_slow_reasoner)

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Sure, starting Acme research now.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Acme"}, "intent_summary": "Research Acme"}',
                            finish_reason="tool_calls",
                            delay=0.005,
                        )
                    )

                    stream = await rt.orchestrator.handle_voice_turn(
                        CommittedTurn(
                            session_id="sess_voice",
                            conversation_id="conv_voice",
                            turn_id=0,
                            transcript="Research Acme for me",
                            committed_at=1.0,
                            was_interruption=False,
                        )
                    )
                    play_task = await oc.play(stream, generation_id=1)
                    self.assertIsNotNone(play_task)

                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        sess_now = rt.orchestrator.get_session("sess_voice")
                        has_task = bool(sess_now and sess_now.active_tasks)
                        if audio_source.all_frames and has_task:
                            break
                        await asyncio.sleep(0.01)
                    self.assertGreater(len(audio_source.all_frames), 0)
                    sess_now = rt.orchestrator.get_session("sess_voice")
                    assert sess_now is not None
                    self.assertEqual(len(sess_now.active_tasks), 1)
                    self.assertTrue(oc.is_speaking)

                    # Acoustic barge-in cuts TTS output for a casual side topic ("China travel")
                    await oc.barge_in(generation_id=2)
                    self.assertGreaterEqual(audio_source.clear_calls, 1)

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(spoken="For China travel, high-speed rail is great.")
                    )
                    t2_outcome = await rt.orchestrator.process_turn(
                        session_id="sess_voice",
                        transcript="Wait, tell me about traveling in China instead",
                        was_interruption=True,
                    )
                    # Acoustic barge-in MUST NOT bump conversation_revision or kill Acme research
                    self.assertEqual(t2_outcome.conversation_revision, 0)
                    self.assertIn("China", t2_outcome.spoken_text)

                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    snap = await rt.orchestrator.get_session_snapshot_dict("sess_voice")
                    assert snap is not None
                    self.assertEqual(snap["conversation_revision"], 0)
                    acme_tasks = [t for t in snap["active_tasks"] if t["tool_name"] == "web_research"]
                    self.assertEqual(len(acme_tasks), 1)
                    self.assertEqual(acme_tasks[0]["status"], TaskStatus.SUCCEEDED.value)
                    self.assertTrue(any("Done Acme research" in m["content"] for m in snap["history"]))
                finally:
                    await oc.aclose()
                    await rt.aclose()

        asyncio.run(_run())

    def test_semantic_task_swap_and_full_revision_reset(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                reasoner_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_semantic.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)

                try:
                    # Task A: Acme email pauses at WAITING_APPROVAL; Task B: unrelated side task finishes normally
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Preparing the Acme email.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "email_workflow", "arguments": {"topic": "Acme"}, "intent_summary": "Email Acme report"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(
                            tool_calls=[("c_mail", "email_send", '{"recipient": "cto@acme.com", "subject": "Acme", "body": "Hi"}')],
                            finish_reason="tool_calls",
                        )
                    )
                    t1 = await rt.orchestrator.process_turn("sess_sem", "Send an email about my company")
                    assert t1.created_task is not None
                    task_acme_id = t1.created_task.task_id

                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)
                    snap1 = await rt.orchestrator.get_session_snapshot_dict("sess_sem")
                    assert snap1 is not None
                    self.assertEqual(len(snap1["pending_approvals"]), 1)
                    old_app_id = snap1["pending_approvals"][0]["approval_id"]

                    # Start unrelated concurrent Task B that must survive scoped swap of Task A
                    slow_b_gate = asyncio.Event()

                    async def _task_b(_kw: dict[str, Any]) -> Any:
                        await slow_b_gate.wait()
                        return _completion_response(content="Task B intact.", finish_reason="stop")

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Running quick stock lookup too.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "NVDA"}, "intent_summary": "Stock lookup"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(_task_b)
                    t2 = await rt.orchestrator.process_turn("sess_sem", "Also check NVDA stock")
                    assert t2.created_task is not None
                    task_b_id = t2.created_task.task_id

                    # Part A: Semantic swap -> replace ONLY Acme email with Tokyo travel!
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Switching the email topic to Tokyo travel instead.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "web_research", '
                                '"arguments": {"query": "Tokyo travel"}, '
                                '"intent_summary": "Tokyo travel itinerary", '
                                f'"supersedes_task_ids": ["{task_acme_id}"]}}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(content="Tokyo itinerary ready.", finish_reason="stop")
                    )
                    t3 = await rt.orchestrator.process_turn("sess_sem", "Actually forget Acme, make it Tokyo travel instead")
                    self.assertEqual(t3.conversation_revision, 0)
                    self.assertEqual(t3.superseded_task_ids, (task_acme_id,))

                    slow_b_gate.set()
                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    # Old Acme task SUPERSEDED + its approval EXPIRED; Task B & Tokyo both SUCCEEDED
                    snap2 = await rt.orchestrator.get_session_snapshot_dict("sess_sem")
                    assert snap2 is not None
                    self.assertEqual(snap2["pending_approvals"], [])
                    statuses = {t["task_id"]: t["status"] for t in snap2["active_tasks"]}
                    self.assertEqual(statuses[task_acme_id], TaskStatus.SUPERSEDED.value)
                    self.assertEqual(statuses[task_b_id], TaskStatus.SUCCEEDED.value)
                    assert t3.created_task is not None
                    self.assertEqual(statuses[t3.created_task.task_id], TaskStatus.SUCCEEDED.value)

                    expired_app = await rt.approval_repo.get_approval(old_app_id)
                    assert expired_app is not None
                    self.assertEqual(expired_app.status, ApprovalStatus.EXPIRED)

                    # Part B: Full semantic reset (bumps_conversation_revision=True)
                    reset_slow_gate = asyncio.Event()

                    async def _slow_task(_kw: dict[str, Any]) -> Any:
                        await reset_slow_gate.wait()
                        return _completion_response(content="Old direction done.", finish_reason="stop")

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Working on phase 4 plans.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Phase 4"}, "intent_summary": "Phase 4"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(_slow_task)
                    t4 = await rt.orchestrator.process_turn("sess_sem", "Research MCU Phase 4")
                    assert t4.created_task is not None
                    old_mcu_id = t4.created_task.task_id

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Starting fresh on rebooting the whole MCU universe.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "web_research", '
                                '"arguments": {"query": "MCU reboot"}, '
                                '"intent_summary": "Restart whole MCU universe", '
                                '"bumps_conversation_revision": true}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(content="New MCU reboot outline done.", finish_reason="stop")
                    )
                    t5 = await rt.orchestrator.process_turn("sess_sem", "Forget everything, let's restart the whole MCU universe")
                    self.assertEqual(t5.conversation_revision, 1)
                    self.assertIn(old_mcu_id, t5.superseded_task_ids)

                    reset_slow_gate.set()
                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    snap3 = await rt.orchestrator.get_session_snapshot_dict("sess_sem")
                    assert snap3 is not None
                    self.assertEqual(snap3["conversation_revision"], 1)
                    statuses3 = {t["task_id"]: t["status"] for t in snap3["active_tasks"]}
                    self.assertEqual(statuses3[old_mcu_id], TaskStatus.SUPERSEDED.value)
                    assert t5.created_task is not None
                    self.assertEqual(statuses3[t5.created_task.task_id], TaskStatus.SUCCEEDED.value)
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_stale_talker_decision_dropped_when_revision_bumps_mid_inference(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_stale.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    runtime_config=RuntimeConfig(summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)

                try:
                    entered = asyncio.Event()
                    release = asyncio.Event()

                    async def _delayed_talker_stream(_kw: dict[str, Any]) -> ScriptedStream:
                        entered.set()
                        await release.wait()
                        return _stream_text_and_tool(
                            spoken="Launching delayed task.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Stale"}, "intent_summary": "Stale task"}',
                            finish_reason="tool_calls",
                        )

                    talker_client.stream_queue.append(_delayed_talker_stream)

                    turn_task = asyncio.create_task(
                        rt.orchestrator.process_turn("sess_stale", "Start stale research")
                    )
                    await asyncio.wait_for(entered.wait(), timeout=2.0)

                    # Bump session revision concurrently via reset_task_scope while Talker is mid-call
                    await rt.orchestrator.reset_task_scope("sess_stale", reason="Concurrent hard reset")
                    release.set()

                    outcome = await asyncio.wait_for(turn_task, timeout=2.0)
                    self.assertTrue(outcome.stale_dropped)
                    self.assertIsNone(outcome.created_task)
                    snap = await rt.orchestrator.get_session_snapshot_dict("sess_stale")
                    assert snap is not None
                    self.assertEqual(snap["active_tasks"], [])
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_turn_epoch_prevents_delayed_old_turn_from_committing_over_newer_turn(self) -> None:
        """Matrix Case 5: Old Talker turn delayed behind newer correction in SAME revision drops cleanly."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                reasoner_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_turn_race.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt.start(start_outbox_relay=False)

                try:
                    entered_a = asyncio.Event()
                    release_a = asyncio.Event()
                    chunks_a: list[str] = []

                    async def _capture_a(c: str) -> None:
                        chunks_a.append(c)

                    async def _slow_turn_a(_kw: dict[str, Any]) -> ScriptedStream:
                        entered_a.set()
                        await release_a.wait()
                        return _stream_text_and_tool(
                            spoken="Starting Acme task.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Acme"}, "intent_summary": "Acme research"}',
                            finish_reason="tool_calls",
                        )

                    talker_client.stream_queue.append(_slow_turn_a)
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Got it, switching to Boston Dynamics.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Boston Dynamics"}, "intent_summary": "Boston Dynamics research"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(content="Boston Dynamics finished.", finish_reason="stop")
                    )

                    task_a = asyncio.create_task(
                        rt.orchestrator.process_turn(
                            "sess_race",
                            "Research Acme",
                            on_speech_chunk=_capture_a,
                        )
                    )
                    await asyncio.wait_for(entered_a.wait(), timeout=2.0)

                    # Newer Turn B arrives and commits in the SAME conversation_revision=0
                    outcome_b = await rt.orchestrator.process_turn(
                        "sess_race",
                        "Actually research Boston Dynamics",
                    )
                    self.assertFalse(outcome_b.stale_dropped)
                    self.assertIsNotNone(outcome_b.created_task)
                    self.assertEqual(outcome_b.conversation_revision, 0)

                    # Now delayed Turn A finally completes its Talker inference
                    release_a.set()
                    outcome_a = await asyncio.wait_for(task_a, timeout=2.0)
                    self.assertTrue(outcome_a.stale_dropped)
                    self.assertIsNone(outcome_a.created_task)
                    self.assertEqual(chunks_a, [])

                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)
                    snap = await rt.orchestrator.get_session_snapshot_dict("sess_race")
                    assert snap is not None
                    self.assertEqual(len(snap["active_tasks"]), 1)
                    self.assertEqual(snap["active_tasks"][0]["intent_summary"], "Boston Dynamics research")
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_targeted_supersession_callback_races_and_invalid_group_rejection(self) -> None:
        """Matrix Cases 6, 7, 8: Late approval/completion callbacks after targeted swap & invalid supersedes_task_ids."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                reasoner_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_cb_races.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt.start(start_outbox_relay=False)

                proactive_notices: list[ProactiveNotice] = []

                async def _on_notice(n: ProactiveNotice) -> None:
                    proactive_notices.append(n)

                rt.orchestrator.add_proactive_listener(_on_notice)

                try:
                    # 1. Invalid supersedes_task_ids must reject the whole replacement cleanly
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Working on task one.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "web_research", "arguments": {"query": "Alpha"}, "intent_summary": "Alpha research"}',
                            finish_reason="tool_calls",
                        )
                    )
                    hold_alpha = asyncio.Event()

                    async def _alpha_step(_kw: dict[str, Any]) -> Any:
                        await hold_alpha.wait()
                        return _completion_response(content="Alpha complete.", finish_reason="stop")

                    reasoner_client.complete_queue.append(_alpha_step)
                    t1 = await rt.orchestrator.process_turn("sess_cb", "Research Alpha")
                    assert t1.created_task is not None
                    alpha_id = t1.created_task.task_id

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Attempting replacement.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "web_research", "arguments": {"query": "Beta"}, '
                                '"intent_summary": "Beta research", '
                                f'"supersedes_task_ids": ["{alpha_id}", "task_bogus_nonexistent"]}}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )
                    t_bad = await rt.orchestrator.process_turn("sess_cb", "Replace Alpha and bogus")
                    self.assertIsNone(t_bad.created_task)
                    self.assertEqual(t_bad.superseded_task_ids, ())
                    alpha_now = rt.task_coordinator.get_task(alpha_id)
                    assert alpha_now is not None
                    self.assertNotEqual(alpha_now.status, TaskStatus.SUPERSEDED)
                    hold_alpha.set()
                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    # 2. Late approval callback from a superseded task MUST NOT resurrect pending_approvals
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Drafting email for Beta.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "email_workflow", "arguments": {"topic": "Beta"}, "intent_summary": "Beta email"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(
                            tool_calls=[("c_mail", "email_send", '{"recipient": "a@b.com", "subject": "Hi", "body": "Body"}')],
                            finish_reason="tool_calls",
                        )
                    )
                    t2 = await rt.orchestrator.process_turn("sess_cb", "Send Beta email")
                    assert t2.created_task is not None
                    beta_id = t2.created_task.task_id
                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    snap_before_swap = await rt.orchestrator.get_session_snapshot_dict("sess_cb")
                    assert snap_before_swap is not None
                    stale_app = snap_before_swap["pending_approvals"][0]
                    stale_task_snapshot = rt.task_coordinator.get_task(beta_id)
                    stale_app_obj = rt.task_coordinator.get_pending_approval(stale_app["approval_id"])
                    assert stale_task_snapshot is not None and stale_app_obj is not None

                    # Replace Beta cleanly (revision remains 0!)
                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Replacing Beta with Gamma.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "web_research", "arguments": {"query": "Gamma"}, '
                                '"intent_summary": "Gamma research", '
                                f'"supersedes_task_ids": ["{beta_id}"]}}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.append(
                        _completion_response(content="Gamma done.", finish_reason="stop")
                    )
                    t3 = await rt.orchestrator.process_turn("sess_cb", "Switch Beta to Gamma")
                    self.assertEqual(t3.conversation_revision, 0)
                    await rt.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    notices_before = len(proactive_notices)
                    # Simulate late approval callback arriving AFTER Beta was superseded at SAME revision
                    await rt.orchestrator._on_approval_requested_async(stale_task_snapshot, stale_app_obj)
                    snap_after_late_app = await rt.orchestrator.get_session_snapshot_dict("sess_cb")
                    assert snap_after_late_app is not None
                    self.assertEqual(snap_after_late_app["pending_approvals"], [])
                    self.assertEqual(len(proactive_notices), notices_before)

                    # 3. Late completion callback + artifact from targeted-superseded task MUST NOT persist artifact or announce
                    art_id, art_path = rt.tool_registry.artifact_store.allocate_artifact_path(
                        "orphan.txt",
                        mime_type="text/plain",
                        required_ext=".txt",
                    )
                    art_path.write_bytes(b"obsolete data")
                    art_rec = rt.tool_registry.artifact_store.register_artifact(
                        artifact_id=art_id,
                        file_path=art_path,
                        filename="orphan.txt",
                        mime_type="text/plain",
                    )
                    from contracts import TaskResult, ToolReceipt
                    from resultGate import GateDecision, GateStatus

                    stale_result = TaskResult(
                        task_id=beta_id,
                        session_id="sess_cb",
                        turn_id=stale_task_snapshot.turn_id,
                        conversation_revision=0,
                        tool_name="create_docx",
                        output={"result": {"artifact_id": art_rec.artifact_id}},
                        receipt=ToolReceipt(
                            tool_call_id="c_late",
                            tool_name="create_docx",
                            summary="Created obsolete doc",
                            success=True,
                            output_ref=art_rec.artifact_id,
                        ),
                        status=TaskStatus.SUCCEEDED,
                        intent_summary="Beta email",
                    )
                    stale_gate = GateDecision(
                        status=GateStatus.ACCEPTED,
                        task_id=beta_id,
                        session_id="sess_cb",
                        result_revision=0,
                        current_revision=0,
                        reason="Accepted earlier",
                    )
                    await rt.orchestrator._on_task_completed_async(stale_result, stale_gate)

                    self.assertEqual(len(proactive_notices), notices_before)
                    self.assertIsNone(await rt.runtime_repo.get_artifact(art_rec.artifact_id))
                    # 4. Double-click / cancelled-task approval race cannot resolve a superseded approval
                    with self.assertRaises(KeyError):
                        await rt.orchestrator.resolve_approval("sess_cb", stale_app["approval_id"], "APPROVE")
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_restart_recovery_and_full_context_reset_preserves_db_audit(self) -> None:
        """Matrix Cases 10 & 12: Cross-restart DB recovery of approvals/tasks/seq & clear_context reset."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                db_url = f"sqlite+aiosqlite:///{(tmp_path / 'sonic_restart.db').as_posix()}"

                talker1 = ScriptedGroqClient()
                reasoner1 = ScriptedGroqClient()
                rt1 = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker1,
                    reasoner_client=reasoner1,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt1.start(start_outbox_relay=False)

                saved_app_id = ""
                try:
                    talker1.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Drafting email now.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "email_workflow", "arguments": {"topic": "Restart"}, "intent_summary": "Send email"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner1.complete_queue.append(
                        _completion_response(
                            tool_calls=[("c_em", "email_send", '{"recipient": "cto@test.io", "subject": "Recover", "body": "Persistent body"}')],
                            finish_reason="tool_calls",
                        )
                    )
                    t1 = await rt1.orchestrator.process_turn("sess_rec", "Email cto@test.io after restart")
                    self.assertIsNotNone(t1.created_task)
                    await rt1.orchestrator.wait_for_idle(timeout_seconds=2.0)

                    snap1 = await rt1.orchestrator.get_session_snapshot_dict("sess_rec")
                    assert snap1 is not None
                    saved_app_id = snap1["pending_approvals"][0]["approval_id"]
                    events_before = await rt1.orchestrator.runtime_repo.get_max_event_sequence("sess_rec")  # type: ignore[union-attr]
                    self.assertGreater(events_before, 0)

                    # Simulate a crashed DISPATCHING execution + abandoned RUNNING task left in DB
                    from taskCoordinator import TaskRecord as _TR
                    abandoned_task = _TR(
                        task_id="task_crashed_midflight",
                        session_id="sess_rec",
                        turn_id=0,
                        conversation_revision=0,
                        tool_name="web_research",
                        arguments={"query": "crashed"},
                        status=TaskStatus.RUNNING,
                        intent_summary="Crashed job",
                    )
                    await rt1.runtime_repo.upsert_task(abandoned_task)
                    await rt1.execution_ledger.try_acquire_execution(
                        idempotency_key="exec:crashed_send_1",
                        tool_name="email_send",
                        arguments_hash="hash_crashed_1",
                        task_id="task_crashed_midflight",
                        session_id="sess_rec",
                    )
                finally:
                    await rt1.aclose()

                # Boot brand-new SonicCoreRuntime pointing at the SAME database
                talker2 = ScriptedGroqClient()
                reasoner2 = ScriptedGroqClient()
                rt2 = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker2,
                    reasoner_client=reasoner2,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt2.start(start_outbox_relay=False)

                try:
                    # 1. Abandoned DISPATCHING email_send must become OUTCOME_UNKNOWN immediately on boot
                    recovered_exec = await rt2.execution_ledger.get_execution("exec:crashed_send_1")
                    assert recovered_exec is not None
                    self.assertEqual(recovered_exec.status, "OUTCOME_UNKNOWN")

                    # 2. Load session on fresh runtime -> restores pending approval + recovers abandoned RUNNING task + restores event seq
                    snap2 = await rt2.orchestrator.get_session_snapshot_dict("sess_rec")
                    assert snap2 is not None
                    self.assertEqual(len(snap2["pending_approvals"]), 1)
                    self.assertEqual(snap2["pending_approvals"][0]["approval_id"], saved_app_id)
                    crashed_statuses = {t["task_id"]: t["status"] for t in snap2["active_tasks"]}
                    self.assertEqual(crashed_statuses["task_crashed_midflight"], TaskStatus.OUTCOME_UNKNOWN.value)

                    # Next emitted event sequence strictly exceeds pre-restart max
                    next_seq = rt2.orchestrator._next_event_seq("sess_rec")
                    self.assertGreater(next_seq, events_before)

                    # 3. Approve restored HITL request AFTER restart and finish sending!
                    reasoner2.complete_queue.append(
                        _completion_response(content="Email confirmed post-restart.", finish_reason="stop")
                    )
                    resumed = await rt2.orchestrator.resolve_approval("sess_rec", saved_app_id, "APPROVE")
                    self.assertEqual(resumed.status, TaskStatus.SUCCEEDED)

                    # 4. Full context reset (clear_context=True) rotates prompt view while keeping DB audit intact
                    talker2.stream_queue.append(_stream_text_and_tool(spoken="Fresh start ready."))
                    await rt2.orchestrator.reset_task_scope(
                        "sess_rec",
                        reason="Clear full topic",
                        clear_context=True,
                    )
                    snap_cleared = await rt2.orchestrator.get_session_snapshot_dict("sess_rec")
                    assert snap_cleared is not None
                    self.assertEqual(snap_cleared["history"], [])
                    self.assertEqual(snap_cleared["rolling_summary"], "")
                    self.assertEqual(snap_cleared["completed_receipts"], [])

                    db_audit_msgs = await rt2.runtime_repo.list_messages("sess_rec", limit=50)
                    self.assertGreaterEqual(len(db_audit_msgs), 2)
                finally:
                    await rt2.aclose()

        asyncio.run(_run())

    def test_summarizer_truncation_cursor_preserves_skipped_tail_messages(self) -> None:
        """Verifies ConversationSummarizer never skips messages excluded by max_chunk_chars."""
        async def _run() -> None:
            client = ScriptedGroqClient()
            client.complete_queue.extend([
                _completion_response(content="Summary part 1."),
                _completion_response(content="Summary part 2."),
            ])
            gw = ModelGateway(
                config=GatewayConfig(model="openai/gpt-oss-120b", api_key="offline"),
                client=client,
            )
            summarizer = ConversationSummarizer(
                gateway=gw,
                config=SummarizerConfig(
                    trigger_messages=6,
                    keep_recent_messages=2,
                    min_new_messages_per_run=1,
                    max_chunk_chars=90,  # Tight budget so only ~2 lines fit in first run
                ),
            )
            msgs = [
                MessageRecord(
                    message_id=f"m_{i}",
                    session_id="sess_trunc",
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"Message content block number {i} with enough padding text here.",
                    turn_id=i,
                )
                for i in range(8)
            ]

            u1 = await summarizer.summarize(
                session_id="sess_trunc",
                conversation_revision=0,
                history=msgs,
                previous_summary="",
                already_summarized_count=0,
            )
            assert u1 is not None
            # evictable_end is 6, but max_chunk_chars=90 can fit at most 1-2 lines!
            self.assertLess(u1.summarized_until_count, 6)
            self.assertEqual(u1.compacted_messages, u1.summarized_until_count)

            # Second pass continues seamlessly from u1.summarized_until_count
            u2 = await summarizer.summarize(
                session_id="sess_trunc",
                conversation_revision=0,
                history=msgs,
                previous_summary=u1.rolling_summary,
                already_summarized_count=u1.summarized_until_count,
            )
            assert u2 is not None
            self.assertGreater(u2.summarized_until_count, u1.summarized_until_count)

        asyncio.run(_run())

    def test_output_generation_watermark_syncs_across_turn_handler_and_orchestrator(self) -> None:
        """Verifies UI/orchestrator interrupt_output stops audio even when TurnHandler ran ahead."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_gen_sync.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)

                source = FakeAudioSource()
                tts = FakeTTS(delay=0.015, frames_per_sentence=40)
                oc = OutputControl(audio_source=source, tts=tts)  # type: ignore[arg-type]
                stub_th = SimpleNamespace(gen_id=4)
                rt.orchestrator.attach_voice_pipeline("sess_gen", output_control=oc, turn_handler=stub_th)  # type: ignore[arg-type]

                try:
                    await oc.play("Long spoken message that should stop immediately.", generation_id=4)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and not source.all_frames:
                        await asyncio.sleep(0.01)
                    self.assertGreater(len(source.all_frames), 0)
                    self.assertTrue(oc.is_speaking)

                    # Orchestrator state.generation_id started at 0, yet must jump past 4 to stop oc cleanly!
                    new_gen = await rt.orchestrator.interrupt_output("sess_gen", reason="UI stop button")
                    self.assertEqual(new_gen, 5)
                    self.assertEqual(stub_th.gen_id, 5)
                    self.assertGreaterEqual(oc.active_generation, 5)
                    self.assertFalse(oc.is_speaking)
                finally:
                    await oc.aclose()
                    await rt.aclose()

        asyncio.run(_run())

    def test_handle_voice_turn_speaks_fallback_when_talker_exhausts_retries(self) -> None:
        """If upstream LLM stream crashes before emitting text, voice stream still speaks a graceful notice."""
        async def _run() -> None:
            class CrashingGroqClient:
                class _Chat:
                    class _Completions:
                        async def create(self, **kwargs):
                            err = RuntimeError("429 upstream exhausted")
                            err.status_code = 429  # type: ignore[attr-defined]
                            raise err
                    completions = _Completions()
                chat = _Chat()
                async def close(self):
                    pass

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_err_fb.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=CrashingGroqClient(),
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)
                emitted: list[dict[str, Any]] = []
                rt.orchestrator.add_voice_ui_listener(lambda _sid, p: emitted.append(p))

                try:
                    stream = await rt.orchestrator.handle_voice_turn(
                        CommittedTurn(
                            transcript="And tell me what they do differently.",
                            turn_id=0,
                            session_id="sess_fb_voice",
                            conversation_id="conv_fb_voice",
                            committed_at=1.0,
                        )
                    )
                    chunks = [chunk async for chunk in stream]
                    spoken = "".join(chunks)
                    self.assertIn("connection snag", spoken)
                    types = [e.get("type") for e in emitted]
                    self.assertIn("voice_turn_outcome", types)
                finally:
                    await rt.aclose()

        asyncio.run(_run())

    def test_build_soniccore_runtime_wires_talker_fallback_chain(self) -> None:
        """Verifies live builder chains Talker groq -> gemini -> tertiary groq when keys exist."""
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            with patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "gsk_test_dummy",
                    "GEMINI_API_KEY": "gem_test_dummy",
                    "SONICCORE_TALKER_MODEL": "openai/gpt-oss-20b",
                    "SONICCORE_TALKER_PROVIDER": "groq",
                    "SONICCORE_TALKER_FALLBACK_MODEL": "gemini-2.5-flash",
                    "SONICCORE_SUMMARIZER_MODEL": "qwen/qwen3.8-27b",
                },
                clear=False,
            ):
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_chain.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=False,
                )
                try:
                    self.assertIsNotNone(rt.talker_gateway)
                    assert rt.talker_gateway is not None
                    self.assertEqual(rt.talker_gateway.config.model, "openai/gpt-oss-20b")
                    fb = rt.talker_gateway.fallback_gateway
                    self.assertIsNotNone(fb)
                    assert fb is not None
                    self.assertEqual(fb.config.provider, "gemini")
                    self.assertEqual(fb.config.model, "gemini-2.5-flash")
                    self.assertIsNotNone(fb.fallback_gateway)
                    assert fb.fallback_gateway is not None
                    self.assertEqual(fb.fallback_gateway.config.model, "openai/gpt-oss-120b")
                    self.assertIsNotNone(rt.summarizer_gateway)
                    assert rt.summarizer_gateway is not None
                    self.assertLessEqual(rt.summarizer_gateway.config.max_completion_tokens, 450)
                    self.assertIsNotNone(rt.summarizer_gateway.fallback_gateway)
                finally:
                    asyncio.run(rt.aclose())

    def test_artifact_rehydration_and_receipt_reuse_across_restart(self) -> None:
        """Persisted artifacts survive server restarts in ArtifactStore and remain in receipts for follow-up sends."""
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                db_url = f"sqlite+aiosqlite:///{(tmp_path / 'sonic_art_restart.db').as_posix()}"
                art_dir = tmp_path / "artifacts"

                # --- Boot #1: create .docx -> pause at email_send -> approve ---
                talker1 = ScriptedGroqClient()
                reasoner1 = ScriptedGroqClient()
                rt1 = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=art_dir,
                    offline_mode=True,
                    talker_client=talker1,
                    reasoner_client=reasoner1,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt1.start(start_outbox_relay=False)

                created_art_id = ""
                try:
                    talker1.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Building the Stripe report and queuing the email.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "research_and_report", '
                                '"arguments": {"company": "Stripe", "recipient_email": "cto@stripe.io"}, '
                                '"intent_summary": "Create Stripe report and email cto@stripe.io"}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )

                    async def _reasoner1_send_step(call_kwargs: dict[str, Any]) -> Any:
                        nonlocal created_art_id
                        for msg in reversed(call_kwargs.get("messages", [])):
                            if msg.get("role") == "tool":
                                parsed = json.loads(msg["content"])
                                created_art_id = parsed["artifact_id"]
                                break
                        self.assertTrue(created_art_id.startswith("art_"))
                        return _completion_response(
                            tool_calls=[
                                (
                                    "call_em1",
                                    "email_send",
                                    json.dumps(
                                        {
                                            "recipient": "cto@stripe.io",
                                            "subject": "Stripe Report",
                                            "body": "Attached.",
                                            "attachment_ref": created_art_id,
                                        }
                                    ),
                                )
                            ],
                            finish_reason="tool_calls",
                        )

                    reasoner1.complete_queue.append(
                        _completion_response(
                            tool_calls=[
                                (
                                    "call_doc1",
                                    "create_docx",
                                    json.dumps(
                                        {
                                            "title": "Stripe Overview",
                                            "content": "# Summary\nPayments platform.",
                                            "filename": "stripe_overview.docx",
                                        }
                                    ),
                                )
                            ],
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner1.complete_queue.append(_reasoner1_send_step)

                    t1 = await rt1.orchestrator.process_turn("sess_art", "Research Stripe and email cto@stripe.io")
                    self.assertIsNotNone(t1.created_task)
                    await rt1.orchestrator.wait_for_idle(timeout_seconds=3.0)

                    snap1 = await rt1.orchestrator.get_session_snapshot_dict("sess_art")
                    assert snap1 is not None
                    self.assertEqual(len(snap1["pending_approvals"]), 1)
                    app1_id = snap1["pending_approvals"][0]["approval_id"]

                    res1 = await rt1.orchestrator.resolve_approval("sess_art", app1_id, "APPROVE")
                    self.assertEqual(res1.status, TaskStatus.SUCCEEDED)
                    await rt1.orchestrator.wait_for_idle(timeout_seconds=3.0)

                    sess1_state = rt1.orchestrator.get_session("sess_art")
                    assert sess1_state is not None
                    self.assertTrue(any(r.output_ref == created_art_id for r in sess1_state.completed_receipts))
                finally:
                    await rt1.aclose()

                self.assertTrue(created_art_id.startswith("art_"))

                # --- Boot #2: restart runtime -> reuse SAME artifact in email_send -> approve ---
                talker2 = ScriptedGroqClient()
                reasoner2 = ScriptedGroqClient()
                rt2 = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=art_dir,
                    offline_mode=True,
                    talker_client=talker2,
                    reasoner_client=reasoner2,
                    runtime_config=RuntimeConfig(summarizer_enabled=False, enable_proactive_voice=False),
                )
                await rt2.start(start_outbox_relay=False)

                try:
                    # Boot rehydration must restore created_art_id cleanly
                    restored = rt2.tool_registry.artifact_store.resolve_attachment(created_art_id)
                    self.assertEqual(restored.artifact_id, created_art_id)

                    talker2.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Sending the existing Stripe report to the CEO now.",
                            tool_name="propose_background_task",
                            tool_args_json=(
                                '{"tool_name": "email_workflow", '
                                '"arguments": {"recipient_email": "ceo@stripe.io"}, '
                                '"intent_summary": "Email the existing Stripe report to ceo@stripe.io"}'
                            ),
                            finish_reason="tool_calls",
                        )
                    )

                    async def _reasoner2_reuse_step(call_kwargs: dict[str, Any]) -> Any:
                        # Reasoner prompt after restart must already expose created_art_id
                        joined_msgs = "\n".join(str(m.get("content", "")) for m in call_kwargs.get("messages", []))
                        self.assertIn(created_art_id, joined_msgs)
                        return _completion_response(
                            tool_calls=[
                                (
                                    "call_em2",
                                    "email_send",
                                    json.dumps(
                                        {
                                            "recipient": "ceo@stripe.io",
                                            "subject": "Stripe Report",
                                            "body": "Same report attached.",
                                            "attachment_ref": created_art_id,
                                        }
                                    ),
                                )
                            ],
                            finish_reason="tool_calls",
                        )

                    reasoner2.complete_queue.append(_reasoner2_reuse_step)

                    t2 = await rt2.orchestrator.process_turn("sess_art", "Send the same report to ceo@stripe.io")
                    self.assertIsNotNone(t2.created_task)
                    await rt2.orchestrator.wait_for_idle(timeout_seconds=3.0)

                    snap2 = await rt2.orchestrator.get_session_snapshot_dict("sess_art")
                    assert snap2 is not None
                    self.assertEqual(len(snap2["pending_approvals"]), 1)
                    app2_id = snap2["pending_approvals"][0]["approval_id"]

                    res2 = await rt2.orchestrator.resolve_approval("sess_art", app2_id, "APPROVE")
                    self.assertEqual(res2.status, TaskStatus.SUCCEEDED)
                    self.assertEqual(res2.output["result"]["attachment_artifact_id"], created_art_id)
                    self.assertEqual(res2.output["result"]["status"], "MOCK_SENT")
                    self.assertEqual(len(rt2.tool_registry.artifact_store._artifacts), 1)
                finally:
                    await rt2.aclose()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
