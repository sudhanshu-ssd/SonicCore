"""
test_stage7_server.py — Offline API & WebSocket Integration Tests for Stage 7 server.py.

Uses FastAPI TestClient backed by SQLite + offline runtime wiring (no Groq/Gemini/LiveKit keys
or outbound internet access required).
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch

import docx
from fastapi.testclient import TestClient

from runtimeOrchestrator import RuntimeConfig, build_soniccore_runtime
from server import create_app
from tests.test_stage7_orchestrator import (
    ScriptedGroqClient,
    ScriptedStream,
    _completion_response,
    _stream_text_and_tool,
)


def _make_sample_docx_bytes(text: str) -> bytes:
    document = docx.Document()
    document.add_heading("Uploaded Visitor Spec", level=1)
    document.add_paragraph(text)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


class TestStage7FastAPIServer(unittest.TestCase):
    def test_guest_demo_full_rest_and_websocket_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_url = f"sqlite+aiosqlite:///{(tmp_path / 'sonic_api.db').as_posix()}"
            art_dir = tmp_path / "artifacts"

            talker_client = ScriptedGroqClient()
            reasoner_client = ScriptedGroqClient()

            def _factory():
                rt = build_soniccore_runtime(
                    database_url=db_url,
                    artifact_dir=art_dir,
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False),
                )
                rt.tool_registry.set_mock_search_results(
                    "NovaTech",
                    [{"title": "NovaTech AI", "url": "https://example.com/novatech", "snippet": "Edge AI accelerators."}],
                )
                return rt

            app = create_app(
                outbox_poll_interval=0.05,
                runtime_factory=_factory,
                operator_token="op_test_secret",
            )

            with TestClient(app) as client:
                # 1. Health endpoint
                h_resp = client.get("/health")
                self.assertEqual(h_resp.status_code, 200)
                h_data = h_resp.json()
                self.assertEqual(h_data["status"], "ok")
                self.assertTrue(h_data["outbox_running"])

                # Unauthenticated protected access fails closed
                self.assertEqual(client.get("/api/outbox/dead-letters").status_code, 403)
                self.assertEqual(client.get("/api/sessions/sess_api_1").status_code, 401)

                # 2. Guest session creation (zero login friction -> issues scoped session_token)
                s_resp = client.post("/api/sessions", json={"session_id": "sess_api_1"})
                self.assertEqual(s_resp.status_code, 200)
                s_data = s_resp.json()
                self.assertEqual(s_data["user_id"], "guest_demo_user")
                token = s_data["session_token"]
                self.assertTrue(token)
                auth_headers = {"X-Session-Token": token}

                # Session takeover / clobber attempt for existing session_id must fail
                hijack_resp = client.post(
                    "/api/sessions",
                    json={"session_id": "sess_api_1", "user_id": "attacker"},
                )
                self.assertEqual(hijack_resp.status_code, 403)

                # Create second session to test cross-session isolation
                s2_resp = client.post("/api/sessions", json={"session_id": "sess_api_other"})
                self.assertEqual(s2_resp.status_code, 200)
                other_headers = {"X-Session-Token": s2_resp.json()["session_token"]}
                self.assertEqual(
                    client.get("/api/sessions/sess_api_1", headers=other_headers).status_code,
                    403,
                )

                # 3. Upload BOTH multipart .docx AND verify dangerous extension + session ownership
                docx_bytes = _make_sample_docx_bytes("NovaTech flagship chip delivers 42 TOPS at 5 watts.")
                up_resp = client.post(
                    "/api/knowledge/upload",
                    headers=auth_headers,
                    data={"scope_session_id": "sess_api_1", "title": "NovaTech Hardware Sheet"},
                    files={"file": ("novatech.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
                )
                self.assertEqual(up_resp.status_code, 200, up_resp.text)
                self.assertGreaterEqual(up_resp.json()["chunk_count"], 1)

                # Global KB upload rejected without operator token
                global_up = client.post(
                    "/api/knowledge/upload",
                    headers=auth_headers,
                    json={"title": "Injected", "content": "Bad global text", "scope_session_id": "global"},
                )
                self.assertEqual(global_up.status_code, 403)

                # Verify GET /api/sessions/{id} returns uploaded documents for F5 refresh hydration
                sess_snap = client.get("/api/sessions/sess_api_1", headers=auth_headers)
                self.assertEqual(sess_snap.status_code, 200)
                self.assertTrue(
                    any(d["title"] == "NovaTech Hardware Sheet" for d in sess_snap.json().get("documents", []))
                )

                # Reject dangerous unsupported extension
                bad_up = client.post(
                    "/api/knowledge/upload",
                    headers=auth_headers,
                    data={"scope_session_id": "sess_api_1"},
                    files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
                )
                self.assertEqual(bad_up.status_code, 415)

                # Accept PDF upload via pypdf extraction
                pdf_sample = (
                    b"%PDF-1.4\n"
                    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
                    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
                    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 144]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
                    b"4 0 obj<</Length 69>>stream\n"
                    b"BT /F1 12 Tf 20 80 Td (SonicCore PDF roadmap targets sub-second voice RAG.) Tj ET\n"
                    b"endstream endobj\n"
                    b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
                    b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
                    b"0000000115 00000 n \n0000000241 00000 n \n0000000360 00000 n \n"
                    b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n430\n%%EOF\n"
                )
                pdf_up = client.post(
                    "/api/knowledge/upload",
                    headers=auth_headers,
                    data={"scope_session_id": "sess_api_1", "title": "Future Roadmap PDF"},
                    files={"file": ("future_roadmap.pdf", pdf_sample, "application/pdf")},
                )
                self.assertEqual(pdf_up.status_code, 200, pdf_up.text)
                self.assertGreaterEqual(pdf_up.json()["chunk_count"], 1)

                # Query RAG directly (both .txt/.md and .pdf chunks retrievable)
                q_pdf = client.post(
                    "/api/knowledge/query",
                    headers=auth_headers,
                    json={"query": "Future Roadmap PDF sub-second voice", "session_id": "sess_api_1", "top_k": 2},
                )
                self.assertEqual(q_pdf.status_code, 200)
                self.assertTrue(any("SonicCore PDF roadmap" in p for p in q_pdf.json()["passages"]))

                # Query RAG directly
                q_resp = client.post(
                    "/api/knowledge/query",
                    headers=auth_headers,
                    json={"query": "NovaTech flagship chip", "session_id": "sess_api_1", "top_k": 2},
                )
                self.assertEqual(q_resp.status_code, 200)
                self.assertTrue(any("42 TOPS" in p for p in q_resp.json()["passages"]))

                # 4. Connect X-Ray WebSocket and Interactive Session WebSocket (with session token)
                with client.websocket_connect(f"/ws/xray/sess_api_1?token={token}") as xray_ws:
                    connected_msg = xray_ws.receive_json()
                    self.assertEqual(connected_msg["type"], "xray_connected")

                    talker_client.stream_queue.append(
                        _stream_text_and_tool(
                            spoken="Creating a NovaTech report and preparing the email draft.",
                            tool_name="propose_background_task",
                            tool_args_json='{"tool_name": "research_and_report", "arguments": {"company": "NovaTech", "recipient_email": "founder@novatech.io"}, "intent_summary": "Research NovaTech, build docx, email founder"}',
                            finish_reason="tool_calls",
                        )
                    )
                    reasoner_client.complete_queue.extend([
                        _completion_response(
                            tool_calls=[("tc1", "web_search", '{"query": "NovaTech", "max_results": 1}')],
                            finish_reason="tool_calls",
                        ),
                        _completion_response(
                            tool_calls=[("tc2", "create_docx", '{"filename": "novatech_report.docx", "title": "NovaTech Report", "content": "# Overview\\n42 TOPS at 5W."}')],
                            finish_reason="tool_calls",
                        ),
                    ])

                    async def _step_email(kwargs: dict[str, Any]) -> Any:
                        import json as _json
                        art_id = None
                        for m in reversed(kwargs["messages"]):
                            if m.get("role") == "tool" and "artifact_id" in str(m.get("content", "")):
                                art_id = _json.loads(m["content"])["artifact_id"]
                                break
                        return _completion_response(
                            tool_calls=[("tc3", "email_send", f'{{"recipient": "founder@novatech.io", "subject": "NovaTech Report", "body": "Please review.", "attachment_ref": "{art_id}"}}')],
                            finish_reason="tool_calls",
                        )

                    reasoner_client.complete_queue.append(_step_email)

                    # Submit turn via Interactive Session WebSocket
                    with client.websocket_connect(f"/ws/session/sess_api_1?token={token}") as sess_ws:
                        init_snap = sess_ws.receive_json()
                        self.assertEqual(init_snap["type"], "session_snapshot")

                        sess_ws.send_json({
                            "type": "turn",
                            "transcript": "Research NovaTech, build a Word report, and email founder@novatech.io",
                        })

                        streamed_chunks: list[str] = []
                        outcome_frame = None
                        proactive_frame = None

                        for _ in range(15):
                            frame = sess_ws.receive_json()
                            if frame["type"] == "speech_chunk":
                                streamed_chunks.append(frame["delta"])
                            elif frame["type"] == "turn_outcome":
                                outcome_frame = frame["outcome"]
                            elif frame["type"] == "proactive_notice" and frame["notice_type"] == "APPROVAL_REQUIRED":
                                proactive_frame = frame
                                break

                        self.assertIsNotNone(outcome_frame)
                        self.assertIsNotNone(proactive_frame)
                        self.assertTrue("".join(streamed_chunks).startswith("Creating a NovaTech"))
                        assert proactive_frame is not None
                        app_id = proactive_frame["approval_request"]["approval_id"]
                        art_id = proactive_frame["artifact_id"]
                        self.assertIsNotNone(art_id)

                    # Cross-session download must be rejected; owning session succeeds
                    self.assertEqual(
                        client.get(f"/api/artifacts/{art_id}", headers=other_headers).status_code,
                        403,
                    )

                    # Approve via REST API endpoint
                    app_resp = client.post(
                        f"/api/approvals/{app_id}",
                        headers=auth_headers,
                        json={"session_id": "sess_api_1", "decision": "APPROVE"},
                    )
                    self.assertEqual(app_resp.status_code, 200, app_resp.text)
                    self.assertEqual(app_resp.json()["status"], "SUCCEEDED")

                    # Download generated .docx via contained Artifact endpoint (header & ?token=)
                    dl_resp = client.get(f"/api/artifacts/{art_id}", headers=auth_headers)
                    self.assertEqual(dl_resp.status_code, 200)
                    self.assertIn("wordprocessingml", dl_resp.headers["content-type"])
                    parsed_docx = docx.Document(io.BytesIO(dl_resp.content))
                    self.assertTrue(any("NovaTech Report" in p.text for p in parsed_docx.paragraphs))

                    dl_qs_resp = client.get(f"/api/artifacts/{art_id}?token={token}")
                    self.assertEqual(dl_qs_resp.status_code, 200)
                    self.assertEqual(dl_qs_resp.content, dl_resp.content)

                    # Verify X-Ray WebSocket received full outbox-relayed lifecycle through TASK_SUCCEEDED
                    xray_seen: list[str] = []
                    for _ in range(25):
                        evt = xray_ws.receive_json()
                        if evt.get("source") == "outbox":
                            xray_seen.append(evt["event_type"])
                        if "TASK_SUCCEEDED" in xray_seen:
                            break
                    self.assertIn("MESSAGE_COMMITTED", xray_seen)
                    self.assertIn("TASK_APPROVAL_REQUESTED", xray_seen)
                    self.assertIn("APPROVAL_CLAIMED", xray_seen)
                    self.assertIn("TOOL_EXECUTION_SUCCEEDED", xray_seen)
                    self.assertIn("TASK_SUCCEEDED", xray_seen)

                # Verify persisted runtime events endpoint for page-refresh hydration
                ev_resp = client.get("/api/sessions/sess_api_1/events", headers=auth_headers)
                self.assertEqual(ev_resp.status_code, 200)
                self.assertGreater(ev_resp.json()["count"], 0)

                # Verify LiveKit token endpoint returns 503 cleanly when keys unset
                with patch.dict(
                    os.environ,
                    {"LIVEKIT_URL": "", "LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": ""},
                ):
                    lk_resp = client.post(
                        "/api/livekit/token",
                        headers=auth_headers,
                        json={"session_id": "sess_api_1"},
                    )
                    self.assertEqual(lk_resp.status_code, 503)

                # /interrupt cuts output ONLY without bumping conversation_revision
                int_resp = client.post(
                    "/api/sessions/sess_api_1/interrupt",
                    headers=auth_headers,
                    json={"reason": "Demo output interrupt check"},
                )
                self.assertEqual(int_resp.status_code, 200)
                self.assertEqual(int_resp.json()["conversation_revision"], 0)

                # /reset explicitly bumps conversation_revision and supersedes task scope
                reset_resp = client.post(
                    "/api/sessions/sess_api_1/reset",
                    headers=auth_headers,
                    json={"reason": "Demo full reset check", "clear_context": True},
                )
                self.assertEqual(reset_resp.status_code, 200)
                self.assertEqual(reset_resp.json()["conversation_revision"], 1)

                # Operator endpoint works with operator token
                op_resp = client.get(
                    "/api/outbox/dead-letters",
                    headers={"X-Operator-Token": "op_test_secret"},
                )
                self.assertEqual(op_resp.status_code, 200)

    def test_websocket_nonblocking_interrupt_and_bounded_upload(self) -> None:
        """Matrix Case 11 + streaming upload bound: WS accepts interrupt while a slow turn is running."""
        import asyncio
        from starlette.websockets import WebSocketDisconnect

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            talker_client = ScriptedGroqClient()
            reasoner_client = ScriptedGroqClient()

            def _factory():
                return build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_ws_int.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )

            app = create_app(
                outbox_poll_interval=0.05,
                runtime_factory=_factory,
                operator_token="op_ws_secret",
            )

            with TestClient(app) as client:
                s_resp = client.post("/api/sessions", json={"session_id": "sess_ws_int"})
                self.assertEqual(s_resp.status_code, 200)
                token = s_resp.json()["session_token"]
                auth_headers = {"X-Session-Token": token}

                # Bounded streaming upload rejects >2MB payloads cleanly with 413
                big_payload = b"A" * (2 * 1024 * 1024 + 128)
                oversize_resp = client.post(
                    "/api/knowledge/upload",
                    headers=auth_headers,
                    data={"scope_session_id": "sess_ws_int"},
                    files={"file": ("huge.txt", big_payload, "text/plain")},
                )
                self.assertEqual(oversize_resp.status_code, 413)

                # Global /ws/xray without operator token must close cleanly
                with self.assertRaises((WebSocketDisconnect, Exception)):
                    with client.websocket_connect("/ws/xray") as ws_unauth:
                        ws_unauth.receive_json()

                # Start a slow Talker turn, then interrupt over the SAME WebSocket mid-flight
                entered = threading.Event()
                release = threading.Event()

                async def _slow_talker(_kw: dict[str, Any]) -> ScriptedStream:
                    entered.set()
                    deadline = time.monotonic() + 5.0
                    while not release.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                    return _stream_text_and_tool(spoken="Late stale answer.")

                talker_client.stream_queue.append(_slow_talker)

                with client.websocket_connect(f"/ws/session/sess_ws_int?token={token}") as sess_ws:
                    init = sess_ws.receive_json()
                    self.assertEqual(init["type"], "session_snapshot")

                    sess_ws.send_json({"type": "turn", "transcript": "Tell me a very long story"})
                    self.assertTrue(entered.wait(timeout=2.0))

                    sess_ws.send_json({"type": "interrupt", "reason": "Live WS barge-in"})
                    frames: list[dict[str, Any]] = []
                    for _ in range(5):
                        frame = sess_ws.receive_json()
                        frames.append(frame)
                        if any(f.get("type") == "interrupted" for f in frames) and any(
                            f.get("type") == "turn_outcome" for f in frames
                        ):
                            break

                    self.assertTrue(any(f.get("type") == "interrupted" for f in frames))
                    turn_outcomes = [f["outcome"] for f in frames if f.get("type") == "turn_outcome"]
                    self.assertTrue(len(turn_outcomes) == 1)
                    self.assertTrue(turn_outcomes[0]["stale_dropped"])
                    self.assertEqual(turn_outcomes[0]["conversation_revision"], 0)

                    # Malformed JSON and invalid approval MUST return error frames without closing WS
                    sess_ws.send_text("{not-valid-json")
                    err1 = sess_ws.receive_json()
                    self.assertEqual(err1["type"], "error")

                    sess_ws.send_json({"type": "approval", "approval_id": "missing_app", "decision": "APPROVE"})
                    err2 = sess_ws.receive_json()
                    self.assertEqual(err2["type"], "error")

                    # Socket remains live and accepts valid commands after errors
                    sess_ws.send_json({"type": "cancel_task", "task_id": "nonexistent_t"})
                    ack = sess_ws.receive_json()
                    self.assertEqual(ack["type"], "task_cancelled")
                    self.assertEqual(ack["status"], "NOT_FOUND")

                # Verify since_sequence pagination cursor on /events
                ev_all = client.get("/api/sessions/sess_ws_int/events", headers=auth_headers).json()
                self.assertGreaterEqual(ev_all["count"], 2)
                first_seq = ev_all["events"][0]["sequence"]
                ev_after = client.get(
                    f"/api/sessions/sess_ws_int/events?since_sequence={first_seq}",
                    headers=auth_headers,
                ).json()
                self.assertTrue(all(e["sequence"] > first_seq for e in ev_after["events"]))
                self.assertEqual(ev_after["count"], ev_all["count"] - 1)

    def test_livekit_voice_bridge_lifecycle_and_disconnect(self) -> None:
        import asyncio
        from voiceBridge import LiveKitVoiceBridge
        from tests.test_voice_pipeline import FakeAudioSource, FakeTTS, StubSTT, StubVAD

        class FakeRoom:
            def __init__(self) -> None:
                self.connected_args: tuple[str, str] | None = None
                self.disconnected = False

            async def connect(self, url: str, token: str) -> None:
                self.connected_args = (url, token)

            async def disconnect(self) -> None:
                self.disconnected = True

        class FakeRTC:
            def __init__(self, room: FakeRoom) -> None:
                self.room = room
                self.checked_mic = False
                self.source = FakeAudioSource()
                self._gate = asyncio.Event()

            def check_inbound_mic(self) -> None:
                self.checked_mic = True

            async def setup_outbound(self, track_name: str = "SonicCore Voice"):
                return self.source

            async def mic_audio_stream(self, timeout: float | None = None):
                await self._gate.wait()
                return []

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_vb.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                )
                await rt.start(start_outbox_relay=False)

                bridge = LiveKitVoiceBridge(
                    rt,
                    livekit_url="wss://fake.livekit.cloud",
                    livekit_api_key="lk_test_key",
                    livekit_api_secret="lk_test_secret_very_long_for_jwt_hs256_32bytes",
                    room_factory=FakeRoom,
                    rtc_factory=FakeRTC,
                    stt_factory=StubSTT,
                    tts_factory=FakeTTS,
                    vad_factory=StubVAD,
                )
                self.assertTrue(bridge.is_configured())
                try:
                    rec = await bridge.ensure_session_voice("sess_voice_room")
                    self.assertTrue(rec.rtc_transport.checked_mic)
                    self.assertIsNotNone(rec.room.connected_args)
                    self.assertIn("sess_voice_room", bridge.active_sessions())
                    self.assertIn("sess_voice_room", rt.orchestrator._output_controllers)
                    st_pre = bridge.get_session_voice_status("sess_voice_room")
                    self.assertTrue(st_pre["agent_connected"])
                    self.assertTrue(st_pre["outbound_ready"])
                    self.assertFalse(st_pre["voice_ready"])

                    # Idempotent second call returns existing session
                    rec2 = await bridge.ensure_session_voice("sess_voice_room")
                    self.assertIs(rec, rec2)

                    # Force refresh (e.g. after browser reload / re-join) cleanly replaces prior session without lock deadlock
                    rec3 = await bridge.ensure_session_voice("sess_voice_room", force_refresh=True)
                    self.assertIsNot(rec, rec3)
                    self.assertTrue(rec.room.disconnected)
                    self.assertFalse(rec3.room.disconnected)
                    self.assertIn("sess_voice_room", rt.orchestrator._output_controllers)

                    # Mismatched expected_room must NOT drop the active session
                    self.assertFalse(await bridge.disconnect_session("sess_voice_room", expected_room=rec.room))
                    self.assertIn("sess_voice_room", bridge.active_sessions())

                    await bridge.disconnect_session("sess_voice_room")
                    self.assertTrue(rec3.room.disconnected)
                    self.assertNotIn("sess_voice_room", rt.orchestrator._output_controllers)
                    self.assertFalse(bridge.get_session_voice_status("sess_voice_room")["agent_connected"])
                finally:
                    await bridge.aclose()
                    await rt.aclose()

        asyncio.run(_run())

    def test_stage8_ws_ping_turn_ack_and_auth_close_codes(self) -> None:
        from starlette.websockets import WebSocketDisconnect

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            talker_client = ScriptedGroqClient()
            reasoner_client = ScriptedGroqClient()

            def _factory():
                return build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_s8.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    reasoner_client=reasoner_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )

            app = create_app(
                outbox_poll_interval=0.05,
                runtime_factory=_factory,
                operator_token="op_s8_secret",
            )

            with TestClient(app) as client:
                sa = client.post("/api/sessions", json={"session_id": "sess_s8_a"}).json()
                sb = client.post("/api/sessions", json={"session_id": "sess_s8_b"}).json()
                tok_a = sa["session_token"]
                tok_b = sb["session_token"]

                # Missing token closes WS with 4401; cross-session token closes with 4403
                with self.assertRaises(WebSocketDisconnect) as ctx_4401:
                    with client.websocket_connect("/ws/session/sess_s8_a") as ws_unauth:
                        ws_unauth.receive_json()
                self.assertEqual(ctx_4401.exception.code, 4401)

                with self.assertRaises(WebSocketDisconnect) as ctx_4403:
                    with client.websocket_connect(f"/ws/session/sess_s8_a?token={tok_b}") as ws_cross:
                        ws_cross.receive_json()
                self.assertEqual(ctx_4403.exception.code, 4403)

                # X-Ray WS heartbeat ping/pong
                with client.websocket_connect(f"/ws/xray/sess_s8_a?token={tok_a}") as xray_ws:
                    hello = xray_ws.receive_json()
                    self.assertEqual(hello["type"], "xray_connected")
                    xray_ws.send_json({"type": "ping"})
                    pong = xray_ws.receive_json()
                    self.assertEqual(pong["type"], "pong")
                    self.assertIn("ts", pong)

                # Session WS ping/pong + deterministic client_turn_id -> turn_ack -> turn_outcome
                talker_client.stream_queue.append(
                    _stream_text_and_tool(spoken="Hello from Stage 8.")
                )
                with client.websocket_connect(f"/ws/session/sess_s8_a?token={tok_a}") as sess_ws:
                    init = sess_ws.receive_json()
                    self.assertEqual(init["type"], "session_snapshot")

                    sess_ws.send_json({"type": "ping"})
                    sess_pong = sess_ws.receive_json()
                    self.assertEqual(sess_pong["type"], "pong")

                    sess_ws.send_json(
                        {
                            "type": "turn",
                            "transcript": "Say hello",
                            "client_turn_id": "ct_s8_abc",
                        }
                    )

                    frames: list[dict[str, Any]] = []
                    for _ in range(10):
                        frame = sess_ws.receive_json()
                        frames.append(frame)
                        if frame.get("type") == "turn_outcome":
                            break

                    ack_frames = [f for f in frames if f.get("type") == "turn_ack"]
                    self.assertEqual(len(ack_frames), 1)
                    self.assertEqual(ack_frames[0]["client_turn_id"], "ct_s8_abc")

                    outcomes = [f["outcome"] for f in frames if f.get("type") == "turn_outcome"]
                    self.assertEqual(len(outcomes), 1)
                    self.assertEqual(outcomes[0]["client_turn_id"], "ct_s8_abc")

                snap_after = client.get(
                    "/api/sessions/sess_s8_a",
                    headers={"X-Session-Token": tok_a},
                ).json()
                self.assertIn("ct_s8_abc", snap_after.get("acknowledged_client_turn_ids", []))

    def test_voice_ui_listener_streams_voice_turns_before_outbox_polling(self) -> None:
        import asyncio
        from turnHandler import CommittedTurn

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                talker_client = ScriptedGroqClient()
                talker_client.stream_queue.append(_stream_text_and_tool(spoken="Instant voice text!"))
                rt = build_soniccore_runtime(
                    database_url=f"sqlite+aiosqlite:///{(tmp_path / 'sonic_vui.db').as_posix()}",
                    artifact_dir=tmp_path / "artifacts",
                    offline_mode=True,
                    talker_client=talker_client,
                    runtime_config=RuntimeConfig(enable_proactive_voice=False, summarizer_enabled=False),
                )
                await rt.start(start_outbox_relay=False)
                emitted: list[tuple[str, dict[str, Any]]] = []

                async def _on_ui(sid: str, payload: dict[str, Any]) -> None:
                    emitted.append((sid, payload))

                rt.orchestrator.add_voice_ui_listener(_on_ui)
                try:
                    stream = await rt.orchestrator.handle_voice_turn(
                        CommittedTurn(
                            session_id="sess_vui",
                            conversation_id="sess_vui",
                            turn_id=0,
                            transcript="Hello voice UI",
                            committed_at=0.0,
                        )
                    )
                    collected = [chunk async for chunk in stream]
                    self.assertEqual("".join(collected), "Instant voice text!")
                    # Wait briefly for producer tail to emit voice_turn_outcome
                    for _ in range(50):
                        if any(p.get("type") == "voice_turn_outcome" for _, p in emitted):
                            break
                        await asyncio.sleep(0.01)

                    types = [p.get("type") for _, p in emitted]
                    self.assertEqual(types[0], "voice_message")
                    self.assertIn("speech_chunk", types)
                    self.assertEqual(types[-1], "voice_turn_outcome")
                    self.assertEqual(emitted[0][1]["message"]["content"], "Hello voice UI")
                    self.assertEqual(emitted[-1][1]["outcome"]["message"]["content"], "Instant voice text!")
                finally:
                    await rt.aclose()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
