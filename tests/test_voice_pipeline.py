"""
test_voice_pipeline.py — Offline Unit & Real-Asyncio Tests for TurnHandler, OutputControl, and TTS.

Runs cleanly without Deepgram API keys, Groq API keys, Silero downloads, or LiveKit servers
by mocking/injecting audio transport and synthesis interfaces via dependency injection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, AsyncIterator
import unittest

from outputController import OutputControl
from tts import TTS
from turnHandler import (
    CancelCandidateDeadline,
    InvalidateOutput,
    RequestRuntimeResponse,
    ScheduleCandidateDeadline,
    ScheduleUtteranceFlush,
    StartOutput,
    SttEndOfSpeech,
    SttSpeechStarted,
    SupersedeRuntimeTurn,
    TranscriptFinalized,
    TranscriptUpdated,
    TurnHandler,
    UtteranceFlushExpired,
    VadSpeechStarted,
)


@dataclass(frozen=True)
class FakeAudioFrame:
    text: str
    seq: int


class FakeAudioSource:
    """In-memory stand-in for livekit.rtc.AudioSource."""

    def __init__(self) -> None:
        self.frames: list[FakeAudioFrame] = []
        self.all_captured: list[FakeAudioFrame] = []
        self.queued_duration: float = 0.0
        self.clear_calls: int = 0
        self._seq = 0

    async def capture_frame(self, frame: FakeAudioFrame) -> None:
        await asyncio.sleep(0)
        self._seq += 1
        self.frames.append(frame)
        self.all_captured.append(frame)
        self.queued_duration = len(self.frames) * 0.02

    def clear_queue(self) -> None:
        self.clear_calls += 1
        self.frames.clear()
        self.queued_duration = 0.0


class FakeTTS:
    """Offline async TTS double."""

    def __init__(self, frames_per_sentence: int = 2, delay: float = 0.0) -> None:
        self.calls: list[str] = []
        self.frames_per_sentence = frames_per_sentence
        self.delay = delay
        self.closed = False
        self.prewarmed = False

    async def text_to_audio(self, text: str) -> AsyncIterator[FakeAudioFrame]:
        self.calls.append(text)
        for idx in range(self.frames_per_sentence):
            if self.delay > 0:
                await asyncio.sleep(self.delay)
            else:
                await asyncio.sleep(0)
            yield FakeAudioFrame(text=text, seq=idx)

    async def prewarm(self) -> None:
        self.prewarmed = True

    async def aclose(self) -> None:
        self.closed = True


class StubSTT:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def push_frame(self, frames: Any) -> None:
        pass

    async def listen_for_events(self):
        if False:
            yield None

    async def stop(self) -> None:
        self.stopped = True


class StubVAD:
    def __init__(self) -> None:
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def push_frame(self, frames: Any) -> None:
        pass

    async def listen_events(self):
        if False:
            yield None

    async def close(self) -> None:
        self.closed = True


class TestTurnHandlerStateMachine(unittest.TestCase):
    """Tests TurnHandler normalization, classification, backchannel immunity, and null safety."""

    def _make_handler(self, speaking: bool = False) -> TurnHandler:
        fake_oc = SimpleNamespace(is_speaking=speaking)
        return TurnHandler(
            tts=FakeTTS(),          # type: ignore[arg-type]
            stt=StubSTT(),          # type: ignore[arg-type]
            vad=StubVAD(),          # type: ignore[arg-type]
            output_control=fake_oc, # type: ignore[arg-type]
            rtc_transport=None,
            session_id="sess_voice",
            conversation_id="conv_voice",
        )

    def test_backchannel_and_interrupt_classification(self) -> None:
        th = self._make_handler()
        for phrase in ("Mhmm.", "mm-hmm", "Uh-huh", "yeah", "right"):
            self.assertEqual(th.classify(phrase), "BACKCHANNEL", f"Expected BACKCHANNEL for {phrase!r}")

        for phrase in ("okay", "ok"):
            self.assertEqual(th.classify(phrase), "AMBIGUOUS")

        for phrase in ("stop", "wait a second", "Tell me about Mars instead"):
            self.assertEqual(th.classify(phrase), "INTERRUPT", f"Expected INTERRUPT for {phrase!r}")

    def test_backchannel_finalized_while_speaking_never_hijacks_floor(self) -> None:
        th = self._make_handler(speaking=True)

        # 1. VAD onset while assistant speaking starts candidate deadline
        cmds1 = th.reducer(VadSpeechStarted(output_was_speaking=True))
        self.assertTrue(any(isinstance(c, ScheduleCandidateDeadline) for c in cmds1))
        self.assertTrue(th.active_candidate)

        # 2. Finalized backchannel ("Mhmm.") arrives while speaking
        cmds2 = th.reducer(TranscriptFinalized(text="Mhmm.", output_was_speaking=True))
        # Must cancel deadline, keep speaking (NO InvalidateOutput), and NOT commit a new turn!
        self.assertTrue(any(isinstance(c, CancelCandidateDeadline) for c in cmds2))
        self.assertFalse(any(isinstance(c, InvalidateOutput) for c in cmds2))
        self.assertFalse(any(isinstance(c, RequestRuntimeResponse) for c in cmds2))
        self.assertFalse(th.active_candidate)

    def test_genuine_interruption_finalized_cuts_playback_and_commits_turn(self) -> None:
        th = self._make_handler(speaking=True)
        th.reducer(VadSpeechStarted(output_was_speaking=True))

        # Finalized clause cuts playback immediately, then waits for END_OF_SPEECH before committing.
        cmds1 = th.reducer(TranscriptFinalized(text="Actually research SpaceX instead", output_was_speaking=True))
        self.assertTrue(any(isinstance(c, InvalidateOutput) for c in cmds1))
        self.assertEqual([c for c in cmds1 if isinstance(c, RequestRuntimeResponse)], [])

        cmds2 = th.reducer(SttEndOfSpeech())
        req_cmds = [c for c in cmds2 if isinstance(c, RequestRuntimeResponse)]
        self.assertEqual(len(req_cmds), 1)
        self.assertTrue(req_cmds[0].committedturn.was_interruption)
        self.assertEqual(req_cmds[0].committedturn.transcript, "Actually research SpaceX instead")

    def test_vad_noise_does_not_kill_unplayed_llm_turn_but_stt_speech_does(self) -> None:
        th = self._make_handler(speaking=False)
        # Commit Turn 0 -> LLM is currently thinking (is_committed=True)
        th.reducer(TranscriptFinalized(text="Hello", output_was_speaking=False))
        th.reducer(SttEndOfSpeech())
        self.assertTrue(th.is_committed)

        # Acoustic cough (VAD only) must NOT supersede Turn 0
        vad_cmds = th.reducer(VadSpeechStarted(output_was_speaking=False))
        self.assertFalse(any(isinstance(c, SupersedeRuntimeTurn) for c in vad_cmds))
        self.assertTrue(th.is_committed)

        # Real STT speech onset supersedes Turn 0
        stt_cmds = th.reducer(SttSpeechStarted(output_was_speaking=False))
        self.assertTrue(any(isinstance(c, SupersedeRuntimeTurn) for c in stt_cmds))
        self.assertFalse(th.is_committed)

    def test_long_utterance_buffers_multiple_final_chunks_until_end_of_speech(self) -> None:
        th = self._make_handler(speaking=False)

        # Deepgram emits is_final=true mid-sentence without END_OF_SPEECH: must NOT split!
        c1 = th.reducer(TranscriptFinalized(text="Do a research on OpenAI", output_was_speaking=False))
        self.assertFalse(any(isinstance(c, RequestRuntimeResponse) for c in c1))
        self.assertTrue(any(isinstance(c, ScheduleUtteranceFlush) for c in c1))

        # Active interim words reset fallback flush timer
        c_upd = th.reducer(TranscriptUpdated(text="and make an", output_was_speaking=False))
        self.assertTrue(any(isinstance(c, ScheduleUtteranceFlush) for c in c_upd))

        c2 = th.reducer(TranscriptFinalized(text="and make an Excel sheet.", output_was_speaking=False))
        self.assertFalse(any(isinstance(c, RequestRuntimeResponse) for c in c2))

        c_eos = th.reducer(SttEndOfSpeech())
        reqs = [c for c in c_eos if isinstance(c, RequestRuntimeResponse)]
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0].committedturn.transcript, "Do a research on OpenAI and make an Excel sheet.")

        # Stale fallback seq after SttEndOfSpeech is ignored; fresh seq commits when END_OF_SPEECH absent.
        c3 = th.reducer(TranscriptFinalized(text="Send it now", output_was_speaking=False))
        flush_cmd = next(c for c in c3 if isinstance(c, ScheduleUtteranceFlush))
        self.assertEqual(th.reducer(UtteranceFlushExpired(seq=flush_cmd.seq - 1)), [])
        fallback_cmds = th.reducer(UtteranceFlushExpired(seq=flush_cmd.seq))
        reqs2 = [c for c in fallback_cmds if isinstance(c, RequestRuntimeResponse)]
        self.assertEqual(len(reqs2), 1)
        self.assertEqual(reqs2[0].committedturn.transcript, "Send it now")

    def test_empty_finalized_transcript_ignored(self) -> None:
        th = self._make_handler(speaking=False)
        cmds = th.reducer(TranscriptFinalized(text="   ", output_was_speaking=False))
        self.assertEqual(cmds, [])

    def test_none_oc_and_rtc_are_null_safe(self) -> None:
        async def _run() -> None:
            th = TurnHandler(
                tts=FakeTTS(),          # type: ignore[arg-type]
                stt=StubSTT(),          # type: ignore[arg-type]
                vad=StubVAD(),          # type: ignore[arg-type]
                output_control=None,
                rtc_transport=None,
            )
            th.initialize()
            evt = SimpleNamespace(type="START_OF_SPEECH")
            norm = th.normalize(evt)
            self.assertIsInstance(norm, VadSpeechStarted)
            self.assertFalse(norm.output_was_speaking)  # type: ignore[union-attr]

            # Dispatching InvalidateOutput/StartOutput with _oc=None should not crash
            await th.dispatch(InvalidateOutput(generation_id=1))

            closed = {"done": False}

            class ClosableStream:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    raise StopAsyncIteration

                async def aclose(self) -> None:
                    closed["done"] = True

            await th.dispatch(StartOutput(turn_id=0, generation_id=2, stream=ClosableStream()))
            self.assertTrue(closed["done"])
            await th.aclose()

        asyncio.run(_run())


class TestOutputControlAndTTSAsync(unittest.TestCase):
    """Real asyncio.run tests for OutputControl streaming, generation fencing, and TTS prewarm."""

    def test_output_control_streams_sentences_and_fences_barge_in(self) -> None:
        async def _run() -> None:
            source = FakeAudioSource()
            tts = FakeTTS(frames_per_sentence=20, delay=0.005)
            oc = OutputControl(audio_source=source, tts=tts)  # type: ignore[arg-type]

            async def slow_tokens():
                yield "First sentence here. "
                await asyncio.sleep(0.05)
                yield "Second sentence that should be cut."

            t1 = await oc.play(slow_tokens(), generation_id=1)
            self.assertIsNotNone(t1)
            # Wait deterministically until first sentence begins synthesizing frames
            for _ in range(100):
                if source.all_captured:
                    break
                await asyncio.sleep(0.005)
            self.assertGreater(len(source.all_captured), 0)

            # Barge-in invalidates generation 1 -> generation 2
            await oc.invalidate(generation_id=2)
            self.assertGreaterEqual(source.clear_calls, 1)
            self.assertEqual(len(source.frames), 0)

            # Stale generation 1 must be ignored after invalidation to 2
            stale_task = await oc.play("Stale text.", generation_id=1)
            self.assertIsNone(stale_task)

            # Fresh generation 2 plays cleanly
            t2 = await oc.play("Fresh reply.", generation_id=2)
            self.assertIsNotNone(t2)
            await t2
            self.assertTrue(all(f.text == "Fresh reply." for f in source.frames))
            await oc.aclose()
            self.assertTrue(tts.closed)

        asyncio.run(_run())

    def test_tts_prewarm_wrapper(self) -> None:
        called = {"count": 0}
        stub_inner = SimpleNamespace(
            prewarm=lambda: called.__setitem__("count", called["count"] + 1),
            aclose=lambda: asyncio.sleep(0),
        )
        tts_obj = TTS.__new__(TTS)
        tts_obj._tts = stub_inner
        tts_obj._stopped = False

        asyncio.run(tts_obj.prewarm())
        self.assertEqual(called["count"], 1)

    def test_deepgram_stt_tts_http_session_and_rtc_idempotency(self) -> None:
        from stt import STT
        from rtc import RTCtransport

        class FakeEventRoom:
            def __init__(self) -> None:
                self.handlers: dict[str, list[Any]] = {}

            def on(self, evt: str):
                def _decorator(fn: Any) -> Any:
                    self.handlers.setdefault(evt, []).append(fn)
                    return fn
                return _decorator

        async def _run() -> None:
            stt = STT(api_key="dummy_test_key")
            tts = TTS(api_key="dummy_test_key")
            stt.start()
            await tts.prewarm()
            self.assertIsNotNone(stt._owned_http_session)
            self.assertIsNotNone(tts._owned_http_session)
            await stt.stop()
            await tts.aclose()
            self.assertIsNone(stt._owned_http_session)
            self.assertIsNone(tts._owned_http_session)

            room = FakeEventRoom()
            rtc_t = RTCtransport(room=room)  # type: ignore[arg-type]
            rtc_t.check_inbound_mic()
            rtc_t.check_inbound_mic()
            self.assertEqual(len(room.handlers.get("track_subscribed", [])), 1)

        asyncio.run(_run())

    def test_tts_websocket_token_stream_and_empty_fast_exit(self) -> None:
        class FakeWsStream:
            def __init__(self) -> None:
                self.pushed: list[str] = []
                self.ended = False
                self.closed = False
                self.q: asyncio.Queue[object] = asyncio.Queue()

            def push_text(self, text: str) -> None:
                self.pushed.append(text)
                self.q.put_nowait(SimpleNamespace(frame=FakeAudioFrame(text=text, seq=len(self.pushed))))

            def flush(self) -> None:
                pass

            def end_input(self) -> None:
                self.ended = True
                self.q.put_nowait(None)

            def __aiter__(self):
                return self

            async def __anext__(self):
                item = await self.q.get()
                if item is None:
                    raise StopAsyncIteration
                return item

            async def aclose(self) -> None:
                self.closed = True

        async def _run() -> None:
            created: list[FakeWsStream] = []

            def _make_stream() -> FakeWsStream:
                s = FakeWsStream()
                created.append(s)
                return s

            stub_inner = SimpleNamespace(
                capabilities=SimpleNamespace(streaming=True),
                stream=_make_stream,
                aclose=lambda: asyncio.sleep(0),
            )
            tts_obj = TTS.__new__(TTS)
            tts_obj._tts = stub_inner
            tts_obj._stopped = False

            async def empty_tokens():
                if False:
                    yield ""

            frames_empty = [f async for f in tts_obj.stream_text_to_audio(empty_tokens())]
            self.assertEqual(frames_empty, [])
            self.assertEqual(len(created), 0)

            async def live_tokens():
                yield "Hello "
                await asyncio.sleep(0)
                yield "world!"

            source = FakeAudioSource()
            oc = OutputControl(audio_source=source, tts=tts_obj)  # type: ignore[arg-type]
            t = await oc.play(live_tokens(), generation_id=1)
            self.assertIsNotNone(t)
            await t
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].pushed, ["Hello ", "world!"])
            self.assertTrue(created[0].ended)
            self.assertTrue(created[0].closed)
            self.assertEqual(len(source.all_captured), 2)
            await oc.aclose()

        asyncio.run(_run())

    def test_stt_default_endpointing_and_output_initial_prebuffer(self) -> None:
        from stt import STT

        stt = STT(api_key="dummy_test_key")
        self.assertEqual(stt.endpointing_ms, 550)
        self.assertEqual(stt.utterance_end_ms, 1000)

        async def _run() -> None:
            await stt.stop()

            # Simulate real 24kHz PCM audio frames (each 40ms = 960 samples):
            # OutputControl should accumulate 2 frames (80ms) before first capture, then pass 3rd directly.
            capture_order: list[tuple[int, int]] = []

            class PcmAudioSource(FakeAudioSource):
                async def capture_frame(self, frame: Any) -> None:
                    await super().capture_frame(frame)
                    capture_order.append((frame.seq, len(self.frames)))

            class PcmStreamTTS:
                def __init__(self) -> None:
                    self.frames = [
                        SimpleNamespace(seq=1, samples_per_channel=960, sample_rate=24000),  # 40ms (<80ms)
                        SimpleNamespace(seq=2, samples_per_channel=960, sample_rate=24000),  # +40ms (=80ms -> flush!)
                        SimpleNamespace(seq=3, samples_per_channel=480, sample_rate=24000),  # +20ms (immediate)
                    ]

                async def stream_text_to_audio(self, chunks: Any):
                    async for _ in chunks:
                        pass
                    # After first frame yields, OutputControl holds until second frame satisfies 80ms target
                    yield self.frames[0]
                    self.after_first_capture_len = len(capture_order)
                    yield self.frames[1]
                    yield self.frames[2]

                async def aclose(self) -> None:
                    pass

            src = PcmAudioSource()
            pcm_tts = PcmStreamTTS()
            oc = OutputControl(audio_source=src, tts=pcm_tts)  # type: ignore[arg-type]

            async def one_chunk():
                yield "Smooth response."

            t = await oc.play(one_chunk(), generation_id=1)
            self.assertIsNotNone(t)
            await t
            self.assertEqual(pcm_tts.after_first_capture_len, 0)
            self.assertEqual([seq for seq, _ in capture_order], [1, 2, 3])
            await oc.aclose()

        asyncio.run(_run())

    def test_tts_stream_falls_back_to_synthesize_on_ws_error_before_first_frame(self) -> None:
        class FailingWsStream:
            def __init__(self) -> None:
                self.closed = False

            def push_text(self, text: str) -> None:
                pass

            def flush(self) -> None:
                pass

            def end_input(self) -> None:
                pass

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("Deepgram WS NET-0000")

            async def aclose(self) -> None:
                self.closed = True

        class SynthFallbackStream:
            def __init__(self, text: str) -> None:
                self.text = text
                self.closed = False
                self._sent = False

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._sent:
                    raise StopAsyncIteration
                self._sent = True
                return SimpleNamespace(frame=FakeAudioFrame(text=self.text, seq=1))

            async def aclose(self) -> None:
                self.closed = True

        async def _run() -> None:
            synth_texts: list[str] = []

            def _make_synth(text: str):
                synth_texts.append(text)
                return SynthFallbackStream(text)

            stub_inner = SimpleNamespace(
                capabilities=SimpleNamespace(streaming=True),
                stream=lambda: FailingWsStream(),
                synthesize=_make_synth,
                aclose=lambda: asyncio.sleep(0),
            )
            tts_obj = TTS.__new__(TTS)
            tts_obj._tts = stub_inner
            tts_obj._stopped = False

            async def chunks():
                yield "Fallback "
                yield "worked."

            frames = [f async for f in tts_obj.stream_text_to_audio(chunks())]
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].text, "Fallback worked.")
            self.assertEqual(synth_texts, ["Fallback worked."])

            frames2 = [f async for f in tts_obj.text_to_audio("Direct fallback.")]
            self.assertEqual(len(frames2), 1)
            self.assertEqual(frames2[0].text, "Direct fallback.")

        asyncio.run(_run())

    def test_tts_sanitizes_markdown_stars_headings_and_backticks_before_speech(self) -> None:
        from tts import sanitize_text_for_speech

        raw = "All done — **Workflow Completed:** `report.docx`\n### Summary\n- [India Startups](https://example.com) ready."
        cleaned = sanitize_text_for_speech(raw)
        self.assertNotIn("*", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("#", cleaned)
        self.assertIn("Workflow Completed:", cleaned)
        self.assertIn("report.docx", cleaned)
        self.assertIn("India Startups ready.", cleaned)

        pushed_tokens: list[str] = []

        class RecordingWsStream:
            def push_text(self, text: str) -> None:
                pushed_tokens.append(text)

            def flush(self) -> None:
                pass

            def end_input(self) -> None:
                pass

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            async def aclose(self) -> None:
                pass

        async def _run() -> None:
            stub_inner = SimpleNamespace(
                capabilities=SimpleNamespace(streaming=True),
                stream=lambda: RecordingWsStream(),
                aclose=lambda: asyncio.sleep(0),
            )
            tts_obj = TTS.__new__(TTS)
            tts_obj._tts = stub_inner
            tts_obj._stopped = False

            async def md_chunks():
                yield "**"
                yield "All done**"
                yield " — "
                yield "`India.docx`"

            _ = [f async for f in tts_obj.stream_text_to_audio(md_chunks())]
            combined = "".join(pushed_tokens)
            self.assertEqual(combined, "All done — India.docx")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
