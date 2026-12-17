from stt import STT
from outputController import OutputControl
from vad import VADDetector
import asyncio
from livekit import rtc
from tts import TTS
from rtc import RTCtransport
import logging
from typing import Any, Awaitable, Optional, Protocol, Union, AsyncIterable, AsyncGenerator
from dataclasses import dataclass, field
import re
import time
import uuid
import inspect

@dataclass(frozen=True, slots=True)
class CommittedTurn:
    session_id: str
    conversation_id: str
    turn_id: int
    transcript: str
    committed_at: float
    was_interruption: bool = False


logger = logging.getLogger('sonic_core.turnhandler')


TextStream = AsyncIterable[str]

@dataclass(frozen=True, slots=True)
class VadSpeechStarted:
    output_was_speaking: bool


@dataclass(frozen=True, slots=True)
class VadSpeechEnded:
    pass


@dataclass(frozen=True, slots=True)
class SttSpeechStarted:
    output_was_speaking: bool


@dataclass(frozen=True, slots=True)
class TranscriptUpdated:
    text: str
    output_was_speaking: bool
    provisional: bool = False


@dataclass(frozen=True, slots=True)
class TranscriptFinalized:
    text: str
    output_was_speaking: bool


@dataclass(frozen=True, slots=True)
class SttEndOfSpeech:
    pass


@dataclass(frozen=True, slots=True)
class CandidateDeadlineExpired:
    candidate_id: int


@dataclass(frozen=True, slots=True)
class UtteranceFlushExpired:
    seq: int


@dataclass(frozen=True, slots=True)
class RuntimeResponseReady:
    turn_id: int
    stream: TextStream = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class RuntimeResponseFailed:
    turn_id: int
    error: str


@dataclass(frozen=True, slots=True)
class OutputGenerationFinished:
    turn_id: int
    generation_id: int


@dataclass(frozen=True, slots=True)
class OutputGenerationFailed:
    turn_id: int
    generation_id: int
    error: str


@dataclass(frozen=True, slots=True)
class ControlOperationFailed:
    operation: str
    error: str


DomainEvent = Union[
    VadSpeechStarted,
    VadSpeechEnded,
    SttSpeechStarted,
    TranscriptUpdated,
    TranscriptFinalized,
    SttEndOfSpeech,
    CandidateDeadlineExpired,
    UtteranceFlushExpired,
    RuntimeResponseReady,
    RuntimeResponseFailed,
    OutputGenerationFinished,
    OutputGenerationFailed,
    ControlOperationFailed,
]

# COMMANDS DATACLASSES
@dataclass(frozen=True, slots=True)
class InvalidateOutput:
    """Cut audio playback immediately (barge-in)."""
    generation_id: int

@dataclass(frozen=True, slots=True)
class RequestRuntimeResponse:
    """User finished speaking. Go call LLM / Agent Runtime."""
    committedturn: CommittedTurn

@dataclass(frozen=True, slots=True)
class SupersedeRuntimeTurn:
    """User interrupted. Cancel the in-flight LLM generation."""
    turn_id: int

@dataclass(frozen=True, slots=True)
class ScheduleCandidateDeadline:
    """Start 400ms timer to check if noise is a cough or real words."""
    candidate_id: int
    delay_seconds: float = 0.45

@dataclass(frozen=True, slots=True)
class CancelCandidateDeadline:
    """Cancel the candidate timer because we already got our answer."""
    candidate_id: int


@dataclass(frozen=True, slots=True)
class ScheduleUtteranceFlush:
    """Safety fallback timer if Deepgram END_OF_SPEECH doesn't follow FINAL_TRANSCRIPT."""
    seq: int
    delay_seconds: float = 1.2


@dataclass(frozen=True, slots=True)
class CancelUtteranceFlush:
    """Cancel pending utterance fallback flush when user resumes speech or END_OF_SPEECH arrives."""
    pass

@dataclass(frozen=True, slots=True)
class StartOutput:
    """Start playing the runtime response stream via OutputControl."""
    turn_id: int
    generation_id: int
    stream: TextStream = field(repr=False, compare=False)

@dataclass(frozen=True, slots=True)
class CloseStream:
    """Close discarded or stale response stream."""
    stream: TextStream = field(repr=False, compare=False)

CommandSet = Union[
    InvalidateOutput,
    RequestRuntimeResponse,
    SupersedeRuntimeTurn,
    ScheduleCandidateDeadline,
    CancelCandidateDeadline,
    ScheduleUtteranceFlush,
    CancelUtteranceFlush,
    StartOutput,
    CloseStream,
]


class TurnHandler:

    _BACKCHANNELS = {
        "mm-hmm",
        "mm hmm",
        "mhmm",
        "hmm",
        "mhm",
        "mmhm",
        "uh-huh",
        "uh huh",
        "yeah",
        "yep",
        "yes",
        "right",
    }
    _AMBIGUOUS_STANDALONE = {"okay", "ok"}
    _INTERRUPT_PHRASES = (
        "hold on",
        "hang on",
        "stop talking",
        "that's enough",
        "that is enough",
        "let me speak",
        "let me finish",
        "cancel that",
        "wait a second",
    )
    _INTERRUPT_WORDS = {
        "stop",
        "wait",
        "cancel",
        "enough",
        "no",
        "actually",
        "pause",
    }

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.casefold().strip()
        text = re.sub(r"[^\w\s'-]", " ", text)
        return re.sub(r"\s+", " ", text).strip(" -'")

    def classify(self, text: str):
        normalized = self.normalize_text(text)
        if not normalized:
            return 'AMBIGUOUS'

        if normalized in self._BACKCHANNELS:
            return 'BACKCHANNEL'

        if normalized in self._AMBIGUOUS_STANDALONE:
            return 'AMBIGUOUS'

        if normalized in self._INTERRUPT_WORDS:
            return 'INTERRUPT'

        if any(phrase in normalized for phrase in self._INTERRUPT_PHRASES):
            return 'INTERRUPT'

        if len(normalized.split()) >= 2:
            return 'INTERRUPT'

        return 'AMBIGUOUS'

    def __init__(
        self,
        audio_source: Optional[rtc.AudioSource] = None,
        rtc_room: Optional[rtc.Room] = None,
        model: str = "flux-general-en",
        eot_threshold: float = 0.7,
        tts_model: str = 'aura-2-andromeda-en',
        sentence_queue_size: int = 4,
        max_buffer_chars: int = 240,
        vad_threshold: float = 0.7,
        session_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        runtime: Optional[Any] = None,
        tts: Optional[TTS] = None,
        stt: Optional[STT] = None,
        output_control: Optional[OutputControl] = None,
        vad: Optional[VADDetector] = None,
        rtc_transport: Optional[RTCtransport] = None,
        wait_for_mic_timeout: Optional[float] = 15.0,
        initial_turn_id: int = 0,
        utterance_flush_fallback_seconds: float = 1.2,
    ):
        self._tts = tts if tts is not None else TTS(model=tts_model)
        self._stt = stt if stt is not None else STT(model=model, eot_threshold=eot_threshold)
        if output_control is not None:
            self._oc = output_control
        elif audio_source is not None:
            self._oc = OutputControl(
                audio_source=audio_source,
                tts=self._tts,
                sentence_queue_size=sentence_queue_size,
                max_buffer_chars=max_buffer_chars,
            )
        else:
            self._oc = None
        self._vad = vad if vad is not None else VADDetector(threshold=vad_threshold)
        if rtc_transport is not None:
            self._rtc = rtc_transport
        elif rtc_room is not None:
            self._rtc = RTCtransport(room=rtc_room)
        else:
            self._rtc = None

        self.gen_id: int = 0
        self.turn_id: int = max(0, int(initial_turn_id))
        self.last_turn_id: int = self.turn_id - 1
        self.session_id: str = session_id or str(uuid.uuid4())
        self.convo_id: str = conversation_id or str(uuid.uuid4())
        self.active_candidate: bool = False
        self.is_committed: bool = False

        self.event_queue: asyncio.Queue[DomainEvent] = asyncio.Queue(maxsize=150)
        self.start_event = asyncio.Event()
        self.filling_event = asyncio.Event()
        self.frame_lock = asyncio.Lock()
        self.filling_lock_stt = asyncio.Lock()
        self.filling_lock_vad = asyncio.Lock()
        self.pop_lock = asyncio.Lock()
        self.play_lock = asyncio.Lock()

        self._closed = False
        self._runtime = runtime
        self._wait_for_mic_timeout = wait_for_mic_timeout
        self._utterance_flush_fallback_seconds = max(0.1, float(utterance_flush_fallback_seconds))
        self._pending_segments: list[str] = []
        self._pending_was_interruption: bool = False
        self._utterance_flush_seq: int = 0
        self._utterance_flush_task: Optional[asyncio.Task[None]] = None
        self._candidate_timer_task: Optional[asyncio.Task[None]] = None
        self._runtime_task: Optional[asyncio.Task[None]] = None
        self._effect_tasks: set[asyncio.Task[Any]] = set()

    def initialize(self):
        try:
            self._stt.start()
            if self._rtc is not None:
                self._rtc.check_inbound_mic()
            self._vad.start()
            self.start_event.set()
        except Exception as e:
            logger.error(f"Error initializing classes --> {e}")
            raise RuntimeError(f"Error initializing classes --> {e}")

    def intialize(self):
        """Backwards-compatible alias for initialize()."""
        self.initialize()

    async def start(self):
        self.initialize()

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self.push_frames(), name='Audio router')
                tg.create_task(self.filling_event_stt(), name='filling stt events')
                tg.create_task(self.filling_event_vad(), name='filling vad events')
                tg.create_task(self.play(), name='play loop')
        except* asyncio.CancelledError:
            pass
        except* Exception as exc:
            logger.error(f"Background Tasks failed --> {exc}")
            raise RuntimeError(f"Background Tasks failed --> {exc}")

    async def play(self):
        if self._closed:
            raise RuntimeError("TurnHandler is closed")

        async with self.play_lock:
            async for event in self.pop_events():
                commands = self.reducer(event)
                for cmd in commands:
                    await self.dispatch(cmd)

    async def push_frames(self):
        await self.start_event.wait()
        if self._closed or self._rtc is None:
            return

        async with self.frame_lock:
            stream = await self._rtc.mic_audio_stream(timeout=self._wait_for_mic_timeout)
            seen_gen = getattr(self._rtc, "_mic_generation", 0)
            while not self._closed:
                async for frames in stream:
                    if self._closed:
                        return
                    frame = frames.frame
                    self._stt.push_frame(frames=frame)
                    self._vad.push_frame(frames=frame)
                    self.filling_event.set()
                if self._closed or not callable(getattr(self._rtc, "wait_for_mic_replacement", None)):
                    break
                next_stream = await self._rtc.wait_for_mic_replacement(seen_gen, timeout=self._wait_for_mic_timeout)
                if next_stream is None:
                    break
                seen_gen = getattr(self._rtc, "_mic_generation", seen_gen + 1)
                stream = next_stream

    def _enqueue_event(self, item: DomainEvent) -> None:
        try:
            self.event_queue.put_nowait(item)
        except asyncio.QueueFull:
            try:
                self.event_queue.get_nowait()
                self.event_queue.task_done()
            except (asyncio.QueueEmpty, ValueError):
                pass
            try:
                self.event_queue.put_nowait(item)
            except asyncio.QueueFull:
                logger.warning("Event queue saturated, dropped event: %s", type(item).__name__)

    async def filling_event_stt(self):
        await self.filling_event.wait()
        if self._closed:
            return

        async with self.filling_lock_stt:
            async for stt_events in self._stt.listen_for_events():
                if self._closed:
                    return
                item = self.normalize(stt_events)
                if item is not None:
                    self._enqueue_event(item)

    async def filling_event_vad(self):
        await self.filling_event.wait()
        if self._closed:
            return

        async with self.filling_lock_vad:
            async for vad_events in self._vad.listen_events():
                if self._closed:
                    return
                item = self.normalize(vad_events)
                if item is not None:
                    self._enqueue_event(item)

    async def pop_events(self):
        await self.filling_event.wait()

        while not self._closed:
            async with self.pop_lock:
                try:
                    item = await self.event_queue.get()
                except asyncio.CancelledError:
                    break
                try:
                    yield item
                finally:
                    self.event_queue.task_done()

    def normalize(self, event: Any) -> Optional[DomainEvent]:
        raw_type = getattr(event, "type", None)
        if raw_type is None:
            return None
        kind = getattr(raw_type, "name", str(raw_type)).rsplit(".", 1)[-1].upper()
        output_speaking = self._oc.is_speaking if self._oc is not None else False

        # Differentiate: STT events have the 'alternatives' attribute, VAD events do not.
        if hasattr(event, "alternatives"):
            text = ""
            alts = getattr(event, "alternatives", None)
            if alts and len(alts) > 0:
                text = getattr(alts[0], "text", "").strip()

            if kind == "START_OF_SPEECH":
                return SttSpeechStarted(output_was_speaking=output_speaking)
            elif kind == "INTERIM_TRANSCRIPT":
                return TranscriptUpdated(text=text, output_was_speaking=output_speaking, provisional=False)
            elif kind == "PREFLIGHT_TRANSCRIPT":
                return TranscriptUpdated(text=text, output_was_speaking=output_speaking, provisional=True)
            elif kind == "FINAL_TRANSCRIPT":
                return TranscriptFinalized(text=text, output_was_speaking=output_speaking)
            elif kind == "END_OF_SPEECH":
                return SttEndOfSpeech()
            return None

        # VAD Events
        if kind == "START_OF_SPEECH":
            return VadSpeechStarted(output_was_speaking=output_speaking)
        elif kind == "END_OF_SPEECH":
            return VadSpeechEnded()
        elif kind == "INFERENCE_DONE":
            return None

        return None

    def _commit_utterance_commands(self) -> list[CommandSet]:
        if not self._pending_segments:
            return []
        full_transcript = " ".join(self._pending_segments).strip()
        self._pending_segments.clear()
        was_interruption = self._pending_was_interruption
        self._pending_was_interruption = False
        if not full_transcript:
            return []
        committed_turn = CommittedTurn(
            session_id=self.session_id,
            conversation_id=self.convo_id,
            turn_id=self.turn_id,
            transcript=full_transcript,
            committed_at=time.monotonic(),
            was_interruption=was_interruption,
        )
        self.last_turn_id = self.turn_id
        self.turn_id += 1
        self.is_committed = True
        return [RequestRuntimeResponse(committed_turn)]

    def reducer(self, event: DomainEvent) -> list[CommandSet]:
        commands: list[CommandSet] = []

        if isinstance(event, VadSpeechStarted):
            # Acoustic onset starts candidate timer when speaking, without immediately killing
            # an unplayed LLM turn on a random non-speech thud/cough.
            if event.output_was_speaking and not self.active_candidate:
                commands.append(ScheduleCandidateDeadline(candidate_id=self.gen_id))
                self.active_candidate = True
            if self._pending_segments:
                self._utterance_flush_seq += 1
                commands.append(
                    ScheduleUtteranceFlush(
                        seq=self._utterance_flush_seq,
                        delay_seconds=self._utterance_flush_fallback_seconds,
                    )
                )
            return commands

        if isinstance(event, SttSpeechStarted):
            if event.output_was_speaking and not self.active_candidate:
                commands.append(ScheduleCandidateDeadline(candidate_id=self.gen_id))
                self.active_candidate = True
            if self.is_committed:
                commands.append(SupersedeRuntimeTurn(turn_id=self.last_turn_id))
                self.is_committed = False
            if self._pending_segments:
                self._utterance_flush_seq += 1
                commands.append(
                    ScheduleUtteranceFlush(
                        seq=self._utterance_flush_seq,
                        delay_seconds=self._utterance_flush_fallback_seconds,
                    )
                )
            return commands

        if isinstance(event, TranscriptUpdated):
            if self.is_committed and not event.output_was_speaking and event.text.strip():
                commands.append(SupersedeRuntimeTurn(turn_id=self.last_turn_id))
                self.is_committed = False
            if self._pending_segments and event.text.strip():
                # User is still actively producing words; push back fallback flush timer.
                self._utterance_flush_seq += 1
                commands.append(
                    ScheduleUtteranceFlush(
                        seq=self._utterance_flush_seq,
                        delay_seconds=self._utterance_flush_fallback_seconds,
                    )
                )
            if event.output_was_speaking and self.active_candidate:
                ans = self.classify(text=event.text)
                if ans == "INTERRUPT":
                    commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                    self.active_candidate = False

                    self.gen_id += 1
                    commands.append(InvalidateOutput(generation_id=self.gen_id))

                elif ans == "BACKCHANNEL":
                    commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                    self.active_candidate = False

                elif ans == "AMBIGUOUS":
                    pass  # wait for more transcript
            return commands

        if isinstance(event, TranscriptFinalized):
            clean_text = event.text.strip()
            # Backchannel immunity: never sever assistant speech or steal floor on "mhmm"/"yeah"
            if (
                event.output_was_speaking
                and not self._pending_segments
                and self.classify(clean_text) == "BACKCHANNEL"
            ):
                if self.active_candidate:
                    commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                    self.active_candidate = False
                return commands

            if not clean_text:
                if self.active_candidate:
                    commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                    self.active_candidate = False
                return commands

            if self.active_candidate:
                commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                self.active_candidate = False

            if event.output_was_speaking:
                self.gen_id += 1
                commands.append(InvalidateOutput(generation_id=self.gen_id))
                self._pending_was_interruption = True

            if self.is_committed:
                commands.append(SupersedeRuntimeTurn(turn_id=self.last_turn_id))
                self.is_committed = False

            # Buffer finalized Deepgram sub-segment until END_OF_SPEECH confirms endpointing_ms silence.
            self._pending_segments.append(clean_text)
            self._utterance_flush_seq += 1
            commands.append(
                ScheduleUtteranceFlush(
                    seq=self._utterance_flush_seq,
                    delay_seconds=self._utterance_flush_fallback_seconds,
                )
            )
            return commands

        if isinstance(event, SttEndOfSpeech):
            if self.active_candidate:
                commands.append(CancelCandidateDeadline(candidate_id=self.gen_id))
                self.active_candidate = False
            self._utterance_flush_seq += 1
            commands.append(CancelUtteranceFlush())
            commands.extend(self._commit_utterance_commands())
            return commands

        if isinstance(event, UtteranceFlushExpired):
            if event.seq == self._utterance_flush_seq and self._pending_segments:
                commands.extend(self._commit_utterance_commands())
            return commands

        if isinstance(event, CandidateDeadlineExpired):
            if self.active_candidate:
                self.active_candidate = False
            return commands

        if isinstance(event, RuntimeResponseReady):
            # 1. Stale / superseded check
            if event.turn_id != self.last_turn_id or not self.is_committed:
                logger.warning("Dropping stale response for turn %d (active is %d, committed=%s)", event.turn_id, self.last_turn_id, self.is_committed)
                commands.append(CloseStream(stream=event.stream))
                return commands

            # 2. User speaking check (candidate barge-in)
            if self.active_candidate:
                logger.info("User is currently speaking. Discarding response for turn %d", event.turn_id)
                commands.append(CloseStream(stream=event.stream))
                return commands

            # 3. Valid turn: play response
            self.gen_id += 1
            self.is_committed = False
            commands.append(StartOutput(
                turn_id=event.turn_id,
                generation_id=self.gen_id,
                stream=event.stream
            ))
            return commands

        if isinstance(event, RuntimeResponseFailed):
            if event.turn_id == self.last_turn_id:
                self.is_committed = False
                logger.error("Runtime failed for turn %d: %s", event.turn_id, event.error)
            return commands

        if isinstance(event, OutputGenerationFinished):
            return commands

        if isinstance(event, OutputGenerationFailed):
            logger.error("Output playback failed for generation %d: %s", event.generation_id, event.error)
            return commands

        return commands

    async def dispatch(self, command: CommandSet) -> None:
        try:
            if isinstance(command, InvalidateOutput):
                if self._oc is not None:
                    oc_gen = getattr(self._oc, "active_generation", -1)
                    effective_gen = max(command.generation_id, oc_gen + 1)
                    self.gen_id = max(self.gen_id, effective_gen)
                    await self._oc.invalidate(effective_gen)
            elif isinstance(command, StartOutput):
                if self._oc is None:
                    await self._close_stream(command.stream)
                    return
                oc_gen = getattr(self._oc, "active_generation", -1)
                effective_gen = (
                    max(command.generation_id, oc_gen + 1)
                    if command.generation_id < oc_gen
                    else command.generation_id
                )
                self.gen_id = max(self.gen_id, effective_gen)
                task = await self._oc.play(command.stream, generation_id=effective_gen)
                if task is not None:
                    watcher = asyncio.create_task(
                        self._watch_output_generation(command.turn_id, command.generation_id, task),
                        name=f"output-watch-{command.generation_id}"
                    )
                    self._track_effect(watcher)
            elif isinstance(command, ScheduleCandidateDeadline):
                self._schedule_deadline(command.candidate_id, command.delay_seconds)
            elif isinstance(command, CancelCandidateDeadline):
                self._cancel_deadline()
            elif isinstance(command, ScheduleUtteranceFlush):
                self._schedule_utterance_flush(command.seq, command.delay_seconds)
            elif isinstance(command, CancelUtteranceFlush):
                self._cancel_utterance_flush()
            elif isinstance(command, CloseStream):
                task = asyncio.create_task(self._close_stream(command.stream), name="close-stream")
                self._track_effect(task)
            elif isinstance(command, SupersedeRuntimeTurn):
                if self._runtime_task and not self._runtime_task.done():
                    self._runtime_task.cancel()
                    self._runtime_task = None
            elif isinstance(command, RequestRuntimeResponse):
                if self._runtime_task and not self._runtime_task.done():
                    self._runtime_task.cancel()
                self._runtime_task = asyncio.create_task(
                    self._call_runtime(command.committedturn),
                    name=f"runtime-turn-{command.committedturn.turn_id}"
                )
        except Exception as exc:
            logger.error("Error dispatching command %s: %s", command, exc)

    def _track_effect(self, task: asyncio.Task[Any]) -> None:
        self._effect_tasks.add(task)
        task.add_done_callback(self._effect_tasks.discard)

    async def _watch_output_generation(self, turn_id: int, generation_id: int, task: asyncio.Task[None]) -> None:
        try:
            await task
            if not self._closed:
                self._enqueue_event(OutputGenerationFinished(turn_id=turn_id, generation_id=generation_id))
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                self._enqueue_event(OutputGenerationFailed(turn_id=turn_id, generation_id=generation_id, error=str(exc)))

    def _schedule_deadline(self, candidate_id: int, delay_seconds: float) -> None:
        self._cancel_deadline()

        async def _timer():
            try:
                await asyncio.sleep(delay_seconds)
                if not self._closed:
                    self._enqueue_event(CandidateDeadlineExpired(candidate_id=candidate_id))
            except asyncio.CancelledError:
                pass

        self._candidate_timer_task = asyncio.create_task(
            _timer(),
            name=f"candidate-deadline-{candidate_id}"
        )

    def _cancel_deadline(self) -> None:
        if self._candidate_timer_task and not self._candidate_timer_task.done():
            self._candidate_timer_task.cancel()
            self._candidate_timer_task = None

    def _schedule_utterance_flush(self, seq: int, delay_seconds: float) -> None:
        self._cancel_utterance_flush()

        async def _flush_timer():
            try:
                await asyncio.sleep(delay_seconds)
                if not self._closed:
                    self._enqueue_event(UtteranceFlushExpired(seq=seq))
            except asyncio.CancelledError:
                pass

        self._utterance_flush_task = asyncio.create_task(
            _flush_timer(),
            name=f"utterance-flush-{seq}",
        )

    def _cancel_utterance_flush(self) -> None:
        if self._utterance_flush_task and not self._utterance_flush_task.done():
            self._utterance_flush_task.cancel()
            self._utterance_flush_task = None

    async def _close_stream(self, stream: Any) -> None:
        if hasattr(stream, "aclose"):
            try:
                if inspect.iscoroutinefunction(stream.aclose):
                    await stream.aclose()
                elif callable(stream.aclose):
                    res = stream.aclose()
                    if inspect.isawaitable(res):
                        await res
            except Exception as e:
                logger.debug("Failed closing stream: %s", e)

    async def _call_runtime(self, turn: CommittedTurn) -> None:
        try:
            if self._runtime is not None:
                if inspect.iscoroutinefunction(self._runtime):
                    stream = await self._runtime(turn)
                elif callable(self._runtime):
                    stream = self._runtime(turn)
                    if inspect.isawaitable(stream):
                        stream = await stream
                else:
                    stream = self._runtime
                self._enqueue_event(RuntimeResponseReady(turn_id=turn.turn_id, stream=stream))
            else:
                logger.info("Runtime called for turn %d with transcript: '%s'", turn.turn_id, turn.transcript)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Runtime call failed for turn %d: %s", turn.turn_id, exc)
            self._enqueue_event(RuntimeResponseFailed(turn_id=turn.turn_id, error=str(exc)))

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True

        self._cancel_deadline()
        self._cancel_utterance_flush()

        if self._runtime_task and not self._runtime_task.done():
            self._runtime_task.cancel()
            self._runtime_task = None

        for task in list(self._effect_tasks):
            if not task.done():
                task.cancel()
        self._effect_tasks.clear()

        if self._oc is not None:
            await self._oc.aclose()
        await self._stt.stop()
        await self._vad.close()

        self.start_event.set()
        self.filling_event.set()
