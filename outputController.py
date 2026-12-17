from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Optional, Union

from livekit import rtc
from tts import TTS

TextInput = Union[str, AsyncIterable[str]]
_END = object()


@dataclass(frozen=True)
class _ProducerFailure:
    error: Exception


class OutputControl:
    
    _SENTENCE_BOUNDARY = re.compile(r"[.!?]+(?:[\"'”’)}\]]*)?(?:\s+|$)|\n+")

    def __init__(
        self,
        audio_source: rtc.AudioSource,
        tts: Optional[TTS] = None,
        *,
        sentence_queue_size: int = 4,
        max_buffer_chars: int = 240,
    ) -> None:
        if sentence_queue_size < 1:
            raise ValueError("sentence_queue_size must be >= 1")
        if max_buffer_chars < 40:
            raise ValueError("max_buffer_chars must be >= 40")

        self.audio_source = audio_source
        self._tts = tts if tts is not None else TTS()
        self._sentence_queue_size = sentence_queue_size
        self._max_buffer_chars = max_buffer_chars

        self._closed = False
        self._active_generation = -1
        self._play_task: Optional[asyncio.Task[None]] = None

        self._transition_lock = asyncio.Lock()
        self._generation_claimed = False

    @property
    def active_generation(self) -> int:
        return self._active_generation

    def _is_current(self, generation_id: int) -> bool:
        return not self._closed and generation_id == self._active_generation

    async def play(
        self,
        text_or_stream: TextInput,
        generation_id: int,
    ) -> Optional[asyncio.Task[None]]:
        if generation_id < 0:
            raise ValueError("generation_id must be non-negative")

        async with self._transition_lock:
            if self._closed:
                raise RuntimeError("OutputControl is closed")

            # Older generations can never replace newer ones.
            if generation_id < self._active_generation:
                return None

            # A generation may be played only once.
            # Equality is allowed when invalidate() reserved this generation.
            if (
                generation_id == self._active_generation
                and self._generation_claimed
            ):
                return None

            # Claim the generation BEFORE cancelling old work.
            self._active_generation = generation_id
            self._generation_claimed = True

            old_task = self._play_task
            self._play_task = None

            if old_task is not None and not old_task.done():
                old_task.cancel()
                await asyncio.gather(old_task, return_exceptions=True)

            self.audio_source.clear_queue()

            if not self._is_current(generation_id):
                return None

            task = asyncio.create_task(
                self._run_response(text_or_stream, generation_id),
                name=f"soniccore-output-generation-{generation_id}",
            )
            self._play_task = task
            return task

    async def invalidate(self, generation_id: int) -> None:
        if generation_id < 0:
            raise ValueError("generation_id must be non-negative")

        async with self._transition_lock:
            if self._closed:
                return

            # A stale or duplicate invalidation must not kill newer playback.
            if generation_id <= self._active_generation:
                return

            # Reserve the new generation for a future approved response.
            # It is not playing yet.
            self._active_generation = generation_id
            self._generation_claimed = False

            old_task = self._play_task
            self._play_task = None

            if old_task is not None and not old_task.done():
                old_task.cancel()
                await asyncio.gather(old_task, return_exceptions=True)

            self.audio_source.clear_queue()

    async def barge_in(self, generation_id: int) -> None:
        await self.invalidate(generation_id)

    async def _run_response(
        self,
        text_or_stream: TextInput,
        generation_id: int,
    ) -> None:
        stream_tts_fn = getattr(self._tts, "stream_text_to_audio", None)
        if not isinstance(text_or_stream, str) and callable(stream_tts_fn):
            tts_gen = stream_tts_fn(text_or_stream)
            prebuffer: list[rtc.AudioFrame] = []
            prebuffered_sec = 0.0
            prebuffer_flushed = False
            initial_jitter_target_sec = 0.08
            try:
                async for frame in tts_gen:
                    if not self._is_current(generation_id):
                        return
                    samples = getattr(frame, "samples_per_channel", 0)
                    rate = getattr(frame, "sample_rate", 0)
                    if not prebuffer_flushed and samples > 0 and rate > 0:
                        prebuffer.append(frame)
                        prebuffered_sec += samples / float(rate)
                        if prebuffered_sec < initial_jitter_target_sec:
                            continue
                        prebuffer_flushed = True
                        for buffered_frame in prebuffer:
                            if not self._is_current(generation_id):
                                return
                            await self.audio_source.capture_frame(frame=buffered_frame)
                        prebuffer.clear()
                    else:
                        if not prebuffer_flushed:
                            prebuffer_flushed = True
                            for buffered_frame in prebuffer:
                                if not self._is_current(generation_id):
                                    return
                                await self.audio_source.capture_frame(frame=buffered_frame)
                            prebuffer.clear()
                        await self.audio_source.capture_frame(frame=frame)
                if not prebuffer_flushed and prebuffer:
                    for buffered_frame in prebuffer:
                        if not self._is_current(generation_id):
                            return
                        await self.audio_source.capture_frame(frame=buffered_frame)
                    prebuffer.clear()
            except asyncio.CancelledError:
                raise
            finally:
                aclose_gen = getattr(tts_gen, "aclose", None)
                if callable(aclose_gen):
                    try:
                        await aclose_gen()
                    except Exception:
                        pass
                closer = getattr(text_or_stream, "aclose", None)
                if callable(closer):
                    try:
                        res = closer()
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass
            return

        queue: asyncio.Queue[object] = asyncio.Queue(
            maxsize=self._sentence_queue_size
        )
        producer = asyncio.create_task(
            self._produce_sentences(text_or_stream, generation_id, queue),
            name=f"soniccore-text-producer-{generation_id}",
        )

        try:
            while self._is_current(generation_id):
                item = await queue.get()

                if item is _END:
                    break
                if isinstance(item, _ProducerFailure):
                    raise item.error
                if not isinstance(item, str):
                    raise TypeError(f"Unexpected sentence queue item: {type(item)!r}")

                
                async for frame in self._tts.text_to_audio(text=item):
                    if not self._is_current(generation_id):
                        return
                    await self.audio_source.capture_frame(frame=frame)

        except asyncio.CancelledError:
            raise
        finally:
            if not producer.done():
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def _produce_sentences(
        self,
        text_or_stream: TextInput,
        generation_id: int,
        queue: asyncio.Queue[object],
    ) -> None:
        try:
            async for sentence in self._sentence_stream(text_or_stream):
                if not self._is_current(generation_id):
                    return
                await queue.put(sentence)  # bounded backpressure
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put(_ProducerFailure(exc))
        else:
            await queue.put(_END)
        finally:
            if not isinstance(text_or_stream, str):
                closer = getattr(text_or_stream, "aclose", None)
                if callable(closer):
                    try:
                        res = closer()
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        pass

    async def _sentence_stream(self, text_or_stream: TextInput) -> AsyncIterator[str]:
        if isinstance(text_or_stream, str):
            source: AsyncIterable[str] = _single_text(text_or_stream)
        else:
            source = text_or_stream

        buffer = ""
        async for chunk in source:
            if not isinstance(chunk, str):
                raise TypeError("LLM stream must yield str chunks")
            buffer += chunk

            while buffer:
                match = self._SENTENCE_BOUNDARY.search(buffer)
                if match is not None:
                    piece = buffer[: match.end()].strip()
                    buffer = buffer[match.end() :].lstrip()
                    if piece:
                        yield piece
                    continue

                if len(buffer) > self._max_buffer_chars:
                    split_at = buffer.rfind(" ", 0, self._max_buffer_chars)
                    if split_at <= 0:
                        split_at = self._max_buffer_chars
                    piece = buffer[:split_at].strip()
                    buffer = buffer[split_at:].lstrip()
                    if piece:
                        yield piece
                    continue
                break

        if buffer.strip():
            yield buffer.strip()

    async def aclose(self) -> None:
        async with self._transition_lock:
            if self._closed:
                return

            self._closed = True
            old_task = self._play_task
            self._play_task = None

            if old_task is not None and not old_task.done():
                old_task.cancel()
                await asyncio.gather(old_task, return_exceptions=True)

            self.audio_source.clear_queue()
            await self._tts.aclose()

    @property
    def is_speaking(self) -> bool:
        task_running = self._play_task is not None and not self._play_task.done()
        queued_audio = self.audio_source.queued_duration > 0
        return task_running or queued_audio


async def _single_text(text: str) -> AsyncIterator[str]:
    yield text
