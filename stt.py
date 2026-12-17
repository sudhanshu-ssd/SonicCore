from livekit.plugins import deepgram
import aiohttp
import asyncio
import logging
import os
from livekit import rtc, agents
from typing import Any, AsyncGenerator, Optional


logger = logging.getLogger('sonic_core.stt')


class STT:
    def __init__(
        self,
        model: str = "nova-3",
        sample_rate: int = 16000,
        eot_threshold: float = 0.7,
        audio_chunk_duration_ms: int = 50,
        *,
        language: str = "en",
        endpointing_ms: Optional[int] = None,
        utterance_end_ms: Optional[int] = None,
        smart_format: bool = True,
        api_key: Optional[str] = None,
        http_session: Optional[aiohttp.ClientSession] = None,
    ):
        self.model = model
        self.sample_rate = sample_rate
        self.eot_threshold = eot_threshold
        self.audio_chunk_duration_ms = audio_chunk_duration_ms
        self.language = language
        if endpointing_ms is None:
            raw_ep = os.getenv("SONICCORE_STT_ENDPOINTING_MS", "550").strip()
            try:
                endpointing_ms = max(100, min(2000, int(raw_ep)))
            except ValueError:
                endpointing_ms = 550
        self.endpointing_ms = endpointing_ms
        if utterance_end_ms is None:
            raw_ue = os.getenv("SONICCORE_STT_UTTERANCE_END_MS", "1000").strip()
            try:
                utterance_end_ms = max(1000, min(5000, int(raw_ue)))
            except ValueError:
                utterance_end_ms = 1000
        self.utterance_end_ms = utterance_end_ms
        self.smart_format = smart_format
        self._api_key = api_key
        self._external_http_session = http_session
        self._owned_http_session: Optional[aiohttp.ClientSession] = None
        self._stt: Optional[Any] = None
        self._stream: Optional[agents.stt.SpeechStream] = None

        # When instantiated inside a running event loop, construct eagerly so missing keys fail fast.
        try:
            asyncio.get_running_loop()
            self._ensure_client()
        except RuntimeError:
            pass

    def _ensure_client(self) -> Any:
        if self._stt is not None:
            return self._stt

        session = self._external_http_session
        if session is None:
            if self._owned_http_session is None or self._owned_http_session.closed:
                self._owned_http_session = aiohttp.ClientSession()
            session = self._owned_http_session

        resolved_key = (self._api_key if self._api_key is not None else os.getenv("DEEPGRAM_API_KEY", "")).strip()

        if self.model.startswith("flux"):
            kwargs: dict[str, object] = {
                "model": self.model,
                "sample_rate": self.sample_rate,
                "eot_threshold": self.eot_threshold,
                "audio_chunk_duration_ms": self.audio_chunk_duration_ms,
                "http_session": session,
            }
            if resolved_key:
                kwargs["api_key"] = resolved_key
            self._stt = deepgram.STTv2(**kwargs)  # type: ignore[arg-type]
        else:
            kwargs = {
                "model": self.model,
                "language": self.language,
                "sample_rate": self.sample_rate,
                "interim_results": True,
                "punctuate": True,
                "smart_format": self.smart_format,
                "no_delay": True,
                "endpointing_ms": self.endpointing_ms,
                "utterance_end_ms": self.utterance_end_ms,
                "http_session": session,
            }
            if resolved_key:
                kwargs["api_key"] = resolved_key
            self._stt = deepgram.STT(**kwargs)  # type: ignore[arg-type]

        return self._stt

    def start(self):
        client = self._ensure_client()
        self._stream = client.stream()
        logger.info("Stream initialized")

    def push_frame(self, frames: rtc.AudioFrame):
        if self._stream is None:
            raise RuntimeError("STT stream not started. Call start() before pushing frames.")
        self._stream.push_frame(frames)

    async def listen_for_events(self) -> AsyncGenerator[agents.stt.SpeechEvent, None]:
        if self._stream is None:
            raise RuntimeError("STT stream not started. Call start() before listening.")

        async for events in self._stream:
            yield events

    async def stop(self):
        if self._stream is not None:
            await self._stream.aclose()
            self._stream = None
        if self._stt is not None and hasattr(self._stt, "aclose"):
            try:
                await self._stt.aclose()
            except Exception:
                pass
            self._stt = None
        if self._owned_http_session is not None and not self._owned_http_session.closed:
            await self._owned_http_session.close()
            self._owned_http_session = None