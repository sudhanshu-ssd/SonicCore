from livekit.plugins import deepgram
from livekit import rtc

import aiohttp
import asyncio
from collections.abc import AsyncIterable
import os
import re
from typing import AsyncGenerator, Optional


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_MULTI_UNDERSCORE_RE = re.compile(r"__+")


def sanitize_text_for_speech(text: str) -> str:
    """Strips Markdown tokens (**, ##, backticks, links) so TTS never reads 'star star' aloud."""
    if not text:
        return ""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_MULTI_UNDERSCORE_RE.sub("", cleaned)
    cleaned = cleaned.replace("*", "").replace("`", "")
    return cleaned


def _clean_stream_chunk_for_speech(chunk: str) -> str:
    if not chunk:
        return ""
    cleaned = chunk.replace("*", "").replace("`", "").replace("#", "")
    cleaned = _MD_MULTI_UNDERSCORE_RE.sub("", cleaned)
    return cleaned


class TTS:
    def __init__(
        self,
        model: str = "aura-2-andromeda-en",
        sample_rate: int = 24000,
        *,
        api_key: Optional[str] = None,
        http_session: Optional[aiohttp.ClientSession] = None,
    ):
        self.model = model
        self.sample_rate = sample_rate
        self._api_key = api_key
        self._external_http_session = http_session
        self._owned_http_session: Optional[aiohttp.ClientSession] = None
        self._tts: Optional[deepgram.TTS] = None
        self._stopped = False

        try:
            asyncio.get_running_loop()
            self._ensure_client()
        except RuntimeError:
            pass

    def _ensure_client(self) -> deepgram.TTS:
        if getattr(self, "_tts", None) is not None:
            return self._tts  # type: ignore[return-value]

        session = getattr(self, "_external_http_session", None)
        if session is None:
            owned = getattr(self, "_owned_http_session", None)
            if owned is None or owned.closed:
                self._owned_http_session = aiohttp.ClientSession()
            session = self._owned_http_session

        kwargs: dict[str, object] = {
            "model": self.model,
            "sample_rate": self.sample_rate,
            "http_session": session,
        }
        api_key = getattr(self, "_api_key", None)
        resolved_key = (api_key if api_key is not None else os.getenv("DEEPGRAM_API_KEY", "")).strip()
        if resolved_key:
            kwargs["api_key"] = resolved_key

        self._tts = deepgram.TTS(**kwargs)  # type: ignore[arg-type]
        return self._tts

    async def text_to_audio(self, text: str) -> AsyncGenerator[rtc.AudioFrame, None]:
        if self._stopped:
            raise RuntimeError('TTS client is already closed')
        clean_text = sanitize_text_for_speech(text or "")
        if not clean_text.strip():
            return

        client = self._ensure_client()
        caps = getattr(client, "capabilities", None)
        if getattr(caps, "streaming", False) and callable(getattr(client, "stream", None)):
            stream = client.stream()
            yielded_any = False
            try:
                stream.push_text(clean_text)
                stream.flush()
                stream.end_input()
                async for event in stream:
                    yielded_any = True
                    yield getattr(event, "frame", event)
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                if yielded_any or not callable(getattr(client, "synthesize", None)):
                    raise
            finally:
                await stream.aclose()

        stream = client.synthesize(text=clean_text)

        try:
            async for chunk in stream:
                frame = chunk.frame
                yield frame

        except asyncio.CancelledError:       # it means our barge in fucntion was triggered and our bg task was cancelled so we close our stream 
            raise

        finally:
            await stream.aclose()

    async def stream_text_to_audio(
        self, text_chunks: AsyncIterable[str]
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        """Streams LLM text tokens straight over Deepgram WebSocket TTS without sentence stalls."""
        if self._stopped:
            raise RuntimeError('TTS client is already closed')

        chunk_iter = text_chunks.__aiter__()
        first_chunk = ""
        try:
            async for raw in chunk_iter:
                cleaned = _clean_stream_chunk_for_speech(raw)
                if cleaned:
                    first_chunk = cleaned
                    break
        except asyncio.CancelledError:
            raise

        if not first_chunk:
            return

        client = self._ensure_client()
        caps = getattr(client, "capabilities", None)
        if not (getattr(caps, "streaming", False) and callable(getattr(client, "stream", None))):
            buf = [first_chunk]
            async for raw in chunk_iter:
                cleaned = _clean_stream_chunk_for_speech(raw)
                if cleaned:
                    buf.append(cleaned)
            async for frame in self.text_to_audio("".join(buf)):
                yield frame
            return

        stream = client.stream()
        collected_chunks: list[str] = [first_chunk]
        stream.push_text(first_chunk)

        async def _pump_chunks() -> None:
            try:
                async for raw in chunk_iter:
                    cleaned = _clean_stream_chunk_for_speech(raw)
                    if cleaned:
                        collected_chunks.append(cleaned)
                        stream.push_text(cleaned)
                stream.end_input()
            except asyncio.CancelledError:
                raise
            except Exception:
                try:
                    stream.end_input()
                except Exception:
                    pass
                raise

        feeder = asyncio.create_task(_pump_chunks(), name="soniccore-tts-ws-feeder")
        yielded_any = False
        fallback_needed = False
        try:
            async for event in stream:
                yielded_any = True
                yield getattr(event, "frame", event)
            await feeder
        except asyncio.CancelledError:
            raise
        except Exception:
            if yielded_any or not callable(getattr(client, "synthesize", None)):
                raise
            fallback_needed = True
        finally:
            if not feeder.done():
                feeder.cancel()
                await asyncio.gather(feeder, return_exceptions=True)
            await stream.aclose()

        if fallback_needed:
            # Consume any remaining text chunks before HTTP synthesize fallback
            async for raw in chunk_iter:
                if raw:
                    collected_chunks.append(raw)
            synth_stream = client.synthesize(text="".join(collected_chunks))
            try:
                async for chunk in synth_stream:
                    yield chunk.frame
            finally:
                await synth_stream.aclose()

    async def prewarm(self) -> None:
        """Warms up the underlying TTS WebSocket connection/pool when possible."""
        client = self._ensure_client()
        pool = getattr(client, "_pool", None)
        if pool is not None and callable(getattr(pool, "connection", None)):
            api_key = getattr(self, "_api_key", None)
            resolved_key = (api_key if api_key is not None else os.getenv("DEEPGRAM_API_KEY", "")).strip()
            if resolved_key and resolved_key != "dummy_test_key":
                try:
                    if not getattr(pool, "_connections", None):
                        async def _warm_pool() -> None:
                            async with pool.connection(timeout=3.0):
                                pass

                        await asyncio.wait_for(_warm_pool(), timeout=3.5)
                    return
                except Exception:
                    pass

        prewarm_fn = getattr(client, "prewarm", None)
        if callable(prewarm_fn):
            res = prewarm_fn()
            if asyncio.iscoroutine(res):
                await res

    async def aclose(self):
        if self._stopped:
            return
        self._stopped = True

        client = getattr(self, "_tts", None)
        if client is not None:
            await client.aclose()
        owned = getattr(self, "_owned_http_session", None)
        if owned is not None and not owned.closed:
            await owned.close()
            self._owned_http_session = None
