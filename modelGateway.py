"""
modelGateway.py — Unified, Cancellation-Safe LLM Interface for SonicCore.

Wraps the Groq SDK (openai/gpt-oss-120b) with two execution modes:
  1. stream_chat()   — Streaming tokens + native tool calls for Talker voice pipeline.
  2. complete_chat() — Non-streaming full CompletionResponse (text + tool calls)
                       for Reasoner and ConversationSummarizer.

Cancellation Safety:
  When the user barges in mid-sentence, the caller cancels the asyncio task.
  stream_chat() catches CancelledError in its finally block and closes the
  client-side HTTP stream immediately (best-effort cleanup to prevent socket leaks).

This file owns the Groq client lifecycle. No other file imports groq directly.
ModelGateway is a pure, generic LLM pipe — it owns ZERO domain tool schemas.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Optional

from groq import AsyncGroq

logger = logging.getLogger(__name__)


# ============================================================================
# 1. CONFIGURATION
# ============================================================================

@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Model and inference parameters."""
    model: str = "openai/gpt-oss-120b"          # Current Groq production model (replaces retired llama-3.3-70b-versatile)
    temperature: float = 0.6
    max_completion_tokens: int = 1024           # Current Groq SDK parameter (replaces deprecated max_tokens)
    timeout_seconds: float = 20.0               # Prevents stalled API calls from hanging a live call
    api_key: Optional[str] = None               # Falls back to GROQ_API_KEY / GEMINI_API_KEY env var
    reasoning_effort: Optional[str] = "low"     # Minimizes hidden reasoning token delay for gpt-oss / gemini-2.5
    max_retries: int = 0                        # Fail fast on 429 instead of silent SDK retry-after sleeps
    provider: str = "groq"                      # "groq", "gemini", or "openai"
    base_url: Optional[str] = None              # Optional custom OpenAI-compatible base URL


# ============================================================================
# 2. RESPONSE ENVELOPES
# ============================================================================

@dataclass(frozen=True, slots=True)
class StreamChunk:
    """A single immutable chunk from a streaming LLM response (used by Talker).

    On each chunk, one of these channels is populated:
      - text_delta:      A piece of spoken text (push to TTS immediately).
      - tool_call_index: Tool call slot index (0, 1, ...) to detect multiple calls.
      - tool_call_name:  A fragment (or full string) of the tool function name.
      - tool_call_delta: A fragment of a tool call argument JSON string.
      - finish_reason:   "stop", "tool_calls", or "length" when the stream ends.
    """
    text_delta: Optional[str] = None
    tool_call_index: Optional[int] = None
    tool_call_name: Optional[str] = None
    tool_call_delta: Optional[str] = None
    finish_reason: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """A single tool invocation emitted by an LLM in non-streaming complete_chat()."""
    call_id: str
    name: str
    arguments_raw: str
    extra_payload: Optional[dict[str, Any]] = None


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    """Immutable full response returned by complete_chat() (used by Reasoner & Summarizer).

    Carries both text content AND any native tool calls so Reasoner can execute
    multi-step MCP workflows without touching raw Groq SDK objects.
    """
    content: str
    tool_calls: tuple[ToolCallRequest, ...] = ()
    finish_reason: Optional[str] = None


# ============================================================================
# 3. MODEL GATEWAY
# ============================================================================

class ModelGateway:
    """Unified async interface to the Groq LLM backend.

    Owns the Groq client lifecycle. All other components access the LLM
    exclusively through this gateway — no direct SDK imports elsewhere.
    """

    def __init__(
        self,
        config: Optional[GatewayConfig] = None,
        client: Optional[Any] = None,           # Optional DI hook for offline testing
        fallback_gateway: Optional[ModelGateway] = None,
    ) -> None:
        self.config = config or GatewayConfig()
        self.fallback_gateway = fallback_gateway
        if client is not None:
            self._client = client
        else:
            provider = (self.config.provider or "groq").strip().lower()
            if provider == "groq" and self.config.model.startswith("gemini-"):
                provider = "gemini"

            if provider in {"gemini", "openai"}:
                from openai import AsyncOpenAI

                if provider == "gemini":
                    api_key = self.config.api_key or os.getenv("GEMINI_API_KEY")
                    if not api_key:
                        raise ValueError("GEMINI_API_KEY must be set in environment or passed via GatewayConfig.")
                    base_url = self.config.base_url or "https://generativelanguage.googleapis.com/v1beta/openai/"
                else:
                    api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        raise ValueError("OPENAI_API_KEY must be set in environment or passed via GatewayConfig.")
                    base_url = self.config.base_url

                self._client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.max_retries,
                )
            else:
                api_key = self.config.api_key or os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError("GROQ_API_KEY must be set in environment or passed via GatewayConfig.")
                self._client = AsyncGroq(
                    api_key=api_key,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.max_retries,
                )

    def _resolved_provider(self) -> str:
        provider = (self.config.provider or "groq").strip().lower()
        if provider == "groq" and self.config.model.startswith("gemini-"):
            provider = "gemini"
        return provider

    @staticmethod
    def _is_transient_failover_error(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in {429, 500, 502, 503, 504}:
            return True
        if status_code == 400:
            msg = str(exc).lower()
            if (
                "tool call validation failed" in msg
                or "not in request.tools" in msg
                or "tool_use_failed" in msg
            ):
                return True
        return False

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        parallel_tool_calls: Optional[bool] = None,
        timeout: Optional[float] = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Streams LLM response as immutable StreamChunk objects (used by Talker).

        Two independent channels can arrive on the same response:
          - chunk.text_delta:      Spoken words -> push to OutputController for TTS.
          - chunk.tool_call_delta: Structured tool arguments -> accumulate silently.

        Cancellation Safety:
          If the consumer cancels (e.g. user barge-in), the finally block closes
          the client-side HTTP stream (best-effort cleanup; does not guarantee
          Groq immediately halts server-side compute).
        """
        raw_messages = messages
        resolved_temp = temperature if temperature is not None else self.config.temperature
        resolved_timeout = timeout if timeout is not None else self.config.timeout_seconds
        provider = self._resolved_provider()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._sanitize_messages_for_provider(raw_messages, provider, self.config.model),
            "temperature": resolved_temp,
            "max_completion_tokens": self.config.max_completion_tokens,
            "timeout": resolved_timeout,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls
        if (
            self.config.reasoning_effort
            and (self.config.model.startswith("openai/gpt-oss-") or self.config.model.startswith("gemini-2.5-"))
        ):
            kwargs["reasoning_effort"] = self.config.reasoning_effort

        stream = None
        yielded_any = False
        fallback_exc: Optional[Exception] = None
        try:
            stream = await self._client.chat.completions.create(**kwargs)

            async for chunk in stream:
                choices = getattr(chunk, "choices", None)
                choice = choices[0] if choices else None
                if not choice:
                    continue

                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                # Channel 1: Spoken text tokens
                delta_content = getattr(delta, "content", None)
                if delta_content:
                    yielded_any = True
                    yield StreamChunk(text_delta=delta_content)

                # Channel 2: Native tool call streaming (preserve index so callers detect multi-calls)
                delta_tool_calls = getattr(delta, "tool_calls", None)
                if delta_tool_calls:
                    for tc in delta_tool_calls:
                        tc_index = getattr(tc, "index", 0)
                        if tc_index is None:
                            tc_index = 0
                        fn = getattr(tc, "function", None)
                        if not fn:
                            continue
                        if fn.name:
                            yielded_any = True
                            yield StreamChunk(tool_call_index=tc_index, tool_call_name=fn.name)
                        if fn.arguments:
                            yielded_any = True
                            yield StreamChunk(tool_call_index=tc_index, tool_call_delta=fn.arguments)

                # Stream termination signal
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason:
                    yielded_any = True
                    yield StreamChunk(finish_reason=finish_reason)

        except asyncio.CancelledError:
            logger.info("ModelGateway.stream_chat cancelled (barge-in). Closing stream.")
            raise
        except Exception as exc:
            if not yielded_any and self.fallback_gateway is not None and self._is_transient_failover_error(exc):
                fallback_exc = exc
            else:
                raise
        finally:
            if stream is not None:
                try:
                    await stream.close()
                except Exception as exc:
                    logger.debug("Ignored error closing cancelled/finished stream: %s", exc)

        if fallback_exc is not None and self.fallback_gateway is not None:
            logger.warning(
                "ModelGateway.stream_chat '%s' transient failure (HTTP %s); routing to fallback '%s'.",
                self.config.model,
                getattr(fallback_exc, "status_code", None),
                self.fallback_gateway.config.model,
            )
            async for fb_chunk in self.fallback_gateway.stream_chat(
                messages=raw_messages,
                tools=tools,
                temperature=temperature,
                parallel_tool_calls=parallel_tool_calls,
                timeout=timeout,
            ):
                yield fb_chunk

    @staticmethod
    def _sanitize_messages_for_provider(
        messages: list[dict[str, Any]],
        provider: str,
        model: str = "",
    ) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            tcs = msg.get("tool_calls")
            if not isinstance(tcs, list):
                cleaned.append(msg)
                continue
            if provider == "gemini":
                fixed_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    if "extra_content" not in tc and model.startswith("gemini-2.5"):
                        fixed_tcs.append({
                            **tc,
                            "extra_content": {"google": {"thought_signature": "skip_thought_signature_validator"}},
                        })
                    else:
                        fixed_tcs.append(tc)
                cleaned.append({**msg, "tool_calls": fixed_tcs})
            else:
                stripped_tcs = [{k: v for k, v in tc.items() if k != "extra_content"} for tc in tcs]
                cleaned.append({**msg, "tool_calls": stripped_tcs})
        return cleaned

    async def complete_chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        parallel_tool_calls: Optional[bool] = None,
        json_mode: bool = False,
        timeout: Optional[float] = None,
    ) -> CompletionResponse:
        """Non-streaming full completion (used by Reasoner and ConversationSummarizer).

        Returns a CompletionResponse containing both text content and any structured
        tool_calls so Reasoner can drive multi-step MCP execution loops.
        """
        resolved_temp = temperature if temperature is not None else self.config.temperature
        resolved_timeout = timeout if timeout is not None else self.config.timeout_seconds
        provider = self._resolved_provider()

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._sanitize_messages_for_provider(messages, provider, self.config.model),
            "temperature": resolved_temp,
            "max_completion_tokens": self.config.max_completion_tokens,
            "timeout": resolved_timeout,
        }
        if tools:
            kwargs["tools"] = tools
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if (
            self.config.reasoning_effort
            and (self.config.model.startswith("openai/gpt-oss-") or self.config.model.startswith("gemini-2.5-"))
        ):
            kwargs["reasoning_effort"] = self.config.reasoning_effort

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if self.fallback_gateway is not None and self._is_transient_failover_error(exc):
                logger.warning(
                    "ModelGateway '%s' transient failure (HTTP %s); routing to fallback '%s'.",
                    self.config.model,
                    status_code,
                    self.fallback_gateway.config.model,
                )
                return await self.fallback_gateway.complete_chat(
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    parallel_tool_calls=parallel_tool_calls,
                    json_mode=json_mode,
                    timeout=timeout,
                )
            raise
        choices = getattr(response, "choices", None) or []
        if not choices:
            logger.warning("ModelGateway.complete_chat received empty choices list.")
            return CompletionResponse(content="", tool_calls=(), finish_reason="empty")

        choice = choices[0]
        message = choice.message

        parsed_calls: list[ToolCallRequest] = []
        raw_calls = getattr(message, "tool_calls", None) or []
        for tc in raw_calls:
            fn = getattr(tc, "function", None)
            if not fn or not fn.name:
                continue
            extra_payload: Optional[dict[str, Any]] = None
            if hasattr(tc, "model_dump"):
                try:
                    dumped = tc.model_dump(exclude_none=True)
                    if isinstance(dumped, dict) and "extra_content" in dumped:
                        extra_payload = {"extra_content": dumped["extra_content"]}
                except Exception:
                    pass
            parsed_calls.append(
                ToolCallRequest(
                    call_id=getattr(tc, "id", "") or "",
                    name=fn.name,
                    arguments_raw=fn.arguments or "{}",
                    extra_payload=extra_payload,
                )
            )

        return CompletionResponse(
            content=message.content or "",
            tool_calls=tuple(parsed_calls),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    async def prewarm(self) -> None:
        """Opens the underlying HTTPS/TLS connection pool at boot with zero tokens spent."""
        models_res = getattr(self._client, "models", None)
        list_fn = getattr(models_res, "list", None) if models_res is not None else None
        if callable(list_fn):
            try:
                await list_fn()
            except Exception as exc:
                logger.debug("ModelGateway prewarm skipped: %s", exc)
        if self.fallback_gateway is not None:
            await self.fallback_gateway.prewarm()

    async def aclose(self) -> None:
        """Cleanly shuts down the underlying HTTP client."""
        await self._client.close()
        if self.fallback_gateway is not None:
            await self.fallback_gateway.aclose()
