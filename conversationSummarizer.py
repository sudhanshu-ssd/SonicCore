"""
conversationSummarizer.py — Asynchronous Rolling Context Summarizer for SonicCore.

Stage 7: Context & Runtime Integration Plane.

Architectural Guarantees:
  1. Off-Hot-Path Execution:
     Never blocks Talker's <500ms voice TTFT path. Runs asynchronously after turns
     accumulate past configurable message/token thresholds.
  2. Single-Writer Compliance:
     Pure summarization component: NEVER mutates SessionState directly. Returns an
     immutable `SummaryUpdate` envelope stamped with `(session_id, conversation_revision,
     summarized_until_count)` so RuntimeOrchestrator applies the update atomically.
  3. Bounded Prompt Headroom:
     Compacts aged-out history into a concise rolling summary while keeping recent raw
     turns intact for natural conversational continuity.
  4. Fail-Safe Degradation:
     In offline mode or on gateway errors, computes a compact extractive fallback or
     returns None without crashing runtime orchestration.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from typing import Optional, Sequence

from contextBuilder import TokenEstimator
from contracts import MessageRecord
from modelGateway import ModelGateway

logger = logging.getLogger("SonicCore.ConversationSummarizer")


_SUMMARIZER_SYSTEM_PROMPT = """You are a concise memory compressor for a live voice AI assistant runtime.
Fold the older dialogue turns into the running conversation summary.

Preserve strictly in priority order:
1. Durable user identity details (name, company, email addresses, preferences).
2. Explicit user corrections, constraints, decisions made, and clarifications given.
3. Active background tasks, replaced/cancelled tasks, and pending or resolved approvals.
4. Generated artifact IDs, filenames, and completed task outcomes.
5. Essential conversational context from remaining turns.

Write clean plain text within the length budget. No filler."""


@dataclass(frozen=True, slots=True)
class SummarizerConfig:
    """Configuration controlling off-path incremental rolling summarization."""
    trigger_messages: int = 10            # Summarize once raw history reaches this count
    keep_recent_messages: int = 8         # Leave the newest N raw messages untouched
    min_new_messages_per_run: int = 4     # Wait until at least K newly evicted turns exist
    trigger_tokens: int = 2200            # Or trigger early if raw history tokens exceed this
    max_summary_chars: int = 1500         # Hard ceiling on stored rolling_summary length
    max_chunk_chars: int = 4000           # Truncate transcript passed to summarizer LLM
    temperature: float = 0.2
    timeout_seconds: float = 12.0
    offline_mode: bool = False

    def __post_init__(self) -> None:
        if self.keep_recent_messages < 2:
            raise ValueError("keep_recent_messages must be >= 2.")
        if self.trigger_messages <= self.keep_recent_messages:
            raise ValueError("trigger_messages must exceed keep_recent_messages.")
        if self.min_new_messages_per_run < 1:
            raise ValueError("min_new_messages_per_run must be >= 1.")


@dataclass(frozen=True, slots=True)
class SummaryUpdate:
    """Pure, immutable summary proposal returned to RuntimeOrchestrator."""
    session_id: str
    conversation_revision: int
    rolling_summary: str
    summarized_until_count: int
    compacted_messages: int


class ConversationSummarizer:
    """Off-path incremental summarizer keeping long sessions inside token budgets."""

    def __init__(
        self,
        gateway: Optional[ModelGateway] = None,
        config: Optional[SummarizerConfig] = None,
    ) -> None:
        self.gateway = gateway
        self.config = config or SummarizerConfig()

    def should_summarize(
        self,
        history: Sequence[MessageRecord],
        *,
        already_summarized_count: int = 0,
    ) -> bool:
        """Fast check determining whether enough aged-out messages exist to compact."""
        total = len(history)
        evictable_end = total - self.config.keep_recent_messages
        if evictable_end <= already_summarized_count:
            return False

        new_to_compact = evictable_end - already_summarized_count
        if new_to_compact < self.config.min_new_messages_per_run:
            return False

        if total >= self.config.trigger_messages:
            return True

        est_tokens = sum(4 + TokenEstimator.estimate_text(m.content) for m in history)
        return est_tokens >= self.config.trigger_tokens

    async def summarize(
        self,
        *,
        session_id: str,
        conversation_revision: int,
        history: Sequence[MessageRecord],
        previous_summary: str = "",
        already_summarized_count: int = 0,
    ) -> Optional[SummaryUpdate]:
        """Produces an updated rolling summary over newly aged-out turns.

        Safe to call from a background asyncio task; returns None if below threshold
        or if summarization cannot make progress.
        """
        if not self.should_summarize(history, already_summarized_count=already_summarized_count):
            return None

        evictable_end = max(0, len(history) - self.config.keep_recent_messages)
        start_idx = max(0, min(already_summarized_count, evictable_end))
        slice_to_compact = list(history[start_idx:evictable_end])
        if not slice_to_compact:
            return None

        included_lines: list[str] = []
        included_msg_count = 0
        used_chars = 0

        for msg in slice_to_compact:
            tag = " [interrupted]" if (msg.role == "assistant" and msg.was_interrupted) else ""
            clean = " ".join(msg.content.strip().split())
            line = f"[turn {msg.turn_id}] {msg.role}{tag}: {clean}" if clean else ""
            line_cost = (len(line) + 1) if line else 0

            # Stop advancing before exceeding max_chunk_chars (always advance at least 1 message)
            if included_msg_count > 0 and line_cost > 0 and (used_chars + line_cost) > self.config.max_chunk_chars:
                break

            if line:
                if line_cost > self.config.max_chunk_chars and included_msg_count == 0:
                    line = line[: max(40, self.config.max_chunk_chars - 3)] + "..."
                    line_cost = len(line)
                included_lines.append(line)
                used_chars += line_cost
            included_msg_count += 1

        new_cursor = start_idx + included_msg_count

        if not included_lines:
            return SummaryUpdate(
                session_id=session_id,
                conversation_revision=conversation_revision,
                rolling_summary=previous_summary[: self.config.max_summary_chars],
                summarized_until_count=new_cursor,
                compacted_messages=included_msg_count,
            )

        transcript_block = "\n".join(included_lines)

        # Deterministic offline fallback (tests / offline_mode / missing gateway)
        if self.config.offline_mode or self.gateway is None:
            merged = self._deterministic_merge(previous_summary, included_lines)
            return SummaryUpdate(
                session_id=session_id,
                conversation_revision=conversation_revision,
                rolling_summary=merged[: self.config.max_summary_chars],
                summarized_until_count=new_cursor,
                compacted_messages=included_msg_count,
            )

        user_prompt_parts: list[str] = []
        if previous_summary.strip():
            user_prompt_parts.append(f"EXISTING SUMMARY:\n{previous_summary.strip()}")
        user_prompt_parts.append(f"NEW AGED-OUT TURNS:\n{transcript_block}")
        user_prompt_parts.append("Produce the updated merged summary:")

        messages = [
            {"role": "system", "content": _SUMMARIZER_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_prompt_parts)},
        ]

        try:
            resp = await asyncio.wait_for(
                self.gateway.complete_chat(
                    messages=messages,
                    temperature=self.config.temperature,
                ),
                timeout=self.config.timeout_seconds,
            )
            summary_text = resp.content.strip()
            if not summary_text:
                summary_text = self._deterministic_merge(previous_summary, included_lines)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("ConversationSummarizer: LLM call failed (%s); falling back locally.", exc)
            summary_text = self._deterministic_merge(previous_summary, included_lines)

        if len(summary_text) > self.config.max_summary_chars:
            summary_text = summary_text[: self.config.max_summary_chars - 3].rstrip() + "..."

        return SummaryUpdate(
            session_id=session_id,
            conversation_revision=conversation_revision,
            rolling_summary=summary_text,
            summarized_until_count=new_cursor,
            compacted_messages=included_msg_count,
        )

    def _deterministic_merge(self, previous_summary: str, new_lines: Sequence[str]) -> str:
        """Compact deterministic summary merger used offline or on LLM timeout."""
        kept_prev = [ln.strip() for ln in previous_summary.splitlines() if ln.strip()]
        # Keep most salient recent bullets within budget
        compact_new = [
            ln if len(ln) <= 180 else ln[:177] + "..."
            for ln in new_lines
        ]
        combined = kept_prev + compact_new
        joined = "\n".join(combined)
        if len(joined) > self.config.max_summary_chars:
            # Prefer preserving newer summary lines from the tail while keeping head context
            tail_budget = max(200, self.config.max_summary_chars - 4)
            joined = "..." + joined[-tail_budget:]
        return joined
