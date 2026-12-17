"""
talker.py — Conversational Voice Intelligence for SonicCore.

Talker is the voice-facing LLM component. It evaluates each committed user turn
and produces a strictly validated AgentDecision:
  - FINAL_RESPONSE:        Plain spoken text streamed to TTS (no background work).
  - RESPONSE_WITH_TASK:    Spoken holding sentence + ONE high-level TaskProposal for Reasoner.
  - TASK_PROPOSAL:         High-level TaskProposal emitted with no spoken text (Orchestrator
                           plays a quick fallback holding phrase so user never hears dead air).
  - CLARIFICATION_REQUEST: Required parameter (e.g. recipient_email) is missing; guarantees
                           the clarification question always reaches the user.
  - ERROR:                 Malformed, truncated (finish_reason="length"), unrecognized, or
                           unexpected multi-tool output — NEVER silently downgraded to FINAL_RESPONSE.

Speech Ownership Contract:
  AgentDecision.speech_already_streamed is True whenever Talker already pushed the
  spoken_text through on_speech_chunk. RuntimeOrchestrator MUST check this flag so it
  never double-speaks streamed text (only saves it to history).

Talker NEVER mutates SessionState. It returns a pure AgentDecision envelope stamped
with snapshot.conversation_revision. RuntimeOrchestrator is the sole writer.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Optional

from contracts import (
    AgentDecision,
    AgentDecisionType,
    ApprovalDecision,
    SessionState,
    TaskProposal,
)
from contextBuilder import ContextBuilder
from modelGateway import ModelGateway

logger = logging.getLogger(__name__)


# ============================================================================
# 1. TALKER TOOL SCHEMAS (HIGH-LEVEL GOAL DELEGATION & CLARIFICATION)
# ============================================================================

PROPOSE_TASK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "propose_background_task",
        "description": (
            "Call this ONLY when the user explicitly asks to create a downloadable Word (.docx) or Excel (.xlsx) "
            "report/spreadsheet, perform live web research, or prepare/send an email. "
            "Propose ONE high-level goal — the background Reasoner will decompose it into tool steps. "
            "Do NOT call this for normal conversation, questions asking to read/summarize/tell them about an uploaded "
            "Context Doc, PDF, Markdown file, or vector DB (answer directly from <external_reference_data> instead), "
            "or when required email details are missing."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "spoken_acknowledgment": {
                    "type": "string",
                    "description": (
                        "Your own natural, brief 1-sentence voice reply acknowledging this specific "
                        "task while it starts in the background (e.g. 'The travel report on India is "
                        "underway — what else would you like to talk about?')."
                    ),
                },
                "tool_name": {
                    "type": "string",
                    "description": (
                        "High-level workflow category for Reasoner: use 'document_workflow' for Excel "
                        "spreadsheets (.xlsx) or document generation, 'research_and_report' for Word (.docx) "
                        "reports, 'web_research' for search-only tasks, or 'email_workflow' for email sending."
                    ),
                },
                "arguments": {
                    "type": "object",
                    "description": (
                        "Structured goal parameters extracted from the user "
                        "(e.g. {'company': 'Acme Robotics', 'recipient_email': 'cto@acme.com', 'format': 'docx'})."
                    ),
                },
                "intent_summary": {
                    "type": "string",
                    "description": "A clear  description of the complete end-to-end goal.",
                },
                "supersedes_task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional task_id(s) from [CURRENT BACKGROUND TASKS] that this new task replaces, "
                        "updates, or cancels-and-replaces (e.g. 'cancel X and research Y instead'). "
                        "Leave empty when starting an additive/unrelated parallel task or when no task is active."
                    ),
                },
                "bumps_conversation_revision": {
                    "type": "boolean",
                    "description": (
                        "Set true ONLY if the user explicitly restarted or pivoted the entire session scope "
                        "so all prior background tasks and pending approvals must be invalidated."
                    ),
                },
            },
            "required": ["tool_name", "arguments", "intent_summary"],
        },
    },
}

REQUEST_CLARIFICATION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "request_clarification",
        "description": (
            "Call this when the user asks for a task (such as emailing a report or researching "
            "a company) but a required parameter (like recipient_email or company_name) is missing. "
            "Ask a brief, natural spoken question to collect the missing detail."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "missing_field": {
                    "type": "string",
                    "description": "Name of the missing required parameter (e.g. 'recipient_email', 'company_name').",
                },
                "question": {
                    "type": "string",
                    "description": "Brief conversational question to ask the user (e.g. 'What email address should I send the report to?').",
                },
            },
            "required": ["missing_field", "question"],
        },
    },
}

RESOLVE_APPROVAL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "resolve_pending_approval",
        "description": (
            "Call this tool ONLY when [PENDING HUMAN APPROVALS] lists an active pending approval "
            "and the user speaks to approve or deny it. NEVER call this to initiate a new email — "
            "use propose_background_task instead. Pass the exact approval_id and 'APPROVE' or 'DENY'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "approval_id": {
                    "type": "string",
                    "description": "Exact approval_id from [PENDING HUMAN APPROVALS].",
                },
                "decision": {
                    "type": "string",
                    "enum": ["APPROVE", "DENY"],
                    "description": "Whether the user approved ('APPROVE') or denied ('DENY') the action.",
                },
            },
            "required": ["approval_id", "decision"],
        },
    },
}

CANCEL_TASK_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cancel_background_task",
        "description": (
            "Call this tool ONLY when [CURRENT BACKGROUND TASKS] has an active task and the user explicitly "
            "wants to stop it WITHOUT starting a replacement task. If the user says 'cancel X and do Y instead', "
            "call propose_background_task for Y with supersedes_task_ids=[X's task_id] instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "spoken_acknowledgment": {
                    "type": "string",
                    "description": "Natural 1-sentence voice confirmation of cancelling this specific task.",
                },
                "task_id": {
                    "type": "string",
                    "description": "ID of the active task to cancel (e.g. 'task_12345').",
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for cancelling (e.g. 'user requested stop').",
                },
                "bumps_conversation_revision": {
                    "type": "boolean",
                    "description": "Set true ONLY if cancelling as part of a full topic reset across all tasks.",
                },
            },
            "required": ["task_id"],
        },
    },
}

TALKER_TOOLS: list[dict[str, Any]] = [
    PROPOSE_TASK_TOOL,
    REQUEST_CLARIFICATION_TOOL,
    RESOLVE_APPROVAL_TOOL,
    CANCEL_TASK_TOOL,
]

# Honest spoken fallback when a tool call is malformed, truncated, or invalid
_TOOL_ERROR_SPOKEN_FRESH = "Sorry, I ran into a snag setting that up. Could you repeat what you'd like me to do?"
_TOOL_ERROR_SPOKEN_CORRECTION = "Actually, I ran into a snag starting that task — could you repeat your request?"
_EMPTY_RESPONSE_FALLBACK = "I'm sorry, could you say that again?"


# Callback provided by RuntimeOrchestrator to push spoken text tokens to OutputController.
# Talker never imports OutputController directly.
OnSpeechChunk = Callable[[str], Awaitable[None]]


# ============================================================================
# 2. TALKER
# ============================================================================

class Talker:
    """Voice-facing LLM intelligence.

    Consumes a SessionState (read-only), projects a bounded ContextSnapshot(role="talker"),
    streams spoken text to TTS via callback, and returns a validated AgentDecision envelope.
    """

    def __init__(
        self,
        gateway: ModelGateway,
        context_builder: ContextBuilder,
    ) -> None:
        self._gateway = gateway
        self._context_builder = context_builder

    async def evaluate_turn(
        self,
        state: SessionState,
        on_speech_chunk: Optional[OnSpeechChunk] = None,
        *,
        retrieved_passages: Optional[list[str]] = None,
        relevant_memories: Optional[list[str]] = None,
    ) -> AgentDecision:
        """Evaluates the latest user turn and produces a validated AgentDecision.

        Called by RuntimeOrchestrator after a CommittedTurn event.
        """
        # 1. Build bounded context snapshot (stamps conversation_revision)
        snapshot = self._context_builder.build_snapshot(
            state,
            role="talker",
            retrieved_passages=retrieved_passages,
            relevant_memories=relevant_memories,
        )
        revision = snapshot.conversation_revision
        turn_id = snapshot.turn_id

        # 2. Convert to provider messages (Groq-compatible format)
        messages = self._context_builder.to_provider_messages(snapshot)

        # 3. Stream LLM response on two independent channels (single tool call enforced)
        spoken_parts: list[str] = []
        streamed_speech = False
        tool_call_indices: set[int] = set()
        tool_name_parts: list[str] = []
        tool_args_buffer: list[str] = []
        finish_reason: Optional[str] = None

        async def emit_speech(text: str) -> None:
            nonlocal streamed_speech
            if on_speech_chunk is not None:
                await on_speech_chunk(text)
                streamed_speech = True

        active_tools: list[dict[str, Any]] = [
            PROPOSE_TASK_TOOL,
            REQUEST_CLARIFICATION_TOOL,
        ]
        if snapshot.pending_approvals:
            active_tools.append(RESOLVE_APPROVAL_TOOL)
        if snapshot.active_tasks:
            active_tools.append(CANCEL_TASK_TOOL)

        async for chunk in self._gateway.stream_chat(
            messages=messages,
            tools=active_tools,
            parallel_tool_calls=False,
        ):
            # Channel 1: Spoken text — push to TTS immediately (<400ms TTFT)
            if chunk.text_delta:
                spoken_parts.append(chunk.text_delta)
                await emit_speech(chunk.text_delta)

            # Channel 2: Native tool call — track index & accumulate fragments safely
            if chunk.tool_call_name is not None or chunk.tool_call_delta is not None:
                idx = chunk.tool_call_index if chunk.tool_call_index is not None else 0
                tool_call_indices.add(idx)
                if idx == 0:
                    if chunk.tool_call_name:
                        tool_name_parts.append(chunk.tool_call_name)
                    if chunk.tool_call_delta:
                        tool_args_buffer.append(chunk.tool_call_delta)

            if chunk.finish_reason:
                finish_reason = chunk.finish_reason

        # 4. Assemble and validate the final AgentDecision
        spoken_text = "".join(spoken_parts).strip() if spoken_parts else None
        tool_name = "".join(tool_name_parts).strip()
        raw_tool_args = "".join(tool_args_buffer)
        attempted_tool_call = bool(tool_call_indices or tool_name or raw_tool_args or finish_reason == "tool_calls")

        # Helper to return an honest ERROR decision (never silently downgrade failed tool calls!)
        async def build_tool_error(reason: str) -> AgentDecision:
            logger.error("Talker rejected invalid tool call (%s). Tool=%r", reason, tool_name)
            if spoken_text:
                correction = f" {_TOOL_ERROR_SPOKEN_CORRECTION}"
                await emit_speech(correction)
                final_spoken = f"{spoken_text}{correction}"
            else:
                await emit_speech(_TOOL_ERROR_SPOKEN_FRESH)
                final_spoken = _TOOL_ERROR_SPOKEN_FRESH
            return AgentDecision(
                decision_type=AgentDecisionType.ERROR,
                spoken_text=final_spoken,
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                error=reason,
                turn_id=turn_id,
            )

        # Guard 1: Reject unexpected multiple tool calls instead of merging arguments
        if len(tool_call_indices) > 1:
            return await build_tool_error(f"multiple_tool_calls_rejected: indices={sorted(tool_call_indices)}")

        # Guard 2: Reject truncated structured tool responses (finish_reason == "length")
        if attempted_tool_call and finish_reason == "length":
            return await build_tool_error("truncated_tool_call_length_limit")

        # Path A: Background task proposal
        if attempted_tool_call and tool_name == "propose_background_task":
            proposal = self._parse_tool_call_args(raw_tool_args)
            if proposal is None:
                return await build_tool_error("malformed_task_proposal_json")
            if not spoken_text:
                ack = self._extract_spoken_ack(raw_tool_args)
                if ack:
                    await emit_speech(ack)
                    spoken_text = ack
            decision_type = (
                AgentDecisionType.RESPONSE_WITH_TASK
                if spoken_text
                else AgentDecisionType.TASK_PROPOSAL
            )
            return AgentDecision(
                decision_type=decision_type,
                spoken_text=spoken_text,
                proposal=proposal,
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                turn_id=turn_id,
            )

        # Path B: Clarification request (missing required parameter before starting a task)
        if attempted_tool_call and tool_name == "request_clarification":
            clarification = self._parse_clarification_args(raw_tool_args)
            if clarification is None:
                return await build_tool_error("malformed_clarification_json")

            missing_field, question = clarification
            # Guarantee the actual clarification question ALWAYS reaches the user —
            # even if the model already streamed a lead-in like "I need one more detail."
            if not spoken_text:
                await emit_speech(question)
                spoken_text = question
            elif question.lower() not in spoken_text.lower():
                suffix = f" {question}"
                await emit_speech(suffix)
                spoken_text = f"{spoken_text}{suffix}"

            return AgentDecision(
                decision_type=AgentDecisionType.CLARIFICATION_REQUEST,
                spoken_text=spoken_text,
                missing_field=missing_field,
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                turn_id=turn_id,
            )

        # Path C: Approval resolution (user spoke to approve or deny a pending action)
        if attempted_tool_call and tool_name == "resolve_pending_approval":
            parsed_app = self._parse_approval_args(raw_tool_args)
            if parsed_app is None:
                return await build_tool_error("malformed_approval_decision_json")

            approval_id, decision = parsed_app
            fallback_spoken = (
                "Got it, processing your approval for that action now."
                if decision == "APPROVE"
                else "Got it, recording your denial for that action now."
            )
            if not spoken_text:
                await emit_speech(fallback_spoken)
                spoken_text = fallback_spoken

            return AgentDecision(
                decision_type=AgentDecisionType.APPROVAL_RESOLUTION,
                spoken_text=spoken_text,
                approval_decision=ApprovalDecision(approval_id=approval_id, decision=decision),
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                turn_id=turn_id,
            )

        # Path D: Task cancellation (user spoke to cancel an active background task)
        if attempted_tool_call and tool_name == "cancel_background_task":
            parsed_cancel = self._parse_cancel_args(raw_tool_args)
            if parsed_cancel is None:
                return await build_tool_error("malformed_task_cancellation_json")

            cancelled_task_id, cancel_reason, bump_revision = parsed_cancel
            fallback_spoken = self._extract_spoken_ack(raw_tool_args) or "Checking on cancelling that task now."
            if not spoken_text:
                await emit_speech(fallback_spoken)
                spoken_text = fallback_spoken

            return AgentDecision(
                decision_type=AgentDecisionType.TASK_CANCELLATION,
                spoken_text=spoken_text,
                cancelled_task_id=cancelled_task_id,
                cancellation_reason=cancel_reason,
                bumps_conversation_revision=bump_revision,
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                turn_id=turn_id,
            )

        # Guard 3: Any other unrecognized or incomplete tool call -> explicit ERROR
        if attempted_tool_call:
            return await build_tool_error(f"unrecognized_tool_call: {tool_name!r}")

        # Path D: Pure conversational response
        if spoken_text:
            return AgentDecision(
                decision_type=AgentDecisionType.FINAL_RESPONSE,
                spoken_text=spoken_text,
                speech_already_streamed=streamed_speech,
                conversation_revision=revision,
                turn_id=turn_id,
            )

        # Edge case: LLM returned nothing usable
        logger.warning("Talker received empty response from LLM. Returning fallback.")
        await emit_speech(_EMPTY_RESPONSE_FALLBACK)
        return AgentDecision(
            decision_type=AgentDecisionType.FINAL_RESPONSE,
            spoken_text=_EMPTY_RESPONSE_FALLBACK,
            speech_already_streamed=streamed_speech,
            conversation_revision=revision,
            turn_id=turn_id,
        )

    def _parse_json_object(self, raw_args: str) -> Optional[dict[str, Any]]:
        """Safely strips markdown fences and decodes a JSON object."""
        try:
            cleaned = raw_args.strip()
            if not cleaned:
                return None
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                logger.error("Talker tool call JSON was not an object: %r", type(parsed).__name__)
                return None
            return parsed
        except (json.JSONDecodeError, TypeError) as e:
            logger.error("Talker failed to parse tool call JSON: %s. Raw: %s", e, raw_args[:200])
            return None

    def _extract_spoken_ack(self, raw_args: str) -> Optional[str]:
        parsed = self._parse_json_object(raw_args)
        if not parsed:
            return None
        raw_ack = parsed.get("spoken_acknowledgment")
        if isinstance(raw_ack, str) and raw_ack.strip():
            return raw_ack.strip()
        return None

    def _parse_tool_call_args(self, raw_args: str) -> Optional[TaskProposal]:
        """Parses accumulated tool call JSON into a validated TaskProposal."""
        parsed = self._parse_json_object(raw_args)
        if not parsed:
            return None

        tool_name = parsed.get("tool_name")
        arguments = parsed.get("arguments", {})
        intent_summary = parsed.get("intent_summary", "Background task requested by user")

        if not isinstance(tool_name, str) or not tool_name.strip():
            logger.error("Talker tool call missing valid tool_name: %r", raw_args[:200])
            return None
        if not isinstance(arguments, dict):
            logger.error("Talker tool call arguments must be a dict, got %r", type(arguments).__name__)
            return None

        supersedes_raw = parsed.get("supersedes_task_ids", ())
        supersedes_clean: list[str] = []
        if isinstance(supersedes_raw, str):
            s = supersedes_raw.strip()
            if s:
                supersedes_clean.append(s)
        elif isinstance(supersedes_raw, (list, tuple)):
            for item in supersedes_raw:
                if not isinstance(item, str):
                    logger.error("supersedes_task_ids must contain strings only, got %r", type(item).__name__)
                    return None
                s = item.strip()
                if s and s not in supersedes_clean:
                    supersedes_clean.append(s)
        else:
            logger.error("supersedes_task_ids must be list[str], got %r", type(supersedes_raw).__name__)
            return None

        bump_rev = self._parse_strict_bool(parsed.get("bumps_conversation_revision", False))
        if bump_rev is None:
            logger.error("bumps_conversation_revision must be a boolean, got %r", parsed.get("bumps_conversation_revision"))
            return None

        return TaskProposal(
            tool_name=tool_name.strip(),
            arguments=arguments,
            intent_summary=str(intent_summary),
            supersedes_task_ids=tuple(supersedes_clean),
            bumps_conversation_revision=bump_rev,
        )

    @staticmethod
    def _parse_strict_bool(val: Any) -> Optional[bool]:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no"}:
                return False
        return None

    def _parse_clarification_args(self, raw_args: str) -> Optional[tuple[str, str]]:
        """Parses request_clarification JSON into (missing_field, question)."""
        parsed = self._parse_json_object(raw_args)
        if not parsed:
            return None

        missing_field = parsed.get("missing_field")
        question = parsed.get("question")

        if not isinstance(missing_field, str) or not missing_field.strip():
            logger.error("Clarification tool call missing valid missing_field: %r", raw_args[:200])
            return None
        if not isinstance(question, str) or not question.strip():
            logger.error("Clarification tool call missing valid question: %r", raw_args[:200])
            return None

        return (missing_field.strip(), question.strip())

    def _parse_approval_args(self, raw_args: str) -> Optional[tuple[str, str]]:
        """Parses resolve_pending_approval JSON into (approval_id, decision)."""
        parsed = self._parse_json_object(raw_args)
        if not parsed:
            return None

        approval_id = parsed.get("approval_id")
        decision = parsed.get("decision")

        if not isinstance(approval_id, str) or not approval_id.strip():
            logger.error("Approval tool call missing valid approval_id: %r", raw_args[:200])
            return None
        if not isinstance(decision, str) or decision.strip().upper() not in {"APPROVE", "DENY"}:
            logger.error("Approval tool call missing valid decision ('APPROVE'/'DENY'): %r", raw_args[:200])
            return None

        return (approval_id.strip(), decision.strip().upper())

    def _parse_cancel_args(self, raw_args: str) -> Optional[tuple[str, str, bool]]:
        """Parses cancel_background_task JSON into (task_id, reason, bumps_conversation_revision)."""
        parsed = self._parse_json_object(raw_args)
        if not parsed:
            return None

        task_id = parsed.get("task_id")
        reason = parsed.get("reason", "User requested cancellation")
        bump_rev = self._parse_strict_bool(parsed.get("bumps_conversation_revision", False))
        if bump_rev is None:
            logger.error("Cancel tool call has non-boolean bumps_conversation_revision: %r", parsed.get("bumps_conversation_revision"))
            return None

        if not isinstance(task_id, str) or not task_id.strip():
            logger.error("Cancel tool call missing valid task_id: %r", raw_args[:200])
            return None

        return (task_id.strip(), str(reason).strip() if reason else "User requested cancellation", bump_rev)
