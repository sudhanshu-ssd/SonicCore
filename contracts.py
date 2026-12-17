from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import time

# ============================================================================
# 1. CORE ENUMS & LIFECYCLES
# ============================================================================

class TaskStatus(str, Enum):
    CREATED = "CREATED"                    # Proposal received, not yet scheduled
    QUEUED = "QUEUED"                      # In scheduler queue waiting for concurrency slot
    RUNNING = "RUNNING"                    # Reasoner or tool is actively executing
    WAITING_APPROVAL = "WAITING_APPROVAL"  # HITL gate: paused awaiting human confirmation
    SUCCEEDED = "SUCCEEDED"                # Successfully completed with valid result
    FAILED = "FAILED"                      # Terminal execution failure
    CANCELLED = "CANCELLED"                # Explicitly stopped upon request
    SUPERSEDED = "SUPERSEDED"              # User changed intent; result rendered obsolete
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"    # Timeout on external side-effect; cannot confirm state


class AgentDecisionType(str, Enum):
    FINAL_RESPONSE = "FINAL_RESPONSE"           # Direct conversational reply to user
    CLARIFICATION_REQUEST = "CLARIFY"           # Needs missing parameter from caller
    TASK_PROPOSAL = "PROPOSE_TASK"              # Long-running task without immediate voice
    RESPONSE_WITH_TASK = "RESPONSE_WITH_TASK"   # Voice acknowledgement + parallel task execution
    APPROVAL_RESOLUTION = "RESOLVE_APPROVAL"   # Voice approval/denial of pending HITL action
    TASK_CANCELLATION = "CANCEL_TASK"           # User explicitly cancelled an active background task
    ERROR = "ERROR"                             # Malformed, truncated, or invalid LLM tool output


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"


# ============================================================================
# 2. DIALOGUE & CONTEXT MODELS
# ============================================================================

@dataclass(frozen=True, slots=True)
class MessageRecord:
    message_id: str
    session_id: str
    role: str                                   # "system" | "user" | "assistant" | "tool"
    content: str
    turn_id: int
    was_interrupted: bool = False
    timestamp: float = field(default_factory=time.time)  # UTC epoch seconds for Postgres compatibility


@dataclass(frozen=True, slots=True)
class ToolReceipt:
    """Compact structured summary of a tool execution (preserves prompt budget)."""
    tool_call_id: str
    tool_name: str
    summary: str                                # e.g. "Extracted 4 pages for Acme Robotics"
    success: bool
    output_ref: Optional[str] = None            # File path or DB artifact ID
    timestamp: float = field(default_factory=time.time)
    conversation_revision: int = 0              # Task-scope revision of the originating task


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Bounded, role-specific view projected by ContextBuilder."""
    session_id: str
    turn_id: int
    conversation_revision: int                  # Revision at snapshot time (fences stale LLM replies)
    role: str                                   # "talker" | "reasoner"
    messages: list[MessageRecord]
    active_tasks: list[TaskRecord]
    recent_receipts: list[ToolReceipt]
    pending_approvals: list[ApprovalRequest]    # Injected so Talker recognizes user approval/denial
    rolling_summary: str                        # Distilled summary of turns pruned from messages
    relevant_memories: list[str]
    retrieved_passages: list[str]               # Top-k RAG passages (empty list if no retrieval done)
    estimated_tokens: int                       # Estimated token size of the prompt envelope
    created_at: float = field(default_factory=time.time)


# ============================================================================
# 3. AGENT DECISIONS & TASK EXECUTION MODELS
# ============================================================================

@dataclass(frozen=True, slots=True)
class TaskProposal:
    """Proposed intent emitted by Talker LLM.
    
    Security Guarantee: LLM ONLY proposes intent and arguments.
    TaskCoordinator assigns authoritative task_id and enforces approval policy.
    Semantic Task Control:
      - `supersedes_task_ids`: Existing background task IDs explicitly replaced or
        updated by this proposal (e.g. user switches company email -> Tokyo travel).
      - `bumps_conversation_revision`: True only on full direction resets where all
        older background tasks and pending approvals must be invalidated cleanly.
    """
    tool_name: str
    arguments: dict[str, Any]
    intent_summary: str
    supersedes_task_ids: tuple[str, ...] = ()
    bumps_conversation_revision: bool = False


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Human-in-the-Loop decision emitted when user resolves an approval via voice."""
    approval_id: str
    decision: str                               # "APPROVE" | "DENY"


@dataclass(frozen=True, slots=True)
class AgentDecision:
    """Validated structured output produced by Talker.

    Enforces strict decision invariants in __post_init__ so malformed envelopes
    can never silently enter RuntimeOrchestrator.
    """
    decision_type: AgentDecisionType
    spoken_text: Optional[str] = None
    proposal: Optional[TaskProposal] = None
    approval_decision: Optional[ApprovalDecision] = None  # Populated on APPROVAL_RESOLUTION
    missing_field: Optional[str] = None         # Populated on CLARIFICATION_REQUEST (e.g. "recipient_email")
    cancelled_task_id: Optional[str] = None     # Populated on TASK_CANCELLATION
    cancellation_reason: Optional[str] = None   # Populated on TASK_CANCELLATION
    bumps_conversation_revision: bool = False   # Set True on explicit semantic topic reset
    speech_already_streamed: bool = False       # Prevents Orchestrator from double-speaking streamed text
    conversation_revision: int = 0              # Revision when decision was generated (fences stale responses)
    error: Optional[str] = None                 # Populated on ERROR (internal diagnostic for X-Ray)
    turn_id: int = 0                            # Originating turn_id from ContextSnapshot (fences out-of-order turns)

    def __post_init__(self) -> None:
        has_speech = bool(self.spoken_text and self.spoken_text.strip())
        if self.decision_type == AgentDecisionType.FINAL_RESPONSE:
            if not has_speech:
                raise ValueError("FINAL_RESPONSE requires non-empty spoken_text.")
        elif self.decision_type == AgentDecisionType.CLARIFICATION_REQUEST:
            if not has_speech or not (self.missing_field and self.missing_field.strip()):
                raise ValueError("CLARIFICATION_REQUEST requires both spoken_text and missing_field.")
        elif self.decision_type == AgentDecisionType.TASK_PROPOSAL:
            if self.proposal is None:
                raise ValueError("TASK_PROPOSAL requires a non-None proposal.")
        elif self.decision_type == AgentDecisionType.RESPONSE_WITH_TASK:
            if not has_speech or self.proposal is None:
                raise ValueError("RESPONSE_WITH_TASK requires both spoken_text and proposal.")
        elif self.decision_type == AgentDecisionType.APPROVAL_RESOLUTION:
            if not has_speech or self.approval_decision is None:
                raise ValueError("APPROVAL_RESOLUTION requires both spoken_text and approval_decision.")
        elif self.decision_type == AgentDecisionType.TASK_CANCELLATION:
            if not has_speech or not (self.cancelled_task_id and self.cancelled_task_id.strip()):
                raise ValueError("TASK_CANCELLATION requires both spoken_text and cancelled_task_id.")
        elif self.decision_type == AgentDecisionType.ERROR:
            if not has_speech or not (self.error and self.error.strip()):
                raise ValueError("ERROR requires both spoken_text and an error reason.")


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Authoritative task aggregate managed by TaskCoordinator."""
    task_id: str
    session_id: str
    turn_id: int
    conversation_revision: int
    tool_name: str
    arguments: dict[str, Any]
    status: TaskStatus
    intent_summary: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None


# ============================================================================
# 4. HUMAN-IN-THE-LOOP (HITL) APPROVAL MODELS
# ============================================================================

@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    approval_id: str
    task_id: str
    session_id: str
    conversation_revision: int
    action_name: str
    parameters_hash: str                        # SHA-256 hash of arguments; protects against tampering
    summary: str                                # User-facing explanation
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Execution metadata passed to modern MCP ToolRunners."""
    session_id: str
    task_id: str
    turn_id: int
    conversation_revision: int
    tool_name: str
    approval_id: Optional[str] = None
    approval_hash: Optional[str] = None
    idempotency_key: Optional[str] = None
    is_approved_action: bool = False


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    session_id: str
    turn_id: int
    conversation_revision: int
    tool_name: str
    output: Any
    receipt: ToolReceipt
    status: TaskStatus
    intent_summary: str = ""
    approval_request: Optional[ApprovalRequest] = None


# ============================================================================
# 5. SINGLE-WRITER IN-MEMORY SESSION AGGREGATE
# ============================================================================

@dataclass(slots=True)
class SessionState:
    """Authoritative in-memory aggregate for one live call (mutated solely by RuntimeOrchestrator)."""

    # --- Identity & Global Revision ---
    session_id: str
    user_id: str = "guest_demo_user"
    conversation_revision: int = 0

    # --- Dialogue History (Read by ContextBuilder) ---
    turn_id: int = 0
    history: list[MessageRecord] = field(default_factory=list)
    rolling_summary: str = ""
    cached_memories: list[str] = field(default_factory=list)

    # --- Execution & Reasoning (Read by TaskCoordinator) ---
    active_tasks: dict[str, TaskRecord] = field(default_factory=dict)
    completed_receipts: list[ToolReceipt] = field(default_factory=list)
    pending_approvals: dict[str, ApprovalRequest] = field(default_factory=dict)

    # --- Output Egress (Read by TurnHandler / OutputController) ---
    generation_id: int = 0
    active_candidate: bool = False
    is_committed: bool = False
