"""
toolRunner.py — Hardened MCP Tool Execution and Policy Enforcement Engine for SonicCore.

Stage 5: Tool & Approval Plane.

Security & Architectural Invariants:
  1. Authoritative Approval Verification:
     Verifies execution authorization against ApprovalManager, binding approval_id,
     task_id, session_id, conversation_revision, action_name, argument hash, and claim key.
     Forged execution contexts are rejected immediately.
  2. Concurrency-Safe Idempotency Ledger:
     Tracks in-flight executions with atomic claims (IN_FLIGHT -> SUCCEEDED / FAILED / OUTCOME_UNKNOWN).
     Concurrent callers for the same idempotency key wait for the active execution to complete
     and receive the cached result, eliminating duplicate dispatch races.
  3. Pre-Execution Schema Validation:
     Validates arguments against authoritative JSON schemas before dispatching to handlers.
  4. Per-Tool Hard Timeouts & Outcome Classification:
     Enforces strict asyncio.wait_for() deadlines. Consequential timeouts raise SideEffectTimeoutError
     classifying the outcome as indeterminate (OUTCOME_UNKNOWN).
  5. Opaque Artifact References:
     Standardizes on artifact_id for receipts and attachment references.
  6. Bounded Telemetry:
     Maintains a bounded circular buffer of recent execution receipts.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import inspect
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Set
import uuid

import httpx

from contracts import ToolExecutionContext, ToolReceipt
from reasoner import REASONER_TOOLS, compute_parameters_hash
from soniccore_mcp_server import SonicCoreToolRegistry

logger = logging.getLogger("SonicCore.ToolRunner")


# ============================================================================
# 1. EXCEPTIONS & EXECUTION MODELS
# ============================================================================

class ToolExecutionError(Exception):
    """Base exception for all tool execution failures."""
    pass


class PolicyViolationError(ToolExecutionError, PermissionError):
    """Raised when an unapproved consequential action is dispatched."""
    pass


class SideEffectTimeoutError(ToolExecutionError, TimeoutError):
    """Raised when an external side-effect times out with indeterminate state."""
    pass


class UnknownToolError(ToolExecutionError, KeyError):
    """Raised when attempting to execute an unregistered tool."""
    pass


class SchemaValidationError(ToolExecutionError, ValueError):
    """Raised when tool arguments fail authoritative JSON schema validation."""
    pass


class ExecutionState(str, Enum):
    """Atomic states for the execution ledger."""
    IN_FLIGHT = "IN_FLIGHT"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Complete execution envelope containing output, receipt, and metadata."""
    tool_name: str
    output: Any
    receipt: ToolReceipt
    execution_context: Optional[ToolExecutionContext] = None
    duration_seconds: float = 0.0
    was_cached: bool = False


@dataclass(slots=True)
class LedgerRecord:
    """Tracks state and results for an in-flight or completed idempotency key."""
    idempotency_key: str
    tool_name: str
    arguments_hash: str
    state: ExecutionState
    event: asyncio.Event
    result: Optional[ToolExecutionResult] = None
    error: Optional[Exception] = None


# ============================================================================
# 2. CONFIGURATION CONSTANTS
# ============================================================================

DEFAULT_TOOL_TIMEOUTS: dict[str, float] = {
    "web_search": 8.0,
    "fetch_page": 10.0,
    "create_docx": 3.0,
    "create_xlsx": 3.0,
    "email_create_draft": 2.0,
    "email_send": 6.0,
    "calculator": 1.0,
}

DEFAULT_CONSEQUENTIAL_TOOLS: frozenset[str] = frozenset({
    "email_send",
})

MAX_RECEIPT_HISTORY = 100
MAX_LEDGER_SIZE = 1000


# ============================================================================
# 3. TOOL RUNNER ENGINE
# ============================================================================

class ToolRunner:
    """Executes MCP tools under strict security, timeout, and race-safe idempotency policies."""

    def __init__(
        self,
        registry: Optional[SonicCoreToolRegistry] = None,
        approval_manager: Optional[Any] = None,
        *,
        durable_ledger: Optional[Any] = None,
        timeout_overrides: Optional[dict[str, float]] = None,
        consequential_tools: Optional[frozenset[str]] = None,
        default_timeout: float = 10.0,
        max_receipt_history: int = MAX_RECEIPT_HISTORY,
        max_ledger_size: int = MAX_LEDGER_SIZE,
        require_approval_manager: bool = False,
    ) -> None:
        """Initializes ToolRunner with tool registry, approval manager, and security policies."""
        self.registry = registry if registry is not None else SonicCoreToolRegistry()
        self.approval_manager = approval_manager
        self.durable_ledger = durable_ledger
        self.timeouts = dict(DEFAULT_TOOL_TIMEOUTS)
        if timeout_overrides:
            self.timeouts.update(timeout_overrides)
        self.consequential_tools = consequential_tools or DEFAULT_CONSEQUENTIAL_TOOLS
        self.default_timeout = default_timeout
        self.max_receipt_history = max_receipt_history
        self.max_ledger_size = max(1, max_ledger_size)
        self.require_approval_manager = require_approval_manager

        # Explicit allowlist of authorized tool handlers
        self._tool_handlers: dict[str, Callable[..., Any]] = {}
        for name in (
            "web_search",
            "fetch_page",
            "create_docx",
            "create_xlsx",
            "email_create_draft",
            "email_send",
            "calculator",
        ):
            if hasattr(self.registry, name):
                handler = getattr(self.registry, name)
                if callable(handler):
                    self._tool_handlers[name] = handler

        # Index tool JSON schemas for validation
        self._tool_schemas: dict[str, dict[str, Any]] = {}
        for tool_def in REASONER_TOOLS:
            func = tool_def.get("function", {})
            name = func.get("name")
            if name:
                self._tool_schemas[name] = func.get("parameters", {})

        # Concurrency-safe bounded idempotency ledger
        self._ledger: OrderedDict[str, LedgerRecord] = OrderedDict()
        self._receipt_history: deque[ToolReceipt] = deque(maxlen=self.max_receipt_history)
        self._lock = asyncio.Lock()

    # -------------------------------------------------------------------------
    # Core Invocation API (Reasoner Compatible)
    # -------------------------------------------------------------------------
    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        execution_context: Optional[ToolExecutionContext] = None,
    ) -> Any:
        """Invokes a tool and returns the raw tool output for Reasoner."""
        result = await self.execute(tool_name, arguments, execution_context)
        return result.output

    # -------------------------------------------------------------------------
    # Full Execution API (Enriched with ToolReceipt & Policy Enforcement)
    # -------------------------------------------------------------------------
    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        execution_context: Optional[ToolExecutionContext] = None,
    ) -> ToolExecutionResult:
        """Executes a tool under strict policy verification, schema validation, and race-safe ledger."""
        start_time = time.monotonic()

        # 1. Resolve Handler
        if tool_name not in self._tool_handlers:
            raise UnknownToolError(f"Tool '{tool_name}' is not in authorized tool registry.")
        handler = self._tool_handlers[tool_name]

        # 2. Schema Validation
        self._validate_schema(tool_name, arguments)

        # 3. Policy Enforcement: Consequential action check against ApprovalManager
        if tool_name in self.consequential_tools:
            await self._verify_consequential_policy(tool_name, arguments, execution_context)

        # 4. Concurrency-Safe Idempotency Check & In-Flight Reservation
        idempotency_key = execution_context.idempotency_key if execution_context else None
        args_hash = self._compute_arguments_hash(arguments)
        waiter_event: Optional[asyncio.Event] = None

        if idempotency_key:
            async with self._lock:
                if idempotency_key in self._ledger:   #should i hope that code should never go here cuz it means reasoner used 2 key again?
                    record = self._ledger[idempotency_key]
                    # Verify argument and action binding
                    if record.tool_name != tool_name or record.arguments_hash != args_hash:
                        raise ValueError(
                            f"Idempotency conflict: key '{idempotency_key}' was already registered for "
                            f"tool '{record.tool_name}' with different arguments."
                        )

                    if record.state == ExecutionState.SUCCEEDED and record.result is not None:
                        logger.info("ToolRunner: Idempotency cache hit for key '%s'", idempotency_key)
                        return replace(record.result, was_cached=True)

                    elif record.state == ExecutionState.IN_FLIGHT:
                        logger.info("ToolRunner: Concurrent execution detected for key '%s'. Waiting.", idempotency_key)
                        waiter_event = record.event

                    elif record.state == ExecutionState.OUTCOME_UNKNOWN:
                        raise SideEffectTimeoutError(
                            f"Action with key '{idempotency_key}' previously timed out with indeterminate outcome."
                        )

                    elif record.state == ExecutionState.FAILED:
                        if record.error:
                            raise record.error
                        raise ToolExecutionError(f"Action with key '{idempotency_key}' previously failed.")
                else:
                    # Atomically claim in-flight execution ownership
                    self._ledger[idempotency_key] = LedgerRecord(
                        idempotency_key=idempotency_key,
                        tool_name=tool_name,
                        arguments_hash=args_hash,
                        state=ExecutionState.IN_FLIGHT,
                        event=asyncio.Event(),
                    )

            # If another coroutine is already executing this exact action, wait for its result!
            if waiter_event is not None:
                await waiter_event.wait()
                async with self._lock:
                    record = self._ledger[idempotency_key]
                    if record.state == ExecutionState.SUCCEEDED and record.result is not None:
                        return replace(record.result, was_cached=True)
                    if record.error:
                        raise record.error
                    raise ToolExecutionError(f"Concurrent execution for key '{idempotency_key}' failed.")

        # 4b. Persistent DB Idempotency Claim (survives process restarts & crashes)
        if self.durable_ledger is not None and idempotency_key:
            cached_or_none = await self._acquire_persistent_execution(
                idempotency_key=idempotency_key,
                tool_name=tool_name,
                arguments=arguments,
                args_hash=args_hash,
                execution_context=execution_context,
                start_time=start_time,
            )
            if cached_or_none is not None:
                return cached_or_none

        # 5. Prepare execution arguments
        call_kwargs = dict(arguments)
        if tool_name in self.consequential_tools and execution_context:
            call_kwargs["approval_id"] = execution_context.approval_id
            call_kwargs["approval_hash"] = execution_context.approval_hash
            if idempotency_key and self._handler_accepts_kwarg(handler, "idempotency_key"):
                call_kwargs["idempotency_key"] = idempotency_key

        # 6. Execute with hard timeout
        timeout = self.timeouts.get(tool_name, self.default_timeout)
        try:
            has_loop = False
            try:
                asyncio.get_running_loop()
                has_loop = True
            except RuntimeError:
                has_loop = False

            if has_loop and timeout > 0:
                output = await asyncio.wait_for(handler(**call_kwargs), timeout=timeout)  #handler is our mcp server func right .hmm we arent calling mcp server but direct fucntion from the registttry server is for reusme and claude desktop ,right ?well  i dont wanna create a mcp client too lol
            else:
                output = await handler(**call_kwargs)

        except httpx.ConnectTimeout as exc:
            # Connection never succeeded; remote email server could not have received dispatch.
            if self.durable_ledger is not None and idempotency_key:
                await self.durable_ledger.mark_failed(
                    idempotency_key,
                    error_message=str(exc) or "Connection timed out before dispatch",
                )
            if idempotency_key:
                async with self._lock:
                    if idempotency_key in self._ledger:
                        rec = self._ledger[idempotency_key]
                        rec.state = ExecutionState.FAILED
                        rec.error = exc
                        rec.event.set()
            logger.warning("ToolRunner: Tool '%s' connect timed out before dispatch: %s", tool_name, exc)
            raise

        except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) as exc:
            duration = time.monotonic() - start_time
            if self.durable_ledger is not None and idempotency_key:
                if tool_name in self.consequential_tools:
                    await self.durable_ledger.mark_outcome_unknown(
                        idempotency_key,
                        error_message=str(exc) or f"Timeout after {timeout:.1f}s",
                        reconciliation_metadata={
                            "task_id": execution_context.task_id if execution_context else None,
                            "approval_id": execution_context.approval_id if execution_context else None,
                        },
                    )
                else:
                    await self.durable_ledger.mark_failed(
                        idempotency_key,
                        error_message=str(exc) or f"Timeout after {timeout:.1f}s",
                    )

            if idempotency_key:
                async with self._lock:
                    if idempotency_key in self._ledger:
                        rec = self._ledger[idempotency_key]
                        rec.state = ExecutionState.OUTCOME_UNKNOWN if tool_name in self.consequential_tools else ExecutionState.FAILED
                        rec.error = exc
                        rec.event.set()

            if tool_name in self.consequential_tools:
                logger.error(
                    "ToolRunner: Consequential tool '%s' timed out after %.2fs. Outcome is INDETERMINATE.",
                    tool_name,
                    duration,
                )
                raise SideEffectTimeoutError(
                    f"Consequential action '{tool_name}' timed out after {timeout:.1f}s. "
                    "External dispatch outcome is unknown."
                ) from exc
            else:
                logger.warning("ToolRunner: Tool '%s' timed out after %.2fs.", tool_name, duration)
                raise asyncio.TimeoutError(f"Tool '{tool_name}' timed out after {timeout:.1f}s.") from exc

        except Exception as exc:
            if self.durable_ledger is not None and idempotency_key:
                await self.durable_ledger.mark_failed(
                    idempotency_key,
                    error_message=str(exc),
                )
            if idempotency_key:
                async with self._lock:
                    if idempotency_key in self._ledger:
                        rec = self._ledger[idempotency_key]
                        rec.state = ExecutionState.FAILED
                        rec.error = exc
                        rec.event.set()
            logger.error("ToolRunner: Tool '%s' raised exception: %s", tool_name, exc)
            raise

        duration = time.monotonic() - start_time

        if self.durable_ledger is not None and idempotency_key:
            ext_provider = output.get("provider") if isinstance(output, dict) else None
            ext_ref = (
                output.get("provider_message_id") or output.get("message_id")
                if isinstance(output, dict)
                else None
            )
            await self.durable_ledger.mark_succeeded(
                idempotency_key,
                result_json=output,
                external_provider=str(ext_provider) if ext_provider is not None else None,
                external_provider_reference=str(ext_ref) if ext_ref is not None else None,
            )

        # 7. Synthesize Receipt (Opaque artifact references)
        receipt = self._synthesize_receipt(tool_name, arguments, output, execution_context)
        exec_result = ToolExecutionResult(
            tool_name=tool_name,
            output=output,
            receipt=receipt,
            execution_context=execution_context,
            duration_seconds=duration,
            was_cached=False,
        )

        # 8. Record in ledger (pruning oldest terminal entries if over bound) and receipt history
        async with self._lock:
            if idempotency_key and idempotency_key in self._ledger:
                rec = self._ledger[idempotency_key]
                rec.state = ExecutionState.SUCCEEDED
                rec.result = exec_result
                rec.event.set()
                self._ledger.move_to_end(idempotency_key)
                self._prune_ledger_locked()
            self._receipt_history.append(receipt)

        return exec_result

    async def _acquire_persistent_execution(
        self,
        *,
        idempotency_key: str,
        tool_name: str,
        arguments: dict[str, Any],
        args_hash: str,
        execution_context: Optional[ToolExecutionContext],
        start_time: float,
    ) -> Optional[ToolExecutionResult]:
        """Coordinates persistent `tool_executions` claim while keeping local waiter events safe."""
        try:
            claim = await self.durable_ledger.try_acquire_execution(
                idempotency_key=idempotency_key,
                tool_name=tool_name,
                arguments_hash=args_hash,
                task_id=execution_context.task_id if execution_context else "",
                session_id=execution_context.session_id if execution_context else "",
                approval_id=execution_context.approval_id if execution_context else None,
            )
            outcome = claim.outcome
            rec_data = claim.record
        except Exception as exc:
            async with self._lock:
                if idempotency_key in self._ledger:
                    local_rec = self._ledger[idempotency_key]
                    local_rec.state = ExecutionState.FAILED
                    local_rec.error = exc
                    local_rec.event.set()
            raise

        if outcome == "ACQUIRED":
            return None

        if outcome == "ALREADY_SUCCEEDED":
            cached_output = rec_data.result_json
            receipt = self._synthesize_receipt(tool_name, arguments, cached_output, execution_context)
            cached_result = ToolExecutionResult(
                tool_name=tool_name,
                output=cached_output,
                receipt=receipt,
                execution_context=execution_context,
                duration_seconds=time.monotonic() - start_time,
                was_cached=True,
            )
            async with self._lock:
                if idempotency_key in self._ledger:
                    local_rec = self._ledger[idempotency_key]
                    local_rec.state = ExecutionState.SUCCEEDED
                    local_rec.result = cached_result
                    local_rec.event.set()
                    self._ledger.move_to_end(idempotency_key)
                    self._prune_ledger_locked()
                self._receipt_history.append(receipt)
            return cached_result

        if outcome == "OUTCOME_UNKNOWN":
            err = SideEffectTimeoutError(
                f"Persistent ledger shows action '{idempotency_key}' previously timed out with indeterminate outcome."
            )
            async with self._lock:
                if idempotency_key in self._ledger:
                    local_rec = self._ledger[idempotency_key]
                    local_rec.state = ExecutionState.OUTCOME_UNKNOWN
                    local_rec.error = err
                    local_rec.event.set()
            raise err

        msg = (
            rec_data.error_message
            or f"Persistent ledger reports action '{idempotency_key}' in state '{outcome}'."
        )
        err = ToolExecutionError(msg)
        async with self._lock:
            if idempotency_key in self._ledger:
                local_rec = self._ledger[idempotency_key]
                local_rec.state = ExecutionState.FAILED
                local_rec.error = err
                local_rec.event.set()
        raise err

    def _prune_ledger_locked(self) -> None:
        """Evicts oldest terminal ledger entries when cache exceeds max_ledger_size."""
        if len(self._ledger) <= self.max_ledger_size:
            return
        for key in list(self._ledger.keys()):
            if len(self._ledger) <= self.max_ledger_size:
                break
            rec = self._ledger[key]
            if rec.state != ExecutionState.IN_FLIGHT:
                self._ledger.pop(key, None)

    # -------------------------------------------------------------------------
    # Policy Enforcement Logic
    # -------------------------------------------------------------------------
    async def _verify_consequential_policy(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        execution_context: Optional[ToolExecutionContext],
    ) -> None:
        """Authoritatively verifies consequential approval coordinates and argument integrity."""
        if execution_context is None:
            raise PolicyViolationError(
                f"Security violation: Consequential tool '{tool_name}' cannot be invoked "
                "without a valid ToolExecutionContext."
            )

        if not execution_context.is_approved_action:
            raise PolicyViolationError(
                f"Security violation: Consequential tool '{tool_name}' requires human approval, "
                "but execution_context.is_approved_action is False."
            )

        if execution_context.tool_name != tool_name:
            raise PolicyViolationError(
                f"Security violation: ExecutionContext tool_name '{execution_context.tool_name}' "
                f"does not match invoked tool '{tool_name}'."
            )

        if not execution_context.approval_id:
            raise PolicyViolationError(
                f"Security violation: Consequential tool '{tool_name}' requires a valid "
                "approval_id in execution_context."
            )

        if not execution_context.approval_hash:
            raise PolicyViolationError(
                f"Security violation: Consequential tool '{tool_name}' requires a valid "
                "approval_hash in execution_context."
            )

        # Recompute canonical SHA-256 hash from the ACTUAL arguments passed to execute(),
        # blocking parameter tampering even if a caller reuses a valid approval_hash.
        expected_envelope_hash = compute_parameters_hash(
            arguments=arguments,
            action_name=tool_name,
            task_id=execution_context.task_id,
            session_id=execution_context.session_id,
            conversation_revision=execution_context.conversation_revision,
            turn_id=execution_context.turn_id,
        )
        legacy_hash = compute_parameters_hash(arguments)
        if execution_context.approval_hash not in (expected_envelope_hash, legacy_hash):
            raise PolicyViolationError(
                f"Security violation: Executed arguments for '{tool_name}' do not match "
                "execution_context.approval_hash."
            )

        if self.require_approval_manager and self.approval_manager is None:
            raise PolicyViolationError(
                f"Security violation: ApprovalManager is required to verify consequential tool '{tool_name}'."
            )

        # Authoritative verification against ApprovalManager
        if self.approval_manager is not None:
            is_valid = await self.approval_manager.verify_authorization(
                approval_id=execution_context.approval_id,
                task_id=execution_context.task_id,
                session_id=execution_context.session_id,
                conversation_revision=execution_context.conversation_revision,
                action_name=tool_name,
                parameters_hash=execution_context.approval_hash,
                idempotency_key=execution_context.idempotency_key,
            )
            if not is_valid:
                raise PolicyViolationError(
                    f"Security violation: Action '{tool_name}' failed authoritative ApprovalManager verification. "
                    f"Approval '{execution_context.approval_id}' is not in APPROVED status or execution coordinates mismatch."
                )

    # -------------------------------------------------------------------------
    # Schema Validation
    # -------------------------------------------------------------------------
    def _validate_schema(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Validates tool arguments against authoritative JSON schema and registry contracts."""
        if not isinstance(arguments, dict):
            raise SchemaValidationError(f"Tool arguments must be a dict, got {type(arguments).__name__}.")

        schema = self._tool_schemas.get(tool_name)
        if not schema:
            return  # No schema registered, skip check

        # Tool-specific flexible content validation matching SonicCoreToolRegistry
        if tool_name == "create_docx":
            for req in ("filename", "title"):
                if req not in arguments:
                    raise SchemaValidationError(f"Missing required parameter '{req}' for tool 'create_docx'.")
            if "content" not in arguments and "sections" not in arguments:
                raise SchemaValidationError("Missing required parameter 'content' or 'sections' for tool 'create_docx'.")
            if "sections" in arguments and arguments["sections"] is not None and not isinstance(arguments["sections"], list):
                raise SchemaValidationError("Parameter 'sections' must be an array/list.")
        elif tool_name == "create_xlsx":
            if "filename" not in arguments:
                raise SchemaValidationError("Missing required parameter 'filename' for tool 'create_xlsx'.")
            has_data = "data" in arguments and arguments["data"] is not None
            has_table = "headers" in arguments and "rows" in arguments
            if not has_data and not has_table:
                raise SchemaValidationError("Missing required parameter 'data' (or 'headers' and 'rows') for tool 'create_xlsx'.")
        else:
            required_props = schema.get("required", [])
            for req in required_props:
                if req not in arguments:
                    raise SchemaValidationError(f"Missing required parameter '{req}' for tool '{tool_name}'.")

        properties = schema.get("properties", {})
        for key, val in arguments.items():
            if val is None or key not in properties:
                continue
            expected_type = properties[key].get("type")
            if expected_type == "string" and not isinstance(val, str):
                raise SchemaValidationError(f"Parameter '{key}' must be a string, got {type(val).__name__}.")
            elif expected_type in {"integer", "number"} and (not isinstance(val, (int, float)) or isinstance(val, bool)):
                raise SchemaValidationError(f"Parameter '{key}' must be a number, got {type(val).__name__}.")
            elif expected_type == "boolean" and not isinstance(val, bool):
                raise SchemaValidationError(f"Parameter '{key}' must be a boolean, got {type(val).__name__}.")
            elif expected_type == "array" and not isinstance(val, list):
                raise SchemaValidationError(f"Parameter '{key}' must be an array/list, got {type(val).__name__}.")
            elif expected_type == "object" and not isinstance(val, dict):
                raise SchemaValidationError(f"Parameter '{key}' must be an object/dict, got {type(val).__name__}.")

    # -------------------------------------------------------------------------
    # Receipt Synthesis Logic
    # -------------------------------------------------------------------------
    def _synthesize_receipt(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output: Any,
        execution_context: Optional[ToolExecutionContext],
    ) -> ToolReceipt:
        """Synthesizes a compact, structured ToolReceipt with opaque references."""
        call_id = (
            execution_context.idempotency_key
            if execution_context and execution_context.idempotency_key
            else f"call_{uuid.uuid4().hex[:8]}"
        )

        summary = ""
        output_ref: Optional[str] = None
        success = True

        if tool_name == "web_search":
            count = output.get("count", 0) if isinstance(output, dict) else 0
            query = arguments.get("query", "")
            summary = f"Web search for '{query}' returned {count} results"

        elif tool_name == "fetch_page":
            length = output.get("length_chars", 0) if isinstance(output, dict) else 0
            url = arguments.get("url", "")
            summary = f"Fetched page from {url} ({length} chars)"

        elif tool_name == "create_docx":
            filename = output.get("filename", "") if isinstance(output, dict) else ""
            size = output.get("file_size_bytes", 0) if isinstance(output, dict) else 0
            summary = f"Generated Word document '{filename}' ({size} bytes)"
            output_ref = output.get("artifact_id") if isinstance(output, dict) else None

        elif tool_name == "create_xlsx":
            filename = output.get("filename", "") if isinstance(output, dict) else ""
            rows = output.get("rows_count", 0) if isinstance(output, dict) else 0
            summary = f"Generated Excel workbook '{filename}' ({rows} rows)"
            output_ref = output.get("artifact_id") if isinstance(output, dict) else None

        elif tool_name == "email_create_draft":
            draft_id = output.get("draft_id", "") if isinstance(output, dict) else ""
            recipient = output.get("recipient", "") if isinstance(output, dict) else ""
            summary = f"Created email draft {draft_id} for {recipient}"
            output_ref = draft_id

        elif tool_name == "email_send":
            msg_id = output.get("message_id", "") if isinstance(output, dict) else ""
            recipient = output.get("recipient", "") if isinstance(output, dict) else ""
            summary = f"Dispatched email {msg_id} to {recipient}"
            output_ref = msg_id

        elif tool_name == "calculator":
            expr = arguments.get("expression", "")
            res = output.get("result", "") if isinstance(output, dict) else output
            summary = f"Evaluated '{expr}' = {res}"

        else:
            summary = f"Executed {tool_name} successfully"

        return ToolReceipt(
            tool_call_id=call_id,
            tool_name=tool_name,
            summary=summary,
            success=success,
            output_ref=output_ref,
            timestamp=time.time(),
        )

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _handler_accepts_kwarg(handler: Callable[..., Any], kwarg_name: str) -> bool:
        """Checks whether handler accepts a keyword argument explicitly or via **kwargs."""
        try:
            sig = inspect.signature(handler)
        except (ValueError, TypeError):
            return False
        return kwarg_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    def _compute_arguments_hash(self, arguments: dict[str, Any]) -> str:
        """Computes deterministic SHA-256 hash of canonical arguments."""
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get_last_receipt(self) -> Optional[ToolReceipt]:
        """Returns the most recently generated ToolReceipt."""
        return self._receipt_history[-1] if self._receipt_history else None

    def get_receipts(self) -> list[ToolReceipt]:
        """Returns a defensive copy of the receipt history."""
        return list(self._receipt_history)

    def clear_cache(self) -> None:
        """Clears the idempotency ledger and receipt history."""
        self._ledger.clear()
        self._receipt_history.clear()
