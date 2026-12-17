# SonicCore — Complete Technical Reference & Project Brief

**Workspace Directory:** `S:\agentic projects\SonicCore`  
**Frontend Subdirectory:** `S:\agentic projects\SonicCore\frontend`  
**Version:** `0.7.0` backend / `0.8.0` frontend (frozen local-demo milestone; all tests passing)  
**Purpose of This Document:** Self-contained technical reference describing SonicCore's architecture, codebase layout, runtime invariants, security controls, observability/testing setup, real debugging lessons, and deployment roadmap — formatted so you can share it directly with job-application, resume, interview-prep, or engineering-review chats.

---

## 1. High-Level Vision & Core Problem Solved

**SonicCore** is an **interruption-safe, dual-system real-time voice agent runtime** paired with a **live Mission Control & X-Ray Telemetry UI**.

### Why It Exists (The Architectural Thesis)
Most "voice agent" demos collapse into a brittle single loop: user speaks -> LLM decides to scrape the web or send an email -> audio goes silent for 10–30 seconds -> barge-ins corrupt conversation history -> retries double-send side effects.

SonicCore separates **conversational presence** from **slow/consequential execution**:
1. **Fast Path (`Talker` + LiveKit/Deepgram voice loop):** Targets low time-to-first-token (TTFT) spoken responses, bounded fail-open Hybrid RAG, real-time speech streaming into `OutputControl`, backchannel immunity (`"mhmm"`, `"yeah"` never steal the floor), and millisecond audio cut-off on barge-in.
2. **Slow / Consequential Path (`TaskCoordinator` + `Reasoner` + `ToolRunner` + MCP):** Executes multi-step research, HTML extraction, `.docx`/`.xlsx` artifact generation, and Human-in-the-Loop (HITL) gated external side effects asynchronously in the background while the user keeps talking freely.
3. **Deterministic Guardrails Around LLMs:** Single-writer `SessionState`, `ResultGate` revision fencing, SHA-256 cryptographic approval binding, opaque `ArtifactStore` path containment, persistent `tool_executions` idempotency, and a 3-phase lease-fenced Transactional Outbox powering live X-Ray observability.

---

## 2. Complete Directory & File Map (`S:\agentic projects\SonicCore`)

### Backend Python Modules (23 source files + 13 test modules)

| File | Lines | Plane / Responsibility |
| :--- | ---: | :--- |
| `contracts.py` | 250 | Immutable contracts & enums (`TaskStatus`, `AgentDecision`, `TaskRecord`, `ApprovalRequest`, `ToolExecutionContext`, `TaskResult`, `ToolReceipt`, `SessionState`). |
| `vad.py` | 90 | Silero VAD wrapper (`VADDetector`) with ONNX off-loop prewarming (`create_prewarmed`). |
| `stt.py` | 132 | Deepgram streaming STT (`STT`, defaults `nova-3`, `endpointing_ms=550`, `utterance_end_ms=1000`, also supports `flux`). |
| `tts.py` | 248 | Deepgram streaming TTS (`TTS`, default `aura-2-andromeda-en`, 24kHz PCM, Markdown speech sanitization, REST `synthesize()` fallback before first frame). |
| `rtc.py` | 123 | LiveKit WebRTC room audio transport (`RTCtransport`) managing mic track replacement generations and outbound track publishing. |
| `outputController.py` | 316 | Generation-fenced async audio synthesis queue (`OutputControl`) with sentence boundary chunking, 80ms initial PCM pre-buffer, and atomic `invalidate(generation_id)`. |
| `turnHandler.py` | 829 | Event-sourced voice turn state machine (`TurnHandler`) with `BACKCHANNEL` vs `INTERRUPT` classification, candidate barge-in timer (`0.45s`), and multi-segment `TranscriptFinalized` buffering until `SttEndOfSpeech` (`1.2s` fallback flush timer). |
| `voiceBridge.py` | 452 | Bridges LiveKit rooms (`/api/livekit/token`) to `TurnHandler` + `RuntimeOrchestrator.handle_voice_turn` with background VAD/Talker prewarm. |
| `stt-raw.py` | 135 | Early Stage 1–2 standalone/raw STT scratch script (not imported by the runtime). |
| `modelGateway.py` | 424 | Cancellation-safe LLM gateway (`ModelGateway`) wrapping Groq (`AsyncGroq`) and OpenAI-compatible Gemini/OpenAI (`AsyncOpenAI`), sanitizing `extra_content` across providers, and failing over on HTTP `429`/`5xx` and Groq `400 tool_use_failed`. |
| `contextBuilder.py` | 369 | Token-budgeted projection from `SessionState` to `ContextSnapshot`, untrusted `<external_reference_data>` isolation, and dynamic active-task / pending-approval system prompt anchoring. |
| `talker.py` | 602 | Streaming conversational `Talker` producing validated `AgentDecision` envelopes (`FINAL_RESPONSE`, `RESPONSE_WITH_TASK`, `TASK_PROPOSAL`, `CLARIFICATION_REQUEST`, `APPROVAL_RESOLUTION`, `TASK_CANCELLATION`, `ERROR`) with dynamic tool scoping. |
| `reasoner.py` | 957 | Autonomous ReAct planner (`Reasoner`) executing tools sequentially, computing SHA-256 `ApprovalRequest` envelopes at `email_send` HITL gate, validating `.docx`/`.xlsx` completion invariants, and preserving `OUTCOME_UNKNOWN` on consequential timeouts. |
| `conversationSummarizer.py` | 236 | Off-path async history compressor (`ConversationSummarizer`) producing `SummaryUpdate` envelopes with extractive offline fallback. |
| `taskCoordinator.py` | 1278 | Concurrent background task scheduler (`TaskCoordinator`) enforcing per-session & global limits, FIFO queues, cooperative cancellation, targeted `supersedes_task_ids`, monotonic revision bumps, and `ResultGate` verification. |
| `resultGate.py` | 508 | Pure functional freshness & coordinate validator (`ResultGate`) enforcing `(task_id, session_id, turn_id, conversation_revision, tool_name)` match and terminal-state immutability. |
| `approvalManager.py` | 295 | Single-owner HITL approval state machine (`PENDING -> APPROVED -> EXECUTION_CLAIMED / DENIED / EXPIRED`) with atomic `ClaimStatus` (`NEWLY_CLAIMED`, `ALREADY_CLAIMED`, `REJECTED`). |
| `artifactStore.py` | 187 | Secure file containment manager (`ArtifactStore`) issuing opaque `art_...` IDs, sanitizing filenames, verifying `base_dir` containment, and rehydrating persisted artifacts across restarts (`hydrate_artifact`). |
| `soniccore_mcp_server.py` | 1649 | FastMCP tool server & `SonicCoreToolRegistry` exposing 7 hardened tools: `web_search`, `fetch_page`, `create_docx`, `create_xlsx`, `email_create_draft`, `email_send`, `calculator`. |
| `toolRunner.py` | 757 | Policy & execution boundary (`ToolRunner`) enforcing pre-flight schemas, durable approval authorization, hard per-tool timeouts, persistent `tool_executions` idempotency, and `SideEffectTimeoutError`. |
| `database.py` | 432 | Async SQLAlchemy 2.x schema (12 tables) & `DatabaseManager` supporting PostgreSQL 16 + `pgvector` + GIN FTS and async SQLite (`aiosqlite`) locally. |
| `repositories.py` | 1192 | Data-access plane (`RuntimeRepository`, `DurableApprovalRepository`, `DurableExecutionLedger`) committing state changes and `outbox_events` inside the same database transaction. |
| `outbox.py` | 538 | Three-phase lease-fenced `TransactionalOutbox` relay (Claim -> Deliver outside DB locks -> Token-fenced Finalize / Retry / `DEAD_LETTER`). |
| `knowledgeService.py` | 966 | Voice-latency-bounded Hybrid RAG engine (`KnowledgeService`) combining dense embeddings (`OpenAI` / `Gemini` / deterministic hash) with Okapi BM25 / Postgres GIN `tsvector` + RRF (`k=60`), trivial query gate (`should_retrieve`), and fail-open timeouts. |
| `runtimeOrchestrator.py` | 2541 | Authoritative single-writer coordinator (`RuntimeOrchestrator`, `build_soniccore_runtime`, `SonicCoreRuntime`) unifying voice turns, REST/WS turns, RAG, summarization, HITL approvals, restart recovery, and artifact rehydration. |
| `server.py` | 1339 | FastAPI app (`create_app`) serving REST APIs, `/ws/session/{session_id}`, `/ws/xray/{session_id}`, `/ws/xray`, HMAC session tokens, operator auth, and static SPA assets (`frontend/dist`). |

### Backend Test Modules (`tests/`, 249 tests total)

`tests/__init__.py`, `tests/test_approval_manager.py` (171), `tests/test_context_builder.py` (232), `tests/test_database_and_outbox.py` (696), `tests/test_knowledge_service.py` (320), `tests/test_reasoner.py` (950), `tests/test_result_gate.py` (608), `tests/test_soniccore_mcp_server.py` (747), `tests/test_stage7_orchestrator.py` (1542), `tests/test_stage7_server.py` (685), `tests/test_talker.py` (989), `tests/test_task_coordinator.py` (1202), `tests/test_tool_runner.py` (885), `tests/test_voice_pipeline.py` (623).

### Frontend (`S:\agentic projects\SonicCore\frontend`)

* **Stack:** React 19, TypeScript 5.7, Vite 6, Tailwind CSS v4, `livekit-client` 2.9, `lucide-react`, Vitest 5 + Testing Library + jsdom.
* **Key Files:**
  * `frontend/src/App.tsx` (168 lines) — Top-level Mission Control layout orchestrating voice, execution rail, and X-Ray drawer.
  * `frontend/src/hooks/useSonicSession.ts` (1315 lines) — Session bootstrap, WebSocket lifecycle (`/ws/session` + `/ws/xray`), reconnect gap replay via `since_sequence`, LiveKit room audio publishing/playback + `voice_ready` gate, HITL double-click protection, and local expiry timers.
  * `frontend/src/hooks/useSonicSession.test.tsx` (1092 lines) — 14 deterministic frontend behavioral/lifecycle tests.
  * `frontend/src/api/client.ts` (225 lines) — Typed REST client.
  * `frontend/src/components/TopBar.tsx` (155 lines) — Connection badges, `Rev #` / `Gen #`, `Interrupt Speech`, `Reset Tasks`, `New Session`.
  * `frontend/src/components/VoiceStage.tsx` (384 lines) — LiveKit voice controls, `Barge-In`, Context Doc drag-and-drop upload (`.pdf`, `.docx`, `.md`, `.txt`), turn transcript stream with RAG latency/hit pills, quick prompts.
  * `frontend/src/components/ExecutionRail.tsx` (278 lines) — Active/terminal background task cards, Cancel button, HITL Approval/Deny card with live TTL countdown, downloadable `.docx`/`.xlsx` Generated Artifacts list.
  * `frontend/src/components/XRayInspector.tsx` (244 lines) — Filterable real-time Outbox & Runtime Telemetry timeline (`Voice & Turns`, `RAG`, `Tools & Approvals`, `Interrupts / Alerts`) + Runtime Memory inspector.
  * `frontend/src/types/runtime.ts` (164 lines) — Strict TypeScript runtime contracts.

---

## 3. Core Architecture & Request Lifecycles

### A. Live Voice Turn Lifecycle
1. Browser publishes mic audio into LiveKit room; `RTCtransport` routes 16kHz PCM frames simultaneously to **`VADDetector` (Silero)** and **`STT` (Deepgram `nova-3`)**.
2. **`TurnHandler` state machine:**
   * If the assistant is speaking and VAD/STT triggers, a `0.45s` candidate deadline opens.
   * `BACKCHANNEL` phrases (`"mhmm"`, `"yeah"`, `"uh-huh"`, `"right"`) cancel the candidate timer without cutting TTS playback or hijacking the turn.
   * `INTERRUPT` phrases immediately emit `InvalidateOutput(generation_id++)` -> `OutputControl.invalidate()` -> `room`/`AudioSource.clear_queue()`.
   * Deepgram `FINAL_TRANSCRIPT` chunks (`is_final=true, speech_final=false`) are buffered in `_pending_segments` and only committed as a `CommittedTurn` when `SttEndOfSpeech` (`speech_final=true` or `UtteranceEnd`) confirms end-of-turn silence (with a `1.2s` safety flush timer that resets on interim transcripts or speech onset).
3. **`RuntimeOrchestrator` (`handle_voice_turn` / `process_turn`):**
   * Runs off-lock `KnowledgeService.retrieve()` (bounded fail-open Hybrid RAG) + loads user memories.
   * Builds read-only `ContextSnapshot` via `ContextBuilder` and streams `Talker.evaluate_turn()` tokens directly to `OutputControl` -> `TTS` (`aura-2-andromeda-en`) -> LiveKit outbound audio track.
   * Before committing anything (`AgentDecision`), checks `turn_epoch` and `conversation_revision`; stale decisions are discarded cleanly (`STALE_TALKER_DECISION_DROPPED`).
   * Schedules asynchronous `ConversationSummarizer` when message thresholds are exceeded.

### B. Background Execution & Three Independent Fences
SonicCore strictly separates three orthogonal counters so interruptions never accidentally nuke valid work:
1. **`generation_id`** — Acoustic playback fence (`OutputControl` stops playing older audio on barge-in).
2. **`turn_epoch`** — Talker generation fence (supersedes in-flight streaming LLM turn if user speaks again before response plays).
3. **`conversation_revision` + `supersedes_task_ids`** — Task-scope fence:
   * *Casual side-question (`"Tell me about Tokyo"`):* Leaves running tasks untouched at same `Rev #`.
   * *Targeted replacement (`"Cancel X and research Y instead"`):* Talker proposes new task with `supersedes_task_ids=[X]`; `TaskCoordinator` transitions `X -> SUPERSEDED` atomically (`atomic_supersede_tasks`), starts `Y` at same `Rev #`, and `ResultGate` blocks any late callbacks/artifacts from `X`.
   * *Full task-scope reset (`Reset Tasks` / `bumps_conversation_revision=true`):* Increments `conversation_revision`, cancels active tasks, expires pending approvals.

### C. Security, HITL Authorization & Idempotency Boundaries
1. **Consequential Action Gate (`email_send`):**
   * `Reasoner` halts whenever planning invokes a tool in `hitl_tools` (`{"email_send"}`) and returns `TaskStatus.WAITING_APPROVAL` with an `ApprovalRequest` whose SHA-256 `parameters_hash` binds `(action_name, arguments, task_id, session_id, conversation_revision, turn_id)`.
   * `Talker` tools are dynamically scoped: `resolve_pending_approval` is exposed only when `pending_approvals` exist; `cancel_background_task` only when `active_tasks` exist.
   * Upon human confirmation (`POST /api/approvals/{approval_id}` or verified voice approval), `DurableApprovalRepository.approve_and_claim()` atomically claims ownership (`ClaimStatus.NEWLY_CLAIMED`), `ToolRunner` verifies context & claims persistent idempotency in `tool_executions`, and `SonicCoreToolRegistry.email_send` independently runs `approval_verifier` server-side before touching `EmailProvider` (closing standalone MCP bypasses).
2. **Indeterminate Side-Effect Handling (`OUTCOME_UNKNOWN`):**
   * If `email_send` (or a crashed in-flight execution on server restart) times out after dispatch may have occurred, `ToolRunner` raises `SideEffectTimeoutError`, `ToolExecutionORM` transitions to `OUTCOME_UNKNOWN`, and `Reasoner` halts without asking the LLM to retry.
3. **SSRF & Attachment Security:**
   * `fetch_page` validates URL scheme (`http`/`https`), ports, hostnames, private/loopback/link-local/reserved/NAT64 (`64:ff9b::/96`) IP ranges across DNS results and manual redirect hops (up to 3 hops).
   * `ArtifactStore` allocates collision-proof filenames inside `artifacts/`, rejects traversal (`_verify_containment`), accepts only opaque `art_...` references on email attachments, and rehydrates valid on-disk DB records across server restarts (`rehydrate_artifacts()`).

### D. Persistence & Three-Phase Transactional Outbox (`database.py`, `repositories.py`, `outbox.py`)
* **12 ORM Tables:** `sessions`, `messages`, `tasks`, `approvals`, `tool_executions`, `tool_receipts`, `artifacts`, `runtime_events`, `outbox_events`, `memories`, `documents`, `document_chunks`.
* Every state change (`append_message`, `upsert_task`, `save_artifact`, `persist_pending`, `approve_and_claim`, execution status updates) inserts its telemetry event into `outbox_events` in the **same atomic DB transaction**.
* **`TransactionalOutbox` 3-Phase Dispatch:**
  1. *Transaction A (Claim):* Reclaims expired `PROCESSING` leases, claims due `PENDING` events (`FOR UPDATE SKIP LOCKED` on Postgres), increments `attempts` *before* delivery, writes `claim_token` + `locked_until`, and commits immediately.
  2. *Outside Any Transaction (Deliver):* Invokes handlers (`RealtimeEventHub.handle_outbox_message` -> `/ws/xray`) with zero DB/SQLite locks held.
  3. *Transaction B (Finalize):* Marks `DISPATCHED`, schedules retry with backoff, or moves poison pills to `DEAD_LETTER` fenced by `claim_token`.

### E. API Surface (`server.py`)
* `GET /health`, `POST /api/sessions`, `GET /api/sessions/{id}`, `GET /api/sessions/{id}/events?since_sequence=...`
* `POST /api/sessions/{id}/turn`, `POST /api/sessions/{id}/interrupt`, `POST /api/sessions/{id}/reset`
* `POST /api/approvals/{approval_id}`, `POST /api/tasks/{task_id}/cancel`
* `POST /api/knowledge/upload` (PDF/DOCX/MD/TXT bounded upload -> chunk & embed -> `documents` + `document_chunks`), `POST /api/knowledge/query`
* `GET /api/artifacts/{artifact_id}` (sanitized download inside `ArtifactStore` root)
* `GET /api/outbox/dead-letters`, `POST /api/outbox/dead-letters/{outbox_id}/requeue` (operator-token protected)
* `POST /api/livekit/token`, `POST /api/livekit/{id}/disconnect`, `GET /api/livekit/{id}/status`
* WebSockets: `/ws/session/{session_id}`, `/ws/xray/{session_id}`, `/ws/xray`

---

## 4. Current Local Configuration & External Providers (from `.env` / `runtimeOrchestrator.py`)

* **Talker LLM:** Groq `openai/gpt-oss-20b` -> fallback Gemini `gemini-2.5-flash` -> tertiary Groq `openai/gpt-oss-120b`.
* **Reasoner LLM:** Groq `openai/gpt-oss-120b` -> fallback Gemini `gemini-2.5-flash` -> tertiary Groq `openai/gpt-oss-20b`.
* **Summarizer LLM:** Groq `qwen/qwen3.8-27b` -> fallback Gemini `gemini-2.5-flash`.
* **Voice:** LiveKit WebRTC + Deepgram `nova-3` STT + Deepgram `aura-2-andromeda-en` TTS.
* **Hybrid RAG Embeddings:** Picks `OpenAIEmbeddingProvider` (`text-embedding-3-small`, 512d) if `OPENAI_API_KEY` is non-empty, else `GeminiEmbeddingProvider` (`gemini-embedding-001`, 768d) if `GEMINI_API_KEY` is set, else deterministic hash embedder. *(Currently `OPENAI_API_KEY` is empty locally, so `GeminiEmbeddingProvider` is active on SQLite.)*
* **Web Search & Fetch:** `Tavily -> Serper -> Brave -> DuckDuckGo -> Wikipedia`; page fetch `Direct HTTP (SSRF-checked) -> Tavily Extract -> Jina Reader`.
* **Email:** Resend (with native `Idempotency-Key`) -> Brevo backup -> `MockEmailProvider` (`MOCK_SENT`). *(Currently `EMAIL_FROM` is blank locally until domain verification, so `email_send` safely executes `MockEmailProvider` after real HITL approval.)*

---

## 5. Verified Test Coverage (Verified December 17, 2026)

* **Backend (`python -m unittest discover -s tests -p "test_*.py"`):** **249 tests passed (`OK`)** — covers contracts, approval claims/expiry/hashes, `ResultGate`, `ToolRunner` idempotency & `OUTCOME_UNKNOWN`, MCP SSRF/safe AST calculator/`ArtifactStore` containment, `DatabaseManager` + 3-phase `TransactionalOutbox` lease reclamation, Hybrid RRF RAG, `TurnHandler` EOT buffering/barge-in, `Talker`, `Reasoner`, `RuntimeOrchestrator` cross-restart recovery & artifact rehydration, and FastAPI/WebSocket endpoints.
* **Frontend (`cd frontend && npm test`):** **14 tests passed (`useSonicSession.test.tsx`)** — covers session bootstrap, WS `since_sequence` reconnect replay, approval TTL expiry & double-click blocking, `voice_ready` LiveKit handoff gating, and X-Ray telemetry parsing.

---

## 6. Hard Engineering Problems Solved During Live Testing

1. **Deepgram Mid-Sentence Voice Cutoffs (`TurnHandler` + `stt.py`):** Deepgram emits `FINAL_TRANSCRIPT` (`is_final=true, speech_final=false`) on mid-sentence clauses while the user is still speaking. Fixing `TurnHandler.reducer()` to accumulate `TranscriptFinalized` segments until `SttEndOfSpeech` (`speech_final=true` / `UtteranceEnd`), paired with a `1.2s` fallback flush timer reset by interim transcripts and immediate `InvalidateOutput` on barge-in, stopped long sentences from getting split in half.
2. **Fast-Model Tool Hallucinations & `400` Validation Errors:** Smaller/fast Groq models (`gpt-oss-20b`) initially hallucinated placeholder IDs like `resolve_pending_approval('app_12345')` when idle, or emitted `cancel_background_task` after tasks had finished (`HTTP 400: not in request.tools`). Solved via dynamic tool scoping in `Talker.evaluate_turn()`, state-conditional tool instructions in `ContextBuilder._build_system_content()`, clear `supersedes_task_ids` vs pure cancellation rules, and `ModelGateway` failover on `400 tool_use_failed`.
3. **Post-Restart Artifact Attachment Security Failure:** Resuming an older session let `Reasoner` reuse an earlier `art_...` ID from persisted receipts, which `ArtifactStore.resolve_attachment()` rejected after restart because its in-memory dictionary was empty. Solved with `RuntimeRepository.list_artifacts()`, `ArtifactStore.hydrate_artifact()` (preserving `_verify_containment` + disk existence checks), and `RuntimeOrchestrator._record_artifact_receipt_locked()`.
4. **Reasoner Completion & Draft-Stopping Edge Cases:** Added single-shot `email_send_expected` nudges when email workflows stopped at `email_create_draft`, updated `_validate_completion` to accept `create_xlsx` for spreadsheet research requests, and blocked Talker from delegating uploaded Context Doc queries into `research_and_report`.

---

## 7. Current Known Limitations & Production Deployment Roadmap

* **Inference Tier Throttling:** Free-tier Groq (`8,000 TPM` on `gpt-oss-120b`/`20b`) triggers frequent `HTTP 429` failovers to Gemini; switching to an OpenAI key (`gpt-5-nano` / `gpt-4.1-nano` / `gpt-4o-mini` + `text-embedding-3-small`) removes TPM stalls for pennies per run (note: re-index uploaded docs when switching from `768d` Gemini vectors to `512d` OpenAI vectors).
* **RAG Noise & Thresholding:** Non-document chatter (`"Tell me a joke"`) currently runs an embedding call when docs are present in the session (`~500–1150ms` locally on Gemini, returning hits against the `0.22` default dense floor). Planned improvements: OpenAI embeddings + calibrated dense floor + pre-embed small-talk/BM25 gate + optional speculative pre-embedding during EOT silence.
* **Single-Node State & Local Disk:** Moving to cloud deployment needs PostgreSQL (`DATABASE_URL`) for `pgvector`/GIN FTS/`FOR UPDATE SKIP LOCKED`, S3/R2 backing for `ArtifactStore` instead of ephemeral container `./artifacts`, Redis Pub/Sub for multi-worker `RealtimeEventHub` WebSockets, Alembic schema migrations, and sticky routing for stateful `LiveKitVoiceBridge` rooms.
* **DNS Rebinding & Multi-Tenant Hardening:** `fetch_page` checks DNS resolution before `httpx` connects independently; production hardening needs socket-level IP pinning or egress proxy isolation, per-IP/session abuse rate limiting alongside zero-friction demo auth, persistent `SONICCORE_AUTH_SECRET`, verified domain `EMAIL_FROM` for Resend/Brevo, and automated LLM-as-a-judge / RAG quality evals (e.g., Langfuse).
