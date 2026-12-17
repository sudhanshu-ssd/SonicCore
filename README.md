# SonicCore

**Interruption-Safe Dual-System Voice Agent Runtime & Live X-Ray Control Plane**

> **Project Status:** Local-first runtime milestone (`v0.7` Python backend / `v0.8` Mission Control UI), verified by **263 automated tests** (249 Python + 14 Vitest) and live voice sessions. **Cloud deployment is up next** (PostgreSQL + `pgvector`, Redis Pub/Sub, S3/R2 artifacts, verified sending domain, live demo URL, and UI screenshots).

---

## Why SonicCore Exists

Most voice-agent demos run on a single brittle loop: the user speaks -> an LLM invokes web research or email dispatch -> audio goes silent for 15 seconds -> barge-ins corrupt state -> transient timeouts trigger duplicate side effects.

SonicCore decouples **real-time conversational presence** from **slow, consequential background execution**, while wrapping LLM non-determinism in deterministic systems engineering:

* **Fast Path (`Talker` + LiveKit + Deepgram + Silero VAD):** Streams spoken replies immediately, enforces backchannel immunity (`"mhmm"`, `"yeah"` never hijack the floor), cuts playback cleanly on real barge-ins, and injects bounded fail-open Hybrid RAG.
* **Slow / Consequential Path (`TaskCoordinator` + `Reasoner` + `ToolRunner` + FastMCP):** Executes multi-step research, web scraping, Word/Excel generation, and HITL-gated external actions asynchronously while the user keeps talking naturally.
* **Live X-Ray Control Plane (React + TypeScript + WebSockets):** Streams every runtime transition from an atomic **3-phase Transactional Outbox** alongside active tasks, downloadable `.docx`/`.xlsx` artifacts, and one-click HITL approvals.

---

## Architecture Overview

```mermaid
flowchart TB
    Browser["Browser / LiveKit Mic + Mission Control UI"] <-->|"WebRTC Audio + REST + WS (/ws/session, /ws/xray)"| Server["FastAPI Control Plane (server.py)"]
    Server --> Bridge["LiveKitVoiceBridge -> TurnHandler -> OutputControl"]
    Bridge -->|"CommittedTurn + Barge-In Cut"| Orchestrator["RuntimeOrchestrator (Single-Writer SessionState)"]
    Server --> Orchestrator

    Orchestrator -->|"Bounded Fail-Open Lookup"| RAG["KnowledgeService (Dense + BM25 RRF / pgvector)"]
    Orchestrator -->|"Streaming Speech + Dynamic Tool Scoping"| Talker["Talker -> ModelGateway (Groq -> Gemini -> Fallback)"]
    Orchestrator -->|"Off-Path Compaction"| Summarizer["ConversationSummarizer"]

    Orchestrator -->|"Accepted Proposals + Freshness Check"| Coordinator["TaskCoordinator + ResultGate"]
    Coordinator --> Reasoner["Reasoner ReAct Loop (tool schemas + .docx/.xlsx invariants)"]
    Reasoner -->|"HITL Gate (SHA-256 Action Hash)"| Approval["DurableApprovalRepository (Atomic Claim)"]
    Reasoner --> Runner["ToolRunner (Idempotency Ledger + OUTCOME_UNKNOWN)"]
    Runner --> MCP["SonicCoreToolRegistry / FastMCP (7 Tools + ArtifactStore)"]

    Orchestrator --> Repo["12-Table Async SQLAlchemy Schema (PostgreSQL + pgvector / SQLite)"]
    Repo -->|"Atomic TX"| Outbox["TransactionalOutbox (3-Phase Claim / Deliver / Finalize)"]
    Outbox -->|"Live Telemetry"| Server
```

---

## Key Engineering Guarantees

### 1. Voice Pipeline That Waits for Real End-of-Turn
* **Problem Solved:** Deepgram streaming emits `FINAL_TRANSCRIPT` (`is_final=true, speech_final=false`) on mid-sentence clauses while the speaker is still talking, causing naïve handlers to chop long commands in half.
* **Solution ([`turnHandler.py`](turnHandler.py), [`stt.py`](stt.py)):** `TurnHandler` accumulates finalized segments in `_pending_segments` and commits `CommittedTurn` only on `SttEndOfSpeech` (`speech_final=true` or `UtteranceEnd`), backed by a `1.2s` fallback timer reset on interim words and speech onset — while genuine interruptions still fire `InvalidateOutput` immediately to cut assistant TTS audio via [`outputController.py`](outputController.py).

### 2. Three Orthogonal State Fences (No Tangled Interruptions)
* `generation_id`: Cuts stale acoustic TTS playback on barge-in without touching running background tasks.
* `turn_epoch`: Discards stale in-flight `Talker` streams if the user speaks again before a turn commits (`STALE_TALKER_DECISION_DROPPED`).
* `conversation_revision` + `supersedes_task_ids`: Keeps casual side questions (`"Tell me about Tokyo"`) non-destructive, atomically replaces targeted tasks (`"Cancel Stripe and research OpenAI instead"` -> old task `SUPERSEDED`), and increments `conversation_revision` cleanly on full task-scope resets (`ResultGate` blocks late callbacks/artifacts from obsolete scopes).

### 3. Cryptographic HITL Gate, Idempotency & `OUTCOME_UNKNOWN`
* Consequential tools (`email_send`) pause at `WAITING_APPROVAL` with a SHA-256 `parameters_hash` binding `(action_name, arguments, task_id, session_id, conversation_revision, turn_id)` in `approvals`.
* `DurableApprovalRepository.approve_and_claim()` enforces single-owner atomic execution claims (`NEWLY_CLAIMED` vs `ALREADY_CLAIMED` vs `REJECTED`).
* `SonicCoreToolRegistry.email_send` independently verifies approval coordinates server-side (`approval_verifier`) to prevent MCP server bypasses.
* `DurableExecutionLedger` (`tool_executions` unique `idempotency_key`) records in-flight dispatches; consequential timeouts raise `SideEffectTimeoutError` and halt as **`OUTCOME_UNKNOWN`** so the LLM never blindly retries a potentially delivered email.

### 4. Security Boundaries (SSRF & Path Containment)
* **`fetch_page` SSRF Defense ([`soniccore_mcp_server.py`](soniccore_mcp_server.py)):** Validates URL schemes, ports, local hostnames, and DNS-resolved IPs (blocking private, loopback, link-local, reserved, and NAT64 `64:ff9b::/96` IPv6 ranges) across manual redirect hops, with bounded byte streaming and Tavily Extract / Jina fallbacks.
* **Opaque Artifact Containment ([`artifactStore.py`](artifactStore.py)):** Generated `.docx`/`.xlsx` files receive sanitized server-generated filenames inside `./artifacts` and opaque `art_...` IDs. Email attachments only accept registered `art_...` IDs, and persisted DB artifacts rehydrate cleanly across restarts after re-verifying containment and disk presence.

### 5. Three-Phase Lease-Fenced Transactional Outbox ([`outbox.py`](outbox.py))
* Session state mutations and telemetry events (`outbox_events`) commit atomically in the same database transaction (zero dual-write races).
* Relay workers strictly decouple DB locks from WebSocket/network delivery:
  1. **Transaction A (Claim):** Reclaims expired `PROCESSING` leases (`FOR UPDATE SKIP LOCKED` on PostgreSQL), increments `attempts` *before* delivery for crash-safe poison-pill accounting, stamps `claim_token`, and commits immediately.
  2. **Outside TX (Deliver):** Pushes events to `/ws/xray` subscribers with zero row or SQLite locks held.
  3. **Transaction B (Finalize):** Marks `DISPATCHED`, schedules jittered retries, or routes exhausted events to `DEAD_LETTER` fenced by `claim_token`.

### 6. Latency-Bounded Hybrid RAG ([`knowledgeService.py`](knowledgeService.py))
* Combines dense cosine similarity (`OpenAI` `text-embedding-3-small` / `Gemini` `gemini-embedding-001` / deterministic test embeddings) with sparse Okapi BM25 via Reciprocal Rank Fusion (`k=60`), plus native PostgreSQL `pgvector` (`<=>`) and GIN `tsvector` SQL queries when backed by PostgreSQL.
* Skips empty scopes with zero API calls, filters trivial voice fillers (`should_retrieve`), enforces latency timeouts with fail-open degradation so Talker stays responsive, and isolates untrusted passages inside `<external_reference_data>`.

---

## Repository Structure

```text
SonicCore/
├── server.py                   # FastAPI REST + WebSocket server (/ws/session, /ws/xray)
├── runtimeOrchestrator.py      # Single-writer SessionState runtime & restart rehydration
├── voiceBridge.py              # LiveKit WebRTC room bridge + prewarmed Silero VAD
├── turnHandler.py              # Voice turn state machine (barge-in, backchannels, EOT buffering)
├── outputController.py         # Generation-fenced audio queue + 80ms initial prebuffer
├── rtc.py / vad.py / stt.py / tts.py
├── talker.py                   # Streaming voice Talker + dynamic tool scoping
├── reasoner.py                 # ReAct task planner + completion & timeout invariants
├── contextBuilder.py           # Token-budgeted ContextSnapshot projection
├── modelGateway.py             # Cancellation-safe Groq / Gemini / OpenAI failover gateway
├── conversationSummarizer.py   # Off-path rolling history compaction
├── taskCoordinator.py          # Fair multi-session scheduler + supersession & cancellation
├── resultGate.py               # Authoritative revision, coordinate & lifecycle barrier
├── approvalManager.py          # Single-owner HITL approval lifecycle
├── toolRunner.py               # Pre-flight validation, timeouts & idempotency enforcement
├── soniccore_mcp_server.py     # FastMCP server + 7 tools (search, fetch, docx, xlsx, email, calc)
├── artifactStore.py            # Path-contained opaque artifact registry & restart hydration
├── knowledgeService.py         # Fail-open Hybrid Dense + BM25/FTS RRF RAG engine
├── database.py / repositories.py / outbox.py
├── contracts.py                # Immutable core dataclasses & TaskStatus enums
├── tests/                      # 249 backend unit & integration tests (unittest)
└── frontend/                   # React 19 + TypeScript + Tailwind v4 Mission Control UI (14 Vitest tests)
```

---

## Running Locally

### 1. Environment Setup
Copy `.env.example` to `.env`:
* **Zero-key offline mode:** set `SONICCORE_OFFLINE_MODE=1` to run deterministic local mocks and verify the runtime without external API keys.
* **Live voice + agents:** add `GROQ_API_KEY`, `GEMINI_API_KEY` (fallback / embeddings), `TAVILY_API_KEY` (plus optional `SERPER_API_KEY` / `BRAVE_SEARCH_API_KEY`), `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET`, and `DEEPGRAM_API_KEY`. Email tools run safely in `MOCK_SENT` mode until `EMAIL_FROM` + `RESEND_API_KEY` / `BREVO_API_KEY` are configured.

### 2. Run Backend & Frontend
```powershell
# Build frontend SPA (optional if running Vite dev server separately)
cd frontend
npm install
npm run build
cd ..

# Start SonicCore backend & Mission Control API/SPA
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

---

## Running Tests (263 Passing)

```powershell
# Backend suite: 249 unit, security, concurrency, outbox, voice & orchestrator integration tests
python -m unittest discover -s tests -p "test_*.py"

# Frontend suite: 14 Mission Control React hook, reconnect replay, HITL & LiveKit lifecycle tests
cd frontend
npm test
```

---

## Roadmap & Upcoming Cloud Deployment

SonicCore's local runtime and test invariants are complete. Next deployment phase adds:
1. **Object Storage & Redis Pub/Sub:** Back `ArtifactStore` with S3/R2 across ephemeral container restarts and bridge `RealtimeEventHub` WebSockets across replicas via Redis Pub/Sub.
2. **Production LLM/Embedding Tier & Evals:** Switch high-throughput inference/embeddings cleanly in `ModelGateway` (`openai` provider), tighten pre-embed RAG gating, and wire automated RAG/agent quality evaluations + verified domain delivery (`Resend` / `Brevo`).
3. **Live Demo & Screenshots:** Will be added right here once cloud deployment is live.
