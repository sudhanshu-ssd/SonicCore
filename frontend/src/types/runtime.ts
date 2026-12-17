export type TaskStatus =
  | "CREATED"
  | "QUEUED"
  | "RUNNING"
  | "WAITING_APPROVAL"
  | "SUCCEEDED"
  | "FAILED"
  | "CANCELLED"
  | "SUPERSEDED"
  | "OUTCOME_UNKNOWN";

export type ApprovalStatus = "PENDING" | "APPROVED" | "DENIED" | "EXPIRED";

export type VoicePipelineStatus =
  | "IDLE"
  | "LISTENING"
  | "STREAMING"
  | "SPEAKING"
  | "INTERRUPTED";

export interface ChatMessage {
  message_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  turn_id: number;
  was_interrupted: boolean;
  timestamp: number;
  client_turn_id?: string;
  delivery_state?: "sending" | "acknowledged" | "unconfirmed";
  rag_meta?: {
    hits: number;
    latency_ms: number;
    skipped_by_gate: boolean;
    timed_out: boolean;
    cache_hit: boolean;
  } | null;
}

export interface TaskItem {
  task_id: string;
  turn_id: number;
  conversation_revision: number;
  tool_name: string;
  status: TaskStatus;
  intent_summary: string;
  created_at: number;
  started_at?: number | null;
  completed_at?: number | null;
  error?: string | null;
}

export interface PendingApprovalItem {
  approval_id: string;
  task_id: string;
  conversation_revision: number;
  action_name: string;
  summary: string;
  status: ApprovalStatus;
  created_at: number;
  expires_at: number;
}

export interface ToolReceiptItem {
  tool_call_id: string;
  tool_name: string;
  summary: string;
  success: boolean;
  output_ref?: string | null;
  timestamp: number;
}

export interface ArtifactItem {
  artifact_id: string;
  filename: string;
  mime_type: string;
  file_size_bytes: number;
  task_id?: string | null;
  created_at: number;
}

export interface SessionSnapshot {
  session_id: string;
  user_id: string;
  conversation_revision: number;
  turn_id: number;
  rolling_summary: string;
  cached_memories: string[];
  history: ChatMessage[];
  active_tasks: TaskItem[];
  pending_approvals: PendingApprovalItem[];
  completed_receipts: ToolReceiptItem[];
  artifacts?: ArtifactItem[];
  documents?: IndexedDocItem[];
  acknowledged_client_turn_ids?: string[];
  session_token?: string;
}

export interface IndexedDocItem {
  doc_id: string;
  title: string;
  scope_session_id: string;
  chunk_count: number;
  deduplicated: boolean;
}

export interface RuntimeEventRecord {
  event_id: string;
  sequence: number;
  event_type: string;
  turn_id: number;
  conversation_revision: number;
  task_id?: string | null;
  payload: Record<string, unknown>;
  occurred_at: number;
}

export interface XRayFeedItem {
  id: string;
  source: "event_log" | "outbox";
  sequence?: number;
  event_type: string;
  conversation_revision?: number;
  task_id?: string | null;
  aggregate_type?: string;
  idempotency_key?: string;
  outbox_id?: string;
  outbox_delivered?: boolean;
  attempts?: number;
  timestamp: number;
  payload: Record<string, unknown>;
}

export interface TurnOutcomePayload {
  session_id: string;
  turn_id: number;
  conversation_revision: number;
  client_turn_id?: string;
  decision_type?: string | null;
  spoken_text: string;
  stale_dropped: boolean;
  was_interrupted: boolean;
  superseded_task_ids: string[];
  latency_ms: number;
  created_task?: {
    task_id: string;
    tool_name: string;
    status: TaskStatus;
    intent_summary: string;
    conversation_revision: number;
  } | null;
  cancelled_task_id?: string | null;
  approval_result_status?: TaskStatus | null;
  rag?: {
    hits: number;
    latency_ms: number;
    skipped_by_gate: boolean;
    timed_out: boolean;
    cache_hit: boolean;
  } | null;
}

export interface LiveKitTokenResponse {
  livekit_url: string;
  room: string;
  identity: string;
  token: string;
  agent_connected: boolean;
  agent_error?: string | null;
}

export interface LiveKitVoiceStatusResponse {
  session_id: string;
  agent_connected: boolean;
  outbound_ready: boolean;
  mic_subscribed: boolean;
  pipeline_streaming: boolean;
  voice_ready: boolean;
}
