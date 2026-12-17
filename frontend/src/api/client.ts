import type {
  IndexedDocItem,
  LiveKitTokenResponse,
  LiveKitVoiceStatusResponse,
  RuntimeEventRecord,
  SessionSnapshot,
} from "../types/runtime";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function _jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) msg = data.detail;
    } catch {
      const txt = await resp.text().catch(() => "");
      if (txt) msg = txt;
    }
    throw new ApiError(resp.status, msg);
  }
  return (await resp.json()) as T;
}

function authHeaders(token: string, extra?: Record<string, string>): Record<string, string> {
  return {
    "X-Session-Token": token,
    ...extra,
  };
}

export async function createSession(
  sessionId?: string,
  signal?: AbortSignal,
): Promise<SessionSnapshot & { session_token: string }> {
  return _jsonFetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(sessionId ? { session_id: sessionId } : {}),
    signal,
  });
}

export async function getSessionSnapshot(
  sessionId: string,
  token: string,
  signal?: AbortSignal,
): Promise<SessionSnapshot> {
  return _jsonFetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    headers: authHeaders(token),
    signal,
  });
}

export async function getSessionEvents(
  sessionId: string,
  token: string,
  sinceSequence = 0,
  limit = 150,
  signal?: AbortSignal,
): Promise<{ session_id: string; count: number; events: RuntimeEventRecord[] }> {
  const qs = new URLSearchParams({
    since_sequence: String(sinceSequence),
    limit: String(limit),
  });
  return _jsonFetch(`/api/sessions/${encodeURIComponent(sessionId)}/events?${qs.toString()}`, {
    headers: authHeaders(token),
    signal,
  });
}

export async function interruptOutput(
  sessionId: string,
  token: string,
  reason = "User clicked interrupt button",
): Promise<{ session_id: string; generation_id: number; conversation_revision: number }> {
  return _jsonFetch(`/api/sessions/${encodeURIComponent(sessionId)}/interrupt`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ reason }),
  });
}

export async function resetTaskScope(
  sessionId: string,
  token: string,
  clearContext: boolean,
  reason = "User reset active task scope",
): Promise<{
  session_id: string;
  conversation_revision: number;
  clear_context: boolean;
  superseded_task_ids: string[];
}> {
  return _jsonFetch(`/api/sessions/${encodeURIComponent(sessionId)}/reset`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ reason, clear_context: clearContext }),
  });
}

export async function resolveApproval(
  approvalId: string,
  sessionId: string,
  token: string,
  decision: "APPROVE" | "DENY",
): Promise<{
  approval_id: string;
  task_id: string;
  status: string;
  receipt: Record<string, unknown>;
}> {
  return _jsonFetch(`/api/approvals/${encodeURIComponent(approvalId)}`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ session_id: sessionId, decision }),
  });
}

export async function cancelTask(
  taskId: string,
  sessionId: string,
  token: string,
  reason = "Cancelled from Mission Control",
): Promise<{ task_id: string; status: string; error?: string | null }> {
  return _jsonFetch(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ session_id: sessionId, reason }),
  });
}

export async function uploadKnowledgeFile(
  file: File,
  sessionId: string,
  token: string,
): Promise<IndexedDocItem> {
  const form = new FormData();
  form.append("scope_session_id", sessionId);
  form.append("title", file.name);
  form.append("file", file);
  return _jsonFetch("/api/knowledge/upload", {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
}

export async function requestLiveKitToken(
  sessionId: string,
  token: string,
  signal?: AbortSignal,
): Promise<LiveKitTokenResponse> {
  return _jsonFetch("/api/livekit/token", {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      session_id: sessionId,
      participant_name: "visitor",
      auto_connect_agent: true,
    }),
    signal,
  });
}

export async function disconnectLiveKitAgent(
  sessionId: string,
  token: string,
): Promise<{ session_id: string; disconnected: boolean }> {
  return _jsonFetch(`/api/livekit/${encodeURIComponent(sessionId)}/disconnect`, {
    method: "POST",
    headers: authHeaders(token),
  });
}

export async function fetchLiveKitVoiceStatus(
  sessionId: string,
  token: string,
  signal?: AbortSignal,
): Promise<LiveKitVoiceStatusResponse> {
  return _jsonFetch(`/api/livekit/${encodeURIComponent(sessionId)}/status`, {
    method: "GET",
    headers: authHeaders(token),
    signal,
  });
}

export async function downloadArtifactBlob(
  artifactId: string,
  filename: string,
  token: string,
): Promise<void> {
  const resp = await fetch(`/api/artifacts/${encodeURIComponent(artifactId)}`, {
    method: "GET",
    headers: authHeaders(token),
  });
  if (!resp.ok) {
    let msg = `Download failed (HTTP ${resp.status})`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) msg = data.detail;
    } catch {
      // ignore non-json error body
    }
    throw new ApiError(resp.status, msg);
  }
  const blob = await resp.blob();
  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = filename;
    anchor.style.display = "none";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}

export function buildWsUrl(path: string, token: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${path}?token=${encodeURIComponent(token)}`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<{
  status: string;
  database_dialect: string;
  email_provider: string;
  outbox_running: boolean;
}> {
  return _jsonFetch("/health", { signal });
}
