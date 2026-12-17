import { useCallback, useEffect, useRef, useState } from "react";
import { Room, RoomEvent, Track, type RemoteTrack } from "livekit-client";
import {
  ApiError,
  buildWsUrl,
  cancelTask,
  createSession,
  disconnectLiveKitAgent,
  downloadArtifactBlob,
  fetchHealth,
  fetchLiveKitVoiceStatus,
  getSessionEvents,
  getSessionSnapshot,
  interruptOutput,
  requestLiveKitToken,
  resetTaskScope,
  resolveApproval,
  uploadKnowledgeFile,
} from "../api/client";
import type {
  ChatMessage,
  IndexedDocItem,
  RuntimeEventRecord,
  SessionSnapshot,
  TurnOutcomePayload,
  VoicePipelineStatus,
  XRayFeedItem,
} from "../types/runtime";

const STORAGE_KEY = "soniccore_session_v1";
const HEARTBEAT_INTERVAL_MS = 20_000;
const BASE_BACKOFF_MS = 1_000;
const MAX_BACKOFF_MS = 15_000;

interface StoredCredentials {
  session_id: string;
  session_token: string;
}

// Single-flight bootstrap promise prevents React StrictMode double-mount from creating two guest sessions
let sharedInitialBootPromise: Promise<SessionSnapshot & { session_token: string }> | null = null;

export function _resetSharedBootForTests(): void {
  sharedInitialBootPromise = null;
}

function loadStoredCredentials(): StoredCredentials | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as StoredCredentials;
    if (parsed?.session_id && parsed?.session_token) return parsed;
  } catch {
    // ignore corrupted storage
  }
  return null;
}

function saveStoredCredentials(creds: StoredCredentials): void {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(creds));
  } catch {
    // ignore storage quota errors
  }
}

function clearStoredCredentials(): void {
  try {
    sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

function generateClientTurnId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `ct_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
  }
  return `ct_${Date.now().toString(36)}_${Math.random().toString(16).slice(2, 8)}`;
}

function mapEventRecord(ev: RuntimeEventRecord): XRayFeedItem {
  return {
    id: `evt:${ev.event_id}`,
    source: "event_log",
    sequence: ev.sequence,
    event_type: ev.event_type,
    conversation_revision: ev.conversation_revision,
    task_id: ev.task_id,
    timestamp: ev.occurred_at,
    payload: ev.payload ?? {},
  };
}

function isAuthErrorStatus(status: number): boolean {
  return status === 401 || status === 403;
}

export function useSonicSession() {
  const [sessionId, setSessionId] = useState<string>("");
  const [sessionToken, setSessionToken] = useState<string>("");
  const [snapshot, setSnapshot] = useState<SessionSnapshot | null>(null);
  const [generationId, setGenerationId] = useState<number>(0);
  const [voiceStatus, setVoiceStatus] = useState<VoicePipelineStatus>("IDLE");
  const [streamingReply, setStreamingReply] = useState<string>("");
  const [optimisticUserMsgs, setOptimisticUserMsgs] = useState<ChatMessage[]>([]);
  const [turnRagMap, setTurnRagMap] = useState<Record<number, TurnOutcomePayload["rag"]>>({});
  const [xrayItems, setXrayItems] = useState<XRayFeedItem[]>([]);
  const [uploadedDocs, setUploadedDocs] = useState<IndexedDocItem[]>([]);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [xrayConnected, setXrayConnected] = useState<boolean>(false);
  const [outboxRunning, setOutboxRunning] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [resolvingApprovals, setResolvingApprovals] = useState<Record<string, boolean>>({});
  const [uploadingDoc, setUploadingDoc] = useState<boolean>(false);

  // LiveKit + Audio Visualization
  const [voiceCallState, setVoiceCallState] = useState<"disconnected" | "connecting" | "connected" | "unavailable">("disconnected");
  const [micMuted, setMicMuted] = useState<boolean>(false);
  const [audioLevel, setAudioLevel] = useState<number>(0);
  const [speechReadback, setSpeechReadback] = useState<boolean>(false);

  // Refs owning mutable concurrency / epoch / WebRTC lifecycle state
  const sessionEpochRef = useRef<number>(0);
  const mountedRef = useRef<boolean>(true);
  const bootAbortRef = useRef<AbortController | null>(null);
  const credsRef = useRef<StoredCredentials | null>(null);
  const recoveringAuthRef = useRef<boolean>(false);
  const maxSeqRef = useRef<number>(0);

  const sessionWsRef = useRef<WebSocket | null>(null);
  const xrayWsRef = useRef<WebSocket | null>(null);

  const livekitAttemptRef = useRef<number>(0);
  const livekitLockRef = useRef<boolean>(false);
  const livekitAbortRef = useRef<AbortController | null>(null);
  const roomRef = useRef<Room | null>(null);
  const activeCandidateRoomRef = useRef<Room | null>(null);
  const attachedElementsMapRef = useRef<Map<string, HTMLAudioElement>>(new Map());
  const sourceNodesRef = useRef<MediaStreamAudioSourceNode[]>([]);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);

  const resolvingApprovalsRef = useRef<Set<string>>(new Set());
  const speechReadbackRef = useRef<boolean>(false);
  const voiceCallStateRef = useRef<string>("disconnected");

  useEffect(() => {
    speechReadbackRef.current = speechReadback;
  }, [speechReadback]);

  useEffect(() => {
    voiceCallStateRef.current = voiceCallState;
  }, [voiceCallState]);

  const cancelBrowserSpeech = useCallback(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // ignore synthesis errors
      }
    }
  }, []);

  const speakBrowserFallback = useCallback(
    (text: string) => {
      if (!speechReadbackRef.current) return;
      if (voiceCallStateRef.current === "connected") return;
      if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
      const clean = text.trim();
      if (!clean) return;
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(clean);
        utter.rate = 1.04;
        utter.onstart = () => {
          if (mountedRef.current) setVoiceStatus("SPEAKING");
        };
        utter.onend = () => {
          if (mountedRef.current) {
            setVoiceStatus((cur) => (cur === "SPEAKING" ? "IDLE" : cur));
          }
        };
        window.speechSynthesis.speak(utter);
      } catch {
        // ignore synthesis failure on headless environments
      }
    },
    [],
  );

  const reconcileOptimisticMessages = useCallback((snap: SessionSnapshot) => {
    const ackedSet = new Set(snap.acknowledged_client_turn_ids ?? []);
    if (ackedSet.size === 0) return;
    setOptimisticUserMsgs((prev) =>
      prev.filter((opt) => !opt.client_turn_id || !ackedSet.has(opt.client_turn_id)),
    );
  }, []);

  const mergeXrayItems = useCallback((incoming: XRayFeedItem[]) => {
    if (incoming.length === 0) return;
    setXrayItems((prev) => {
      const byId = new Map<string, XRayFeedItem>();
      for (const existing of prev) {
        byId.set(existing.id, existing);
      }

      let changed = false;
      for (const item of incoming) {
        const cur = byId.get(item.id);
        if (!cur) {
          byId.set(item.id, item);
          changed = true;
        } else {
          const nextAttempts = Math.max(cur.attempts ?? 0, item.attempts ?? 0);
          const mergedOutbox = Boolean(cur.outbox_delivered || item.outbox_delivered);
          const nextSeq = item.sequence ?? cur.sequence;
          const payloadUpdated =
            item.source === "event_log" ? item.payload : cur.source === "event_log" ? cur.payload : item.payload;
          const nextEventType = cur.source === "event_log" ? cur.event_type : item.event_type;
          const shouldUpdate =
            nextAttempts !== (cur.attempts ?? 0) ||
            mergedOutbox !== Boolean(cur.outbox_delivered) ||
            nextSeq !== cur.sequence ||
            (item.source === "event_log" && cur.source !== "event_log") ||
            item.outbox_id !== cur.outbox_id;

          if (shouldUpdate) {
            byId.set(item.id, {
              ...cur,
              ...item,
              event_type: nextEventType,
              source: cur.source === "event_log" ? "event_log" : item.source,
              sequence: nextSeq,
              attempts: nextAttempts > 0 ? nextAttempts : undefined,
              outbox_delivered: mergedOutbox || undefined,
              outbox_id: item.outbox_id ?? cur.outbox_id,
              idempotency_key: item.idempotency_key ?? cur.idempotency_key,
              payload: payloadUpdated,
            });
            changed = true;
          }
        }
      }

      if (!changed) return prev;
      return Array.from(byId.values())
        .sort((a, b) => {
          if (a.sequence !== undefined && b.sequence !== undefined && a.sequence !== b.sequence) {
            return b.sequence - a.sequence;
          }
          return b.timestamp - a.timestamp;
        })
        .slice(0, 300);
    });
  }, []);

  const teardownLiveKit = useCallback(
    async (notifyBackend = true) => {
      livekitAttemptRef.current += 1;
      livekitLockRef.current = false;
      if (livekitAbortRef.current) {
        livekitAbortRef.current.abort();
        livekitAbortRef.current = null;
      }

      const activeRoom = roomRef.current;
      roomRef.current = null;
      activeCandidateRoomRef.current = null;

      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (mountedRef.current) {
        setAudioLevel(0);
      }

      for (const node of sourceNodesRef.current) {
        try {
          node.disconnect();
        } catch {
          // ignore
        }
      }
      sourceNodesRef.current = [];

      for (const el of attachedElementsMapRef.current.values()) {
        el.pause();
        el.srcObject = null;
        el.remove();
      }
      attachedElementsMapRef.current.clear();

      if (audioCtxRef.current) {
        await audioCtxRef.current.close().catch(() => undefined);
        audioCtxRef.current = null;
      }

      if (activeRoom) {
        try {
          await activeRoom.localParticipant.setMicrophoneEnabled(false);
        } catch {
          // ignore if never enabled or already disconnected
        }
        try {
          activeRoom.localParticipant.audioTrackPublications.forEach((pub) => {
            pub.track?.stop();
          });
        } catch {
          // ignore
        }
        await activeRoom.disconnect().catch(() => undefined);
      }

      const creds = credsRef.current;
      if (notifyBackend && creds && activeRoom) {
        try {
          await disconnectLiveKitAgent(creds.session_id, creds.session_token);
        } catch (err) {
          if (mountedRef.current) {
            setErrorBanner(
              err instanceof Error ? `Voice disconnect warning: ${err.message}` : "Failed notifying backend voice disconnect.",
            );
          }
        }
      }

      if (mountedRef.current) {
        setVoiceCallState("disconnected");
        setMicMuted(false);
        setVoiceStatus((cur) => (cur === "SPEAKING" || cur === "LISTENING" ? "IDLE" : cur));
      }
    },
    [],
  );

  const bootSession = useCallback(
    async (forceNew = false, recoveryNotice?: string) => {
      const epoch = ++sessionEpochRef.current;
      recoveringAuthRef.current = false;
      bootAbortRef.current?.abort();
      const abortController = new AbortController();
      bootAbortRef.current = abortController;

      cancelBrowserSpeech();
      sessionWsRef.current?.close();
      sessionWsRef.current = null;
      xrayWsRef.current?.close();
      xrayWsRef.current = null;
      await teardownLiveKit(true);
      if (epoch !== sessionEpochRef.current || !mountedRef.current) return;

      maxSeqRef.current = 0;
      if (forceNew) {
        clearStoredCredentials();
        sharedInitialBootPromise = null;
      }

      // Immediately isolate UI from any previous session data during transition
      credsRef.current = null;
      setSessionId("");
      setSessionToken("");
      setSnapshot(null);
      setWsConnected(false);
      setXrayConnected(false);
      setXrayItems([]);
      setUploadedDocs([]);
      setOptimisticUserMsgs([]);
      setTurnRagMap({});
      setStreamingReply("");
      setGenerationId(0);
      setVoiceStatus("IDLE");
      setLoading(true);
      setErrorBanner(recoveryNotice ?? null);

      try {
        let creds = forceNew ? null : loadStoredCredentials();
        let snap: SessionSnapshot | null = null;

        if (creds) {
          try {
            snap = await getSessionSnapshot(creds.session_id, creds.session_token, abortController.signal);
          } catch (err) {
            if (abortController.signal.aborted || epoch !== sessionEpochRef.current) return;
            if (err instanceof ApiError && (isAuthErrorStatus(err.status) || err.status === 404)) {
              clearStoredCredentials();
              creds = null;
              snap = null;
            } else {
              throw err;
            }
          }
        }

        if (!creds || !snap) {
          if (!forceNew && sharedInitialBootPromise) {
            const created = await sharedInitialBootPromise;
            if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
            creds = { session_id: created.session_id, session_token: created.session_token };
            saveStoredCredentials(creds);
            snap = created;
          } else {
            const createPromise = createSession(undefined, abortController.signal);
            if (!forceNew) {
              sharedInitialBootPromise = createPromise;
            }
            try {
              const created = await createPromise;
              if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
              creds = { session_id: created.session_id, session_token: created.session_token };
              saveStoredCredentials(creds);
              snap = created;
            } finally {
              if (sharedInitialBootPromise === createPromise) {
                sharedInitialBootPromise = null;
              }
            }
          }
        }

        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;

        credsRef.current = creds;
        setSessionId(creds.session_id);
        setSessionToken(creds.session_token);
        setSnapshot(snap);
        if (snap.documents) {
          setUploadedDocs(snap.documents);
        }
        reconcileOptimisticMessages(snap);

        const [evRes, healthRes] = await Promise.all([
          getSessionEvents(creds.session_id, creds.session_token, 0, 150, abortController.signal),
          fetchHealth(abortController.signal).catch(() => null),
        ]);
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;

        if (healthRes) setOutboxRunning(healthRes.outbox_running);
        if (evRes.events.length > 0) {
          maxSeqRef.current = Math.max(...evRes.events.map((e) => e.sequence));
          mergeXrayItems(evRes.events.map(mapEventRecord));
        }
      } catch (err) {
        if (abortController.signal.aborted || epoch !== sessionEpochRef.current || !mountedRef.current) return;
        setErrorBanner(err instanceof Error ? err.message : "Failed connecting to SonicCore backend.");
      } finally {
        if (epoch === sessionEpochRef.current && mountedRef.current) {
          setLoading(false);
        }
      }
    },
    [cancelBrowserSpeech, mergeXrayItems, reconcileOptimisticMessages, teardownLiveKit],
  );

  const handleInvalidCredentials = useCallback(
    (epoch: number, reason: string) => {
      if (epoch !== sessionEpochRef.current || recoveringAuthRef.current || !mountedRef.current) return;
      recoveringAuthRef.current = true;
      clearStoredCredentials();
      void bootSession(true, reason);
    },
    [bootSession],
  );

  const refreshSnapshotAndEvents = useCallback(
    async (expectedEpoch?: number) => {
      const epoch = expectedEpoch ?? sessionEpochRef.current;
      const creds = credsRef.current;
      if (!creds || epoch !== sessionEpochRef.current) return;

      try {
        const [snap, evRes] = await Promise.all([
          getSessionSnapshot(creds.session_id, creds.session_token),
          getSessionEvents(creds.session_id, creds.session_token, maxSeqRef.current, 150),
        ]);
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;

        setSnapshot(snap);
        if (snap.documents) {
          setUploadedDocs(snap.documents);
        }
        reconcileOptimisticMessages(snap);

        if (evRes.events.length > 0) {
          const highest = Math.max(...evRes.events.map((e) => e.sequence));
          maxSeqRef.current = Math.max(maxSeqRef.current, highest);
          mergeXrayItems(evRes.events.map(mapEventRecord));
        }
      } catch (err) {
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        if (err instanceof ApiError && isAuthErrorStatus(err.status)) {
          handleInvalidCredentials(
            epoch,
            "Session token expired or was invalidated; recovered into a fresh guest session.",
          );
          return;
        }
        if (err instanceof ApiError && err.status === 404) {
          handleInvalidCredentials(epoch, "Session not found on server; initialized a fresh guest session.");
        }
      }
    },
    [handleInvalidCredentials, mergeXrayItems, reconcileOptimisticMessages],
  );

  useEffect(() => {
    mountedRef.current = true;
    void bootSession(false);

    const notifyVoiceLeaveOnUnload = () => {
      const creds = credsRef.current;
      if (!creds || (!roomRef.current && !activeCandidateRoomRef.current && !livekitLockRef.current)) {
        return;
      }
      try {
        void fetch(`/api/livekit/${encodeURIComponent(creds.session_id)}/disconnect`, {
          method: "POST",
          headers: { "X-Session-Token": creds.session_token },
          keepalive: true,
        });
      } catch {
        // best-effort unload notification
      }
    };
    window.addEventListener("pagehide", notifyVoiceLeaveOnUnload);

    return () => {
      window.removeEventListener("pagehide", notifyVoiceLeaveOnUnload);
      mountedRef.current = false;
      sessionEpochRef.current += 1;
      bootAbortRef.current?.abort();
      cancelBrowserSpeech();
      void teardownLiveKit(true);
    };
  }, [bootSession, cancelBrowserSpeech, teardownLiveKit]);

  // WebSockets: bounded exponential backoff + jitter, heartbeat ping/pong, replay on open, auth close detection
  useEffect(() => {
    if (!sessionId || !sessionToken) {
      setWsConnected(false);
      setXrayConnected(false);
      return;
    }

    const epoch = sessionEpochRef.current;
    let cancelled = false;
    let sessionRetryTimer: number | null = null;
    let xrayRetryTimer: number | null = null;
    let sessionConnectTimer: number | null = null;
    let xrayConnectTimer: number | null = null;
    let sessionHeartbeatTimer: number | null = null;
    let xrayHeartbeatTimer: number | null = null;
    let sessionAttempt = 0;
    let xrayAttempt = 0;

    setWsConnected(false);
    setXrayConnected(false);

    const nextBackoff = (attempt: number) =>
      Math.min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * Math.pow(2, attempt)) + Math.floor(Math.random() * 350);

    const connectSessionWs = () => {
      if (cancelled || epoch !== sessionEpochRef.current) return;
      const existing = sessionWsRef.current;
      if (existing && existing.readyState <= WebSocket.OPEN) return;
      if (sessionRetryTimer) {
        window.clearTimeout(sessionRetryTimer);
        sessionRetryTimer = null;
      }
      const ws = new WebSocket(buildWsUrl(`/ws/session/${encodeURIComponent(sessionId)}`, sessionToken));
      sessionWsRef.current = ws;
      if (sessionConnectTimer) window.clearTimeout(sessionConnectTimer);
      sessionConnectTimer = window.setTimeout(() => {
        if (sessionWsRef.current === ws && ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
      }, 6_000);

      ws.onopen = () => {
        if (sessionConnectTimer) {
          window.clearTimeout(sessionConnectTimer);
          sessionConnectTimer = null;
        }
        if (sessionRetryTimer) {
          window.clearTimeout(sessionRetryTimer);
          sessionRetryTimer = null;
        }
        if (cancelled || epoch !== sessionEpochRef.current) {
          ws.close();
          return;
        }
        sessionAttempt = 0;
        setWsConnected(true);
        void refreshSnapshotAndEvents(epoch);
        if (sessionHeartbeatTimer) window.clearInterval(sessionHeartbeatTimer);
        sessionHeartbeatTimer = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "ping" }));
          }
        }, HEARTBEAT_INTERVAL_MS);
      };

      ws.onclose = (evt) => {
        if (sessionConnectTimer) {
          window.clearTimeout(sessionConnectTimer);
          sessionConnectTimer = null;
        }
        if (sessionHeartbeatTimer) {
          window.clearInterval(sessionHeartbeatTimer);
          sessionHeartbeatTimer = null;
        }
        if (sessionWsRef.current === ws) sessionWsRef.current = null;
        if (cancelled || epoch !== sessionEpochRef.current) return;

        setWsConnected(false);
        // Mark any still-unacked sending turns explicitly so UI never misleads the visitor
        setOptimisticUserMsgs((prev) =>
          prev.map((m) => (m.delivery_state === "sending" ? { ...m, delivery_state: "unconfirmed" } : m)),
        );

        if (evt.code === 4401 || evt.code === 4403) {
          cancelled = true;
          handleInvalidCredentials(epoch, "Session authentication expired or rejected; started a fresh session.");
          return;
        }

        const delay = nextBackoff(sessionAttempt);
        sessionAttempt += 1;
        if (sessionRetryTimer) window.clearTimeout(sessionRetryTimer);
        sessionRetryTimer = window.setTimeout(connectSessionWs, delay);
      };

      ws.onmessage = (evt) => {
        if (cancelled || epoch !== sessionEpochRef.current) return;
        try {
          const frame = JSON.parse(String(evt.data)) as Record<string, unknown>;
          const kind = String(frame.type ?? "");

          if (kind === "pong") return;

          if (kind === "turn_ack" && typeof frame.client_turn_id === "string") {
            const ctid = frame.client_turn_id;
            setOptimisticUserMsgs((prev) =>
              prev.map((m) => (m.client_turn_id === ctid ? { ...m, delivery_state: "acknowledged" } : m)),
            );
            return;
          }

          if (kind === "session_snapshot" && frame.snapshot) {
            const snap = frame.snapshot as SessionSnapshot;
            setSnapshot(snap);
            if (snap.documents) setUploadedDocs(snap.documents);
            reconcileOptimisticMessages(snap);
          } else if (kind === "voice_message" && frame.message) {
            const msg = frame.message as ChatMessage;
            setStreamingReply("");
            setSnapshot((prev) => {
              if (!prev) return prev;
              const hist = prev.history ?? [];
              if (hist.some((m) => m.message_id === msg.message_id)) return prev;
              return {
                ...prev,
                turn_id: Math.max(prev.turn_id ?? 0, (msg.turn_id ?? 0) + 1),
                history: [...hist, msg],
              };
            });
          } else if (kind === "voice_turn_interrupted") {
            setStreamingReply("");
          } else if (kind === "speech_chunk") {
            const delta = String(frame.delta ?? "");
            if (delta) {
              setVoiceStatus("STREAMING");
              setStreamingReply((prev) => prev + delta);
            }
          } else if (kind === "voice_turn_outcome" && frame.outcome) {
            const outcome = frame.outcome as TurnOutcomePayload & {
              message?: ChatMessage | null;
              has_task?: boolean;
            };
            setStreamingReply("");
            if (outcome.rag && !outcome.rag.skipped_by_gate) {
              setTurnRagMap((prev) => ({ ...prev, [outcome.turn_id]: outcome.rag ?? null }));
            }
            if (outcome.message) {
              const msg = outcome.message;
              setSnapshot((prev) => {
                if (!prev) return prev;
                const hist = prev.history ?? [];
                if (hist.some((m) => m.message_id === msg.message_id)) return prev;
                return { ...prev, history: [...hist, msg] };
              });
            }
            if (outcome.stale_dropped || outcome.was_interrupted) {
              setVoiceStatus("INTERRUPTED");
              window.setTimeout(() => {
                if (epoch === sessionEpochRef.current && mountedRef.current) {
                  setVoiceStatus((cur) =>
                    cur === "INTERRUPTED"
                      ? voiceCallStateRef.current === "connected"
                        ? "LISTENING"
                        : "IDLE"
                      : cur,
                  );
                }
              }, 1200);
            } else if (voiceCallStateRef.current === "connected") {
              setVoiceStatus("LISTENING");
            } else {
              setVoiceStatus("IDLE");
            }
            if (outcome.has_task || outcome.stale_dropped) {
              void refreshSnapshotAndEvents(epoch);
            }
          } else if (kind === "turn_outcome" && frame.outcome) {
            const outcome = frame.outcome as TurnOutcomePayload;
            setStreamingReply("");
            if (outcome.client_turn_id) {
              setOptimisticUserMsgs((prev) =>
                prev.filter((m) => m.client_turn_id !== outcome.client_turn_id),
              );
            }
            if (outcome.rag && !outcome.rag.skipped_by_gate) {
              setTurnRagMap((prev) => ({ ...prev, [outcome.turn_id]: outcome.rag ?? null }));
            }
            if (outcome.stale_dropped || outcome.was_interrupted) {
              setVoiceStatus("INTERRUPTED");
              window.setTimeout(() => {
                if (epoch === sessionEpochRef.current && mountedRef.current) {
                  setVoiceStatus((cur) => (cur === "INTERRUPTED" ? "IDLE" : cur));
                }
              }, 1200);
            } else {
              setVoiceStatus("IDLE");
              if (outcome.spoken_text) speakBrowserFallback(outcome.spoken_text);
            }
            void refreshSnapshotAndEvents(epoch);
          } else if (kind === "proactive_notice") {
            const spoken = String(frame.spoken_text ?? "");
            if (spoken) speakBrowserFallback(spoken);
            void refreshSnapshotAndEvents(epoch);
          } else if (kind === "interrupted") {
            if (typeof frame.generation_id === "number") {
              setGenerationId(frame.generation_id);
            }
            setStreamingReply("");
            setVoiceStatus("INTERRUPTED");
            window.setTimeout(() => {
              if (epoch === sessionEpochRef.current && mountedRef.current) {
                setVoiceStatus((cur) => (cur === "INTERRUPTED" ? "IDLE" : cur));
              }
            }, 1200);
            void refreshSnapshotAndEvents(epoch);
          } else if (kind === "reset_completed" || kind === "approval_resolved" || kind === "task_cancelled") {
            void refreshSnapshotAndEvents(epoch);
          } else if (kind === "error") {
            setErrorBanner(String(frame.error ?? "WebSocket error"));
          }
        } catch {
          // ignore unparseable frame
        }
      };
    };

    const connectXrayWs = () => {
      if (cancelled || epoch !== sessionEpochRef.current) return;
      const existing = xrayWsRef.current;
      if (existing && existing.readyState <= WebSocket.OPEN) return;
      if (xrayRetryTimer) {
        window.clearTimeout(xrayRetryTimer);
        xrayRetryTimer = null;
      }
      const ws = new WebSocket(buildWsUrl(`/ws/xray/${encodeURIComponent(sessionId)}`, sessionToken));
      xrayWsRef.current = ws;
      if (xrayConnectTimer) window.clearTimeout(xrayConnectTimer);
      xrayConnectTimer = window.setTimeout(() => {
        if (xrayWsRef.current === ws && ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
      }, 6_000);

      ws.onopen = () => {
        if (xrayConnectTimer) {
          window.clearTimeout(xrayConnectTimer);
          xrayConnectTimer = null;
        }
        if (xrayRetryTimer) {
          window.clearTimeout(xrayRetryTimer);
          xrayRetryTimer = null;
        }
        if (cancelled || epoch !== sessionEpochRef.current) {
          ws.close();
          return;
        }
        xrayAttempt = 0;
        setXrayConnected(true);
        // Immediately catch up on any events emitted before or during WS disconnect
        void refreshSnapshotAndEvents(epoch);
        if (xrayHeartbeatTimer) window.clearInterval(xrayHeartbeatTimer);
        xrayHeartbeatTimer = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "ping" }));
          }
        }, HEARTBEAT_INTERVAL_MS);
      };

      ws.onclose = (evt) => {
        if (xrayConnectTimer) {
          window.clearTimeout(xrayConnectTimer);
          xrayConnectTimer = null;
        }
        if (xrayHeartbeatTimer) {
          window.clearInterval(xrayHeartbeatTimer);
          xrayHeartbeatTimer = null;
        }
        if (xrayWsRef.current === ws) xrayWsRef.current = null;
        if (cancelled || epoch !== sessionEpochRef.current) return;

        setXrayConnected(false);
        if (evt.code === 4401 || evt.code === 4403) {
          cancelled = true;
          handleInvalidCredentials(epoch, "X-Ray WebSocket authorization rejected; started a fresh session.");
          return;
        }
        const delay = nextBackoff(xrayAttempt);
        xrayAttempt += 1;
        if (xrayRetryTimer) window.clearTimeout(xrayRetryTimer);
        xrayRetryTimer = window.setTimeout(connectXrayWs, delay);
      };

      ws.onmessage = (evt) => {
        if (cancelled || epoch !== sessionEpochRef.current) return;
        try {
          const data = JSON.parse(String(evt.data)) as Record<string, unknown>;
          if (data.type === "pong") return;
          if (data.source === "outbox") {
            const rawOutboxId = typeof data.outbox_id === "string" ? data.outbox_id.trim() : "";
            if (!rawOutboxId) {
              console.warn("SonicCore X-Ray ignored outbox frame missing stable outbox_id:", data);
              return;
            }
            const payloadObj = (data.payload as Record<string, unknown>) ?? {};
            const underlyingEventId =
              typeof payloadObj.event_id === "string" && payloadObj.event_id.trim()
                ? payloadObj.event_id.trim()
                : null;
            const seqVal = typeof payloadObj.sequence === "number" ? payloadObj.sequence : undefined;
            if (seqVal !== undefined) {
              maxSeqRef.current = Math.max(maxSeqRef.current, seqVal);
            }

            const item: XRayFeedItem = {
              id: underlyingEventId ? `evt:${underlyingEventId}` : `outbox:${rawOutboxId}`,
              source: "outbox",
              sequence: seqVal,
              event_type: String(data.event_type ?? "OUTBOX_EVENT"),
              conversation_revision:
                typeof payloadObj.conversation_revision === "number" ? payloadObj.conversation_revision : undefined,
              task_id: typeof payloadObj.task_id === "string" ? payloadObj.task_id : undefined,
              aggregate_type: String(data.aggregate_type ?? ""),
              idempotency_key: String(data.idempotency_key ?? ""),
              outbox_id: rawOutboxId,
              outbox_delivered: true,
              attempts: Number(data.attempts ?? 1),
              timestamp: Number(data.created_at ?? Date.now() / 1000),
              payload: payloadObj,
            };
            mergeXrayItems([item]);

            if (
              [
                "TASK_APPROVAL_REQUESTED",
                "TASK_WAITING_APPROVAL",
                "TASK_SUCCEEDED",
                "TASK_FAILED",
                "TASK_OUTCOME_UNKNOWN",
                "TASK_SCOPE_RESET",
                "TASK_SUPERSEDED",
                "ARTIFACT_CREATED",
                "ARTIFACT_REGISTERED",
              ].includes(item.event_type) ||
              (item.event_type === "MESSAGE_COMMITTED" && voiceCallStateRef.current === "connected")
            ) {
              void refreshSnapshotAndEvents(epoch);
            }
          }
        } catch {
          // ignore malformed outbox JSON
        }
      };
    };

    const handleOnline = () => {
      if (cancelled || epoch !== sessionEpochRef.current) return;
      if (!sessionWsRef.current || sessionWsRef.current.readyState > WebSocket.OPEN) {
        sessionAttempt = 0;
        connectSessionWs();
      }
      if (!xrayWsRef.current || xrayWsRef.current.readyState > WebSocket.OPEN) {
        xrayAttempt = 0;
        connectXrayWs();
      }
    };
    window.addEventListener("online", handleOnline);

    connectSessionWs();
    connectXrayWs();

    return () => {
      cancelled = true;
      window.removeEventListener("online", handleOnline);
      setWsConnected(false);
      setXrayConnected(false);
      if (sessionRetryTimer) window.clearTimeout(sessionRetryTimer);
      if (xrayRetryTimer) window.clearTimeout(xrayRetryTimer);
      if (sessionConnectTimer) window.clearTimeout(sessionConnectTimer);
      if (xrayConnectTimer) window.clearTimeout(xrayConnectTimer);
      if (sessionHeartbeatTimer) window.clearInterval(sessionHeartbeatTimer);
      if (xrayHeartbeatTimer) window.clearInterval(xrayHeartbeatTimer);
      sessionWsRef.current?.close();
      xrayWsRef.current?.close();
    };
  }, [
    sessionId,
    sessionToken,
    handleInvalidCredentials,
    mergeXrayItems,
    reconcileOptimisticMessages,
    refreshSnapshotAndEvents,
    speakBrowserFallback,
  ]);

  // Periodically sync running timers while active tasks are running
  useEffect(() => {
    if (!snapshot) return;
    const epoch = sessionEpochRef.current;
    const hasRunning = (snapshot.active_tasks ?? []).some(
      (t) => t.status === "RUNNING" || t.status === "CREATED" || t.status === "QUEUED",
    );
    if (!hasRunning) return;
    const timer = window.setInterval(() => {
      void refreshSnapshotAndEvents(epoch);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [snapshot, refreshSnapshotAndEvents]);

  const sendTurn = useCallback(
    (transcript: string, wasInterruption = false): boolean => {
      const clean = transcript.trim();
      if (!clean || !sessionId) return false;
      setErrorBanner(null);
      cancelBrowserSpeech();

      const ws = sessionWsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        setErrorBanner("Session WebSocket is not connected yet — message was not sent.");
        return false;
      }

      const clientTurnId = generateClientTurnId();
      try {
        ws.send(
          JSON.stringify({
            type: "turn",
            transcript: clean,
            client_turn_id: clientTurnId,
            was_interruption: wasInterruption || voiceStatus === "STREAMING" || voiceStatus === "SPEAKING",
          }),
        );
      } catch {
        setErrorBanner("Failed transmitting turn over WebSocket — message was not sent.");
        return false;
      }

      setOptimisticUserMsgs((prev) => [
        ...prev,
        {
          message_id: clientTurnId,
          client_turn_id: clientTurnId,
          delivery_state: "sending",
          role: "user",
          content: clean,
          turn_id: snapshot?.turn_id ?? 0,
          was_interrupted: wasInterruption,
          timestamp: Date.now() / 1000,
        },
      ]);
      return true;
    },
    [sessionId, snapshot?.turn_id, voiceStatus, cancelBrowserSpeech],
  );

  const triggerInterrupt = useCallback(async () => {
    const epoch = sessionEpochRef.current;
    const creds = credsRef.current;
    if (!creds) return;
    cancelBrowserSpeech();
    setStreamingReply("");
    try {
      const res = await interruptOutput(creds.session_id, creds.session_token);
      if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
      setGenerationId(res.generation_id);
      setVoiceStatus("INTERRUPTED");
      window.setTimeout(() => {
        if (epoch === sessionEpochRef.current && mountedRef.current) {
          setVoiceStatus((cur) => (cur === "INTERRUPTED" ? "IDLE" : cur));
        }
      }, 1200);
      await refreshSnapshotAndEvents(epoch);
    } catch (err) {
      if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
      setErrorBanner(err instanceof Error ? err.message : "Failed to interrupt output.");
    }
  }, [cancelBrowserSpeech, refreshSnapshotAndEvents]);

  const triggerReset = useCallback(
    async (clearContext: boolean) => {
      const epoch = sessionEpochRef.current;
      const creds = credsRef.current;
      if (!creds) return;
      cancelBrowserSpeech();
      setStreamingReply("");
      try {
        await resetTaskScope(creds.session_id, creds.session_token, clearContext);
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        setGenerationId((g) => g + 1);
        setVoiceStatus("IDLE");
        await refreshSnapshotAndEvents(epoch);
      } catch (err) {
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        setErrorBanner(err instanceof Error ? err.message : "Failed to reset task scope.");
      }
    },
    [cancelBrowserSpeech, refreshSnapshotAndEvents],
  );

  const submitApproval = useCallback(
    async (approvalId: string, decision: "APPROVE" | "DENY") => {
      const epoch = sessionEpochRef.current;
      const creds = credsRef.current;
      if (!creds || resolvingApprovalsRef.current.has(approvalId)) return;

      resolvingApprovalsRef.current.add(approvalId);
      setResolvingApprovals((prev) => ({ ...prev, [approvalId]: true }));
      setErrorBanner(null);
      try {
        await resolveApproval(approvalId, creds.session_id, creds.session_token, decision);
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        await refreshSnapshotAndEvents(epoch);
      } catch (err) {
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        setErrorBanner(err instanceof Error ? err.message : "Approval action failed.");
        await refreshSnapshotAndEvents(epoch);
      } finally {
        resolvingApprovalsRef.current.delete(approvalId);
        if (mountedRef.current) {
          setResolvingApprovals((prev) => {
            const next = { ...prev };
            delete next[approvalId];
            return next;
          });
        }
      }
    },
    [refreshSnapshotAndEvents],
  );

  const cancelActiveTask = useCallback(
    async (taskId: string) => {
      const epoch = sessionEpochRef.current;
      const creds = credsRef.current;
      if (!creds) return;
      try {
        await cancelTask(taskId, creds.session_id, creds.session_token);
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        await refreshSnapshotAndEvents(epoch);
      } catch (err) {
        if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
        setErrorBanner(err instanceof Error ? err.message : "Failed to cancel task.");
      }
    },
    [refreshSnapshotAndEvents],
  );

  const uploadDoc = useCallback(async (file: File) => {
    const epoch = sessionEpochRef.current;
    const creds = credsRef.current;
    if (!creds) return;
    setUploadingDoc(true);
    setErrorBanner(null);
    try {
      const res = await uploadKnowledgeFile(file, creds.session_id, creds.session_token);
      if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
      setUploadedDocs((prev) => [res, ...prev.filter((d) => d.doc_id !== res.doc_id)]);
    } catch (err) {
      if (epoch !== sessionEpochRef.current || !mountedRef.current) return;
      setErrorBanner(err instanceof Error ? err.message : "Document upload failed.");
    } finally {
      if (epoch === sessionEpochRef.current && mountedRef.current) {
        setUploadingDoc(false);
      }
    }
  }, []);

  const downloadArtifact = useCallback(async (artifactId: string, filename: string) => {
    const creds = credsRef.current;
    if (!creds) return;
    setErrorBanner(null);
    try {
      await downloadArtifactBlob(artifactId, filename, creds.session_token);
    } catch (err) {
      if (mountedRef.current) {
        setErrorBanner(err instanceof Error ? err.message : "Failed downloading artifact.");
      }
    }
  }, []);

  const cancelLiveKitConnect = useCallback(async () => {
    livekitAttemptRef.current += 1;
    livekitAbortRef.current?.abort();
    livekitAbortRef.current = null;
    livekitLockRef.current = false;
    await teardownLiveKit(true);
  }, [teardownLiveKit]);

  const startLiveKitVoice = useCallback(async () => {
    const creds = credsRef.current;
    if (!creds || livekitLockRef.current || roomRef.current) return;

    const epoch = sessionEpochRef.current;
    const attemptId = ++livekitAttemptRef.current;
    livekitLockRef.current = true;
    const abortCtrl = new AbortController();
    livekitAbortRef.current = abortCtrl;

    setVoiceCallState("connecting");
    setErrorBanner(null);

    let candidateRoom: Room | null = null;
    try {
      const lk = await requestLiveKitToken(creds.session_id, creds.session_token, abortCtrl.signal);
      if (attemptId !== livekitAttemptRef.current || epoch !== sessionEpochRef.current || !mountedRef.current) {
        return;
      }

      const room = new Room({
        adaptiveStream: true,
        dynacast: true,
        audioCaptureDefaults: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      candidateRoom = room;
      activeCandidateRoomRef.current = room;
      const audioCtx = new AudioContext();
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 64;
      const bins = new Uint8Array(analyser.frequencyBinCount);

      const isOwnedRoom = () =>
        (roomRef.current === room || activeCandidateRoomRef.current === room) &&
        attemptId === livekitAttemptRef.current &&
        epoch === sessionEpochRef.current &&
        mountedRef.current;

      const updateMeter = () => {
        if (!isOwnedRoom()) return;
        analyser.getByteFrequencyData(bins);
        const avg = bins.reduce((acc, v) => acc + v, 0) / Math.max(1, bins.length);
        setAudioLevel(Math.min(1, avg / 140));
        rafRef.current = requestAnimationFrame(updateMeter);
      };

      const attachRemoteAudioTrack = (track: RemoteTrack) => {
        if (!isOwnedRoom()) return;
        if (track.kind === Track.Kind.Audio) {
          const trackKey = track.sid ?? `track_${Date.now()}_${Math.random().toString(16).slice(2, 6)}`;
          if (attachedElementsMapRef.current.has(trackKey)) return;
          const el = track.attach();
          el.autoplay = true;
          el.muted = false;
          el.style.display = "none";
          document.body.appendChild(el);
          attachedElementsMapRef.current.set(trackKey, el);
          try {
            const playResult = el.play?.();
            if (playResult && typeof playResult.catch === "function") {
              playResult.catch(() => undefined);
            }
          } catch {
            // ignore autoplay / jsdom playback rejections
          }
          if (track.mediaStream) {
            try {
              const src = audioCtx.createMediaStreamSource(track.mediaStream);
              src.connect(analyser);
              sourceNodesRef.current.push(src);
            } catch {
              // ignore analyser errors
            }
          }
          setVoiceStatus("SPEAKING");
        }
      };

      room.on(RoomEvent.TrackSubscribed, attachRemoteAudioTrack);

      room.on(RoomEvent.TrackUnsubscribed, (track: RemoteTrack) => {
        const trackKey = track.sid;
        if (trackKey && attachedElementsMapRef.current.has(trackKey)) {
          const trackedEl = attachedElementsMapRef.current.get(trackKey);
          trackedEl?.pause();
          if (trackedEl) trackedEl.srcObject = null;
          trackedEl?.remove();
          attachedElementsMapRef.current.delete(trackKey);
        }
        track.detach().forEach((el) => {
          el.pause();
          el.srcObject = null;
          el.remove();
          for (const [k, v] of attachedElementsMapRef.current.entries()) {
            if (v === el) attachedElementsMapRef.current.delete(k);
          }
        });
        if (isOwnedRoom()) {
          setVoiceStatus("LISTENING");
        }
      });

      room.on(RoomEvent.Disconnected, () => {
        if (!isOwnedRoom()) {
          return;
        }
        void teardownLiveKit(true);
      });

      // Request audio unlock inside user click chain before async WebRTC connect finishes
      const roomWithAudio = room as unknown as {
        startAudio?: () => Promise<void>;
        remoteParticipants?: Map<string, { audioTrackPublications?: Map<string, { track?: RemoteTrack }> }>;
      };
      if (typeof roomWithAudio.startAudio === "function") {
        await roomWithAudio.startAudio().catch(() => undefined);
      }

      await room.connect(lk.livekit_url, lk.token);
      if (attemptId !== livekitAttemptRef.current || epoch !== sessionEpochRef.current || !mountedRef.current) {
        if (activeCandidateRoomRef.current === room) activeCandidateRoomRef.current = null;
        await room.disconnect().catch(() => undefined);
        await audioCtx.close().catch(() => undefined);
        return;
      }

      roomRef.current = room;
      if (activeCandidateRoomRef.current === room) activeCandidateRoomRef.current = null;
      audioCtxRef.current = audioCtx;
      if (typeof roomWithAudio.startAudio === "function") {
        await roomWithAudio.startAudio().catch(() => undefined);
      }
      roomWithAudio.remoteParticipants?.forEach((participant) => {
        participant.audioTrackPublications?.forEach((pub) => {
          if (pub.track) {
            attachRemoteAudioTrack(pub.track);
          }
        });
      });
      await room.localParticipant.setMicrophoneEnabled(true);

      // Hold "Warming SonicCore Voice..." until backend reports mic subscribed +
      // STT/VAD pipeline streaming so Turn #0 starts hot without first-turn lag.
      if (lk.agent_connected) {
        const waitWithAbort = (ms: number) =>
          new Promise<void>((resolve) => {
            if (abortCtrl.signal.aborted) {
              resolve();
              return;
            }
            const timer = window.setTimeout(() => {
              abortCtrl.signal.removeEventListener("abort", onAbort);
              resolve();
            }, ms);
            const onAbort = () => {
              window.clearTimeout(timer);
              resolve();
            };
            abortCtrl.signal.addEventListener("abort", onAbort, { once: true });
          });

        let sawStatusEndpoint = false;
        let ready = false;
        const deadlineMs = Date.now() + 6000;
        while (Date.now() < deadlineMs && !abortCtrl.signal.aborted) {
          if (attemptId !== livekitAttemptRef.current || epoch !== sessionEpochRef.current || !mountedRef.current) {
            return;
          }
          try {
            const st = await fetchLiveKitVoiceStatus(creds.session_id, creds.session_token, abortCtrl.signal);
            if (typeof st?.voice_ready === "boolean") {
              sawStatusEndpoint = true;
              if (st.voice_ready) {
                ready = true;
                break;
              }
            } else {
              break;
            }
          } catch {
            break;
          }
          await waitWithAbort(120);
        }
        if (sawStatusEndpoint && ready && !abortCtrl.signal.aborted) {
          await waitWithAbort(220);
        }
        if (attemptId !== livekitAttemptRef.current || epoch !== sessionEpochRef.current || !mountedRef.current) {
          return;
        }
        if (sawStatusEndpoint && !ready) {
          setErrorBanner(
            "Joined voice room, but backend audio stream did not subscribe yet — check microphone permission or click End and retry.",
          );
        }
      }

      const micTrack = room.localParticipant.getTrackPublication(Track.Source.Microphone)?.track;
      if (micTrack?.mediaStream) {
        try {
          const micSrc = audioCtx.createMediaStreamSource(micTrack.mediaStream);
          micSrc.connect(analyser);
          sourceNodesRef.current.push(micSrc);
        } catch {
          // ignore
        }
      }

      rafRef.current = requestAnimationFrame(updateMeter);
      setVoiceCallState("connected");
      setMicMuted(false);
      setVoiceStatus("LISTENING");
      if (!lk.agent_connected && lk.agent_error) {
        setErrorBanner(`LiveKit room joined, but backend voice agent warning: ${lk.agent_error}`);
      }
    } catch (err) {
      if (candidateRoom) {
        await candidateRoom.disconnect().catch(() => undefined);
      }
      if (attemptId !== livekitAttemptRef.current || epoch !== sessionEpochRef.current || !mountedRef.current) {
        return;
      }
      await teardownLiveKit(false);
      if (err instanceof ApiError && err.status === 503) {
        setVoiceCallState("unavailable");
        setErrorBanner(
          "LiveKit signaling is not configured on backend (.env LIVEKIT_* unset). Using WebSocket text & optional speech readback.",
        );
      } else if (!abortCtrl.signal.aborted) {
        setErrorBanner(err instanceof Error ? err.message : "Failed starting LiveKit voice.");
      }
    } finally {
      if (activeCandidateRoomRef.current === candidateRoom) {
        activeCandidateRoomRef.current = null;
      }
      livekitLockRef.current = false;
      if (livekitAbortRef.current === abortCtrl) {
        livekitAbortRef.current = null;
      }
    }
  }, [teardownLiveKit]);

  const toggleMicMute = useCallback(async () => {
    const room = roomRef.current;
    if (!room) return;
    const nextMuted = !micMuted;
    await room.localParticipant.setMicrophoneEnabled(!nextMuted);
    setMicMuted(nextMuted);
    setVoiceStatus(nextMuted ? "IDLE" : "LISTENING");
  }, [micMuted]);

  const combinedMessages: ChatMessage[] = [
    ...(snapshot?.history ?? []),
    ...optimisticUserMsgs,
  ];

  return {
    sessionId,
    sessionToken,
    snapshot,
    generationId,
    voiceStatus,
    streamingReply,
    combinedMessages,
    turnRagMap,
    xrayItems,
    uploadedDocs,
    uploadingDoc,
    wsConnected,
    xrayConnected,
    outboxRunning,
    loading,
    errorBanner,
    dismissError: () => setErrorBanner(null),
    resolvingApprovals,
    voiceCallState,
    micMuted,
    audioLevel,
    speechReadback,
    setSpeechReadback,
    sendTurn,
    triggerInterrupt,
    triggerReset,
    createNewGuestSession: () => bootSession(true),
    submitApproval,
    cancelActiveTask,
    uploadDoc,
    downloadArtifact,
    startLiveKitVoice,
    cancelLiveKitConnect,
    stopLiveKitVoice: () => teardownLiveKit(true),
    toggleMicMute,
    refreshSnapshotAndEvents,
  };
}
