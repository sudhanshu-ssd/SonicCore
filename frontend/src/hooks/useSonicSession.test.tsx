import { StrictMode } from "react";
import { act, fireEvent, render, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";
import type { SessionSnapshot } from "../types/runtime";

// ---------------------------------------------------------------------------
// Hoisted Mocks (livekit-client)
// ---------------------------------------------------------------------------

const { mockRoomInstances, MockRoomClass, MockRoomEvent, MockTrack, connectHooks } = vi.hoisted(() => {
  type Listener = (...args: unknown[]) => void;
  const hooks: { onConnect: ((room: HoistedMockRoom) => void | Promise<void>) | null } = { onConnect: null };

  class HoistedMockRoom {
    listeners = new Map<string, Listener[]>();
    connect = vi.fn(async (_url: string, _token: string) => {
      if (hooks.onConnect) {
        const fn = hooks.onConnect;
        hooks.onConnect = null;
        await fn(this);
      }
    });
    disconnect = vi.fn(async () => undefined);
    startAudio = vi.fn(async () => undefined);
    setMicrophoneEnabled = vi.fn(async (_enabled: boolean) => undefined);
    micTrackStop = vi.fn();
    localParticipant: {
      setMicrophoneEnabled: (enabled: boolean) => Promise<void>;
      getTrackPublication: (_src: string) => { track: { mediaStream: Record<string, unknown> } };
      audioTrackPublications: Map<string, { track?: { stop: () => void } }>;
    };

    constructor(_opts?: Record<string, unknown>) {
      this.localParticipant = {
        setMicrophoneEnabled: (enabled: boolean) => this.setMicrophoneEnabled(enabled),
        getTrackPublication: () => ({ track: { mediaStream: {} } }),
        audioTrackPublications: new Map([["mic_pub", { track: { stop: this.micTrackStop } }]]),
      };
      instances.push(this);
    }

    on(event: string, cb: Listener): this {
      const existing = this.listeners.get(event) ?? [];
      existing.push(cb);
      this.listeners.set(event, existing);
      return this;
    }

    emit(event: string, ...args: unknown[]): void {
      const callbacks = this.listeners.get(event) ?? [];
      for (const cb of callbacks) {
        cb(...args);
      }
    }
  }

  const instances: HoistedMockRoom[] = [];
  return {
    mockRoomInstances: instances,
    MockRoomClass: HoistedMockRoom,
    MockRoomEvent: {
      TrackSubscribed: "TrackSubscribed",
      TrackUnsubscribed: "TrackUnsubscribed",
      Disconnected: "Disconnected",
    },
    MockTrack: {
      Kind: { Audio: "audio" },
      Source: { Microphone: "microphone" },
    },
    connectHooks: hooks,
  };
});

vi.mock("livekit-client", () => ({
  Room: MockRoomClass,
  RoomEvent: MockRoomEvent,
  Track: MockTrack,
}));

import { ExecutionRail } from "../components/ExecutionRail";
import { _resetSharedBootForTests, useSonicSession } from "./useSonicSession";

// ---------------------------------------------------------------------------
// Test Utilities: MockWebSocket, Deferred, Snapshot Builders
// ---------------------------------------------------------------------------

class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  static instances: MockWebSocket[] = [];

  readonly CONNECTING = 0;
  readonly OPEN = 1;
  readonly CLOSING = 2;
  readonly CLOSED = 3;

  url: string;
  readyState = MockWebSocket.CONNECTING;
  sent: string[] = [];
  onopen: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(code = 1000, reason = ""): void {
    if (this.readyState === MockWebSocket.CLOSED) return;
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({ code, reason } as CloseEvent);
  }

  simulateOpen(): void {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.(new Event("open"));
  }

  simulateMessage(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);
  }

  simulateClose(code = 1006, reason = ""): void {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({ code, reason } as CloseEvent);
  }
}

function createDeferred<T>() {
  let resolve!: (val: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeSnapshot(overrides: Partial<SessionSnapshot> = {}): SessionSnapshot & { session_token: string } {
  return {
    session_id: "sess_default",
    user_id: "guest_demo",
    session_token: "tok_default",
    conversation_revision: 0,
    turn_id: 1,
    rolling_summary: "",
    cached_memories: [],
    history: [],
    active_tasks: [],
    pending_approvals: [],
    completed_receipts: [],
    artifacts: [],
    documents: [],
    acknowledged_client_turn_ids: [],
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function latestWs(fragment: string): MockWebSocket | undefined {
  for (let i = MockWebSocket.instances.length - 1; i >= 0; i -= 1) {
    if (MockWebSocket.instances[i].url.includes(fragment)) {
      return MockWebSocket.instances[i];
    }
  }
  return undefined;
}

describe("Stage 8 Mission Control Frontend & useSonicSession", () => {
  let audioCtxCloseMock: Mock<() => Promise<void>>;
  let sourceDisconnectMock: Mock<() => void>;
  let speechCancelMock: Mock<() => void>;
  let fetchMock: Mock<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>;

  beforeEach(() => {
    _resetSharedBootForTests();
    MockWebSocket.instances = [];
    mockRoomInstances.length = 0;
    connectHooks.onConnect = null;
    sessionStorage.clear();

    audioCtxCloseMock = vi.fn(async () => undefined);
    sourceDisconnectMock = vi.fn();
    speechCancelMock = vi.fn();

    vi.stubGlobal("WebSocket", MockWebSocket);
    vi.stubGlobal(
      "AudioContext",
      class {
        createAnalyser() {
          return {
            fftSize: 64,
            frequencyBinCount: 32,
            getByteFrequencyData: vi.fn(),
          };
        }
        createMediaStreamSource() {
          return {
            connect: vi.fn(),
            disconnect: sourceDisconnectMock,
          };
        }
        close() {
          return audioCtxCloseMock();
        }
      },
    );
    vi.stubGlobal("speechSynthesis", {
      cancel: speechCancelMock,
      speak: vi.fn(),
    });
    vi.stubGlobal("SpeechSynthesisUtterance", class {
      text: string;
      rate = 1;
      onstart: (() => void) | null = null;
      onend: (() => void) | null = null;
      constructor(t: string) {
        this.text = t;
      }
    });

    URL.createObjectURL = vi.fn(() => "blob:mock-artifact");
    URL.revokeObjectURL = vi.fn();

    fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    document.querySelectorAll("audio").forEach((el) => el.remove());
  });

  it("1. F5 reload restores stored session, history, approvals, artifacts, and documents from sessionStorage", async () => {
    sessionStorage.setItem(
      "soniccore_session_v1",
      JSON.stringify({ session_id: "sess_f5", session_token: "tok_f5" }),
    );

    const restoredSnap = makeSnapshot({
      session_id: "sess_f5",
      session_token: "tok_f5",
      history: [
        {
          message_id: "msg_1",
          role: "user",
          content: "Research Stripe",
          turn_id: 1,
          was_interrupted: false,
          timestamp: 100,
        },
      ],
      pending_approvals: [
        {
          approval_id: "app_1",
          task_id: "t_1",
          conversation_revision: 0,
          action_name: "email_send",
          summary: "Send brief to cto@example.com",
          status: "PENDING",
          created_at: 100,
          expires_at: Date.now() / 1000 + 300,
        },
      ],
      artifacts: [
        {
          artifact_id: "art_1",
          filename: "stripe_brief.docx",
          mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
          file_size_bytes: 2048,
          task_id: "t_1",
          created_at: 105,
        },
      ],
      documents: [
        {
          doc_id: "doc_1",
          title: "company_overview.pdf",
          scope_session_id: "sess_f5",
          chunk_count: 4,
          deduplicated: false,
        },
      ],
    });

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (url === "/api/sessions/sess_f5") {
        expect(headers["X-Session-Token"]).toBe("tok_f5");
        return jsonResponse(restoredSnap);
      }
      if (url.startsWith("/api/sessions/sess_f5/events")) {
        return jsonResponse({ session_id: "sess_f5", count: 0, events: [] });
      }
      if (url === "/health") {
        return jsonResponse({ status: "ok", outbox_running: true });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { result } = renderHook(() => useSonicSession());

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.sessionId).toBe("sess_f5");
    expect(result.current.combinedMessages).toHaveLength(1);
    expect(result.current.snapshot?.pending_approvals).toHaveLength(1);
    expect(result.current.snapshot?.artifacts?.[0].artifact_id).toBe("art_1");
    expect(result.current.uploadedDocs).toHaveLength(1);
    expect(fetchMock.mock.calls.some(([u]) => String(u) === "/api/sessions")).toBe(false);
  });

  it("2. Expired/rejected 401/403 HTTP or 4401/4403 WS close clears creds and runs single recovery", async () => {
    let sessionCreateCount = 0;
    let firstRefreshFailed = false;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        sessionCreateCount += 1;
        const sid = sessionCreateCount === 1 ? "sess_old" : `sess_fresh_${sessionCreateCount}`;
        return jsonResponse(makeSnapshot({ session_id: sid, session_token: `tok_${sid}` }));
      }
      if (url === "/api/sessions/sess_old") {
        firstRefreshFailed = true;
        return jsonResponse({ detail: "Invalid session token" }, 401);
      }
      if (url.includes("/events")) {
        return jsonResponse({ session_id: "sess", count: 0, events: [] });
      }
      if (url === "/health") {
        return jsonResponse({ status: "ok", outbox_running: true });
      }
      return jsonResponse(makeSnapshot({ session_id: "sess_fresh_2", session_token: "tok_sess_fresh_2" }));
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_old"));

    // Trigger 401 on refreshSnapshotAndEvents -> auto-recovers into sess_fresh_2 once
    await act(async () => {
      await result.current.refreshSnapshotAndEvents();
    });

    await waitFor(() => expect(result.current.sessionId).toBe("sess_fresh_2"));
    expect(firstRefreshFailed).toBe(true);
    expect(sessionCreateCount).toBe(2);
    expect(result.current.errorBanner).toMatch(/expired|invalidated/i);

    // Also verify WS close 4403 does NOT loop infinite reconnects and recovers once to sess_fresh_3
    const freshWs = latestWs("/ws/session/sess_fresh_2");
    expect(freshWs).toBeDefined();
    act(() => {
      freshWs!.simulateClose(4403, "Unauthorized");
    });

    await waitFor(() => expect(result.current.sessionId).toBe("sess_fresh_3"));
    expect(sessionCreateCount).toBe(3);
  });

  it("3. New Session during delayed getSessionSnapshot isolates UI immediately and drops stale Session A data", async () => {
    const delayedSnapA = createDeferred<Response>();
    let createCalls = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        createCalls += 1;
        return jsonResponse(
          makeSnapshot({
            session_id: createCalls === 1 ? "sess_A" : "sess_B",
            session_token: createCalls === 1 ? "tok_A" : "tok_B",
          }),
        );
      }
      if (url === "/api/sessions/sess_A") {
        return delayedSnapA.promise;
      }
      if (url.startsWith("/api/sessions/sess_B/events") || url.startsWith("/api/sessions/sess_A/events")) {
        return jsonResponse({ session_id: "s", count: 0, events: [] });
      }
      if (url === "/api/sessions/sess_B") {
        return jsonResponse(makeSnapshot({ session_id: "sess_B", session_token: "tok_B" }));
      }
      if (url === "/health") {
        return jsonResponse({ status: "ok", outbox_running: true });
      }
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_A"));

    // Start delayed Session A snapshot refresh, then immediately switch to Session B
    let pendingRefresh: Promise<void>;
    act(() => {
      pendingRefresh = result.current.refreshSnapshotAndEvents();
    });

    await act(async () => {
      await result.current.createNewGuestSession();
    });

    await waitFor(() => expect(result.current.sessionId).toBe("sess_B"));

    // Resolve delayed Session A snapshot containing stale Session A messages
    await act(async () => {
      delayedSnapA.resolve(
        jsonResponse(
          makeSnapshot({
            session_id: "sess_A",
            history: [
              {
                message_id: "stale_A_msg",
                role: "assistant",
                content: "Leaked from Session A",
                turn_id: 99,
                was_interrupted: false,
                timestamp: 999,
              },
            ],
          }),
        ),
      );
      await pendingRefresh!;
    });

    expect(result.current.sessionId).toBe("sess_B");
    expect(result.current.snapshot?.session_id).toBe("sess_B");
    expect(result.current.combinedMessages).toHaveLength(0);
  });

  it("4. React StrictMode double-mount triggers only one POST /api/sessions", async () => {
    let postSessionCount = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        postSessionCount += 1;
        return jsonResponse(makeSnapshot({ session_id: "sess_strict", session_token: "tok_strict" }));
      }
      if (url.includes("/events")) {
        return jsonResponse({ session_id: "sess_strict", count: 0, events: [] });
      }
      if (url === "/health") {
        return jsonResponse({ status: "ok", outbox_running: true });
      }
      return jsonResponse({});
    });

    function StrictHarness() {
      const { sessionId, loading } = useSonicSession();
      return <div data-testid="strict-sid">{loading ? "loading" : sessionId}</div>;
    }

    const { getByTestId } = render(
      <StrictMode>
        <StrictHarness />
      </StrictMode>,
    );

    await waitFor(() => expect(getByTestId("strict-sid").textContent).toBe("sess_strict"));
    expect(postSessionCount).toBe(1);
  });

  it("5. Disconnected send blocks phantom turn; repeated identical text reconciles deterministically via client_turn_id", async () => {
    const baseSnap = makeSnapshot({ session_id: "sess_turns", session_token: "tok_turns" });
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") return jsonResponse(baseSnap);
      if (url === "/api/sessions/sess_turns") return jsonResponse(baseSnap);
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_turns", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_turns"));

    const sessWs = latestWs("/ws/session/sess_turns")!;
    // While CONNECTING (not OPEN), sendTurn must fail without appending optimistic message
    let sentBeforeOpen = true;
    act(() => {
      sentBeforeOpen = result.current.sendTurn("Should not become phantom");
    });
    expect(sentBeforeOpen).toBe(false);
    expect(result.current.combinedMessages).toHaveLength(0);
    expect(result.current.errorBanner).toMatch(/not connected/i);

    act(() => {
      sessWs.simulateOpen();
    });

    // Send same text twice
    let ok1 = false;
    let ok2 = false;
    act(() => {
      ok1 = result.current.sendTurn("Research Anthropic.");
      ok2 = result.current.sendTurn("Research Anthropic.");
    });
    expect(ok1).toBe(true);
    expect(ok2).toBe(true);
    expect(result.current.combinedMessages).toHaveLength(2);

    const turnFrames = sessWs.sent
      .map((s) => JSON.parse(s) as { type: string; client_turn_id?: string })
      .filter((f) => f.type === "turn");
    expect(turnFrames).toHaveLength(2);
    const ctId1 = turnFrames[0].client_turn_id!;
    const ctId2 = turnFrames[1].client_turn_id!;
    expect(ctId1).not.toBe(ctId2);

    // Server ACKs only ctId1; then socket drops unexpectedly
    act(() => {
      sessWs.simulateMessage({ type: "turn_ack", client_turn_id: ctId1 });
    });
    expect(result.current.combinedMessages.find((m) => m.client_turn_id === ctId1)?.delivery_state).toBe(
      "acknowledged",
    );

    act(() => {
      sessWs.simulateClose(1006, "network drop");
    });
    expect(result.current.combinedMessages.find((m) => m.client_turn_id === ctId1)?.delivery_state).toBe(
      "acknowledged",
    );
    expect(result.current.combinedMessages.find((m) => m.client_turn_id === ctId2)?.delivery_state).toBe(
      "unconfirmed",
    );

    // Snapshot reconciliation removes ONLY acknowledged ctId1, preserving ctId2 despite identical text
    act(() => {
      const reconnectedWs = latestWs("/ws/session/sess_turns")!;
      reconnectedWs.simulateOpen();
      reconnectedWs.simulateMessage({
        type: "session_snapshot",
        snapshot: makeSnapshot({
          session_id: "sess_turns",
          history: [
            {
              message_id: "real_1",
              role: "user",
              content: "Research Anthropic.",
              turn_id: 1,
              was_interrupted: false,
              timestamp: 200,
            },
          ],
          acknowledged_client_turn_ids: [ctId1],
        }),
      });
    });

    expect(result.current.combinedMessages.some((m) => m.client_turn_id === ctId1)).toBe(false);
    expect(result.current.combinedMessages.some((m) => m.client_turn_id === ctId2)).toBe(true);
  });

  it("6. WS reconnect replays missed events with since_sequence cursor and resets wsConnected/xrayConnected across switch", async () => {
    const requestedSince: number[] = [];
    let eventPollBatch = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_replay", session_token: "tok_replay" }));
      }
      if (url === "/api/sessions/sess_replay") {
        return jsonResponse(makeSnapshot({ session_id: "sess_replay", session_token: "tok_replay" }));
      }
      if (url.includes("/events")) {
        const parsed = new URL(url, "http://localhost");
        const since = Number(parsed.searchParams.get("since_sequence") ?? "0");
        requestedSince.push(since);
        eventPollBatch += 1;
        if (eventPollBatch === 1) {
          return jsonResponse({
            session_id: "sess_replay",
            count: 1,
            events: [
              {
                event_id: "e5",
                sequence: 5,
                event_type: "TURN_COMPLETED",
                turn_id: 1,
                conversation_revision: 0,
                payload: {},
                occurred_at: 100,
              },
            ],
          });
        }
        if (since === 5) {
          return jsonResponse({
            session_id: "sess_replay",
            count: 1,
            events: [
              {
                event_id: "e7",
                sequence: 7,
                event_type: "TASK_SUCCEEDED",
                turn_id: 1,
                conversation_revision: 0,
                payload: {},
                occurred_at: 102,
              },
            ],
          });
        }
        return jsonResponse({ session_id: "sess_replay", count: 0, events: [] });
      }
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_replay"));
    expect(requestedSince).toContain(0);

    const sessWs = latestWs("/ws/session/sess_replay")!;
    const xrayWs = latestWs("/ws/xray/sess_replay")!;
    act(() => {
      sessWs.simulateOpen();
      xrayWs.simulateOpen();
    });

    await waitFor(() => expect(result.current.wsConnected).toBe(true));
    expect(result.current.xrayConnected).toBe(true);
    expect(requestedSince).toContain(5);
    await waitFor(() => expect(result.current.xrayItems.some((i) => i.id === "evt:e7")).toBe(true));

    // Drop X-Ray WS -> xrayConnected becomes false -> backoff reconnects -> replays since_sequence=7
    vi.useFakeTimers();
    act(() => {
      xrayWs.simulateClose(1006, "temporary drop");
    });
    expect(result.current.xrayConnected).toBe(false);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000);
    });
    vi.useRealTimers();

    const reconnectedXray = latestWs("/ws/xray/sess_replay")!;
    expect(reconnectedXray).not.toBe(xrayWs);
    act(() => {
      reconnectedXray.simulateOpen();
    });

    await waitFor(() => expect(result.current.xrayConnected).toBe(true));
    expect(requestedSince).toContain(7);

    // Switching sessions clears wsConnected/xrayConnected synchronously
    await act(async () => {
      await result.current.createNewGuestSession();
    });
    expect(result.current.wsConnected).toBe(false);
    expect(result.current.xrayConnected).toBe(false);
  });

  it("7 & 8. Correlates event_log + outbox rows by payload.event_id, updates attempts in place, and drops missing outbox_id", async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_xray", session_token: "tok_xray" }));
      }
      if (url === "/api/sessions/sess_xray") {
        return jsonResponse(makeSnapshot({ session_id: "sess_xray", session_token: "tok_xray" }));
      }
      if (url.includes("/events")) {
        return jsonResponse({
          session_id: "sess_xray",
          count: 1,
          events: [
            {
              event_id: "evt_100",
              sequence: 10,
              event_type: "TASK_CREATED",
              turn_id: 1,
              conversation_revision: 0,
              task_id: "t_100",
              payload: { tool_name: "web_search" },
              occurred_at: 200,
            },
          ],
        });
      }
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      return jsonResponse({});
    });

    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.xrayItems).toHaveLength(1));

    const xrayWs = latestWs("/ws/xray/sess_xray")!;
    act(() => {
      xrayWs.simulateOpen();
      // Outbox frame carrying payload.event_id === "evt_100" merges cleanly into evt:evt_100
      xrayWs.simulateMessage({
        source: "outbox",
        outbox_id: "ob_100",
        attempts: 1,
        idempotency_key: "ik_100",
        event_type: "TASK_CREATED",
        aggregate_type: "runtime_event",
        payload: { event_id: "evt_100", sequence: 10, task_id: "t_100" },
        created_at: 201,
      });
      // Malformed frame missing outbox_id is dropped safely
      xrayWs.simulateMessage({
        source: "outbox",
        event_type: "BAD_NO_ID",
        payload: {},
      });
    });

    expect(result.current.xrayItems).toHaveLength(1);
    expect(result.current.xrayItems[0].id).toBe("evt:evt_100");
    expect(result.current.xrayItems[0].outbox_delivered).toBe(true);
    expect(result.current.xrayItems[0].attempts).toBe(1);
    expect(warnSpy).toHaveBeenCalled();

    // Retry attempt 2 updates existing item in place instead of appending a second row
    act(() => {
      xrayWs.simulateMessage({
        source: "outbox",
        outbox_id: "ob_100",
        attempts: 2,
        idempotency_key: "ik_100",
        event_type: "TASK_CREATED",
        aggregate_type: "runtime_event",
        payload: { event_id: "evt_100", sequence: 10, task_id: "t_100" },
        created_at: 205,
      });
    });

    expect(result.current.xrayItems).toHaveLength(1);
    expect(result.current.xrayItems[0].attempts).toBe(2);
    warnSpy.mockRestore();
  });

  it("9 & 10. Rapid LiveKit double-click serializes to 1 room, Cancel aborts cleanly, and stale Room A disconnect spares Room B", async () => {
    const delayedLk = createDeferred<Response>();
    let lkTokenCalls = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_lk", session_token: "tok_lk" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_lk", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      if (url === "/api/livekit/token") {
        lkTokenCalls += 1;
        if (lkTokenCalls === 1) return delayedLk.promise;
        return jsonResponse({
          livekit_url: "wss://lk.test",
          room: "room_lk",
          identity: "visitor",
          token: `jwt_${lkTokenCalls}`,
          agent_connected: true,
        });
      }
      if (url.endsWith("/disconnect")) return jsonResponse({ session_id: "sess_lk", disconnected: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_lk"));

    // Rapid double click while connecting -> only 1 token request
    act(() => {
      void result.current.startLiveKitVoice();
      void result.current.startLiveKitVoice();
    });
    expect(lkTokenCalls).toBe(1);
    expect(result.current.voiceCallState).toBe("connecting");

    // Cancel pending connect before token resolves
    await act(async () => {
      await result.current.cancelLiveKitConnect();
      delayedLk.resolve(
        jsonResponse({
          livekit_url: "wss://lk.test",
          room: "room_stale",
          identity: "visitor",
          token: "jwt_stale",
          agent_connected: true,
        }),
      );
    });
    expect(mockRoomInstances).toHaveLength(0);
    expect(result.current.voiceCallState).toBe("disconnected");

    // Connect Room A cleanly
    await act(async () => {
      await result.current.startLiveKitVoice();
    });
    expect(mockRoomInstances).toHaveLength(1);
    const roomA = mockRoomInstances[0];
    expect(result.current.voiceCallState).toBe("connected");

    // Stop Room A, then connect Room B
    await act(async () => {
      await result.current.stopLiveKitVoice();
    });
    await act(async () => {
      await result.current.startLiveKitVoice();
    });
    expect(mockRoomInstances).toHaveLength(2);
    const roomB = mockRoomInstances[1];
    expect(result.current.voiceCallState).toBe("connected");

    // Stale RoomEvent.Disconnected firing on Room A must NOT disconnect Room B
    const disconnectCallsBefore = roomB.disconnect.mock.calls.length;
    await act(async () => {
      roomA.emit(MockRoomEvent.Disconnected);
    });
    expect(roomB.disconnect.mock.calls.length).toBe(disconnectCallsBefore);
    expect(result.current.voiceCallState).toBe("connected");
  });

  it("11 & 12. Repeated audio track subscribe/unsubscribe leaves 0 leaked DOM nodes; stop & unmount release mic/AudioContext/speechSynthesis", async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_audio", session_token: "tok_audio" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_audio", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      if (url === "/api/livekit/token") {
        return jsonResponse({
          livekit_url: "wss://lk.test",
          room: "room_audio",
          identity: "visitor",
          token: "jwt_audio",
          agent_connected: true,
        });
      }
      if (url.endsWith("/disconnect")) return jsonResponse({ session_id: "sess_audio", disconnected: true });
      return jsonResponse({});
    });

    const { result, unmount } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_audio"));

    const makeRemoteTrack = (sid: string) => {
      const el = document.createElement("audio");
      el.pause = vi.fn();
      el.play = vi.fn(async () => undefined);
      return {
        sid,
        kind: MockTrack.Kind.Audio,
        mediaStream: {},
        attach: () => el,
        detach: () => [el],
      };
    };

    const earlyTrack = makeRemoteTrack("TR_EARLY");
    const tr1 = makeRemoteTrack("TR_1");
    const tr2 = makeRemoteTrack("TR_2");

    // Emit TrackSubscribed DURING room.connect() before roomRef.current is committed
    connectHooks.onConnect = (r) => {
      r.emit(MockRoomEvent.TrackSubscribed, earlyTrack);
    };
    await act(async () => {
      await result.current.startLiveKitVoice();
    });
    const room = mockRoomInstances[0];
    expect(room.startAudio).toHaveBeenCalled();
    expect(document.querySelectorAll("audio")).toHaveLength(1);

    act(() => {
      room.emit(MockRoomEvent.TrackSubscribed, tr1);
    });
    expect(document.querySelectorAll("audio")).toHaveLength(2);

    act(() => {
      room.emit(MockRoomEvent.TrackUnsubscribed, earlyTrack);
      room.emit(MockRoomEvent.TrackUnsubscribed, tr1);
    });
    expect(document.querySelectorAll("audio")).toHaveLength(0);

    // Subscribe TR_2, then stopLiveKitVoice -> must clean DOM, stop mic tracks, close AudioContext
    act(() => {
      room.emit(MockRoomEvent.TrackSubscribed, tr2);
    });
    expect(document.querySelectorAll("audio")).toHaveLength(1);

    await act(async () => {
      await result.current.stopLiveKitVoice();
    });

    expect(document.querySelectorAll("audio")).toHaveLength(0);
    expect(room.setMicrophoneEnabled).toHaveBeenCalledWith(false);
    expect(room.micTrackStop).toHaveBeenCalled();
    expect(sourceDisconnectMock).toHaveBeenCalled();
    expect(audioCtxCloseMock).toHaveBeenCalled();
    expect(
      fetchMock.mock.calls.some(([u]) => String(u) === "/api/livekit/sess_audio/disconnect"),
    ).toBe(true);

    unmount();
    expect(speechCancelMock).toHaveBeenCalled();
  });

  it("13. Approval buttons disable when expired, fire onApprovalExpired, and synchronous ref guard blocks double-click POST", async () => {
    const delayedApprovalPost = createDeferred<Response>();
    let approvalPostCount = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_hitl", session_token: "tok_hitl" }));
      }
      if (url === "/api/sessions/sess_hitl") {
        return jsonResponse(makeSnapshot({ session_id: "sess_hitl", session_token: "tok_hitl" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_hitl", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      if (url === "/api/approvals/app_guard") {
        approvalPostCount += 1;
        return delayedApprovalPost.promise;
      }
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_hitl"));

    // Synchronous ref mutex prevents duplicate approval POST before React re-renders
    let firstCall!: Promise<void>;
    let secondCall!: Promise<void>;
    act(() => {
      firstCall = result.current.submitApproval("app_guard", "APPROVE");
      secondCall = result.current.submitApproval("app_guard", "APPROVE");
    });
    expect(approvalPostCount).toBe(1);

    await act(async () => {
      delayedApprovalPost.resolve(
        jsonResponse({ approval_id: "app_guard", task_id: "t1", status: "APPROVED", receipt: {} }),
      );
      await Promise.all([firstCall, secondCall]);
    });

    // Component check: ExecutionRail disables Expired approvals and invokes onApprovalExpired
    const onExpiredSpy = vi.fn();
    const { getByRole, getByText } = render(
      <ExecutionRail
        tasks={[]}
        pendingApprovals={[
          {
            approval_id: "app_old",
            task_id: "t_old",
            conversation_revision: 0,
            action_name: "email_send",
            summary: "Send email to cto@example.com",
            status: "PENDING",
            created_at: 100,
            expires_at: Date.now() / 1000 - 5,
          },
        ]}
        artifacts={[]}
        resolvingApprovals={{}}
        onResolveApproval={vi.fn()}
        onCancelTask={vi.fn()}
        onDownloadArtifact={vi.fn(async () => undefined)}
        onApprovalExpired={onExpiredSpy}
      />,
    );

    const expiredBtn = getByRole("button", { name: /Expired/i }) as HTMLButtonElement;
    expect(expiredBtn.disabled).toBe(true);
    expect(getByText(/APPROVAL EXPIRED/i)).toBeTruthy();
    expect(onExpiredSpy).toHaveBeenCalledTimes(1);

    // Clicking disabled button never triggers approval callback
    fireEvent.click(expiredBtn);
    expect(approvalPostCount).toBe(1);
  });

  it("14. Authenticated Blob artifact download uses X-Session-Token header without URL query token and surfaces 403 errors", async () => {
    let downloadReturn403 = false;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_art", session_token: "tok_art" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_art", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      if (url === "/api/artifacts/art_123") {
        const headers = (init?.headers ?? {}) as Record<string, string>;
        expect(headers["X-Session-Token"]).toBe("tok_art");
        if (downloadReturn403) {
          return jsonResponse({ detail: "Forbidden artifact access" }, 403);
        }
        return new Response(new Blob(["docx-bytes"], { type: "application/octet-stream" }), {
          status: 200,
        });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    });

    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_art"));

    await act(async () => {
      await result.current.downloadArtifact("art_123", "brief.docx");
    });

    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(result.current.errorBanner).toBeNull();

    // Error path: HTTP 403 must surface in errorBanner
    downloadReturn403 = true;
    await act(async () => {
      await result.current.downloadArtifact("art_123", "brief.docx");
    });

    expect(result.current.errorBanner).toMatch(/Forbidden artifact access/);
    clickSpy.mockRestore();
  });

  it("15. Holds connecting state until backend /api/livekit/{id}/status reports voice_ready=true", async () => {
    let statusPollCount = 0;

    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_ready", session_token: "tok_ready" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_ready", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      if (url === "/api/livekit/token") {
        return jsonResponse({
          livekit_url: "wss://lk.test",
          room: "sess_ready",
          identity: "visitor",
          token: "jwt_ready",
          agent_connected: true,
        });
      }
      if (url === "/api/livekit/sess_ready/status") {
        statusPollCount += 1;
        const ready = statusPollCount >= 2;
        return jsonResponse({
          session_id: "sess_ready",
          agent_connected: true,
          outbound_ready: true,
          mic_subscribed: ready,
          pipeline_streaming: ready,
          voice_ready: ready,
        });
      }
      if (url.endsWith("/disconnect")) return jsonResponse({ session_id: "sess_ready", disconnected: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_ready"));

    let callPromise: Promise<void> | undefined;
    act(() => {
      callPromise = result.current.startLiveKitVoice();
    });
    expect(result.current.voiceCallState).toBe("connecting");

    await act(async () => {
      await callPromise;
    });

    expect(statusPollCount).toBe(2);
    expect(result.current.voiceCallState).toBe("connected");
    expect(result.current.voiceStatus).toBe("LISTENING");
  });

  it("16. Renders real-time voice_message, speech_chunk, and voice_turn_outcome over /ws/session without duplicates", async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_vsync", session_token: "tok_vsync" }));
      }
      if (url === "/api/sessions/sess_vsync") {
        return jsonResponse(makeSnapshot({ session_id: "sess_vsync", session_token: "tok_vsync" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_vsync", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_vsync"));

    const sessionWs = MockWebSocket.instances.find((w) => w.url.includes("/ws/session/sess_vsync"))!;
    expect(sessionWs).toBeTruthy();

    act(() => {
      sessionWs.simulateOpen();
      sessionWs.simulateMessage({
        type: "voice_message",
        message: {
          message_id: "msg_u1",
          role: "user",
          content: "Tell me a joke.",
          turn_id: 0,
          was_interrupted: false,
          timestamp: 1000,
        },
      });
    });
    expect(result.current.combinedMessages).toHaveLength(1);
    expect(result.current.combinedMessages[0].content).toBe("Tell me a joke.");

    act(() => {
      sessionWs.simulateMessage({ type: "speech_chunk", turn_id: 0, delta: "Why did " });
      sessionWs.simulateMessage({ type: "speech_chunk", turn_id: 0, delta: "the scarecrow..." });
    });
    expect(result.current.streamingReply).toBe("Why did the scarecrow...");

    act(() => {
      sessionWs.simulateMessage({
        type: "voice_turn_outcome",
        outcome: {
          turn_id: 0,
          spoken_text: "Why did the scarecrow...",
          stale_dropped: false,
          was_interrupted: false,
          has_task: false,
          message: {
            message_id: "msg_a1",
            role: "assistant",
            content: "Why did the scarecrow...",
            turn_id: 0,
            was_interrupted: false,
            timestamp: 1001,
          },
        },
      });
      // Re-delivering same message_id must remain deduplicated
      sessionWs.simulateMessage({
        type: "voice_message",
        message: {
          message_id: "msg_u1",
          role: "user",
          content: "Tell me a joke.",
          turn_id: 0,
          was_interrupted: false,
          timestamp: 1000,
        },
      });
    });

    expect(result.current.streamingReply).toBe("");
    expect(result.current.combinedMessages).toHaveLength(2);
    expect(result.current.combinedMessages.map((m) => m.message_id)).toEqual(["msg_u1", "msg_a1"]);
  });

  it("17. Browser online event immediately reconnects closed WebSockets", async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/sessions" && init?.method === "POST") {
        return jsonResponse(makeSnapshot({ session_id: "sess_online", session_token: "tok_online" }));
      }
      if (url === "/api/sessions/sess_online") {
        return jsonResponse(makeSnapshot({ session_id: "sess_online", session_token: "tok_online" }));
      }
      if (url.includes("/events")) return jsonResponse({ session_id: "sess_online", count: 0, events: [] });
      if (url === "/health") return jsonResponse({ status: "ok", outbox_running: true });
      return jsonResponse({});
    });

    const { result } = renderHook(() => useSonicSession());
    await waitFor(() => expect(result.current.sessionId).toBe("sess_online"));

    const sessionWs1 = MockWebSocket.instances.find((w) => w.url.includes("/ws/session/sess_online"))!;
    const xrayWs1 = MockWebSocket.instances.find((w) => w.url.includes("/ws/xray/sess_online"))!;
    expect(sessionWs1).toBeTruthy();
    expect(xrayWs1).toBeTruthy();

    act(() => {
      sessionWs1.simulateOpen();
      xrayWs1.simulateOpen();
    });

    await waitFor(() => expect(result.current.wsConnected).toBe(true));
    expect(result.current.xrayConnected).toBe(true);

    act(() => {
      xrayWs1.simulateClose(1006, "network drop");
    });
    expect(result.current.xrayConnected).toBe(false);

    const countBeforeOnline = MockWebSocket.instances.filter((w) => w.url.includes("/ws/xray/sess_online")).length;
    act(() => {
      window.dispatchEvent(new Event("online"));
    });

    await waitFor(() =>
      expect(MockWebSocket.instances.filter((w) => w.url.includes("/ws/xray/sess_online")).length).toBeGreaterThan(
        countBeforeOnline,
      ),
    );
    const xrayWs2 = MockWebSocket.instances.filter((w) => w.url.includes("/ws/xray/sess_online")).at(-1)!;
    act(() => {
      xrayWs2.simulateOpen();
    });
    await waitFor(() => expect(result.current.xrayConnected).toBe(true));
  });
});
