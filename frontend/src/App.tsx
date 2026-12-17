import { useState } from "react";
import { AlertCircle, X } from "lucide-react";
import { ExecutionRail } from "./components/ExecutionRail";
import { TopBar } from "./components/TopBar";
import { VoiceStage } from "./components/VoiceStage";
import { XRayInspector } from "./components/XRayInspector";
import { useSonicSession } from "./hooks/useSonicSession";

type MobilePane = "voice" | "tasks" | "xray";

export function App() {
  const [mobilePane, setMobilePane] = useState<MobilePane>("voice");
  const {
    sessionId,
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
    dismissError,
    resolvingApprovals,
    voiceCallState,
    micMuted,
    audioLevel,
    speechReadback,
    setSpeechReadback,
    sendTurn,
    triggerInterrupt,
    triggerReset,
    createNewGuestSession,
    submitApproval,
    cancelActiveTask,
    uploadDoc,
    downloadArtifact,
    startLiveKitVoice,
    cancelLiveKitConnect,
    stopLiveKitVoice,
    toggleMicMute,
    refreshSnapshotAndEvents,
  } = useSonicSession();

  const pendingApprovals = snapshot?.pending_approvals ?? [];
  const tasks = snapshot?.active_tasks ?? [];
  const artifacts = snapshot?.artifacts ?? [];

  return (
    <div className="min-h-screen lg:h-screen bg-[#090B10] text-slate-100 flex flex-col max-w-[1680px] mx-auto px-3 sm:px-5 py-3 gap-3 lg:overflow-hidden">
      <TopBar
        sessionId={sessionId}
        revision={snapshot?.conversation_revision ?? 0}
        generationId={generationId}
        wsConnected={wsConnected}
        xrayConnected={xrayConnected}
        outboxRunning={outboxRunning}
        onInterrupt={triggerInterrupt}
        onReset={triggerReset}
        onNewSession={createNewGuestSession}
      />

      {errorBanner && (
        <div className="bg-rose-500/10 border border-rose-500/35 text-rose-200 px-3.5 py-2 rounded-xl flex items-center justify-between gap-3 text-xs shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
            <span className="truncate">{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={dismissError}
            className="text-rose-300 hover:text-white cursor-pointer shrink-0"
            aria-label="Dismiss alert"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Narrow Screen Pane Switcher */}
      <nav className="flex lg:hidden gap-1.5 bg-[#11151E] border border-white/10 rounded-xl p-1 shrink-0">
        <button
          type="button"
          onClick={() => setMobilePane("voice")}
          className={`flex-1 text-xs font-medium px-3 py-1.5 rounded-lg transition cursor-pointer ${
            mobilePane === "voice" ? "bg-sky-500 text-slate-950 font-semibold" : "text-slate-400"
          }`}
        >
          Voice &amp; Chat
        </button>
        <button
          type="button"
          onClick={() => setMobilePane("tasks")}
          className={`flex-1 inline-flex items-center justify-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg transition cursor-pointer ${
            mobilePane === "tasks" ? "bg-sky-500 text-slate-950 font-semibold" : "text-slate-400"
          }`}
        >
          <span>Tasks &amp; HITL</span>
          {pendingApprovals.length > 0 && (
            <span className="px-1.5 py-0.2 rounded-full bg-amber-400 text-slate-950 font-mono text-xs font-bold">
              {pendingApprovals.length}
            </span>
          )}
        </button>
        <button
          type="button"
          onClick={() => setMobilePane("xray")}
          className={`flex-1 text-xs font-medium px-3 py-1.5 rounded-lg transition cursor-pointer ${
            mobilePane === "xray" ? "bg-sky-500 text-slate-950 font-semibold" : "text-slate-400"
          }`}
        >
          X-Ray Outbox
        </button>
      </nav>

      {loading && !snapshot ? (
        <div className="flex-1 flex items-center justify-center bg-[#11151E] border border-white/10 rounded-xl text-xs font-mono text-slate-400">
          Initializing SonicCore guest session &amp; telemetry channels...
        </div>
      ) : (
        <main className="grid grid-cols-1 lg:grid-cols-12 gap-3 flex-1 min-h-0">
          <div className={`${mobilePane === "voice" ? "flex" : "hidden"} lg:flex lg:col-span-4 min-h-0 flex-col`}>
            <VoiceStage
              voiceStatus={voiceStatus}
              voiceCallState={voiceCallState}
              micMuted={micMuted}
              audioLevel={audioLevel}
              speechReadback={speechReadback}
              onToggleSpeechReadback={() => setSpeechReadback((v) => !v)}
              onStartVoice={startLiveKitVoice}
              onCancelConnect={cancelLiveKitConnect}
              onStopVoice={stopLiveKitVoice}
              onToggleMute={toggleMicMute}
              onInterrupt={triggerInterrupt}
              uploadedDocs={uploadedDocs}
              uploadingDoc={uploadingDoc}
              onUploadFile={uploadDoc}
              messages={combinedMessages}
              streamingReply={streamingReply}
              turnRagMap={turnRagMap}
              onSendTurn={sendTurn}
            />
          </div>

          <div className={`${mobilePane === "tasks" ? "flex" : "hidden"} lg:flex lg:col-span-4 min-h-0 flex-col`}>
            <ExecutionRail
              tasks={tasks}
              pendingApprovals={pendingApprovals}
              artifacts={artifacts}
              resolvingApprovals={resolvingApprovals}
              onResolveApproval={submitApproval}
              onCancelTask={cancelActiveTask}
              onDownloadArtifact={downloadArtifact}
              onApprovalExpired={() => void refreshSnapshotAndEvents()}
            />
          </div>

          <div className={`${mobilePane === "xray" ? "flex" : "hidden"} lg:flex lg:col-span-4 min-h-0 flex-col`}>
            <XRayInspector
              items={xrayItems}
              rollingSummary={snapshot?.rolling_summary ?? ""}
              completedReceipts={snapshot?.completed_receipts ?? []}
              cachedMemories={snapshot?.cached_memories ?? []}
            />
          </div>
        </main>
      )}
    </div>
  );
}

export default App;
