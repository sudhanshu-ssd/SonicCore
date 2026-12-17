import { useEffect, useRef, useState } from "react";
import {
  FileText,
  Hand,
  Mic,
  MicOff,
  PhoneOff,
  Send,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";
import type {
  ChatMessage,
  IndexedDocItem,
  TurnOutcomePayload,
  VoicePipelineStatus,
} from "../types/runtime";

interface VoiceStageProps {
  voiceStatus: VoicePipelineStatus;
  voiceCallState: "disconnected" | "connecting" | "connected" | "unavailable";
  micMuted: boolean;
  audioLevel: number;
  speechReadback: boolean;
  onToggleSpeechReadback: () => void;
  onStartVoice: () => void;
  onCancelConnect: () => void;
  onStopVoice: () => void;
  onToggleMute: () => void;
  onInterrupt: () => void;
  uploadedDocs: IndexedDocItem[];
  uploadingDoc: boolean;
  onUploadFile: (file: File) => void;
  messages: ChatMessage[];
  streamingReply: string;
  turnRagMap: Record<number, TurnOutcomePayload["rag"]>;
  onSendTurn: (transcript: string) => boolean;
}

const PRESET_PROMPTS = [
  "Summarize the key points from my uploaded brief",
  "Research Stripe, build a Word report, and email cto@stripe-demo.io",
  "Actually forget Stripe, research Anthropic and make a docx report instead",
];

const BAR_WEIGHTS = [0.35, 0.55, 0.8, 0.5, 0.95, 0.7, 1.0, 0.65, 0.9, 0.6, 0.85, 0.45, 0.7, 0.4];

function statusStyle(status: VoicePipelineStatus): string {
  switch (status) {
    case "SPEAKING":
    case "STREAMING":
      return "bg-sky-500/15 border-sky-400/35 text-sky-300";
    case "LISTENING":
      return "bg-emerald-500/15 border-emerald-400/35 text-emerald-300";
    case "INTERRUPTED":
      return "bg-rose-500/15 border-rose-400/35 text-rose-300";
    default:
      return "bg-white/5 border-white/10 text-slate-400";
  }
}

export function VoiceStage({
  voiceStatus,
  voiceCallState,
  micMuted,
  audioLevel,
  speechReadback,
  onToggleSpeechReadback,
  onStartVoice,
  onCancelConnect,
  onStopVoice,
  onToggleMute,
  onInterrupt,
  uploadedDocs,
  uploadingDoc,
  onUploadFile,
  messages,
  streamingReply,
  turnRagMap,
  onSendTurn,
}: VoiceStageProps) {
  const [inputText, setInputText] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [tick, setTick] = useState(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingReply]);

  useEffect(() => {
    if (voiceStatus !== "STREAMING" && voiceStatus !== "SPEAKING" && voiceCallState !== "connected") {
      return;
    }
    const id = window.setInterval(() => setTick((t) => t + 1), 120);
    return () => window.clearInterval(id);
  }, [voiceStatus, voiceCallState]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    const ok = onSendTurn(inputText);
    if (ok) {
      setInputText("");
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  const isWaveActive =
    voiceStatus === "STREAMING" || voiceStatus === "SPEAKING" || (voiceCallState === "connected" && !micMuted);

  return (
    <section className="bg-[#11151E] border border-white/10 rounded-xl flex flex-col min-h-0 overflow-hidden h-full">
      {/* Header */}
      <div className="px-4 py-3 border-b border-white/10 flex items-center justify-between gap-2 shrink-0">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Voice &amp; Talker</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleSpeechReadback}
            title="Speak text responses aloud via browser TTS when SonicCore Voice is off"
            className={`inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded border transition cursor-pointer ${
              speechReadback
                ? "bg-sky-500/15 border-sky-400/35 text-sky-300"
                : "bg-white/5 border-white/10 text-slate-400 hover:text-slate-200"
            }`}
          >
            {speechReadback ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
            Readback
          </button>
          <span className={`font-mono text-xs px-2 py-0.5 rounded border ${statusStyle(voiceStatus)}`}>
            {voiceStatus}
          </span>
        </div>
      </div>

      {/* Acoustic Equalizer + Voice Call Controls */}
      <div className="p-3.5 border-b border-white/10 bg-[#0D1119] space-y-2.5 shrink-0">
        <div className="flex items-center justify-center gap-1.5 h-12 px-4 rounded-xl bg-[#090B10] border border-white/10">
          {BAR_WEIGHTS.map((weight, idx) => {
            const dynamic = isWaveActive
              ? Math.max(
                  0.18,
                  Math.min(
                    1,
                    (voiceCallState === "connected" && audioLevel > 0.03 ? audioLevel * 1.35 : 0.45) *
                      weight *
                      (0.65 + 0.35 * Math.sin(tick * 0.8 + idx * 0.9)),
                  ),
                )
              : 0.14;
            return (
              <div
                key={idx}
                className={`w-1.5 rounded-full transition-all duration-100 ${
                  voiceStatus === "INTERRUPTED"
                    ? "bg-rose-400/60"
                    : isWaveActive
                      ? "bg-sky-400"
                      : "bg-slate-600/50"
                }`}
                style={{ height: `${Math.round(dynamic * 100)}%` }}
              />
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          {voiceCallState === "connected" ? (
            <>
              <button
                type="button"
                onClick={onToggleMute}
                className={`flex-1 inline-flex items-center justify-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg border transition cursor-pointer ${
                  micMuted
                    ? "bg-amber-500/15 border-amber-400/35 text-amber-300"
                    : "bg-emerald-500/15 border-emerald-400/35 text-emerald-300"
                }`}
              >
                {micMuted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                {micMuted ? "Mic Muted" : "SonicCore Mic Live"}
              </button>
              <button
                type="button"
                onClick={onStopVoice}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg border border-white/15 text-slate-300 hover:bg-white/5 transition cursor-pointer"
              >
                <PhoneOff className="w-3.5 h-3.5" />
                End
              </button>
            </>
          ) : voiceCallState === "connecting" ? (
            <>
              <button
                type="button"
                disabled
                className="flex-1 inline-flex items-center justify-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-400/30 opacity-75"
              >
                <Mic className="w-3.5 h-3.5 animate-pulse" />
                Warming SonicCore Voice...
              </button>
              <button
                type="button"
                onClick={onCancelConnect}
                className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg border border-white/15 text-slate-300 hover:bg-white/5 transition cursor-pointer"
              >
                Cancel
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={onStartVoice}
              className="flex-1 inline-flex items-center justify-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-400/30 hover:bg-sky-500/25 transition cursor-pointer"
            >
              <Mic className="w-3.5 h-3.5" />
              {voiceCallState === "unavailable" ? "Retry SonicCore Voice" : "Start SonicCore Voice"}
            </button>
          )}

          <button
            type="button"
            onClick={onInterrupt}
            className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/30 hover:bg-rose-500/25 transition cursor-pointer"
          >
            <Hand className="w-3.5 h-3.5" />
            Barge-In
          </button>
        </div>
      </div>

      {/* Inline RAG Document Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        className={`px-3.5 py-2.5 border-b border-white/10 flex flex-wrap items-center justify-between gap-2 transition shrink-0 ${
          dragOver ? "bg-sky-500/10" : "bg-[#0E121B]"
        }`}
      >
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <span className="text-xs text-slate-400">Context Docs:</span>
          {uploadedDocs.length === 0 ? (
            <span className="text-xs text-slate-500">Drop .pdf / .docx / .md / .txt here</span>
          ) : (
            uploadedDocs.map((doc) => (
              <span
                key={doc.doc_id}
                className="inline-flex items-center gap-1 font-mono text-xs px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 max-w-[200px] truncate"
                title={`${doc.title} (${doc.chunk_count} chunks)`}
              >
                <FileText className="w-3 h-3 shrink-0" />
                <span className="truncate">{doc.title}</span>
                <span className="text-emerald-400/80">·{doc.chunk_count}</span>
              </span>
            ))
          )}
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".txt,.md,.markdown,.csv,.json,.log,.docx,.pdf"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          disabled={uploadingDoc}
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-md border border-white/15 text-slate-200 hover:bg-white/5 disabled:opacity-50 transition cursor-pointer shrink-0"
        >
          <Upload className="w-3 h-3" />
          {uploadingDoc ? "Indexing..." : "Upload Doc"}
        </button>
      </div>

      {/* Conversation Transcript */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3 min-h-0">
        {messages.length === 0 && !streamingReply && (
          <div className="text-center py-8 px-4 space-y-1.5">
            <div className="text-sm font-medium text-slate-300">Ready for voice or text turn</div>
            <div className="text-xs text-slate-500">
              Upload a company doc above or trigger a research + email workflow below.
            </div>
          </div>
        )}

        {messages.map((msg) => {
          const isUser = msg.role === "user";
          const rag = !isUser ? (msg.rag_meta ?? turnRagMap[msg.turn_id]) : null;
          return (
            <div key={msg.message_id} className="space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                <div className="flex items-center gap-2">
                  <span className={`font-semibold ${isUser ? "text-slate-200" : "text-sky-400"}`}>
                    {isUser ? "Visitor" : "SonicCore Talker"}
                  </span>
                  {msg.delivery_state === "sending" && (
                    <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-white/5 border border-white/10 text-slate-400">
                      sending...
                    </span>
                  )}
                  {msg.delivery_state === "acknowledged" && (
                    <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-400/30 text-sky-300">
                      acked
                    </span>
                  )}
                  {msg.delivery_state === "unconfirmed" && (
                    <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-400/30 text-amber-300">
                      unconfirmed (reconnecting)
                    </span>
                  )}
                  {msg.was_interrupted && (
                    <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-rose-500/15 border border-rose-500/30 text-rose-300">
                      INTERRUPTED
                    </span>
                  )}
                  {rag && (
                    <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300">
                      RAG · {Math.round(rag.latency_ms)}ms · {rag.hits} hits
                    </span>
                  )}
                </div>
                <span className="font-mono text-slate-500">turn #{msg.turn_id}</span>
              </div>

              <div
                className={`text-xs leading-relaxed p-3 rounded-lg border whitespace-pre-wrap break-words ${
                  isUser
                    ? "bg-[#0D1119] border-white/10 text-slate-200"
                    : "bg-sky-500/10 border-sky-400/25 text-slate-100"
                }`}
              >
                {msg.content}
              </div>
            </div>
          );
        })}

        {streamingReply && (
          <div className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-sky-400">SonicCore Talker</span>
              <span className="font-mono text-xs text-sky-300 animate-pulse">streaming...</span>
            </div>
            <div className="text-xs leading-relaxed p-3 rounded-lg bg-sky-500/10 border border-sky-400/35 text-slate-100 whitespace-pre-wrap">
              {streamingReply}
              <span className="inline-block w-1.5 h-3.5 ml-1 align-middle bg-sky-400 animate-pulse" />
            </div>
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      {/* Presets + Input Box */}
      <div className="p-3 border-t border-white/10 bg-[#0D1119] space-y-2 shrink-0">
        <div className="flex flex-wrap gap-1.5">
          {PRESET_PROMPTS.map((preset, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => setInputText(preset)}
              className="text-xs px-2.5 py-1 rounded-md bg-[#11151E] border border-white/10 text-slate-400 hover:text-slate-200 hover:border-white/20 transition cursor-pointer truncate max-w-full"
            >
              {preset}
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} className="flex gap-2">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Send a conversational turn or barge-in..."
            className="flex-1 min-w-0 text-xs px-3 py-2 rounded-lg bg-[#090B10] border border-white/15 text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-400"
          />
          <button
            type="submit"
            disabled={!inputText.trim()}
            className="inline-flex items-center gap-1.5 text-xs font-semibold px-3.5 py-2 rounded-lg bg-sky-500 text-slate-950 hover:bg-sky-400 disabled:opacity-40 transition cursor-pointer"
          >
            <Send className="w-3.5 h-3.5" />
            Send
          </button>
        </form>
      </div>
    </section>
  );
}
