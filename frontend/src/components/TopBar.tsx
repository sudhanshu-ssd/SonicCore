import { useState } from "react";
import { Activity, Check, Copy, Hand, Plus, RotateCcw, ChevronDown } from "lucide-react";

interface TopBarProps {
  sessionId: string;
  revision: number;
  generationId: number;
  wsConnected: boolean;
  xrayConnected: boolean;
  outboxRunning: boolean;
  onInterrupt: () => void;
  onReset: (clearContext: boolean) => void;
  onNewSession: () => void;
}

export function TopBar({
  sessionId,
  revision,
  generationId,
  wsConnected,
  xrayConnected,
  outboxRunning,
  onInterrupt,
  onReset,
  onNewSession,
}: TopBarProps) {
  const [copied, setCopied] = useState(false);
  const [resetMenuOpen, setResetMenuOpen] = useState(false);

  const handleCopy = async () => {
    if (!sessionId) return;
    try {
      await navigator.clipboard.writeText(sessionId);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <header className="bg-[#11151E] border border-white/10 rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
      {/* Brand + Live Identity */}
      <div className="flex flex-wrap items-center gap-3 min-w-0">
        <div className="flex items-center gap-2 font-semibold text-sm tracking-tight text-slate-100">
          <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 border border-sky-400/30">
            <Activity className="w-4 h-4" />
          </span>
          <span>SonicCore</span>
          <span className="text-xs font-normal text-slate-400 hidden sm:inline">Mission Control</span>
        </div>

        <button
          type="button"
          onClick={handleCopy}
          title="Copy session ID"
          className="inline-flex items-center gap-1.5 font-mono text-xs px-2.5 py-1 rounded-md bg-[#0B0E15] border border-white/10 text-slate-300 hover:border-sky-400/40 transition cursor-pointer"
        >
          <span>{sessionId || "initializing..."}</span>
          {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3 text-slate-500" />}
        </button>

        <div className="flex items-center gap-2 text-xs font-mono">
          <span
            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border ${
              wsConnected && xrayConnected
                ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                : "bg-amber-500/10 border-amber-500/30 text-amber-300"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                wsConnected && xrayConnected ? "bg-emerald-400 animate-pulse" : "bg-amber-400"
              }`}
            />
            {wsConnected && xrayConnected
              ? "WS + X-Ray Live"
              : wsConnected
                ? "X-Ray Connecting..."
                : xrayConnected
                  ? "WS Connecting..."
                  : "Connecting..."}
          </span>
          {outboxRunning && (
            <span className="hidden md:inline-flex items-center px-2 py-0.5 rounded-md bg-white/5 border border-white/10 text-slate-400">
              Outbox On
            </span>
          )}
        </div>
      </div>

      {/* Telemetry Counters + Runtime Controls */}
      <div className="flex flex-wrap items-center gap-2 relative">
        <span
          title="Task-scope revision (increments only on full reset)"
          className="font-mono text-xs px-2.5 py-1 rounded-md bg-[#0B0E15] border border-white/10 text-slate-200"
        >
          Rev #{revision}
        </span>
        <span
          title="Audio output generation (increments on interrupt/barge-in without killing tasks)"
          className="font-mono text-xs px-2.5 py-1 rounded-md bg-sky-500/15 border border-sky-400/30 text-sky-300"
        >
          Gen #{generationId}
        </span>

        <button
          type="button"
          onClick={onInterrupt}
          className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-rose-500/40 text-rose-300 hover:bg-rose-500/15 transition cursor-pointer"
        >
          <Hand className="w-3.5 h-3.5" />
          Interrupt Speech
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setResetMenuOpen((o) => !o)}
            className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg border border-white/15 text-slate-200 hover:bg-white/5 transition cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Tasks
            <ChevronDown className="w-3 h-3 text-slate-400" />
          </button>

          {resetMenuOpen && (
            <div className="absolute right-0 mt-1.5 w-64 rounded-xl bg-[#141925] border border-white/15 shadow-2xl p-1.5 z-40 space-y-1">
              <button
                type="button"
                onClick={() => {
                  setResetMenuOpen(false);
                  onReset(false);
                }}
                className="w-full text-left px-3 py-2 rounded-lg hover:bg-white/5 transition cursor-pointer"
              >
                <div className="text-xs font-medium text-slate-100">Reset Task Scope (Rev +1)</div>
                <div className="text-xs text-slate-400">Supersedes all tasks; keeps chat context</div>
              </button>
              <button
                type="button"
                onClick={() => {
                  setResetMenuOpen(false);
                  onReset(true);
                }}
                className="w-full text-left px-3 py-2 rounded-lg hover:bg-rose-500/10 transition cursor-pointer"
              >
                <div className="text-xs font-medium text-rose-300">Clear Context &amp; Tasks</div>
                <div className="text-xs text-slate-400">Supersedes tasks &amp; rotates prompt context</div>
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onNewSession}
          className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg bg-sky-500 text-slate-950 hover:bg-sky-400 transition cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
          New Session
        </button>
      </div>
    </header>
  );
}
