import { useState } from "react";
import { ChevronDown, ChevronRight, Pause, Play } from "lucide-react";
import type { ToolReceiptItem, XRayFeedItem } from "../types/runtime";

interface XRayInspectorProps {
  items: XRayFeedItem[];
  rollingSummary: string;
  completedReceipts: ToolReceiptItem[];
  cachedMemories: string[];
}

type CategoryFilter = "ALL" | "VOICE" | "RAG" | "TOOLS" | "ALERTS";

function categorizeEvent(eventType: string): CategoryFilter {
  const upper = eventType.toUpperCase();
  if (upper.includes("RAG")) return "RAG";
  if (
    upper.includes("INTERRUPT") ||
    upper.includes("STALE") ||
    upper.includes("FAILED") ||
    upper.includes("REJECTED") ||
    upper.includes("UNKNOWN") ||
    upper.includes("DENIED") ||
    upper.includes("RESET")
  ) {
    return "ALERTS";
  }
  if (upper.includes("TURN") || upper.includes("MESSAGE") || upper.includes("SUMMARIZED")) return "VOICE";
  return "TOOLS";
}

function eventAccent(eventType: string): string {
  const upper = eventType.toUpperCase();
  if (upper.includes("APPROVAL_REQUESTED") || upper.includes("WAITING_APPROVAL") || upper.includes("UNKNOWN")) {
    return "text-amber-300 border-amber-400/35";
  }
  if (
    upper.includes("SUCCEEDED") ||
    upper.includes("RAG") ||
    upper.includes("CLAIMED") ||
    upper.includes("ARTIFACT")
  ) {
    return "text-emerald-300 border-white/10";
  }
  if (
    upper.includes("INTERRUPT") ||
    upper.includes("STALE") ||
    upper.includes("FAILED") ||
    upper.includes("REJECTED") ||
    upper.includes("RESET") ||
    upper.includes("CANCELLED") ||
    upper.includes("SUPERSEDED")
  ) {
    return "text-rose-300 border-rose-500/30";
  }
  return "text-sky-300 border-white/10";
}

export function XRayInspector({
  items,
  rollingSummary,
  completedReceipts,
  cachedMemories,
}: XRayInspectorProps) {
  const [activeTab, setActiveTab] = useState<"events" | "memory">("events");
  const [filter, setFilter] = useState<CategoryFilter>("ALL");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [frozenItems, setFrozenItems] = useState<XRayFeedItem[] | null>(null);
  const paused = frozenItems !== null;

  const visibleItems = (frozenItems ?? items).filter((item) => {
    if (filter === "ALL") return true;
    return categorizeEvent(item.event_type) === filter;
  });

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <section className="bg-[#11151E] border border-white/10 rounded-xl flex flex-col min-h-0 overflow-hidden h-full">
      {/* Header Tabs */}
      <div className="px-3.5 py-2.5 border-b border-white/10 flex items-center justify-between gap-2 shrink-0">
        <div className="flex gap-1 bg-[#0B0E15] p-0.5 rounded-lg border border-white/10">
          <button
            type="button"
            onClick={() => setActiveTab("events")}
            className={`text-xs font-medium px-2.5 py-1 rounded-md transition cursor-pointer ${
              activeTab === "events" ? "bg-[#19202E] text-slate-100" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Outbox Telemetry ({items.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("memory")}
            className={`text-xs font-medium px-2.5 py-1 rounded-md transition cursor-pointer ${
              activeTab === "memory" ? "bg-[#19202E] text-slate-100" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Runtime Memory
          </button>
        </div>

        {activeTab === "events" && (
          <button
            type="button"
            onClick={() => setFrozenItems((cur) => (cur === null ? items : null))}
            title={paused ? "Resume live feed" : "Freeze live telemetry stream"}
            className="inline-flex items-center gap-1 font-mono text-xs px-2 py-1 rounded border border-white/10 text-slate-400 hover:text-slate-200 cursor-pointer"
          >
            {paused ? <Play className="w-3 h-3 text-emerald-400" /> : <Pause className="w-3 h-3" />}
            {paused ? "Paused" : "Live"}
          </button>
        )}
      </div>

      {activeTab === "events" ? (
        <div className="flex-1 flex flex-col min-h-0">
          {/* Category Filter Chips */}
          <div className="px-3.5 py-2 border-b border-white/10 flex flex-wrap gap-1.5 shrink-0">
            {(
              [
                ["ALL", "All"],
                ["VOICE", "Voice & Turns"],
                ["RAG", "RAG"],
                ["TOOLS", "Tools & Approvals"],
                ["ALERTS", "Interrupts / Alerts"],
              ] as [CategoryFilter, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setFilter(key)}
                className={`text-xs px-2 py-0.5 rounded border transition cursor-pointer ${
                  filter === key
                    ? "bg-sky-500/15 border-sky-400/35 text-sky-300"
                    : "bg-transparent border-white/10 text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Scrollable Telemetry List */}
          <div className="flex-1 overflow-y-auto p-3 space-y-2 font-mono text-xs min-h-0">
            {visibleItems.length === 0 ? (
              <div className="p-4 rounded-xl border border-dashed border-white/10 text-slate-500 text-center font-sans">
                Waiting for session &amp; TransactionalOutbox events...
              </div>
            ) : (
              visibleItems.map((item) => {
                const isOpen = Boolean(expandedIds[item.id]);
                const tone = eventAccent(item.event_type);
                const seqLabel =
                  item.sequence !== undefined ? `#${String(item.sequence).padStart(3, "0")}` : item.source;

                return (
                  <div
                    key={item.id}
                    onClick={() => toggleExpand(item.id)}
                    className={`p-2.5 rounded-lg bg-[#0D1119] border cursor-pointer hover:bg-[#131925] transition ${tone}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {isOpen ? (
                          <ChevronDown className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 shrink-0 text-slate-500" />
                        )}
                        <span className="truncate font-semibold">
                          {seqLabel} {item.event_type}
                        </span>
                      </div>
                      <span className="text-slate-500 shrink-0">
                        {item.outbox_delivered && item.source === "event_log"
                          ? `evt+outbox·a${item.attempts ?? 1}`
                          : item.source === "outbox"
                            ? `outbox·a${item.attempts ?? 1}`
                            : item.conversation_revision !== undefined
                              ? `rev ${item.conversation_revision}`
                              : ""}
                      </span>
                    </div>

                    {isOpen && (
                      <div className="mt-2 pt-2 border-t border-white/10 space-y-1 text-slate-300">
                        {item.idempotency_key && (
                          <div className="text-xs text-slate-400 truncate">
                            key: {item.idempotency_key}
                          </div>
                        )}
                        <pre className="text-xs text-slate-300 overflow-x-auto whitespace-pre-wrap break-all">
                          {JSON.stringify(item.payload, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      ) : (
        /* Runtime Memory & Receipts */
        <div className="flex-1 overflow-y-auto p-3.5 space-y-4 min-h-0">
          <div className="space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Rolling Context Summary
            </div>
            <div className="text-xs leading-relaxed p-3 rounded-lg bg-[#0D1119] border border-white/10 text-slate-200 whitespace-pre-wrap">
              {rollingSummary || "Summary triggers automatically after enough conversation turns accumulate."}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Completed Tool Receipts ({completedReceipts.length})
            </div>
            {completedReceipts.length === 0 ? (
              <div className="text-xs text-slate-500 p-3 rounded-lg border border-dashed border-white/10">
                No tool execution receipts recorded yet.
              </div>
            ) : (
              completedReceipts.map((rcpt, idx) => (
                <div
                  key={`${rcpt.tool_call_id}_${idx}`}
                  className="p-2.5 rounded-lg bg-[#0D1119] border border-white/10 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className={rcpt.success ? "text-emerald-300" : "text-rose-300"}>
                      {rcpt.tool_name}
                    </span>
                    <span className="text-slate-500">{rcpt.success ? "SUCCESS" : "FAILED"}</span>
                  </div>
                  <div className="text-slate-300 break-words">{rcpt.summary}</div>
                </div>
              ))
            )}
          </div>

          {cachedMemories.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                User Memories
              </div>
              <ul className="space-y-1 text-xs text-slate-300 list-disc pl-4">
                {cachedMemories.map((mem, idx) => (
                  <li key={idx}>{mem}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
