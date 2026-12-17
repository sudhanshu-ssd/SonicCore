import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  FileSpreadsheet,
  FileText,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import type { ArtifactItem, PendingApprovalItem, TaskItem, TaskStatus } from "../types/runtime";

interface ExecutionRailProps {
  tasks: TaskItem[];
  pendingApprovals: PendingApprovalItem[];
  artifacts: ArtifactItem[];
  resolvingApprovals: Record<string, boolean>;
  onResolveApproval: (approvalId: string, decision: "APPROVE" | "DENY") => void;
  onCancelTask: (taskId: string) => void;
  onDownloadArtifact: (artifactId: string, filename: string) => Promise<void>;
  onApprovalExpired: () => void;
}

const ACTIVE_STATUSES = new Set<TaskStatus>(["CREATED", "QUEUED", "RUNNING", "WAITING_APPROVAL"]);

function taskStatusBadge(status: TaskStatus): string {
  switch (status) {
    case "SUCCEEDED":
      return "bg-emerald-500/15 border-emerald-500/35 text-emerald-300";
    case "WAITING_APPROVAL":
      return "bg-amber-500/15 border-amber-400/40 text-amber-300";
    case "OUTCOME_UNKNOWN":
      return "bg-amber-500/15 border-amber-500/40 text-amber-200";
    case "RUNNING":
    case "CREATED":
    case "QUEUED":
      return "bg-sky-500/15 border-sky-400/35 text-sky-300";
    case "SUPERSEDED":
    case "CANCELLED":
    case "FAILED":
      return "bg-rose-500/15 border-rose-500/35 text-rose-300";
    default:
      return "bg-white/5 border-white/10 text-slate-300";
  }
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ExecutionRail({
  tasks,
  pendingApprovals,
  artifacts,
  resolvingApprovals,
  onResolveApproval,
  onCancelTask,
  onDownloadArtifact,
  onApprovalExpired,
}: ExecutionRailProps) {
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [downloadingIds, setDownloadingIds] = useState<Record<string, boolean>>({});
  const notifiedExpiredRef = useRef<Set<string>>(new Set());

  const hasLiveTimers =
    pendingApprovals.length > 0 || tasks.some((t) => t.status === "RUNNING" || t.status === "QUEUED");

  useEffect(() => {
    if (!hasLiveTimers) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [hasLiveTimers]);

  useEffect(() => {
    let shouldRefresh = false;
    for (const app of pendingApprovals) {
      if (app.expires_at > 0 && nowSec >= app.expires_at && !notifiedExpiredRef.current.has(app.approval_id)) {
        notifiedExpiredRef.current.add(app.approval_id);
        shouldRefresh = true;
      }
    }
    if (shouldRefresh) {
      onApprovalExpired();
    }
  }, [pendingApprovals, nowSec, onApprovalExpired]);

  const handleDownload = async (artifactId: string, filename: string) => {
    setDownloadingIds((prev) => ({ ...prev, [artifactId]: true }));
    try {
      await onDownloadArtifact(artifactId, filename);
    } finally {
      setDownloadingIds((prev) => {
        const next = { ...prev };
        delete next[artifactId];
        return next;
      });
    }
  };

  const sortedTasks = [...tasks].sort((a, b) => b.created_at - a.created_at);

  return (
    <section className="bg-[#11151E] border border-white/10 rounded-xl flex flex-col min-h-0 overflow-hidden h-full">
      <div className="px-4 py-3 border-b border-white/10 flex items-center justify-between shrink-0">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Execution &amp; HITL Gate
        </span>
        <span className="font-mono text-xs text-slate-400">
          {tasks.length} {tasks.length === 1 ? "Task" : "Tasks"}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto p-3.5 space-y-4 min-h-0">
        {/* Pinned HITL Approvals */}
        {pendingApprovals.map((app) => {
          const busy = Boolean(resolvingApprovals[app.approval_id]);
          const ttlRemaining = app.expires_at > 0 ? Math.max(0, Math.round(app.expires_at - nowSec)) : null;
          const isExpired = ttlRemaining !== null && ttlRemaining <= 0;

          return (
            <div
              key={app.approval_id}
              className={`rounded-xl p-3.5 space-y-2.5 shadow-lg ${
                isExpired
                  ? "bg-rose-500/10 border border-rose-500/40"
                  : "bg-amber-500/10 border border-amber-400/50 shadow-amber-950/20"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 font-mono text-xs font-semibold ${
                    isExpired ? "text-rose-300" : "text-amber-300"
                  }`}
                >
                  <ShieldAlert className="w-3.5 h-3.5" />
                  {isExpired ? "APPROVAL EXPIRED" : "APPROVAL REQUIRED"} · {app.action_name}
                </span>
                <span className="font-mono text-xs text-slate-300">
                  {app.approval_id} · Rev #{app.conversation_revision}
                  {ttlRemaining !== null ? (isExpired ? " · expired" : ` · ${ttlRemaining}s`) : ""}
                </span>
              </div>

              <div className="text-xs text-slate-100 leading-relaxed p-2.5 rounded-lg bg-[#090B10]/80 border border-white/10">
                {app.summary}
              </div>

              <div className="flex gap-2 pt-0.5">
                <button
                  type="button"
                  disabled={busy || isExpired}
                  onClick={() => onResolveApproval(app.approval_id, "APPROVE")}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 text-xs font-semibold px-3 py-2 rounded-lg bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-40 transition cursor-pointer"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  {isExpired ? "Expired" : busy ? "Dispatching..." : "Approve & Dispatch"}
                </button>
                <button
                  type="button"
                  disabled={busy || isExpired}
                  onClick={() => onResolveApproval(app.approval_id, "DENY")}
                  className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg border border-rose-500/40 text-rose-300 hover:bg-rose-500/15 disabled:opacity-40 transition cursor-pointer"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  Deny
                </button>
              </div>
            </div>
          );
        })}

        {/* Background Tasks List */}
        <div className="space-y-2">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Background Tasks
          </div>

          {sortedTasks.length === 0 ? (
            <div className="p-4 rounded-xl border border-dashed border-white/10 text-xs text-slate-500 text-center">
              No background Reasoner tasks queued yet.
            </div>
          ) : (
            sortedTasks.map((task) => {
              const isActive = ACTIVE_STATUSES.has(task.status);
              const elapsed =
                task.started_at && isActive
                  ? `${Math.max(0, nowSec - task.started_at).toFixed(1)}s`
                  : task.started_at && task.completed_at
                    ? `${Math.max(0, task.completed_at - task.started_at).toFixed(1)}s`
                    : null;

              return (
                <div
                  key={task.task_id}
                  className={`p-3 rounded-xl bg-[#0D1119] border space-y-2 transition ${
                    task.status === "SUPERSEDED" ? "border-rose-500/25 opacity-75" : "border-white/10"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div
                      className={`text-xs font-medium leading-snug ${
                        task.status === "SUPERSEDED" ? "line-through text-slate-400" : "text-slate-100"
                      }`}
                    >
                      {task.intent_summary || task.tool_name}
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span className={`font-mono text-xs px-2 py-0.5 rounded border ${taskStatusBadge(task.status)}`}>
                        {task.status}
                        {elapsed && task.status === "RUNNING" ? ` · ${elapsed}` : ""}
                      </span>
                      {isActive && (
                        <button
                          type="button"
                          onClick={() => onCancelTask(task.task_id)}
                          className="text-xs px-2 py-0.5 rounded border border-white/10 text-slate-400 hover:text-rose-300 hover:border-rose-500/35 transition cursor-pointer"
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 font-mono">
                    <span className="truncate">
                      {task.task_id} · {task.tool_name}
                    </span>
                    <span className="inline-flex items-center gap-2 shrink-0">
                      {elapsed && !isActive && (
                        <span className="inline-flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {elapsed}
                        </span>
                      )}
                      <span>Rev #{task.conversation_revision}</span>
                    </span>
                  </div>

                  {task.error && (
                    <div className="flex items-start gap-1.5 text-xs text-rose-300/90 bg-rose-500/10 border border-rose-500/20 rounded-lg px-2.5 py-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{task.error}</span>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Generated Artifacts */}
        <div className="space-y-2">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Generated Artifacts ({artifacts.length})
          </div>

          {artifacts.length === 0 ? (
            <div className="p-4 rounded-xl border border-dashed border-white/10 text-xs text-slate-500 text-center">
              Generated Word (.docx) &amp; Excel (.xlsx) reports appear here.
            </div>
          ) : (
            artifacts.map((art) => {
              const isSheet = art.filename.toLowerCase().endsWith(".xlsx");
              return (
                <div
                  key={art.artifact_id}
                  className="p-3 rounded-xl bg-[#0D1119] border border-white/10 flex items-center justify-between gap-3"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 border border-sky-400/25 text-sky-300 shrink-0">
                      {isSheet ? <FileSpreadsheet className="w-4 h-4" /> : <FileText className="w-4 h-4" />}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-slate-100 truncate">{art.filename}</div>
                      <div className="font-mono text-xs text-slate-500 truncate">
                        {formatBytes(art.file_size_bytes)} · {art.artifact_id}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={Boolean(downloadingIds[art.artifact_id])}
                    onClick={() => void handleDownload(art.artifact_id, art.filename)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-400/30 hover:bg-sky-500/25 disabled:opacity-50 transition shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    {downloadingIds[art.artifact_id] ? "Downloading..." : "Download"}
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </section>
  );
}
