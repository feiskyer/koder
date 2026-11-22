// Instruction files, memories, agent memory and AutoDream consolidation review.

import { RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { relativeTime, shortPath } from "../../core/format";
import { ApiError, errorText, http, withQuery } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/settings-system.css";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Page,
  Section,
  toast,
  useResource,
} from "../../ui/form";
import { ConfigRow } from "./config";

const m = defineMessages(
  {
    title: "Memory & Instructions",
    lead: "Instruction files, stored memories, agent notes and memories waiting for review.",
    refresh: "Refresh",
    loading: "Reading memory files…",
    retry: "Try again",
    consolidation: "Consolidation",
    dreamSummary: "Last run {when} · {runs} runs · {sessions} sessions since",
    dreamNever: "AutoDream has not run yet.",
    dreamRunsShow: "Recent runs ({count})",
    dreamRunsHide: "Hide recent runs",
    dreamRunMeta: "{written} written · {mem} memory candidates · {skill} skill candidates",
    candidates: "Pending review",
    candidatesNote: "Memories and skill drafts staged by AutoDream. Approving writes them to disk.",
    candidatesEmpty: "No memories or skill drafts are waiting for review.",
    preview: "Review",
    approve: "Approve",
    reject: "Reject",
    rejectConfirm: "Reject and discard candidate “{name}”?",
    approved: "Candidate approved.",
    approvedAt: "Approved and written to {path}.",
    rejected: "Candidate rejected.",
    candidateLoading: "Loading candidate…",
    candidateKindMemory: "memory",
    candidateKindSkill: "skill draft",
    candidateEmptyText: "No body content.",
    scopeProject: "Project",
    scopeUser: "User",
    scopeAgent: "Agent memory",
    scopeProjectEmpty: "No project instruction or memory files found for this folder.",
    scopeUserEmpty: "No user instruction or memory files found.",
    scopeAgentEmpty: "No agent memory folders exist yet.",
    kindInstructions: "instructions",
    kindIndex: "index",
    kindMemory: "memory",
    kindNotes: "session notes",
    kindAgent: "agent",
    storeUser: "user",
    storeProject: "project",
    storeLocal: "local",
    notCreated: "not created",
    readOnly: "read-only",
    edit: "Edit",
    create: "Create",
    delete: "Delete",
    deleteConfirm: "Delete “{label}”? This removes the file from disk.",
    deleted: "File deleted.",
    deletedAndIndexed: "File deleted and removed from MEMORY.md.",
    editorLoading: "Opening file…",
    editorPlaceholder: "Write Markdown content…",
    editorUnsaved: "unsaved changes",
    editorTooLarge: "Content exceeds the {limit} limit.",
    editorBytes: "{used} / {limit}",
    conflictTitle: "File changed on disk",
    conflictHint: "Reload to see the latest version, or overwrite disk with your edits.",
    reloadDisk: "Reload from disk",
    overwrite: "Overwrite anyway",
    saved: "Saved.",
    cancel: "Cancel",
    save: "Save",
    discardConfirm: "Discard unsaved changes?",
    linkTarget: "link -> {target}",
  },
  {
    title: "记忆与指令",
    lead: "指令文件、已保存的记忆、代理笔记，以及等待审阅的整理候选。",
    refresh: "刷新",
    loading: "正在读取记忆文件…",
    retry: "重试",
    consolidation: "记忆整理",
    dreamSummary: "上次运行 {when} · 共 {runs} 次 · 之后已有 {sessions} 个会话",
    dreamNever: "AutoDream 尚未运行过。",
    dreamRunsShow: "最近运行记录（{count}）",
    dreamRunsHide: "隐藏运行记录",
    dreamRunMeta: "写入 {written} 条 · 记忆候选 {mem} 条 · 技能候选 {skill} 条",
    candidates: "待审阅候选",
    candidatesNote: "由 AutoDream 暂存的记忆和技能草稿。批准后会写入磁盘。",
    candidatesEmpty: "目前没有等待审阅的记忆或技能草稿。",
    preview: "审阅",
    approve: "批准",
    reject: "拒绝",
    rejectConfirm: "拒绝并丢弃候选“{name}”？",
    approved: "已批准。",
    approvedAt: "已批准并写入 {path}。",
    rejected: "已拒绝。",
    candidateLoading: "正在加载候选内容…",
    candidateKindMemory: "记忆",
    candidateKindSkill: "技能草稿",
    candidateEmptyText: "无正文内容。",
    scopeProject: "项目",
    scopeUser: "用户",
    scopeAgent: "代理记忆",
    scopeProjectEmpty: "此目录中没有项目指令或记忆文件。",
    scopeUserEmpty: "没有找到用户级指令或记忆文件。",
    scopeAgentEmpty: "还没有代理记忆目录。",
    kindInstructions: "指令",
    kindIndex: "索引",
    kindMemory: "记忆",
    kindNotes: "会话笔记",
    kindAgent: "代理",
    storeUser: "用户",
    storeProject: "项目",
    storeLocal: "本地",
    notCreated: "未创建",
    readOnly: "只读",
    edit: "编辑",
    create: "创建",
    delete: "删除",
    deleteConfirm: "删除“{label}”？这会从磁盘移除该文件。",
    deleted: "文件已删除。",
    deletedAndIndexed: "文件已删除，并已从 MEMORY.md 移除索引。",
    editorLoading: "正在打开文件…",
    editorPlaceholder: "输入 Markdown 内容…",
    editorUnsaved: "有未保存更改",
    editorTooLarge: "内容超过了 {limit} 上限。",
    editorBytes: "{used} / {limit}",
    conflictTitle: "磁盘上的文件已被修改",
    conflictHint: "请重新加载最新版本，或用当前内容覆盖磁盘文件。",
    reloadDisk: "从磁盘重新加载",
    overwrite: "强制覆盖",
    saved: "已保存。",
    cancel: "取消",
    save: "保存",
    discardConfirm: "放弃未保存的更改？",
    linkTarget: "链接 -> {target}",
  },
);

interface MemoryFileItem {
  id: string;
  kind: "instructions" | "index" | "memory" | "notes" | "agent";
  scope: "user" | "project" | "agent";
  label: string;
  path: string;
  link: string | null;
  exists: boolean;
  size: number | null;
  modified: string | null;
  editable: boolean;
  deletable: boolean;
  reason: string | null;
  agent: string | null;
  store: "user" | "project" | "local" | null;
  type: string | null;
  description: string | null;
}

interface DreamState {
  last_run: string | null;
  sessions_since: number;
  runs: number;
}

interface DreamRun {
  id: string;
  status: string;
  started_at: string | null;
  finished_at: string | null;
  memories_written: number;
  memory_candidates_staged: number;
  skill_candidates_staged: number;
  errors: string[];
}

interface CandidateSummary {
  id: string;
  kind: string;
  state: string;
  created_at: string;
  scope: string | null;
  project: string | null;
  session: string | null;
  type: string | null;
  name: string | null;
  description: string;
  text?: string;
}

interface MemoryOverview {
  cwd: string;
  home: string;
  max_bytes: number;
  files: MemoryFileItem[];
  auto_dream: {
    state: DreamState | null;
    runs: DreamRun[];
    candidates: CandidateSummary[];
  };
}

interface FileReadResponse {
  file: MemoryFileItem;
  text: string;
  revision: string | null;
}

interface FileWriteResponse {
  file: MemoryFileItem;
  revision: string | null;
}

interface DeleteFileResponse {
  ok: boolean;
  index_updated: boolean;
}

interface ApproveResponse {
  ok: boolean;
  kind: string;
  status: string;
  path: string | null;
}

const encoder = new TextEncoder();

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function kindLabel(kind: MemoryFileItem["kind"]): string {
  switch (kind) {
    case "instructions":
      return m("kindInstructions");
    case "index":
      return m("kindIndex");
    case "memory":
      return m("kindMemory");
    case "notes":
      return m("kindNotes");
    case "agent":
      return m("kindAgent");
  }
}

function storeLabel(store: MemoryFileItem["store"]): string | null {
  if (store === "user") return m("storeUser");
  if (store === "project") return m("storeProject");
  if (store === "local") return m("storeLocal");
  return null;
}

function FileEditorDialog({
  file,
  cwd,
  home,
  maxBytes,
  onClose,
  onChanged,
}: {
  file: MemoryFileItem;
  cwd?: string;
  home?: string;
  maxBytes: number;
  onClose: () => void;
  onChanged: () => Promise<void>;
}) {
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [initialText, setInitialText] = useState("");
  const [draft, setDraft] = useState("");
  const [revision, setRevision] = useState<string | null>(null);
  const [currentFile, setCurrentFile] = useState<MemoryFileItem>(file);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [conflict, setConflict] = useState(false);

  const loadFile = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    setSaveError(null);
    setConflict(false);
    try {
      const response = await http.get<FileReadResponse>("/api/memory/file", {
        cwd,
        id: file.id,
      });
      setCurrentFile(response.file);
      setInitialText(response.text);
      setDraft(response.text);
      setRevision(response.revision);
    } catch (err) {
      setLoadError(errorText(err));
    } finally {
      setLoading(false);
    }
  }, [cwd, file.id]);

  useEffect(() => {
    void loadFile();
  }, [loadFile]);

  const dirty = !loading && !loadError && (draft !== initialText || !currentFile.exists);
  const byteSize = encoder.encode(draft).length;
  const tooLarge = byteSize > maxBytes;

  const requestClose = () => {
    if (draft !== initialText && !confirmAction(m("discardConfirm"))) return;
    onClose();
  };

  const save = async (force = false) => {
    if (tooLarge) return;
    setSaving(true);
    setSaveError(null);
    setConflict(false);
    try {
      const body: Record<string, unknown> = { cwd, id: file.id, text: draft };
      if (!force) body.expected = revision;
      const saved = await http.put<FileWriteResponse>("/api/memory/file", body);
      setCurrentFile(saved.file);
      setRevision(saved.revision);
      setInitialText(draft);
      toast(m("saved"));
      await onChanged();
      onClose();
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setConflict(true);
      }
      setSaveError(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!confirmAction(m("deleteConfirm", { label: currentFile.label }))) return;
    const ok = await attempt(async () => {
      const res = await http.del<DeleteFileResponse>(
        withQuery("/api/memory/file", { cwd, id: currentFile.id }),
      );
      toast(res.index_updated ? m("deletedAndIndexed") : m("deleted"));
    });
    if (ok) {
      await onChanged();
      onClose();
    }
  };

  return (
    <Dialog
      title={currentFile.label}
      detail={shortPath(currentFile.path, home)}
      onClose={requestClose}
      size="lg"
      footer={
        <div className="sys-dialog-footer-split">
          <div className="sys-dialog-footer-group">
            {currentFile.deletable && (
              <Button kind="danger" disabled={loading || saving} onClick={remove}>
                {m("delete")}
              </Button>
            )}
          </div>
          <div className="sys-dialog-footer-group">
            <Button kind="quiet" disabled={saving} onClick={requestClose}>
              {m("cancel")}
            </Button>
            <Button
              kind="decide"
              busy={saving}
              disabled={loading || Boolean(loadError) || !dirty || tooLarge}
              onClick={() => save(false)}
            >
              {currentFile.exists ? m("save") : m("create")}
            </Button>
          </div>
        </div>
      }
    >
      {loading ? (
        <p className="quiet">{m("editorLoading")}</p>
      ) : loadError ? (
        <Empty action={<Button onClick={loadFile}>{m("retry")}</Button>}>
          <span className="inline-error">{loadError}</span>
        </Empty>
      ) : (
        <>
          {conflict && (
            <div className="sys-panel" data-tone="warn">
              <span className="sys-panel-title">{m("conflictTitle")}</span>
              <p>{m("conflictHint")}</p>
              <div className="sys-panel-actions">
                <Button kind="plain" onClick={loadFile}>
                  {m("reloadDisk")}
                </Button>
                <Button kind="danger" busy={saving} onClick={() => save(true)}>
                  {m("overwrite")}
                </Button>
              </div>
            </div>
          )}
          {saveError && !conflict && <p className="inline-error">{saveError}</p>}

          <div className="sys-editor-bar">
            <span>
              {m("editorBytes", {
                used: formatBytes(byteSize),
                limit: formatBytes(maxBytes),
              })}
            </span>
            {draft !== initialText && <Badge tone="live">{m("editorUnsaved")}</Badge>}
          </div>

          {tooLarge && (
            <p className="inline-error">
              {m("editorTooLarge", { limit: formatBytes(maxBytes) })}
            </p>
          )}

          <textarea
            className="input textarea sys-editor"
            data-mono
            aria-label={currentFile.label}
            placeholder={m("editorPlaceholder")}
            value={draft}
            disabled={saving}
            spellCheck={false}
            onChange={(event) => setDraft(event.target.value)}
          />
        </>
      )}
    </Dialog>
  );
}

function CandidatePreviewDialog({
  summary,
  home,
  onClose,
  onChanged,
}: {
  summary: CandidateSummary;
  home?: string;
  onClose: () => void;
  onChanged: () => Promise<void>;
}) {
  const lang = useLang();
  const [candidate, setCandidate] = useState<CandidateSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const loadCandidate = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await http.get<{ candidate: CandidateSummary }>(
        `/api/memory/candidates/${encodeURIComponent(summary.id)}`,
      );
      setCandidate(response.candidate);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setLoading(false);
    }
  }, [summary.id]);

  useEffect(() => {
    void loadCandidate();
  }, [loadCandidate]);

  const title = candidate?.name || summary.name || summary.id;

  const approve = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await http.post<ApproveResponse>(
        `/api/memory/candidates/${encodeURIComponent(summary.id)}/approve`,
      );
      toast(
        res.path
          ? m("approvedAt", { path: shortPath(res.path, home) })
          : m("approved"),
      );
      await onChanged();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  const reject = async () => {
    if (!confirmAction(m("rejectConfirm", { name: title }))) return;
    setBusy(true);
    setError(null);
    try {
      await http.post(
        `/api/memory/candidates/${encodeURIComponent(summary.id)}/reject`,
      );
      toast(m("rejected"));
      await onChanged();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  const item = candidate ?? summary;

  return (
    <Dialog
      title={title}
      detail={item.kind === "skill" ? m("candidateKindSkill") : m("candidateKindMemory")}
      onClose={onClose}
      size="lg"
      footer={
        <>
          <Button kind="quiet" disabled={busy} onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="danger" disabled={loading || busy} onClick={reject}>
            {m("reject")}
          </Button>
          <Button kind="decide" busy={busy} disabled={loading} onClick={approve}>
            {m("approve")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}

      <div className="sys-panel-actions">
        <Badge>
          {item.kind === "skill" ? m("candidateKindSkill") : m("candidateKindMemory")}
        </Badge>
        {item.type && <Badge>{item.type}</Badge>}
        {item.scope && <Badge>{item.scope}</Badge>}
        <span className="mono">{relativeTime(item.created_at, lang) || item.created_at}</span>
      </div>

      {item.description && <p className="quiet">{item.description}</p>}

      {item.project && (
        <div className="item-meta" title={item.project}>
          {shortPath(item.project, home)}
        </div>
      )}

      {loading ? (
        <p className="quiet">{m("candidateLoading")}</p>
      ) : (
        <pre className="sys-pre">{item.text || m("candidateEmptyText")}</pre>
      )}
    </Dialog>
  );
}

function ScopeFileList({
  files,
  home,
  emptyText,
  onOpen,
  onDelete,
}: {
  files: MemoryFileItem[];
  home?: string;
  emptyText: string;
  onOpen: (file: MemoryFileItem) => void;
  onDelete: (file: MemoryFileItem) => Promise<void>;
}) {
  const lang = useLang();
  if (files.length === 0) return <Empty>{emptyText}</Empty>;
  return (
    <div className="items">
      {files.map((file) => {
        const meta: string[] = [shortPath(file.path, home)];
        if (file.size !== null) meta.push(formatBytes(file.size));
        if (file.modified) meta.push(relativeTime(file.modified, lang) || file.modified);
        if (file.link) meta.push(m("linkTarget", { target: shortPath(file.link, home) }));
        const store = storeLabel(file.store);

        return (
          <div className="item sys-item" key={file.id}>
            <div className="item-main">
              <div className="item-title" data-mono>
                {file.editable ? (
                  <button
                    type="button"
                    className="sys-link-title mono"
                    title={file.label}
                    onClick={() => onOpen(file)}
                  >
                    {file.label}
                  </button>
                ) : (
                  <span title={file.label}>{file.label}</span>
                )}
                <Badge>{kindLabel(file.kind)}</Badge>
                {file.type && <Badge>{file.type}</Badge>}
                {store && <Badge>{store}</Badge>}
                {!file.exists && <Badge tone="off">{m("notCreated")}</Badge>}
                {!file.editable && <Badge tone="warn">{m("readOnly")}</Badge>}
              </div>

              {file.description && (
                <div className="item-detail" title={file.description}>
                  {file.description}
                </div>
              )}

              {file.reason && <p className="inline-error">{file.reason}</p>}

              <div className="item-meta" title={meta.join(" · ")}>
                {meta.join(" · ")}
              </div>
            </div>

            <div className="item-actions">
              {file.editable && (
                <Button kind="plain" onClick={() => onOpen(file)}>
                  {file.exists ? m("edit") : m("create")}
                </Button>
              )}
              {file.deletable && (
                <Button kind="danger" onClick={() => onDelete(file)}>
                  {m("delete")}
                </Button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function Memory({ cwd, home }: { cwd?: string; home?: string }) {
  const lang = useLang();
  const resource = useResource(
    () => http.get<MemoryOverview>("/api/memory", { cwd }),
    `memory:${cwd ?? ""}`,
  );
  const [editingFile, setEditingFile] = useState<MemoryFileItem | null>(null);
  const [reviewing, setReviewing] = useState<CandidateSummary | null>(null);
  const [showRuns, setShowRuns] = useState(false);

  const deleteFile = async (file: MemoryFileItem) => {
    if (!confirmAction(m("deleteConfirm", { label: file.label }))) return;
    const ok = await attempt(async () => {
      const res = await http.del<DeleteFileResponse>(
        withQuery("/api/memory/file", { cwd, id: file.id }),
      );
      toast(res.index_updated ? m("deletedAndIndexed") : m("deleted"));
    });
    if (ok) await resource.reload();
  };

  const quickReject = async (candidate: CandidateSummary) => {
    const label = candidate.name || candidate.id;
    if (!confirmAction(m("rejectConfirm", { name: label }))) return;
    const ok = await attempt(async () => {
      await http.post(
        `/api/memory/candidates/${encodeURIComponent(candidate.id)}/reject`,
      );
    }, m("rejected"));
    if (ok) await resource.reload();
  };

  const data = resource.data;
  const resolvedHome = home ?? data?.home;
  const projectFiles = data?.files.filter((file) => file.scope === "project") ?? [];
  const userFiles = data?.files.filter((file) => file.scope === "user") ?? [];
  const agentFiles = data?.files.filter((file) => file.scope === "agent") ?? [];
  const dream = data?.auto_dream;

  return (
    <div className="sys-page">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={
          <Button kind="quiet" onClick={resource.reload}>
            <RefreshCw size={14} aria-hidden />
            {m("refresh")}
          </Button>
        }
      >
        <Section title={m("consolidation")}>
          <ConfigRow path="harness.auto_dream_write_mode" />

          {dream && (
            <div className="sys-note-bar">
              {dream.state ? (
                <span>
                  {m("dreamSummary", {
                    when: dream.state.last_run
                      ? relativeTime(dream.state.last_run, lang) || dream.state.last_run
                      : "—",
                    runs: dream.state.runs,
                    sessions: dream.state.sessions_since,
                  })}
                </span>
              ) : (
                <span>{m("dreamNever")}</span>
              )}
              {dream.runs.length > 0 && (
                <>
                  {" "}
                  <button
                    type="button"
                    className="link"
                    onClick={() => setShowRuns((prev) => !prev)}
                  >
                    {showRuns
                      ? m("dreamRunsHide")
                      : m("dreamRunsShow", { count: dream.runs.length })}
                  </button>
                </>
              )}
            </div>
          )}

          {dream && showRuns && dream.runs.length > 0 && (
            <div className="items">
              {dream.runs.map((run) => (
                <div className="item sys-item" key={run.id}>
                  <div className="item-main">
                    <div className="item-title" data-mono>
                      <span>#{run.id}</span>
                      <Badge tone={run.errors.length > 0 ? "warn" : "plain"}>
                        {run.status}
                      </Badge>
                      {run.started_at && (
                        <span className="mono">
                          {relativeTime(run.started_at, lang) || run.started_at}
                        </span>
                      )}
                    </div>
                    <div className="item-meta">
                      {m("dreamRunMeta", {
                        written: run.memories_written,
                        mem: run.memory_candidates_staged,
                        skill: run.skill_candidates_staged,
                      })}
                    </div>
                    {run.errors.length > 0 && (
                      <p className="inline-error">{run.errors.join(" · ")}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Section>

        {!data ? (
          resource.error ? (
            <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
              <span className="inline-error">{resource.error}</span>
            </Empty>
          ) : (
            <p className="quiet">{m("loading")}</p>
          )
        ) : (
          <>
            <Section title={m("candidates")} note={m("candidatesNote")}>
              {data.auto_dream.candidates.length === 0 ? (
                <Empty>{m("candidatesEmpty")}</Empty>
              ) : (
                <div className="items">
                  {data.auto_dream.candidates.map((candidate) => (
                    <div className="item sys-item" key={candidate.id}>
                      <div className="item-main">
                        <div className="item-title">
                          <span title={candidate.name ?? candidate.id}>
                            {candidate.name || candidate.id}
                          </span>
                          <Badge tone="live">
                            {candidate.kind === "skill"
                              ? m("candidateKindSkill")
                              : m("candidateKindMemory")}
                          </Badge>
                          {candidate.type && <Badge>{candidate.type}</Badge>}
                          {candidate.scope && <Badge>{candidate.scope}</Badge>}
                        </div>
                        {candidate.description && (
                          <div className="item-detail" title={candidate.description}>
                            {candidate.description}
                          </div>
                        )}
                        <div className="item-meta">
                          {relativeTime(candidate.created_at, lang) || candidate.created_at}
                          {candidate.project
                            ? ` · ${shortPath(candidate.project, resolvedHome)}`
                            : ""}
                        </div>
                      </div>
                      <div className="item-actions">
                        <Button kind="plain" onClick={() => setReviewing(candidate)}>
                          {m("preview")}
                        </Button>
                        <Button kind="danger" onClick={() => quickReject(candidate)}>
                          {m("reject")}
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </Section>

            <Section
              title={m("scopeProject")}
              note={<span className="mono">{shortPath(data.cwd, resolvedHome)}</span>}
            >
              <ScopeFileList
                files={projectFiles}
                home={resolvedHome}
                emptyText={m("scopeProjectEmpty")}
                onOpen={setEditingFile}
                onDelete={deleteFile}
              />
            </Section>

            <Section
              title={m("scopeUser")}
              note={<span className="mono">{shortPath(data.home, resolvedHome)}</span>}
            >
              <ScopeFileList
                files={userFiles}
                home={resolvedHome}
                emptyText={m("scopeUserEmpty")}
                onOpen={setEditingFile}
                onDelete={deleteFile}
              />
            </Section>

            <Section title={m("scopeAgent")}>
              <ScopeFileList
                files={agentFiles}
                home={resolvedHome}
                emptyText={m("scopeAgentEmpty")}
                onOpen={setEditingFile}
                onDelete={deleteFile}
              />
            </Section>
          </>
        )}
      </Page>

      {editingFile && data && (
        <FileEditorDialog
          file={editingFile}
          cwd={cwd}
          home={resolvedHome}
          maxBytes={data.max_bytes}
          onClose={() => setEditingFile(null)}
          onChanged={resource.reload}
        />
      )}

      {reviewing && (
        <CandidatePreviewDialog
          summary={reviewing}
          home={resolvedHome}
          onClose={() => setReviewing(null)}
          onChanged={resource.reload}
        />
      )}
    </div>
  );
}
