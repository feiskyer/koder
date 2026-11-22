// Git review workbench for the side dock: scope-based diffs (unified & split),
// per-file and per-hunk staging, inline review comments into chat, commits,
// push, pull request status/creation, and recent commit inspection.

import { formatPatch, parsePatch, type StructuredPatch, type StructuredPatchHunk } from "diff";
import {
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  GitBranch,
  GitCommitHorizontal,
  GitPullRequest,
  History,
  Minus,
  Plus,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Upload,
  WrapText,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { errorText } from "../../core/http";
import { highlight, languageOf } from "../../core/markdown";
import type { Block } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { TailPath } from "../../ui/Inline";
import { collectTurnFiles } from "../session/TurnChanges";
import { groupTurns } from "../session/turns";
import {
  Badge,
  Button,
  Dialog,
  Empty,
  Field,
  Segmented,
  Select,
  TextArea,
  TextInput,
  Toggle,
  attempt,
  confirmAction,
  toast,
} from "../../ui/form";
import {
  gitApi,
  type GitApplyAction,
  type GitBranchEntry,
  type GitCommitEntry,
  type GitFileEntry,
  type GitPrResponse,
  type GitScope,
  type GitStatusResponse,
} from "./workspaceApi";
import "../../styles/dock-review.css";

const m = defineMessages(
  {
    notRepo: "This folder is not a Git repository.",
    refresh: "Refresh",
    loading: "Loading…",
    detached: "detached",
    scopeLabel: "Diff scope",
    scopeAll: "Uncommitted",
    scopeUnstaged: "Unstaged",
    scopeStaged: "Staged",
    scopeLastTurn: "Last turn",
    scopeBranch: "Branch",
    noLastTurn: "No files were modified in the latest turn.",
    generateCommit: "AI Generate",
    generatePr: "AI Generate PR",
    generating: "Generating…",
    generated: "Drafted message from changes",
    viewLabel: "Diff layout",
    unified: "Unified",
    split: "Split",
    wrap: "Wrap lines",
    commits: "Commits",
    recentCommits: "Recent commits",
    noCommits: "No commits on this branch yet.",
    backToTree: "Back",
    baseBranch: "Base",
    pickBase: "Choose base branch…",
    filesTitle: "{count} changed files",
    oneFile: "1 changed file",
    noChanges: "No changes in this scope.",
    stageFile: "Stage file",
    unstageFile: "Unstage file",
    discardFile: "Discard changes",
    stageAll: "Stage all",
    unstageAll: "Unstage all",
    discardFileConfirm: "Discard unstaged changes to {path}? This cannot be undone.",
    deleteUntrackedConfirm: "Delete untracked file {path}? This cannot be undone.",
    stagedDone: "Staged {path}",
    unstagedDone: "Unstaged {path}",
    discardedDone: "Discarded {path}",
    stageHunk: "Stage hunk",
    unstageHunk: "Unstage hunk",
    discardHunk: "Discard hunk",
    discardHunkConfirm: "Discard this hunk in {path}? This cannot be undone.",
    hunkApplied: "Updated hunk in {path}",
    mixedHunkHint: "Switch to Unstaged or Staged scope for per-hunk actions.",
    noDiff: "No text diff to display (binary file, empty file, or mode change only).",
    diffTruncated: "Diff output was truncated at 512 KB.",
    diffLossy: "Non-UTF-8 bytes were replaced for display.",
    commentTitle: "Review comment",
    commentPlaceholder: "Write a review note for this line…",
    commentSend: "Insert into chat",
    commentInserted: "Inserted review comment for {ref}",
    commentHint: "Click any diff line to comment into chat",
    cancel: "Cancel",
    commitHeader: "Commit",
    commitHeaderStaged: "Commit ({count} staged)",
    commitPlaceholder: "Commit message (Ctrl/⌘+Enter to commit)",
    commitAll: "Commit all changes",
    commitAmend: "Amend",
    commitButton: "Commit",
    committed: "Committed {short}",
    push: "Push",
    publish: "Publish",
    pushed: "Pushed to remote",
    prCreate: "Create PR",
    prDialogTitle: "Create pull request",
    prTitleLabel: "Title",
    prTitlePlaceholder: "Short summary of the change",
    prBodyLabel: "Description",
    prBodyPlaceholder: "What changed and why…",
    prBaseLabel: "Base branch",
    prBaseAuto: "Repository default",
    prDraftLabel: "Draft pull request",
    prCreated: "Pull request created",
    prOpen: "Open pull request",
    prDraft: "draft",
    checksPassing: "{passed}/{total} checks",
    checksPending: "{pending} pending",
    checksFailing: "{failed} failed",
    selectFile: "Select a file to inspect its diff.",
    truncatedFiles: "Showing the first {count} changed files.",
  },
  {
    notRepo: "此目录不是 Git 仓库。",
    refresh: "刷新",
    loading: "加载中…",
    detached: "游离 HEAD",
    scopeLabel: "差异范围",
    scopeAll: "未提交",
    scopeUnstaged: "未暂存",
    scopeStaged: "已暂存",
    scopeLastTurn: "上一轮",
    scopeBranch: "分支",
    noLastTurn: "上一轮对话未修改任何文件。",
    generateCommit: "AI 生成",
    generatePr: "AI 生成标题与说明",
    generating: "生成中…",
    generated: "已根据改动生成文案",
    viewLabel: "差异视图",
    unified: "统一",
    split: "分栏",
    wrap: "自动换行",
    commits: "提交",
    recentCommits: "最近提交",
    noCommits: "当前分支尚无提交。",
    backToTree: "返回",
    baseBranch: "基准分支",
    pickBase: "选择基准分支…",
    filesTitle: "{count} 个变更文件",
    oneFile: "1 个变更文件",
    noChanges: "此范围内没有变更。",
    stageFile: "暂存文件",
    unstageFile: "取消暂存",
    discardFile: "放弃更改",
    stageAll: "全部暂存",
    unstageAll: "全部取消暂存",
    discardFileConfirm: "放弃 {path} 的未暂存更改？此操作无法撤销。",
    deleteUntrackedConfirm: "删除未跟踪文件 {path}？此操作无法撤销。",
    stagedDone: "已暂存 {path}",
    unstagedDone: "已取消暂存 {path}",
    discardedDone: "已放弃 {path}",
    stageHunk: "暂存此块",
    unstageHunk: "取消暂存此块",
    discardHunk: "放弃此块",
    discardHunkConfirm: "放弃 {path} 中的这个变更块？此操作无法撤销。",
    hunkApplied: "已更新 {path} 中的变更块",
    mixedHunkHint: "切换到“未暂存”或“已暂存”范围以按块操作。",
    noDiff: "无可显示的文本差异（二进制文件、空文件或仅权限变更）。",
    diffTruncated: "差异输出已在 512 KB 处截断。",
    diffLossy: "非 UTF-8 字节已做替换以便显示。",
    commentTitle: "审阅评论",
    commentPlaceholder: "为这一行写下审阅意见…",
    commentSend: "插入输入框",
    commentInserted: "已插入关于 {ref} 的评论",
    commentHint: "点击任意差异行可添加审阅评论",
    cancel: "取消",
    commitHeader: "提交",
    commitHeaderStaged: "提交（已暂存 {count}）",
    commitPlaceholder: "提交说明（Ctrl/⌘+回车提交）",
    commitAll: "提交全部更改",
    commitAmend: "修改上次提交",
    commitButton: "提交",
    committed: "已提交 {short}",
    push: "推送",
    publish: "发布分支",
    pushed: "已推送到远端",
    prCreate: "创建 PR",
    prDialogTitle: "创建拉取请求",
    prTitleLabel: "标题",
    prTitlePlaceholder: "简明概括本次更改",
    prBodyLabel: "说明",
    prBodyPlaceholder: "更改了什么以及原因…",
    prBaseLabel: "目标分支",
    prBaseAuto: "仓库默认分支",
    prDraftLabel: "草稿拉取请求",
    prCreated: "已创建拉取请求",
    prOpen: "打开拉取请求",
    prDraft: "草稿",
    checksPassing: "{passed}/{total} 通过",
    checksPending: "{pending} 进行中",
    checksFailing: "{failed} 失败",
    selectFile: "选择一个文件以查看差异。",
    truncatedFiles: "仅显示前 {count} 个变更文件。",
  },
);

type EditableScope = "all" | "unstaged" | "staged" | "last-turn" | "branch";
type DiffMode = "unified" | "split";

interface DiffLine {
  kind: "add" | "del" | "ctx" | "meta";
  oldLine: number | null;
  newLine: number | null;
  text: string;
}

interface SplitRow {
  left: DiffLine | null;
  right: DiffLine | null;
  meta?: string;
}

interface CommentTarget {
  key: string;
  path: string;
  line: number;
  code: string;
}

function formatUnixAge(unixSeconds: number, lang: string): string {
  const delta = Math.max(0, Math.floor(Date.now() / 1000 - unixSeconds));
  if (delta < 60) return lang === "zh" ? "刚刚" : "now";
  if (delta < 3600) return `${Math.floor(delta / 60)}m`;
  if (delta < 86400) return `${Math.floor(delta / 3600)}h`;
  if (delta < 7 * 86400) return `${Math.floor(delta / 86400)}d`;
  const date = new Date(unixSeconds * 1000);
  return date.toLocaleDateString(lang === "zh" ? "zh-CN" : "en-US", {
    month: "short",
    day: "numeric",
  });
}

function cleanPatchPath(patch: StructuredPatch, fallback: string): string {
  const raw = patch.newFileName && patch.newFileName !== "/dev/null" ? patch.newFileName : patch.oldFileName;
  if (!raw || raw === "/dev/null") return fallback;
  return raw.replace(/^[ab]\//, "");
}

function hunkHeading(hunk: StructuredPatchHunk): string {
  const oldStart = hunk.oldLines === 0 ? hunk.oldStart - 1 : hunk.oldStart;
  const newStart = hunk.newLines === 0 ? hunk.newStart - 1 : hunk.newStart;
  return `@@ -${oldStart},${hunk.oldLines} +${newStart},${hunk.newLines} @@`;
}

function expandHunkLines(hunk: StructuredPatchHunk): DiffLine[] {
  const rows: DiffLine[] = [];
  let oldLine = hunk.oldStart;
  let newLine = hunk.newStart;
  for (const raw of hunk.lines) {
    if (raw.startsWith("\\")) {
      rows.push({ kind: "meta", oldLine: null, newLine: null, text: raw });
    } else if (raw.startsWith("+")) {
      rows.push({ kind: "add", oldLine: null, newLine: newLine++, text: raw.slice(1) });
    } else if (raw.startsWith("-")) {
      rows.push({ kind: "del", oldLine: oldLine++, newLine: null, text: raw.slice(1) });
    } else {
      rows.push({
        kind: "ctx",
        oldLine: oldLine++,
        newLine: newLine++,
        text: raw.startsWith(" ") ? raw.slice(1) : raw,
      });
    }
  }
  return rows;
}

function buildSplitRows(lines: DiffLine[]): SplitRow[] {
  const rows: SplitRow[] = [];
  let index = 0;
  while (index < lines.length) {
    const current = lines[index];
    if (current.kind === "meta") {
      rows.push({ left: null, right: null, meta: current.text });
      index += 1;
      continue;
    }
    if (current.kind === "ctx") {
      rows.push({ left: current, right: current });
      index += 1;
      continue;
    }
    const dels: DiffLine[] = [];
    const adds: DiffLine[] = [];
    while (index < lines.length && lines[index].kind === "del") {
      dels.push(lines[index++]);
    }
    while (index < lines.length && lines[index].kind === "add") {
      adds.push(lines[index++]);
    }
    const count = Math.max(dels.length, adds.length);
    for (let offset = 0; offset < count; offset += 1) {
      rows.push({ left: dels[offset] ?? null, right: adds[offset] ?? null });
    }
  }
  return rows;
}

function formatHunkPatch(patch: StructuredPatch, hunk: StructuredPatchHunk): string {
  return formatPatch({ ...patch, hunks: [hunk] });
}

export function Review({
  cwd,
  onInsert,
  refreshKey,
  blocks,
}: {
  cwd: string;
  onInsert?: (text: string) => void;
  refreshKey?: number | string;
  blocks?: Block[];
}) {
  const lang = useLang();

  // Repository status, scope, and file list
  const [status, setStatus] = useState<GitStatusResponse | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(true);

  const [scope, setScope] = useState<EditableScope>("all");
  const [activeCommit, setActiveCommit] = useState<GitCommitEntry | null>(null);
  const [customBase, setCustomBase] = useState<string>("");
  const [resolvedBase, setResolvedBase] = useState<string | null>(null);
  const [branches, setBranches] = useState<GitBranchEntry[]>([]);

  const [files, setFiles] = useState<GitFileEntry[]>([]);
  const [filesTruncated, setFilesTruncated] = useState(false);
  const [changesError, setChangesError] = useState<string | null>(null);
  const [loadingChanges, setLoadingChanges] = useState(false);
  const [filesCollapsed, setFilesCollapsed] = useState(false);

  // Selected file and diff
  const [selectedFile, setSelectedFile] = useState<GitFileEntry | null>(null);
  const [diffMode, setDiffMode] = useState<DiffMode>("unified");
  const [wrap, setWrap] = useState(false);
  const [diffState, setDiffState] = useState<{
    text: string;
    truncated: boolean;
    lossy: boolean;
    loading: boolean;
    error: string | null;
  }>({ text: "", truncated: false, lossy: false, loading: false, error: null });
  const diffTurn = useRef(0);

  // Inline line comment
  const [commentTarget, setCommentTarget] = useState<CommentTarget | null>(null);
  const [commentText, setCommentText] = useState("");

  // Recent commits drawer
  const [logOpen, setLogOpen] = useState(false);
  const [commits, setCommits] = useState<GitCommitEntry[]>([]);
  const [loadingLog, setLoadingLog] = useState(false);

  // Commit / push / PR controls
  const [commitOpen, setCommitOpen] = useState(false);
  const [commitMsg, setCommitMsg] = useState("");
  const [commitAll, setCommitAll] = useState(false);
  const [commitAmend, setCommitAmend] = useState(false);
  const [committing, setCommitting] = useState(false);
  const [pushing, setPushing] = useState(false);
  const [pushOutput, setPushOutput] = useState<string | null>(null);

  const [prState, setPrState] = useState<GitPrResponse | null>(null);
  const [prDialogOpen, setPrDialogOpen] = useState(false);
  const [prTitle, setPrTitle] = useState("");
  const [prBody, setPrBody] = useState("");
  const [prBase, setPrBase] = useState("");
  const [prDraft, setPrDraft] = useState(false);
  const [creatingPr, setCreatingPr] = useState(false);
  const [generatingCommit, setGeneratingCommit] = useState(false);
  const [generatingPr, setGeneratingPr] = useState(false);
  const prFormRef = useRef<HTMLFormElement>(null);

  const [revision, setRevision] = useState(0);
  const refresh = useCallback(() => setRevision((value) => value + 1), []);

  // Files modified in the most recent turn that edited files.
  const lastTurnFiles = useMemo(() => {
    if (!blocks?.length) return [];
    const turns = groupTurns(blocks);
    for (let idx = turns.length - 1; idx >= 0; idx -= 1) {
      const edited = collectTurnFiles(turns[idx].body, cwd);
      if (edited.length > 0) return edited;
    }
    return [];
  }, [blocks, cwd]);

  const lastTurnPathSet = useMemo(
    () => new Set(lastTurnFiles.map((item) => item.path)),
    [lastTurnFiles],
  );

  const effectiveScope: GitScope = activeCommit
    ? "commit"
    : scope === "last-turn"
      ? "all"
      : scope;

  // Reset per-project state on cwd change.
  useEffect(() => {
    setActiveCommit(null);
    setCustomBase("");
    setSelectedFile(null);
    setCommentTarget(null);
    setPushOutput(null);
    setLogOpen(false);
  }, [cwd]);

  // Load status and PR info.
  useEffect(() => {
    let alive = true;
    setLoadingStatus(true);
    setStatusError(null);
    gitApi
      .status(cwd)
      .then((next) => {
        if (!alive) return;
        setStatus(next);
        setLoadingStatus(false);
        if (next.repository) {
          void gitApi
            .pr(cwd)
            .then((pr) => alive && setPrState(pr))
            .catch(() => alive && setPrState(null));
        } else {
          setPrState(null);
        }
      })
      .catch((error) => {
        if (!alive) return;
        setStatusError(errorText(error));
        setLoadingStatus(false);
      });
    return () => {
      alive = false;
    };
  }, [cwd, refreshKey, revision]);

  // Load local branches when branch scope or PR dialog needs them.
  useEffect(() => {
    if (!status?.repository || (scope !== "branch" && !prDialogOpen)) return;
    let alive = true;
    gitApi
      .branches(cwd)
      .then((res) => alive && setBranches(res.branches))
      .catch(() => {
        /* non-fatal */
      });
    return () => {
      alive = false;
    };
  }, [cwd, status?.repository, scope, prDialogOpen, revision]);

  // Load changed files for the active scope.
  useEffect(() => {
    if (!status?.repository) {
      setFiles([]);
      setSelectedFile(null);
      return;
    }
    let alive = true;
    setLoadingChanges(true);
    setChangesError(null);
    gitApi
      .changes(cwd, effectiveScope, {
        base: effectiveScope === "branch" ? customBase || undefined : undefined,
        commit: activeCommit?.sha,
      })
      .then((res) => {
        if (!alive) return;
        const nextFiles =
          !activeCommit && scope === "last-turn"
            ? res.files.filter((entry) => lastTurnPathSet.has(entry.path))
            : res.files;
        setFiles(nextFiles);
        setFilesTruncated(res.truncated);
        setResolvedBase(res.base);
        setLoadingChanges(false);
        setSelectedFile((current) => {
          if (current) {
            const match = nextFiles.find(
              (entry) => entry.path === current.path && entry.old_path === current.old_path,
            );
            if (match) return match;
          }
          return nextFiles[0] ?? null;
        });
      })
      .catch((error) => {
        if (!alive) return;
        setChangesError(errorText(error));
        setFiles([]);
        setSelectedFile(null);
        setLoadingChanges(false);
      });
    return () => {
      alive = false;
    };
  }, [cwd, status?.repository, effectiveScope, scope, lastTurnPathSet, customBase, activeCommit?.sha, refreshKey, revision]);

  // Load unified diff for the selected file.
  useEffect(() => {
    if (!status?.repository || !selectedFile) {
      setDiffState({ text: "", truncated: false, lossy: false, loading: false, error: null });
      return;
    }
    const mine = ++diffTurn.current;
    setCommentTarget(null);
    setDiffState((prev) => ({ ...prev, loading: true, error: null }));
    gitApi
      .diff(cwd, effectiveScope, {
        path: selectedFile.path,
        oldPath: selectedFile.old_path,
        base: effectiveScope === "branch" ? customBase || undefined : undefined,
        commit: activeCommit?.sha,
      })
      .then((res) => {
        if (mine !== diffTurn.current) return;
        setDiffState({
          text: res.diff,
          truncated: res.truncated,
          lossy: res.lossy,
          loading: false,
          error: null,
        });
      })
      .catch((error) => {
        if (mine !== diffTurn.current) return;
        setDiffState({
          text: "",
          truncated: false,
          lossy: false,
          loading: false,
          error: errorText(error),
        });
      });
  }, [cwd, status?.repository, effectiveScope, customBase, activeCommit?.sha, selectedFile, revision]);

  // Load recent commits when drawer opens.
  useEffect(() => {
    if (!logOpen || !status?.repository) return;
    let alive = true;
    setLoadingLog(true);
    gitApi
      .log(cwd, 30)
      .then((res) => {
        if (!alive) return;
        setCommits(res.commits);
        setLoadingLog(false);
      })
      .catch((error) => {
        if (!alive) return;
        toast(errorText(error), "error");
        setLoadingLog(false);
      });
    return () => {
      alive = false;
    };
  }, [cwd, logOpen, status?.repository, revision]);

  // Lookup sets for per-file / per-hunk action eligibility.
  const stagedSet = useMemo(() => new Set(status?.staged.map((f) => f.path) ?? []), [status]);
  const unstagedSet = useMemo(() => new Set(status?.unstaged.map((f) => f.path) ?? []), [status]);
  const untrackedSet = useMemo(() => new Set(status?.untracked.map((f) => f.path) ?? []), [status]);
  const conflictedSet = useMemo(() => new Set(status?.conflicted.map((f) => f.path) ?? []), [status]);

  const parsedPatches = useMemo(() => {
    if (!diffState.text.trim()) return [];
    try {
      return parsePatch(diffState.text);
    } catch {
      return [];
    }
  }, [diffState.text]);

  const totals = useMemo(() => {
    let added = 0;
    let removed = 0;
    for (const file of files) {
      added += file.added ?? 0;
      removed += file.removed ?? 0;
    }
    return { added, removed };
  }, [files]);

  // File-level actions
  const stagePaths = async (paths: string[], label?: string) => {
    if (!paths.length) return;
    const ok = await attempt(() => gitApi.stage(cwd, paths), label);
    if (ok) refresh();
  };

  const unstagePaths = async (paths: string[], label?: string) => {
    if (!paths.length) return;
    const ok = await attempt(() => gitApi.unstage(cwd, paths), label);
    if (ok) refresh();
  };

  const discardFile = async (entry: GitFileEntry) => {
    const isUntracked = entry.status === "?" || untrackedSet.has(entry.path);
    const question = isUntracked
      ? m("deleteUntrackedConfirm", { path: entry.path })
      : m("discardFileConfirm", { path: entry.path });
    if (!confirmAction(question)) return;
    const ok = await attempt(() => gitApi.discard(cwd, [entry.path]), m("discardedDone", { path: entry.path }));
    if (ok) refresh();
  };

  // Hunk-level actions
  const applyHunk = async (patch: StructuredPatch, hunk: StructuredPatchHunk, action: GitApplyAction, filePath: string) => {
    if (action === "discard" && !confirmAction(m("discardHunkConfirm", { path: filePath }))) {
      return;
    }
    const singlePatch = formatHunkPatch(patch, hunk);
    const ok = await attempt(
      () => gitApi.apply(cwd, action, singlePatch),
      m("hunkApplied", { path: filePath }),
    );
    if (ok) refresh();
  };

  // Commit / Push / Create PR
  const submitCommit = async () => {
    const message = commitMsg.trim();
    if (!message || committing) return;
    setCommitting(true);
    try {
      const res = await gitApi.commit(cwd, message, { all: commitAll, amend: commitAmend });
      setCommitMsg("");
      setCommitAmend(false);
      toast(m("committed", { short: res.short }));
      refresh();
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setCommitting(false);
    }
  };

  const handlePush = async () => {
    if (pushing || !status) return;
    setPushing(true);
    setPushOutput(null);
    try {
      const res = await gitApi.push(cwd, !status.upstream);
      if (res.ok) {
        toast(m("pushed"));
        refresh();
      } else {
        setPushOutput(res.output || "Push failed.");
      }
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setPushing(false);
    }
  };

  const openPrDialog = () => {
    const defaultTitle =
      (status?.branch && status.branch.replace(/[-_/]+/g, " ").trim()) ||
      commits[0]?.subject ||
      "";
    setPrTitle(defaultTitle);
    setPrBody("");
    setPrBase("");
    setPrDraft(false);
    setPrDialogOpen(true);
  };

  const handleCreatePr = async (event: FormEvent) => {
    event.preventDefault();
    if (!prTitle.trim() || creatingPr) return;
    setCreatingPr(true);
    try {
      const created = await gitApi.createPr(cwd, {
        title: prTitle.trim(),
        body: prBody,
        draft: prDraft,
        base: prBase || undefined,
      });
      setPrDialogOpen(false);
      toast(created.url ? `${m("prCreated")}: ${created.url}` : m("prCreated"));
      refresh();
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setCreatingPr(false);
    }
  };

  const openComment = (key: string, path: string, line: number | null, code: string) => {
    if (!onInsert || line === null) return;
    if (commentTarget?.key === key) {
      setCommentTarget(null);
      return;
    }
    setCommentTarget({ key, path, line, code });
    setCommentText("");
  };

  const submitComment = () => {
    if (!onInsert || !commentTarget || !commentText.trim()) return;
    const payload = `Regarding ${commentTarget.path}:${commentTarget.line}:\n> ${commentTarget.code}\n${commentText.trim()}`;
    onInsert(payload);
    toast(m("commentInserted", { ref: `${commentTarget.path}:${commentTarget.line}` }));
    setCommentTarget(null);
    setCommentText("");
  };

  // Determine which hunk actions are valid for the selected file in the current scope.
  const hunkCapabilities = useMemo(() => {
    if (!selectedFile || diffState.truncated || activeCommit || scope === "branch") {
      return { canStage: false, canUnstage: false, canDiscard: false, mixedHint: false };
    }
    const path = selectedFile.path;
    const isUntracked = selectedFile.status === "?" || untrackedSet.has(path);
    const inStaged = stagedSet.has(path);
    const inUnstaged = unstagedSet.has(path);
    if (scope === "unstaged") {
      return {
        canStage: true,
        canUnstage: false,
        canDiscard: !isUntracked,
        mixedHint: false,
      };
    }
    if (scope === "staged") {
      return { canStage: false, canUnstage: true, canDiscard: false, mixedHint: false };
    }
    // scope === "all": only safe for hunk apply when changes aren't split across index & worktree.
    if (inStaged && inUnstaged) {
      return { canStage: false, canUnstage: false, canDiscard: false, mixedHint: true };
    }
    if (inStaged) {
      return { canStage: false, canUnstage: true, canDiscard: false, mixedHint: false };
    }
    return {
      canStage: true,
      canUnstage: false,
      canDiscard: !isUntracked,
      mixedHint: false,
    };
  }, [selectedFile, diffState.truncated, activeCommit, scope, stagedSet, unstagedSet, untrackedSet]);

  if (loadingStatus && !status) {
    return (
      <div className="dock-review">
        <div className="dock-rev-empty">
          <p className="quiet">{m("loading")}</p>
        </div>
      </div>
    );
  }

  if (statusError) {
    return (
      <div className="dock-review">
        <div className="dock-rev-empty">
          <p className="inline-error">{statusError}</p>
          <Button kind="plain" onClick={refresh}>
            {m("refresh")}
          </Button>
        </div>
      </div>
    );
  }

  if (status && !status.repository) {
    return (
      <div className="dock-review">
        <div className="dock-rev-empty">
          <Empty
            action={
              <Button kind="plain" onClick={refresh}>
                {m("refresh")}
              </Button>
            }
          >
            {m("notRepo")}
          </Empty>
        </div>
      </div>
    );
  }

  const branchLabel = status?.branch
    ? status.branch
    : `${m("detached")}${status?.head ? ` · ${status.head.slice(0, 7)}` : ""}`;
  const stagedCount = status?.staged.length ?? 0;
  const stageablePaths = [
    ...(status?.unstaged.map((f) => f.path) ?? []),
    ...(status?.untracked.map((f) => f.path) ?? []),
    ...(status?.conflicted.map((f) => f.path) ?? []),
  ];
  const canCommit = Boolean(commitMsg.trim()) && (commitAll || commitAmend || stagedCount > 0);
  const pr = prState?.pr ?? null;

  return (
    <div className="dock-review">
      {/* Header: branch, ahead/behind, scopes, layout toggles */}
      <header className="dock-rev-head">
        <div className="dock-rev-top">
          <span className="dock-rev-branch" title={branchLabel}>
            <GitBranch size={13} strokeWidth={1.75} aria-hidden />
            <span>{branchLabel}</span>
            {status && (status.ahead || status.behind) ? (
              <span className="dock-rev-ab num">
                {status.ahead ? `↑${status.ahead}` : ""}
                {status.ahead && status.behind ? " " : ""}
                {status.behind ? `↓${status.behind}` : ""}
              </span>
            ) : null}
          </span>

          <div className="dock-rev-top-actions">
            <button
              type="button"
              className="btn btn-quiet"
              aria-pressed={logOpen}
              onClick={() => setLogOpen((open) => !open)}
            >
              <History size={13} strokeWidth={1.75} aria-hidden />
              {m("commits")}
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label={m("refresh")}
              title={m("refresh")}
              onClick={refresh}
            >
              <RefreshCw size={13} strokeWidth={1.75} />
            </button>
          </div>
        </div>

        <div className="dock-rev-controls">
          <Segmented<EditableScope>
            value={(activeCommit ? "" : scope) as EditableScope}
            label={m("scopeLabel")}
            options={[
              { value: "all", label: m("scopeAll") },
              { value: "unstaged", label: m("scopeUnstaged") },
              { value: "staged", label: m("scopeStaged") },
              ...(blocks ? [{ value: "last-turn" as const, label: m("scopeLastTurn") }] : []),
              { value: "branch", label: m("scopeBranch") },
            ]}
            onChange={(next) => {
              setActiveCommit(null);
              setScope(next);
            }}
          />

          <div className="dock-rev-view-tools">
            <Segmented<DiffMode>
              value={diffMode}
              label={m("viewLabel")}
              options={[
                { value: "unified", label: m("unified") },
                { value: "split", label: m("split") },
              ]}
              onChange={setDiffMode}
            />
            <button
              type="button"
              className="icon-btn"
              aria-pressed={wrap}
              aria-label={m("wrap")}
              title={m("wrap")}
              onClick={() => setWrap((value) => !value)}
            >
              <WrapText size={13} strokeWidth={1.75} />
            </button>
          </div>
        </div>

        {!activeCommit && scope === "branch" && (
          <div className="dock-rev-base">
            <span>{m("baseBranch")}</span>
            {branches.length > 0 ? (
              <Select
                value={customBase}
                label={m("baseBranch")}
                placeholder={resolvedBase ? `${resolvedBase} (auto)` : m("pickBase")}
                options={branches.map((branch) => ({
                  value: branch.name,
                  label: branch.name,
                }))}
                onChange={setCustomBase}
              />
            ) : resolvedBase ? (
              <Badge>{resolvedBase}</Badge>
            ) : null}
          </div>
        )}
      </header>

      {/* Active commit banner when inspecting a commit from the log */}
      {activeCommit && (
        <div className="dock-rev-commit-bar">
          <GitCommitHorizontal size={14} strokeWidth={1.75} aria-hidden />
          <span className="mono">{activeCommit.short}</span>
          <span className="dock-rev-commit-subject" title={activeCommit.subject}>
            {activeCommit.subject}
          </span>
          <Button kind="plain" onClick={() => setActiveCommit(null)}>
            <ArrowLeft size={12} strokeWidth={1.75} aria-hidden />
            {m("backToTree")}
          </Button>
        </div>
      )}

      {/* Collapsible recent commits drawer */}
      {logOpen && (
        <div className="dock-rev-log" role="region" aria-label={m("recentCommits")}>
          <div className="dock-rev-log-head">
            <span>{m("recentCommits")}</span>
            <button
              type="button"
              className="icon-btn"
              style={{ width: 22, height: 22 }}
              aria-label={m("cancel")}
              onClick={() => setLogOpen(false)}
            >
              <X size={13} strokeWidth={1.75} />
            </button>
          </div>
          {loadingLog ? (
            <p className="dock-rev-empty quiet">{m("loading")}</p>
          ) : commits.length === 0 ? (
            <p className="dock-rev-empty quiet">{m("noCommits")}</p>
          ) : (
            commits.map((entry) => (
              <button
                key={entry.sha}
                type="button"
                className="dock-rev-log-row"
                aria-current={activeCommit?.sha === entry.sha ? "true" : undefined}
                onClick={() => {
                  setActiveCommit(entry);
                  setLogOpen(false);
                }}
              >
                <span className="dock-rev-log-sha">{entry.short}</span>
                <span className="dock-rev-log-main">
                  <span className="dock-rev-log-subject">{entry.subject}</span>
                  <span className="dock-rev-log-author">{entry.author}</span>
                </span>
                <span className="dock-rev-log-time num">{formatUnixAge(entry.time, lang)}</span>
              </button>
            ))
          )}
        </div>
      )}

      {/* Main changed-files + diff area */}
      <div className="dock-rev-main">
        {/* Changed files list */}
        <section className="dock-rev-files" data-collapsed={filesCollapsed || undefined}>
          <div className="dock-rev-files-head">
            <button
              type="button"
              className="dock-rev-files-toggle"
              aria-expanded={!filesCollapsed}
              onClick={() => setFilesCollapsed((value) => !value)}
            >
              {filesCollapsed ? (
                <ChevronRight size={13} strokeWidth={1.75} aria-hidden />
              ) : (
                <ChevronDown size={13} strokeWidth={1.75} aria-hidden />
              )}
              <span>
                {files.length === 1 ? m("oneFile") : m("filesTitle", { count: files.length })}
              </span>
            </button>

            <div className="dock-rev-files-bulk">
              {files.length > 0 && (
                <span className="dock-rev-files-stats num">
                  <span className="plus">+{totals.added}</span>
                  <span className="minus">−{totals.removed}</span>
                </span>
              )}
              {!activeCommit && (scope === "unstaged" || scope === "all") && stageablePaths.length > 0 && (
                <Button kind="quiet" onClick={() => void stagePaths(stageablePaths)}>
                  {m("stageAll")}
                </Button>
              )}
              {!activeCommit && scope === "staged" && stagedCount > 0 && (
                <Button
                  kind="quiet"
                  onClick={() => void unstagePaths(status?.staged.map((f) => f.path) ?? [])}
                >
                  {m("unstageAll")}
                </Button>
              )}
            </div>
          </div>

          {!filesCollapsed && (
            <div className="dock-rev-files-list">
              {loadingChanges && files.length === 0 ? (
                <div className="dock-rev-empty">
                  <p className="quiet">{m("loading")}</p>
                </div>
              ) : changesError ? (
                <div className="dock-rev-empty">
                  <p className="inline-error">{changesError}</p>
                </div>
              ) : files.length === 0 ? (
                <div className="dock-rev-empty">
                  <p className="quiet">{m("noChanges")}</p>
                </div>
              ) : (
                <>
                  {files.map((entry) => {
                    const isSelected =
                      selectedFile?.path === entry.path && selectedFile?.old_path === entry.old_path;
                    const readOnlyScope = Boolean(activeCommit) || scope === "branch";
                    const canStage =
                      !readOnlyScope &&
                      (scope === "unstaged" ||
                        unstagedSet.has(entry.path) ||
                        untrackedSet.has(entry.path) ||
                        conflictedSet.has(entry.path));
                    const canUnstage =
                      !readOnlyScope && (scope === "staged" || stagedSet.has(entry.path));
                    const canDiscard =
                      !readOnlyScope &&
                      (scope === "unstaged" ||
                        unstagedSet.has(entry.path) ||
                        untrackedSet.has(entry.path));
                    return (
                      <div
                        key={`${entry.old_path ?? ""}:${entry.path}`}
                        className="dock-rev-file"
                        data-selected={isSelected || undefined}
                      >
                        <button
                          type="button"
                          className="dock-rev-file-pick"
                          onClick={() => setSelectedFile(entry)}
                        >
                          <span className="dock-rev-status" data-code={entry.status}>
                            {entry.status}
                          </span>
                          <TailPath
                            path={entry.old_path ? `${entry.old_path} → ${entry.path}` : entry.path}
                          />
                          <span className="dock-rev-counts num">
                            {entry.added !== null && <span className="plus">+{entry.added}</span>}
                            {entry.removed !== null && <span className="minus">−{entry.removed}</span>}
                          </span>
                        </button>

                        {!readOnlyScope && (
                          <div className="dock-rev-file-ops">
                            {canStage && (
                              <button
                                type="button"
                                className="icon-btn"
                                aria-label={m("stageFile")}
                                title={m("stageFile")}
                                onClick={() =>
                                  void stagePaths([entry.path], m("stagedDone", { path: entry.path }))
                                }
                              >
                                <Plus size={13} strokeWidth={1.75} />
                              </button>
                            )}
                            {canUnstage && (
                              <button
                                type="button"
                                className="icon-btn"
                                aria-label={m("unstageFile")}
                                title={m("unstageFile")}
                                onClick={() =>
                                  void unstagePaths(
                                    [entry.path],
                                    m("unstagedDone", { path: entry.path }),
                                  )
                                }
                              >
                                <Minus size={13} strokeWidth={1.75} />
                              </button>
                            )}
                            {canDiscard && (
                              <button
                                type="button"
                                className="icon-btn"
                                data-danger
                                aria-label={m("discardFile")}
                                title={m("discardFile")}
                                onClick={() => void discardFile(entry)}
                              >
                                <RotateCcw size={12} strokeWidth={1.75} />
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                  {filesTruncated && (
                    <p className="dock-rev-empty quiet">
                      {m("truncatedFiles", { count: files.length })}
                    </p>
                  )}
                </>
              )}
            </div>
          )}
        </section>

        {/* Diff pane */}
        <section className="dock-rev-diff-pane">
          {!selectedFile ? (
            <div className="dock-rev-empty">
              <Empty>{files.length ? m("selectFile") : m("noChanges")}</Empty>
            </div>
          ) : (
            <>
              <header className="dock-rev-diff-head">
                <div className="dock-rev-diff-path">
                  <span className="dock-rev-status" data-code={selectedFile.status}>
                    {selectedFile.status}
                  </span>
                  <TailPath
                    path={
                      selectedFile.old_path
                        ? `${selectedFile.old_path} → ${selectedFile.path}`
                        : selectedFile.path
                    }
                  />
                </div>
                {onInsert && (
                  <span className="quiet" style={{ fontSize: "var(--text-xs)" }}>
                    {m("commentHint")}
                  </span>
                )}
              </header>

              {diffState.truncated && <p className="dock-rev-notice">{m("diffTruncated")}</p>}
              {diffState.lossy && <p className="dock-rev-notice">{m("diffLossy")}</p>}
              {hunkCapabilities.mixedHint && (
                <p className="dock-rev-notice">{m("mixedHunkHint")}</p>
              )}

              <div className="dock-rev-diff-scroll">
                {diffState.loading && !diffState.text ? (
                  <div className="dock-rev-empty">
                    <p className="quiet">{m("loading")}</p>
                  </div>
                ) : diffState.error ? (
                  <div className="dock-rev-empty">
                    <p className="inline-error">{diffState.error}</p>
                  </div>
                ) : parsedPatches.length === 0 ||
                  parsedPatches.every((patch) => patch.hunks.length === 0) ? (
                  <div className="dock-rev-empty">
                    <p className="quiet">{m("noDiff")}</p>
                  </div>
                ) : (
                  parsedPatches.map((patch, patchIndex) => {
                    const patchPath = cleanPatchPath(patch, selectedFile.path);
                    const language = languageOf(patchPath);
                    return (
                      <div key={`${patchPath}:${patchIndex}`}>
                        {patch.hunks.map((hunk, hunkIndex) => {
                          const hunkLines = expandHunkLines(hunk);
                          const splitRows = diffMode === "split" ? buildSplitRows(hunkLines) : [];
                          return (
                            <div key={hunkIndex} className="dock-rev-hunk">
                              <div className="dock-rev-hunk-head">
                                <span>{hunkHeading(hunk)}</span>
                                <div className="dock-rev-hunk-actions">
                                  {hunkCapabilities.canStage && !patch.isBinary && (
                                    <Button
                                      kind="plain"
                                      onClick={() => void applyHunk(patch, hunk, "stage", patchPath)}
                                    >
                                      {m("stageHunk")}
                                    </Button>
                                  )}
                                  {hunkCapabilities.canUnstage && !patch.isBinary && (
                                    <Button
                                      kind="plain"
                                      onClick={() => void applyHunk(patch, hunk, "unstage", patchPath)}
                                    >
                                      {m("unstageHunk")}
                                    </Button>
                                  )}
                                  {hunkCapabilities.canDiscard && !patch.isBinary && (
                                    <Button
                                      kind="danger"
                                      onClick={() => void applyHunk(patch, hunk, "discard", patchPath)}
                                    >
                                      {m("discardHunk")}
                                    </Button>
                                  )}
                                </div>
                              </div>

                              {diffMode === "unified" ? (
                                <div className="dock-udiff" data-wrap={wrap || undefined}>
                                  {hunkLines.map((line, lineIndex) => {
                                    if (line.kind === "meta") {
                                      return (
                                        <div key={lineIndex} className="dock-diff-meta">
                                          {line.text}
                                        </div>
                                      );
                                    }
                                    const key = `u:${patchIndex}:${hunkIndex}:${lineIndex}`;
                                    const targetLine = line.newLine ?? line.oldLine;
                                    const isCommenting = commentTarget?.key === key;
                                    return (
                                      <div
                                        key={lineIndex}
                                        className="dock-udiff-row"
                                        data-kind={line.kind}
                                        data-commenting={isCommenting || undefined}
                                      >
                                        <span className="dock-diff-ln">{line.oldLine ?? ""}</span>
                                        <span className="dock-diff-ln">{line.newLine ?? ""}</span>
                                        <span className="dock-diff-sign" aria-hidden>
                                          {line.kind === "add" ? "+" : line.kind === "del" ? "−" : " "}
                                        </span>
                                        <code
                                          className="dock-diff-code"
                                          role={onInsert ? "button" : undefined}
                                          tabIndex={onInsert ? 0 : undefined}
                                          onClick={() => openComment(key, patchPath, targetLine, line.text)}
                                          onKeyDown={(event) => {
                                            if (event.key === "Enter" || event.key === " ") {
                                              event.preventDefault();
                                              openComment(key, patchPath, targetLine, line.text);
                                            }
                                          }}
                                          dangerouslySetInnerHTML={{
                                            __html: highlight(line.text, language) || " ",
                                          }}
                                        />
                                        {isCommenting && commentTarget && (
                                          <InlineCommentForm
                                            target={commentTarget}
                                            value={commentText}
                                            onChange={setCommentText}
                                            onCancel={() => setCommentTarget(null)}
                                            onSubmit={submitComment}
                                          />
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              ) : (
                                <div className="dock-sdiff" data-wrap={wrap || undefined}>
                                  {splitRows.map((row, rowIndex) => {
                                    if (row.meta) {
                                      return (
                                        <div key={rowIndex} className="dock-diff-meta">
                                          {row.meta}
                                        </div>
                                      );
                                    }
                                    const leftKey = `sl:${patchIndex}:${hunkIndex}:${rowIndex}`;
                                    const rightKey = `sr:${patchIndex}:${hunkIndex}:${rowIndex}`;
                                    const activeHere =
                                      commentTarget?.key === leftKey || commentTarget?.key === rightKey;
                                    return (
                                      <SplitDiffRow
                                        key={rowIndex}
                                        row={row}
                                        language={language}
                                        clickable={Boolean(onInsert)}
                                        onPickLeft={() =>
                                          row.left &&
                                          openComment(
                                            leftKey,
                                            patchPath,
                                            row.left.oldLine ?? row.left.newLine,
                                            row.left.text,
                                          )
                                        }
                                        onPickRight={() =>
                                          row.right &&
                                          openComment(
                                            rightKey,
                                            patchPath,
                                            row.right.newLine ?? row.right.oldLine,
                                            row.right.text,
                                          )
                                        }
                                        comment={
                                          activeHere && commentTarget ? (
                                            <InlineCommentForm
                                              target={commentTarget}
                                              value={commentText}
                                              onChange={setCommentText}
                                              onCancel={() => setCommentTarget(null)}
                                              onSubmit={submitComment}
                                            />
                                          ) : null
                                        }
                                      />
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}
        </section>
      </div>

      {/* Collapsible Commit / Push / PR bar */}
      <footer className="dock-rev-foot">
        <div className="dock-rev-foot-bar">
          <button
            type="button"
            className="dock-rev-commit-toggle"
            aria-expanded={commitOpen}
            onClick={() => setCommitOpen((open) => !open)}
          >
            {commitOpen ? (
              <ChevronDown size={14} strokeWidth={1.75} aria-hidden />
            ) : (
              <ChevronRight size={14} strokeWidth={1.75} aria-hidden />
            )}
            <span>
              {stagedCount > 0
                ? m("commitHeaderStaged", { count: stagedCount })
                : m("commitHeader")}
            </span>
          </button>

          <div className="dock-rev-foot-right">
            <Button kind="plain" busy={pushing} onClick={() => void handlePush()}>
              <Upload size={12} strokeWidth={1.75} aria-hidden />
              {status?.upstream ? m("push") : m("publish")}
            </Button>

            {pr ? (
              <a
                className="dock-rev-pr-link"
                href={pr.url}
                target="_blank"
                rel="noreferrer noopener"
                title={pr.title}
              >
                <GitPullRequest size={12} strokeWidth={1.75} aria-hidden />
                <span>#{pr.number}</span>
                <span>{pr.draft ? m("prDraft") : pr.state}</span>
                {pr.checks && (
                  <span className="dock-rev-pr-checks" data-state={pr.checks.state}>
                    {pr.checks.state === "failing"
                      ? m("checksFailing", { failed: pr.checks.failed })
                      : pr.checks.state === "pending"
                        ? m("checksPending", { pending: pr.checks.pending })
                        : m("checksPassing", {
                            passed: pr.checks.passed,
                            total: pr.checks.total,
                          })}
                  </span>
                )}
                <ExternalLink size={11} strokeWidth={1.75} aria-hidden />
              </a>
            ) : prState?.available ? (
              <Button kind="plain" onClick={openPrDialog}>
                <GitPullRequest size={12} strokeWidth={1.75} aria-hidden />
                {m("prCreate")}
              </Button>
            ) : prState?.reason ? (
              <Badge tone="off" title={prState.reason}>
                PR
              </Badge>
            ) : null}
          </div>
        </div>

        {pushOutput && <pre className="dock-rev-push-out">{pushOutput}</pre>}

        {commitOpen && (
          <div className="dock-rev-commit-form">
            <textarea
              value={commitMsg}
              placeholder={m("commitPlaceholder")}
              aria-label={m("commitHeader")}
              onChange={(event) => setCommitMsg(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && canCommit) {
                  event.preventDefault();
                  void submitCommit();
                }
              }}
            />
            <div className="dock-rev-commit-opts">
              <div className="dock-rev-checks">
                <label className="check">
                  <input
                    type="checkbox"
                    checked={commitAll}
                    onChange={(event) => setCommitAll(event.target.checked)}
                  />
                  <span>{m("commitAll")}</span>
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={commitAmend}
                    onChange={(event) => setCommitAmend(event.target.checked)}
                  />
                  <span>{m("commitAmend")}</span>
                </label>
              </div>
              <Button
                kind="plain"
                busy={generatingCommit}
                disabled={generatingCommit || committing}
                onClick={() => {
                  setGeneratingCommit(true);
                  void gitApi
                    .generateMessage(cwd, { kind: "commit", scope: commitAll ? "all" : "staged" })
                    .then((res) => {
                      setCommitMsg(res.message);
                      toast(m("generated"));
                    })
                    .catch((error) => toast(errorText(error), "error"))
                    .finally(() => setGeneratingCommit(false));
                }}
              >
                <Sparkles size={12} strokeWidth={1.75} aria-hidden />
                {m(generatingCommit ? "generating" : "generateCommit")}
              </Button>
              <Button
                kind="decide"
                busy={committing}
                disabled={!canCommit}
                onClick={() => void submitCommit()}
              >
                {m("commitButton")}
              </Button>
            </div>
          </div>
        )}
      </footer>

      {/* Create Pull Request dialog */}
      {prDialogOpen && (
        <Dialog
          title={m("prDialogTitle")}
          detail={status?.branch ?? undefined}
          onClose={() => setPrDialogOpen(false)}
          footer={
            <>
              <Button
                kind="plain"
                busy={generatingPr}
                disabled={generatingPr || creatingPr}
                onClick={() => {
                  setGeneratingPr(true);
                  void gitApi
                    .generateMessage(cwd, { kind: "pr", base: prBase || undefined })
                    .then((res) => {
                      if (res.title) setPrTitle(res.title);
                      if (res.body) setPrBody(res.body);
                      toast(m("generated"));
                    })
                    .catch((error) => toast(errorText(error), "error"))
                    .finally(() => setGeneratingPr(false));
                }}
              >
                <Sparkles size={12} strokeWidth={1.75} aria-hidden />
                {m(generatingPr ? "generating" : "generatePr")}
              </Button>
              <Button kind="plain" disabled={creatingPr} onClick={() => setPrDialogOpen(false)}>
                {m("cancel")}
              </Button>
              <Button
                kind="decide"
                busy={creatingPr}
                disabled={!prTitle.trim()}
                onClick={() => prFormRef.current?.requestSubmit()}
              >
                {m("prCreate")}
              </Button>
            </>
          }
        >
          <form ref={prFormRef} onSubmit={(event) => void handleCreatePr(event)} style={{ display: "grid", gap: "var(--space-3)" }}>
            <Field label={m("prTitleLabel")}>
              <TextInput
                value={prTitle}
                live
                autoFocus
                placeholder={m("prTitlePlaceholder")}
                label={m("prTitleLabel")}
                onCommit={setPrTitle}
              />
            </Field>
            <Field label={m("prBodyLabel")}>
              <TextArea
                value={prBody}
                live
                rows={5}
                placeholder={m("prBodyPlaceholder")}
                label={m("prBodyLabel")}
                onCommit={setPrBody}
              />
            </Field>
            <Field label={m("prBaseLabel")}>
              <Select
                value={prBase}
                label={m("prBaseLabel")}
                placeholder={m("prBaseAuto")}
                options={branches.map((branch) => ({ value: branch.name, label: branch.name }))}
                onChange={setPrBase}
              />
            </Field>
            <label className="check">
              <Toggle checked={prDraft} onChange={setPrDraft} label={m("prDraftLabel")} />
              <span>{m("prDraftLabel")}</span>
            </label>
          </form>
        </Dialog>
      )}
    </div>
  );
}

function SplitDiffRow({
  row,
  language,
  clickable,
  onPickLeft,
  onPickRight,
  comment,
}: {
  row: SplitRow;
  language: string;
  clickable: boolean;
  onPickLeft: () => void;
  onPickRight: () => void;
  comment: ReactNode;
}) {
  return (
    <>
      <div className="dock-sdiff-cell" data-kind={row.left ? row.left.kind : "empty"}>
        <span className="dock-diff-ln">{row.left?.oldLine ?? ""}</span>
        <span className="dock-diff-sign" aria-hidden>
          {row.left?.kind === "del" ? "−" : " "}
        </span>
        {row.left ? (
          <code
            className="dock-diff-code"
            role={clickable ? "button" : undefined}
            tabIndex={clickable ? 0 : undefined}
            onClick={onPickLeft}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onPickLeft();
              }
            }}
            dangerouslySetInnerHTML={{ __html: highlight(row.left.text, language) || " " }}
          />
        ) : (
          <span />
        )}
      </div>

      <div className="dock-sdiff-cell" data-kind={row.right ? row.right.kind : "empty"}>
        <span className="dock-diff-ln">{row.right?.newLine ?? ""}</span>
        <span className="dock-diff-sign" aria-hidden>
          {row.right?.kind === "add" ? "+" : " "}
        </span>
        {row.right ? (
          <code
            className="dock-diff-code"
            role={clickable ? "button" : undefined}
            tabIndex={clickable ? 0 : undefined}
            onClick={onPickRight}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onPickRight();
              }
            }}
            dangerouslySetInnerHTML={{ __html: highlight(row.right.text, language) || " " }}
          />
        ) : (
          <span />
        )}
      </div>
      {comment}
    </>
  );
}

function InlineCommentForm({
  target,
  value,
  onChange,
  onCancel,
  onSubmit,
}: {
  target: CommentTarget;
  value: string;
  onChange: (next: string) => void;
  onCancel: () => void;
  onSubmit: () => void;
}) {
  useLang();
  return (
    <div className="dock-comment-box">
      <div className="dock-comment-head">
        <span>
          {m("commentTitle")} · <span className="mono">{target.path}:{target.line}</span>
        </span>
        <button
          type="button"
          className="icon-btn"
          style={{ width: 22, height: 22 }}
          aria-label={m("cancel")}
          onClick={onCancel}
        >
          <X size={13} strokeWidth={1.75} />
        </button>
      </div>
      <textarea
        value={value}
        autoFocus
        placeholder={m("commentPlaceholder")}
        aria-label={m("commentTitle")}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            onCancel();
          } else if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && value.trim()) {
            event.preventDefault();
            onSubmit();
          }
        }}
      />
      <div className="dock-comment-foot">
        <Button kind="quiet" onClick={onCancel}>
          {m("cancel")}
        </Button>
        <Button kind="plain" disabled={!value.trim()} onClick={onSubmit}>
          {m("commentSend")}
        </Button>
      </div>
    </div>
  );
}
