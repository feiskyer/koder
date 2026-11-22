// Project file browser, search/grep panel, and inline viewer/editor for the side dock.

import {
  ArrowLeft,
  AtSign,
  Check,
  ChevronRight,
  Copy,
  ExternalLink,
  Eye,
  EyeOff,
  File,
  FileCode2,
  FileImage,
  FileJson,
  FileText,
  Folder,
  FolderOpen,
  Pencil,
  RefreshCw,
  Search,
  WrapText,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { ApiError, errorText } from "../../core/http";
import { highlight, languageOf } from "../../core/markdown";
import { defineMessages, useLang } from "../../i18n";
import { TailPath } from "../../ui/Inline";
import { Markdown } from "../../ui/Markdown";
import { Badge, Button, Empty, Segmented, confirmAction, toast } from "../../ui/form";
import {
  workspaceApi,
  type GrepMatch,
  type SearchMatch,
  type TreeEntry,
  type WorkspaceFile,
} from "./workspaceApi";
import "../../styles/dock-files.css";

const m = defineMessages(
  {
    searchFiles: "Filter files…",
    searchContent: "Search in files…",
    modeFiles: "Files",
    modeGrep: "Grep",
    searchMode: "Search mode",
    showHidden: "Show hidden files",
    hideHidden: "Hide hidden files",
    refresh: "Refresh",
    clearSearch: "Clear search",
    emptyFolder: "This folder has no visible files.",
    noMatches: "No files match “{query}”.",
    noGrepMatches: "No lines match “{query}”.",
    grepUnavailable: "Content search needs ripgrep (rg) or git installed on this machine.",
    truncatedTree: "Showing the first {count} entries.",
    truncatedResults: "Showing the first {count} results.",
    selectHint: "Choose a file from the tree to read or edit it.",
    back: "Back to files",
    insertPath: "Insert @{path}",
    insertLine: "Insert @{path}:L{line} into composer",
    inserted: "Inserted {ref}",
    copy: "Copy contents",
    copied: "Copied",
    wrap: "Wrap lines",
    edit: "Edit",
    save: "Save",
    cancel: "Cancel",
    revert: "Revert",
    saved: "Saved {path}",
    modified: "Unsaved",
    rendered: "Rendered",
    source: "Source",
    preview: "Preview",
    zoomIn: "Actual size",
    zoomOut: "Fit to pane",
    openRaw: "Open in new tab",
    binaryInfo: "Binary file ({size}). Inline preview is only available for text, images and PDFs.",
    truncatedFile: "Only the first 1 MB is shown. Editing is disabled so the rest of the file is not lost.",
    discardDraft: "Discard unsaved edits to {path}?",
    conflictReload: "Reload from disk",
    conflictOverwrite: "Overwrite file",
    overwriteConfirm: "Overwrite {path} on disk with your version? External changes will be lost.",
    lines: "{count} lines",
    loading: "Loading…",
    treeLabel: "Project files",
  },
  {
    searchFiles: "搜索文件名…",
    searchContent: "搜索文件内容…",
    modeFiles: "文件",
    modeGrep: "内容",
    searchMode: "搜索模式",
    showHidden: "显示隐藏文件",
    hideHidden: "隐藏点文件",
    refresh: "刷新",
    clearSearch: "清空搜索",
    emptyFolder: "此目录下没有可见文件。",
    noMatches: "没有匹配“{query}”的文件。",
    noGrepMatches: "没有匹配“{query}”的内容。",
    grepUnavailable: "内容搜索需要在本机安装 ripgrep (rg) 或 git。",
    truncatedTree: "仅显示前 {count} 项。",
    truncatedResults: "仅显示前 {count} 条结果。",
    selectHint: "从左侧文件树选择一个文件以查看或编辑。",
    back: "返回文件列表",
    insertPath: "插入 @{path}",
    insertLine: "将 @{path}:L{line} 插入输入框",
    inserted: "已插入 {ref}",
    copy: "复制内容",
    copied: "已复制",
    wrap: "自动换行",
    edit: "编辑",
    save: "保存",
    cancel: "取消",
    revert: "还原",
    saved: "已保存 {path}",
    modified: "未保存",
    rendered: "渲染",
    source: "源码",
    preview: "预览",
    zoomIn: "原始尺寸",
    zoomOut: "适应面板",
    openRaw: "在新标签页打开",
    binaryInfo: "二进制文件（{size}）。仅支持文本、图片和 PDF 的内联预览。",
    truncatedFile: "仅显示前 1 MB，已禁用编辑以免截断文件剩余部分。",
    discardDraft: "放弃对 {path} 未保存的修改？",
    conflictReload: "从磁盘重新加载",
    conflictOverwrite: "覆盖写入",
    overwriteConfirm: "用你的版本覆盖磁盘上的 {path}？外部修改将会丢失。",
    lines: "{count} 行",
    loading: "加载中…",
    treeLabel: "项目文件",
  },
);

type SearchMode = "files" | "grep";

interface DirState {
  entries: TreeEntry[];
  truncated: boolean;
  loading: boolean;
  error: string | null;
}

interface VisibleRow {
  entry: TreeEntry;
  depth: number;
  parentPath: string;
}

const HIGHLIGHT_LINE_CAP = 3500;
const CODE_EXTENSIONS = new Set([
  "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "pyi", "rs", "go", "rb", "java",
  "kt", "swift", "c", "cc", "cpp", "h", "hpp", "cs", "php", "sh", "bash", "zsh",
  "css", "scss", "less", "html", "htm", "xml", "sql", "lua", "vue", "svelte",
]);
const IMAGE_EXTENSIONS = new Set([
  "png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "avif", "svg",
]);
const JSON_EXTENSIONS = new Set(["json", "jsonc", "yaml", "yml", "toml", "ini"]);

function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fileIcon(name: string): ReactNode {
  const ext = name.split(".").pop()?.toLowerCase() ?? "";
  if (IMAGE_EXTENSIONS.has(ext)) return <FileImage size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />;
  if (JSON_EXTENSIONS.has(ext)) return <FileJson size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />;
  if (CODE_EXTENSIONS.has(ext)) return <FileCode2 size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />;
  if (ext === "md" || ext === "markdown" || ext === "mdx" || ext === "txt") {
    return <FileText size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />;
  }
  return <File size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />;
}

function highlightPositions(text: string, positions: number[]): ReactNode[] {
  if (!positions.length) return [text];
  const marks = new Set(positions);
  const parts: ReactNode[] = [];
  let index = 0;
  while (index < text.length) {
    const hit = marks.has(index);
    let end = index + 1;
    while (end < text.length && marks.has(end) === hit) end += 1;
    parts.push(
      hit ? (
        <mark key={index} className="dock-hit">
          {text.slice(index, end)}
        </mark>
      ) : (
        <span key={index}>{text.slice(index, end)}</span>
      ),
    );
    index = end;
  }
  return parts;
}

function highlightSpan(text: string, start: number, end: number): ReactNode {
  if (end <= start || start < 0 || start >= text.length) return text;
  const clampedEnd = Math.min(text.length, end);
  return (
    <>
      {text.slice(0, start)}
      <mark className="dock-hit">{text.slice(start, clampedEnd)}</mark>
      {text.slice(clampedEnd)}
    </>
  );
}

export interface FileTarget {
  path: string;
  line?: number;
  nonce: number;
}

export function Files({
  cwd,
  onInsert,
  targetFile,
}: {
  cwd: string;
  onInsert?: (text: string) => void;
  targetFile?: FileTarget | null;
}) {
  useLang();

  // Tree state
  const [dirs, setDirs] = useState<Record<string, DirState>>({});
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [showHidden, setShowHidden] = useState(false);
  const [focusedPath, setFocusedPath] = useState<string | null>(null);
  const treeRef = useRef<HTMLDivElement>(null);

  // Search / grep state
  const [searchMode, setSearchMode] = useState<SearchMode>("files");
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [fileHits, setFileHits] = useState<{ matches: SearchMatch[]; truncated: boolean } | null>(null);
  const [grepHits, setGrepHits] = useState<{
    matches: GrepMatch[];
    truncated: boolean;
    unavailable?: boolean;
  } | null>(null);
  const searchTurn = useRef(0);

  // File viewer / editor state
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [jumpLine, setJumpLine] = useState<number | null>(null);
  const [fileState, setFileState] = useState<{
    file: WorkspaceFile | null;
    loading: boolean;
    error: string | null;
  }>({ file: null, loading: false, error: null });
  const fileTurn = useRef(0);
  const viewerRef = useRef<HTMLDivElement>(null);
  const lastTargetNonce = useRef<number | null>(null);

  const [wrap, setWrap] = useState(false);
  const [copied, setCopied] = useState(false);
  const [imageZoom, setImageZoom] = useState(false);
  const [previewMode, setPreviewMode] = useState<"rendered" | "source">("rendered");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [conflict, setConflict] = useState<string | null>(null);

  const isDirty = editing && fileState.file !== null && draft !== (fileState.file.text ?? "");

  const loadDir = useCallback(
    async (dirPath: string) => {
      setDirs((prev) => ({
        ...prev,
        [dirPath]: {
          entries: prev[dirPath]?.entries ?? [],
          truncated: prev[dirPath]?.truncated ?? false,
          loading: true,
          error: null,
        },
      }));
      try {
        const res = await workspaceApi.tree(cwd, dirPath);
        setDirs((prev) => ({
          ...prev,
          [dirPath]: {
            entries: res.entries,
            truncated: res.truncated,
            loading: false,
            error: null,
          },
        }));
      } catch (error) {
        setDirs((prev) => ({
          ...prev,
          [dirPath]: {
            entries: prev[dirPath]?.entries ?? [],
            truncated: false,
            loading: false,
            error: errorText(error),
          },
        }));
      }
    },
    [cwd],
  );

  // Reset tree and active file when project directory changes.
  useEffect(() => {
    setDirs({});
    setExpanded(new Set());
    setSelectedPath(null);
    setJumpLine(null);
    setFileState({ file: null, loading: false, error: null });
    setEditing(false);
    setConflict(null);
    setFileHits(null);
    setGrepHits(null);
    void loadDir("");
  }, [cwd, loadDir]);

  const loadFile = useCallback(
    async (path: string, line: number | null = null) => {
      const mine = ++fileTurn.current;
      setSelectedPath(path);
      setJumpLine(line);
      setEditing(false);
      setConflict(null);
      setImageZoom(false);
      setFileState((prev) => ({
        file: prev.file?.path === path ? prev.file : null,
        loading: true,
        error: null,
      }));
      try {
        const loaded = await workspaceApi.file(cwd, path);
        if (mine !== fileTurn.current) return;
        setFileState({ file: loaded, loading: false, error: null });
        setDraft(loaded.text ?? "");
        const isMarkdown = loaded.kind === "text" && loaded.language === "markdown";
        const isSvg = loaded.kind === "image" && loaded.text !== undefined;
        // Jumping to a specific grep line opens source view directly so the line can scroll into view.
        setPreviewMode(line === null && (isMarkdown || isSvg) ? "rendered" : "source");
      } catch (error) {
        if (mine !== fileTurn.current) return;
        setFileState({ file: null, loading: false, error: errorText(error) });
      }
    },
    [cwd],
  );

  const openFile = useCallback(
    (path: string, line: number | null = null) => {
      if (isDirty && selectedPath && !confirmAction(m("discardDraft", { path: selectedPath }))) {
        return;
      }
      void loadFile(path, line);
    },
    [isDirty, selectedPath, loadFile],
  );

  // Open file jumped to from a transcript path:line reference or turn-changes card.
  useEffect(() => {
    if (!targetFile || targetFile.nonce === lastTargetNonce.current) return;
    lastTargetNonce.current = targetFile.nonce;
    void loadFile(targetFile.path, targetFile.line ?? null);
  }, [targetFile, loadFile]);

  // Scroll highlighted grep line into view once loaded.
  useEffect(() => {
    if (!jumpLine || !viewerRef.current || fileState.loading || editing) return;
    const target = viewerRef.current.querySelector<HTMLElement>(`[data-line="${jumpLine}"]`);
    target?.scrollIntoView({ block: "center" });
  }, [jumpLine, fileState.file, fileState.loading, editing, previewMode]);

  // Debounced filename search or content grep.
  const runSearch = useCallback(
    async (term: string, mode: SearchMode) => {
      const trimmed = term.trim();
      const mine = ++searchTurn.current;
      if (!trimmed) {
        setSearching(false);
        setSearchError(null);
        setFileHits(null);
        setGrepHits(null);
        return;
      }
      setSearching(true);
      setSearchError(null);
      try {
        if (mode === "files") {
          const res = await workspaceApi.search(cwd, trimmed);
          if (mine !== searchTurn.current) return;
          setFileHits({ matches: res.matches, truncated: res.truncated });
          setGrepHits(null);
        } else {
          const res = await workspaceApi.grep(cwd, trimmed);
          if (mine !== searchTurn.current) return;
          setGrepHits({
            matches: res.matches,
            truncated: res.truncated,
            unavailable: res.unavailable,
          });
          setFileHits(null);
        }
      } catch (error) {
        if (mine !== searchTurn.current) return;
        setSearchError(errorText(error));
      } finally {
        if (mine === searchTurn.current) setSearching(false);
      }
    },
    [cwd],
  );

  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      searchTurn.current += 1;
      setSearching(false);
      setSearchError(null);
      setFileHits(null);
      setGrepHits(null);
      return;
    }
    const timer = window.setTimeout(() => {
      void runSearch(trimmed, searchMode);
    }, 200);
    return () => window.clearTimeout(timer);
  }, [query, searchMode, runSearch]);

  const toggleDir = useCallback(
    (dirPath: string) => {
      setExpanded((prev) => {
        const next = new Set(prev);
        if (next.has(dirPath)) {
          next.delete(dirPath);
        } else {
          next.add(dirPath);
          if (!dirs[dirPath]) void loadDir(dirPath);
        }
        return next;
      });
    },
    [dirs, loadDir],
  );

  const handleRefresh = useCallback(() => {
    void loadDir("");
    for (const dirPath of expanded) {
      void loadDir(dirPath);
    }
    if (query.trim()) {
      void runSearch(query, searchMode);
    }
    if (selectedPath && !isDirty) {
      void loadFile(selectedPath, jumpLine);
    }
  }, [loadDir, expanded, query, runSearch, searchMode, selectedPath, isDirty, loadFile, jumpLine]);

  // Flatten visible tree rows for rendering and keyboard navigation.
  const visibleRows = useMemo(() => {
    const rows: VisibleRow[] = [];
    const walk = (dirPath: string, depth: number) => {
      const state = dirs[dirPath];
      if (!state) return;
      for (const entry of state.entries) {
        if (!showHidden && entry.name.startsWith(".")) continue;
        rows.push({ entry, depth, parentPath: dirPath });
        if (entry.kind === "dir" && expanded.has(entry.path)) {
          walk(entry.path, depth + 1);
        }
      }
    };
    walk("", 0);
    return rows;
  }, [dirs, expanded, showHidden]);

  const focusRow = (path: string) => {
    setFocusedPath(path);
    const button = treeRef.current?.querySelector<HTMLButtonElement>(
      `[data-tree-path="${CSS.escape(path)}"]`,
    );
    button?.focus();
  };

  const handleTreeKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!visibleRows.length) return;
    const currentIndex = visibleRows.findIndex(
      (row) => row.entry.path === (focusedPath ?? selectedPath),
    );
    const index = currentIndex >= 0 ? currentIndex : 0;
    const current = visibleRows[index];

    if (event.key === "ArrowDown") {
      event.preventDefault();
      const next = visibleRows[Math.min(visibleRows.length - 1, index + 1)];
      if (next) focusRow(next.entry.path);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      const prev = visibleRows[Math.max(0, index - 1)];
      if (prev) focusRow(prev.entry.path);
    } else if (event.key === "Home") {
      event.preventDefault();
      focusRow(visibleRows[0].entry.path);
    } else if (event.key === "End") {
      event.preventDefault();
      focusRow(visibleRows[visibleRows.length - 1].entry.path);
    } else if (event.key === "ArrowRight" && current) {
      event.preventDefault();
      if (current.entry.kind === "dir") {
        if (!expanded.has(current.entry.path)) {
          toggleDir(current.entry.path);
        } else if (visibleRows[index + 1]?.parentPath === current.entry.path) {
          focusRow(visibleRows[index + 1].entry.path);
        }
      }
    } else if (event.key === "ArrowLeft" && current) {
      event.preventDefault();
      if (current.entry.kind === "dir" && expanded.has(current.entry.path)) {
        toggleDir(current.entry.path);
      } else if (current.parentPath) {
        focusRow(current.parentPath);
      }
    } else if ((event.key === "Enter" || event.key === " ") && current) {
      event.preventDefault();
      if (current.entry.kind === "dir") {
        toggleDir(current.entry.path);
      } else {
        openFile(current.entry.path);
      }
    }
  };

  const insertReference = (ref: string) => {
    if (!onInsert) return;
    onInsert(`${ref} `);
    toast(m("inserted", { ref }));
  };

  const handleCopy = async () => {
    const text = editing ? draft : fileState.file?.text;
    if (text === undefined) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

  const saveDraft = useCallback(
    async (force = false) => {
      const file = fileState.file;
      if (!file || saving) return;
      if (force && !confirmAction(m("overwriteConfirm", { path: file.path }))) return;
      setSaving(true);
      setConflict(null);
      try {
        const saved = await workspaceApi.saveFile(
          cwd,
          file.path,
          draft,
          force ? null : file.mtime,
        );
        setFileState({
          file: { ...file, size: saved.size, mtime: saved.mtime, text: draft },
          loading: false,
          error: null,
        });
        setEditing(false);
        toast(m("saved", { path: file.path }));
      } catch (error) {
        if (error instanceof ApiError && error.status === 409) {
          setConflict(error.message);
        } else {
          toast(errorText(error), "error");
        }
      } finally {
        setSaving(false);
      }
    },
    [cwd, draft, fileState.file, saving],
  );

  const cancelEdit = () => {
    if (isDirty && fileState.file && !confirmAction(m("discardDraft", { path: fileState.file.path }))) {
      return;
    }
    setDraft(fileState.file?.text ?? "");
    setEditing(false);
    setConflict(null);
  };

  const closeViewer = () => {
    if (isDirty && selectedPath && !confirmAction(m("discardDraft", { path: selectedPath }))) {
      return;
    }
    setSelectedPath(null);
    setEditing(false);
    setConflict(null);
  };

  const file = fileState.file;
  const isMarkdown = file !== null && file.kind === "text" && file.language === "markdown";
  const isSvg = file !== null && file.kind === "image" && file.text !== undefined;
  const hasText = file !== null && file.text !== undefined;
  const canEdit = hasText && !file.truncated;

  const lines = useMemo(() => {
    if (!file || file.text === undefined) return [];
    return file.text.split("\n");
  }, [file]);

  const highlightedLines = useMemo(() => {
    if (!file || file.text === undefined || editing) return null;
    if ((isMarkdown || isSvg) && previewMode === "rendered") return null;
    if (lines.length > HIGHLIGHT_LINE_CAP) return null;
    const lang = file.language || languageOf(file.path);
    if (!lang) return null;
    return lines.map((line) => highlight(line, lang));
  }, [file, editing, isMarkdown, isSvg, previewMode, lines]);

  const rootDir = dirs[""];
  const hasQuery = query.trim().length > 0;

  return (
    <div className="dock-files" data-open={selectedPath !== null ? "true" : undefined}>
      {/* Left / Primary pane: search bar + tree or search results */}
      <div className="dock-files-nav">
        <div className="dock-files-bar">
          <div className="dock-files-search">
            <Search size={13} strokeWidth={1.75} aria-hidden />
            <input
              type="text"
              value={query}
              placeholder={m(searchMode === "files" ? "searchFiles" : "searchContent")}
              aria-label={m(searchMode === "files" ? "searchFiles" : "searchContent")}
              spellCheck={false}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape" && query) {
                  event.stopPropagation();
                  setQuery("");
                }
              }}
            />
            {query && (
              <button
                type="button"
                className="icon-btn"
                onClick={() => setQuery("")}
                aria-label={m("clearSearch")}
                title={m("clearSearch")}
              >
                <X size={13} strokeWidth={1.75} />
              </button>
            )}
          </div>
          <div className="dock-files-controls">
            <Segmented<SearchMode>
              value={searchMode}
              label={m("searchMode")}
              options={[
                { value: "files", label: m("modeFiles") },
                { value: "grep", label: m("modeGrep") },
              ]}
              onChange={setSearchMode}
            />
            <div className="dock-files-tools">
              <button
                type="button"
                className="icon-btn"
                aria-pressed={showHidden}
                aria-label={m(showHidden ? "hideHidden" : "showHidden")}
                title={m(showHidden ? "hideHidden" : "showHidden")}
                onClick={() => setShowHidden((value) => !value)}
              >
                {showHidden ? <Eye size={14} strokeWidth={1.75} /> : <EyeOff size={14} strokeWidth={1.75} />}
              </button>
              <button
                type="button"
                className="icon-btn"
                aria-label={m("refresh")}
                title={m("refresh")}
                onClick={handleRefresh}
              >
                <RefreshCw size={13} strokeWidth={1.75} />
              </button>
            </div>
          </div>
        </div>

        <div className="dock-files-list">
          {hasQuery ? (
            searching ? (
              <p className="dock-tree-note">{m("loading")}</p>
            ) : searchError ? (
              <div className="dock-state">
                <p className="inline-error">{searchError}</p>
              </div>
            ) : searchMode === "files" ? (
              fileHits && fileHits.matches.length > 0 ? (
                <>
                  {fileHits.matches.map((hit) => (
                    <button
                      key={hit.path}
                      type="button"
                      className="dock-search-row"
                      aria-selected={selectedPath === hit.path}
                      onClick={() => openFile(hit.path)}
                    >
                      <span className="dock-search-path" title={hit.path}>
                        <span>{highlightPositions(hit.path, hit.positions)}</span>
                      </span>
                    </button>
                  ))}
                  {fileHits.truncated && (
                    <p className="dock-tree-note">
                      {m("truncatedResults", { count: fileHits.matches.length })}
                    </p>
                  )}
                </>
              ) : (
                <div className="dock-state">
                  <p className="quiet">{m("noMatches", { query: query.trim() })}</p>
                </div>
              )
            ) : grepHits?.unavailable ? (
              <div className="dock-state">
                <p className="quiet">{m("grepUnavailable")}</p>
              </div>
            ) : grepHits && grepHits.matches.length > 0 ? (
              <>
                {grepHits.matches.map((hit, index) => (
                  <button
                    key={`${hit.path}:${hit.line}:${index}`}
                    type="button"
                    className="dock-search-row"
                    aria-selected={selectedPath === hit.path && jumpLine === hit.line}
                    onClick={() => openFile(hit.path, hit.line)}
                  >
                    <span className="dock-search-path" title={`${hit.path}:${hit.line}`}>
                      <span>{hit.path}</span>
                      <span className="dock-search-line num">L{hit.line}</span>
                    </span>
                    <span className="dock-search-excerpt">
                      {highlightSpan(hit.text, hit.start, hit.end)}
                    </span>
                  </button>
                ))}
                {grepHits.truncated && (
                  <p className="dock-tree-note">
                    {m("truncatedResults", { count: grepHits.matches.length })}
                  </p>
                )}
              </>
            ) : (
              <div className="dock-state">
                <p className="quiet">{m("noGrepMatches", { query: query.trim() })}</p>
              </div>
            )
          ) : rootDir?.error ? (
            <div className="dock-state">
              <p className="inline-error">{rootDir.error}</p>
            </div>
          ) : rootDir?.loading && visibleRows.length === 0 ? (
            <p className="dock-tree-note">{m("loading")}</p>
          ) : visibleRows.length === 0 ? (
            <div className="dock-state">
              <Empty>{m("emptyFolder")}</Empty>
            </div>
          ) : (
            <div
              ref={treeRef}
              role="tree"
              aria-label={m("treeLabel")}
              onKeyDown={handleTreeKeyDown}
            >
              {visibleRows.map(({ entry, depth }) => {
                const isDir = entry.kind === "dir";
                const isOpen = isDir && expanded.has(entry.path);
                const childState = isDir ? dirs[entry.path] : undefined;
                const isSelected = !isDir && selectedPath === entry.path;
                const isFocused = (focusedPath ?? selectedPath ?? visibleRows[0]?.entry.path) === entry.path;
                return (
                  <div key={entry.path}>
                    <button
                      type="button"
                      role="treeitem"
                      data-tree-path={entry.path}
                      data-ignored={entry.ignored || undefined}
                      aria-expanded={isDir ? isOpen : undefined}
                      aria-selected={isSelected}
                      tabIndex={isFocused ? 0 : -1}
                      className="dock-tree-row"
                      style={{ paddingLeft: `${8 + depth * 14}px` }}
                      onFocus={() => setFocusedPath(entry.path)}
                      onClick={() => {
                        setFocusedPath(entry.path);
                        if (isDir) toggleDir(entry.path);
                        else openFile(entry.path);
                      }}
                    >
                      <span className="dock-tree-chev" data-open={isOpen || undefined} aria-hidden>
                        {isDir && <ChevronRight size={13} strokeWidth={1.75} />}
                      </span>
                      {isDir ? (
                        isOpen ? (
                          <FolderOpen size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />
                        ) : (
                          <Folder size={14} strokeWidth={1.75} className="dock-tree-icon" aria-hidden />
                        )
                      ) : (
                        fileIcon(entry.name)
                      )}
                      <span className="dock-tree-name">{entry.name}</span>
                      {!isDir && entry.size !== null && (
                        <span className="dock-tree-meta num">{formatBytes(entry.size)}</span>
                      )}
                    </button>
                    {isOpen && childState?.loading && (
                      <p className="dock-tree-note" style={{ paddingLeft: `${26 + depth * 14}px` }}>
                        {m("loading")}
                      </p>
                    )}
                    {isOpen && childState?.error && (
                      <p className="dock-tree-note inline-error" style={{ paddingLeft: `${26 + depth * 14}px` }}>
                        {childState.error}
                      </p>
                    )}
                    {isOpen && childState?.truncated && (
                      <p className="dock-tree-note" style={{ paddingLeft: `${26 + depth * 14}px` }}>
                        {m("truncatedTree", { count: childState.entries.length })}
                      </p>
                    )}
                  </div>
                );
              })}
              {rootDir?.truncated && (
                <p className="dock-tree-note">
                  {m("truncatedTree", { count: rootDir.entries.length })}
                </p>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Right / Detail pane: file viewer & editor */}
      <div className="dock-files-view">
        {selectedPath === null ? (
          <div className="dock-state">
            <Empty>{m("selectHint")}</Empty>
          </div>
        ) : (
          <>
            <header className="dock-file-head">
              <div className="dock-file-title">
                <button
                  type="button"
                  className="icon-btn dock-files-back"
                  onClick={closeViewer}
                  aria-label={m("back")}
                  title={m("back")}
                >
                  <ArrowLeft size={14} strokeWidth={1.75} />
                </button>
                <TailPath path={selectedPath} />
                {file && (
                  <span className="dock-file-size num">
                    {formatBytes(file.size)}
                    {hasText && !editing ? ` · ${m("lines", { count: lines.length })}` : ""}
                  </span>
                )}
                {isDirty && <Badge tone="live">{m("modified")}</Badge>}
              </div>

              <div className="dock-file-actions">
                {file && !editing && (isMarkdown || isSvg) && (
                  <Segmented<"rendered" | "source">
                    value={previewMode}
                    label={m("preview")}
                    options={[
                      { value: "rendered", label: m(isSvg ? "preview" : "rendered") },
                      { value: "source", label: m("source") },
                    ]}
                    onChange={setPreviewMode}
                  />
                )}

                {file && file.kind === "image" && (!isSvg || previewMode === "rendered") && !editing && (
                  <button
                    type="button"
                    className="icon-btn"
                    aria-pressed={imageZoom}
                    aria-label={m(imageZoom ? "zoomOut" : "zoomIn")}
                    title={m(imageZoom ? "zoomOut" : "zoomIn")}
                    onClick={() => setImageZoom((value) => !value)}
                  >
                    {imageZoom ? <ZoomOut size={14} strokeWidth={1.75} /> : <ZoomIn size={14} strokeWidth={1.75} />}
                  </button>
                )}

                {file && (file.kind === "pdf" || file.kind === "image") && !editing && (
                  <a
                    className="icon-btn"
                    href={workspaceApi.rawUrl(cwd, file.path, file.mtime)}
                    target="_blank"
                    rel="noreferrer noopener"
                    aria-label={m("openRaw")}
                    title={m("openRaw")}
                  >
                    <ExternalLink size={14} strokeWidth={1.75} />
                  </a>
                )}

                {hasText && (editing || previewMode === "source" || (!isMarkdown && !isSvg)) && (
                  <button
                    type="button"
                    className="icon-btn"
                    aria-pressed={wrap}
                    aria-label={m("wrap")}
                    title={m("wrap")}
                    onClick={() => setWrap((value) => !value)}
                  >
                    <WrapText size={14} strokeWidth={1.75} />
                  </button>
                )}

                {hasText && (
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label={m(copied ? "copied" : "copy")}
                    title={m(copied ? "copied" : "copy")}
                    onClick={() => void handleCopy()}
                  >
                    {copied ? <Check size={14} strokeWidth={1.75} /> : <Copy size={14} strokeWidth={1.75} />}
                  </button>
                )}

                {onInsert && (
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label={m("insertPath", { path: selectedPath })}
                    title={m("insertPath", { path: selectedPath })}
                    onClick={() => insertReference(`@${selectedPath}`)}
                  >
                    <AtSign size={14} strokeWidth={1.75} />
                  </button>
                )}

                {editing ? (
                  <>
                    <Button kind="plain" disabled={saving} onClick={cancelEdit}>
                      {m(isDirty ? "revert" : "cancel")}
                    </Button>
                    <Button
                      kind="decide"
                      busy={saving}
                      disabled={!isDirty && !conflict}
                      onClick={() => void saveDraft(false)}
                    >
                      {m("save")}
                    </Button>
                  </>
                ) : (
                  hasText && (
                    <Button
                      kind="plain"
                      disabled={!canEdit}
                      title={canEdit ? m("edit") : m("truncatedFile")}
                      onClick={() => {
                        setDraft(file.text ?? "");
                        setEditing(true);
                        setConflict(null);
                      }}
                    >
                      <Pencil size={13} strokeWidth={1.75} aria-hidden />
                      {m("edit")}
                    </Button>
                  )
                )}
              </div>
            </header>

            {conflict && (
              <div className="dock-file-banner" data-tone="warn" role="alert">
                <span>{conflict}</span>
                <div className="dock-file-banner-actions">
                  <Button
                    kind="plain"
                    onClick={() => {
                      if (selectedPath) void loadFile(selectedPath, jumpLine);
                    }}
                  >
                    {m("conflictReload")}
                  </Button>
                  <Button kind="danger" busy={saving} onClick={() => void saveDraft(true)}>
                    {m("conflictOverwrite")}
                  </Button>
                </div>
              </div>
            )}

            {file?.truncated && (
              <div className="dock-file-banner" data-tone="live">
                <span>{m("truncatedFile")}</span>
              </div>
            )}

            <div className="dock-file-body" ref={viewerRef}>
              {fileState.loading && !file ? (
                <div className="dock-state">
                  <p className="quiet">{m("loading")}</p>
                </div>
              ) : fileState.error ? (
                <div className="dock-state">
                  <p className="inline-error">{fileState.error}</p>
                </div>
              ) : !file ? null : editing ? (
                <textarea
                  className="dock-editor"
                  data-wrap={wrap || undefined}
                  aria-label={file.path}
                  value={draft}
                  spellCheck={false}
                  autoFocus
                  onChange={(event) => setDraft(event.target.value)}
                  onKeyDown={(event) => {
                    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
                      event.preventDefault();
                      if (isDirty || conflict) void saveDraft(false);
                    }
                    if (event.key === "Escape") {
                      event.preventDefault();
                      cancelEdit();
                    }
                  }}
                />
              ) : file.kind === "pdf" ? (
                <iframe
                  className="dock-pdf"
                  src={workspaceApi.rawUrl(cwd, file.path, file.mtime)}
                  title={file.path}
                />
              ) : file.kind === "image" && (!isSvg || previewMode === "rendered") ? (
                <div className="dock-image-stage" data-zoom={imageZoom || undefined}>
                  <img
                    src={workspaceApi.rawUrl(cwd, file.path, file.mtime)}
                    alt={file.path}
                    onClick={() => setImageZoom((value) => !value)}
                  />
                </div>
              ) : isMarkdown && previewMode === "rendered" ? (
                <div className="dock-md">
                  <Markdown source={file.text ?? ""} />
                </div>
              ) : hasText ? (
                <div className="dock-code" data-wrap={wrap || undefined} role="region" aria-label={file.path}>
                  {lines.map((line, index) => {
                    const lineNumber = index + 1;
                    const focused = jumpLine === lineNumber;
                    return (
                      <div
                        key={lineNumber}
                        className="dock-code-row"
                        data-line={lineNumber}
                        data-focus={focused || undefined}
                      >
                        {onInsert ? (
                          <button
                            type="button"
                            className="dock-code-ln"
                            title={m("insertLine", { path: file.path, line: lineNumber })}
                            aria-label={m("insertLine", { path: file.path, line: lineNumber })}
                            onClick={() => {
                              setJumpLine(lineNumber);
                              insertReference(`@${file.path}:L${lineNumber}`);
                            }}
                          >
                            {lineNumber}
                          </button>
                        ) : (
                          <span className="dock-code-ln">{lineNumber}</span>
                        )}
                        {highlightedLines ? (
                          <code
                            className="dock-code-text"
                            data-clickable={onInsert ? "true" : undefined}
                            onClick={() => {
                              if (!onInsert || window.getSelection()?.toString()) return;
                              setJumpLine(lineNumber);
                              insertReference(`@${file.path}:L${lineNumber}`);
                            }}
                            dangerouslySetInnerHTML={{ __html: highlightedLines[index] || " " }}
                          />
                        ) : (
                          <code
                            className="dock-code-text"
                            data-clickable={onInsert ? "true" : undefined}
                            onClick={() => {
                              if (!onInsert || window.getSelection()?.toString()) return;
                              setJumpLine(lineNumber);
                              insertReference(`@${file.path}:L${lineNumber}`);
                            }}
                          >
                            {line || " "}
                          </code>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="dock-state">
                  <Empty
                    action={
                      onInsert ? (
                        <Button kind="plain" onClick={() => insertReference(`@${file.path}`)}>
                          <AtSign size={13} strokeWidth={1.75} aria-hidden />
                          {m("insertPath", { path: file.path })}
                        </Button>
                      ) : undefined
                    }
                  >
                    {m("binaryInfo", { size: formatBytes(file.size) })}
                  </Empty>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
