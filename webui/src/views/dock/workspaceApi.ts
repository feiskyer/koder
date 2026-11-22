// Typed HTTP clients for the workspace file endpoints (`api/workspace.py`) and
// Git repository endpoints (`api/git.py`). Every request passes `cwd` explicitly.

import { http, withQuery } from "../../core/http";

/* Workspace files ----------------------------------------------------------- */

export interface TreeEntry {
  name: string;
  path: string;
  kind: "dir" | "file";
  size: number | null;
  ignored: boolean;
}

export interface TreeResponse {
  path: string;
  entries: TreeEntry[];
  truncated: boolean;
}

export interface SearchMatch {
  path: string;
  positions: number[];
}

export interface SearchResponse {
  query: string;
  matches: SearchMatch[];
  truncated: boolean;
}

export interface GrepMatch {
  path: string;
  line: number;
  text: string;
  start: number;
  end: number;
}

export interface GrepResponse {
  query: string;
  matches: GrepMatch[];
  truncated: boolean;
  unavailable?: boolean;
}

export interface WorkspaceFile {
  path: string;
  size: number;
  mtime: number;
  kind: "text" | "image" | "pdf" | "binary";
  language: string;
  truncated: boolean;
  text?: string;
}

export interface SavedFile {
  path: string;
  size: number;
  mtime: number;
}

export const workspaceApi = {
  /** One directory level inside `cwd`: folders first, then files. */
  tree: (cwd: string, path = "") =>
    http.get<TreeResponse>("/api/workspace/tree", { cwd, path: path || undefined }),

  /** Subsequence filename search across project files. */
  search: (cwd: string, q: string, limit = 80) =>
    http.get<SearchResponse>("/api/workspace/search", { cwd, q, limit }),

  /** Literal text search across project file contents (smart-case). */
  grep: (cwd: string, q: string, limit = 150) =>
    http.get<GrepResponse>("/api/workspace/grep", { cwd, q, limit }),

  /** Read metadata and UTF-8 text (up to 1 MB) for one project file. */
  file: (cwd: string, path: string) =>
    http.get<WorkspaceFile>("/api/workspace/file", { cwd, path }),

  /** Atomically write a UTF-8 text file, checking `expected_mtime` when given. */
  saveFile: (
    cwd: string,
    path: string,
    text: string,
    expectedMtime: number | null,
    create = false,
  ) =>
    http.put<SavedFile>("/api/workspace/file", {
      cwd,
      path,
      text,
      expected_mtime: expectedMtime,
      create,
    }),

  /** Inline media URL for images and PDFs served by `/api/workspace/raw`. */
  rawUrl: (cwd: string, path: string, version?: number) =>
    withQuery("/api/workspace/raw", { cwd, path, v: version }),
};

/* Git review ---------------------------------------------------------------- */

export type GitScope = "all" | "unstaged" | "staged" | "branch" | "commit";

export interface GitFileEntry {
  path: string;
  status: string;
  old_path?: string;
  conflict?: string;
  added: number | null;
  removed: number | null;
}

export interface GitStatusResponse {
  repository: boolean;
  root: string | null;
  branch: string | null;
  detached: boolean;
  head: string | null;
  upstream: string | null;
  ahead: number | null;
  behind: number | null;
  staged: GitFileEntry[];
  unstaged: GitFileEntry[];
  untracked: GitFileEntry[];
  conflicted: GitFileEntry[];
  truncated: boolean;
}

export interface GitChangesResponse {
  scope: GitScope;
  base: string | null;
  files: GitFileEntry[];
  truncated: boolean;
}

export interface GitDiffResponse {
  scope: GitScope;
  base: string | null;
  diff: string;
  truncated: boolean;
  lossy: boolean;
}

export type GitApplyAction = "stage" | "unstage" | "discard";

export interface GitCommitResult {
  commit: string;
  short: string;
  summary: string;
}

export interface GitCommitEntry {
  sha: string;
  short: string;
  subject: string;
  author: string;
  time: number;
  body: string;
}

export interface GitLogResponse {
  commits: GitCommitEntry[];
}

export interface GitBranchEntry {
  name: string;
  current: boolean;
  upstream: string | null;
  ahead: number | null;
  behind: number | null;
  sha: string;
  time: number | null;
  subject: string;
}

export interface GitBranchesResponse {
  branches: GitBranchEntry[];
  current: string | null;
}

export interface GitPushResponse {
  ok: boolean;
  output: string;
}

export interface GitPrChecks {
  state: "passing" | "failing" | "pending";
  total: number;
  passed: number;
  failed: number;
  pending: number;
}

export interface GitPr {
  number: number;
  url: string;
  title: string;
  state: string;
  draft: boolean;
  checks: GitPrChecks | null;
}

export interface GitPrResponse {
  available: boolean;
  reason: string | null;
  pr: GitPr | null;
}

export interface GitGenerateMessageResponse {
  kind: "commit" | "pr";
  source: "llm" | "heuristic";
  message: string;
  title: string;
  body: string;
}

export const gitApi = {
  /** Branch facts and staged / unstaged / untracked / conflicted lists. */
  status: (cwd: string) => http.get<GitStatusResponse>("/api/git/status", { cwd }),

  /** Changed files for one scope (`all`, `unstaged`, `staged`, `branch`, `commit`). */
  changes: (cwd: string, scope: GitScope, options?: { base?: string; commit?: string }) =>
    http.get<GitChangesResponse>("/api/git/changes", {
      cwd,
      scope,
      base: options?.base,
      commit: options?.commit,
    }),

  /** Unified diff for one file (when `path` is given) or for the whole scope. */
  diff: (
    cwd: string,
    scope: GitScope,
    options?: { path?: string; oldPath?: string; base?: string; commit?: string },
  ) =>
    http.get<GitDiffResponse>("/api/git/diff", {
      cwd,
      scope,
      path: options?.path,
      old_path: options?.oldPath,
      base: options?.base,
      commit: options?.commit,
    }),

  /** Add working-tree paths (including deletions) to the index. */
  stage: (cwd: string, paths: string[]) =>
    http.post<{ ok: boolean }>("/api/git/stage", { cwd, paths }),

  /** Remove paths from the index without modifying the working tree. */
  unstage: (cwd: string, paths: string[]) =>
    http.post<{ ok: boolean }>("/api/git/unstage", { cwd, paths }),

  /** Drop unstaged changes (or delete untracked files); requires confirmation. */
  discard: (cwd: string, paths: string[]) =>
    http.post<{ ok: boolean; restored: string[]; deleted: string[] }>("/api/git/discard", {
      cwd,
      paths,
      confirm: true,
    }),

  /** Stage, unstage, or discard a single unified diff hunk patch. */
  apply: (cwd: string, action: GitApplyAction, patch: string) =>
    http.post<{ ok: boolean }>("/api/git/apply", { cwd, action, patch }),

  /** Create a commit from staged changes (or all changes when `all` is true). */
  commit: (cwd: string, message: string, options?: { amend?: boolean; all?: boolean }) =>
    http.post<GitCommitResult>("/api/git/commit", {
      cwd,
      message,
      amend: options?.amend ?? false,
      all: options?.all ?? false,
    }),

  /** Recent commits on the current branch, newest first. */
  log: (cwd: string, limit = 30) => http.get<GitLogResponse>("/api/git/log", { cwd, limit }),

  /** Local branches ordered by most recent commit. */
  branches: (cwd: string) => http.get<GitBranchesResponse>("/api/git/branches", { cwd }),

  /** Push the current branch; `setUpstream` publishes a branch without an upstream. */
  push: (cwd: string, setUpstream = false) =>
    http.post<GitPushResponse>("/api/git/push", { cwd, set_upstream: setUpstream }),

  /** Current branch's pull request state via GitHub CLI (`gh`). */
  pr: (cwd: string) => http.get<GitPrResponse>("/api/git/pr", { cwd }),

  /** Create a pull request for the current pushed branch via `gh`. */
  createPr: (
    cwd: string,
    payload: { title: string; body?: string; draft?: boolean; base?: string },
  ) => http.post<{ url: string | null }>("/api/git/pr", { cwd, ...payload }),

  /** Generate a commit message or PR title/body from active changes. */
  generateMessage: (
    cwd: string,
    payload: { kind: "commit" | "pr"; scope?: "staged" | "all" | "unstaged"; base?: string },
  ) => http.post<GitGenerateMessageResponse>("/api/git/generate-message", { cwd, ...payload }),
};
