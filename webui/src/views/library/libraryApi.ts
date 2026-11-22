// Typed HTTP client for the session library endpoints (`koder_agent/web/api/library.py`).

import { http } from "../../core/http";

export interface LibrarySessionFlags {
  pinned: boolean;
  archived: boolean;
  archived_at: string | null;
  read_at: string | null;
}

export interface LibraryResponse {
  sessions: Record<string, LibrarySessionFlags>;
}

export type SearchRole = "title" | "user" | "assistant";

export interface SearchMatch {
  session: string;
  title: string | null;
  cwd: string | null;
  role: SearchRole;
  snippet: string;
  updated_at: string | null;
  archived: boolean;
}

export interface SearchResponse {
  matches: SearchMatch[];
  truncated: boolean;
}

export interface LibraryFlagChange {
  pinned?: boolean;
  archived?: boolean;
  read?: true;
}

export interface ArchiveResult {
  archived: string[];
  missing: string[];
}

export interface DeleteArchivedResult {
  deleted: string[];
  skipped: string[];
}

export interface ForkOptions {
  title?: string;
  upto?: number;
}

export interface ExportResult {
  filename: string;
  content: string;
  mime: string;
}

const sessionLibraryPath = (id: string, action = "") =>
  `/api/library/${encodeURIComponent(id)}${action ? `/${action}` : ""}`;

export function getLibrary(): Promise<LibraryResponse> {
  return http.get<LibraryResponse>("/api/library");
}

export function searchLibrary(q: string, limit?: number): Promise<SearchResponse> {
  return http.get<SearchResponse>("/api/library/search", { q, limit });
}

export function patchLibrarySession(id: string, change: LibraryFlagChange): Promise<LibrarySessionFlags> {
  return http.patch<LibrarySessionFlags>(sessionLibraryPath(id), change);
}

export function archiveSessions(
  payload: { ids: string[] } | { older_than_days: number },
): Promise<ArchiveResult> {
  return http.post<ArchiveResult>("/api/library/archive", payload);
}

export function deleteArchivedSessions(): Promise<DeleteArchivedResult> {
  return http.del<DeleteArchivedResult>("/api/library/archived");
}

export function forkLibrarySession(id: string, options: ForkOptions = {}): Promise<{ id: string }> {
  return http.post<{ id: string }>(sessionLibraryPath(id, "fork"), options);
}

export function exportLibrarySession(
  id: string,
  format: "markdown" | "json" = "markdown",
): Promise<ExportResult> {
  return http.get<ExportResult>(sessionLibraryPath(id, "export"), { format });
}
