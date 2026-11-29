import { ApiError, call } from "./http";
import type { Block, Bootstrap, Command, Completion, SessionItem, Snapshot } from "./types";

export { ApiError };

const session = (id: string, action = "") =>
  `/api/sessions/${encodeURIComponent(id)}${action ? `/${action}` : ""}`;

export interface SessionEnvelope {
  session: string;
  live: boolean;
  state: string;
  seq: number;
  cwd: string | null;
  snapshot: Snapshot;
}

export interface ImageUpload {
  name: string;
  data: string;
}

export interface ChangedFile {
  path: string;
  status: string;
  added: number | null;
  removed: number | null;
}

export interface Changes {
  repository: boolean;
  branch: string | null;
  files: ChangedFile[];
}

export interface DirectoryListing {
  path: string;
  parent: string | null;
  entries: { name: string; path: string; project: boolean }[];
}

/** Run `koder <command>` on the gateway; `onOutput` receives text as it is printed. */
export async function runCli(
  line: string,
  onOutput: (text: string) => void,
  options: { cwd?: string; signal?: AbortSignal } = {},
): Promise<number> {
  const response = await fetch("/api/cli", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ line, cwd: options.cwd }),
    signal: options.signal,
  });
  if (!response.ok || !response.body) {
    const payload = await response.json().catch(() => null);
    throw new ApiError(response.status, payload?.error ?? response.statusText);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  let exit = -1;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffered += decoder.decode(value, { stream: true });
    let end: number;
    while ((end = buffered.indexOf("\n")) >= 0) {
      const row = buffered.slice(0, end).trim();
      buffered = buffered.slice(end + 1);
      if (!row) continue;
      const message = JSON.parse(row);
      if (typeof message.out === "string") onOutput(message.out);
      if (typeof message.exit === "number") exit = message.exit;
    }
  }
  return exit;
}

export const api = {
  bootstrap: () => call<Bootstrap>("GET", "/api/bootstrap"),
  sessions: () => call<{ sessions: SessionItem[] }>("GET", "/api/sessions"),
  create: (options: Record<string, unknown>) =>
    call<{ id: string; cwd: string }>("POST", "/api/sessions", options),
  get: (id: string) => call<SessionEnvelope>("GET", session(id)),
  history: (id: string, options: { before?: number; limit?: number } = {}) => {
    const query = new URLSearchParams();
    if (options.before !== undefined) query.set("before", String(options.before));
    if (options.limit !== undefined) query.set("limit", String(options.limit));
    const qs = query.toString();
    return call<{ blocks: Block[]; omitted: number; total: number }>(
      "GET",
      `${session(id, "history")}${qs ? `?${qs}` : ""}`,
    );
  },
  rename: (id: string, title: string) => call("PATCH", session(id), { title }),
  remove: (id: string) => call("DELETE", session(id)),
  warm: (id: string) => call("POST", session(id, "warm"), {}),
  submit: (id: string, text: string, images: ImageUpload[] = [], files: ImageUpload[] = []) =>
    call("POST", session(id, "submit"), { text, images, files }),
  interrupt: (id: string, send = false) => call("POST", session(id, "interrupt"), { send }),
  respond: (id: string, request: string, value: string) =>
    call("POST", session(id, "respond"), { id: request, value }),
  cancelRequest: (id: string, request: string) =>
    call("POST", session(id, "cancel-request"), { id: request }),
  queue: (id: string, op: "send" | "edit" | "remove", entry = "", text = "") =>
    call("POST", session(id, "queue"), { op, id: entry, text }),
  rpc: <T>(id: string, method: string, params: Record<string, unknown> = {}) =>
    call<{ value: T }>("POST", session(id, "rpc"), { method, params }).then((r) => r.value),
  complete: (id: string, text: string, history?: string[]) =>
    api.rpc<Completion[]>(id, "complete", {
      text,
      ...(history?.length ? { history } : {}),
    }),
  completeGlobal: (text: string, cwd?: string, sessionId?: string, history?: string[]) =>
    call<{ items: Completion[]; exact?: boolean }>("POST", "/api/complete", {
      text,
      cwd,
      ...(sessionId ? { session: sessionId } : {}),
      ...(history?.length ? { history } : {}),
    }),
  completeCommands: (cwd?: string) =>
    call<{ commands: Command[] }>(
      "GET",
      `/api/complete/commands${cwd ? `?cwd=${encodeURIComponent(cwd)}` : ""}`,
    ).then((r) => r.commands),
  stop: (id: string) => call("POST", session(id, "stop"), {}),
  changes: (id: string) => call<Changes>("GET", session(id, "changes")),
  fileDiff: (id: string, path: string) =>
    call<{ path: string; diff: string; truncated: boolean }>(
      "GET",
      `${session(id, "changes")}?path=${encodeURIComponent(path)}`,
    ),
  directory: (path?: string) =>
    call<DirectoryListing>("GET", `/api/fs/list${path ? `?path=${encodeURIComponent(path)}` : ""}`),
};
