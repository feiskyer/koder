// Typed HTTP and WebSocket protocol helpers for `koder_agent/web/api/terminal.py`.

import { http } from "../../core/http";

export interface TerminalInfo {
  id: string;
  title: string;
  cwd: string;
  pid: number;
  alive: boolean;
  exit_code: number | null;
  created: number;
}

export type TerminalServerFrame =
  | { type: "snapshot"; data: string; alive: boolean; exit_code: number | null }
  | { type: "output"; data: string }
  | { type: "exit"; code: number };

export type TerminalClientFrame =
  | { type: "input"; data: string }
  | { type: "resize"; cols: number; rows: number }
  | { type: "clear" };

export const terminalApi = {
  /** List terminals started in `cwd` (501 on Windows / non-POSIX). */
  list: (cwd: string) => http.get<{ terminals: TerminalInfo[] }>("/api/terminals", { cwd }),

  /** Start a new login shell on a pseudo-terminal in `cwd`. */
  create: (cwd: string, options?: { cols?: number; rows?: number; title?: string }) =>
    http.post<TerminalInfo>("/api/terminals", {
      cwd,
      cols: options?.cols,
      rows: options?.rows,
      title: options?.title,
    }),

  /** Update a terminal's tab title. */
  rename: (id: string, title: string) =>
    http.patch<TerminalInfo>(`/api/terminals/${encodeURIComponent(id)}`, { title }),

  /** Hang up and remove a terminal from the gateway. */
  remove: (id: string) =>
    http.del<{ ok: boolean; removed: boolean }>(`/api/terminals/${encodeURIComponent(id)}`),

  /** Same-origin WebSocket URL for attaching to a terminal's pty stream. */
  socketUrl: (id: string): string => {
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${scheme}//${window.location.host}/api/terminals/${encodeURIComponent(id)}/socket`;
  },
};

/** Decode a base64 payload from the terminal socket into raw UTF-8 bytes for xterm.js. */
export function decodeBase64Bytes(encoded: string): Uint8Array {
  if (!encoded) return new Uint8Array(0);
  const binary = window.atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

/** Parse one JSON text frame from the terminal socket; returns null for unknown shapes. */
export function parseTerminalFrame(raw: string): TerminalServerFrame | null {
  try {
    const frame = JSON.parse(raw) as Record<string, unknown>;
    if (!frame || typeof frame !== "object") return null;
    if (frame.type === "snapshot" && typeof frame.data === "string") {
      return {
        type: "snapshot",
        data: frame.data,
        alive: Boolean(frame.alive),
        exit_code: typeof frame.exit_code === "number" ? frame.exit_code : null,
      };
    }
    if (frame.type === "output" && typeof frame.data === "string") {
      return { type: "output", data: frame.data };
    }
    if (frame.type === "exit" && typeof frame.code === "number") {
      return { type: "exit", code: frame.code };
    }
    return null;
  } catch {
    return null;
  }
}
