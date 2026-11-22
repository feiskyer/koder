// Shared attachment encoding and CLI-parity completion mechanics used by both
// the Welcome (new session) composer and the live Session composer.

import type { ImageUpload } from "../../core/api";
import type { Completion } from "../../core/types";

export interface Attachment extends ImageUpload {
  url: string;
}

export interface FileAttachment extends ImageUpload {
  size: number;
}

export const MAX_FILE_BYTES = 20 * 1024 * 1024;

export function readFile(file: File): Promise<FileAttachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const url = String(reader.result);
      resolve({ name: file.name || "file", data: url.slice(url.indexOf(",") + 1), size: file.size });
    };
    reader.readAsDataURL(file);
  });
}

export function readImage(file: File): Promise<Attachment> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => {
      const url = String(reader.result);
      resolve({ name: file.name || "pasted.png", data: url.slice(url.indexOf(",") + 1), url });
    };
    reader.readAsDataURL(file);
  });
}

export function fileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/**
 * Whether ``head`` (text up to the cursor) should request CLI-parity
 * completions:
 * - ``/...`` slash commands and skills at the start of the input
 * - ``@...`` mentions at position 0 or preceded by whitespace
 * - ``!...`` shell commands and paths
 */
export function wantsCompletion(head: string): boolean {
  return /(^\/\S*$)|((?:^|[\s])@\S*$)|(^!.*$)/.test(head);
}

/**
 * Apply one completion at ``cursor``. Returns the next text, cursor position,
 * and whether the caller should immediately re-trigger completion (e.g. when
 * drilling down into a ``@dir/`` directory).
 */
export function applyCompletion(
  text: string,
  cursor: number,
  item: Completion,
): { next: string; cursor: number; drillDown: boolean } {
  const start = Math.max(0, cursor + item.start);
  const slash = text.startsWith("/") && start <= 1 && !item.text.startsWith("@");
  const insert = slash ? `/${item.text} ` : item.text;
  const replaceFrom = slash ? 0 : start;
  const next = text.slice(0, replaceFrom) + insert + text.slice(cursor);
  const at = replaceFrom + insert.length;
  const drillDown = !slash && (insert.endsWith("/") || insert === "@session:");
  return { next, cursor: at, drillDown };
}

/**
 * Insert a ``@`` or ``/`` completion trigger from the ``+`` menu so the
 * CLI-parity completion popover opens immediately.
 */
export function insertTrigger(
  text: string,
  cursor: number,
  trigger: "@" | "/",
): { next: string; cursor: number } {
  if (trigger === "/") {
    if (!text.trim()) return { next: "/", cursor: 1 };
    if (text.startsWith("/")) {
      const end = text.indexOf(" ");
      return { next: text, cursor: end >= 0 ? end : text.length };
    }
    return { next: `/${text}`, cursor: 1 };
  }
  const safeCursor = Math.max(0, Math.min(cursor, text.length));
  const before = text.slice(0, safeCursor);
  const after = text.slice(safeCursor);
  const needsSpace = before.length > 0 && !/\s$/.test(before);
  const prefix = needsSpace ? `${before} @` : `${before}@`;
  return { next: `${prefix}${after}`, cursor: prefix.length };
}
