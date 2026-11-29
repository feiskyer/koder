// Shared attachment encoding and CLI-parity completion & auto-suggest mechanics
// used by both the Welcome (new session) composer and the live Session composer.

import type { ImageUpload } from "../../core/api";
import type { Command, Completion } from "../../core/types";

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
 * Find the index of a valid ``@`` trigger in ``head`` (text before cursor),
 * mirroring ``koder_agent.core.at_completer._find_at_trigger``.
 */
export function findAtTrigger(head: string): number {
  for (let i = head.length - 1; i >= 0; i -= 1) {
    const ch = head[i];
    if (ch === "@") {
      if (i === 0 || head[i - 1] === " " || head[i - 1] === "\t" || head[i - 1] === "\n") return i;
      return -1;
    }
    if (ch === " " || ch === "\t" || ch === "\n") break;
  }
  const lineStart = head.lastIndexOf("\n") + 1;
  const line = head.slice(lineStart);
  const idx = line.lastIndexOf('@"');
  if (idx !== -1 && (idx === 0 || line[idx - 1] === " " || line[idx - 1] === "\t")) {
    if (!line.slice(idx + 2).includes('"')) return lineStart + idx;
  }
  return -1;
}

/**
 * Whether ``head`` (text up to the cursor) should request CLI-parity
 * completions:
 * - ``/...`` slash commands and skills at the start of the input
 * - ``@...`` or ``@"...`` mentions at position 0 or preceded by whitespace
 * - ``!...`` shell commands and paths on the first line
 */
export function wantsCompletion(head: string): boolean {
  if (!head) return false;
  if (/^\/\S*$/.test(head)) return true;
  if (head.startsWith("!") && !head.includes("\n")) return true;
  return findAtTrigger(head) >= 0;
}

/**
 * Extract the active query fragment being completed from ``head``, used to
 * highlight matching text in the completion menu.
 */
export function completionQuery(head: string): string {
  if (/^\/\S*$/.test(head)) return head.slice(1);
  const at = findAtTrigger(head);
  if (at >= 0) {
    const raw = head.slice(at + 1).replace(/^"/, "");
    if (raw.toLowerCase().startsWith("session:")) return raw.slice("session:".length);
    return raw;
  }
  if (head.startsWith("!") && !head.includes("\n")) {
    const shell = head.slice(1);
    const parts = shell.split(/\s+/).filter(Boolean);
    if (!parts.length || shell.endsWith(" ")) return "";
    return parts[parts.length - 1];
  }
  return "";
}

/**
 * Apply one completion at ``cursor``. Returns the next text, cursor position,
 * and whether the caller should immediately re-trigger completion (e.g. when
 * drilling down into a ``@dir/`` directory, a ``!path/`` directory, or ``@session:``).
 */
export function applyCompletion(
  text: string,
  cursor: number,
  item: Completion,
): { next: string; cursor: number; drillDown: boolean } {
  const start = Math.max(0, cursor + item.start);
  const slash = text.startsWith("/") && start <= 1 && !item.text.startsWith("@");
  const tail = text.slice(cursor);
  let insert = slash ? `/${item.text} ` : item.text;
  // Avoid producing a double space when completing ahead of existing whitespace.
  if (insert.endsWith(" ") && /^\s/.test(tail)) {
    insert = insert.slice(0, -1);
  }
  const replaceFrom = slash ? 0 : start;
  const next = text.slice(0, replaceFrom) + insert + tail;
  const at = replaceFrom + insert.length;
  const drillDown = !slash && (insert.endsWith("/") || insert === "@session:");
  return { next, cursor: at, drillDown };
}

/** Longest common prefix shared by ``strings`` (mirrors ``file_index.find_common_prefix``). */
export function findCommonPrefix(strings: string[]): string {
  if (!strings.length) return "";
  let prefix = strings[0];
  for (let idx = 1; idx < strings.length; idx += 1) {
    const s = strings[idx];
    let i = 0;
    while (i < prefix.length && i < s.length && prefix[i] === s[i]) i += 1;
    prefix = prefix.slice(0, i);
    if (!prefix) return "";
  }
  return prefix;
}

/**
 * CLI-parity common-prefix ``Tab`` expansion for ``@`` mentions
 * (mirrors ``core/interactive.py`` Tab handler).
 * Returns the expanded text and cursor when a strictly longer common prefix
 * exists across multiple candidates; otherwise ``null``.
 */
export function expandAtCommonPrefix(
  text: string,
  cursor: number,
  items: Completion[],
): { next: string; cursor: number } | null {
  if (items.length <= 1) return null;
  const head = text.slice(0, cursor);
  const at = findAtTrigger(head);
  if (at < 0) return null;
  const currentQuery = head.slice(at + 1).replace(/^"/, "");
  const candidates = items.map((item) =>
    item.text.replace(/^@/, "").replace(/ $/, "").replace(/^"|"$/g, ""),
  );
  const prefix = findCommonPrefix(candidates);
  if (prefix.length <= currentQuery.length) return null;
  const needsQuote = prefix.includes(" ");
  const token = needsQuote ? `@"${prefix}` : `@${prefix}`;
  const next = text.slice(0, at) + token + text.slice(cursor);
  return { next, cursor: at + token.length };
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

const MID_SLASH_RE = /\s\/([a-zA-Z0-9_:-]*)$/;

/**
 * Compute inline ghost-text suffix mirroring ``koder_agent.core.auto_suggest.KoderAutoSuggest``:
 * 1. Post-turn speculative suggestion prefix completion (when ``text`` is non-empty and
 *    is a case-insensitive prefix of ``suggestion``).
 * 2. Start-of-input or mid-input ``/command`` / ``/skill`` suffix completion.
 * 3. Recent input history prefix completion (newest first).
 *
 * Returns only the *suffix* to append after ``text``, or ``""`` when none applies.
 */
export function computeGhostSuggestion(options: {
  text: string;
  cursor: number;
  suggestion: string;
  commands: Command[];
  history: string[];
}): string {
  const { text, cursor, suggestion, commands, history } = options;
  if (!text || cursor !== text.length || text.includes("\n")) return "";

  // 1. Speculative suggestion prefix match
  const cleanSuggestion = suggestion.trim();
  if (cleanSuggestion) {
    const lowerSug = cleanSuggestion.toLowerCase();
    const lowerText = text.toLowerCase();
    if (lowerSug.startsWith(lowerText) && lowerSug !== lowerText) {
      return cleanSuggestion.slice(text.length);
    }
  }

  // 2. Start-of-input or mid-input /command ghost text
  let partial = "";
  if (text.startsWith("/") && !text.includes(" ")) {
    partial = text.slice(1);
  } else {
    const match = MID_SLASH_RE.exec(text);
    if (match) partial = match[1];
  }
  if (partial) {
    const partialLower = partial.toLowerCase();
    for (const command of commands) {
      const nameLower = command.name.toLowerCase();
      if (nameLower.startsWith(partialLower) && nameLower !== partialLower) {
        return command.name.slice(partial.length);
      }
    }
  }

  // 3. Input history prefix match (newest first, skip multiline entries)
  for (let i = history.length - 1; i >= 0; i -= 1) {
    const prev = history[i].trim();
    if (!prev || prev.includes("\n")) continue;
    if (prev.startsWith(text) && prev !== text) {
      return prev.slice(text.length);
    }
  }
  return "";
}
