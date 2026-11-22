// Vim keys for the message box: the normal-mode commands people use in a
// short text. Insert mode is the textarea as it is; Escape returns to normal.

export type VimMode = "insert" | "normal";

export interface VimState {
  mode: VimMode;
  /** Keys of a command still being typed (`d`, `c`, `g`, `y`, a count). */
  pending: string;
  /** What `p` puts back. */
  register: string;
  /** The register holds whole lines. */
  linewise: boolean;
}

export const initialVim = (): VimState => ({ mode: "insert", pending: "", register: "", linewise: false });

interface Edit {
  text: string;
  cursor: number;
}

const isWord = (char: string) => /[\p{L}\p{N}_]/u.test(char);

function lineStart(text: string, at: number): number {
  return text.lastIndexOf("\n", at - 1) + 1;
}

function lineEnd(text: string, at: number): number {
  const end = text.indexOf("\n", at);
  return end < 0 ? text.length : end;
}

function wordForward(text: string, at: number): number {
  let index = at;
  if (index < text.length && isWord(text[index])) while (index < text.length && isWord(text[index])) index += 1;
  else while (index < text.length && !isWord(text[index]) && !/\s/.test(text[index])) index += 1;
  while (index < text.length && /\s/.test(text[index])) index += 1;
  return index;
}

function wordBack(text: string, at: number): number {
  let index = at;
  while (index > 0 && /\s/.test(text[index - 1])) index -= 1;
  if (index > 0 && isWord(text[index - 1])) while (index > 0 && isWord(text[index - 1])) index -= 1;
  else while (index > 0 && !isWord(text[index - 1]) && !/\s/.test(text[index - 1])) index -= 1;
  return index;
}

function wordEnd(text: string, at: number): number {
  let index = at + 1;
  while (index < text.length && /\s/.test(text[index])) index += 1;
  if (index < text.length && isWord(text[index])) while (index + 1 < text.length && isWord(text[index + 1])) index += 1;
  else while (index + 1 < text.length && !isWord(text[index + 1]) && !/\s/.test(text[index + 1])) index += 1;
  return Math.min(index, Math.max(0, text.length - 1));
}

function vertical(text: string, at: number, step: number): number {
  const start = lineStart(text, at);
  const column = at - start;
  if (step < 0) {
    if (start === 0) return at;
    const previous = lineStart(text, start - 1);
    return Math.min(previous + column, start - 1);
  }
  const end = lineEnd(text, at);
  if (end >= text.length) return at;
  return Math.min(end + 1 + column, lineEnd(text, end + 1));
}

/** Where motion `key` takes the cursor, or null when `key` is not a motion. */
function motion(key: string, text: string, at: number): number | null {
  switch (key) {
    case "h":
    case "ArrowLeft":
      return Math.max(lineStart(text, at), at - 1);
    case "l":
    case "ArrowRight":
      return Math.min(lineEnd(text, at), at + 1);
    case "j":
    case "ArrowDown":
      return vertical(text, at, 1);
    case "k":
    case "ArrowUp":
      return vertical(text, at, -1);
    case "w":
      return wordForward(text, at);
    case "b":
      return wordBack(text, at);
    case "e":
      return wordEnd(text, at);
    case "0":
      return lineStart(text, at);
    case "^": {
      const start = lineStart(text, at);
      const indent = /^[ \t]*/.exec(text.slice(start))?.[0].length ?? 0;
      return start + indent;
    }
    case "$":
      return lineEnd(text, at);
    case "G":
      return text.length;
    default:
      return null;
  }
}

export interface VimResult {
  /** The key was a Vim command; the browser must not also type it. */
  handled: boolean;
  state: VimState;
  edit?: Edit;
  /** Undo or redo, which the textarea's own history performs. */
  history?: "undo" | "redo";
}

/**
 * Apply one key press in normal mode. Returns the new state and, when the
 * text or the cursor moved, the edit to make.
 */
export function vimKey(state: VimState, key: string, text: string, cursor: number, ctrl = false): VimResult {
  if (state.mode === "insert") {
    if (key === "Escape") {
      const back = Math.max(lineStart(text, cursor), cursor - 1);
      return { handled: true, state: { ...state, mode: "normal", pending: "" }, edit: { text, cursor: back } };
    }
    return { handled: false, state };
  }
  const idle = { ...state, pending: "" };
  if (ctrl) {
    if (key === "r") return { handled: true, state: idle, history: "redo" };
    return { handled: false, state };
  }
  const insert = (at: number, value = text): VimResult => ({
    handled: true,
    state: { ...idle, mode: "insert" },
    edit: { text: value, cursor: at },
  });
  const pending = state.pending;

  // Operators wait for a motion or for themselves doubled.
  if (pending === "d" || pending === "c" || pending === "y") {
    let from = cursor;
    let to = cursor;
    let linewise = false;
    if (key === pending) {
      from = lineStart(text, cursor);
      to = lineEnd(text, cursor);
      linewise = true;
    } else {
      const target = motion(key === "w" && pending === "c" ? "e" : key, text, cursor);
      if (target === null) return { handled: true, state: idle };
      [from, to] = target < cursor ? [target, cursor] : [cursor, target];
      if (key === "e" || key === "$" || (key === "w" && pending === "c")) to = Math.min(text.length, to + (key === "$" ? 0 : 1));
    }
    const taken = text.slice(from, to);
    const next = { ...idle, register: taken, linewise };
    if (pending === "y") return { handled: true, state: next, edit: { text, cursor: from } };
    if (linewise && pending === "d") {
      // The whole line goes, with one of its line breaks.
      const cutTo = to < text.length ? to + 1 : to;
      const cutFrom = to >= text.length && from > 0 ? from - 1 : from;
      const value = text.slice(0, cutFrom) + text.slice(cutTo);
      return { handled: true, state: next, edit: { text: value, cursor: Math.min(lineStart(value, cutFrom), value.length) } };
    }
    const value = text.slice(0, from) + text.slice(to);
    if (pending === "c") return { handled: true, state: { ...next, mode: "insert" }, edit: { text: value, cursor: from } };
    return { handled: true, state: next, edit: { text: value, cursor: Math.min(from, Math.max(0, value.length - 1)) } };
  }
  if (pending === "g") {
    return key === "g" ? { handled: true, state: idle, edit: { text, cursor: 0 } } : { handled: true, state: idle };
  }

  switch (key) {
    case "i":
      return insert(cursor);
    case "a":
      return insert(Math.min(lineEnd(text, cursor), cursor + 1));
    case "I":
      return insert(motion("^", text, cursor)!);
    case "A":
      return insert(lineEnd(text, cursor));
    case "o": {
      const end = lineEnd(text, cursor);
      return insert(end + 1, `${text.slice(0, end)}\n${text.slice(end)}`);
    }
    case "O": {
      const start = lineStart(text, cursor);
      return insert(start, `${text.slice(0, start)}\n${text.slice(start)}`);
    }
    case "x": {
      if (cursor >= lineEnd(text, cursor)) return { handled: true, state: idle };
      const value = text.slice(0, cursor) + text.slice(cursor + 1);
      return { handled: true, state: { ...idle, register: text[cursor], linewise: false }, edit: { text: value, cursor } };
    }
    case "X": {
      if (cursor <= lineStart(text, cursor)) return { handled: true, state: idle };
      return { handled: true, state: idle, edit: { text: text.slice(0, cursor - 1) + text.slice(cursor), cursor: cursor - 1 } };
    }
    case "D":
    case "C": {
      const end = lineEnd(text, cursor);
      const value = text.slice(0, cursor) + text.slice(end);
      const next = { ...idle, register: text.slice(cursor, end), linewise: false };
      return key === "C"
        ? { handled: true, state: { ...next, mode: "insert" }, edit: { text: value, cursor } }
        : { handled: true, state: next, edit: { text: value, cursor: Math.max(lineStart(value, cursor), cursor - 1) } };
    }
    case "p":
    case "P": {
      if (!state.register) return { handled: true, state: idle };
      if (state.linewise) {
        const at = key === "p" ? lineEnd(text, cursor) : lineStart(text, cursor);
        const value =
          key === "p"
            ? `${text.slice(0, at)}\n${state.register}${text.slice(at)}`
            : `${text.slice(0, at)}${state.register}\n${text.slice(at)}`;
        return { handled: true, state: idle, edit: { text: value, cursor: key === "p" ? at + 1 : at } };
      }
      const at = key === "p" ? Math.min(text.length, cursor + 1) : cursor;
      const value = text.slice(0, at) + state.register + text.slice(at);
      return { handled: true, state: idle, edit: { text: value, cursor: at + state.register.length - 1 } };
    }
    case "u":
      return { handled: true, state: idle, history: "undo" };
    case "d":
    case "c":
    case "y":
    case "g":
      return { handled: true, state: { ...state, pending: key } };
    case "Escape":
      return { handled: true, state: idle };
    default: {
      const target = motion(key, text, cursor);
      if (target !== null) return { handled: true, state: idle, edit: { text, cursor: target } };
      // Any other printable key does nothing in normal mode; named keys
      // (Enter, Tab, Backspace…) keep their meaning.
      return { handled: key.length === 1, state: idle };
    }
  }
}
