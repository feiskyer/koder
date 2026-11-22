// The commands that have a key, their default chords and the person's own.
// A chord is written `mod+shift+k`: `mod` is ⌘ on a Mac and Ctrl elsewhere.

import { getPrefs, setPrefs } from "./prefs";

export type CommandId =
  | "palette"
  | "settings"
  | "find"
  | "searchSessions"
  | "newSession"
  | "togglePanel"
  | "toggleSidebar"
  | "focusComposer"
  | "nextSession"
  | "previousSession"
  | "shortcuts";

export const DEFAULT_CHORDS: Record<CommandId, string> = {
  palette: "mod+k",
  settings: "mod+,",
  find: "mod+f",
  searchSessions: "mod+shift+f",
  newSession: "mod+shift+o",
  togglePanel: "mod+shift+b",
  toggleSidebar: "mod+b",
  focusComposer: "mod+l",
  nextSession: "alt+arrowdown",
  previousSession: "alt+arrowup",
  shortcuts: "mod+/",
};

export const COMMAND_IDS = Object.keys(DEFAULT_CHORDS) as CommandId[];

const MAC = /Mac|iPhone|iPad/.test(navigator.platform);

/** The chord a key event stands for, or "" for a bare modifier. */
export function chordOf(event: KeyboardEvent): string {
  const key = event.key.toLowerCase();
  if (["meta", "control", "shift", "alt"].includes(key)) return "";
  const parts: string[] = [];
  if (MAC ? event.metaKey : event.ctrlKey) parts.push("mod");
  if (MAC && event.ctrlKey) parts.push("ctrl");
  if (event.altKey) parts.push("alt");
  if (event.shiftKey) parts.push("shift");
  // With Alt held, `key` is the produced symbol; the physical key is what was meant.
  const named = event.altKey && event.code.startsWith("Key") ? event.code.slice(3).toLowerCase() : key;
  parts.push(named === " " ? "space" : named);
  return parts.join("+");
}

export function chordFor(id: CommandId): string {
  return getPrefs().shortcuts[id] ?? DEFAULT_CHORDS[id];
}

export function matches(event: KeyboardEvent, id: CommandId): boolean {
  const chord = chordFor(id);
  return chord !== "" && chordOf(event) === chord;
}

/** Give `id` a chord of the person's choosing; `null` restores the default. */
export function bind(id: CommandId, chord: string | null) {
  const next = { ...getPrefs().shortcuts };
  if (chord === null || chord === DEFAULT_CHORDS[id]) delete next[id];
  else next[id] = chord;
  setPrefs({ shortcuts: next });
}

/** Another command already using `chord`, if any. */
export function conflict(id: CommandId, chord: string): CommandId | null {
  return COMMAND_IDS.find((other) => other !== id && chordFor(other) === chord) ?? null;
}

const SYMBOLS: Record<string, string> = MAC
  ? { mod: "⌘", ctrl: "⌃", alt: "⌥", shift: "⇧", arrowup: "↑", arrowdown: "↓", arrowleft: "←", arrowright: "→", enter: "↩", escape: "esc", space: "space" }
  : { mod: "Ctrl", ctrl: "Ctrl", alt: "Alt", shift: "Shift", arrowup: "↑", arrowdown: "↓", arrowleft: "←", arrowright: "→", enter: "Enter", escape: "Esc", space: "Space" };

/** A chord as it is printed on keys. */
export function printChord(chord: string): string {
  if (!chord) return "";
  return chord
    .split("+")
    .map((part) => SYMBOLS[part] ?? (part.length === 1 ? part.toUpperCase() : part))
    .join(MAC ? "" : "+");
}
