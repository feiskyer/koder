// Choices about this client: text size, notifications, shortcuts. They are
// kept on the gateway (`~/.koder/web.json`) so every browser shares them, and
// mirrored locally so the first paint already has them.

import { useSyncExternalStore } from "react";
import { http } from "./http";

export type Detail = "compact" | "normal" | "thinking" | "verbose";

export interface Prefs {
  /** Text size of the whole interface. */
  fontSize: "small" | "normal" | "large";
  /** Width of the reading column. */
  width: "narrow" | "normal" | "wide";
  density: "comfortable" | "compact";
  /** How much of the agent's work the transcript shows. */
  detail: Detail;
  wrapCode: boolean;
  /** What sends a message. */
  sendKey: "enter" | "mod-enter";
  /** What Enter does while a turn is running. */
  followUp: "queue" | "steer";
  vim: boolean;
  /** Tell me when a turn finishes. */
  notifyDone: "never" | "background" | "always";
  /** Tell me when a session waits for an approval or an answer. */
  notifyInput: boolean;
  sound: "none" | "tick" | "bell";
  /** Shortcut overrides, command id → key chord. */
  shortcuts: Record<string, string>;
  /** Width of the side panel in pixels. */
  dockWidth: number;
  /** The first-run introduction has been seen. */
  introduced: boolean;
  /** How the session list is ordered. */
  sessionSort: "recent" | "created" | "title";
  /** Group the session list by project. */
  sessionGroups: boolean;
}

export const DEFAULT_PREFS: Prefs = {
  fontSize: "normal",
  width: "normal",
  density: "comfortable",
  detail: "normal",
  wrapCode: false,
  sendKey: "enter",
  followUp: "queue",
  vim: false,
  notifyDone: "background",
  notifyInput: true,
  sound: "none",
  shortcuts: {},
  dockWidth: 360,
  introduced: false,
  sessionSort: "recent",
  sessionGroups: true,
};

const KEY = "koder.prefs";
const listeners = new Set<() => void>();

function clean(value: unknown): Partial<Prefs> {
  if (!value || typeof value !== "object") return {};
  const result: Record<string, unknown> = {};
  for (const [name, fallback] of Object.entries(DEFAULT_PREFS)) {
    const item = (value as Record<string, unknown>)[name];
    if (item !== undefined && typeof item === typeof fallback) result[name] = item;
  }
  return result as Partial<Prefs>;
}

function local(): Partial<Prefs> {
  try {
    return clean(JSON.parse(localStorage.getItem(KEY) ?? "{}"));
  } catch {
    return {};
  }
}

let current: Prefs = { ...DEFAULT_PREFS, ...local() };
let saving: number | undefined;

function apply() {
  const root = document.documentElement;
  root.dataset.size = current.fontSize;
  root.dataset.width = current.width;
  root.dataset.density = current.density;
  root.dataset.wrap = current.wrapCode ? "on" : "off";
}

function publish() {
  apply();
  listeners.forEach((listener) => listener());
}

export function getPrefs(): Prefs {
  return current;
}

export function setPrefs(change: Partial<Prefs>) {
  current = { ...current, ...change };
  localStorage.setItem(KEY, JSON.stringify(current));
  publish();
  window.clearTimeout(saving);
  saving = window.setTimeout(() => {
    void http.put("/api/prefs", { prefs: current }).catch(() => undefined);
  }, 400);
}

/** Take the gateway's copy; what it holds wins over this browser's. */
export async function loadPrefs() {
  try {
    const { prefs } = await http.get<{ prefs: unknown }>("/api/prefs");
    current = { ...current, ...clean(prefs) };
    localStorage.setItem(KEY, JSON.stringify(current));
    publish();
  } catch {
    // Offline or signed out: the local copy stands.
  }
}

export function usePrefs(): Prefs {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current,
  );
}

apply();
