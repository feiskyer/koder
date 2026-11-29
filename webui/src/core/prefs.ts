// Choices about this client: text size, notifications, shortcuts. They are
// kept on the gateway (`~/.koder/web.json`) so every browser shares them, and
// mirrored locally so the first paint already has them.

import { useSyncExternalStore } from "react";
import { http } from "./http";
import {
  cleanThemeConfig,
  DEFAULT_THEME_CONFIG,
  getThemeConfig,
  hydrateThemeConfig,
  registerThemeSync,
  type ThemeConfig,
} from "./theme";

export type Detail = "compact" | "normal" | "thinking" | "verbose";

export interface PromptTemplate {
  id: string;
  title: string;
  body: string;
}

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
  /** User-defined prompt templates shown in the composer `+` menu. */
  promptTemplates: PromptTemplate[];
  /** Web UI theme & custom palette configuration. */
  themeConfig: ThemeConfig;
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
  promptTemplates: [],
  themeConfig: DEFAULT_THEME_CONFIG,
};

const KEY = "koder.prefs";
const listeners = new Set<() => void>();

function cleanTemplates(value: unknown): PromptTemplate[] {
  if (!Array.isArray(value)) return [];
  const out: PromptTemplate[] = [];
  for (const entry of value) {
    if (!entry || typeof entry !== "object") continue;
    const item = entry as Record<string, unknown>;
    const id = typeof item.id === "string" ? item.id.trim() : "";
    const title = typeof item.title === "string" ? item.title.trim() : "";
    const body = typeof item.body === "string" ? item.body : "";
    if (!id || !title || !body.trim()) continue;
    out.push({ id: id.slice(0, 64), title: title.slice(0, 120), body: body.slice(0, 8000) });
    if (out.length >= 50) break;
  }
  return out;
}

function clean(value: unknown): Partial<Prefs> {
  if (!value || typeof value !== "object") return {};
  const result: Record<string, unknown> = {};
  for (const [name, fallback] of Object.entries(DEFAULT_PREFS)) {
    const item = (value as Record<string, unknown>)[name];
    if (item === undefined) continue;
    if (name === "promptTemplates") {
      if (Array.isArray(item)) result[name] = cleanTemplates(item);
      continue;
    }
    if (name === "themeConfig") {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        result[name] = cleanThemeConfig(item);
      }
      continue;
    }
    if (typeof item === typeof fallback && !Array.isArray(item)) result[name] = item;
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

let current: Prefs = { ...DEFAULT_PREFS, ...local(), themeConfig: getThemeConfig() };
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
    const cleaned = clean(prefs);
    current = { ...current, ...cleaned };
    localStorage.setItem(KEY, JSON.stringify(current));
    if (cleaned.themeConfig) hydrateThemeConfig(cleaned.themeConfig);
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

registerThemeSync((themeConfig) => setPrefs({ themeConfig }));
apply();
