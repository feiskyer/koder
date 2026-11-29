// Right-side panel state persisted per session with a global last-used fallback
// so a new session inherits the user's most recent open/close and tab choices
// while existing sessions each keep their own state.

export type PanelTab = "plan" | "review" | "files" | "terminal" | "agents" | "browser";
export const PANEL_TABS: PanelTab[] = ["plan", "review", "files", "terminal", "agents", "browser"];

export interface PanelState {
  open: boolean;
  tab: PanelTab;
  split: boolean;
  secondTab: PanelTab;
}

interface StoredPartial {
  open?: boolean;
  tab?: PanelTab;
  split?: boolean;
  secondTab?: PanelTab;
  updatedAt?: number;
}

const LAST_KEY = "koder.panel.last";
const SESSIONS_KEY = "koder.panel.sessions";
const LEGACY_TAB_KEY = "koder.panel.tab";
const LEGACY_SPLIT_KEY = "koder.panel.splitTab";
const MAX_STORED_SESSIONS = 200;

function isPanelTab(value: unknown): value is PanelTab {
  return typeof value === "string" && (PANEL_TABS as readonly string[]).includes(value);
}

function readJson<T>(key: string): T | null {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as T) : null;
  } catch {
    return null;
  }
}

function writeJson(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota / privacy-mode errors.
  }
}

function readRaw(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeRaw(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota / privacy-mode errors.
  }
}

export function fallbackSecondTab(primary: PanelTab, preferred?: unknown): PanelTab {
  if (isPanelTab(preferred) && preferred !== primary) return preferred;
  const legacy = readRaw(LEGACY_SPLIT_KEY);
  if (isPanelTab(legacy) && legacy !== primary) return legacy;
  return primary === "terminal" ? "files" : "terminal";
}

export function loadPanelState(sessionId: string): PanelState {
  const last = readJson<StoredPartial>(LAST_KEY) ?? {};
  const sessions = readJson<Record<string, StoredPartial>>(SESSIONS_KEY) ?? {};
  const entry = sessions[sessionId];

  const open =
    typeof entry?.open === "boolean"
      ? entry.open
      : typeof last.open === "boolean"
        ? last.open
        : window.innerWidth >= 1200;

  const legacyTab = readRaw(LEGACY_TAB_KEY);
  const tab: PanelTab = isPanelTab(entry?.tab)
    ? entry.tab
    : isPanelTab(last.tab)
      ? last.tab
      : isPanelTab(legacyTab)
        ? legacyTab
        : "plan";

  const split =
    typeof entry?.split === "boolean"
      ? entry.split
      : typeof last.split === "boolean"
        ? last.split
        : false;

  const secondTab = fallbackSecondTab(tab, entry?.secondTab ?? last.secondTab);
  return { open, tab, split, secondTab };
}

export function savePanelState(sessionId: string, patch: Partial<PanelState>): void {
  const last = readJson<StoredPartial>(LAST_KEY) ?? {};
  const nextLast: StoredPartial = { ...last, ...patch };
  writeJson(LAST_KEY, nextLast);

  if (patch.tab) writeRaw(LEGACY_TAB_KEY, patch.tab);
  if (patch.secondTab) writeRaw(LEGACY_SPLIT_KEY, patch.secondTab);

  const sessions = readJson<Record<string, StoredPartial>>(SESSIONS_KEY) ?? {};
  sessions[sessionId] = {
    ...sessions[sessionId],
    ...patch,
    updatedAt: Date.now(),
  };

  const keys = Object.keys(sessions);
  if (keys.length > MAX_STORED_SESSIONS) {
    keys.sort((a, b) => (sessions[a]?.updatedAt ?? 0) - (sessions[b]?.updatedAt ?? 0));
    for (const stale of keys.slice(0, keys.length - MAX_STORED_SESSIONS)) {
      delete sessions[stale];
    }
  }
  writeJson(SESSIONS_KEY, sessions);
}
