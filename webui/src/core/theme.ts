import { useSyncExternalStore } from "react";

export type ThemeMode = "system" | "light" | "dark";
export type Theme = ThemeMode;
export type ThemePolarity = "light" | "dark";
export type ThemeContrast = "normal" | "high";

export type LightThemeId =
  | "paper"
  | "claude-light"
  | "cursor-light"
  | "github-light"
  | "catppuccin-latte"
  | "tokyo-night-day"
  | "rose-pine-dawn"
  | "solarized-light"
  | "gruvbox-light";

export type DarkThemeId =
  | "lacquer"
  | "claude-dark"
  | "cursor-dark"
  | "github-dark"
  | "catppuccin-mocha"
  | "tokyo-night"
  | "nord"
  | "gruvbox-dark"
  | "dracula";

export type ThemeId = LightThemeId | DarkThemeId;

export interface ThemeSwatches {
  paper: string;
  paper2: string;
  paper3: string;
  rule: string;
  ruleStrong: string;
  ink: string;
  ink2: string;
  ink3: string;
  accent: string;
  gold: string;
  syn1: string;
  syn2: string;
  syn3: string;
}

export interface ThemeSpec<Id extends ThemeId = ThemeId> {
  id: Id;
  polarity: ThemePolarity;
  label: string;
  labelZh: string;
  tagline: string;
  taglineZh: string;
  swatches: ThemeSwatches;
}

export interface AccentPreset {
  id: string;
  label: string;
  labelZh: string;
  hex: string;
}

export interface ThemeConfig {
  mode: ThemeMode;
  lightTheme: LightThemeId;
  darkTheme: DarkThemeId;
  /** Optional custom accent color (`#rrggbb`), or empty string for the theme's own accent. */
  accent: string;
  /** Border and secondary text contrast level. */
  contrast: ThemeContrast;
  /** Optional CSS token overrides (`--paper`, `--ink`, etc.). */
  overrides: Record<string, string>;
}

export const LIGHT_THEMES: readonly ThemeSpec<LightThemeId>[] = [
  {
    id: "paper",
    polarity: "light",
    label: "Paper",
    labelZh: "纸 · 默认",
    tagline: "Koder archival paper & cinnabar",
    taglineZh: "Koder 默认 · 宣纸与朱砂",
    swatches: {
      paper: "#fcfbf9",
      paper2: "#f5f2ed",
      paper3: "#ebe6de",
      rule: "#e6e1d8",
      ruleStrong: "#cfc8bc",
      ink: "#1a1816",
      ink2: "#544f49",
      ink3: "#746e66",
      accent: "#c9301a",
      gold: "#8a6212",
      syn1: "#9c3b2a",
      syn2: "#7a5a12",
      syn3: "#6f4a5e",
    },
  },
  {
    id: "claude-light",
    polarity: "light",
    label: "Claude Warm",
    labelZh: "Claude 暖白",
    tagline: "Warm parchment & terracotta",
    taglineZh: "暖羊皮纸与赤陶橙",
    swatches: {
      paper: "#faf9f5",
      paper2: "#f3f1ea",
      paper3: "#e9e5dc",
      rule: "#e2ddd2",
      ruleStrong: "#ccc5b8",
      ink: "#191917",
      ink2: "#57554e",
      ink3: "#7a776e",
      accent: "#d97757",
      gold: "#2e7d5b",
      syn1: "#b55638",
      syn2: "#2d7254",
      syn3: "#6b5b95",
    },
  },
  {
    id: "cursor-light",
    polarity: "light",
    label: "Cursor Light",
    labelZh: "Cursor 浅色",
    tagline: "Crisp white & cobalt blue",
    taglineZh: "极简纯白与钴蓝",
    swatches: {
      paper: "#ffffff",
      paper2: "#f7f7f8",
      paper3: "#ededf0",
      rule: "#e4e4e7",
      ruleStrong: "#d1d1d6",
      ink: "#18181b",
      ink2: "#52525b",
      ink3: "#71717a",
      accent: "#2563eb",
      gold: "#15803d",
      syn1: "#7c3aed",
      syn2: "#15803d",
      syn3: "#0891b2",
    },
  },
  {
    id: "github-light",
    polarity: "light",
    label: "GitHub Light",
    labelZh: "GitHub 浅色",
    tagline: "Classic neutral developer canvas",
    taglineZh: "经典清爽中性开发配色",
    swatches: {
      paper: "#ffffff",
      paper2: "#f6f8fa",
      paper3: "#eaeef2",
      rule: "#d8dee4",
      ruleStrong: "#bbc4ce",
      ink: "#1f2328",
      ink2: "#57606a",
      ink3: "#6e7781",
      accent: "#0969da",
      gold: "#1a7f37",
      syn1: "#cf222e",
      syn2: "#0a3069",
      syn3: "#8250df",
    },
  },
  {
    id: "catppuccin-latte",
    polarity: "light",
    label: "Catppuccin Latte",
    labelZh: "Catppuccin Latte",
    tagline: "Soothing daylight pastels",
    taglineZh: "柔和拿铁粉彩",
    swatches: {
      paper: "#eff1f5",
      paper2: "#e6e9ef",
      paper3: "#dce0e8",
      rule: "#ccd0da",
      ruleStrong: "#bcc0cc",
      ink: "#4c4f69",
      ink2: "#5c5f77",
      ink3: "#6c6f85",
      accent: "#8839ef",
      gold: "#40a02b",
      syn1: "#8839ef",
      syn2: "#40a02b",
      syn3: "#1e66f5",
    },
  },
  {
    id: "tokyo-night-day",
    polarity: "light",
    label: "Tokyo Night Day",
    labelZh: "Tokyo Night Day",
    tagline: "Cool morning indigo",
    taglineZh: "清透晨雾靛蓝",
    swatches: {
      paper: "#eff0f5",
      paper2: "#e5e7ef",
      paper3: "#d9dce7",
      rule: "#cfd3e0",
      ruleStrong: "#b4bacd",
      ink: "#283457",
      ink2: "#546080",
      ink3: "#737f9e",
      accent: "#2e7de9",
      gold: "#387068",
      syn1: "#7847bd",
      syn2: "#587539",
      syn3: "#007197",
    },
  },
  {
    id: "rose-pine-dawn",
    polarity: "light",
    label: "Rosé Pine Dawn",
    labelZh: "Rosé Pine Dawn",
    tagline: "Editorial linen & muted rose",
    taglineZh: "文艺亚麻与枯玫瑰",
    swatches: {
      paper: "#faf4ed",
      paper2: "#f2e9e1",
      paper3: "#ebe0d6",
      rule: "#dfdad9",
      ruleStrong: "#cecacd",
      ink: "#575279",
      ink2: "#797593",
      ink3: "#9893a5",
      accent: "#b4637a",
      gold: "#286983",
      syn1: "#286983",
      syn2: "#c47e1c",
      syn3: "#907aa9",
    },
  },
  {
    id: "solarized-light",
    polarity: "light",
    label: "Solarized Light",
    labelZh: "Solarized 浅色",
    tagline: "Low-glare ergonomic cream",
    taglineZh: "经典护眼暖米黄",
    swatches: {
      paper: "#fdf6e3",
      paper2: "#f5eed9",
      paper3: "#eee8d5",
      rule: "#e1dac5",
      ruleStrong: "#cbc3ab",
      ink: "#073642",
      ink2: "#586e75",
      ink3: "#788a90",
      accent: "#268bd2",
      gold: "#859900",
      syn1: "#859900",
      syn2: "#2aa198",
      syn3: "#cb4b16",
    },
  },
  {
    id: "gruvbox-light",
    polarity: "light",
    label: "Gruvbox Light",
    labelZh: "Gruvbox 浅色",
    tagline: "Warm retro parchment",
    taglineZh: "复古暖羊皮纸与赭橙",
    swatches: {
      paper: "#fbf1c7",
      paper2: "#f2e5bc",
      paper3: "#ebdbb2",
      rule: "#dfd0a8",
      ruleStrong: "#c9b991",
      ink: "#282828",
      ink2: "#504945",
      ink3: "#7c6f64",
      accent: "#af3a03",
      gold: "#79740e",
      syn1: "#9d0006",
      syn2: "#79740e",
      syn3: "#076678",
    },
  },
];

export const DARK_THEMES: readonly ThemeSpec<DarkThemeId>[] = [
  {
    id: "lacquer",
    polarity: "dark",
    label: "Lacquer",
    labelZh: "漆 · 默认",
    tagline: "Koder warm lacquer & cinnabar",
    taglineZh: "Koder 默认 · 乌漆与朱砂",
    swatches: {
      paper: "#171412",
      paper2: "#1f1b18",
      paper3: "#2a2420",
      rule: "#2f2a25",
      ruleStrong: "#463e37",
      ink: "#efe9e0",
      ink2: "#b8b0a4",
      ink3: "#968d82",
      accent: "#e2513a",
      gold: "#dcb05e",
      syn1: "#f09a88",
      syn2: "#d9b56a",
      syn3: "#c9a0b6",
    },
  },
  {
    id: "claude-dark",
    polarity: "dark",
    label: "Claude Dark",
    labelZh: "Claude 深色",
    tagline: "Warm charcoal & coral clay",
    taglineZh: "暖炭黑与珊瑚赤陶",
    swatches: {
      paper: "#1c1b19",
      paper2: "#242320",
      paper3: "#2e2c29",
      rule: "#36342f",
      ruleStrong: "#4c4942",
      ink: "#ecebe4",
      ink2: "#b7b4aa",
      ink3: "#8e8b82",
      accent: "#da7756",
      gold: "#76b390",
      syn1: "#eb977a",
      syn2: "#8bc4a3",
      syn3: "#b5aedb",
    },
  },
  {
    id: "cursor-dark",
    polarity: "dark",
    label: "Cursor Dark",
    labelZh: "Cursor 深色",
    tagline: "Sleek obsidian & electric blue",
    taglineZh: "现代黑曜石与电光蓝",
    swatches: {
      paper: "#141416",
      paper2: "#1b1b1f",
      paper3: "#24242a",
      rule: "#2a2a32",
      ruleStrong: "#3f3f4a",
      ink: "#ededef",
      ink2: "#a1a1aa",
      ink3: "#787885",
      accent: "#3b82f6",
      gold: "#34d399",
      syn1: "#c084fc",
      syn2: "#4ade80",
      syn3: "#38bdf8",
    },
  },
  {
    id: "github-dark",
    polarity: "dark",
    label: "GitHub Dark",
    labelZh: "GitHub 深色",
    tagline: "Clean midnight slate",
    taglineZh: "经典午夜灰蓝",
    swatches: {
      paper: "#0d1117",
      paper2: "#161b22",
      paper3: "#21262d",
      rule: "#30363d",
      ruleStrong: "#484f58",
      ink: "#e6edf3",
      ink2: "#9198a1",
      ink3: "#768390",
      accent: "#4493f8",
      gold: "#3fb950",
      syn1: "#ff7b72",
      syn2: "#a5d6ff",
      syn3: "#d2a8ff",
    },
  },
  {
    id: "catppuccin-mocha",
    polarity: "dark",
    label: "Catppuccin Mocha",
    labelZh: "Catppuccin Mocha",
    tagline: "Velvety mocha & mauve",
    taglineZh: "丝绒摩卡与薰衣草紫",
    swatches: {
      paper: "#1e1e2e",
      paper2: "#181825",
      paper3: "#313244",
      rule: "#383a4f",
      ruleStrong: "#4e516b",
      ink: "#cdd6f4",
      ink2: "#a6adc8",
      ink3: "#878ea8",
      accent: "#cba6f7",
      gold: "#a6e3a1",
      syn1: "#cba6f7",
      syn2: "#a6e3a1",
      syn3: "#89b4fa",
    },
  },
  {
    id: "tokyo-night",
    polarity: "dark",
    label: "Tokyo Night",
    labelZh: "Tokyo Night",
    tagline: "Midnight indigo & neon sky",
    taglineZh: "东京夜色深靛蓝",
    swatches: {
      paper: "#1a1b26",
      paper2: "#16161e",
      paper3: "#24283b",
      rule: "#292e42",
      ruleStrong: "#3f4663",
      ink: "#c0caf5",
      ink2: "#9aa5ce",
      ink3: "#737aa2",
      accent: "#7aa2f7",
      gold: "#9ece6a",
      syn1: "#bb9af7",
      syn2: "#9ece6a",
      syn3: "#2ac3de",
    },
  },
  {
    id: "nord",
    polarity: "dark",
    label: "Nord",
    labelZh: "Nord 极地",
    tagline: "Calm arctic frost slate",
    taglineZh: "冷静北欧极地冰蓝",
    swatches: {
      paper: "#2e3440",
      paper2: "#272c36",
      paper3: "#3b4252",
      rule: "#3f4758",
      ruleStrong: "#4c566a",
      ink: "#eceff4",
      ink2: "#d8dee9",
      ink3: "#9aa5b8",
      accent: "#88c0d0",
      gold: "#a3be8c",
      syn1: "#81a1c1",
      syn2: "#a3be8c",
      syn3: "#ebcb8b",
    },
  },
  {
    id: "gruvbox-dark",
    polarity: "dark",
    label: "Gruvbox Dark",
    labelZh: "Gruvbox 深色",
    tagline: "Retro warm espresso",
    taglineZh: "复古暖咖与琥珀橙",
    swatches: {
      paper: "#282828",
      paper2: "#1f1f1f",
      paper3: "#3c3836",
      rule: "#3e3a37",
      ruleStrong: "#554e49",
      ink: "#ebdbb2",
      ink2: "#cbbba0",
      ink3: "#9c8f7d",
      accent: "#fe8019",
      gold: "#b8bb26",
      syn1: "#fb4934",
      syn2: "#b8bb26",
      syn3: "#83a598",
    },
  },
  {
    id: "dracula",
    polarity: "dark",
    label: "Dracula",
    labelZh: "Dracula 德古拉",
    tagline: "High-contrast twilight violet",
    taglineZh: "高对比暮光紫与薄荷绿",
    swatches: {
      paper: "#282a36",
      paper2: "#21222c",
      paper3: "#343746",
      rule: "#3b3f52",
      ruleStrong: "#4d526b",
      ink: "#f8f8f2",
      ink2: "#c5c8dc",
      ink3: "#8e94b5",
      accent: "#bd93f9",
      gold: "#50fa7b",
      syn1: "#ff79c6",
      syn2: "#f1fa8c",
      syn3: "#8be9fd",
    },
  },
];

export const ALL_THEMES: readonly ThemeSpec[] = [...LIGHT_THEMES, ...DARK_THEMES];

const LIGHT_MAP = new Map<string, ThemeSpec<LightThemeId>>(LIGHT_THEMES.map((item) => [item.id, item]));
const DARK_MAP = new Map<string, ThemeSpec<DarkThemeId>>(DARK_THEMES.map((item) => [item.id, item]));
const ALL_MAP = new Map<string, ThemeSpec>(ALL_THEMES.map((item) => [item.id, item]));

export const ACCENT_PRESETS: readonly AccentPreset[] = [
  { id: "cinnabar", label: "Cinnabar", labelZh: "朱砂红", hex: "#c9301a" },
  { id: "terracotta", label: "Terracotta", labelZh: "赤陶橙", hex: "#d97757" },
  { id: "cobalt", label: "Cobalt", labelZh: "钴蓝", hex: "#2563eb" },
  { id: "indigo", label: "Indigo", labelZh: "靛青", hex: "#6366f1" },
  { id: "violet", label: "Violet", labelZh: "紫罗兰", hex: "#8b5cf6" },
  { id: "emerald", label: "Emerald", labelZh: "翡翠绿", hex: "#059669" },
  { id: "amber", label: "Amber", labelZh: "琥珀金", hex: "#d97706" },
  { id: "rose", label: "Rose", labelZh: "玫瑰粉", hex: "#e11d48" },
];

/** CSS custom properties that may be overridden in custom theme JSON configs. */
export const OVERRIDABLE_TOKENS = new Set<string>([
  "--paper",
  "--paper-2",
  "--paper-3",
  "--rule",
  "--rule-strong",
  "--ink",
  "--ink-2",
  "--ink-3",
  "--cinnabar",
  "--cinnabar-ink",
  "--cinnabar-wash",
  "--cinnabar-rule",
  "--on-cinnabar",
  "--gold",
  "--gold-fill",
  "--gold-wash",
  "--gold-rule",
  "--add-wash",
  "--del-wash",
  "--selection",
  "--agent-1",
  "--agent-2",
  "--agent-3",
  "--agent-4",
  "--agent-5",
  "--syn-keyword",
  "--syn-string",
  "--syn-number",
  "--syn-comment",
  "--syn-title",
  "--syn-meta",
]);

export const DEFAULT_THEME_CONFIG: ThemeConfig = {
  mode: "system",
  lightTheme: "paper",
  darkTheme: "lacquer",
  accent: "",
  contrast: "normal",
  overrides: {},
};

const HEX_RE = /^#[0-9a-fA-F]{6}$/;
const SAFE_COLOR_RE =
  /^(#[0-9a-fA-F]{3,8}|(rgb|rgba|hsl|hsla|oklch)\([0-9.,%\s/+-]+\))$/;

const STORAGE_KEY = "koder.themeConfig";
const LEGACY_KEY = "koder.theme";

export function isLightThemeId(value: unknown): value is LightThemeId {
  return typeof value === "string" && LIGHT_MAP.has(value);
}

export function isDarkThemeId(value: unknown): value is DarkThemeId {
  return typeof value === "string" && DARK_MAP.has(value);
}

export function themeSpec(id: ThemeId): ThemeSpec {
  return ALL_MAP.get(id) ?? LIGHT_THEMES[0];
}

export function normalizeHex(value: unknown): string {
  if (typeof value !== "string") return "";
  const trimmed = value.trim();
  if (/^#[0-9a-fA-F]{3}$/.test(trimmed)) {
    const [, r, g, b] = trimmed;
    return `#${r}${r}${g}${g}${b}${b}`.toLowerCase();
  }
  return HEX_RE.test(trimmed) ? trimmed.toLowerCase() : "";
}

function cleanOverrides(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const out: Record<string, string> = {};
  for (const [key, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!OVERRIDABLE_TOKENS.has(key) || typeof raw !== "string") continue;
    const trimmed = raw.trim();
    if (trimmed && SAFE_COLOR_RE.test(trimmed)) out[key] = trimmed;
  }
  return out;
}

export function cleanThemeConfig(value: unknown, fallback: ThemeConfig = DEFAULT_THEME_CONFIG): ThemeConfig {
  if (!value || typeof value !== "object" || Array.isArray(value)) return { ...fallback, overrides: { ...fallback.overrides } };
  const raw = value as Record<string, unknown>;
  const mode: ThemeMode = raw.mode === "light" || raw.mode === "dark" || raw.mode === "system" ? raw.mode : fallback.mode;
  const lightTheme: LightThemeId = isLightThemeId(raw.lightTheme) ? raw.lightTheme : fallback.lightTheme;
  const darkTheme: DarkThemeId = isDarkThemeId(raw.darkTheme) ? raw.darkTheme : fallback.darkTheme;
  const accent = raw.accent === "" ? "" : normalizeHex(raw.accent) || (raw.accent === undefined ? fallback.accent : "");
  const contrast: ThemeContrast = raw.contrast === "high" || raw.contrast === "normal" ? raw.contrast : fallback.contrast;
  const overrides = raw.overrides === undefined ? { ...fallback.overrides } : cleanOverrides(raw.overrides);
  return { mode, lightTheme, darkTheme, accent, contrast, overrides };
}

export function parseThemeConfigJson(raw: string): { config: ThemeConfig } | { error: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { error: "Invalid JSON syntax." };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { error: "Theme config must be a JSON object." };
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.mode !== undefined && obj.mode !== "system" && obj.mode !== "light" && obj.mode !== "dark") {
    return { error: "`mode` must be \"system\", \"light\", or \"dark\"." };
  }
  if (obj.lightTheme !== undefined && !isLightThemeId(obj.lightTheme)) {
    return { error: `Unknown lightTheme: ${String(obj.lightTheme)}` };
  }
  if (obj.darkTheme !== undefined && !isDarkThemeId(obj.darkTheme)) {
    return { error: `Unknown darkTheme: ${String(obj.darkTheme)}` };
  }
  if (obj.accent !== undefined && obj.accent !== "" && !normalizeHex(obj.accent)) {
    return { error: "`accent` must be a 6-digit hex color like #2563eb, or empty." };
  }
  if (obj.contrast !== undefined && obj.contrast !== "normal" && obj.contrast !== "high") {
    return { error: "`contrast` must be \"normal\" or \"high\"." };
  }
  if (obj.overrides !== undefined) {
    if (!obj.overrides || typeof obj.overrides !== "object" || Array.isArray(obj.overrides)) {
      return { error: "`overrides` must be an object mapping CSS token names to colors." };
    }
    for (const [key, val] of Object.entries(obj.overrides as Record<string, unknown>)) {
      if (!OVERRIDABLE_TOKENS.has(key)) {
        return { error: `Unsupported token in overrides: ${key}` };
      }
      if (typeof val !== "string" || !SAFE_COLOR_RE.test(val.trim())) {
        return { error: `Invalid color value for ${key}: ${String(val)}` };
      }
    }
  }
  return { config: cleanThemeConfig(obj, DEFAULT_THEME_CONFIG) };
}

export function serializeThemeConfig(config: ThemeConfig): string {
  const payload: Record<string, unknown> = {
    mode: config.mode,
    lightTheme: config.lightTheme,
    darkTheme: config.darkTheme,
    contrast: config.contrast,
  };
  if (config.accent) payload.accent = config.accent;
  if (Object.keys(config.overrides).length > 0) payload.overrides = config.overrides;
  return JSON.stringify(payload, null, 2);
}

/* Color math for derived accent tokens & high contrast --------------------- */

function hexToRgb(hex: string): [number, number, number] {
  const clean = normalizeHex(hex) || "#000000";
  return [
    parseInt(clean.slice(1, 3), 16),
    parseInt(clean.slice(3, 5), 16),
    parseInt(clean.slice(5, 7), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, "0");
  return `#${clamp(r)}${clamp(g)}${clamp(b)}`;
}

/** Blend `amount` (0..1) of `a` onto `b`. */
function mixHex(a: string, b: string, amount: number): string {
  const [ar, ag, ab] = hexToRgb(a);
  const [br, bg, bb] = hexToRgb(b);
  return rgbToHex(
    br + (ar - br) * amount,
    bg + (ag - bg) * amount,
    bb + (ab - bb) * amount,
  );
}

/** WCAG relative luminance (0..1). */
function luminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/* Runtime store ------------------------------------------------------------ */

const listeners = new Set<() => void>();
const media =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;

function readInitial(): ThemeConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return cleanThemeConfig(JSON.parse(raw));
    const legacy = localStorage.getItem(LEGACY_KEY);
    if (legacy === "light" || legacy === "dark") {
      return { ...DEFAULT_THEME_CONFIG, mode: legacy };
    }
  } catch {
    // Storage unavailable or malformed: fall back to defaults.
  }
  return { ...DEFAULT_THEME_CONFIG, overrides: {} };
}

let current: ThemeConfig = readInitial();
let syncHandler: ((config: ThemeConfig) => void) | null = null;
const appliedInlineProps = new Set<string>();

function resolvePolarity(mode: ThemeMode): ThemePolarity {
  if (mode === "dark") return "dark";
  if (mode === "light") return "light";
  return media?.matches ? "dark" : "light";
}

function getResolvedSnapshot(): { polarity: ThemePolarity; themeId: ThemeId; spec: ThemeSpec } {
  const polarity = resolvePolarity(current.mode);
  const themeId: ThemeId = polarity === "dark" ? current.darkTheme : current.lightTheme;
  return { polarity, themeId, spec: themeSpec(themeId) };
}

let resolvedSnapshot = getResolvedSnapshot();

function apply() {
  resolvedSnapshot = getResolvedSnapshot();
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  const { polarity, themeId, spec } = resolvedSnapshot;
  const dark = polarity === "dark";

  root.dataset.theme = polarity;
  root.dataset.palette = themeId;
  root.dataset.contrast = current.contrast;

  const nextProps: Record<string, string> = {};

  // Layer 1: high contrast shifts secondary text & borders closer to primary ink.
  if (current.contrast === "high") {
    const { ink, ink2, ink3, rule, ruleStrong } = spec.swatches;
    nextProps["--ink-2"] = mixHex(ink, ink2, 0.42);
    nextProps["--ink-3"] = mixHex(ink, ink3, 0.42);
    nextProps["--rule"] = mixHex(ink, rule, dark ? 0.24 : 0.2);
    nextProps["--rule-strong"] = mixHex(ink, ruleStrong, dark ? 0.34 : 0.28);
  }

  // Layer 2: custom accent override, harmonised for the active polarity & paper.
  if (current.accent && HEX_RE.test(current.accent)) {
    const accent = current.accent;
    const paper = spec.swatches.paper;
    const [r, g, b] = hexToRgb(accent);
    nextProps["--cinnabar"] = accent;
    nextProps["--cinnabar-ink"] = dark ? mixHex("#ffffff", accent, 0.26) : mixHex("#000000", accent, 0.16);
    nextProps["--cinnabar-wash"] = mixHex(accent, paper, dark ? 0.22 : 0.12);
    nextProps["--cinnabar-rule"] = mixHex(accent, paper, dark ? 0.46 : 0.36);
    nextProps["--on-cinnabar"] = luminance(accent) > 0.42 ? "#141414" : "#ffffff";
    nextProps["--ring-focus"] = `0 0 0 3px rgb(${r} ${g} ${b} / ${dark ? "0.24" : "0.18"})`;
  }

  // Layer 3: explicit per-token overrides always win.
  for (const [token, val] of Object.entries(current.overrides)) {
    if (OVERRIDABLE_TOKENS.has(token)) nextProps[token] = val;
  }

  // Clear stale inline overrides before applying new ones.
  for (const prop of appliedInlineProps) {
    if (!(prop in nextProps)) {
      root.style.removeProperty(prop);
      appliedInlineProps.delete(prop);
    }
  }
  for (const [prop, val] of Object.entries(nextProps)) {
    root.style.setProperty(prop, val);
    appliedInlineProps.add(prop);
  }
}

function persistLocal(config: ThemeConfig) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
    localStorage.setItem(LEGACY_KEY, config.mode);
  } catch {
    // Ignore storage quota / private mode failures.
  }
}

function notify() {
  apply();
  listeners.forEach((listener) => listener());
}

media?.addEventListener("change", () => {
  if (current.mode === "system") notify();
});

/** Register gateway persistence hook (wired by `prefs.ts`). */
export function registerThemeSync(handler: (config: ThemeConfig) => void) {
  syncHandler = handler;
}

/** Hydrate from gateway prefs without triggering a write loop. */
export function hydrateThemeConfig(value: unknown) {
  const next = cleanThemeConfig(value, current);
  if (JSON.stringify(next) === JSON.stringify(current)) return;
  current = next;
  persistLocal(current);
  notify();
}

export function getThemeConfig(): ThemeConfig {
  return current;
}

export function updateThemeConfig(change: Partial<ThemeConfig>) {
  current = cleanThemeConfig({ ...current, ...change }, current);
  persistLocal(current);
  notify();
  syncHandler?.(current);
}

/**
 * Pick a concrete theme from the Light or Dark gallery.
 * Updates that polarity's preferred theme and switches `mode` when needed
 * so the user immediately previews what they clicked.
 */
export function selectTheme(id: ThemeId) {
  const spec = themeSpec(id);
  const resolved = resolvePolarity(current.mode);
  if (spec.polarity === "light") {
    const nextMode: ThemeMode = resolved === "light" ? current.mode : "light";
    updateThemeConfig({ lightTheme: spec.id as LightThemeId, mode: nextMode });
  } else {
    const nextMode: ThemeMode = resolved === "dark" ? current.mode : "dark";
    updateThemeConfig({ darkTheme: spec.id as DarkThemeId, mode: nextMode });
  }
}

export function resetThemeConfig() {
  current = { ...DEFAULT_THEME_CONFIG, overrides: {} };
  persistLocal(current);
  notify();
  syncHandler?.(current);
}

export function setTheme(mode: ThemeMode) {
  updateThemeConfig({ mode });
}

export function useTheme(): ThemeMode {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current.mode,
  );
}

export function useThemeConfig(): ThemeConfig {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current,
  );
}

export function useResolvedTheme(): { polarity: ThemePolarity; themeId: ThemeId; spec: ThemeSpec } {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => resolvedSnapshot,
  );
}

apply();
