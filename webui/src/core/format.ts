import { t } from "../i18n";

export function tokens(count: number | undefined): string {
  const value = count ?? 0;
  if (value < 1000) return String(value);
  if (value < 1_000_000) return `${(value / 1000).toFixed(value < 10_000 ? 1 : 0)}k`;
  return `${(value / 1_000_000).toFixed(1)}M`;
}

export function duration(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds)) return "";
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)}s`;
  const whole = Math.round(seconds);
  if (whole < 3600) return `${Math.floor(whole / 60)}m ${String(whole % 60).padStart(2, "0")}s`;
  return `${Math.floor(whole / 3600)}h ${String(Math.floor((whole % 3600) / 60)).padStart(2, "0")}m`;
}

export function cost(value: number | undefined): string {
  if (!value || value <= 0) return "";
  return `$${value < 0.01 ? value.toFixed(4) : value.toFixed(2)}`;
}

/** Stored timestamps are UTC `YYYY-MM-DD HH:MM:SS`; session ids are local ISO times. */
export function parseTime(value: string | null | undefined): Date | null {
  if (!value) return null;
  const date = new Date(/T/.test(value) ? value : `${value.replace(" ", "T")}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function relativeTime(value: string | null | undefined, lang: string): string {
  const date = parseTime(value);
  if (!date) return "";
  const now = new Date();
  const seconds = (now.getTime() - date.getTime()) / 1000;
  if (seconds < 60) return t("time.now");
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
  const locale = lang === "zh" ? "zh-CN" : "en-US";
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString(locale, { hour: "2-digit", minute: "2-digit", hour12: false });
  }
  if (seconds < 7 * 86400) return date.toLocaleDateString(locale, { weekday: "short" });
  return date.toLocaleDateString(locale, { month: "short", day: "numeric" });
}

export function shortPath(path: string | null | undefined, home?: string): string {
  if (!path) return "";
  if (home && (path === home || path.startsWith(`${home}/`))) return `~${path.slice(home.length)}`;
  return path;
}

export function baseName(path: string | null | undefined): string {
  if (!path) return "";
  const parts = path.replace(/[\\/]+$/, "").split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

export function modelName(model: string | undefined): string {
  if (!model) return "";
  return model.replace(/^litellm\//, "").split("/").pop() ?? model;
}

export function parentPath(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, "");
  const at = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  return at > 0 ? trimmed.slice(0, at) : trimmed.slice(0, at + 1);
}
