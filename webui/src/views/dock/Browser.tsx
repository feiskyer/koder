// Lightweight in-app web preview panel for inspecting local dev servers.

import { CornerDownLeft, ExternalLink, Globe, RotateCw, X } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { defineMessages, useLang } from "../../i18n";
import { Button, toast } from "../../ui/form";
import "../../styles/dock-files.css";

const m = defineMessages(
  {
    urlLabel: "Preview URL",
    placeholder: "http://127.0.0.1:3000",
    go: "Go",
    reload: "Reload preview",
    openExternal: "Open in new tab",
    insertUrl: "Insert URL into composer",
    inserted: "Inserted {url}",
    clear: "Close preview",
    invalidProtocol: "Only http:// and https:// URLs can be previewed.",
    invalidUrl: "Enter a valid http:// or https:// address.",
    emptyLead: "Preview a local development server beside the transcript. Enter a URL above or pick a common localhost port.",
    frameNote: "Sites that disallow framing via X-Frame-Options or CSP can be opened in a new tab.",
    presetsLabel: "Localhost presets",
  },
  {
    urlLabel: "预览地址",
    placeholder: "http://127.0.0.1:3000",
    go: "前往",
    reload: "重新加载预览",
    openExternal: "在新标签页打开",
    insertUrl: "将地址插入输入框",
    inserted: "已插入 {url}",
    clear: "关闭预览",
    invalidProtocol: "仅支持预览 http:// 或 https:// 地址。",
    invalidUrl: "请输入有效的 http:// 或 https:// 地址。",
    emptyLead: "在对话旁预览本地开发服务器。可在上方输入地址，或点击常用本地端口。",
    frameNote: "若页面通过 X-Frame-Options 或 CSP 禁止嵌入，请使用新标签页打开。",
    presetsLabel: "常用本地端口",
  },
);

const PRESETS = [
  { label: ":3000", url: "http://127.0.0.1:3000" },
  { label: ":5173", url: "http://127.0.0.1:5173" },
  { label: ":8000", url: "http://127.0.0.1:8000" },
  { label: ":8080", url: "http://127.0.0.1:8080" },
];

function storageKey(cwd: string): string {
  return `koder.dock.browser:${cwd}`;
}

const BLOCKED_SCHEME = /^(?:javascript|data|file|vbscript|blob|about|mailto):/i;
const HOST_PORT =
  /^(?:localhost|\[::1\]|(?:\d{1,3}\.){3}\d{1,3}|[a-zA-Z0-9-]+\.[a-zA-Z0-9.-]+):\d+(?:[/?#]|$)/i;

function validatePreviewUrl(raw: string): { url: string } | { error: "invalidProtocol" | "invalidUrl" } {
  const trimmed = raw.trim();
  if (!trimmed) return { error: "invalidUrl" };
  if (BLOCKED_SCHEME.test(trimmed)) return { error: "invalidProtocol" };
  const hasScheme = !HOST_PORT.test(trimmed) && /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed);
  const candidate = hasScheme ? trimmed : `http://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return { error: "invalidUrl" };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { error: "invalidProtocol" };
  }
  return { url: parsed.toString() };
}

export function Browser({ cwd, onInsert }: { cwd: string; onInsert?: (text: string) => void }) {
  useLang();

  const [activeUrl, setActiveUrl] = useState<string>(() => {
    try {
      return window.sessionStorage.getItem(storageKey(cwd)) ?? "";
    } catch {
      return "";
    }
  });
  const [inputUrl, setInputUrl] = useState<string>(activeUrl);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  // Restore last URL for the active project directory when switching sessions.
  useEffect(() => {
    let saved = "";
    try {
      saved = window.sessionStorage.getItem(storageKey(cwd)) ?? "";
    } catch {
      saved = "";
    }
    setActiveUrl(saved);
    setInputUrl(saved);
    setError(null);
  }, [cwd]);

  const navigate = (raw: string) => {
    const result = validatePreviewUrl(raw);
    if ("error" in result) {
      setError(m(result.error));
      return;
    }
    setError(null);
    setActiveUrl(result.url);
    setInputUrl(result.url);
    setReloadTick((tick) => tick + 1);
    try {
      window.sessionStorage.setItem(storageKey(cwd), result.url);
    } catch {
      /* sessionStorage unavailable */
    }
  };

  const clearPreview = () => {
    setActiveUrl("");
    setInputUrl("");
    setError(null);
    try {
      window.sessionStorage.removeItem(storageKey(cwd));
    } catch {
      /* sessionStorage unavailable */
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    navigate(inputUrl);
  };

  const handleInsert = () => {
    if (!onInsert || !activeUrl) return;
    onInsert(`${activeUrl} `);
    toast(m("inserted", { url: activeUrl }));
  };

  return (
    <div className="dock-browser">
      <div className="dock-browser-bar">
        <form className="dock-browser-form" onSubmit={handleSubmit}>
          <input
            type="text"
            className="dock-browser-input"
            value={inputUrl}
            placeholder={m("placeholder")}
            aria-label={m("urlLabel")}
            spellCheck={false}
            autoComplete="off"
            onChange={(event) => {
              setInputUrl(event.target.value);
              if (error) setError(null);
            }}
          />
          <Button type="submit" kind="plain">
            {m("go")}
          </Button>
        </form>

        <div className="dock-browser-actions">
          <button
            type="button"
            className="icon-btn"
            disabled={!activeUrl}
            aria-label={m("reload")}
            title={m("reload")}
            onClick={() => setReloadTick((tick) => tick + 1)}
          >
            <RotateCw size={14} strokeWidth={1.75} />
          </button>

          {activeUrl ? (
            <a
              className="icon-btn"
              href={activeUrl}
              target="_blank"
              rel="noreferrer noopener"
              aria-label={m("openExternal")}
              title={m("openExternal")}
            >
              <ExternalLink size={14} strokeWidth={1.75} />
            </a>
          ) : (
            <button
              type="button"
              className="icon-btn"
              disabled
              aria-label={m("openExternal")}
              title={m("openExternal")}
            >
              <ExternalLink size={14} strokeWidth={1.75} />
            </button>
          )}

          {onInsert && (
            <button
              type="button"
              className="icon-btn"
              disabled={!activeUrl}
              aria-label={m("insertUrl")}
              title={m("insertUrl")}
              onClick={handleInsert}
            >
              <CornerDownLeft size={14} strokeWidth={1.75} />
            </button>
          )}

          {activeUrl && (
            <button
              type="button"
              className="icon-btn"
              aria-label={m("clear")}
              title={m("clear")}
              onClick={clearPreview}
            >
              <X size={14} strokeWidth={1.75} />
            </button>
          )}
        </div>
      </div>

      {error && (
        <p className="dock-browser-error" role="alert">
          {error}
        </p>
      )}

      {activeUrl ? (
        <>
          <iframe
            key={`${activeUrl}:${reloadTick}`}
            className="dock-browser-frame"
            src={activeUrl}
            title={activeUrl}
            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-modals allow-downloads"
            referrerPolicy="no-referrer"
          />
          <footer className="dock-browser-foot">
            <span className="dock-browser-foot-url" title={activeUrl}>
              {activeUrl}
            </span>
            <span>{m("frameNote")}</span>
          </footer>
        </>
      ) : (
        <div className="dock-browser-empty">
          <p>{m("emptyLead")}</p>
          <div className="dock-browser-presets" role="group" aria-label={m("presetsLabel")}>
            {PRESETS.map((preset) => (
              <button
                key={preset.url}
                type="button"
                className="dock-browser-preset"
                onClick={() => navigate(preset.url)}
              >
                <Globe size={13} strokeWidth={1.75} aria-hidden />
                <span>{preset.label}</span>
              </button>
            ))}
          </div>
          <p className="dock-browser-hint">{m("frameNote")}</p>
        </div>
      )}
    </div>
  );
}
