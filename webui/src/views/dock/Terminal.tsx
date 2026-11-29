// Integrated terminal panel using xterm.js and the gateway's pty WebSocket API.

import { FitAddon } from "@xterm/addon-fit";
import { Terminal as XTerm, type ITheme } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";
import { CornerDownLeft, Eraser, Pencil, Plus, RefreshCw, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, errorText } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import { Button, Empty, toast } from "../../ui/form";
import {
  decodeBase64Bytes,
  parseTerminalFrame,
  terminalApi,
  type TerminalClientFrame,
  type TerminalInfo,
} from "./terminalApi";
import "../../styles/dock-terminal.css";

const m = defineMessages(
  {
    tabsLabel: "Terminals",
    newTerminal: "New terminal",
    renameTerminal: "Rename terminal",
    closeTerminal: "Close terminal",
    clearScrollback: "Clear screen",
    sendSelection: "Send to chat",
    sendSelectionTitle: "Insert selected terminal text into composer",
    selectionSent: "Inserted terminal selection into composer",
    reconnect: "Reconnect",
    connecting: "Connecting…",
    disconnected: "Connection closed.",
    exited: "Shell exited with code {code}.",
    empty: "No open terminals for this folder.",
    loading: "Starting terminal…",
    closedTab: "Closed {title}",
  },
  {
    tabsLabel: "终端标签",
    newTerminal: "新建终端",
    renameTerminal: "重命名终端",
    closeTerminal: "关闭终端",
    clearScrollback: "清屏",
    sendSelection: "发送到对话",
    sendSelectionTitle: "将终端选中的文本插入输入框",
    selectionSent: "已将终端选中内容插入输入框",
    reconnect: "重新连接",
    connecting: "连接中…",
    disconnected: "连接已断开。",
    exited: "Shell 已退出（退出码 {code}）。",
    empty: "此目录没有打开的终端。",
    loading: "正在启动终端…",
    closedTab: "已关闭 {title}",
  },
);

type SocketState = "idle" | "connecting" | "open" | "disconnected";

// Deduplicate initial auto-create per `cwd` across React StrictMode double mounts.
const autoCreateInFlight = new Map<string, Promise<TerminalInfo>>();

function readToken(name: string): string {
  return window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Build an xterm.js color theme strictly from the Seal design tokens. */
function readXtermTheme(): ITheme {
  const dark = document.documentElement.dataset.theme === "dark";
  const paper = readToken("--paper");
  const paper2 = readToken("--paper-2");
  const paper3 = readToken("--paper-3");
  const ink = readToken("--ink");
  const ink2 = readToken("--ink-2");
  const ink3 = readToken("--ink-3");
  const cinnabar = readToken("--cinnabar");
  const cinnabarInk = readToken("--cinnabar-ink");
  const onCinnabar = readToken("--on-cinnabar");
  const gold = readToken("--gold");
  const goldFill = readToken("--gold-fill");
  const selection = readToken("--selection");
  const agent1 = readToken("--agent-1");
  const agent3 = readToken("--agent-3");
  const agent4 = readToken("--agent-4");
  const agent5 = readToken("--agent-5");
  const synMeta = readToken("--syn-meta");
  const synNumber = readToken("--syn-number");

  return {
    background: paper2,
    foreground: ink,
    cursor: cinnabar,
    cursorAccent: onCinnabar,
    selectionBackground: selection,
    selectionForeground: ink,
    selectionInactiveBackground: paper3,
    black: dark ? paper3 : ink,
    red: cinnabar,
    green: gold,
    yellow: goldFill,
    blue: agent4,
    magenta: agent3,
    cyan: agent5,
    white: ink2,
    brightBlack: ink3,
    brightRed: cinnabarInk,
    brightGreen: agent1,
    brightYellow: gold,
    brightBlue: ink2,
    brightMagenta: synMeta,
    brightCyan: synNumber,
    brightWhite: dark ? ink : paper,
  };
}

export function Terminal({ cwd, onInsert }: { cwd: string; onInsert?: (text: string) => void }) {
  useLang();

  const [terminals, setTerminals] = useState<TerminalInfo[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [unsupported, setUnsupported] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  const [socketState, setSocketState] = useState<SocketState>("idle");
  const [reconnectTick, setReconnectTick] = useState(0);
  const [hasSelection, setHasSelection] = useState(false);

  // Inline tab rename state
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");

  // Imperative handles for xterm.js, FitAddon, and active WebSocket
  const hostRef = useRef<HTMLDivElement>(null);
  const termRef = useRef<XTerm | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const lastSizeRef = useRef<{ cols: number; rows: number }>({ cols: 0, rows: 0 });

  const sendFrame = useCallback((frame: TerminalClientFrame) => {
    const ws = socketRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(frame));
    }
  }, []);

  const fitAndResize = useCallback(
    (forceSend = false) => {
      const host = hostRef.current;
      const term = termRef.current;
      const fit = fitRef.current;
      if (!host || !term || !fit) return;
      if (host.clientWidth < 40 || host.clientHeight < 40) return;
      try {
        fit.fit();
      } catch {
        return;
      }
      const { cols, rows } = term;
      if (cols < 2 || rows < 1) return;
      if (forceSend || cols !== lastSizeRef.current.cols || rows !== lastSizeRef.current.rows) {
        lastSizeRef.current = { cols, rows };
        sendFrame({ type: "resize", cols, rows });
      }
    },
    [sendFrame],
  );

  const proposedDimensions = useCallback(() => {
    const dims = fitRef.current?.proposeDimensions();
    if (dims && dims.cols >= 2 && dims.rows >= 1) {
      return { cols: dims.cols, rows: dims.rows };
    }
    return { cols: 80, rows: 24 };
  }, []);

  const createTerminal = useCallback(async () => {
    if (creating) return;
    setCreating(true);
    try {
      const dims = proposedDimensions();
      const created = await terminalApi.create(cwd, dims);
      setUnsupported(null);
      setLoadError(null);
      setTerminals((prev) => [...prev, created]);
      setActiveId(created.id);
    } catch (error) {
      if (error instanceof ApiError && error.status === 501) {
        setUnsupported(error.message);
      } else {
        toast(errorText(error), "error");
      }
    } finally {
      setCreating(false);
    }
  }, [cwd, creating, proposedDimensions]);

  // Load terminals for `cwd` and auto-create the first shell if none exists.
  useEffect(() => {
    let alive = true;
    setLoading(true);
    setUnsupported(null);
    setLoadError(null);
    setRenamingId(null);
    setTerminals([]);
    setActiveId(null);

    void (async () => {
      try {
        const listed = await terminalApi.list(cwd);
        if (!alive) return;
        if (listed.terminals.length > 0) {
          setTerminals(listed.terminals);
          setActiveId(listed.terminals[0].id);
          setLoading(false);
          return;
        }
        let pending = autoCreateInFlight.get(cwd);
        if (!pending) {
          const dims = proposedDimensions();
          pending = terminalApi.create(cwd, dims).finally(() => {
            autoCreateInFlight.delete(cwd);
          });
          autoCreateInFlight.set(cwd, pending);
        }
        const created = await pending;
        if (!alive) return;
        setTerminals([created]);
        setActiveId(created.id);
        setLoading(false);
      } catch (error) {
        if (!alive) return;
        if (error instanceof ApiError && error.status === 501) {
          setUnsupported(error.message);
        } else {
          setLoadError(errorText(error));
        }
        setLoading(false);
      }
    })();

    return () => {
      alive = false;
    };
  }, [cwd, proposedDimensions]);

  // Mount xterm.js once the stage container is rendered; observe theme & resize.
  const hasStage = !unsupported && !loadError && activeId !== null;

  useEffect(() => {
    if (!hasStage || !hostRef.current) return;
    const host = hostRef.current;

    const term = new XTerm({
      fontFamily: readToken("--font-mono") || "ui-monospace, Menlo, Consolas, monospace",
      fontSize: 12,
      lineHeight: 1.4,
      cursorBlink: true,
      scrollback: 5000,
      theme: readXtermTheme(),
      allowProposedApi: false,
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host);

    termRef.current = term;
    fitRef.current = fit;

    const dataSub = term.onData((data) => {
      sendFrame({ type: "input", data });
    });

    const selectionSub = term.onSelectionChange(() => {
      setHasSelection(Boolean(term.getSelection()));
    });

    let rafId = 0;
    const scheduleFit = () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        fitAndResize(false);
      });
    };

    const resizeObserver = new ResizeObserver(scheduleFit);
    resizeObserver.observe(host);

    const themeObserver = new MutationObserver(() => {
      term.options.theme = readXtermTheme();
      const font = readToken("--font-mono");
      if (font) term.options.fontFamily = font;
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "data-palette", "data-contrast", "style", "data-size"],
    });

    scheduleFit();

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      themeObserver.disconnect();
      dataSub.dispose();
      selectionSub.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
      setHasSelection(false);
    };
  }, [hasStage, fitAndResize, sendFrame]);

  // Connect WebSocket for the active terminal id.
  useEffect(() => {
    if (!activeId || unsupported || loadError) {
      setSocketState("idle");
      return;
    }
    let closedByEffect = false;
    setSocketState("connecting");
    lastSizeRef.current = { cols: 0, rows: 0 };

    const ws = new WebSocket(terminalApi.socketUrl(activeId));
    socketRef.current = ws;

    ws.addEventListener("open", () => {
      if (closedByEffect) return;
      setSocketState("open");
      fitAndResize(true);
      termRef.current?.focus();
    });

    ws.addEventListener("message", (event) => {
      if (closedByEffect || typeof event.data !== "string") return;
      const frame = parseTerminalFrame(event.data);
      if (!frame) return;
      const term = termRef.current;
      if (frame.type === "snapshot") {
        term?.reset();
        const bytes = decodeBase64Bytes(frame.data);
        if (bytes.length > 0) term?.write(bytes);
        setTerminals((prev) =>
          prev.map((item) =>
            item.id === activeId
              ? { ...item, alive: frame.alive, exit_code: frame.exit_code }
              : item,
          ),
        );
      } else if (frame.type === "output") {
        const bytes = decodeBase64Bytes(frame.data);
        if (bytes.length > 0) term?.write(bytes);
      } else if (frame.type === "exit") {
        setTerminals((prev) =>
          prev.map((item) =>
            item.id === activeId ? { ...item, alive: false, exit_code: frame.code } : item,
          ),
        );
      }
    });

    ws.addEventListener("close", (event) => {
      if (closedByEffect) return;
      if (socketRef.current === ws) socketRef.current = null;
      // 1001 Going Away indicates the terminal was deleted on the gateway.
      if (event.code === 1001) {
        setTerminals((prev) => {
          const remaining = prev.filter((item) => item.id !== activeId);
          setActiveId(remaining[0]?.id ?? null);
          return remaining;
        });
        setSocketState("idle");
      } else {
        setSocketState("disconnected");
      }
    });

    ws.addEventListener("error", () => {
      if (closedByEffect) return;
      setSocketState("disconnected");
    });

    return () => {
      closedByEffect = true;
      if (socketRef.current === ws) socketRef.current = null;
      if (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN) {
        ws.close();
      }
    };
  }, [activeId, reconnectTick, unsupported, loadError, fitAndResize]);

  const startRename = (item: TerminalInfo) => {
    setRenamingId(item.id);
    setRenameDraft(item.title);
  };

  const commitRename = async (item: TerminalInfo) => {
    const next = renameDraft.trim();
    setRenamingId(null);
    if (!next || next === item.title) return;
    try {
      const updated = await terminalApi.rename(item.id, next);
      setTerminals((prev) => prev.map((entry) => (entry.id === item.id ? updated : entry)));
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

  const closeTerminal = async (item: TerminalInfo) => {
    try {
      await terminalApi.remove(item.id);
      setTerminals((prev) => {
        const index = prev.findIndex((entry) => entry.id === item.id);
        const remaining = prev.filter((entry) => entry.id !== item.id);
        if (activeId === item.id) {
          const fallback = remaining[Math.min(index, remaining.length - 1)] ?? null;
          setActiveId(fallback?.id ?? null);
        }
        return remaining;
      });
      toast(m("closedTab", { title: item.title }));
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

  const handleClear = () => {
    termRef.current?.clear();
    sendFrame({ type: "clear" });
    termRef.current?.focus();
  };

  const handleSendSelection = () => {
    if (!onInsert || !termRef.current) return;
    const selected = termRef.current.getSelection();
    if (!selected.trim()) return;
    const formatted = selected.includes("\n")
      ? `\`\`\`\n${selected.replace(/\n$/, "")}\n\`\`\`\n`
      : `\`${selected.trim()}\` `;
    onInsert(formatted);
    toast(m("selectionSent"));
  };

  const activeTerminal = terminals.find((item) => item.id === activeId) ?? null;

  if (unsupported) {
    return (
      <div className="dock-term">
        <div className="dock-term-empty">
          <Empty>{unsupported}</Empty>
        </div>
      </div>
    );
  }

  if (loadError) {
    return (
      <div className="dock-term">
        <div className="dock-term-empty">
          <p className="inline-error">{loadError}</p>
          <Button kind="plain" onClick={() => void createTerminal()}>
            {m("newTerminal")}
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div className="dock-term">
      <header className="dock-term-bar">
        <div className="dock-term-tabs" role="tablist" aria-label={m("tabsLabel")}>
          {terminals.map((item) => {
            const active = item.id === activeId;
            const dotState = item.alive
              ? "alive"
              : item.exit_code && item.exit_code !== 0
                ? "failed"
                : "exited";
            return (
              <div
                key={item.id}
                className="dock-term-tab"
                data-active={active || undefined}
                role="presentation"
              >
                {renamingId === item.id ? (
                  <input
                    className="dock-term-rename"
                    value={renameDraft}
                    autoFocus
                    aria-label={m("renameTerminal")}
                    maxLength={80}
                    onChange={(event) => setRenameDraft(event.target.value)}
                    onBlur={() => void commitRename(item)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        void commitRename(item);
                      } else if (event.key === "Escape") {
                        event.preventDefault();
                        setRenamingId(null);
                      }
                    }}
                  />
                ) : (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className="dock-term-tab-btn"
                    title={item.title}
                    onClick={() => {
                      setActiveId(item.id);
                      termRef.current?.focus();
                    }}
                    onDoubleClick={() => startRename(item)}
                  >
                    <span className="dock-term-dot" data-state={dotState} aria-hidden />
                    <span className="dock-term-tab-title">{item.title}</span>
                  </button>
                )}

                <button
                  type="button"
                  className="dock-term-close"
                  aria-label={`${m("closeTerminal")}: ${item.title}`}
                  title={m("closeTerminal")}
                  onClick={() => void closeTerminal(item)}
                >
                  <X size={12} strokeWidth={1.75} />
                </button>
              </div>
            );
          })}

          <button
            type="button"
            className="icon-btn"
            style={{ width: 26, height: 26 }}
            disabled={creating}
            aria-label={m("newTerminal")}
            title={m("newTerminal")}
            onClick={() => void createTerminal()}
          >
            <Plus size={14} strokeWidth={1.75} />
          </button>
        </div>

        <div className="dock-term-actions">
          {onInsert && hasSelection && (
            <Button
              kind="plain"
              title={m("sendSelectionTitle")}
              onClick={handleSendSelection}
            >
              <CornerDownLeft size={12} strokeWidth={1.75} aria-hidden />
              {m("sendSelection")}
            </Button>
          )}

          {activeTerminal && (
            <button
              type="button"
              className="icon-btn"
              aria-label={m("renameTerminal")}
              title={m("renameTerminal")}
              onClick={() => startRename(activeTerminal)}
            >
              <Pencil size={13} strokeWidth={1.75} />
            </button>
          )}

          {activeTerminal && socketState === "open" && (
            <button
              type="button"
              className="icon-btn"
              aria-label={m("clearScrollback")}
              title={m("clearScrollback")}
              onClick={handleClear}
            >
              <Eraser size={13} strokeWidth={1.75} />
            </button>
          )}

          {activeTerminal && socketState === "disconnected" && (
            <Button
              kind="plain"
              onClick={() => setReconnectTick((tick) => tick + 1)}
            >
              <RefreshCw size={12} strokeWidth={1.75} aria-hidden />
              {m("reconnect")}
            </Button>
          )}
        </div>
      </header>

      {activeTerminal && socketState === "disconnected" && (
        <div className="dock-term-banner" data-tone="warn" role="status">
          <span>{m("disconnected")}</span>
          <Button kind="plain" onClick={() => setReconnectTick((tick) => tick + 1)}>
            {m("reconnect")}
          </Button>
        </div>
      )}

      {activeTerminal && !activeTerminal.alive && activeTerminal.exit_code !== null && (
        <div
          className="dock-term-banner"
          data-tone={activeTerminal.exit_code === 0 ? "live" : "warn"}
          role="status"
        >
          <span>{m("exited", { code: activeTerminal.exit_code })}</span>
          <Button kind="plain" busy={creating} onClick={() => void createTerminal()}>
            {m("newTerminal")}
          </Button>
        </div>
      )}

      {loading && terminals.length === 0 ? (
        <div className="dock-term-empty">
          <p className="quiet">{m("loading")}</p>
        </div>
      ) : activeId === null ? (
        <div className="dock-term-empty">
          <Empty
            action={
              <Button kind="plain" busy={creating} onClick={() => void createTerminal()}>
                <Plus size={13} strokeWidth={1.75} aria-hidden />
                {m("newTerminal")}
              </Button>
            }
          >
            {m("empty")}
          </Empty>
        </div>
      ) : (
        <div className="dock-term-stage" onClick={() => termRef.current?.focus()}>
          <div className="dock-term-host" ref={hostRef} />
        </div>
      )}
    </div>
  );
}
