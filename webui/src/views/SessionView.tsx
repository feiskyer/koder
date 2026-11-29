import { ArrowDown, History, Quote, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api } from "../core/api";
import { useCommand } from "../core/commands";
import { cost, tokens } from "../core/format";
import { usePrefs } from "../core/prefs";
import { store, useSession, useStore } from "../core/store";
import type { Status, UserBlock } from "../core/types";
import { errorText, http } from "../core/http";
import { defineMessages, t } from "../i18n";
import { toast } from "../ui/form";
import { FileOpenContext } from "../ui/Markdown";
import { BlockView, DelegationView, DetailContext, Explored } from "./blocks";
import { Composer, QueueStrip } from "./Composer";
import { RequestCard } from "./RequestCard";
import { FindBar } from "./session/FindBar";
import { Header } from "./session/Header";
import { AssistantFeedback, UserActions } from "./session/MessageActions";
import { MIN_PANEL, SidePanel, type FileTarget, type PanelTab } from "./session/SidePanel";
import { fallbackSecondTab, loadPanelState, savePanelState } from "./session/panelState";
import { TurnChanges } from "./session/TurnChanges";
import { TurnRail, turnAnchor } from "./session/TurnRail";
import { foldTurn, groupTurns, type Shown } from "./session/turns";
import { WorkFold } from "./session/WorkFold";
import "../styles/session.css";

const m = defineMessages(
  {
    heldTerminal: "This session is open in a terminal (pid {pid}). You can read it here; to write, close it there first.",
    heldOther: "This session is being driven by another Koder process (pid {pid}). You can read it here; to write, close it there first.",
    again: "Check again",
    copy: "Continue in a copy",
    loadEarlier: "Load earlier",
    loadingEarlier: "Loading…",
    quote: "Quote",
    continueGen: "Continue generating",
    continuePrompt: "Continue from where you left off.",
  },
  {
    heldTerminal: "此会话正在终端中打开（进程 {pid}）。这里可以阅读；要在这里继续，请先在那边关闭它。",
    heldOther: "此会话正由另一个 Koder 进程驱动（进程 {pid}）。这里可以阅读；要在这里继续，请先在那边关闭它。",
    again: "重新检查",
    copy: "在副本中继续",
    loadEarlier: "加载更早消息",
    loadingEarlier: "加载中…",
    quote: "引用",
    continueGen: "继续生成",
    continuePrompt: "请从刚才中断的地方继续完成。",
  },
);

interface Props {
  id: string;
  home?: string;
  onNav: () => void;
  onGone: () => void;
  onOpen: (session: string) => void;
  onShortcuts: () => void;
}

function StatusBar({ status, connected }: { status: Status; connected: boolean }) {
  const context = status.context;
  return (
    <footer className="statusbar mono num">
      {!connected && <span className="offline">{t("status.offline")}</span>}
      {context && (
        <>
          <span>
            <b>{tokens(context.input)}</b> {t("status.in")} · <b>{tokens(context.output)}</b> {t("status.out")}
          </span>
          {context.cache_hit_rate !== null && (
            <span>
              {t("status.cache")} <b>{Math.round(context.cache_hit_rate * 100)}%</b>
            </span>
          )}
        </>
      )}
      {status.cost && !status.cost.unavailable && status.cost.total > 0 && (
        <span>
          <b>{cost(status.cost.total)}</b>
          {status.cost.completeness !== "complete" ? "+" : ""}
        </span>
      )}
      <span className="spacer" />
      {status.pr && (
        <a href={status.pr.url} target="_blank" rel="noreferrer noopener">
          PR #{status.pr.number} · {status.pr.state}
        </a>
      )}
    </footer>
  );
}

export function SessionView({ id, home, onNav, onGone, onOpen, onShortcuts }: Props) {
  const view = useSession(id);
  const prefs = usePrefs();
  const { snapshot, blocks } = view;
  const pinned = useStore((s) => Boolean(s.library[id]?.pinned));
  const [initialPanel] = useState(() => loadPanelState(id));
  const [panel, setPanelState] = useState<boolean>(initialPanel.open);
  const [tab, setTabState] = useState<PanelTab>(initialPanel.tab);
  const [split, setSplitState] = useState<boolean>(initialPanel.split);
  const [secondTab, setSecondTabState] = useState<PanelTab>(initialPanel.secondTab);
  const [maximized, setMaximized] = useState(false);
  const [finding, setFinding] = useState(false);
  const [edited, setEdited] = useState<{ text: string; nonce: number; mode?: "replace" | "append" } | null>(null);
  const [revision, setRevision] = useState(0);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [fileTarget, setFileTarget] = useState<FileTarget | null>(null);
  const [quote, setQuote] = useState<{ text: string; top: number; left: number } | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const column = useRef<HTMLDivElement>(null);
  const atTail = useRef(true);
  const [away, setAway] = useState(false);

  const setPanel = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      setPanelState((prev) => {
        const value = typeof next === "function" ? next(prev) : next;
        savePanelState(id, { open: value });
        return value;
      });
    },
    [id],
  );

  const setTab = useCallback(
    (next: PanelTab) => {
      setTabState(next);
      savePanelState(id, { tab: next });
    },
    [id],
  );

  const setSplit = useCallback(
    (next: boolean) => {
      setSplitState(next);
      savePanelState(id, { split: next });
    },
    [id],
  );

  const setSecondTab = useCallback(
    (next: PanelTab) => {
      setSecondTabState(next);
      savePanelState(id, { secondTab: next });
    },
    [id],
  );

  useEffect(() => {
    store.watch(id);
    return () => store.unwatch(id);
  }, [id]);

  // Follow the tail while the reader is at it; never pull them back down.
  useLayoutEffect(() => {
    const element = scroller.current;
    if (element && atTail.current) element.scrollTop = element.scrollHeight;
  }, [blocks, snapshot.requests.length, snapshot.queue.length]);

  const turns = useMemo(() => groupTurns(blocks), [blocks]);
  // What the person sent, oldest first, for the composer's ↑/↓ history.
  const sent = useMemo(
    () => blocks.flatMap((block) => (block.kind === "user" ? [block.text] : [])),
    [blocks],
  );
  const lastPlan = useMemo(() => {
    for (let index = blocks.length - 1; index >= 0; index -= 1) {
      const block = blocks[index];
      if (block.kind === "tool" && block.name === "todo_write") return block.id;
    }
    return null;
  }, [blocks]);
  // Tools named by an open approval are waiting for the person, not running.
  const waitingTools = useMemo(
    () =>
      new Set(
        snapshot.requests
          .filter((entry) => entry.kind === "approval")
          .map((entry) => entry.prompt.tool_name),
      ),
    [snapshot.requests],
  );

  const status = snapshot.status;
  const running = ["running", "awaiting_input", "cancelling", "starting"].includes(snapshot.mode);
  const request = snapshot.requests[0];
  const connected = store.connected;

  // A turn that comes to rest is read: the list shows no unread mark for it,
  // and the panel looks at the disk again.
  const wasRunning = useRef(running);
  useEffect(() => {
    if (wasRunning.current && !running) setRevision((value) => value + 1);
    wasRunning.current = running;
  }, [running]);
  useEffect(() => {
    if (view.loaded && !view.missing && !running) void store.flag(id, { read: true });
  }, [id, view.loaded, view.missing, running, revision]);

  // Find takes the browser's shortcut while a session is open.
  useCommand("find", () => setFinding(true));
  useCommand("togglePanel", () => setPanel((open) => !open));

  const insert = useCallback(
    (text: string) => setEdited({ text, nonce: Date.now(), mode: "append" }),
    [],
  );

  const openProjectFile = useCallback(
    (rawPath: string, line?: number) => {
      let path = rawPath.trim().replace(/^file:\/\//, "");
      if (view.cwd) {
        const prefix = view.cwd.endsWith("/") ? view.cwd : `${view.cwd}/`;
        if (path.startsWith(prefix)) path = path.slice(prefix.length);
      }
      path = path.replace(/^\.\//, "");
      if (!path) return;
      setFileTarget({ path, line, nonce: Date.now() });
      setTab("files");
      setPanel(true);
    },
    [view.cwd, setTab, setPanel],
  );

  const loadEarlier = useCallback(async () => {
    if (loadingOlder || snapshot.omitted <= 0) return;
    setLoadingOlder(true);
    const element = scroller.current;
    const prevHeight = element?.scrollHeight ?? 0;
    const prevTop = element?.scrollTop ?? 0;
    atTail.current = false;
    try {
      const page = await api.history(id, { before: snapshot.omitted, limit: 120 });
      store.prependHistory(id, page.blocks, page.omitted);
      requestAnimationFrame(() => {
        if (element) element.scrollTop = prevTop + (element.scrollHeight - prevHeight);
      });
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setLoadingOlder(false);
    }
  }, [id, loadingOlder, snapshot.omitted]);

  const updateQuote = useCallback(() => {
    const selection = window.getSelection();
    const container = column.current;
    if (!selection || selection.isCollapsed || !container) {
      setQuote(null);
      return;
    }
    const selectedText = selection.toString().trim();
    if (!selectedText) {
      setQuote(null);
      return;
    }
    const anchor = selection.anchorNode;
    const focus = selection.focusNode;
    if (!anchor || !focus || !container.contains(anchor) || !container.contains(focus)) {
      setQuote(null);
      return;
    }
    try {
      const rect = selection.getRangeAt(0).getBoundingClientRect();
      if (!rect.width && !rect.height) {
        setQuote(null);
        return;
      }
      const top = Math.max(56, rect.top - 38);
      const left = Math.min(window.innerWidth - 96, Math.max(24, rect.left + rect.width / 2));
      setQuote({ text: selectedText.slice(0, 4000), top, left });
    } catch {
      setQuote(null);
    }
  }, []);

  useEffect(() => {
    const dismiss = () => {
      const sel = window.getSelection();
      if (!sel || sel.isCollapsed) setQuote(null);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setQuote(null);
    };
    document.addEventListener("selectionchange", dismiss);
    window.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("selectionchange", dismiss);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  const applyQuote = () => {
    if (!quote) return;
    const quoted =
      quote.text
        .split("\n")
        .map((line) => `> ${line}`)
        .join("\n") + "\n\n";
    setEdited({ text: quoted, nonce: Date.now(), mode: "append" });
    setQuote(null);
    window.getSelection()?.removeAllRanges();
  };

  const jumpToTurn = useCallback((anchor: string) => {
    const target = document.getElementById(anchor);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const lastTurn = turns[turns.length - 1];
  const lastBlock = blocks[blocks.length - 1];
  const canContinue =
    !running &&
    !view.held &&
    view.loaded &&
    blocks.length > 0 &&
    (Boolean(snapshot.exit?.error) ||
      ["failed", "cancelled", "interrupted"].includes(lastTurn?.summary?.outcome ?? "") ||
      (lastBlock?.kind === "notice" && (lastBlock.level === "error" || lastBlock.level === "warning")));

  if (view.missing) {
    return (
      <main className="main">
        <p className="center-note">{t("session.missing")}</p>
      </main>
    );
  }

  const render = (block: Shown) =>
    block.kind === "explored" ? (
      <Explored key={block.id} group={block} cwd={view.cwd} />
    ) : block.kind === "delegation" ? (
      <DelegationView key={block.id} group={block} cwd={view.cwd} />
    ) : (
      <BlockView
        key={block.id}
        block={block}
        cwd={view.cwd}
        waiting={block.kind === "tool" && waitingTools.has(block.name)}
        compact={block.kind === "tool" && block.name === "todo_write" && block.id !== lastPlan}
        actions={
          block.kind === "user" ? (
            <UserActions session={id} blocks={blocks} block={block as UserBlock} busy={running} onOpen={onOpen} />
          ) : block.kind === "assistant" ? (
            <AssistantFeedback session={id} blockId={block.id} />
          ) : undefined
        }
      />
    );

  const width = Math.max(MIN_PANEL, prefs.dockWidth);
  return (
    <main
      className="main session"
      data-inspector={panel ? tab : undefined}
      data-maximized={(panel && maximized) || undefined}
      data-mode={snapshot.mode}
      style={{ "--inspector-width": `${width}px` } as never}
    >
      <Header
        id={id}
        status={status}
        cwd={view.cwd}
        home={home}
        live={view.live}
        pinned={pinned}
        panelOpen={panel}
        onNav={onNav}
        onFind={() => setFinding(true)}
        onPanel={() => setPanel(!panel)}
        onOpen={onOpen}
        onGone={onGone}
      />
      <div
        className="transcript"
        ref={scroller}
        onMouseUp={updateQuote}
        onKeyUp={updateQuote}
        onScroll={(event) => {
          const element = event.currentTarget;
          atTail.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
          setAway(!atTail.current);
          if (quote) setQuote(null);
        }}
      >
        <div className="transcript-tools">
          {finding && <FindBar target={column} revision={blocks} onClose={() => setFinding(false)} />}
          <TurnRail turns={turns} scroller={scroller} />
        </div>
        <FileOpenContext.Provider value={view.cwd ? openProjectFile : null}>
          <DetailContext.Provider value={prefs.detail}>
            <div className="column" ref={column} key={prefs.detail} data-detail={prefs.detail}>
              {!view.loaded && (
                <div className="skeleton-list tall" aria-label={t("session.loading")}>
                  {[52, 86, 74, 40, 90, 66].map((size) => (
                    <span key={size} style={{ width: `${size}%` }} />
                  ))}
                </div>
              )}
              {snapshot.omitted > 0 && (
                <div className="history-omitted" role="status">
                  <span>{t("session.olderOmitted", { count: snapshot.omitted })}</span>
                  <button
                    type="button"
                    className="btn btn-quiet"
                    disabled={loadingOlder}
                    onClick={() => void loadEarlier()}
                  >
                    <History size={13} strokeWidth={1.75} aria-hidden />
                    {m(loadingOlder ? "loadingEarlier" : "loadEarlier")}
                  </button>
                </div>
              )}
              {turns.map((turn, index) => {
                const live = running && !turn.summary && index === turns.length - 1;
                const folded = prefs.detail === "compact" ? foldTurn(turn, live) : null;
                return (
                  <section
                    key={turn.key}
                    className="turn"
                    id={turn.user ? turnAnchor(turn) : undefined}
                    data-turn={turn.user ? turn.number : undefined}
                  >
                    {turn.user && render(turn.user)}
                    {folded ? (
                      <>
                        <WorkFold steps={folded.steps} elapsed={turn.summary?.elapsed} live={live}>
                          {folded.work.map(render)}
                        </WorkFold>
                        {folded.rest.map(render)}
                      </>
                    ) : (
                      turn.body.map(render)
                    )}
                    <TurnChanges
                      body={turn.body}
                      cwd={view.cwd}
                      onOpenFile={view.cwd ? (path) => openProjectFile(path) : undefined}
                      onReview={() => {
                        setTab("review");
                        setPanel(true);
                      }}
                    />
                    {turn.summary && render(turn.summary)}
                  </section>
                );
              })}
              {snapshot.activity && running && !request && (
                <p className="activity" role="status">
                  <span className="pulse" aria-hidden />
                  <span>{snapshot.activity.word}</span>
                  <span className="mono num">
                    {[snapshot.activity.elapsed, ...snapshot.activity.detail].filter(Boolean).join(" · ")}
                  </span>
                </p>
              )}
              {snapshot.exit && (
                <p className="notice" data-level={snapshot.exit.error ? "error" : "info"}>
                  {snapshot.exit.error
                    ? t("session.exitedError", { error: snapshot.exit.error })
                    : t("session.exited")}
                </p>
              )}
              {canContinue && (
                <div className="continue-bar">
                  <button
                    type="button"
                    className="btn btn-quiet"
                    onClick={() =>
                      void api.submit(id, m("continuePrompt")).catch((error) => toast(errorText(error), "error"))
                    }
                  >
                    <RotateCcw size={13} strokeWidth={1.8} aria-hidden />
                    {m("continueGen")}
                  </button>
                </div>
              )}
            </div>
          </DetailContext.Provider>
        </FileOpenContext.Provider>
        {quote && (
          <button
            type="button"
            className="quote-pop"
            style={{ top: `${quote.top}px`, left: `${quote.left}px` }}
            onMouseDown={(event) => event.preventDefault()}
            onClick={applyQuote}
          >
            <Quote size={12} strokeWidth={2} aria-hidden />
            {m("quote")}
          </button>
        )}
      </div>
      <div className="dock">
        {away && (
          <button
            className="latest"
            onClick={() => {
              const element = scroller.current;
              if (element) element.scrollTop = element.scrollHeight;
            }}
          >
            <ArrowDown size={13} strokeWidth={2} />
            {t("composer.latest")}
          </button>
        )}
        <div className="column">
          {view.notice && <p className="toast" role="status">{view.notice}</p>}
          <QueueStrip
            session={id}
            queue={snapshot.queue}
            running={running}
            onEdit={(text) => setEdited({ text, nonce: Date.now() })}
          />
          {request && (
            <RequestCard session={id} request={request} waiting={snapshot.requests.length - 1} />
          )}
          {view.held && !view.live && (
            <div className="held" role="status">
              <p>{m(view.held.kind === "terminal" ? "heldTerminal" : "heldOther", { pid: view.held.pid })}</p>
              <span>
                <button className="btn btn-primary" onClick={() => store.reload(id)}>
                  {m("again")}
                </button>
                <button
                  className="btn btn-primary"
                  onClick={() =>
                    void http
                      .post<{ id: string }>(`/api/library/${encodeURIComponent(id)}/fork`, {})
                      .then(async (copy) => {
                        await store.refreshIndex();
                        onOpen(copy.id);
                      })
                      .catch((error) => toast(errorText(error), "error"))
                  }
                >
                  {m("copy")}
                </button>
              </span>
            </div>
          )}
          <Composer
            session={id}
            live={view.live && Boolean(snapshot.ready)}
            cwd={view.cwd}
            running={running}
            queue={snapshot.queue}
            suggestion={snapshot.suggestion}
            prefill={
              edited && edited.nonce > (view.prefill?.nonce ?? 0) ? edited : view.prefill
            }
            commands={snapshot.commands}
            history={sent}
            status={status}
            modes={snapshot.ready?.modes ?? []}
            onShortcuts={onShortcuts}
            disabled={request?.prompt.type === "text" || Boolean(view.held && !view.live)}
          />
        </div>
      </div>
      <StatusBar status={status} connected={connected} />
      {panel && (
        <SidePanel
          id={id}
          tab={tab}
          onTab={setTab}
          split={split}
          onSplit={setSplit}
          secondTab={secondTab === tab ? fallbackSecondTab(tab, secondTab) : secondTab}
          onSecondTab={setSecondTab}
          status={status}
          cwd={view.cwd}
          home={home}
          blocks={blocks}
          idle={!running}
          revision={revision}
          maximized={maximized}
          onMaximize={setMaximized}
          onClose={() => setPanel(false)}
          onInsert={insert}
          onCommand={(command) => void api.submit(id, command).catch((error) => toast(errorText(error), "error"))}
          targetFile={fileTarget}
          onJumpTurn={jumpToTurn}
        />
      )}
    </main>
  );
}
