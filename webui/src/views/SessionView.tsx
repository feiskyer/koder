import { ArrowDown, Menu as MenuIcon, PanelRight, Power, Trash2 } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api } from "../core/api";
import { cost, modelName, shortPath, tokens } from "../core/format";
import { store, useSession } from "../core/store";
import type { Status } from "../core/types";
import { t } from "../i18n";
import { TailPath } from "../ui/Inline";
import { Menu } from "../ui/Menu";
import { BlockView, DelegationView, Explored, groupBlocks } from "./blocks";
import { Composer, QueueStrip } from "./Composer";
import { Inspector, type InspectorTab } from "./Inspector";
import { RequestCard } from "./RequestCard";

interface Props {
  id: string;
  home?: string;
  onNav: () => void;
  onGone: () => void;
  onShortcuts: () => void;
}

const EFFORTS = ["low", "medium", "high", "xhigh", "max", "auto"];

function StatusBar({ status, connected }: { status: Status; connected: boolean }) {
  const context = status.context;
  const used = context ? Math.min(100, Math.max(0, context.used_percentage)) : 0;
  return (
    <footer className="statusbar mono num">
      {!connected && <span className="offline">{t("status.offline")}</span>}
      {context && (
        <>
          <span className="meter" title={`${used.toFixed(0)}%`}>
            <i style={{ width: `${used}%` }} />
          </span>
          <span>
            <b>{used.toFixed(0)}%</b> {t("status.context")}
          </span>
          <span>
            <b>{tokens(context.input)}</b> {t("status.in")} · <b>{tokens(context.output)}</b>{" "}
            {t("status.out")}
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
      {status.branch && <span>{status.branch}</span>}
      {status.pr && (
        <a href={status.pr.url} target="_blank" rel="noreferrer noopener">
          PR #{status.pr.number} · {status.pr.state}
        </a>
      )}
    </footer>
  );
}

export function SessionView({ id, home, onNav, onGone, onShortcuts }: Props) {
  const view = useSession(id);
  const { snapshot, blocks } = view;
  const [inspector, setInspector] = useState(() => window.innerWidth >= 1200);
  const [tab, setTab] = useState<InspectorTab>("plan");
  const [title, setTitle] = useState<string | null>(null);
  const [edited, setEdited] = useState<{ text: string; nonce: number } | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const [away, setAway] = useState(false);

  useEffect(() => {
    store.watch(id);
    return () => store.unwatch(id);
  }, [id]);

  // Follow the tail while the reader is at it; never pull them back down.
  useLayoutEffect(() => {
    const element = scroller.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [blocks, snapshot.requests.length, snapshot.queue.length]);

  const shown = useMemo(() => groupBlocks(blocks), [blocks]);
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
  const shownTitle = status.title || t("session.untitled");
  const connected = store.connected;

  const rename = async () => {
    const next = (title ?? "").trim();
    setTitle(null);
    if (next && next !== status.title) {
      await api.rename(id, next);
      void store.refreshIndex();
      store.unwatch(id);
      store.watch(id);
    }
  };

  const remove = async () => {
    if (!window.confirm(t("session.deleteConfirm"))) return;
    await api.remove(id);
    void store.refreshIndex();
    onGone();
  };

  if (view.missing) {
    return (
      <main className="main">
        <p className="center-note">{t("session.missing")}</p>
      </main>
    );
  }

  return (
    <main className="main session" data-inspector={inspector ? tab : undefined} data-mode={snapshot.mode}>
      <header className="topbar">
        <button className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <MenuIcon size={17} strokeWidth={1.75} />
        </button>
        {title === null ? (
          <h1>
            <button className="title" onClick={() => setTitle(status.title ?? "")} title={t("session.rename")}>
              {shownTitle}
            </button>
          </h1>
        ) : (
          <input
            className="title-input"
            autoFocus
            value={title}
            aria-label={t("session.rename")}
            onChange={(event) => setTitle(event.target.value)}
            onBlur={() => void rename()}
            onKeyDown={(event) => {
              if (event.key === "Enter") void rename();
              if (event.key === "Escape") setTitle(null);
            }}
          />
        )}
        {view.cwd && <TailPath className="crumb" path={shortPath(view.cwd, home)} />}
        <span className="spacer" />
        {status.model && (
          <Menu
            className="chip"
            label={t("status.model")}
            groups={[
              {
                title: t("status.effort"),
                items: EFFORTS.map((level) => ({
                  label: level,
                  checked: status.effort === level,
                  // The same command the terminal uses, visible in the transcript.
                  onSelect: () => void api.submit(id, `/effort ${level}`),
                })),
              },
              {
                items: [
                  {
                    label: t("menu.changeModel"),
                    onSelect: () => setEdited({ text: "/model ", nonce: Date.now() }),
                  },
                ],
              },
            ]}
          >
            <b>{status.model_name || modelName(status.model)}</b>
            {status.effort ? ` · ${status.effort}` : ""}
          </Menu>
        )}
        {status.permission_mode && (
          <Menu
            className="chip"
            label={t("status.mode")}
            dataMode={status.permission_mode}
            groups={[
              {
                items: [
                  {
                    label: t(status.plan_mode ? "menu.leavePlan" : "menu.enterPlan"),
                    onSelect: () => void api.submit(id, "/plan"),
                  },
                  { label: t("menu.permissions"), onSelect: () => void api.submit(id, "/permissions") },
                ],
              },
            ]}
          >
            {t("status.modeChip", { mode: status.permission_mode })}
          </Menu>
        )}
        {view.live && (
          <button className="icon-btn" title={t("session.stop")} aria-label={t("session.stop")} onClick={() => void api.stop(id)}>
            <Power size={15} strokeWidth={1.75} />
          </button>
        )}
        <button className="icon-btn" title={t("session.delete")} aria-label={t("session.delete")} onClick={() => void remove()}>
          <Trash2 size={15} strokeWidth={1.75} />
        </button>
        <button
          className="icon-btn"
          title={t("inspector.toggle")}
          aria-label={t("inspector.toggle")}
          aria-pressed={inspector}
          onClick={() => setInspector(!inspector)}
        >
          <PanelRight size={16} strokeWidth={1.75} />
        </button>
      </header>
      <div
        className="transcript"
        ref={scroller}
        onScroll={(event) => {
          const element = event.currentTarget;
          pinned.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
          setAway(!pinned.current);
        }}
      >
        <div className="column">
          {!view.loaded && (
            <div className="skeleton-list tall" aria-label={t("session.loading")}>
              {[52, 86, 74, 40, 90, 66].map((width) => (
                <span key={width} style={{ width: `${width}%` }} />
              ))}
            </div>
          )}
          {snapshot.omitted > 0 && (
            <p className="notice" data-level="info">
              {t("session.olderOmitted", { count: snapshot.omitted })}
            </p>
          )}
          {shown.map((block) =>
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
              />
            ),
          )}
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
        </div>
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
          <Composer
            session={id}
            running={running}
            queue={snapshot.queue}
            suggestion={snapshot.suggestion}
            prefill={
              edited && edited.nonce > (view.prefill?.nonce ?? 0) ? edited : view.prefill
            }
            commands={snapshot.commands}
            history={sent}
            onShortcuts={onShortcuts}
            disabled={request?.prompt.type === "text"}
          />
        </div>
      </div>
      <StatusBar status={status} connected={connected} />
      {inspector && (
        <Inspector
          id={id}
          tab={tab}
          onTab={setTab}
          status={status}
          cwd={view.cwd}
          home={home}
          blocks={blocks}
          idle={!running}
        />
      )}
    </main>
  );
}
