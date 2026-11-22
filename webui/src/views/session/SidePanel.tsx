// The panel beside the transcript: the plan, the changes under review, the
// project's files, a terminal and the agents at work. Its width is the
// reader's to set.

import { Maximize2, Minimize2, X } from "lucide-react";
import { lazy, Suspense, useRef, type ComponentType } from "react";
import { setPrefs, usePrefs } from "../../core/prefs";
import type { Block, Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { AgentsTab, ChangesTab, FilesTab, PlanTab } from "../Inspector";

const m = defineMessages(
  {
    plan: "Plan",
    review: "Review",
    files: "Files",
    terminal: "Terminal",
    agents: "Agents",
    resize: "Resize the panel",
    maximize: "Fill the window",
    restore: "Restore the panel",
    close: "Close the panel",
    panel: "Side panel",
  },
  {
    plan: "计划",
    review: "审阅",
    files: "文件",
    terminal: "终端",
    agents: "代理",
    resize: "调整面板宽度",
    maximize: "铺满窗口",
    restore: "还原面板",
    close: "关闭面板",
    panel: "侧面板",
  },
);

export type PanelTab = "plan" | "review" | "files" | "terminal" | "agents";
export const PANEL_TABS: PanelTab[] = ["plan", "review", "files", "terminal", "agents"];

interface DockProps {
  cwd: string;
  onInsert?: (text: string) => void;
  refreshKey?: number | string;
}

// The workspace tools ship as their own modules and load when first opened.
const modules = import.meta.glob<Record<string, ComponentType<DockProps>>>("../dock/{Files,Review,Terminal}.tsx");

function tool(name: "Files" | "Review" | "Terminal"): ComponentType<DockProps> | null {
  const load = modules[`../dock/${name}.tsx`];
  return load ? lazy(() => load().then((module) => ({ default: module[name] }))) : null;
}

const Files = tool("Files");
const Review = tool("Review");
const Terminal = tool("Terminal");

interface Props {
  id: string;
  tab: PanelTab;
  onTab: (tab: PanelTab) => void;
  status: Status;
  cwd: string | null;
  home?: string;
  blocks: Block[];
  /** The session is at rest: what changed on disk is read again. */
  idle: boolean;
  /** Bumped whenever a turn ends. */
  revision: number;
  maximized: boolean;
  onMaximize: (value: boolean) => void;
  onClose: () => void;
  onInsert: (text: string) => void;
}

export const MIN_PANEL = 300;

export function SidePanel({
  id,
  tab,
  onTab,
  status,
  cwd,
  home,
  blocks,
  idle,
  revision,
  maximized,
  onMaximize,
  onClose,
  onInsert,
}: Props) {
  useLang();
  const prefs = usePrefs();
  const drag = useRef<{ x: number; width: number } | null>(null);

  const startResize = (event: React.PointerEvent<HTMLDivElement>) => {
    drag.current = { x: event.clientX, width: prefs.dockWidth };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const resize = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    const limit = Math.max(MIN_PANEL, window.innerWidth - 560);
    const width = drag.current.width + (drag.current.x - event.clientX);
    setPrefs({ dockWidth: Math.round(Math.min(limit, Math.max(MIN_PANEL, width))) });
  };
  const stopResize = () => {
    drag.current = null;
  };

  const waiting = <p className="quiet side-wait">…</p>;
  return (
    <aside className="inspector side" aria-label={m("panel")} data-tab={tab}>
      <div
        className="side-grip"
        role="separator"
        aria-orientation="vertical"
        aria-label={m("resize")}
        tabIndex={0}
        onPointerDown={startResize}
        onPointerMove={resize}
        onPointerUp={stopResize}
        onPointerCancel={stopResize}
        onDoubleClick={() => setPrefs({ dockWidth: 360 })}
        onKeyDown={(event) => {
          if (event.key === "ArrowLeft") setPrefs({ dockWidth: prefs.dockWidth + 24 });
          if (event.key === "ArrowRight") setPrefs({ dockWidth: Math.max(MIN_PANEL, prefs.dockWidth - 24) });
        }}
      />
      <div className="side-head">
        <div className="tabs" role="tablist">
          {PANEL_TABS.map((name) => (
            <button key={name} role="tab" aria-selected={tab === name} onClick={() => onTab(name)}>
              {m(name)}
            </button>
          ))}
        </div>
        <button
          className="icon-btn"
          onClick={() => onMaximize(!maximized)}
          aria-label={m(maximized ? "restore" : "maximize")}
          title={m(maximized ? "restore" : "maximize")}
        >
          {maximized ? <Minimize2 size={14} strokeWidth={1.75} /> : <Maximize2 size={14} strokeWidth={1.75} />}
        </button>
        <button className="icon-btn" onClick={onClose} aria-label={m("close")} title={m("close")}>
          <X size={15} strokeWidth={1.75} />
        </button>
      </div>
      <div className="side-body" role="tabpanel">
        {tab === "plan" && <PlanTab status={status} cwd={cwd} home={home} />}
        {tab === "agents" && <AgentsTab blocks={blocks} />}
        <Suspense fallback={waiting}>
          {tab === "review" &&
            (Review && cwd ? (
              <Review cwd={cwd} onInsert={onInsert} refreshKey={revision} />
            ) : (
              <ChangesTab id={id} idle={idle} />
            ))}
          {tab === "files" &&
            (Files && cwd ? <Files cwd={cwd} onInsert={onInsert} /> : <FilesTab blocks={blocks} cwd={cwd} />)}
          {/* A terminal keeps its screen while another tab is shown. */}
          {Terminal && cwd && (
            <div className="side-keep" hidden={tab !== "terminal"}>
              <TerminalHost cwd={cwd} onInsert={onInsert} active={tab === "terminal"} />
            </div>
          )}
        </Suspense>
      </div>
    </aside>
  );
}

/** Mount the terminal on first use and keep it mounted afterwards. */
function TerminalHost({ cwd, onInsert, active }: { cwd: string; onInsert: (text: string) => void; active: boolean }) {
  const opened = useRef(false);
  if (active) opened.current = true;
  if (!opened.current || !Terminal) return null;
  return <Terminal cwd={cwd} onInsert={onInsert} />;
}
