// The panel beside the transcript: the plan, the changes under review, the
// project's files, a terminal, the agents at work and a browser preview.
// Its width is the reader's to set, and it can split into two panes side by side.

import { Columns2, Maximize2, Minimize2, X } from "lucide-react";
import { lazy, Suspense, useRef, useState, type ComponentType } from "react";
import { setPrefs, usePrefs } from "../../core/prefs";
import type { Block, Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { ChangesTab, FilesTab, PlanTab } from "../Inspector";
import { AgentsPanel } from "./AgentsPanel";

const m = defineMessages(
  {
    plan: "Plan",
    review: "Review",
    files: "Files",
    terminal: "Terminal",
    agents: "Agents",
    browser: "Browser",
    resize: "Resize the panel",
    split: "Split panel",
    unsplit: "Single pane",
    maximize: "Fill the window",
    restore: "Restore the panel",
    close: "Close the panel",
    panel: "Side panel",
    secondPane: "Second pane",
    noTool: "This tool is not available in this build.",
  },
  {
    plan: "计划",
    review: "审阅",
    files: "文件",
    terminal: "终端",
    agents: "代理",
    browser: "预览",
    resize: "调整面板宽度",
    split: "分栏显示",
    unsplit: "单栏显示",
    maximize: "铺满窗口",
    restore: "还原面板",
    close: "关闭面板",
    panel: "侧面板",
    secondPane: "右侧分栏",
    noTool: "当前构建未包含此工具。",
  },
);

export type PanelTab = "plan" | "review" | "files" | "terminal" | "agents" | "browser";
export const PANEL_TABS: PanelTab[] = ["plan", "review", "files", "terminal", "agents", "browser"];

export interface FileTarget {
  path: string;
  line?: number;
  nonce: number;
}

interface DockProps {
  cwd: string;
  onInsert?: (text: string) => void;
  refreshKey?: number | string;
  targetFile?: FileTarget | null;
  blocks?: Block[];
}

// The workspace tools ship as their own modules and load when first opened.
const modules = import.meta.glob<Record<string, ComponentType<DockProps>>>(
  "../dock/{Files,Review,Terminal,Browser}.tsx",
);

function tool(name: "Files" | "Review" | "Terminal" | "Browser"): ComponentType<DockProps> | null {
  const load = modules[`../dock/${name}.tsx`];
  return load ? lazy(() => load().then((module) => ({ default: module[name] }))) : null;
}

const Files = tool("Files");
const Review = tool("Review");
const Terminal = tool("Terminal");
const Browser = tool("Browser");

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
  onCommand?: (command: string) => void;
  targetFile?: FileTarget | null;
  onJumpTurn?: (anchor: string) => void;
}

export const MIN_PANEL = 300;
const SPLIT_KEY = "koder.panel.splitTab";

function defaultSplitTab(primary: PanelTab): PanelTab {
  const saved = localStorage.getItem(SPLIT_KEY) as PanelTab | null;
  if (saved && PANEL_TABS.includes(saved) && saved !== primary) return saved;
  return primary === "terminal" ? "files" : "terminal";
}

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
  onCommand,
  targetFile,
  onJumpTurn,
}: Props) {
  useLang();
  const prefs = usePrefs();
  const [split, setSplit] = useState(false);
  const [secondTab, setSecondTabState] = useState<PanelTab>(() => defaultSplitTab(tab));
  const drag = useRef<{ x: number; width: number } | null>(null);

  const setSecondTab = (next: PanelTab) => {
    setSecondTabState(next);
    localStorage.setItem(SPLIT_KEY, next);
  };

  const toggleSplit = () => {
    const next = !split;
    setSplit(next);
    if (next) {
      if (secondTab === tab) setSecondTab(defaultSplitTab(tab));
      // Make room for two readable panes when the panel is narrow.
      if (!maximized && prefs.dockWidth < 680) {
        const limit = Math.max(MIN_PANEL, window.innerWidth - 480);
        setPrefs({ dockWidth: Math.round(Math.min(limit, 720)) });
      }
    }
  };

  const startResize = (event: React.PointerEvent<HTMLDivElement>) => {
    drag.current = { x: event.clientX, width: prefs.dockWidth };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const resize = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    const limit = Math.max(MIN_PANEL, window.innerWidth - 440);
    const width = drag.current.width + (drag.current.x - event.clientX);
    setPrefs({ dockWidth: Math.round(Math.min(limit, Math.max(MIN_PANEL, width))) });
  };
  const stopResize = () => {
    drag.current = null;
  };

  const waiting = <p className="quiet side-wait">…</p>;
  const renderPane = (activeTab: PanelTab, keepTerminal: boolean) => (
    <div className="side-body" role="tabpanel">
      {activeTab === "plan" && (
        <PlanTab status={status} cwd={cwd} home={home} blocks={blocks} onCommand={onCommand} onJumpTurn={onJumpTurn} />
      )}
      {activeTab === "agents" && <AgentsPanel id={id} blocks={blocks} cwd={cwd} onCommand={onCommand} />}
      <Suspense fallback={waiting}>
        {activeTab === "review" &&
          (Review && cwd ? (
            <Review cwd={cwd} onInsert={onInsert} refreshKey={revision} blocks={blocks} />
          ) : (
            <ChangesTab id={id} idle={idle} />
          ))}
        {activeTab === "files" &&
          (Files && cwd ? (
            <Files cwd={cwd} onInsert={onInsert} targetFile={targetFile} />
          ) : (
            <FilesTab blocks={blocks} cwd={cwd} />
          ))}
        {activeTab === "browser" &&
          (Browser && cwd ? <Browser cwd={cwd} onInsert={onInsert} /> : <p className="quiet side-wait">{m("noTool")}</p>)}
        {keepTerminal && Terminal && cwd && (
          <div className="side-keep" hidden={activeTab !== "terminal"}>
            <TerminalHost cwd={cwd} onInsert={onInsert} active={activeTab === "terminal"} />
          </div>
        )}
        {!keepTerminal && activeTab === "terminal" && Terminal && cwd && <Terminal cwd={cwd} onInsert={onInsert} />}
        {activeTab === "terminal" && (!Terminal || !cwd) && <p className="quiet side-wait">{m("noTool")}</p>}
      </Suspense>
    </div>
  );

  return (
    <aside
      className="inspector side"
      aria-label={m("panel")}
      data-tab={tab}
      data-split={split || undefined}
    >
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
        onDoubleClick={() => setPrefs({ dockWidth: split ? 720 : 380 })}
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
          onClick={toggleSplit}
          aria-pressed={split}
          aria-label={m(split ? "unsplit" : "split")}
          title={m(split ? "unsplit" : "split")}
        >
          <Columns2 size={14} strokeWidth={1.75} />
        </button>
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
      {split ? (
        <div className="side-split">
          <div className="side-pane">{renderPane(tab, true)}</div>
          <div className="side-pane side-pane-second" aria-label={m("secondPane")}>
            <div className="side-subhead">
              <div className="tabs" role="tablist">
                {PANEL_TABS.map((name) => (
                  <button
                    key={name}
                    role="tab"
                    aria-selected={secondTab === name}
                    onClick={() => setSecondTab(name)}
                  >
                    {m(name)}
                  </button>
                ))}
              </div>
              <button className="icon-btn" onClick={() => setSplit(false)} aria-label={m("unsplit")} title={m("unsplit")}>
                <X size={13} strokeWidth={1.75} />
              </button>
            </div>
            {renderPane(secondTab, false)}
          </div>
        </div>
      ) : (
        renderPane(tab, true)
      )}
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
