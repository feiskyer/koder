import {
  Bot,
  Clock,
  FileCode2,
  Folder,
  History,
  Layers,
  Plug,
  Sparkles,
  Terminal,
} from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import type { Completion, CompletionKind } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { completionQuery } from "./shared";

const m = defineMessages(
  {
    skill: "skill",
    agent: "agent",
    mcp: "mcp",
    dir: "dir",
    session: "session",
    history: "history",
    path: "path",
    hint: "↑↓ navigate · Tab complete · Esc close",
  },
  {
    skill: "技能",
    agent: "代理",
    mcp: "MCP",
    dir: "目录",
    session: "会话",
    history: "历史",
    path: "路径",
    hint: "↑↓ 选择 · Tab 补全 · Esc 关闭",
  },
);

function inferKind(item: Completion): CompletionKind {
  if (item.kind) return item.kind;
  if (item.display.startsWith("* ")) return "agent";
  if (item.display.startsWith("◇ ")) return "mcp_resource";
  if (item.display.startsWith("▸ ") || item.meta === "dir") return "dir";
  if (item.display.startsWith("@session:")) return "session";
  if (item.display.startsWith("+ ")) return "file";
  if (item.meta === "history") return "shell_history";
  if (item.meta === "path") return item.text.endsWith("/") ? "dir" : "shell_path";
  if (item.display.startsWith("/mcp__")) return "mcp_prompt";
  return "command";
}

function cleanLabel(display: string, kind: CompletionKind): string {
  if (kind === "agent" && display.startsWith("* ")) return `@${display.slice(2)}`;
  if (kind === "mcp_resource" && display.startsWith("◇ ")) return `@${display.slice(2)}`;
  if (kind === "dir" && display.startsWith("▸ ")) return display.slice(2);
  if (kind === "file" && display.startsWith("+ ")) return display.slice(2);
  return display;
}

function kindIcon(kind: CompletionKind): ReactNode {
  switch (kind) {
    case "skill":
      return <Sparkles size={13} strokeWidth={1.75} aria-hidden />;
    case "mcp_prompt":
      return <Plug size={13} strokeWidth={1.75} aria-hidden />;
    case "agent":
      return <Bot size={13} strokeWidth={1.75} aria-hidden />;
    case "mcp_resource":
      return <Layers size={13} strokeWidth={1.75} aria-hidden />;
    case "dir":
      return <Folder size={13} strokeWidth={1.75} aria-hidden />;
    case "session":
      return <History size={13} strokeWidth={1.75} aria-hidden />;
    case "shell_history":
      return <Clock size={13} strokeWidth={1.75} aria-hidden />;
    case "file":
    case "shell_path":
      return <FileCode2 size={13} strokeWidth={1.75} aria-hidden />;
    default:
      return <Terminal size={13} strokeWidth={1.75} aria-hidden />;
  }
}

function kindTag(kind: CompletionKind): string | null {
  switch (kind) {
    case "skill":
      return m("skill");
    case "agent":
      return m("agent");
    case "mcp_prompt":
    case "mcp_resource":
      return m("mcp");
    case "dir":
      return m("dir");
    case "session":
      return m("session");
    case "shell_history":
      return m("history");
    case "shell_path":
      return m("path");
    default:
      return null;
  }
}

function HighlightedLabel({ label, query }: { label: string; query: string }) {
  if (!query) return <>{label}</>;
  const idx = label.toLowerCase().indexOf(query.toLowerCase());
  if (idx < 0) return <>{label}</>;
  const end = idx + query.length;
  return (
    <>
      {label.slice(0, idx)}
      <strong className="completion-match">{label.slice(idx, end)}</strong>
      {label.slice(end)}
    </>
  );
}

interface Props {
  anchor: RefObject<HTMLElement | null>;
  items: Completion[];
  active: number;
  highlighted: boolean;
  head: string;
  onHover: (index: number) => void;
  onSelect: (item: Completion) => void;
}

export function CompletionMenu({ anchor, items, active, highlighted, head, onHover, onSelect }: Props) {
  useLang();
  const list = useRef<HTMLUListElement>(null);
  const [place, setPlace] = useState<CSSProperties>({});
  const query = completionQuery(head);

  // Anchor fixed to the viewport so `.dock .column`'s `overflow-y: auto` never clips it.
  useLayoutEffect(() => {
    if (!items.length) return;
    const position = () => {
      const rect = anchor.current?.getBoundingClientRect();
      if (!rect) return;
      const gap = 8;
      const margin = 12;
      const above = rect.top - margin - gap;
      const below = window.innerHeight - rect.bottom - margin - gap;
      const upward = above >= 160 || above >= below;
      const maxHeight = Math.max(120, Math.min(320, Math.floor(upward ? above : below)));
      const width = Math.min(rect.width, window.innerWidth - 16);
      const left = Math.max(8, Math.min(rect.left, window.innerWidth - width - 8));
      setPlace(
        upward
          ? { left, width, bottom: window.innerHeight - rect.top + gap, maxHeight }
          : { left, width, top: rect.bottom + gap, maxHeight },
      );
    };
    position();
    window.addEventListener("resize", position);
    window.addEventListener("scroll", position, true);
    return () => {
      window.removeEventListener("resize", position);
      window.removeEventListener("scroll", position, true);
    };
  }, [anchor, items.length]);

  useEffect(() => {
    list.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.scrollIntoView({
      block: "nearest",
    });
  }, [active, items]);

  if (!items.length) return null;

  return (
    <div className="completions-pop" style={place}>
      <ul ref={list} className="completions" role="listbox">
        {items.map((item, index) => {
          const kind = inferKind(item);
          const label = cleanLabel(item.display, kind);
          const tag = kindTag(kind);
          return (
            <li
              key={`${item.text}:${index}`}
              role="option"
              aria-selected={highlighted && index === active}
            >
              <button
                type="button"
                onMouseMove={() => onHover(index)}
                onMouseDown={(event) => {
                  event.preventDefault();
                  onSelect(item);
                }}
              >
                <span className="completion-main">
                  <span className="completion-icon" data-kind={kind}>
                    {kindIcon(kind)}
                  </span>
                  <span className="completion-label mono">
                    <HighlightedLabel label={label} query={query} />
                  </span>
                  {tag && (
                    <span className="completion-tag" data-kind={kind}>
                      {tag}
                    </span>
                  )}
                </span>
                <span className="completion-meta">{item.meta}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <div className="completions-foot">
        <span className="mono num">{items.length}</span>
        <span>{m("hint")}</span>
      </div>
    </div>
  );
}
