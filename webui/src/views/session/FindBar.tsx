// Find in the transcript. Matches are marked in place with the CSS Custom
// Highlight API, so the rendered text is never rewritten.

import { ChevronDown, ChevronUp, X } from "lucide-react";
import { useEffect, useRef, useState, type RefObject } from "react";
import { defineMessages, useLang } from "../../i18n";

const m = defineMessages(
  {
    find: "Find in this session",
    none: "No matches",
    count: "{at} of {total}",
    previous: "Previous match",
    next: "Next match",
    close: "Close",
    folded: "Folded steps are not searched. Switch to Verbose to search everything.",
  },
  {
    find: "在此会话中查找",
    none: "无匹配",
    count: "{at} / {total}",
    previous: "上一个",
    next: "下一个",
    close: "关闭",
    folded: "已折叠的步骤不参与查找。切换到“详尽”可查找全部内容。",
  },
);

const ALL = "koder-find";
const CURRENT = "koder-find-current";
const LIMIT = 2000;

type Registry = { set(name: string, value: unknown): void; delete(name: string): void };

function registry(): Registry | null {
  const value = (CSS as unknown as { highlights?: Registry }).highlights;
  return value && typeof (window as unknown as { Highlight?: unknown }).Highlight === "function" ? value : null;
}

function collect(root: HTMLElement, query: string): Range[] {
  const needle = query.toLowerCase();
  const ranges: Range[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node && ranges.length < LIMIT; node = walker.nextNode()) {
    const text = node.nodeValue?.toLowerCase() ?? "";
    for (let at = text.indexOf(needle); at >= 0 && ranges.length < LIMIT; at = text.indexOf(needle, at + needle.length)) {
      const range = document.createRange();
      range.setStart(node, at);
      range.setEnd(node, at + needle.length);
      ranges.push(range);
    }
  }
  return ranges;
}

interface Props {
  /** The element whose text is searched. */
  target: RefObject<HTMLElement | null>;
  /** Changes whenever the transcript does, so matches are found again. */
  revision: unknown;
  onClose: () => void;
}

export function FindBar({ target, revision, onClose }: Props) {
  useLang();
  const [query, setQuery] = useState("");
  const [total, setTotal] = useState(0);
  const [at, setAt] = useState(0);
  const ranges = useRef<Range[]>([]);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    input.current?.focus();
    input.current?.select();
    return () => {
      registry()?.delete(ALL);
      registry()?.delete(CURRENT);
    };
  }, []);

  useEffect(() => {
    const store = registry();
    const root = target.current;
    const Highlight = (window as unknown as { Highlight: new (...ranges: Range[]) => unknown }).Highlight;
    if (!root || query.trim().length < 1) {
      ranges.current = [];
      setTotal(0);
      store?.delete(ALL);
      store?.delete(CURRENT);
      return;
    }
    const found = collect(root, query.trim());
    ranges.current = found;
    setTotal(found.length);
    setAt((previous) => Math.min(previous, Math.max(0, found.length - 1)));
    if (store) {
      if (found.length) store.set(ALL, new Highlight(...found));
      else store.delete(ALL);
    }
  }, [query, revision, target]);

  useEffect(() => {
    const store = registry();
    const range = ranges.current[at];
    const Highlight = (window as unknown as { Highlight: new (...ranges: Range[]) => unknown }).Highlight;
    if (!range) {
      store?.delete(CURRENT);
      return;
    }
    store?.set(CURRENT, new Highlight(range));
    const element = range.startContainer.parentElement;
    element?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [at, total, query]);

  const step = (by: number) => total && setAt((at + by + total) % total);

  return (
    <div className="find" role="search">
      <input
        ref={input}
        value={query}
        placeholder={m("find")}
        aria-label={m("find")}
        spellCheck={false}
        onChange={(event) => {
          setQuery(event.target.value);
          setAt(0);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            step(event.shiftKey ? -1 : 1);
          }
          if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            onClose();
          }
        }}
      />
      <span className="find-count mono num" title={m("folded")}>
        {query.trim() ? (total ? m("count", { at: at + 1, total }) : m("none")) : ""}
      </span>
      <button className="icon-btn" disabled={!total} onClick={() => step(-1)} aria-label={m("previous")} title={m("previous")}>
        <ChevronUp size={15} strokeWidth={1.75} />
      </button>
      <button className="icon-btn" disabled={!total} onClick={() => step(1)} aria-label={m("next")} title={m("next")}>
        <ChevronDown size={15} strokeWidth={1.75} />
      </button>
      <button className="icon-btn" onClick={onClose} aria-label={m("close")} title={m("close")}>
        <X size={15} strokeWidth={1.75} />
      </button>
    </div>
  );
}
