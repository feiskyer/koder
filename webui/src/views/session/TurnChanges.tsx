// Per-turn summary card aggregating files edited by tool calls in that turn.

import { ChevronRight, FileDiff } from "lucide-react";
import { useMemo, useState } from "react";
import { FILE_EDIT, resultDiff, target } from "../../core/tools";
import type { ToolBlock } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { TailPath } from "../../ui/Inline";
import type { Shown } from "./turns";

const m = defineMessages(
  {
    one: "Changed 1 file",
    many: "Changed {count} files",
    review: "Review",
    openFile: "Open {path} in Files",
  },
  {
    one: "变更了 1 个文件",
    many: "变更了 {count} 个文件",
    review: "审阅",
    openFile: "在文件面板中打开 {path}",
  },
);

export interface TurnFileSummary {
  path: string;
  added: number;
  removed: number;
  edits: number;
}

function normalizePath(path: string, cwd?: string | null): string {
  const clean = path.replace(/^a\/|^b\//, "").replace(/^\.\//, "");
  if (cwd) {
    const prefix = cwd.endsWith("/") ? cwd : `${cwd}/`;
    if (clean.startsWith(prefix)) return clean.slice(prefix.length);
  }
  return clean;
}

export function collectTurnFiles(body: Shown[], cwd?: string | null): TurnFileSummary[] {
  const byPath = new Map<string, TurnFileSummary>();
  const addFile = (rawPath: string, added: number, removed: number) => {
    const path = normalizePath(rawPath.trim(), cwd);
    if (!path) return;
    const prev = byPath.get(path);
    if (prev) {
      prev.added += added;
      prev.removed += removed;
      prev.edits += 1;
    } else {
      byPath.set(path, { path, added, removed, edits: 1 });
    }
  };

  for (const item of body) {
    if (item.kind !== "tool" || !FILE_EDIT.has(item.name)) continue;
    const block: ToolBlock = item;
    const { files } = resultDiff(block.output);
    if (files.length > 0) {
      for (const file of files) addFile(file.path, file.added, file.removed);
    } else {
      const fallback = target(block, cwd);
      if (fallback) addFile(fallback, 0, 0);
    }
  }
  return [...byPath.values()];
}

interface Props {
  body: Shown[];
  cwd?: string | null;
  onOpenFile?: (path: string) => void;
  onReview?: () => void;
}

export function TurnChanges({ body, cwd, onOpenFile, onReview }: Props) {
  useLang();
  const files = useMemo(() => collectTurnFiles(body, cwd), [body, cwd]);
  const [open, setOpen] = useState(true);

  if (files.length === 0) return null;

  const totalAdded = files.reduce((sum, file) => sum + file.added, 0);
  const totalRemoved = files.reduce((sum, file) => sum + file.removed, 0);

  return (
    <section className="turn-changes" aria-label={files.length === 1 ? m("one") : m("many", { count: files.length })}>
      <header>
        <button
          type="button"
          className="turn-changes-head"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
        >
          <ChevronRight className="chev" size={13} strokeWidth={2} data-open={open} />
          <FileDiff size={13} strokeWidth={1.8} aria-hidden />
          <b>{files.length === 1 ? m("one") : m("many", { count: files.length })}</b>
          {(totalAdded > 0 || totalRemoved > 0) && (
            <span className="delta mono num">
              <span className="plus">+{totalAdded}</span> <span className="minus">−{totalRemoved}</span>
            </span>
          )}
        </button>
        {onReview && (
          <button type="button" className="turn-changes-review" onClick={onReview}>
            {m("review")}
          </button>
        )}
      </header>
      {open && (
        <ul className="turn-changes-list">
          {files.map((file) => (
            <li key={file.path}>
              <button
                type="button"
                className="turn-changes-row"
                title={m("openFile", { path: file.path })}
                onClick={() => onOpenFile?.(file.path)}
                disabled={!onOpenFile}
              >
                <TailPath path={file.path} />
                {(file.added > 0 || file.removed > 0) && (
                  <span className="delta mono num">
                    <span className="plus">+{file.added}</span> <span className="minus">−{file.removed}</span>
                  </span>
                )}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
