// The bar above a session: its name and place, and what can be done with the
// session as a whole.

import { Ellipsis, Menu as MenuIcon, PanelRight, Rows3, Search } from "lucide-react";
import { useState } from "react";
import { api } from "../../core/api";
import { shortPath } from "../../core/format";
import { errorText, http } from "../../core/http";
import { setPrefs, usePrefs, type Detail } from "../../core/prefs";
import { store } from "../../core/store";
import type { Status } from "../../core/types";
import { defineMessages, t, useLang } from "../../i18n";
import { toast } from "../../ui/form";
import { TailPath } from "../../ui/Inline";
import { Menu } from "../../ui/Menu";

const m = defineMessages(
  {
    find: "Find in this session",
    detail: "Work shown",
    compact: "Compact",
    compactHint: "answers only, steps folded",
    normal: "Normal",
    normalHint: "steps listed, output folded",
    thinking: "Thinking",
    thinkingHint: "reasoning open",
    verbose: "Verbose",
    verboseHint: "every step and its output",
    more: "Session actions",
    duplicate: "Duplicate",
    exportMarkdown: "Export as Markdown",
    exportJson: "Export as JSON",
    copyId: "Copy session id",
    copied: "Copied.",
    pin: "Pin",
    unpin: "Unpin",
    archive: "Archive",
    archived: "Archived. Restore it from Settings › Archived sessions.",
    duplicated: "Opened a copy of this session.",
  },
  {
    find: "在此会话中查找",
    detail: "显示的工作量",
    compact: "精简",
    compactHint: "只看回答，步骤折叠",
    normal: "常规",
    normalHint: "列出步骤，输出折叠",
    thinking: "思考",
    thinkingHint: "展开推理过程",
    verbose: "详尽",
    verboseHint: "每一步及其输出",
    more: "会话操作",
    duplicate: "创建副本",
    exportMarkdown: "导出为 Markdown",
    exportJson: "导出为 JSON",
    copyId: "复制会话 id",
    copied: "已复制。",
    pin: "置顶",
    unpin: "取消置顶",
    archive: "归档",
    archived: "已归档。可在“设置 › 已归档会话”中恢复。",
    duplicated: "已打开此会话的副本。",
  },
);

const DETAILS: Detail[] = ["compact", "normal", "thinking", "verbose"];

interface Props {
  id: string;
  status: Status;
  cwd: string | null;
  home?: string;
  live: boolean;
  pinned: boolean;
  panelOpen: boolean;
  onNav: () => void;
  onFind: () => void;
  onPanel: () => void;
  onOpen: (session: string) => void;
  onGone: () => void;
}

function download(filename: string, content: string, mime: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function Header({ id, status, cwd, home, live, pinned, panelOpen, onNav, onFind, onPanel, onOpen, onGone }: Props) {
  useLang();
  const prefs = usePrefs();
  const [title, setTitle] = useState<string | null>(null);
  const shownTitle = status.title || t("session.untitled");
  const library = `/api/library/${encodeURIComponent(id)}`;

  const attempt = async (work: () => Promise<unknown>) => {
    try {
      await work();
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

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

  const exportAs = (format: "markdown" | "json") =>
    attempt(async () => {
      const file = await http.get<{ filename: string; content: string; mime: string }>(`${library}/export`, { format });
      download(file.filename, file.content, file.mime);
    });

  return (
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
      {cwd && <TailPath className="crumb" path={shortPath(cwd, home)} />}
      {status.branch && <span className="crumb branch mono">{status.branch}</span>}
      <span className="spacer" />
      <button className="icon-btn" title={m("find")} aria-label={m("find")} onClick={onFind}>
        <Search size={15} strokeWidth={1.75} />
      </button>
      <Menu
        className="icon-btn"
        label={m("detail")}
        groups={[
          {
            title: m("detail"),
            items: DETAILS.map((detail) => ({
              label: m(detail),
              hint: m(`${detail}Hint` as "compactHint"),
              checked: prefs.detail === detail,
              onSelect: () => setPrefs({ detail }),
            })),
          },
        ]}
      >
        <Rows3 size={15} strokeWidth={1.75} />
      </Menu>
      <Menu
        className="icon-btn"
        label={m("more")}
        groups={[
          {
            items: [
              { label: t("session.rename"), onSelect: () => setTitle(status.title ?? "") },
              {
                label: m(pinned ? "unpin" : "pin"),
                onSelect: () =>
                  void attempt(async () => {
                    await http.patch(library, { pinned: !pinned });
                    void store.refreshLibrary();
                  }),
              },
              {
                label: m("duplicate"),
                onSelect: () =>
                  void attempt(async () => {
                    const copy = await http.post<{ id: string }>(`${library}/fork`, {});
                    await store.refreshIndex();
                    toast(m("duplicated"));
                    onOpen(copy.id);
                  }),
              },
            ],
          },
          {
            items: [
              { label: m("exportMarkdown"), onSelect: () => void exportAs("markdown") },
              { label: m("exportJson"), onSelect: () => void exportAs("json") },
              {
                label: m("copyId"),
                onSelect: () => void navigator.clipboard?.writeText(id).then(() => toast(m("copied"))),
              },
            ],
          },
          {
            items: [
              ...(live ? [{ label: t("session.stop"), onSelect: () => void api.stop(id) }] : []),
              {
                label: m("archive"),
                onSelect: () =>
                  void attempt(async () => {
                    if (live) await api.stop(id);
                    await http.patch(library, { archived: true });
                    await store.refreshLibrary();
                    toast(m("archived"));
                    onGone();
                  }),
              },
              { label: t("session.delete"), danger: true, onSelect: () => void remove() },
            ],
          },
        ]}
      >
        <Ellipsis size={16} strokeWidth={1.75} />
      </Menu>
      <button
        className="icon-btn"
        title={t("inspector.toggle")}
        aria-label={t("inspector.toggle")}
        aria-pressed={panelOpen}
        onClick={onPanel}
      >
        <PanelRight size={16} strokeWidth={1.75} />
      </button>
    </header>
  );
}
