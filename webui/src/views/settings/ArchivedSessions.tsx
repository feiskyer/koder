// Archived sessions management: restore to the sidebar or delete permanently.

import { ArchiveRestore, Trash2 } from "lucide-react";
import { api } from "../../core/api";
import { parseTime, relativeTime, shortPath } from "../../core/format";
import { navigate, sessionPath } from "../../core/router";
import { store } from "../../core/store";
import type { SessionItem } from "../../core/types";
import { defineMessages, t, useLang } from "../../i18n";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Empty,
  Page,
  Section,
  toast,
  useResource,
} from "../../ui/form";
import { TailPath } from "../../ui/Inline";
import {
  deleteArchivedSessions,
  getLibrary,
  patchLibrarySession,
} from "../library/libraryApi";
import "../../styles/library.css";

const m = defineMessages(
  {
    title: "Archived sessions",
    lead: "Archived sessions stay out of the sidebar without losing their history. Restore one to bring it back, or delete it permanently.",
    loading: "Loading archived sessions…",
    retry: "Try again",
    empty: "No archived sessions. Archive a session from the sidebar or session menu to move it here.",
    countOne: "1 archived session",
    countMany: "{count} archived sessions",
    archivedAt: "Archived {time}",
    inUse: "in use",
    restore: "Restore",
    restored: "Restored “{title}”.",
    deleteOne: "Delete",
    deleteOneConfirm: "Delete “{title}” and its history permanently? This cannot be undone.",
    deletedOne: "Deleted “{title}”.",
    deleteAll: "Delete all archived",
    deleteAllConfirm:
      "Delete all {count} archived sessions permanently? Any session currently in use will be skipped. This cannot be undone.",
    deletedAll: "Deleted {count} archived sessions.",
    deletedAllOne: "Deleted 1 archived session.",
    deletedSome: "Deleted {deleted} archived sessions; {skipped} in use were kept.",
    noneDeleted: "No archived sessions were deleted ({skipped} currently in use).",
  },
  {
    title: "已归档会话",
    lead: "已归档的会话会从侧边栏隐藏，但历史记录仍会保留。可以随时恢复，也可以永久删除。",
    loading: "正在加载已归档会话…",
    retry: "重试",
    empty: "没有已归档的会话。在侧边栏或会话菜单中归档会话后，会显示在这里。",
    countOne: "1 个已归档会话",
    countMany: "{count} 个已归档会话",
    archivedAt: "归档于 {time}",
    inUse: "使用中",
    restore: "恢复",
    restored: "已恢复“{title}”。",
    deleteOne: "删除",
    deleteOneConfirm: "永久删除“{title}”及其历史记录？此操作无法撤销。",
    deletedOne: "已删除“{title}”。",
    deleteAll: "删除全部已归档",
    deleteAllConfirm:
      "永久删除全部 {count} 个已归档会话？正在使用中的会话会被跳过。此操作无法撤销。",
    deletedAll: "已删除 {count} 个归档会话。",
    deletedAllOne: "已删除 1 个归档会话。",
    deletedSome: "已删除 {deleted} 个归档会话，跳过 {skipped} 个使用中的会话。",
    noneDeleted: "未删除任何归档会话（{skipped} 个正在使用中）。",
  },
);

interface ArchivedEntry {
  id: string;
  title: string | null;
  cwd: string | null;
  archivedAt: string | null;
  updatedAt: string | null;
  inUse: boolean;
}

function formatArchivedTime(stamp: string | null, lang: string): string {
  const rel = relativeTime(stamp, lang);
  if (rel) return rel;
  const date = parseTime(stamp);
  if (!date) return "";
  return date.toLocaleDateString(lang === "zh" ? "zh-CN" : "en-US", {
    month: "short",
    day: "numeric",
  });
}

function formatFullTime(stamp: string | null, lang: string): string | undefined {
  const date = parseTime(stamp);
  if (!date) return undefined;
  return date.toLocaleString(lang === "zh" ? "zh-CN" : "en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

async function loadArchived(): Promise<ArchivedEntry[]> {
  const [{ sessions }, library] = await Promise.all([api.sessions(), getLibrary()]);
  const byId = new Map<string, SessionItem>(sessions.map((item) => [item.id, item]));
  const entries: ArchivedEntry[] = [];
  for (const [id, flags] of Object.entries(library.sessions)) {
    if (!flags.archived) continue;
    const info = byId.get(id);
    entries.push({
      id,
      title: info?.title ?? null,
      cwd: info?.cwd ?? null,
      archivedAt: flags.archived_at ?? null,
      updatedAt: info?.updated_at ?? info?.created_at ?? null,
      inUse: Boolean(info?.live || info?.held),
    });
  }
  entries.sort((a, b) =>
    (b.archivedAt ?? b.updatedAt ?? b.id).localeCompare(a.archivedAt ?? a.updatedAt ?? a.id),
  );
  return entries;
}

export function ArchivedSessions({ home }: { home?: string }) {
  const lang = useLang();
  const resource = useResource(loadArchived, "archived-sessions");

  if (!resource.data) {
    return (
      <Page title={m("title")} lead={m("lead")}>
        {resource.error ? (
          <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
            <span className="inline-error">{resource.error}</span>
          </Empty>
        ) : (
          <p className="quiet">{m("loading")}</p>
        )}
      </Page>
    );
  }

  const items = resource.data;

  const titleOf = (entry: ArchivedEntry) => entry.title || t("session.untitled");

  const restore = async (entry: ArchivedEntry) => {
    const label = titleOf(entry);
    await attempt(async () => {
      await patchLibrarySession(entry.id, { archived: false });
      await store.refreshLibrary();
      await resource.reload();
    }, m("restored", { title: label }));
  };

  const removeOne = async (entry: ArchivedEntry) => {
    const label = titleOf(entry);
    if (!confirmAction(m("deleteOneConfirm", { title: label }))) return;
    await attempt(async () => {
      await api.remove(entry.id);
      await store.refreshIndex();
      await resource.reload();
    }, m("deletedOne", { title: label }));
  };

  const removeAll = async () => {
    if (!items.length) return;
    if (!confirmAction(m("deleteAllConfirm", { count: items.length }))) return;
    await attempt(async () => {
      const result = await deleteArchivedSessions();
      await store.refreshIndex();
      await resource.reload();
      const deleted = result.deleted.length;
      const skipped = result.skipped.length;
      if (skipped > 0 && deleted > 0) {
        toast(m("deletedSome", { deleted, skipped }));
      } else if (skipped > 0 && deleted === 0) {
        toast(m("noneDeleted", { skipped }));
      } else if (deleted === 1) {
        toast(m("deletedAllOne"));
      } else {
        toast(m("deletedAll", { count: deleted }));
      }
    });
  };

  return (
    <Page
      title={m("title")}
      lead={m("lead")}
      actions={
        items.length > 0 ? (
          <Button kind="danger" onClick={removeAll}>
            <Trash2 size={14} strokeWidth={1.75} aria-hidden />
            {m("deleteAll")}
          </Button>
        ) : undefined
      }
    >
      <Section
        note={
          items.length > 0
            ? items.length === 1
              ? m("countOne")
              : m("countMany", { count: items.length })
            : undefined
        }
      >
        {items.length === 0 ? (
          <Empty>{m("empty")}</Empty>
        ) : (
          <div className="items">
            {items.map((entry) => {
              const label = titleOf(entry);
              const archivedTime = formatArchivedTime(entry.archivedAt, lang);
              return (
                <div key={entry.id} className="item lib-archived-item">
                  <div className="item-main">
                    <div className="item-title">
                      <button
                        type="button"
                        className="lib-archived-link"
                        title={label}
                        onClick={() => navigate(sessionPath(entry.id))}
                      >
                        {label}
                      </button>
                      {entry.inUse && <Badge tone="live">{m("inUse")}</Badge>}
                    </div>
                    <div className="lib-archived-meta">
                      {entry.cwd && <TailPath path={shortPath(entry.cwd, home)} />}
                      {entry.cwd && archivedTime && (
                        <span className="lib-archived-dot" aria-hidden>
                          ·
                        </span>
                      )}
                      {archivedTime && (
                        <time
                          className="mono num"
                          title={formatFullTime(entry.archivedAt, lang)}
                        >
                          {m("archivedAt", { time: archivedTime })}
                        </time>
                      )}
                    </div>
                  </div>
                  <div className="item-actions">
                    <Button onClick={() => restore(entry)}>
                      <ArchiveRestore size={14} strokeWidth={1.75} aria-hidden />
                      {m("restore")}
                    </Button>
                    <Button kind="danger" onClick={() => removeOne(entry)}>
                      <Trash2 size={14} strokeWidth={1.75} aria-hidden />
                      {m("deleteOne")}
                    </Button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Section>
    </Page>
  );
}
