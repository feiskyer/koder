import {
  ArrowDownUp,
  CalendarClock,
  ChevronRight,
  Ellipsis,
  Inbox as InboxIcon,
  PanelLeftClose,
  Pin,
  Plus,
  Search,
  Settings as SettingsIcon,
  TextSearch,
} from "lucide-react";
import { lazy, Suspense, useMemo, useState, type ComponentType } from "react";
import { api } from "../core/api";
import { useCommand } from "../core/commands";
import { baseName, parentPath, relativeTime, shortPath } from "../core/format";
import { errorText, http } from "../core/http";
import { setPrefs, usePrefs, type Prefs } from "../core/prefs";
import { store, useStore, type LibraryFlags } from "../core/store";
import type { SessionItem } from "../core/types";
import { defineMessages, setLang, t, useLang } from "../i18n";
import { toast } from "../ui/form";
import { TailPath } from "../ui/Inline";
import { Menu } from "../ui/Menu";
import { Logo } from "../ui/Logo";
import { Seal } from "../ui/Seal";

const m = defineMessages(
  {
    pinned: "Pinned",
    pin: "Pin",
    unpin: "Unpin",
    duplicate: "Duplicate",
    archive: "Archive",
    unarchive: "Restore",
    archived: "Archived. Restore it from Settings › Archived sessions.",
    restored: "Session restored.",
    copyId: "Copy session id",
    copied: "Copied.",
    markRead: "Mark as read",
    unread: "New activity",
    held: "Open in a terminal",
    sort: "Order of sessions",
    sortRecent: "Last active",
    sortCreated: "Newest first",
    sortTitle: "By name",
    byProject: "Group by project",
    filter: "Filter",
    filterActive: "Active sessions",
    filterAttention: "Needs attention",
    filterAll: "All (including archived)",
    filterArchived: "Archived only",
    collapseNav: "Collapse sidebar",
    searchAll: "Search in conversations",
    inbox: "Inbox",
    automations: "Automations",
    newHere: "New session in {project}",
    collapse: "Fold {project}",
  },
  {
    pinned: "已置顶",
    pin: "置顶",
    unpin: "取消置顶",
    duplicate: "创建副本",
    archive: "归档",
    unarchive: "取消归档",
    archived: "已归档。可在“设置 › 已归档会话”中恢复。",
    restored: "已恢复会话。",
    copyId: "复制会话 id",
    copied: "已复制。",
    markRead: "标为已读",
    unread: "有新动态",
    held: "正在终端中打开",
    sort: "会话排序",
    sortRecent: "最近活动",
    sortCreated: "最新创建",
    sortTitle: "按名称",
    byProject: "按项目分组",
    filter: "筛选会话",
    filterActive: "隐藏已归档",
    filterAttention: "待处理 / 未读",
    filterAll: "全部对话（含归档）",
    filterArchived: "仅显示已归档",
    collapseNav: "收起侧边栏",
    searchAll: "在对话内容中搜索",
    inbox: "收件箱",
    automations: "自动化",
    newHere: "在 {project} 中新建会话",
    collapse: "折叠 {project}",
  },
);

interface Props {
  current: string | null;
  home?: string;
  onCollapse?: () => void;
  onNew: (project?: string) => void;
  onOpen: (id: string) => void;
  onInbox: () => void;
  onSettings: () => void;
  onAutomations: () => void;
  inboxOpen?: boolean;
  settingsOpen?: boolean;
  automationsOpen?: boolean;
}

interface SearchProps {
  onOpen: (sessionId: string) => void;
  onClose: () => void;
}

// Full-text search ships with the session library and loads when first used.
const searchModule = import.meta.glob<Record<string, ComponentType<SearchProps>>>("./library/SearchDialog.tsx");
const loadSearch = searchModule["./library/SearchDialog.tsx"];
const SearchDialog = loadSearch ? lazy(() => loadSearch().then((module) => ({ default: module.SearchDialog }))) : null;

function StateMark({ state, unread, held }: { state: SessionItem["state"]; unread: boolean; held: boolean }) {
  if (state === "needs_input") return <Seal size={12} variant="empty" title={t("state.needs_input")} />;
  if (held) return <span className="mark mark-held" title={m("held")} />;
  if (unread && (state === "stored" || state === "idle" || state === "stopped")) {
    return <span className="mark mark-unread" title={m("unread")} />;
  }
  return <span className={`mark mark-${state}`} aria-hidden />;
}

function stateLabel(item: SessionItem): string {
  if (item.state === "needs_input") return t("state.needs_input");
  if (item.state === "running") return item.activity || t("state.running");
  if (item.state === "starting") return t("state.starting");
  return "";
}

const stamp = (item: SessionItem) => item.updated_at ?? item.created_at ?? item.id;

function isUnread(item: SessionItem, flags: LibraryFlags | undefined, current: string | null): boolean {
  if (item.id === current || !item.updated_at || !item.messages) return false;
  const read = flags?.read_at;
  // A session never opened here is not marked: only activity after a visit is news.
  return Boolean(read) && Date.parse(item.updated_at) > Date.parse(read!) + 1500;
}

function compare(sort: Prefs["sessionSort"]) {
  return (a: SessionItem, b: SessionItem) => {
    if (sort === "title") return (a.title ?? "").localeCompare(b.title ?? "") || stamp(b).localeCompare(stamp(a));
    if (sort === "created") return (b.created_at ?? b.id).localeCompare(a.created_at ?? a.id);
    return stamp(b).localeCompare(stamp(a));
  };
}

const FOLDED_KEY = "koder.sidebar.folded";

function storedFolds(): string[] {
  try {
    const value = JSON.parse(localStorage.getItem(FOLDED_KEY) ?? "[]");
    return Array.isArray(value) ? value.map(String) : [];
  } catch {
    return [];
  }
}

export function Sidebar({
  current,
  home,
  onCollapse,
  onNew,
  onOpen,
  onInbox,
  onSettings,
  onAutomations,
  inboxOpen,
  settingsOpen,
  automationsOpen,
}: Props) {
  const lang = useLang();
  const prefs = usePrefs();
  const sessions = useStore((s) => s.index);
  const library = useStore((s) => s.library);
  const loaded = useStore((s) => s.indexLoaded);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"active" | "attention" | "all" | "archived">("active");
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null);
  const [folded, setFolded] = useState<string[]>(storedFolds);
  const [searching, setSearching] = useState(false);
  useCommand("searchSessions", () => setSearching(true));

  const fold = (key: string) => {
    const next = folded.includes(key) ? folded.filter((item) => item !== key) : [...folded, key];
    setFolded(next);
    localStorage.setItem(FOLDED_KEY, JSON.stringify(next));
  };

  const attempt = async (work: () => Promise<unknown>) => {
    try {
      await work();
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

  const rename = async () => {
    const edit = renaming;
    setRenaming(null);
    if (!edit || !edit.title.trim()) return;
    await api.rename(edit.id, edit.title.trim());
    await store.refreshIndex();
  };
  const remove = async (id: string) => {
    if (!window.confirm(t("session.deleteConfirm"))) return;
    await api.remove(id);
    await store.refreshIndex();
    if (id === current) onNew();
  };
  const archive = (item: SessionItem) =>
    attempt(async () => {
      if (item.live) await api.stop(item.id);
      await store.flag(item.id, { archived: true });
      toast(m("archived"));
      if (item.id === current) onNew();
    });
  const duplicate = (id: string) =>
    attempt(async () => {
      const copy = await http.post<{ id: string }>(`/api/library/${encodeURIComponent(id)}/fork`, {});
      await store.refreshIndex();
      onOpen(copy.id);
    });

  const unarchive = (item: SessionItem) =>
    attempt(async () => {
      await store.flag(item.id, { archived: false });
      toast(m("restored"));
    });

  const { pinned, groups, empty, attentionCount } = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const attention = sessions.filter(
      (item) =>
        !library[item.id]?.archived &&
        (item.state === "needs_input" || item.state === "running" || isUnread(item, library[item.id], current)),
    ).length;
    const shown = sessions
      .filter((item) => {
        const isArchived = Boolean(library[item.id]?.archived);
        if (filter === "active") return !isArchived;
        if (filter === "archived") return isArchived;
        if (filter === "attention") {
          return (
            !isArchived &&
            (item.state === "needs_input" || item.state === "running" || isUnread(item, library[item.id], current))
          );
        }
        return true;
      })
      .filter(
        (item) =>
          !needle ||
          (item.title ?? "").toLowerCase().includes(needle) ||
          (item.cwd ?? "").toLowerCase().includes(needle) ||
          item.id.includes(needle),
      )
      .sort(compare(prefs.sessionSort));
    const top = shown.filter((item) => library[item.id]?.pinned);
    const rest = shown.filter((item) => !library[item.id]?.pinned);
    const byProject = new Map<string, SessionItem[]>();
    for (const item of rest) {
      const key = prefs.sessionGroups ? (item.cwd ?? "") : "*";
      byProject.set(key, [...(byProject.get(key) ?? []), item]);
    }
    return { pinned: top, groups: [...byProject.entries()], empty: shown.length === 0, attentionCount: attention };
  }, [sessions, library, query, filter, current, prefs.sessionSort, prefs.sessionGroups]);

  const row = (item: SessionItem) => {
    const label = stateLabel(item);
    const flags = library[item.id];
    return (
      <li key={item.id} className="session-item">
        {renaming?.id === item.id ? (
          <input
            className="row-rename"
            autoFocus
            value={renaming.title}
            aria-label={t("session.rename")}
            onChange={(event) => setRenaming({ id: item.id, title: event.target.value })}
            onBlur={() => void rename()}
            onKeyDown={(event) => {
              if (event.key === "Enter") void rename();
              if (event.key === "Escape") setRenaming(null);
            }}
          />
        ) : null}
        <button
          className="session-row"
          aria-current={item.id === current ? "page" : undefined}
          data-state={item.state}
          onClick={() => onOpen(item.id)}
        >
          <StateMark state={item.state} unread={isUnread(item, flags, current)} held={Boolean(item.held) && !item.live} />
          <span className="session-title">{item.title || t("session.untitled")}</span>
          <time className="mono num">{relativeTime(stamp(item), lang)}</time>
          {label && <span className="session-activity mono">{label}</span>}
        </button>
        <Menu
          className="icon-btn row-more"
          label={t("row.more")}
          groups={[
            {
              items: [
                { label: t("session.rename"), onSelect: () => setRenaming({ id: item.id, title: item.title ?? "" }) },
                {
                  label: m(flags?.pinned ? "unpin" : "pin"),
                  onSelect: () => void store.flag(item.id, { pinned: !flags?.pinned }),
                },
                { label: m("duplicate"), onSelect: () => void duplicate(item.id) },
                {
                  label: m("copyId"),
                  onSelect: () => void navigator.clipboard?.writeText(item.id).then(() => toast(m("copied"))),
                },
                ...(isUnread(item, flags, current)
                  ? [{ label: m("markRead"), onSelect: () => void store.flag(item.id, { read: true }) }]
                  : []),
              ],
            },
            {
              items: [
                ...(item.live
                  ? [{ label: t("session.stop"), onSelect: () => void api.stop(item.id).then(() => store.refreshIndex()) }]
                  : []),
                flags?.archived
                  ? { label: m("unarchive"), onSelect: () => void unarchive(item) }
                  : { label: m("archive"), onSelect: () => void archive(item) },
                { label: t("session.delete"), danger: true, onSelect: () => void remove(item.id) },
              ],
            },
          ]}
        >
          <Ellipsis size={15} strokeWidth={1.75} />
        </Menu>
      </li>
    );
  };

  return (
    <nav className="sidebar" aria-label={t("app.name")}>
      <div className="brand">
        <Logo title={t("app.name")} />
        {onCollapse && (
          <button
            className="icon-btn sidebar-collapse"
            onClick={onCollapse}
            aria-label={m("collapseNav")}
            title={m("collapseNav")}
          >
            <PanelLeftClose size={15} strokeWidth={1.75} />
          </button>
        )}
      </div>
      <button className="btn btn-primary new-session" onClick={() => onNew()}>
        <Plus size={15} strokeWidth={1.75} />
        {t("nav.new")}
      </button>
      <div className="search-row">
        <label className="search">
          <Search size={14} strokeWidth={1.75} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("nav.search")}
            aria-label={t("nav.search")}
          />
        </label>
        {SearchDialog && (
          <button
            className="icon-btn"
            title={m("searchAll")}
            aria-label={m("searchAll")}
            onClick={() => setSearching(true)}
          >
            <TextSearch size={15} strokeWidth={1.75} />
          </button>
        )}
        <Menu
          className="icon-btn"
          label={m("sort")}
          groups={[
            {
              title: m("sort"),
              items: (["recent", "created", "title"] as const).map((sort) => ({
                label: m(sort === "recent" ? "sortRecent" : sort === "created" ? "sortCreated" : "sortTitle"),
                checked: prefs.sessionSort === sort,
                onSelect: () => setPrefs({ sessionSort: sort }),
              })),
            },
            {
              title: m("filter"),
              items: [
                { label: m("filterActive"), checked: filter === "active", onSelect: () => setFilter("active") },
                {
                  label: attentionCount ? `${m("filterAttention")} (${attentionCount})` : m("filterAttention"),
                  checked: filter === "attention",
                  onSelect: () => setFilter("attention"),
                },
                { label: m("filterAll"), checked: filter === "all", onSelect: () => setFilter("all") },
                { label: m("filterArchived"), checked: filter === "archived", onSelect: () => setFilter("archived") },
              ],
            },
            {
              items: [
                {
                  label: m("byProject"),
                  checked: prefs.sessionGroups,
                  onSelect: () => setPrefs({ sessionGroups: !prefs.sessionGroups }),
                },
              ],
            },
          ]}
        >
          <ArrowDownUp size={14} strokeWidth={1.75} />
        </Menu>
      </div>
      <div className="sessions">
        {!loaded && (
          <div className="skeleton-list" aria-hidden>
            {[68, 82, 54, 74, 60].map((width) => (
              <span key={width} style={{ width: `${width}%` }} />
            ))}
          </div>
        )}
        {loaded && empty && (
          <p className="nav-empty">{query ? t("nav.noMatches", { query }) : t("nav.noSessions")}</p>
        )}
        {pinned.length > 0 && (
          <section className="project" data-pinned>
            <h2>
              <Pin size={12} strokeWidth={1.75} aria-hidden />
              <span>{m("pinned")}</span>
            </h2>
            <ul>{pinned.map(row)}</ul>
          </section>
        )}
        {groups.map(([cwd, items]) => {
          const grouped = cwd !== "*";
          const name = cwd ? baseName(cwd) : t("nav.otherProject");
          const closed = grouped && folded.includes(cwd);
          return (
            <section key={cwd} className="project" data-folded={closed || undefined}>
              {grouped && (
                <h2 title={cwd}>
                  <button
                    className="project-fold"
                    aria-expanded={!closed}
                    aria-label={m("collapse", { project: name })}
                    onClick={() => fold(cwd)}
                  >
                    <ChevronRight className="chev" size={12} strokeWidth={2} data-open={!closed} />
                    <span>{name}</span>
                  </button>
                  {cwd && <TailPath path={shortPath(parentPath(cwd), home)} />}
                  {cwd && (
                    <button
                      className="icon-btn project-new"
                      title={m("newHere", { project: name })}
                      aria-label={m("newHere", { project: name })}
                      onClick={() => onNew(cwd)}
                    >
                      <Plus size={13} strokeWidth={1.75} />
                    </button>
                  )}
                </h2>
              )}
              {!closed && <ul>{items.map(row)}</ul>}
            </section>
          );
        })}
      </div>
      <div className="sidebar-foot">
        <button className="btn btn-quiet sidebar-nav-row" onClick={onInbox} aria-current={inboxOpen ? "page" : undefined}>
          <InboxIcon size={15} strokeWidth={1.75} />
          <span>{m("inbox")}</span>
          {attentionCount > 0 && <span className="sidebar-badge mono num">{attentionCount}</span>}
        </button>
        <button className="btn btn-quiet" onClick={onAutomations} aria-current={automationsOpen ? "page" : undefined}>
          <CalendarClock size={15} strokeWidth={1.75} />
          {m("automations")}
        </button>
        <span className="foot-row">
          <button className="btn btn-quiet" onClick={onSettings} aria-current={settingsOpen ? "page" : undefined}>
            <SettingsIcon size={15} strokeWidth={1.75} />
            {t("nav.settings")}
          </button>
          <div className="lang" role="group" aria-label={t("settings.language")}>
            <button aria-pressed={lang === "en"} onClick={() => setLang("en")}>
              EN
            </button>
            <button aria-pressed={lang === "zh"} onClick={() => setLang("zh")}>
              中文
            </button>
          </div>
        </span>
      </div>
      {searching && SearchDialog && (
        <Suspense fallback={null}>
          <SearchDialog
            onClose={() => setSearching(false)}
            onOpen={(id) => {
              setSearching(false);
              onOpen(id);
            }}
          />
        </Suspense>
      )}
    </nav>
  );
}
