import { Ellipsis, Plus, Search, Settings as SettingsIcon } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../core/api";
import { baseName, parentPath, relativeTime, shortPath } from "../core/format";
import { store, useStore } from "../core/store";
import type { SessionItem } from "../core/types";
import { setLang, t, useLang } from "../i18n";
import { TailPath } from "../ui/Inline";
import { Logo } from "../ui/Logo";
import { Menu } from "../ui/Menu";
import { Seal } from "../ui/Seal";

interface Props {
  current: string | null;
  home?: string;
  onNew: () => void;
  onOpen: (id: string) => void;
  onSettings: () => void;
  settingsOpen?: boolean;
}

function StateMark({ state }: { state: SessionItem["state"] }) {
  if (state === "needs_input") return <Seal size={12} variant="empty" title={t("state.needs_input")} />;
  return <span className={`mark mark-${state}`} aria-hidden />;
}

function stateLabel(item: SessionItem): string {
  if (item.state === "needs_input") return t("state.needs_input");
  if (item.state === "running") return item.activity || t("state.running");
  if (item.state === "starting") return t("state.starting");
  return "";
}

export function Sidebar({ current, home, onNew, onOpen, onSettings, settingsOpen }: Props) {
  const lang = useLang();
  const sessions = useStore((s) => s.index);
  const loaded = useStore((s) => s.indexLoaded);
  const [query, setQuery] = useState("");
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null);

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

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const shown = sessions.filter(
      (item) =>
        !needle ||
        (item.title ?? "").toLowerCase().includes(needle) ||
        (item.cwd ?? "").toLowerCase().includes(needle) ||
        item.id.includes(needle),
    );
    const byProject = new Map<string, SessionItem[]>();
    for (const item of shown) {
      const key = item.cwd ?? "";
      byProject.set(key, [...(byProject.get(key) ?? []), item]);
    }
    return [...byProject.entries()];
  }, [sessions, query]);

  return (
    <nav className="sidebar" aria-label={t("app.name")}>
      <div className="brand">
        <Logo title={t("app.name")} />
      </div>
      <button className="btn btn-primary new-session" onClick={onNew}>
        <Plus size={15} strokeWidth={1.75} />
        {t("nav.new")}
      </button>
      <label className="search">
        <Search size={14} strokeWidth={1.75} />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder={t("nav.search")}
          aria-label={t("nav.search")}
        />
      </label>
      <div className="sessions">
        {!loaded && (
          <div className="skeleton-list" aria-hidden>
            {[68, 82, 54, 74, 60].map((width) => (
              <span key={width} style={{ width: `${width}%` }} />
            ))}
          </div>
        )}
        {loaded && groups.length === 0 && (
          <p className="nav-empty">
            {query ? t("nav.noMatches", { query }) : t("nav.noSessions")}
          </p>
        )}
        {groups.map(([cwd, items]) => (
          <section key={cwd} className="project">
            <h2 title={cwd}>
              <span>{cwd ? baseName(cwd) : t("nav.otherProject")}</span>
              {cwd && <TailPath path={shortPath(parentPath(cwd), home)} />}
            </h2>
            <ul>
              {items.map((item) => {
                const label = stateLabel(item);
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
                      <StateMark state={item.state} />
                      <span className="session-title">{item.title || t("session.untitled")}</span>
                      <time className="mono num">
                        {relativeTime(item.updated_at ?? item.created_at ?? item.id, lang)}
                      </time>
                      {label && <span className="session-activity mono">{label}</span>}
                    </button>
                    <Menu
                      className="icon-btn row-more"
                      label={t("row.more")}
                      groups={[
                        {
                          items: [
                            {
                              label: t("session.rename"),
                              onSelect: () => setRenaming({ id: item.id, title: item.title ?? "" }),
                            },
                            ...(item.live
                              ? [
                                  {
                                    label: t("session.stop"),
                                    onSelect: () => void api.stop(item.id).then(() => store.refreshIndex()),
                                  },
                                ]
                              : []),
                            { label: t("session.delete"), onSelect: () => void remove(item.id) },
                          ],
                        },
                      ]}
                    >
                      <Ellipsis size={15} strokeWidth={1.75} />
                    </Menu>
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </div>
      <div className="sidebar-foot">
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
      </div>
    </nav>
  );
}
