import { useEffect, useMemo, useRef, useState } from "react";
import { baseName } from "../core/format";
import { navigate, sessionPath } from "../core/router";
import { store, useStore } from "../core/store";
import { setTheme } from "../core/theme";
import { setLang, t } from "../i18n";

interface Entry {
  key: string;
  group: string;
  label: string;
  hint: string;
  run: () => void;
}

interface Props {
  current: string | null;
  onClose: () => void;
  onShortcuts: () => void;
}

/** One place to reach a session, a command or an action by typing. */
export function Palette({ current, onClose, onShortcuts }: Props) {
  const sessions = useStore((s) => s.index);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => dialog.current?.showModal(), []);

  const entries = useMemo(() => {
    const all: Entry[] = [
      { key: "a:new", group: t("palette.actions"), label: t("nav.new"), hint: "", run: () => navigate("/") },
      { key: "a:settings", group: t("palette.actions"), label: t("nav.settings"), hint: "⌘,", run: () => navigate("/settings") },
      { key: "a:keys", group: t("palette.actions"), label: t("shortcuts.title"), hint: "?", run: onShortcuts },
      ...(["system", "light", "dark"] as const).map((theme) => ({
        key: `a:theme:${theme}`,
        group: t("palette.actions"),
        label: `${t("settings.theme")}: ${t(`settings.theme.${theme}`)}`,
        hint: "",
        run: () => setTheme(theme),
      })),
      { key: "a:en", group: t("palette.actions"), label: `${t("settings.language")}: English`, hint: "", run: () => setLang("en") },
      { key: "a:zh", group: t("palette.actions"), label: `${t("settings.language")}: 简体中文`, hint: "", run: () => setLang("zh") },
    ];
    if (current) {
      for (const command of store.session(current).snapshot.commands) {
        all.push({
          key: `c:${command.name}`,
          group: t("palette.commands"),
          label: `/${command.name}`,
          hint: command.description,
          // Into the composer, so arguments can be added before it runs.
          run: () => store.prefill(current, `/${command.name} `),
        });
      }
    }
    for (const item of sessions) {
      all.push({
        key: `s:${item.id}`,
        group: t("palette.sessions"),
        label: item.title || t("session.untitled"),
        hint: baseName(item.cwd),
        run: () => navigate(sessionPath(item.id)),
      });
    }
    const needle = query.trim().toLowerCase();
    if (!needle) return all.slice(0, 60);
    // A name that starts with the query comes before one that contains it,
    // and both before a match in the description only.
    const rank = (entry: Entry) => {
      const label = entry.label.toLowerCase().replace(/^\//, "");
      if (label.startsWith(needle)) return 0;
      if (label.includes(needle)) return 1;
      return entry.hint.toLowerCase().includes(needle) ? 2 : 3;
    };
    return all
      .map((entry, index) => ({ entry, index, score: rank(entry) }))
      .filter((item) => item.score < 3)
      .sort((a, b) => a.score - b.score || a.index - b.index)
      .slice(0, 60)
      .map((item) => item.entry);
  }, [sessions, current, query, onShortcuts]);

  useEffect(() => setActive(0), [query]);
  useEffect(() => {
    list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [active]);

  const choose = (entry: Entry | undefined) => {
    if (!entry) return;
    onClose();
    entry.run();
  };

  return (
    <dialog ref={dialog} className="dialog palette" onClose={onClose} aria-label={t("palette.title")}>
      <input
        autoFocus
        value={query}
        placeholder={t("palette.placeholder")}
        aria-label={t("palette.placeholder")}
        spellCheck={false}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return;
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            const step = event.key === "ArrowDown" ? 1 : -1;
            setActive((active + step + entries.length) % Math.max(1, entries.length));
          } else if (event.key === "Enter") {
            event.preventDefault();
            choose(entries[active]);
          }
        }}
      />
      <ul ref={list} role="listbox">
        {entries.length === 0 && <li className="quiet">{t("palette.none")}</li>}
        {entries.map((entry, index) => (
          <li key={entry.key} role="option" aria-selected={index === active}>
            {(index === 0 || entries[index - 1].group !== entry.group) && <p>{entry.group}</p>}
            <button onMouseMove={() => setActive(index)} onClick={() => choose(entry)}>
              <span>{entry.label}</span>
              <span className="palette-hint">{entry.hint}</span>
            </button>
          </li>
        ))}
      </ul>
    </dialog>
  );
}
