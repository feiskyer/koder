import { useEffect, useMemo, useRef, useState } from "react";
import { runCommand } from "../core/commands";
import { baseName } from "../core/format";
import { setPrefs, type Detail } from "../core/prefs";
import { navigate, sessionPath } from "../core/router";
import { chordFor, printChord, type CommandId } from "../core/shortcuts";
import { store, useStore } from "../core/store";
import { ALL_THEMES, selectTheme, setTheme } from "../core/theme";
import { defineMessages, setLang, t, useLang } from "../i18n";
import { SECTIONS, settingsPath } from "./settings";

const m = defineMessages(
  {
    automations: "Automations",
    searchSessions: "Search in conversations",
    find: "Find in this session",
    togglePanel: "Show or hide the side panel",
    toggleSidebar: "Show or hide the session list",
    focusComposer: "Go to the message box",
    settingsGroup: "Settings",
    detail: "Work shown",
    compact: "Compact",
    normal: "Normal",
    thinking: "Thinking",
    verbose: "Verbose",
    themeMode: "Color mode",
    light: "Light",
    dark: "Dark",
  },
  {
    automations: "自动化",
    searchSessions: "在对话内容中搜索",
    find: "在此会话中查找",
    togglePanel: "显示或隐藏侧面板",
    toggleSidebar: "显示或隐藏会话列表",
    focusComposer: "跳到输入框",
    settingsGroup: "设置",
    detail: "显示的工作量",
    compact: "精简",
    normal: "常规",
    thinking: "思考",
    verbose: "详尽",
    themeMode: "色彩模式",
    light: "亮色",
    dark: "暗色",
  },
);

const DETAILS: Detail[] = ["compact", "normal", "thinking", "verbose"];
const key = (id: CommandId) => printChord(chordFor(id));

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
  const lang = useLang();
  const sessions = useStore((s) => s.index);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => dialog.current?.showModal(), []);

  const entries = useMemo(() => {
    const actions = t("palette.actions");
    // A command runs once the palette has closed and given the focus back.
    const later = (id: CommandId) => () => window.setTimeout(() => runCommand(id), 0);
    const all: Entry[] = [
      { key: "a:new", group: actions, label: t("nav.new"), hint: key("newSession"), run: () => navigate("/") },
      { key: "a:search", group: actions, label: m("searchSessions"), hint: key("searchSessions"), run: later("searchSessions") },
      ...(current
        ? [
            { key: "a:find", group: actions, label: m("find"), hint: key("find"), run: later("find") },
            { key: "a:panel", group: actions, label: m("togglePanel"), hint: key("togglePanel"), run: later("togglePanel") },
            { key: "a:composer", group: actions, label: m("focusComposer"), hint: key("focusComposer"), run: later("focusComposer") },
          ]
        : []),
      { key: "a:sidebar", group: actions, label: m("toggleSidebar"), hint: key("toggleSidebar"), run: later("toggleSidebar") },
      { key: "a:automations", group: actions, label: m("automations"), hint: "", run: () => navigate("/automations") },
      { key: "a:settings", group: actions, label: t("nav.settings"), hint: key("settings"), run: () => navigate("/settings") },
      { key: "a:keys", group: actions, label: t("shortcuts.title"), hint: key("shortcuts"), run: onShortcuts },
      ...DETAILS.map((detail) => ({
        key: `a:detail:${detail}`,
        group: actions,
        label: `${m("detail")}: ${m(detail)}`,
        hint: "",
        run: () => setPrefs({ detail }),
      })),
      ...(["system", "light", "dark"] as const).map((mode) => ({
        key: `a:mode:${mode}`,
        group: t("palette.actions"),
        label: `${m("themeMode")}: ${t(`settings.theme.${mode}`)}`,
        hint: "",
        run: () => setTheme(mode),
      })),
      ...ALL_THEMES.map((spec) => ({
        key: `a:theme:${spec.id}`,
        group: t("palette.actions"),
        label: `${t("settings.theme")}: ${lang === "zh" ? spec.labelZh : spec.label}`,
        hint: `${m(spec.polarity)} · ${lang === "zh" ? spec.taglineZh : spec.tagline}`,
        run: () => selectTheme(spec.id),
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
    for (const section of SECTIONS) {
      all.push({
        key: `g:${section.id}`,
        group: m("settingsGroup"),
        label: `${m("settingsGroup")}: ${section.label()}`,
        hint: "",
        run: () => navigate(settingsPath(section.id)),
      });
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
    if (!needle) return all.filter((entry) => !entry.key.startsWith("g:")).slice(0, 80);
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
  }, [sessions, current, query, onShortcuts, lang]);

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
