import { Menu, Play, Square } from "lucide-react";
import { useRef, useState } from "react";
import { ApiError, runCli } from "../core/api";
import { setTheme, useTheme, type Theme } from "../core/theme";
import { setLang, t, useLang, type Lang, type MessageKey } from "../i18n";
import { Ansi } from "../ui/Ansi";

const THEMES: Theme[] = ["system", "light", "dark"];
const LANGS: [Lang, string][] = [
  ["en", "English"],
  ["zh", "简体中文"],
];

// The management commands, as their owners in the CLI name them.
const PRESETS: [MessageKey, string[]][] = [
  ["cli.config", ["config show", "config path", "config validate", "config list"]],
  ["cli.auth", ["auth list", "auth status"]],
  ["cli.mcp", ["mcp list"]],
  ["cli.plugins", ["plugin list", "plugin marketplace list"]],
  ["cli.agents", ["agents"]],
  ["cli.health", ["doctor", "upgrade --dry-run", "--version"]],
];

interface Run {
  id: number;
  line: string;
  output: string;
  exit: number | null;
  error?: string;
}

function Console({ cwd }: { cwd?: string }) {
  const [line, setLine] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const counter = useRef(0);

  const run = async (command: string) => {
    const text = command.trim().replace(/^koder\s+/, "");
    if (!text || busy) return;
    const id = ++counter.current;
    const update = (change: Partial<Run> | ((run: Run) => Partial<Run>)) =>
      setRuns((all) =>
        all.map((entry) =>
          entry.id === id ? { ...entry, ...(typeof change === "function" ? change(entry) : change) } : entry,
        ),
      );
    setRuns((all) => [{ id, line: text, output: "", exit: null }, ...all].slice(0, 20));
    setBusy(true);
    setLine("");
    abort.current = new AbortController();
    try {
      const exit = await runCli(text, (chunk) => update((entry) => ({ output: entry.output + chunk })), {
        cwd,
        signal: abort.current.signal,
      });
      update({ exit });
    } catch (failure) {
      const stopped = (failure as Error).name === "AbortError";
      update({
        exit: stopped ? 130 : 1,
        error: stopped ? t("cli.stopped") : failure instanceof ApiError ? failure.message : String(failure),
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="settings-section">
      <h2>{t("cli.title")}</h2>
      <p className="quiet">{t("cli.about")}</p>
      <form
        className="cli-line"
        onSubmit={(event) => {
          event.preventDefault();
          void run(line);
        }}
      >
        <label className="mono" htmlFor="cli-input">
          koder
        </label>
        <input
          id="cli-input"
          className="mono"
          value={line}
          spellCheck={false}
          autoComplete="off"
          placeholder="mcp list"
          onChange={(event) => setLine(event.target.value)}
        />
        {busy ? (
          <button type="button" className="btn btn-stop" onClick={() => abort.current?.abort()}>
            <Square size={11} strokeWidth={0} fill="currentColor" />
            {t("composer.stop")}
          </button>
        ) : (
          <button className="btn btn-primary" disabled={!line.trim()}>
            <Play size={13} strokeWidth={2} />
            {t("cli.run")}
          </button>
        )}
      </form>
      <dl className="presets">
        {PRESETS.map(([label, commands]) => (
          <div key={label}>
            <dt>{t(label)}</dt>
            <dd>
              {commands.map((command) => (
                <button key={command} className="mono" disabled={busy} onClick={() => void run(command)}>
                  {command}
                </button>
              ))}
            </dd>
          </div>
        ))}
      </dl>
      {runs.map((entry) => (
        <article key={entry.id} className="plate cli-run" data-status={entry.exit ? "failed" : undefined}>
          <header>
            <span className="plate-head">
              <b className="mono">koder</b>
              <span className="plate-subject mono">{entry.line}</span>
            </span>
            {entry.exit === null ? (
              <span className="plate-meta mono" data-status="running">
                {t("tool.status.running")}
              </span>
            ) : entry.exit !== 0 ? (
              <span className="exit mono num">exit {entry.exit}</span>
            ) : null}
          </header>
          {(entry.output || entry.error) && (
            <div className="listing" data-tone={entry.exit ? "error" : undefined}>
              <pre>
                <Ansi source={entry.output.replace(/\n+$/, "")} />
                {entry.error ? `${entry.output ? "\n" : ""}${entry.error}` : ""}
              </pre>
            </div>
          )}
        </article>
      ))}
    </section>
  );
}

export function Settings({ version, cwd, onNav }: { version?: string; cwd?: string; onNav: () => void }) {
  const theme = useTheme();
  const lang = useLang();
  return (
    <main className="main settings-page">
      <header className="topbar">
        <button className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <Menu size={17} strokeWidth={1.75} />
        </button>
        <h1>{t("settings.title")}</h1>
        <span className="spacer" />
        {version && <span className="mono crumb">{t("settings.version", { version })}</span>}
      </header>
      <div className="transcript">
        <div className="column">
          <section className="settings-section">
            <h2>{t("settings.appearance")}</h2>
            <div className="setting">
              <span>{t("settings.theme")}</span>
              <div className="segmented" role="radiogroup" aria-label={t("settings.theme")}>
                {THEMES.map((value) => (
                  <button key={value} role="radio" aria-checked={theme === value} onClick={() => setTheme(value)}>
                    {t(`settings.theme.${value}`)}
                  </button>
                ))}
              </div>
            </div>
            <div className="setting">
              <span>{t("settings.language")}</span>
              <div className="segmented" role="radiogroup" aria-label={t("settings.language")}>
                {LANGS.map(([value, label]) => (
                  <button key={value} role="radio" aria-checked={lang === value} onClick={() => setLang(value)}>
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </section>
          <Console cwd={cwd} />
        </div>
      </div>
    </main>
  );
}
