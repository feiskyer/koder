import { Menu } from "lucide-react";
import { useState } from "react";
import { shortPath } from "../core/format";
import { t } from "../i18n";
import { Seal } from "../ui/Seal";

interface Props {
  project: string;
  home?: string;
  onNav: () => void;
  onPickProject: () => void;
  onStart: (text: string, options: Record<string, unknown>) => Promise<void>;
}

const MODES = ["default", "acceptEdits", "plan", "dontAsk", "strict", "bypass"];

export function Welcome({ project, home, onNav, onPickProject, onStart }: Props) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [agent, setAgent] = useState("");
  const [mode, setMode] = useState("");
  const [bare, setBare] = useState(false);
  const [extra, setExtra] = useState("");

  const start = async () => {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError("");
    try {
      await onStart(text, {
        agent: agent.trim() || undefined,
        permission_mode: mode || undefined,
        bare: bare || undefined,
        args: extra.trim() || undefined,
      });
    } catch (failure) {
      setError(t("error.send", { error: (failure as Error).message }));
      setBusy(false);
    }
  };

  return (
    <main className="main welcome">
      <header className="topbar">
        <button className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <Menu size={17} strokeWidth={1.75} />
        </button>
      </header>
      <div className="welcome-body">
        <Seal size={40} />
        <h1>{t("empty.title")}</h1>
        <p>{t("empty.body")}</p>
        <div className="welcome-project">
          <span>{t("empty.project")}</span>
          <span className="mono" title={project}>
            {shortPath(project, home)}
          </span>
          <button className="btn btn-quiet" onClick={onPickProject}>
            {t("empty.change")}
          </button>
        </div>
        <form
          className="composer-box"
          onSubmit={(event) => {
            event.preventDefault();
            void start();
          }}
        >
          <textarea
            autoFocus
            rows={3}
            value={text}
            placeholder={t("composer.placeholder")}
            aria-label={t("composer.placeholder")}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                void start();
              }
            }}
          />
          <div className="composer-row">
            <span className="hint">{t("composer.hintIdle")}</span>
            <button className="btn btn-primary" disabled={!text.trim() || busy}>
              {t("composer.send")}
            </button>
          </div>
        </form>
        {error && <p className="inline-error">{error}</p>}
        <details className="options">
          <summary>{t("new.options")}</summary>
          <div className="options-grid">
            <label htmlFor="new-agent">{t("new.agent")}</label>
            <input
              id="new-agent"
              className="mono"
              value={agent}
              placeholder={t("new.agentDefault")}
              spellCheck={false}
              onChange={(event) => setAgent(event.target.value)}
            />
            <label htmlFor="new-mode">{t("new.mode")}</label>
            <select id="new-mode" value={mode} onChange={(event) => setMode(event.target.value)}>
              <option value="">{t("new.modeDefault")}</option>
              {MODES.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
            <label htmlFor="new-args">{t("new.args")}</label>
            <input
              id="new-args"
              className="mono"
              value={extra}
              spellCheck={false}
              aria-describedby="new-args-hint"
              onChange={(event) => setExtra(event.target.value)}
            />
            <span />
            <span id="new-args-hint" className="quiet">
              {t("new.argsHint")}
            </span>
            <span />
            <label className="check">
              <input type="checkbox" checked={bare} onChange={(event) => setBare(event.target.checked)} />
              {t("new.bare")}
            </label>
          </div>
        </details>
      </div>
    </main>
  );
}
