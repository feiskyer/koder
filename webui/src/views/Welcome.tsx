import { GitBranch, Menu, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { baseName, shortPath } from "../core/format";
import { errorText, http } from "../core/http";
import { setPrefs, usePrefs } from "../core/prefs";
import { navigate } from "../core/router";
import { useStore } from "../core/store";
import { defineMessages, t, useLang } from "../i18n";
import { Seal } from "../ui/Seal";

const m = defineMessages(
  {
    recent: "Recent projects",
    starts: "Or start from one of these",
    startExplain: "Explain this project",
    startExplainText: "Read this project and explain what it does, how it is organised and how to run it.",
    startReview: "Review my changes",
    startReviewText: "Review the uncommitted changes in this project. Point out bugs, risky edits and anything missing tests.",
    startTests: "Find and fix a failing test",
    startTestsText: "Run the test suite, pick one failing test, find the cause and fix it. Show me the diff before anything else.",
    startTodo: "Tidy up the TODOs",
    startTodoText: "List the TODO and FIXME comments in this project, grouped by area, and propose which to do first.",
    introTitle: "This is Koder in your browser",
    introBody:
      "It runs the same agent as the terminal, on this machine, with the same configuration and the same sessions. Start a session here and continue it in the terminal, or the other way round.",
    introModel: "Answers come from {model} via {provider}.",
    introModelEnv: "The model is set by ${name} in the environment of this gateway.",
    introChange: "Change the model",
    introSettings: "Every setting of the command line has a page under Settings.",
    introKeys: "Press {palette} for the command palette and {keys} for the shortcuts.",
    introDone: "Got it",
    dismiss: "Dismiss",
    worktreeToggle: "New worktree",
    worktreeBranch: "Branch name",
    worktreeBranchPlaceholder: "feat/my-task",
    worktreeNeedBranch: "Enter a branch name for the new worktree.",
    agentLabel: "Agent",
    modeLabel: "Mode",
  },
  {
    recent: "最近的项目",
    starts: "或者从这些开始",
    startExplain: "讲解这个项目",
    startExplainText: "阅读这个项目，说明它做什么、如何组织、怎样运行。",
    startReview: "审查我的改动",
    startReviewText: "审查此项目中未提交的改动，指出缺陷、有风险的修改和缺少测试的地方。",
    startTests: "找出并修复一个失败的测试",
    startTestsText: "运行测试套件，挑一个失败的测试，找到原因并修复。先把 diff 给我看。",
    startTodo: "整理 TODO",
    startTodoText: "列出此项目中的 TODO 和 FIXME 注释，按模块分组，并建议先做哪些。",
    introTitle: "这是浏览器里的 Koder",
    introBody: "它与终端运行的是同一个代理，就在这台机器上，使用同一份配置和同一批会话。可以在这里开始一个会话，再到终端里继续，反过来也一样。",
    introModel: "回答来自 {model}（供应商 {provider}）。",
    introModelEnv: "模型由此网关环境中的 ${name} 指定。",
    introChange: "更换模型",
    introSettings: "命令行的每一项设置，在“设置”里都有对应的页面。",
    introKeys: "按 {palette} 打开命令面板，按 {keys} 查看快捷键。",
    introDone: "知道了",
    dismiss: "关闭",
    worktreeToggle: "新建工作树",
    worktreeBranch: "分支名称",
    worktreeBranchPlaceholder: "feat/my-task",
    worktreeNeedBranch: "请为新工作树填写分支名。",
    agentLabel: "代理",
    modeLabel: "模式",
  },
);

const STARTS = [
  ["startExplain", "startExplainText"],
  ["startReview", "startReviewText"],
  ["startTests", "startTestsText"],
  ["startTodo", "startTodoText"],
] as const;

interface ModelFacts {
  values: { model?: { name?: string; provider?: string } };
  env: Record<string, { name: string; active: boolean }>;
}

/** What a newcomer needs to know, shown until dismissed. */
function Intro() {
  const [facts, setFacts] = useState<ModelFacts | null>(null);
  useEffect(() => {
    void http
      .get<ModelFacts>("/api/config")
      .then(setFacts)
      .catch(() => undefined);
  }, []);
  const model = facts?.values.model;
  const override = facts?.env["model.name"];
  return (
    <aside className="intro" aria-label={m("introTitle")}>
      <header>
        <h2>{m("introTitle")}</h2>
        <button className="icon-btn" aria-label={m("dismiss")} onClick={() => setPrefs({ introduced: true })}>
          <X size={15} strokeWidth={1.75} />
        </button>
      </header>
      <p>{m("introBody")}</p>
      <ul>
        {model?.name && (
          <li>
            {override?.active
              ? m("introModelEnv", { name: override.name })
              : m("introModel", { model: model.name, provider: model.provider ?? "" })}{" "}
            <button className="link" onClick={() => navigate("/settings/models")}>
              {m("introChange")}
            </button>
          </li>
        )}
        <li>{m("introSettings")}</li>
        <li>{m("introKeys", { palette: "⌘K / Ctrl+K", keys: "?" })}</li>
      </ul>
      <button className="btn btn-primary" onClick={() => setPrefs({ introduced: true })}>
        {m("introDone")}
      </button>
    </aside>
  );
}

interface Props {
  project: string;
  home?: string;
  onNav: () => void;
  onPickProject: () => void;
  onProject: (path: string) => void;
  onStart: (text: string, options: Record<string, unknown>) => Promise<void>;
}

const MODES = ["default", "acceptEdits", "plan", "dontAsk", "strict", "bypass"];

export function Welcome({ project, home, onNav, onPickProject, onProject, onStart }: Props) {
  useLang();
  const prefs = usePrefs();
  const sessions = useStore((s) => s.index);
  // Projects worked in lately, most recent first, apart from the chosen one.
  const recent = useMemo(() => {
    const seen = new Map<string, string>();
    for (const item of sessions) {
      if (!item.cwd || item.cwd === project) continue;
      const stamp = item.updated_at ?? item.created_at ?? "";
      if ((seen.get(item.cwd) ?? "") < stamp) seen.set(item.cwd, stamp);
    }
    return [...seen.entries()]
      .sort((a, b) => b[1].localeCompare(a[1]))
      .slice(0, 5)
      .map(([path]) => path);
  }, [sessions, project]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [agent, setAgent] = useState("");
  const [agents, setAgents] = useState<{ name: string; description?: string }[]>([]);
  const [mode, setMode] = useState("");
  const [bare, setBare] = useState(false);
  const [extra, setExtra] = useState("");
  const [isRepo, setIsRepo] = useState(false);
  const [useWorktree, setUseWorktree] = useState(false);
  const [branchName, setBranchName] = useState("");

  useEffect(() => {
    if (!project) return;
    let active = true;
    void http
      .get<{ agents?: { name: string; description?: string }[] }>("/api/agents", { cwd: project })
      .then((res) => active && setAgents(res.agents ?? []))
      .catch(() => active && setAgents([]));
    void http
      .get<{ repository?: boolean }>("/api/git/status", { cwd: project })
      .then((res) => {
        if (!active) return;
        const repo = Boolean(res.repository);
        setIsRepo(repo);
        if (!repo) setUseWorktree(false);
      })
      .catch(() => active && setIsRepo(false));
    return () => {
      active = false;
    };
  }, [project]);

  const start = async () => {
    if (!text.trim() || busy) return;
    if (useWorktree && !branchName.trim()) {
      setError(m("worktreeNeedBranch"));
      return;
    }
    setBusy(true);
    setError("");
    try {
      let sessionCwd: string | undefined;
      if (useWorktree && project) {
        const created = await http.post<{ worktree?: { path?: string } | null }>("/api/git/worktrees", {
          cwd: project,
          branch: branchName.trim(),
        });
        sessionCwd = created.worktree?.path || undefined;
      }
      await onStart(text, {
        ...(sessionCwd ? { cwd: sessionCwd } : {}),
        agent: agent.trim() || undefined,
        permission_mode: mode || undefined,
        bare: bare || undefined,
        args: extra.trim() || undefined,
      });
    } catch (failure) {
      setError(t("error.send", { error: errorText(failure) }));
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
        {!prefs.introduced && <Intro />}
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
        <div className="welcome-controls">
          <label className="welcome-select">
            <span>{m("agentLabel")}</span>
            <select value={agent} onChange={(event) => setAgent(event.target.value)} aria-label={t("new.agent")}>
              <option value="">{t("new.agentDefault")}</option>
              {agents.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.name}
                </option>
              ))}
            </select>
          </label>
          <label className="welcome-select">
            <span>{m("modeLabel")}</span>
            <select value={mode} onChange={(event) => setMode(event.target.value)} aria-label={t("new.mode")}>
              <option value="">{t("new.modeDefault")}</option>
              {MODES.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
          {isRepo && (
            <label className="welcome-worktree-toggle">
              <input
                type="checkbox"
                checked={useWorktree}
                onChange={(event) => setUseWorktree(event.target.checked)}
              />
              <GitBranch size={13} strokeWidth={1.75} aria-hidden />
              <span>{m("worktreeToggle")}</span>
            </label>
          )}
          {isRepo && useWorktree && (
            <input
              className="welcome-branch mono"
              value={branchName}
              placeholder={m("worktreeBranchPlaceholder")}
              aria-label={m("worktreeBranch")}
              spellCheck={false}
              onChange={(event) => setBranchName(event.target.value)}
            />
          )}
        </div>
        {recent.length > 0 && (
          <div className="welcome-recent" role="group" aria-label={m("recent")}>
            <span>{m("recent")}</span>
            {recent.map((path) => (
              <button key={path} className="chip" title={path} onClick={() => onProject(path)}>
                {baseName(path)}
              </button>
            ))}
          </div>
        )}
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
        {!text && (
          <div className="welcome-starts" role="group" aria-label={m("starts")}>
            <span>{m("starts")}</span>
            <ul>
              {STARTS.map(([label, prompt]) => (
                <li key={label}>
                  <button onClick={() => setText(m(prompt))}>{m(label)}</button>
                </li>
              ))}
            </ul>
          </div>
        )}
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
