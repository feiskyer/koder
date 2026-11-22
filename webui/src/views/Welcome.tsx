import {
  ArrowUp,
  AtSign,
  BookTemplate,
  Bot,
  ChevronDown,
  Cpu,
  FileText,
  Folder,
  FolderOpen,
  GitBranch,
  Menu as MenuIcon,
  Paperclip,
  Plus,
  SlidersHorizontal,
  Terminal,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type ImageUpload } from "../core/api";
import { baseName, shortPath } from "../core/format";
import { errorText, http } from "../core/http";
import { setPrefs, usePrefs } from "../core/prefs";
import { navigate } from "../core/router";
import { useStore } from "../core/store";
import type { Completion } from "../core/types";
import { defineMessages, t, useLang } from "../i18n";
import { Menu } from "../ui/Menu";
import { Seal } from "../ui/Seal";
import {
  applyCompletion,
  fileSize,
  insertTrigger,
  MAX_FILE_BYTES,
  readFile,
  readImage,
  wantsCompletion,
  type Attachment,
  type FileAttachment,
} from "./composer/shared";
import { TemplateManager } from "./composer/TemplateManager";
import {
  KNOWN_MODES,
  ModeIcon,
  modeHint,
  modeLabel,
  readConfigModelSummary,
  WelcomeEffortPicker,
  WelcomeModelPicker,
  type ConfigModelSummary,
} from "./session/Pickers";

const m = defineMessages(
  {
    recent: "Recent projects",
    chooseFolder: "Choose another folder…",
    starts: "Try starting with",
    startExplain: "Explain this codebase",
    startExplainText: "Give me a concise tour of this project: layout, entry points, and how tests run.",
    startReview: "Review uncommitted changes",
    startReviewText: "Review the uncommitted changes in this repository and flag anything risky or incomplete.",
    startTests: "Run the test suite",
    startTestsText: "Run the test suite and report any failures with their cause.",
    startTodo: "Find TODOs and prioritise",
    startTodoText: "List the TODO and FIXME comments in this project, grouped by area, and propose which to do first.",
    introTitle: "Welcome to Koder",
    introBody: "Sessions here share history, settings, MCP servers and approvals with your terminal.",
    introModel: "Answers come from {model} via {provider}.",
    introModelEnv: "The model is set by {name} in this environment.",
    introChange: "Change model",
    introSettings: "Settings covers models, permissions, hooks, skills, plugins and raw config files.",
    introKeys: "{palette} opens the command palette. Press {keys} anywhere for shortcuts.",
    introDone: "Got it",
    dismiss: "Dismiss",
    add: "Attach files, mentions, commands or options",
    mention: "Mention file or agent",
    slashCmd: "Commands & skills",
    customModelLabel: "Model",
    customModelPlaceholder: "e.g. openai/gpt-5.4 or claude/claude-sonnet-4-5",
    worktreeToggle: "Start in a new Git worktree",
    worktreeBranch: "Worktree branch",
    worktreeBranchPlaceholder: "feat/my-task",
    worktreeNeedBranch: "Enter a branch name for the new worktree.",
    cliArgs: "CLI arguments…",
    bareTag: "Bare session",
    manageTemplates: "Manage templates…",
    close: "Close",
  },
  {
    recent: "最近的项目",
    chooseFolder: "选择其他目录…",
    starts: "试试这样开始",
    startExplain: "介绍这个代码库",
    startExplainText: "简明介绍这个项目的目录结构、入口以及测试怎么跑。",
    startReview: "审阅未提交的改动",
    startReviewText: "审阅这个仓库里未提交的改动，指出有风险或不完整的地方。",
    startTests: "运行测试",
    startTestsText: "运行测试套件，如有失败说明原因。",
    startTodo: "整理待办与 TODO",
    startTodoText: "按模块列出项目里的 TODO 和 FIXME，并建议先做哪些。",
    introTitle: "欢迎使用 Koder",
    introBody: "这里的会话与终端共享历史记录、设置、MCP 服务器和审批规则。",
    introModel: "回答来自 {model}（供应商 {provider}）。",
    introModelEnv: "当前模型由环境变量 {name} 指定。",
    introChange: "更换模型",
    introSettings: "设置页涵盖模型、权限、钩子、技能、插件和原始配置文件。",
    introKeys: "按 {palette} 打开命令面板，任意处按 {keys} 查看快捷键。",
    introDone: "知道了",
    dismiss: "关闭",
    add: "添加图片、引用、命令或会话选项",
    mention: "引用文件或代理",
    slashCmd: "命令与技能",
    customModelLabel: "模型",
    customModelPlaceholder: "例如 openai/gpt-5.4 或 claude/claude-sonnet-4-5",
    worktreeToggle: "在新的 Git 工作树中启动",
    worktreeBranch: "工作树分支",
    worktreeBranchPlaceholder: "feat/my-task",
    worktreeNeedBranch: "请为新工作树输入分支名。",
    cliArgs: "命令行参数…",
    bareTag: "精简会话",
    manageTemplates: "管理模板…",
    close: "关闭",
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
        <button type="button" className="icon-btn" aria-label={m("dismiss")} onClick={() => setPrefs({ introduced: true })}>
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
            <button type="button" className="link" onClick={() => navigate("/settings/models")}>
              {m("introChange")}
            </button>
          </li>
        )}
        <li>{m("introSettings")}</li>
        <li>{m("introKeys", { palette: "⌘K / Ctrl+K", keys: "?" })}</li>
      </ul>
      <button type="button" className="btn btn-primary" onClick={() => setPrefs({ introduced: true })}>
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
  onStart: (
    text: string,
    options: Record<string, unknown>,
    images?: ImageUpload[],
    files?: ImageUpload[],
  ) => Promise<void>;
}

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
      .slice(0, 6)
      .map(([path]) => path);
  }, [sessions, project]);

  const [text, setText] = useState("");
  const [managingTemplates, setManagingTemplates] = useState(false);
  const [images, setImages] = useState<Attachment[]>([]);
  const [files, setFiles] = useState<FileAttachment[]>([]);
  const [dragging, setDragging] = useState(false);
  const [items, setItems] = useState<Completion[]>([]);
  const [active, setActive] = useState(0);
  const [chosen, setChosen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [modelSummary, setModelSummary] = useState<ConfigModelSummary>({
    model: "",
    provider: "",
    effort: "medium",
    candidates: [],
  });
  const [model, setModel] = useState("");
  const [showCustomModel, setShowCustomModel] = useState(false);
  const [effort, setEffort] = useState("");
  const [agent, setAgent] = useState("");
  const [agents, setAgents] = useState<{ name: string; description?: string }[]>([]);
  const [mode, setMode] = useState("");
  const [bare, setBare] = useState(false);
  const [extra, setExtra] = useState("");
  const [showArgs, setShowArgs] = useState(false);
  const [isRepo, setIsRepo] = useState(false);
  const [useWorktree, setUseWorktree] = useState(false);
  const [branchName, setBranchName] = useState("");

  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const ticket = useRef(0);

  useEffect(() => {
    let mounted = true;
    void readConfigModelSummary()
      .then((summary) => mounted && setModelSummary(summary))
      .catch(() => undefined);
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!project) return;
    let mounted = true;
    void http
      .get<{ agents?: { name: string; description?: string }[] }>("/api/agents", { cwd: project })
      .then((res) => mounted && setAgents(res.agents ?? []))
      .catch(() => mounted && setAgents([]));
    void http
      .get<{ repository?: boolean }>("/api/git/status", { cwd: project })
      .then((res) => {
        if (!mounted) return;
        const repo = Boolean(res.repository);
        setIsRepo(repo);
        if (!repo) setUseWorktree(false);
      })
      .catch(() => mounted && setIsRepo(false));
    return () => {
      mounted = false;
    };
  }, [project]);

  useEffect(() => {
    const element = area.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 260)}px`;
  }, [text]);

  const complete = useCallback(
    (value: string, cursor: number) => {
      const prefix = value.slice(0, cursor);
      const mine = ++ticket.current;
      if (!wantsCompletion(prefix)) {
        setItems([]);
        return;
      }
      void api
        .completeGlobal(prefix, project || undefined)
        .then((found) => {
          if (mine !== ticket.current) return;
          setItems(found.slice(0, 15));
          setActive(0);
          setChosen(false);
        })
        .catch(() => {
          if (mine === ticket.current) setItems([]);
        });
    },
    [project],
  );

  const triggerSymbol = (symbol: "@" | "/") => {
    const element = area.current;
    const cursor = element ? element.selectionStart : text.length;
    const { next, cursor: at } = insertTrigger(text, cursor, symbol);
    setText(next);
    complete(next, at);
    requestAnimationFrame(() => {
      element?.focus();
      element?.setSelectionRange(at, at);
    });
  };

  const accept = (item: Completion) => {
    const element = area.current!;
    const cursor = element.selectionStart;
    const { next, cursor: at, drillDown } = applyCompletion(text, cursor, item);
    setText(next);
    if (!drillDown) setItems([]);
    requestAnimationFrame(() => {
      element.setSelectionRange(at, at);
      element.focus();
      if (drillDown) complete(next, at);
    });
  };

  const addFiles = async (dropped: Iterable<File>) => {
    const all = [...dropped];
    const pictures = all.filter((file) => file.type.startsWith("image/"));
    const others = all.filter((file) => !file.type.startsWith("image/"));
    const large = others.find((file) => file.size > MAX_FILE_BYTES);
    if (large) setError(t("composer.fileTooLarge", { name: large.name }));
    if (pictures.length) setImages([...images, ...(await Promise.all(pictures.map(readImage)))].slice(0, 8));
    const accepted = others.filter((file) => file.size <= MAX_FILE_BYTES);
    if (accepted.length) setFiles([...files, ...(await Promise.all(accepted.map(readFile)))].slice(0, 10));
  };

  const start = async () => {
    if (!text.trim() || busy) return;
    if (useWorktree && !branchName.trim()) {
      setError(m("worktreeNeedBranch"));
      return;
    }
    setBusy(true);
    setError("");
    setItems([]);
    try {
      let sessionCwd: string | undefined;
      if (useWorktree && project) {
        const created = await http.post<{ worktree?: { path?: string } | null }>("/api/git/worktrees", {
          cwd: project,
          branch: branchName.trim(),
        });
        sessionCwd = created.worktree?.path || undefined;
      }
      await onStart(
        text,
        {
          ...(sessionCwd ? { cwd: sessionCwd } : {}),
          model: model.trim() || undefined,
          reasoning_effort: effort || undefined,
          agent: agent.trim() || undefined,
          permission_mode: mode || undefined,
          bare: bare || undefined,
          args: extra.trim() || undefined,
        },
        images.map(({ name, data }) => ({ name, data })),
        files.map(({ name, data }) => ({ name, data })),
      );
    } catch (failure) {
      setError(t("error.send", { error: errorText(failure) }));
      setBusy(false);
    }
  };

  const onKey = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return;
    if (items.length) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const step = event.key === "ArrowDown" ? 1 : -1;
        setActive(chosen ? (active + step + items.length) % items.length : step > 0 ? 0 : items.length - 1);
        setChosen(true);
        return;
      }
      if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey)) {
        event.preventDefault();
        accept(items[active]);
        return;
      }
      if (event.key === "Escape") {
        event.preventDefault();
        setItems([]);
        return;
      }
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void start();
    }
  };

  const canSend = Boolean(text.trim()) && !busy;
  const projectLabel = baseName(project) || shortPath(project, home);

  return (
    <main className="main welcome">
      <header className="topbar">
        <button type="button" className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <MenuIcon size={17} strokeWidth={1.75} />
        </button>
      </header>
      <div className="welcome-body">
        {!prefs.introduced && <Intro />}
        <Seal size={40} />
        <h1>{t("empty.title")}</h1>
        <p>{t("empty.body")}</p>
        <div className="composer welcome-composer-wrap">
          {items.length > 0 && (
            <ul className="completions" role="listbox">
              {items.map((item, index) => (
                <li key={`${item.text}:${index}`} role="option" aria-selected={index === active}>
                  <button type="button" onMouseDown={(event) => (event.preventDefault(), accept(item))}>
                    <span className="mono">{item.display}</span>
                    <span className="completion-meta">{item.meta}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          <input
            ref={picker}
            type="file"
            multiple
            hidden
            onChange={(event) => {
              void addFiles(event.target.files ?? []);
              event.target.value = "";
            }}
          />
          <form
            className="composer-box welcome-composer"
            data-shell={text.startsWith("!") || undefined}
            data-dragging={dragging || undefined}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              void addFiles(event.dataTransfer.files);
            }}
            onSubmit={(event) => {
              event.preventDefault();
              void start();
            }}
          >
            {showCustomModel && (
              <div className="composer-subrow">
                <Cpu size={13} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
                <span className="subrow-label">{m("customModelLabel")}</span>
                <input
                  className="subrow-input mono"
                  value={model}
                  placeholder={m("customModelPlaceholder")}
                  aria-label={m("customModelLabel")}
                  spellCheck={false}
                  autoFocus
                  onChange={(event) => setModel(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === "Escape") {
                      event.preventDefault();
                      setShowCustomModel(false);
                      area.current?.focus();
                    }
                  }}
                />
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={m("close")}
                  onClick={() => setShowCustomModel(false)}
                >
                  <X size={13} strokeWidth={1.75} />
                </button>
              </div>
            )}
            {isRepo && useWorktree && (
              <div className="composer-subrow">
                <GitBranch size={13} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
                <span className="subrow-label">{m("worktreeBranch")}</span>
                <input
                  className="subrow-input mono"
                  value={branchName}
                  placeholder={m("worktreeBranchPlaceholder")}
                  aria-label={m("worktreeBranch")}
                  spellCheck={false}
                  onChange={(event) => setBranchName(event.target.value)}
                />
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={m("close")}
                  onClick={() => setUseWorktree(false)}
                >
                  <X size={13} strokeWidth={1.75} />
                </button>
              </div>
            )}
            {(showArgs || bare || Boolean(extra)) && (
              <div className="composer-subrow">
                <Terminal size={13} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
                {bare && (
                  <button type="button" className="subrow-pill" onClick={() => setBare(false)} title={t("new.bare")}>
                    {m("bareTag")} ×
                  </button>
                )}
                {(showArgs || Boolean(extra)) && (
                  <input
                    className="subrow-input mono"
                    value={extra}
                    placeholder={t("new.argsHint")}
                    aria-label={t("new.args")}
                    spellCheck={false}
                    onChange={(event) => setExtra(event.target.value)}
                  />
                )}
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={m("close")}
                  onClick={() => {
                    setShowArgs(false);
                    setExtra("");
                    setBare(false);
                  }}
                >
                  <X size={13} strokeWidth={1.75} />
                </button>
              </div>
            )}
            {images.length > 0 && (
              <ul className="attachments">
                {images.map((image, index) => (
                  <li key={index}>
                    <img src={image.url} alt={image.name} />
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label={t("queue.remove")}
                      onClick={() => setImages(images.filter((_, i) => i !== index))}
                    >
                      <X size={12} strokeWidth={2} />
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {files.length > 0 && (
              <ul className="attached-files">
                {files.map((file, index) => (
                  <li key={`${file.name}:${index}`}>
                    <FileText size={13} strokeWidth={1.75} aria-hidden />
                    <span className="mono">{file.name}</span>
                    <span className="mono num">{fileSize(file.size)}</span>
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label={t("queue.remove")}
                      onClick={() => setFiles(files.filter((_, i) => i !== index))}
                    >
                      <X size={12} strokeWidth={2} />
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <textarea
              ref={area}
              autoFocus
              rows={3}
              value={text}
              placeholder={t("composer.placeholder")}
              aria-label={t("composer.placeholder")}
              onChange={(event) => {
                setText(event.target.value);
                complete(event.target.value, event.target.selectionStart);
              }}
              onKeyDown={onKey}
              onPaste={(event) => void addFiles(event.clipboardData.files)}
            />
            <div className="composer-row">
              <div className="composer-left">
                <Menu
                  align="left"
                  className="composer-icon-btn composer-plus"
                  label={m("add")}
                  groups={[
                    {
                      items: [
                        {
                          label: t("composer.attach"),
                          icon: <Paperclip size={14} strokeWidth={1.75} aria-hidden />,
                          onSelect: () => picker.current?.click(),
                        },
                        {
                          label: m("mention"),
                          icon: <AtSign size={14} strokeWidth={1.75} aria-hidden />,
                          hint: "@",
                          onSelect: () => triggerSymbol("@"),
                        },
                        {
                          label: m("slashCmd"),
                          icon: <Terminal size={14} strokeWidth={1.75} aria-hidden />,
                          hint: "/",
                          onSelect: () => triggerSymbol("/"),
                        },
                      ],
                    },
                    {
                      title: m("starts"),
                      items: [
                        ...prefs.promptTemplates.map((tpl) => ({
                          label: tpl.title,
                          icon: <BookTemplate size={14} strokeWidth={1.75} aria-hidden />,
                          onSelect: () => {
                            setText((prev) => (prev.trim() ? `${prev.trimEnd()}\n\n${tpl.body}` : tpl.body));
                            area.current?.focus();
                          },
                        })),
                        ...STARTS.map(([label, prompt]) => ({
                          label: m(label),
                          icon: <BookTemplate size={14} strokeWidth={1.75} aria-hidden />,
                          onSelect: () => setText(m(prompt)),
                        })),
                        {
                          label: m("manageTemplates"),
                          icon: <SlidersHorizontal size={14} strokeWidth={1.75} aria-hidden />,
                          onSelect: () => setManagingTemplates(true),
                        },
                      ],
                    },
                    {
                      title: t("new.options"),
                      items: [
                        {
                          label: m("bareTag"),
                          hint: t("new.bare"),
                          checked: bare,
                          onSelect: () => setBare((v) => !v),
                        },
                        {
                          label: m("cliArgs"),
                          checked: showArgs || Boolean(extra),
                          onSelect: () => setShowArgs((v) => !v),
                        },
                      ],
                    },
                  ]}
                >
                  <Plus size={16} strokeWidth={1.9} />
                </Menu>
                <Menu
                  align="left"
                  className="chip pick composer-ctrl"
                  label={`${t("empty.project")}: ${shortPath(project, home)}`}
                  groups={[
                    {
                      title: m("recent"),
                      items: [
                        {
                          label: projectLabel,
                          hint: shortPath(project, home),
                          checked: true,
                          onSelect: () => undefined,
                        },
                        ...recent.map((path) => ({
                          label: baseName(path),
                          hint: shortPath(path, home),
                          checked: false,
                          onSelect: () => onProject(path),
                        })),
                      ],
                    },
                    {
                      items: [
                        {
                          label: m("chooseFolder"),
                          icon: <FolderOpen size={14} strokeWidth={1.75} aria-hidden />,
                          onSelect: onPickProject,
                        },
                      ],
                    },
                  ]}
                >
                  <Folder size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
                  <b className="ctrl-label">{projectLabel}</b>
                  <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
                </Menu>
                <WelcomeModelPicker
                  value={model}
                  defaultModel={modelSummary.model}
                  candidates={modelSummary.candidates}
                  onChange={setModel}
                  onCustom={() => setShowCustomModel(true)}
                />
                <WelcomeEffortPicker
                  value={effort}
                  defaultEffort={modelSummary.effort}
                  onChange={setEffort}
                />
                <Menu
                  align="left"
                  className="chip pick composer-ctrl"
                  label={t("new.mode")}
                  dataMode={mode || undefined}
                  groups={[
                    {
                      title: t("new.mode"),
                      items: [
                        {
                          label: t("new.modeDefault"),
                          checked: !mode,
                          onSelect: () => setMode(""),
                        },
                        ...KNOWN_MODES.map((value) => ({
                          label: modeLabel(value),
                          hint: modeHint(value),
                          checked: mode === value,
                          danger: value === "bypass",
                          onSelect: () => setMode(value),
                        })),
                      ],
                    },
                  ]}
                >
                  <span className="ctrl-icon">
                    <ModeIcon mode={mode || "default"} size={14} />
                  </span>
                  <span className="ctrl-label">{mode ? modeLabel(mode) : t("new.modeDefault")}</span>
                  <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
                </Menu>
                <Menu
                  align="left"
                  className="chip pick composer-ctrl"
                  label={t("new.agent")}
                  groups={[
                    {
                      title: t("new.agent"),
                      items: [
                        {
                          label: t("new.agentDefault"),
                          checked: !agent,
                          onSelect: () => setAgent(""),
                        },
                        ...agents.map((entry) => ({
                          label: entry.name,
                          hint: entry.description,
                          checked: agent === entry.name,
                          onSelect: () => setAgent(entry.name),
                        })),
                      ],
                    },
                  ]}
                >
                  <Bot size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
                  <span className="ctrl-label">{agent || t("new.agentDefault")}</span>
                  <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
                </Menu>
                {isRepo && (
                  <button
                    type="button"
                    className="composer-icon-btn"
                    data-active={useWorktree || undefined}
                    aria-pressed={useWorktree}
                    aria-label={m("worktreeToggle")}
                    title={m("worktreeToggle")}
                    onClick={() => setUseWorktree((v) => !v)}
                  >
                    <GitBranch size={15} strokeWidth={1.75} />
                  </button>
                )}
              </div>
              <div className="composer-right">
                <button
                  type="submit"
                  className="btn-send composer-circle"
                  data-ready={canSend || undefined}
                  disabled={!canSend}
                  aria-label={t("composer.send")}
                  title={t("composer.send")}
                >
                  <ArrowUp size={16} strokeWidth={2.2} />
                </button>
              </div>
            </div>
          </form>
        </div>
        {error && <p className="inline-error">{error}</p>}
        {!text && (
          <div className="welcome-starts" role="group" aria-label={m("starts")}>
            <span>{m("starts")}</span>
            <ul>
              {STARTS.map(([label, prompt]) => (
                <li key={label}>
                  <button type="button" onClick={() => setText(m(prompt))}>
                    {m(label)}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      {managingTemplates && (
        <TemplateManager
          onClose={() => setManagingTemplates(false)}
          onInsert={(snippet) => {
            setText((prev) => (prev.trim() ? `${prev.trimEnd()}\n\n${snippet}` : snippet));
            area.current?.focus();
          }}
        />
      )}
    </main>
  );
}
