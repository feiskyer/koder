import { ChevronRight, Pause, Play, RefreshCw, Square, Terminal as TerminalIcon } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type Changes } from "../core/api";
import { cost, duration, modelName, shortPath, tokens } from "../core/format";
import { FILE_EDIT, parseDiff, target, type FileDiff } from "../core/tools";
import type { AgentRow, Block, Status, ToolBlock } from "../core/types";
import { defineMessages, t, useLang, type MessageKey } from "../i18n";
import { TailPath } from "../ui/Inline";
import { CopyButton, DiffView } from "./blocks";
import { turnAnchor } from "./session/TurnRail";
import { countSteps, groupTurns, turnLabel } from "./session/turns";

const m = defineMessages(
  {
    goalPause: "Pause",
    goalResume: "Resume",
    goalStop: "Clear",
    goalBudget: "Budget",
    agentTools: "{count} tools",
    agentAnswer: "Result",
    agentDetail: "Detail",
    agentNone: "No sub-agents or background tasks in this session.",
    bgTasks: "Background tasks & team",
    bgCheck: "Check tasks",
    bgOutput: "Output",
    bgRunning: "running",
    bgDone: "completed",
    bgFailed: "failed",
    trajectory: "Trajectory & timing",
    turnsStat: "{count} turns",
    stepsStat: "{count} steps",
    turnSteps: "{count} steps",
    turnStep: "1 step",
    jumpTurn: "Jump to turn #{num}",
  },
  {
    goalPause: "暂停",
    goalResume: "继续",
    goalStop: "清除",
    goalBudget: "预算",
    agentTools: "{count} 次工具调用",
    agentAnswer: "结果",
    agentDetail: "详情",
    agentNone: "此会话尚未运行子代理或后台任务。",
    bgTasks: "后台任务与团队",
    bgCheck: "查看任务",
    bgOutput: "输出",
    bgRunning: "运行中",
    bgDone: "已完成",
    bgFailed: "已失败",
    trajectory: "执行轨迹与统计",
    turnsStat: "{count} 轮",
    stepsStat: "{count} 步",
    turnSteps: "{count} 步",
    turnStep: "1 步",
    jumpTurn: "跳转到第 {num} 轮",
  },
);

interface Props {
  id: string;
  status: Status;
  cwd: string | null;
  home?: string;
  blocks: Block[];
  /** Changes are read again whenever the session comes to rest. */
  idle: boolean;
  onCommand?: (command: string) => void;
}

export function PlanTab({
  status,
  cwd,
  home,
  blocks,
  onCommand,
  onJumpTurn,
}: Pick<Props, "status" | "cwd" | "home" | "onCommand"> & {
  blocks?: Block[];
  onJumpTurn?: (anchor: string) => void;
}) {
  useLang();
  const [traceOpen, setTraceOpen] = useState(false);
  const todos = status.todos ?? [];
  const done = todos.filter((todo) => todo.status === "completed").length;
  const context = status.context;
  const goal = status.goal;
  const paused = goal?.status === "paused";
  const budgetPct =
    goal?.token_budget && goal.token_budget > 0
      ? Math.min(100, Math.round((goal.tokens_used / goal.token_budget) * 100))
      : null;
  const trajectory = useMemo(() => {
    const turns = groupTurns(blocks ?? []).filter((turn) => turn.user !== null);
    let totalSteps = 0;
    let totalElapsed = 0;
    const rows = turns.map((turn) => {
      const steps = countSteps(turn.body);
      const elapsed = turn.summary?.elapsed ?? 0;
      totalSteps += steps;
      totalElapsed += elapsed;
      const usage = turn.summary?.usage;
      const totalTokens = usage ? (usage.input ?? 0) + (usage.output ?? 0) : 0;
      return {
        key: turn.key,
        anchor: turnAnchor(turn),
        number: turn.number,
        label: turnLabel(turn),
        steps,
        elapsed,
        outcome: turn.summary?.outcome ?? "live",
        tokens: totalTokens,
      };
    });
    return { rows, totalSteps, totalElapsed };
  }, [blocks]);
  return (
    <>
      <section>
        <h2>
          {t("inspector.plan")}
          {todos.length > 0 && (
            <span className="mono num">
              {done}/{todos.length}
            </span>
          )}
        </h2>
        {todos.length === 0 ? (
          <p className="quiet">{t("inspector.noPlan")}</p>
        ) : (
          <ol className="todos">
            {todos.map((todo) => (
              <li key={todo.id} data-status={todo.status}>
                <span className="todo-mark" aria-hidden />
                {todo.content}
              </li>
            ))}
          </ol>
        )}
      </section>
      {goal && (
        <section className="goal-panel">
          <h2>
            {t("inspector.goal")}
            <span className="mono">{goal.status}</span>
          </h2>
          <p>{goal.objective}</p>
          {budgetPct !== null && goal.token_budget && (
            <div className="goal-budget">
              <div className="goal-budget-head mono num">
                <span>{m("goalBudget")}</span>
                <span>
                  {tokens(goal.tokens_used)} / {tokens(goal.token_budget)} ({budgetPct}%)
                </span>
              </div>
              <div className="goal-bar" aria-hidden>
                <span style={{ width: `${budgetPct}%` }} />
              </div>
            </div>
          )}
          {onCommand && (
            <div className="goal-actions">
              <button
                className="btn btn-quiet"
                onClick={() => onCommand(paused ? "/goal resume" : "/goal pause")}
              >
                {paused ? <Play size={12} strokeWidth={1.75} /> : <Pause size={12} strokeWidth={1.75} />}
                {m(paused ? "goalResume" : "goalPause")}
              </button>
              <button className="btn btn-quiet" onClick={() => onCommand("/goal cancel")}>
                <Square size={11} strokeWidth={1.75} />
                {m("goalStop")}
              </button>
            </div>
          )}
        </section>
      )}
      <section>
        <h2>{t("inspector.session")}</h2>
        <dl className="facts">
          <dt>{t("inspector.cwd")}</dt>
          <dd>
            <TailPath path={shortPath(cwd, home)} />
          </dd>
          {status.model && (
            <>
              <dt>{t("status.model")}</dt>
              <dd className="mono">
                {status.model_name || modelName(status.model)}
                {status.effort ? ` · ${status.effort}` : ""}
              </dd>
            </>
          )}
          {status.permission_mode && (
            <>
              <dt>{t("status.mode")}</dt>
              <dd className="mono">{status.permission_mode}</dd>
            </>
          )}
          {status.branch && (
            <>
              <dt>{t("inspector.branch")}</dt>
              <dd className="mono">{status.branch}</dd>
            </>
          )}
          {status.pr && (
            <>
              <dt>{t("inspector.pr")}</dt>
              <dd>
                <a href={status.pr.url} target="_blank" rel="noreferrer noopener">
                  #{status.pr.number} · {status.pr.state}
                </a>
              </dd>
            </>
          )}
          {context && (
            <>
              <dt>{t("inspector.tokens")}</dt>
              <dd className="mono num">
                {tokens(context.input)} {t("status.in")} · {tokens(context.output)} {t("status.out")}
              </dd>
            </>
          )}
          {status.cost && !status.cost.unavailable && status.cost.total > 0 && (
            <>
              <dt>{t("inspector.cost")}</dt>
              <dd className="mono num">{cost(status.cost.total)}</dd>
            </>
          )}
        </dl>
      </section>
      {trajectory.rows.length > 0 && (
        <section className="trajectory-panel">
          <h2>
            <button
              type="button"
              className="section-toggle"
              aria-expanded={traceOpen}
              onClick={() => setTraceOpen((value) => !value)}
            >
              <ChevronRight className="chev" size={12} strokeWidth={2} data-open={traceOpen} />
              {m("trajectory")}
            </button>
            <span className="mono num">
              {m("turnsStat", { count: trajectory.rows.length })}
              {trajectory.totalSteps > 0 ? ` · ${m("stepsStat", { count: trajectory.totalSteps })}` : ""}
              {trajectory.totalElapsed >= 0.1 ? ` · ${duration(trajectory.totalElapsed)}` : ""}
            </span>
          </h2>
          {traceOpen && (
            <ol className="trajectory-list">
              {trajectory.rows.map((row) => (
                <li key={row.key}>
                  <button
                    type="button"
                    className="trajectory-row"
                    title={m("jumpTurn", { num: row.number })}
                    onClick={() => onJumpTurn?.(row.anchor)}
                  >
                    <span className="trajectory-dot" data-outcome={row.outcome} aria-hidden />
                    <span className="mono num trajectory-num">#{row.number}</span>
                    <span className="trajectory-label">{row.label || "…"}</span>
                    <span className="mono num trajectory-meta">
                      {row.steps === 1
                        ? m("turnStep")
                        : row.steps > 1
                          ? m("turnSteps", { count: row.steps })
                          : ""}
                      {row.elapsed >= 0.1 ? `${row.steps ? " · " : ""}${duration(row.elapsed)}` : ""}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          )}
        </section>
      )}
    </>
  );
}

export function ChangesTab({ id, idle }: { id: string; idle: boolean }) {
  const [changes, setChanges] = useState<Changes | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [diff, setDiff] = useState<FileDiff[] | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    api
      .changes(id)
      .then((value) => (setChanges(value), setError("")))
      .catch((failure) => setError((failure as Error).message));
  }, [id]);

  useEffect(load, [load, idle]);

  useEffect(() => {
    if (!open) return;
    let current = true;
    setDiff(null);
    api
      .fileDiff(id, open)
      .then((value) => current && setDiff(parseDiff(value.diff)))
      .catch(() => current && setDiff([]));
    return () => {
      current = false;
    };
  }, [id, open, changes]);

  const files = changes?.files ?? [];
  const added = files.reduce((sum, file) => sum + (file.added ?? 0), 0);
  const removed = files.reduce((sum, file) => sum + (file.removed ?? 0), 0);
  return (
    <section>
      <h2>
        <span>
          {t("inspector.changes")}
          {changes?.branch && <span className="mono branch">{changes.branch}</span>}
        </span>
        <span className="mono num">
          {files.length > 0 && (
            <>
              <span className="plus">+{added}</span> <span className="minus">−{removed}</span>
            </>
          )}
          <button className="icon-btn" onClick={load} aria-label={t("inspector.refresh")} title={t("inspector.refresh")}>
            <RefreshCw size={13} strokeWidth={1.75} />
          </button>
        </span>
      </h2>
      {error && <p className="inline-error">{error}</p>}
      {changes && !changes.repository && <p className="quiet">{t("inspector.notRepo")}</p>}
      {changes?.repository && files.length === 0 && <p className="quiet">{t("inspector.noChanges")}</p>}
      <ul className="changes">
        {files.map((file) => (
          <li key={file.path}>
            <button
              className="change-row"
              aria-expanded={open === file.path}
              onClick={() => setOpen(open === file.path ? null : file.path)}
            >
              <span className="mono change-status" data-status={file.status}>
                {file.status === "untracked" ? "new" : file.status}
              </span>
              <TailPath path={file.path} />
              <span className="mono num change-count">
                {file.added !== null && <span className="plus">+{file.added}</span>}{" "}
                {file.removed !== null && <span className="minus">−{file.removed}</span>}
              </span>
            </button>
            {open === file.path &&
              (diff === null ? (
                <div className="skeleton-list" aria-hidden>
                  <span style={{ width: "70%" }} />
                  <span style={{ width: "48%" }} />
                </div>
              ) : diff.length === 0 ? (
                <p className="quiet">{t("inspector.noDiff")}</p>
              ) : (
                diff.map((part, index) => <DiffView key={index} file={part} />)
              ))}
          </li>
        ))}
      </ul>
    </section>
  );
}

const BG_TOOL_NAMES = new Set([
  "task_output",
  "task_stop",
  "agent_output",
  "agent_stop",
  "team_create",
  "team_send",
  "team_status",
  "team_delete",
  "send_message",
]);

function isBackgroundTaskTool(block: Block): block is ToolBlock {
  if (block.kind !== "tool") return false;
  if (BG_TOOL_NAMES.has(block.name)) return true;
  if ((block.name === "run_shell" || block.name === "shell" || block.name === "bash") && block.inputs?.run_in_background) {
    return true;
  }
  return false;
}

export function AgentsTab({ blocks, onCommand }: { blocks: Block[]; onCommand?: (command: string) => void }) {
  useLang();
  const [expanded, setExpanded] = useState<string | null>(null);
  const { rows, bgTasks } = useMemo(() => {
    const found: { key: string; agent: AgentRow; blockResult: string | null }[] = [];
    const seen = new Set<string>();
    const tasks: ToolBlock[] = [];
    for (let index = blocks.length - 1; index >= 0; index -= 1) {
      const block = blocks[index];
      if (block.kind === "agents") {
        for (const agent of block.agents) {
          const key = `${block.id}:${agent.agent_id}`;
          if (seen.has(key)) continue;
          seen.add(key);
          found.push({ key, agent, blockResult: block.result });
        }
      } else if (isBackgroundTaskTool(block)) {
        tasks.push(block);
      }
    }
    return { rows: found, bgTasks: tasks };
  }, [blocks]);

  return (
    <>
      <section>
        <h2>
          {t("inspector.agents")}
          {rows.length > 0 && <span className="mono num">{rows.length}</span>}
        </h2>
        {rows.length === 0 && bgTasks.length === 0 ? (
          <p className="quiet">{m("agentNone")}</p>
        ) : rows.length === 0 ? (
          <p className="quiet">{t("inspector.noAgents")}</p>
        ) : (
          <ul className="agent-list agent-tree">
            {rows.map(({ key, agent, blockResult }, index) => {
              const isOpen = expanded === key;
              const body = agent.answer || blockResult || "";
              const expandable = Boolean(body || agent.detail);
              return (
                <li
                  key={key}
                  className="agent-node"
                  style={{ "--agent": `var(--agent-${(index % 5) + 1})` } as never}
                >
                  <button
                    type="button"
                    className="agent-row-btn"
                    aria-expanded={expandable ? isOpen : undefined}
                    onClick={() => expandable && setExpanded(isOpen ? null : key)}
                  >
                    <ChevronRight
                      size={12}
                      strokeWidth={2}
                      className="agent-chev"
                      data-open={isOpen || undefined}
                      style={{ opacity: expandable ? 1 : 0.25 }}
                    />
                    <span className="agent-dot" data-status={agent.status} aria-hidden />
                    <span className="agent-name">{agent.label}</span>
                    <span className="mono agent-state">
                      {t(`agents.status.${agent.status}` as MessageKey)}
                      {agent.current_tool ? ` · ${agent.current_tool}` : ""}
                      {agent.tool_uses > 0 ? ` · ${m("agentTools", { count: agent.tool_uses })}` : ""}
                    </span>
                  </button>
                  {agent.detail && !isOpen && <p className="quiet agent-detail">{agent.detail}</p>}
                  {isOpen && (
                    <div className="agent-transcript">
                      <div className="agent-transcript-meta mono">
                        <span>{agent.agent_id}</span>
                        {body && <CopyButton text={body} />}
                      </div>
                      {agent.detail && <p className="quiet">{agent.detail}</p>}
                      {body && <pre className="agent-answer">{body}</pre>}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>
      {(bgTasks.length > 0 || onCommand) && (
        <section>
          <h2>
            <span>{m("bgTasks")}</span>
            <span className="mono num">
              {bgTasks.length > 0 && bgTasks.length}
              {onCommand && (
                <button className="btn btn-quiet agent-check-btn" onClick={() => onCommand("/tasks")}>
                  {m("bgCheck")}
                </button>
              )}
            </span>
          </h2>
          {bgTasks.length > 0 && (
            <ul className="bg-task-list">
              {bgTasks.map((task) => {
                const open = expanded === task.id;
                const subject =
                  String(
                    task.inputs?.command ??
                      task.inputs?.task_id ??
                      task.inputs?.agent_id ??
                      task.inputs?.name ??
                      task.inputs?.to ??
                      task.name,
                  );
                return (
                  <li key={task.id} className="bg-task-item">
                    <button
                      type="button"
                      className="agent-row-btn"
                      aria-expanded={open}
                      onClick={() => setExpanded(open ? null : task.id)}
                    >
                      <TerminalIcon size={12} strokeWidth={1.75} aria-hidden />
                      <span className="mono bg-task-name">{task.name}</span>
                      <span className="bg-task-sub mono">{subject}</span>
                      <span className="mono agent-state" data-status={task.status}>
                        {task.status === "running"
                          ? m("bgRunning")
                          : task.status === "failed"
                            ? m("bgFailed")
                            : m("bgDone")}
                      </span>
                    </button>
                    {open && task.output && (
                      <div className="agent-transcript">
                        <div className="agent-transcript-meta mono">
                          <span>{m("bgOutput")}</span>
                          <CopyButton text={task.output} />
                        </div>
                        <pre className="agent-answer">{task.output}</pre>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}
    </>
  );
}

export function FilesTab({ blocks, cwd }: { blocks: Block[]; cwd: string | null }) {
  const { edited, read } = useMemo(() => {
    const editedPaths = new Map<string, number>();
    const readPaths = new Map<string, number>();
    for (const block of blocks) {
      if (block.kind !== "tool") continue;
      const group = FILE_EDIT.has(block.name) ? editedPaths : block.name === "read_file" ? readPaths : null;
      const path = group ? target(block, cwd) : "";
      if (group && path) group.set(path, (group.get(path) ?? 0) + 1);
    }
    return { edited: [...editedPaths], read: [...readPaths] };
  }, [blocks, cwd]);
  const group = (title: MessageKey, entries: [string, number][]) =>
    entries.length > 0 && (
      <section>
        <h2>
          {t(title)}
          <span className="mono num">{entries.length}</span>
        </h2>
        <ul className="file-list">
          {entries.map(([path, count]) => (
            <li key={path}>
              <TailPath path={path} />
              {count > 1 && <span className="mono num">×{count}</span>}
            </li>
          ))}
        </ul>
      </section>
    );
  if (!edited.length && !read.length) {
    return (
      <section>
        <h2>{t("inspector.files")}</h2>
        <p className="quiet">{t("inspector.noFiles")}</p>
      </section>
    );
  }
  return (
    <>
      {group("inspector.edited", edited)}
      {group("inspector.read", read)}
    </>
  );
}
