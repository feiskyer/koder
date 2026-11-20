import { RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type Changes } from "../core/api";
import { cost, modelName, shortPath, tokens } from "../core/format";
import { FILE_EDIT, parseDiff, target, type FileDiff } from "../core/tools";
import type { AgentRow, Block, Status } from "../core/types";
import { t, type MessageKey } from "../i18n";
import { TailPath } from "../ui/Inline";
import { DiffView } from "./blocks";

export type InspectorTab = "plan" | "changes" | "agents" | "files";
const TABS: InspectorTab[] = ["plan", "changes", "agents", "files"];

interface Props {
  id: string;
  tab: InspectorTab;
  onTab: (tab: InspectorTab) => void;
  status: Status;
  cwd: string | null;
  home?: string;
  blocks: Block[];
  /** Changes are read again whenever the session comes to rest. */
  idle: boolean;
}

function PlanTab({ status, cwd, home }: Pick<Props, "status" | "cwd" | "home">) {
  const todos = status.todos ?? [];
  const done = todos.filter((todo) => todo.status === "completed").length;
  const context = status.context;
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
      {status.goal && (
        <section>
          <h2>
            {t("inspector.goal")}
            <span className="mono">{status.goal.status}</span>
          </h2>
          <p>{status.goal.objective}</p>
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
    </>
  );
}

function ChangesTab({ id, idle }: { id: string; idle: boolean }) {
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

function AgentsTab({ blocks }: { blocks: Block[] }) {
  const rows = useMemo(() => {
    const found: AgentRow[] = [];
    for (let index = blocks.length - 1; index >= 0; index -= 1) {
      const block = blocks[index];
      if (block.kind === "agents") found.push(...block.agents);
    }
    return found;
  }, [blocks]);
  return (
    <section>
      <h2>
        {t("inspector.agents")}
        {rows.length > 0 && <span className="mono num">{rows.length}</span>}
      </h2>
      {rows.length === 0 ? (
        <p className="quiet">{t("inspector.noAgents")}</p>
      ) : (
        <ul className="agent-list">
          {rows.map((agent, index) => (
            <li key={`${agent.agent_id}:${index}`} style={{ "--agent": `var(--agent-${(index % 5) + 1})` } as never}>
              <span className="agent-dot" data-status={agent.status} aria-hidden />
              <span className="agent-name">{agent.label}</span>
              <span className="mono agent-state">
                {t(`agents.status.${agent.status}` as MessageKey)}
                {agent.current_tool ? ` · ${agent.current_tool}` : ""}
              </span>
              {agent.detail && <span className="quiet agent-detail">{agent.detail}</span>}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function FilesTab({ blocks, cwd }: { blocks: Block[]; cwd: string | null }) {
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

export function Inspector({ id, tab, onTab, status, cwd, home, blocks, idle }: Props) {
  return (
    <aside className="inspector" aria-label={t("inspector.toggle")}>
      <div className="tabs" role="tablist">
        {TABS.map((name) => (
          <button key={name} role="tab" aria-selected={tab === name} onClick={() => onTab(name)}>
            {t(`inspector.${name}` as MessageKey)}
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {tab === "plan" && <PlanTab status={status} cwd={cwd} home={home} />}
        {tab === "changes" && <ChangesTab id={id} idle={idle} />}
        {tab === "agents" && <AgentsTab blocks={blocks} />}
        {tab === "files" && <FilesTab blocks={blocks} cwd={cwd} />}
      </div>
    </aside>
  );
}
