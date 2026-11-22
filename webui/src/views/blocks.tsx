// One component per transcript block kind. Tool results are ruled plates; the
// machine's text is set in mono, everything a person wrote is set in sans.

import { Check, ChevronRight, Copy } from "lucide-react";
import { createContext, memo, useContext, useEffect, useState, type ReactNode } from "react";
import { cost, duration, tokens } from "../core/format";
import type { Detail } from "../core/prefs";
import { highlight, languageOf } from "../core/markdown";
import {
  FILE_EDIT,
  PLAN,
  READ_ONLY,
  SHELL,
  planItems,
  resultDiff,
  shellResult,
  summary as toolSummary,
  target,
  verb,
  type FileDiff,
} from "../core/tools";
import type {
  AgentsBlock,
  Block,
  NoticeBlock,
  OutputBlock,
  ProseBlock,
  SummaryBlock,
  ToolBlock,
  UserBlock,
} from "../core/types";
import { t, type MessageKey } from "../i18n";
import { Ansi } from "../ui/Ansi";
import { Markdown } from "../ui/Markdown";
import { Seal } from "../ui/Seal";

const PREVIEW_LINES = 14;

/** How much of the agent's work is open by default (the reader's preference). */
export const DetailContext = createContext<Detail>("normal");

function Elapsed({ started }: { started: number }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => tick((n) => n + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return <>{duration(Math.max(0, Math.floor(Date.now() / 1000 - started)))}</>;
}

function Meta({ block, waiting }: { block: ToolBlock; waiting?: boolean }) {
  const status = waiting && block.status === "running" ? "awaiting_approval" : block.status;
  const label = status === "completed" ? "" : t(`tool.status.${status}` as MessageKey);
  return (
    <span className="plate-meta mono num" data-status={status}>
      {label}
      {status === "running" && block.started ? (
        <>
          {" · "}
          <Elapsed started={block.started} />
        </>
      ) : block.duration && block.duration >= 0.1 ? (
        `${label ? " · " : ""}${duration(block.duration)}`
      ) : null}
    </span>
  );
}

/** Long machine output folds to its first lines until asked for. */
function Listing({ text, tone }: { text: string; tone?: "error" }) {
  const lines = text.replace(/\n+$/, "").split("\n");
  const [open, setOpen] = useState(useContext(DetailContext) === "verbose");
  const folded = !open && lines.length > PREVIEW_LINES + 2;
  const shown = folded ? lines.slice(0, PREVIEW_LINES) : lines;
  return (
    <div className="listing" data-tone={tone}>
      <pre>{shown.join("\n")}</pre>
      {folded && (
        <button className="fold" onClick={() => setOpen(true)}>
          + {lines.length - PREVIEW_LINES} lines
        </button>
      )}
    </div>
  );
}

export function DiffView({ file }: { file: FileDiff }) {
  const language = languageOf(file.path);
  return (
    <div className="diff" role="table" aria-label={file.path}>
      {file.rows.map((row, index) =>
        row.kind === "hunk" ? (
          <div key={index} className="diff-gap" aria-hidden />
        ) : (
          <div key={index} className={`diff-row diff-${row.kind}`} role="row">
            <span className="diff-n num">{row.old ?? ""}</span>
            <span className="diff-n num">{row.new ?? ""}</span>
            <span className="diff-sign" aria-hidden>
              {row.kind === "add" ? "+" : row.kind === "del" ? "−" : ""}
            </span>
            <code dangerouslySetInnerHTML={{ __html: highlight(row.text, language) || " " }} />
          </div>
        ),
      )}
    </div>
  );
}

function Plate({
  block,
  title,
  subject,
  extra,
  children,
  waiting,
  defaultOpen = true,
}: {
  block: ToolBlock;
  title: string;
  subject: ReactNode;
  extra?: ReactNode;
  children?: ReactNode;
  waiting?: boolean;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(useContext(DetailContext) === "verbose" || defaultOpen);
  const has = Boolean(children);
  return (
    <section className="plate" data-status={block.status}>
      <header>
        <button
          className="plate-head"
          onClick={() => has && setOpen(!open)}
          aria-expanded={has ? open : undefined}
          disabled={!has}
        >
          {has && <ChevronRight className="chev" size={13} strokeWidth={2} data-open={open} />}
          <b>{title}</b>
          <span className="plate-subject mono">{subject}</span>
        </button>
        {extra}
        <Meta block={block} waiting={waiting} />
      </header>
      {open && children}
    </section>
  );
}

function PlanList({ block, compact }: { block: ToolBlock; compact?: boolean }) {
  const items = planItems(block);
  const done = items.filter((item) => item.status === "completed").length;
  if (compact) {
    // An earlier state of a plan that was updated again: one line is enough.
    const current = items.find((item) => item.status === "in_progress");
    return (
      <p className="step mono">
        <b>{verb(block.name)}</b>
        <span className="num">
          {done}/{items.length}
        </span>
        {current && <span>{current.content}</span>}
      </p>
    );
  }
  return (
    <section className="plan" aria-label={t("tool.plan")}>
      <header>
        <b>{t("tool.plan")}</b>
        <span className="mono num">
          {done}/{items.length}
        </span>
      </header>
      <ol>
        {items.map((item, index) => (
          <li key={index} data-status={item.status}>
            <span className="todo-mark" aria-hidden />
            {item.content}
          </li>
        ))}
      </ol>
    </section>
  );
}

interface ToolProps {
  block: ToolBlock;
  cwd?: string | null;
  waiting?: boolean;
  compact?: boolean;
}

const Tool = memo(function Tool({ block, cwd, waiting, compact }: ToolProps) {
  const { name, output } = block;
  if (PLAN.has(name) && planItems(block).length) return <PlanList block={block} compact={compact} />;
  const subject = target(block, cwd);
  const failed = block.status === "failed";

  if (SHELL.has(name)) {
    const result = shellResult(output);
    return (
      <Plate
        block={block}
        title={verb(name)}
        subject={subject}
        waiting={waiting}
        extra={
          result.exit !== null && result.exit !== 0 ? (
            <span className="exit mono num">exit {result.exit}</span>
          ) : null
        }
      >
        {result.body.trim() ? <Listing text={result.body} tone={failed ? "error" : undefined} /> : null}
      </Plate>
    );
  }

  if (FILE_EDIT.has(name)) {
    const { head, files } = resultDiff(output);
    const added = files.reduce((n, file) => n + file.added, 0);
    const removed = files.reduce((n, file) => n + file.removed, 0);
    return (
      <Plate
        block={block}
        title={verb(name)}
        subject={subject}
        waiting={waiting}
        extra={
          files.length ? (
            <span className="delta mono num">
              <span className="plus">+{added}</span> <span className="minus">−{removed}</span>
            </span>
          ) : null
        }
      >
        {files.length ? (
          files.map((file, index) => <DiffView key={index} file={file} />)
        ) : head.trim() && (failed || block.status !== "completed") ? (
          <Listing text={head} tone={failed ? "error" : undefined} />
        ) : null}
      </Plate>
    );
  }

  const brief = toolSummary(block);
  return (
    <Plate
      block={block}
      title={verb(name)}
      subject={
        <>
          {subject}
          {brief && <span className="brief"> · {brief}</span>}
        </>
      }
      waiting={waiting}
      defaultOpen={failed}
    >
      {output.trim() ? <Listing text={output} tone={failed ? "error" : undefined} /> : null}
    </Plate>
  );
});

export interface ExploredGroup {
  kind: "explored";
  id: string;
  members: ToolBlock[];
}

/** A delegating tool call and the agents it started, shown as one step. */
export interface Delegation {
  kind: "delegation";
  id: string;
  tool: ToolBlock;
  agents: AgentsBlock;
}

export const DelegationView = memo(function DelegationView({
  group,
  cwd,
}: {
  group: Delegation;
  cwd?: string | null;
}) {
  return <Agents block={group.agents} parent={group.tool} cwd={cwd} />;
});

/** Consecutive look-ups read as one step: what was read, listed and searched. */
export const Explored = memo(function Explored({
  group,
  cwd,
}: {
  group: ExploredGroup;
  cwd?: string | null;
}) {
  const [open, setOpen] = useState<string | null>(null);
  const total = group.members.reduce((sum, member) => sum + (member.duration ?? 0), 0);
  const running = group.members.some((member) => member.status === "running");
  return (
    <section className="plate explored">
      <header>
        <span className="plate-head">
          <b>{t("tool.explored")}</b>
          <span className="plate-subject mono num">{group.members.length}</span>
        </span>
        <span className="plate-meta mono num" data-status={running ? "running" : undefined}>
          {running ? t("tool.status.running") : total >= 0.1 ? duration(total) : ""}
        </span>
      </header>
      <ul>
        {group.members.map((member) => {
          const brief = toolSummary(member);
          const failed = member.status === "failed";
          const expandable = Boolean(member.output.trim());
          return (
            <li key={member.id} data-status={member.status}>
              <button
                onClick={() => expandable && setOpen(open === member.id ? null : member.id)}
                aria-expanded={expandable ? open === member.id : undefined}
                disabled={!expandable}
              >
                <span className="explored-verb">{verb(member.name)}</span>
                <span className="mono explored-target">{target(member, cwd)}</span>
                <span className="mono num brief">
                  {failed ? t("tool.status.failed") : brief}
                </span>
              </button>
              {open === member.id && <Listing text={member.output} tone={failed ? "error" : undefined} />}
            </li>
          );
        })}
      </ul>
    </section>
  );
});

/** Blocks as shown: runs of read-only calls fold into one explored step. */
export function groupBlocks(blocks: Block[]): (Block | ExploredGroup | Delegation)[] {
  const shown: (Block | ExploredGroup | Delegation)[] = [];
  const groups = new Map<string, AgentsBlock>();
  for (const block of blocks) {
    if (block.kind === "agents" && block.call_id) groups.set(block.call_id, block);
  }
  const merged = new Set<string>();
  let run: ToolBlock[] = [];
  const flush = () => {
    if (run.length > 1) shown.push({ kind: "explored", id: `x:${run[0].id}`, members: run });
    else shown.push(...run);
    run = [];
  };
  for (const block of blocks) {
    if (block.kind === "tool" && READ_ONLY.has(block.name)) {
      run.push(block);
      continue;
    }
    flush();
    const agents = block.kind === "tool" && block.call_id ? groups.get(block.call_id) : undefined;
    if (block.kind === "tool" && agents) {
      merged.add(agents.id);
      shown.push({ kind: "delegation", id: block.id, tool: block, agents });
    } else if (!(block.kind === "agents" && merged.has(block.id))) {
      shown.push(block);
    }
  }
  flush();
  // An agents block that arrived before its tool call was seen stays on its own.
  return shown.filter((entry) => !(entry.kind === "agents" && merged.has(entry.id)));
}

const AGENT_STATUS = new Set([
  "completed",
  "running",
  "failed",
  "cancelled",
  "interrupted",
  "awaiting_approval",
  "pending",
]);

function agentStatus(status: string): string {
  return AGENT_STATUS.has(status) ? t(`agents.status.${status}` as MessageKey) : status;
}

function Agents({ block, parent, cwd }: { block: AgentsBlock; parent?: ToolBlock; cwd?: string | null }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <section className="agents" aria-label={t("agents.title")}>
      {parent && (
        <header>
          <span className="plate-head">
            <b>{verb(parent.name)}</b>
            <span className="plate-subject mono">{target(parent, cwd)}</span>
          </span>
          <Meta block={parent} />
        </header>
      )}
      {block.agents.map((agent, index) => (
        <div key={agent.agent_id} className="agent" style={{ "--agent": `var(--agent-${(index % 5) + 1})` } as never}>
          <button
            className="agent-head"
            onClick={() => setOpen(open === agent.agent_id ? null : agent.agent_id)}
            aria-expanded={agent.answer ? open === agent.agent_id : undefined}
            disabled={!agent.answer}
          >
            <span className="agent-dot" data-status={agent.status} aria-hidden />
            <b>{agent.label}</b>
            <span className="mono agent-state">
              {agentStatus(agent.status)}
              {agent.current_tool ? ` · ${agent.current_tool}` : ""}
              {agent.tool_uses === 1
                ? ` · ${t("agents.tool")}`
                : agent.tool_uses
                  ? ` · ${t("agents.tools", { count: agent.tool_uses })}`
                  : ""}
            </span>
          </button>
          {open === agent.agent_id && agent.answer && <Markdown source={agent.answer} />}
        </div>
      ))}
      {block.result && <Listing text={block.result} />}
    </section>
  );
}

function User({ block, actions }: { block: UserBlock; actions?: ReactNode }) {
  return (
    <div
      className="user"
      data-steer={block.steer || undefined}
      data-command={/^[/!]/.test(block.text.trim()) || undefined}
    >
      {actions}
      <p>{block.text}</p>
      {(block.steer || block.images > 0) && (
        <span className="user-meta">
          {block.steer ? t("block.steer") : ""}
          {block.steer && block.images ? " · " : ""}
          {block.images ? t("block.images", { count: block.images }) : ""}
        </span>
      )}
    </div>
  );
}

function Reasoning({ block }: { block: ProseBlock }) {
  const detail = useContext(DetailContext);
  const [open, setOpen] = useState(detail === "thinking" || detail === "verbose");
  return (
    <section className="reasoning" data-live={block.phase === "live" || undefined}>
      <button onClick={() => setOpen(!open)} aria-expanded={open}>
        <ChevronRight className="chev" size={13} strokeWidth={2} data-open={open} />
        {t("block.reasoning")}
      </button>
      {open && <Markdown source={block.text} />}
    </section>
  );
}

export function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      className="copy-btn icon-btn"
      aria-label={t(done ? "block.copied" : "block.copy")}
      title={t(done ? "block.copied" : "block.copy")}
      onClick={() =>
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          window.setTimeout(() => setDone(false), 1400);
        })
      }
    >
      {done ? <Check size={13} strokeWidth={2} /> : <Copy size={13} strokeWidth={1.75} />}
    </button>
  );
}

const VERDICTS: [RegExp, "allow" | "session" | "always" | "deny"][] = [
  [/^Allowed once/, "allow"],
  [/^Allowed for this session/, "session"],
  [/^Always allowed/, "always"],
  [/^Denied/, "deny"],
];

function Notice({ block }: { block: NoticeBlock }) {
  const verdict = VERDICTS.find(([pattern]) => pattern.test(block.text))?.[1];
  if (verdict) {
    // A decision stays where it was made, under its seal.
    return (
      <p className="decision" data-verdict={verdict}>
        <Seal size={16} variant={verdict} />
        <span>{block.text}</span>
      </p>
    );
  }
  return (
    <p className="notice" data-level={block.level}>
      {block.text}
    </p>
  );
}

function MarkdownOutput({ source }: { source: string }) {
  const [raw, setRaw] = useState(false);
  return (
    <div className="output output-md" data-raw={source}>
      <button className="output-toggle" onClick={() => setRaw(!raw)} aria-pressed={raw}>
        {raw ? t("tool.rendered") : t("tool.raw")}
      </button>
      {raw ? <pre>{source}</pre> : <Markdown source={source} />}
    </div>
  );
}

function Output({ block }: { block: OutputBlock }) {
  const body = block.ansi ?? block.text ?? "";
  if (block.source === "system" && !body.includes("\n")) {
    // A one-line message from the runtime is a remark, not a listing.
    return (
      <p className="notice mono">
        <Ansi source={body} />
      </p>
    );
  }
  if (block.source === "command" && /^\s*#{1,4} \S/.test(body)) {
    // Some commands answer in Markdown (a heading comes first); set it as such.
    return <MarkdownOutput source={body} />;
  }
  return (
    <div className="output" data-source={block.source}>
      <pre>{block.ansi !== undefined ? <Ansi source={block.ansi} /> : block.text}</pre>
      {block.truncated && <span className="output-note">{t("tool.truncated")}</span>}
    </div>
  );
}

function Summary({ block }: { block: SummaryBlock }) {
  const usage = block.usage ?? {};
  const total = (usage.input ?? 0) + (usage.output ?? 0);
  const parts = [
    duration(block.elapsed),
    block.tools === 1 ? t("summary.tool") : block.tools ? t("summary.tools", { count: block.tools }) : "",
    total ? t("summary.tokens", { count: tokens(total) }) : "",
    usage.cost_known ? cost(usage.cost) : "",
  ].filter(Boolean);
  return (
    <p className="account mono num" data-outcome={block.outcome}>
      <span>{t(`summary.${block.outcome}` as MessageKey)}</span>
      {parts.map((part) => (
        <span key={part}>{part}</span>
      ))}
    </p>
  );
}

interface BlockProps {
  block: Block;
  cwd?: string | null;
  /** An approval for this tool is open: it is waiting, not running. */
  waiting?: boolean;
  /** A plan that a later block supersedes. */
  compact?: boolean;
  /** What the reader can do with this message, shown on hover. */
  actions?: ReactNode;
}

export const BlockView = memo(function BlockView({ block, cwd, waiting, compact, actions }: BlockProps) {
  switch (block.kind) {
    case "user":
      return <User block={block} actions={actions} />;
    case "assistant":
      return (
        <div className="assistant" data-live={block.phase === "live" || undefined}>
          <Markdown source={block.text} live={block.phase === "live"} />
          {block.phase === "complete" && (
            <div className="message-actions">
              <CopyButton text={block.text} />
              {actions}
            </div>
          )}
        </div>
      );
    case "reasoning":
      return <Reasoning block={block} />;
    case "tool":
      return <Tool block={block} cwd={cwd} waiting={waiting} compact={compact} />;
    case "agents":
      return <Agents block={block} />;
    case "notice":
      return <Notice block={block} />;
    case "output":
      return <Output block={block} />;
    case "summary":
      return <Summary block={block} />;
    default:
      return null;
  }
});
