// Enhanced Agents side-panel: live streaming subagent transcripts with inline
// follow-up, live background tasks with streaming output & interactive stop,
// and the shared Team Task Board (aligned with DSH ui-agent-team).

import {
  ChevronRight,
  Send,
  Square,
  Users,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { errorText, http } from "../../core/http";
import type { AgentRow, Block, ToolBlock } from "../../core/types";
import { defineMessages, t, useLang, type MessageKey } from "../../i18n";
import { Markdown } from "../../ui/Markdown";
import { Segmented, toast } from "../../ui/form";
import { BlockView, CopyButton } from "../blocks";

const m = defineMessages(
  {
    tabAgents: "Subagents",
    tabTasks: "Tasks",
    tabTeam: "Team",
    tabLabel: "Agents workspace view",
    agentTools: "{count} tools",
    agentNone: "No sub-agents in this session yet.",
    loadingTranscript: "Loading transcript…",
    noTranscript: "No transcript entries recorded yet.",
    followupPlaceholder: "Ask this subagent a follow-up…",
    followupSend: "Send follow-up",
    followupSentAgent: "Sent follow-up directly to {name}.",
    followupSentParent: "Routed follow-up for {name} to this session.",
    tasksNone: "No background tasks running or recorded.",
    tasksCheck: "Check /tasks",
    stop: "Stop",
    stopping: "Stopping…",
    stopped: "Stopped task {id}.",
    liveStream: "Live output",
    noOutput: "No output yet.",
    exitCode: "exit {code}",
    teamNone: "No active agent teams found. Teams appear here when created in a session.",
    members: "Members",
    tasksBoard: "Shared task board",
    noTeamTasks: "No shared tasks on this team board yet.",
    laneInProgress: "In progress",
    lanePending: "Pending",
    laneCompleted: "Completed",
    laneOther: "Failed / Cancelled",
    blockedBy: "Blocked by",
    owner: "Owner",
    inspectMember: "Inspect {name}'s transcript",
    closeTranscript: "Close",
    memberTranscript: "{name} · Transcript",
  },
  {
    tabAgents: "子代理",
    tabTasks: "后台任务",
    tabTeam: "团队",
    tabLabel: "代理工作区视图",
    agentTools: "{count} 次工具调用",
    agentNone: "此会话尚未运行子代理。",
    loadingTranscript: "加载子转录中…",
    noTranscript: "暂无可展示的转录记录。",
    followupPlaceholder: "向此子代理继续追问…",
    followupSend: "发送追问",
    followupSentAgent: "已直接向 {name} 发送追问。",
    followupSentParent: "已通过当前会话向 {name} 转交追问。",
    tasksNone: "暂无运行中或历史后台任务。",
    tasksCheck: "查看 /tasks",
    stop: "停止",
    stopping: "停止中…",
    stopped: "已停止任务 {id}。",
    liveStream: "实时输出",
    noOutput: "暂无输出。",
    exitCode: "退出码 {code}",
    teamNone: "当前没有活跃的代理团队。会话创建团队后会在此展示成员与共享任务板。",
    members: "团队成员",
    tasksBoard: "共享任务板",
    noTeamTasks: "此团队任务板暂无任务。",
    laneInProgress: "进行中",
    lanePending: "待开始",
    laneCompleted: "已完成",
    laneOther: "失败 / 已取消",
    blockedBy: "阻塞于",
    owner: "负责人",
    inspectMember: "查看 {name} 的转录",
    closeTranscript: "关闭",
    memberTranscript: "{name} · 转录",
  },
);

type SubTab = "subagents" | "tasks" | "team";

interface SubagentRecord {
  id: string;
  profile: string;
  session_id: string;
  description?: string | null;
  state: string;
  summary?: string | null;
  updated_at?: string | null;
  messages?: number;
  output_tail?: string;
}

interface SubagentDetail {
  agent_id: string;
  session_id: string;
  record: SubagentRecord | null;
  blocks: Block[];
  omitted: number;
  output_tail: string;
}

interface BgTask {
  id: string;
  kind: "shell" | "agent";
  title: string;
  profile?: string;
  session_id?: string;
  status: string;
  exit_code: number | null;
  started_at?: string | number | null;
  updated_at?: string | null;
  output: string;
  summary?: string | null;
  can_stop: boolean;
}

interface TeamMember {
  agent_id: string;
  name: string;
  agent_type?: string | null;
  model?: string | null;
  color?: string | null;
  session_id?: string | null;
  is_active: boolean;
  joined_at?: string | null;
}

interface TeamTask {
  id: string;
  subject: string;
  description: string;
  status: string;
  owner?: string | null;
  blocks: string[];
  blocked_by: string[];
  active_form?: string | null;
  updated_at?: string | null;
}

interface TeamBoard {
  id: string;
  name: string;
  description?: string | null;
  lead_agent_id?: string | null;
  lead_session_id?: string | null;
  is_current_session: boolean;
  members: TeamMember[];
  tasks: TeamTask[];
}

interface MergedAgent {
  key: string;
  agentId: string;
  sessionId?: string;
  label: string;
  status: string;
  currentTool?: string | null;
  toolUses: number;
  detail?: string | null;
  answer?: string | null;
  hasTranscript: boolean;
}

const RUNTIME_TOOL_NAMES = new Set([
  "agent_tool",
  "task_delegate",
  "run_shell",
  "shell",
  "bash",
  "shell_output",
  "shell_kill",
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

const SHELL_TOOL_NAMES = new Set(["run_shell", "shell", "bash"]);
const SHELL_ID_RE = /shell_id:\s*([A-Za-z0-9_-]+)/i;
const SHELL_STATUS_RE = /\n?\[status\]:\s*([A-Za-z0-9_-]+)/i;
const SHELL_EXIT_RE = /\n?\[exit_code\]:\s*(-?\d+)/i;
const SINGLE_DELEGATE_RE =
  /^Delegated task '[^']*' (?:completed successfully|is awaiting approval):\n\n/;
const MULTI_DELEGATE_RE = /(?:^|\n)## Task (\d+):[^\n]*\n\n/;

function safeJsonObject(raw?: string | null): Record<string, unknown> | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(trimmed);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

function parseDelegatedAnswers(output: string, count: number): Map<number, string> {
  const answers = new Map<number, string>();
  if (!output) return answers;
  if (count === 1) {
    const match = SINGLE_DELEGATE_RE.exec(output);
    if (match) answers.set(0, output.slice(match[0].length).trim());
    return answers;
  }
  const parts = output.split(MULTI_DELEGATE_RE);
  for (let index = 1; index < parts.length - 1; index += 2) {
    const num = Number(parts[index]);
    if (Number.isInteger(num) && num >= 1) {
      answers.set(num - 1, parts[index + 1].trim());
    }
  }
  return answers;
}

function formatAgentLabel(agentType: string, description: string, fallback: string): string {
  const cleanType = agentType.trim();
  const cleanDesc = description.trim();
  if (cleanType && cleanDesc && !cleanDesc.startsWith(`${cleanType} ·`)) {
    return `${cleanType} · ${cleanDesc}`;
  }
  return cleanDesc || cleanType || fallback;
}

function stripShellMeta(output: string): { text: string; status?: string; exitCode?: number } {
  let status: string | undefined;
  let exitCode: number | undefined;
  let text = output;
  const statusMatch = SHELL_STATUS_RE.exec(text);
  if (statusMatch) {
    status = statusMatch[1].toLowerCase();
    text = text.replace(SHELL_STATUS_RE, "");
  }
  const exitMatch = SHELL_EXIT_RE.exec(text);
  if (exitMatch) {
    exitCode = Number(exitMatch[1]);
    text = text.replace(SHELL_EXIT_RE, "");
  }
  text = text.trim();
  if (text === "(no new output)" || text === "(no remaining output)") {
    text = "";
  }
  return { text, status, exitCode };
}

function extractHistoricalShells(blocks: Block[]): BgTask[] {
  const shells = new Map<string, BgTask>();
  const order: string[] = [];

  for (const block of blocks) {
    if (block.kind !== "tool") continue;
    const tool = block as ToolBlock;
    if (SHELL_TOOL_NAMES.has(tool.name) && tool.inputs?.run_in_background) {
      const idMatch = tool.output ? SHELL_ID_RE.exec(tool.output) : null;
      const shellId = idMatch?.[1] || tool.call_id || tool.id;
      const command = typeof tool.inputs.command === "string" ? tool.inputs.command : tool.name;
      if (!shells.has(shellId)) order.push(shellId);
      shells.set(shellId, {
        id: shellId,
        kind: "shell",
        title: command,
        status: tool.status === "failed" ? "failed" : tool.status === "running" ? "running" : "completed",
        exit_code: null,
        output: "",
        can_stop: false,
      });
    } else if (tool.name === "shell_output" && typeof tool.inputs?.shell_id === "string") {
      const shell = shells.get(tool.inputs.shell_id);
      if (!shell || !tool.output) continue;
      const parsed = stripShellMeta(tool.output);
      if (parsed.status) shell.status = parsed.status;
      if (parsed.exitCode !== undefined) shell.exit_code = parsed.exitCode;
      if (parsed.text) {
        shell.output = shell.output ? `${shell.output}\n${parsed.text}` : parsed.text;
      }
    } else if (tool.name === "shell_kill" && typeof tool.inputs?.shell_id === "string") {
      const shell = shells.get(tool.inputs.shell_id);
      if (!shell) continue;
      shell.status = "terminated";
      if (tool.output) {
        const cleaned = tool.output.replace(/^Shell\s+\S+\s+terminated\.\n?/i, "");
        const parsed = stripShellMeta(cleaned);
        if (parsed.exitCode !== undefined) shell.exit_code = parsed.exitCode;
        if (parsed.text) {
          shell.output = shell.output ? `${shell.output}\n${parsed.text}` : parsed.text;
        }
      }
    }
  }

  return order
    .reverse()
    .map((shellId) => shells.get(shellId))
    .filter((item): item is BgTask => Boolean(item));
}

const KNOWN_STATUSES = new Set([
  "completed",
  "running",
  "failed",
  "cancelled",
  "interrupted",
  "awaiting_approval",
  "pending",
]);

function statusText(status: string): string {
  const normalized = status === "in_progress" ? "running" : status;
  return KNOWN_STATUSES.has(normalized) ? t(`agents.status.${normalized}` as MessageKey) : status;
}

function normalizeDotStatus(status: string): string {
  if (status === "in_progress") return "running";
  if (status === "terminated") return "cancelled";
  return status;
}

function SubagentDrawer({
  sessionId,
  agentId,
  label,
  status,
  fallbackBody,
  cwd,
  onClose,
}: {
  sessionId: string;
  agentId: string;
  label: string;
  status: string;
  fallbackBody?: string | null;
  cwd: string | null;
  onClose?: () => void;
}) {
  useLang();
  const [detail, setDetail] = useState<SubagentDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);

  const fetchDetail = useCallback(async () => {
    try {
      const res = await http.get<SubagentDetail>(
        `/api/sessions/${encodeURIComponent(sessionId)}/subagents/${encodeURIComponent(agentId)}`,
      );
      setDetail(res);
    } catch {
      /* keep fallback body visible */
    } finally {
      setLoading(false);
    }
  }, [sessionId, agentId]);

  const active = ["running", "in_progress", "pending"].includes(status);

  useEffect(() => {
    setLoading(true);
    void fetchDetail();
    if (!active) return;
    const timer = window.setInterval(() => void fetchDetail(), 2000);
    return () => window.clearInterval(timer);
  }, [fetchDetail, active]);

  const sendFollowup = async () => {
    const clean = prompt.trim();
    if (!clean || sending) return;
    setSending(true);
    try {
      const res = await http.post<{ ok: boolean; routed?: string }>(
        `/api/sessions/${encodeURIComponent(sessionId)}/subagents/${encodeURIComponent(agentId)}/followup`,
        { prompt: clean, label },
      );
      setPrompt("");
      toast(
        m(res.routed === "agent" ? "followupSentAgent" : "followupSentParent", { name: label }),
      );
      void fetchDetail();
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setSending(false);
    }
  };

  const childBlocks = detail?.blocks ?? [];
  const rawTail = detail?.output_tail || fallbackBody || "";

  return (
    <div className="agent-transcript">
      <div className="agent-transcript-meta mono">
        <span>{detail?.session_id || agentId}</span>
        <span className="agent-transcript-actions">
          {rawTail && <CopyButton text={rawTail} />}
          {onClose && (
            <button type="button" className="btn btn-quiet agent-close-btn" onClick={onClose}>
              {m("closeTranscript")}
            </button>
          )}
        </span>
      </div>
      <div className="subagent-stream">
        {loading && !detail ? (
          <p className="quiet">{m("loadingTranscript")}</p>
        ) : childBlocks.length > 0 ? (
          <div className="subagent-blocks">
            {childBlocks.map((block) => (
              <BlockView key={block.id} block={block} cwd={cwd} />
            ))}
          </div>
        ) : rawTail ? (
          <div className="subagent-fallback">
            <Markdown source={rawTail} />
          </div>
        ) : (
          <p className="quiet">{m("noTranscript")}</p>
        )}
      </div>
      <form
        className="subagent-followup"
        onSubmit={(event) => {
          event.preventDefault();
          void sendFollowup();
        }}
      >
        <input
          type="text"
          value={prompt}
          disabled={sending}
          placeholder={m("followupPlaceholder")}
          aria-label={m("followupPlaceholder")}
          onChange={(event) => setPrompt(event.target.value)}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={sending || !prompt.trim()}
          aria-label={m("followupSend")}
        >
          <Send size={12} strokeWidth={2} />
        </button>
      </form>
    </div>
  );
}

interface Props {
  id: string;
  blocks: Block[];
  cwd: string | null;
  idle?: boolean;
  revision?: number;
  onCommand?: (command: string) => void;
}

export function AgentsPanel({ id, blocks, cwd, idle = true, revision = 0, onCommand }: Props) {
  useLang();
  const [subTab, setSubTab] = useState<SubTab>("subagents");
  const [expandedAgent, setExpandedAgent] = useState<string | null>(null);
  const [expandedTask, setExpandedTask] = useState<string | null>(null);
  const [stopping, setStopping] = useState<string | null>(null);

  const [apiSubagents, setApiSubagents] = useState<SubagentRecord[]>([]);
  const [liveTasks, setLiveTasks] = useState<BgTask[]>([]);
  const [teams, setTeams] = useState<TeamBoard[]>([]);
  const [selectedTeamId, setSelectedTeamId] = useState<string | null>(null);
  const [inspectMember, setInspectMember] = useState<TeamMember | null>(null);
  const taskPreRef = useRef<HTMLPreElement>(null);
  const loadSeqRef = useRef(0);

  useEffect(() => {
    setApiSubagents([]);
    setLiveTasks([]);
    setTeams([]);
    setSelectedTeamId(null);
    setInspectMember(null);
    setExpandedAgent(null);
    setExpandedTask(null);
  }, [id]);

  const loadAll = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    const base = `/api/sessions/${encodeURIComponent(id)}`;
    const [subRes, taskRes, teamRes] = await Promise.allSettled([
      http.get<{ subagents: SubagentRecord[] }>(`${base}/subagents`),
      http.get<{ live: boolean; tasks: BgTask[] }>(`${base}/tasks`),
      http.get<{ teams: TeamBoard[] }>(`${base}/team`),
    ]);
    if (seq !== loadSeqRef.current) return;
    if (subRes.status === "fulfilled") setApiSubagents(subRes.value.subagents ?? []);
    if (taskRes.status === "fulfilled") setLiveTasks(taskRes.value.tasks ?? []);
    if (teamRes.status === "fulfilled") setTeams(teamRes.value.teams ?? []);
  }, [id]);

  const runtimeSignal = useMemo(() => {
    let signal = `${blocks.length}`;
    for (const block of blocks) {
      if (block.kind === "agents") {
        signal += `|a:${block.id}:${block.agents.map((a) => `${a.agent_id}:${a.status}:${a.tool_uses}`).join(",")}`;
      } else if (block.kind === "tool" && RUNTIME_TOOL_NAMES.has(block.name)) {
        signal += `|t:${block.id}:${block.status}:${block.output?.length ?? 0}`;
      }
    }
    return signal;
  }, [blocks]);

  useEffect(() => {
    void loadAll();
  }, [loadAll, runtimeSignal, idle, revision]);

  const hasLiveWork = useMemo(() => {
    if (liveTasks.some((task) => task.status === "running" || task.status === "in_progress")) return true;
    if (teams.some((team) => team.members.some((member) => member.is_active))) return true;
    if (apiSubagents.some((sub) => sub.state === "in_progress" || sub.state === "running")) return true;
    return false;
  }, [liveTasks, teams, apiSubagents]);

  const shouldPoll = !idle || hasLiveWork;
  useEffect(() => {
    if (!shouldPoll) return;
    const timer = window.setInterval(() => void loadAll(), 2000);
    return () => window.clearInterval(timer);
  }, [shouldPoll, loadAll]);

  // Auto-scroll expanded task output when live updates arrive.
  useEffect(() => {
    if (taskPreRef.current) {
      taskPreRef.current.scrollTop = taskPreRef.current.scrollHeight;
    }
  }, [liveTasks, expandedTask]);

  // Merge live inline subagents, persisted subagent records, and historical tool calls.
  const mergedAgents = useMemo(() => {
    const out: MergedAgent[] = [];
    const seen = new Set<string>();
    const coveredCallIds = new Set<string>();
    const apiById = new Map<string, SubagentRecord>();
    for (const rec of apiSubagents) {
      apiById.set(rec.id, rec);
      apiById.set(rec.session_id, rec);
    }

    for (let index = blocks.length - 1; index >= 0; index -= 1) {
      const block = blocks[index];
      if (block.kind === "agents") {
        if (block.call_id) coveredCallIds.add(block.call_id);
        for (const agent of block.agents as AgentRow[]) {
          if (seen.has(agent.agent_id)) continue;
          seen.add(agent.agent_id);
          const rec = apiById.get(agent.agent_id);
          if (rec) {
            seen.add(rec.id);
            seen.add(rec.session_id);
          }
          const hasTranscript = Boolean(
            rec || agent.agent_id.startsWith("agent-") || agent.agent_id.startsWith("subagent-"),
          );
          out.push({
            key: `${block.id}:${agent.agent_id}`,
            agentId: rec?.id || agent.agent_id,
            sessionId: rec?.session_id || (agent.agent_id.startsWith("subagent-") ? agent.agent_id : undefined),
            label: agent.label,
            status: agent.status,
            currentTool: agent.current_tool,
            toolUses: agent.tool_uses,
            detail: agent.detail,
            answer: agent.answer || block.result || rec?.output_tail,
            hasTranscript,
          });
        }
      }
    }

    for (let index = blocks.length - 1; index >= 0; index -= 1) {
      const block = blocks[index];
      if (block.kind !== "tool") continue;
      if (block.call_id && coveredCallIds.has(block.call_id)) continue;

      if (block.name === "agent_tool") {
        const parsed = safeJsonObject(block.output);
        const agentId = typeof parsed?.agent_id === "string" ? parsed.agent_id : "";
        const sessionId = typeof parsed?.session_id === "string" ? parsed.session_id : "";
        const lookupKey = agentId || sessionId;
        if (lookupKey && seen.has(lookupKey)) continue;

        const rec = lookupKey ? apiById.get(lookupKey) : undefined;
        if (rec) {
          seen.add(rec.id);
          seen.add(rec.session_id);
        }
        if (agentId) seen.add(agentId);
        if (sessionId) seen.add(sessionId);

        const inputDesc = typeof block.inputs?.description === "string" ? block.inputs.description : "";
        const parsedDesc = typeof parsed?.description === "string" ? parsed.description : "";
        const agentType =
          (typeof parsed?.agent_type === "string" ? parsed.agent_type : "") ||
          (typeof block.inputs?.subagent_type === "string" ? block.inputs.subagent_type : "") ||
          rec?.profile ||
          "";
        const label = formatAgentLabel(
          agentType,
          inputDesc || parsedDesc || (rec?.description && rec.description !== rec.id ? rec.description : ""),
          lookupKey || "agent",
        );
        const rawStatus =
          rec?.state ||
          (parsed?.status === "error"
            ? "failed"
            : parsed?.status === "awaiting_approval"
              ? "awaiting_approval"
              : parsed?.status === "async_launched" || parsed?.status === "async_resumed"
                ? "completed"
                : block.status);
        const answer =
          (typeof parsed?.result === "string" && parsed.result) ||
          (typeof parsed?.error === "string" && parsed.error) ||
          rec?.output_tail ||
          block.output ||
          null;

        out.push({
          key: `tool:${block.id}`,
          agentId: rec?.id || agentId || sessionId || block.call_id || block.id,
          sessionId: rec?.session_id || sessionId || undefined,
          label,
          status: rawStatus,
          toolUses: 0,
          detail: rec?.summary,
          answer,
          hasTranscript: Boolean(rec || agentId || sessionId),
        });
      } else if (block.name === "task_delegate") {
        const rawTasks = block.inputs?.tasks;
        const taskList = Array.isArray(rawTasks)
          ? rawTasks
          : rawTasks && typeof rawTasks === "object"
            ? [rawTasks]
            : [];
        const answers = parseDelegatedAnswers(block.output || "", taskList.length || 1);
        if (taskList.length === 0) {
          out.push({
            key: `delegate:${block.id}`,
            agentId: block.call_id || block.id,
            label: "task_delegate",
            status: block.status,
            toolUses: 0,
            answer: block.output || null,
            hasTranscript: false,
          });
        } else {
          for (let taskIndex = taskList.length - 1; taskIndex >= 0; taskIndex -= 1) {
            const entry = taskList[taskIndex] as Record<string, unknown>;
            const desc = typeof entry?.description === "string" ? entry.description : `Task ${taskIndex + 1}`;
            const agentType = typeof entry?.agent_type === "string" ? entry.agent_type : "";
            out.push({
              key: `delegate:${block.id}:${taskIndex}`,
              agentId: `${block.call_id || block.id}:${taskIndex}`,
              label: formatAgentLabel(agentType, desc, `Task ${taskIndex + 1}`),
              status: block.status,
              toolUses: 0,
              answer: answers.get(taskIndex) || (taskList.length === 1 ? block.output : null),
              hasTranscript: false,
            });
          }
        }
      }
    }

    for (const rec of apiSubagents) {
      if (seen.has(rec.id) || seen.has(rec.session_id)) continue;
      seen.add(rec.id);
      seen.add(rec.session_id);
      out.push({
        key: `rec:${rec.id}`,
        agentId: rec.id,
        sessionId: rec.session_id,
        label: rec.description || rec.profile || rec.id,
        status: rec.state,
        toolUses: 0,
        detail: rec.summary,
        answer: rec.output_tail,
        hasTranscript: true,
      });
    }

    return out;
  }, [blocks, apiSubagents]);

  // Merge live worker tasks with historical background shells reconstructed from transcript blocks.
  const mergedTasks = useMemo(() => {
    const out: BgTask[] = [...liveTasks];
    const seenIds = new Set(liveTasks.map((task) => task.id));
    for (const shell of extractHistoricalShells(blocks)) {
      if (seenIds.has(shell.id)) continue;
      seenIds.add(shell.id);
      out.push(shell);
    }
    return out;
  }, [liveTasks, blocks]);

  const handleStopTask = async (task: BgTask) => {
    if (stopping) return;
    setStopping(task.id);
    try {
      await http.post(
        `/api/sessions/${encodeURIComponent(id)}/tasks/${encodeURIComponent(task.id)}/stop`,
        { kind: task.kind },
      );
      toast(m("stopped", { id: task.id }));
      await loadAll();
    } catch (error) {
      toast(errorText(error), "error");
    } finally {
      setStopping(null);
    }
  };

  const activeTeam = useMemo(
    () => teams.find((team) => team.id === selectedTeamId) ?? teams[0] ?? null,
    [teams, selectedTeamId],
  );

  const taskLanes = useMemo(() => {
    if (!activeTeam) return [];
    const lanes = [
      { key: "in_progress", label: m("laneInProgress"), items: [] as TeamTask[] },
      { key: "pending", label: m("lanePending"), items: [] as TeamTask[] },
      { key: "completed", label: m("laneCompleted"), items: [] as TeamTask[] },
      { key: "other", label: m("laneOther"), items: [] as TeamTask[] },
    ];
    for (const task of activeTeam.tasks) {
      if (task.status === "in_progress") lanes[0].items.push(task);
      else if (task.status === "pending") lanes[1].items.push(task);
      else if (task.status === "completed") lanes[2].items.push(task);
      else lanes[3].items.push(task);
    }
    return lanes.filter((lane) => lane.items.length > 0);
  }, [activeTeam]);

  const tasksTotal = mergedTasks.length;
  const teamCount = teams.length ? activeTeam?.tasks.length || teams.length : 0;

  return (
    <div className="agents-panel">
      <div className="agents-panel-bar">
        <Segmented
          label={m("tabLabel")}
          value={subTab}
          options={[
            {
              value: "subagents",
              label: `${m("tabAgents")} (${mergedAgents.length})`,
            },
            {
              value: "tasks",
              label: `${m("tabTasks")} (${tasksTotal})`,
            },
            {
              value: "team",
              label: `${m("tabTeam")} (${teamCount})`,
            },
          ]}
          onChange={setSubTab}
        />
      </div>

      {subTab === "subagents" && (
        <section className="agents-section">
          {mergedAgents.length === 0 ? (
            <p className="quiet">{m("agentNone")}</p>
          ) : (
            <ul className="agent-list agent-tree">
              {mergedAgents.map((agent, index) => {
                const isOpen = expandedAgent === agent.key;
                const dotStatus = normalizeDotStatus(agent.status);
                return (
                  <li
                    key={agent.key}
                    className="agent-node"
                    style={{ "--agent": `var(--agent-${(index % 5) + 1})` } as never}
                  >
                    <button
                      type="button"
                      className="agent-row-btn"
                      aria-expanded={isOpen}
                      onClick={() => setExpandedAgent(isOpen ? null : agent.key)}
                    >
                      <ChevronRight
                        size={12}
                        strokeWidth={2}
                        className="agent-chev"
                        data-open={isOpen || undefined}
                      />
                      <span className="agent-dot" data-status={dotStatus} aria-hidden />
                      <span className="agent-name">{agent.label}</span>
                      <span className="mono agent-state">
                        {statusText(agent.status)}
                        {agent.currentTool ? ` · ${agent.currentTool}` : ""}
                        {agent.toolUses > 0 ? ` · ${m("agentTools", { count: agent.toolUses })}` : ""}
                      </span>
                    </button>
                    {agent.detail && !isOpen && <p className="quiet agent-detail">{agent.detail}</p>}
                    {isOpen &&
                      (agent.hasTranscript ? (
                        <SubagentDrawer
                          sessionId={id}
                          agentId={agent.sessionId || agent.agentId}
                          label={agent.label}
                          status={agent.status}
                          fallbackBody={agent.answer}
                          cwd={cwd}
                        />
                      ) : (
                        <div className="agent-transcript">
                          <div className="agent-transcript-meta mono">
                            <span>{agent.label}</span>
                            {agent.answer && <CopyButton text={agent.answer} />}
                          </div>
                          <div className="subagent-stream">
                            {agent.answer ? (
                              <div className="subagent-fallback">
                                <Markdown source={agent.answer} />
                              </div>
                            ) : (
                              <p className="quiet">{m("noTranscript")}</p>
                            )}
                          </div>
                        </div>
                      ))}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}

      {subTab === "tasks" && (
        <section className="agents-section">
          {onCommand && (
            <div className="tasks-head-actions">
              <button type="button" className="btn btn-quiet agent-check-btn" onClick={() => onCommand("/tasks")}>
                {m("tasksCheck")}
              </button>
            </div>
          )}
          {mergedTasks.length === 0 ? (
            <p className="quiet">{m("tasksNone")}</p>
          ) : (
            <ul className="agent-list agent-tree">
              {mergedTasks.map((task) => {
                const isOpen = expandedTask === task.id;
                const dotStatus = normalizeDotStatus(task.status);
                return (
                  <li key={task.id} className="agent-node task-card">
                    <div className="task-row-wrap">
                      <button
                        type="button"
                        className="agent-row-btn"
                        aria-expanded={isOpen}
                        onClick={() => setExpandedTask(isOpen ? null : task.id)}
                      >
                        <ChevronRight
                          size={12}
                          strokeWidth={2}
                          className="agent-chev"
                          data-open={isOpen || undefined}
                        />
                        <span className="agent-dot" data-status={dotStatus} aria-hidden />
                        <span className="task-kind mono">{task.kind}</span>
                        <span className="bg-task-sub mono" title={task.title}>
                          {task.title}
                        </span>
                        <span className="mono agent-state">
                          {statusText(task.status)}
                          {task.exit_code !== null && task.exit_code !== 0
                            ? ` · ${m("exitCode", { code: task.exit_code })}`
                            : ""}
                        </span>
                      </button>
                      {task.can_stop && (
                        <button
                          type="button"
                          className="btn task-stop-btn"
                          disabled={stopping === task.id}
                          onClick={() => void handleStopTask(task)}
                        >
                          <Square size={10} strokeWidth={0} fill="currentColor" aria-hidden />
                          {m(stopping === task.id ? "stopping" : "stop")}
                        </button>
                      )}
                    </div>
                    {isOpen && (
                      <div className="agent-transcript">
                        <div className="agent-transcript-meta mono">
                          <span>
                            {task.id} · {m("liveStream")}
                          </span>
                          {task.output && <CopyButton text={task.output} />}
                        </div>
                        {task.output ? (
                          <pre ref={taskPreRef} className="agent-answer task-output-pre">
                            {task.output}
                          </pre>
                        ) : (
                          <p className="quiet">{m("noOutput")}</p>
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}

      {subTab === "team" && (
        <section className="agents-section team-board">
          {teams.length === 0 ? (
            <p className="quiet">{m("teamNone")}</p>
          ) : (
            <>
              {teams.length > 1 && (
                <div className="team-picker">
                  {teams.map((team) => (
                    <button
                      key={team.id}
                      type="button"
                      className="team-pill"
                      data-active={activeTeam?.id === team.id || undefined}
                      onClick={() => {
                        setSelectedTeamId(team.id);
                        setInspectMember(null);
                      }}
                    >
                      <Users size={12} strokeWidth={1.75} aria-hidden />
                      <span>{team.name}</span>
                    </button>
                  ))}
                </div>
              )}

              {activeTeam && (
                <>
                  <div className="team-header">
                    <strong>{activeTeam.name}</strong>
                    {activeTeam.description && <p className="quiet">{activeTeam.description}</p>}
                  </div>

                  <div className="team-block">
                    <h3>
                      {m("members")}
                      <span className="mono num">{activeTeam.members.length}</span>
                    </h3>
                    <div className="team-roster">
                      {activeTeam.members.map((member, index) => (
                        <button
                          key={member.agent_id || member.name}
                          type="button"
                          className="team-member-pill"
                          data-active={member.is_active || undefined}
                          data-selected={inspectMember?.agent_id === member.agent_id || undefined}
                          style={{ "--agent": `var(--agent-${(index % 5) + 1})` } as never}
                          disabled={!member.session_id}
                          title={member.session_id ? m("inspectMember", { name: member.name }) : member.name}
                          onClick={() =>
                            setInspectMember((prev) =>
                              prev?.agent_id === member.agent_id ? null : member,
                            )
                          }
                        >
                          <span
                            className="agent-dot"
                            data-status={member.is_active ? "running" : "completed"}
                            aria-hidden
                          />
                          <span>{member.name}</span>
                          {member.agent_type && <span className="mono team-role">{member.agent_type}</span>}
                        </button>
                      ))}
                    </div>
                  </div>

                  {inspectMember && inspectMember.session_id && (
                    <div className="team-member-drawer">
                      <p className="team-drawer-title">
                        {m("memberTranscript", { name: inspectMember.name })}
                      </p>
                      <SubagentDrawer
                        sessionId={id}
                        agentId={inspectMember.session_id}
                        label={inspectMember.name}
                        status={inspectMember.is_active ? "running" : "completed"}
                        cwd={cwd}
                        onClose={() => setInspectMember(null)}
                      />
                    </div>
                  )}

                  <div className="team-block">
                    <h3>
                      {m("tasksBoard")}
                      <span className="mono num">{activeTeam.tasks.length}</span>
                    </h3>
                    {activeTeam.tasks.length === 0 ? (
                      <p className="quiet">{m("noTeamTasks")}</p>
                    ) : (
                      <div className="team-lanes">
                        {taskLanes.map((lane) => (
                          <div key={lane.key} className="team-lane">
                            <header className="team-lane-head">
                              <span className="agent-dot" data-status={normalizeDotStatus(lane.key)} aria-hidden />
                              <span>{lane.label}</span>
                              <span className="mono num">{lane.items.length}</span>
                            </header>
                            <ul className="team-task-list">
                              {lane.items.map((task) => (
                                <li key={task.id} className="team-task-card" data-status={task.status}>
                                  <div className="team-task-top">
                                    <span className="mono num team-task-id">#{task.id}</span>
                                    <strong className="team-task-subject">{task.subject}</strong>
                                  </div>
                                  {(task.active_form || task.description) && (
                                    <p className="quiet team-task-desc">
                                      {task.status === "in_progress" && task.active_form
                                        ? task.active_form
                                        : task.description}
                                    </p>
                                  )}
                                  {(task.owner || task.blocked_by.length > 0) && (
                                    <div className="team-task-meta mono">
                                      {task.owner && (
                                        <span className="team-meta-chip">
                                          {m("owner")}: {task.owner}
                                        </span>
                                      )}
                                      {task.blocked_by.length > 0 && (
                                        <span className="team-meta-chip" data-tone="warn">
                                          {m("blockedBy")}: {task.blocked_by.map((b) => `#${b}`).join(", ")}
                                        </span>
                                      )}
                                    </div>
                                  )}
                                </li>
                              ))}
                            </ul>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}
