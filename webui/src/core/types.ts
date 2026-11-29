// Shapes of what the gateway sends. They mirror koder_agent/web/{history,supervisor}.py.

export type ToolStatus =
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted"
  | "rejected"
  | "awaiting_approval"
  | "unknown";

export interface UserBlock {
  id: string;
  kind: "user";
  text: string;
  images: number;
  steer: boolean;
}

export interface ProseBlock {
  id: string;
  kind: "assistant" | "reasoning";
  text: string;
  phase: "live" | "complete";
}

export interface ToolBlock {
  id: string;
  kind: "tool";
  name: string;
  inputs: Record<string, unknown> | null;
  output: string;
  truncated: boolean;
  status: ToolStatus;
  call_id: string | null;
  started?: number;
  duration?: number;
}

export interface AgentRow {
  agent_id: string;
  label: string;
  status: string;
  current_tool: string | null;
  tool_uses: number;
  detail: string | null;
  order: number | null;
  answer: string | null;
}

export interface AgentsBlock {
  id: string;
  kind: "agents";
  agents: AgentRow[];
  result: string | null;
  call_id: string | null;
}

export interface NoticeBlock {
  id: string;
  kind: "notice";
  text: string;
  level: "info" | "success" | "warning" | "error";
}

export interface OutputBlock {
  id: string;
  kind: "output";
  source: "command" | "shell" | "system";
  text?: string;
  ansi?: string;
  truncated: boolean;
}

export interface TurnUsage {
  requests?: number;
  input?: number;
  output?: number;
  cache_read?: number;
  cost?: number;
  cost_known?: boolean;
}

export interface SummaryBlock {
  id: string;
  kind: "summary";
  outcome: "complete" | "failed" | "cancelled";
  elapsed: number;
  tools: number;
  usage: TurnUsage;
}

export type Block =
  | UserBlock
  | ProseBlock
  | ToolBlock
  | AgentsBlock
  | NoticeBlock
  | OutputBlock
  | SummaryBlock;

export interface Choice {
  label: string;
  value: string;
  key: string;
  verdict: string;
}

export interface Preview {
  kind: "" | "command" | "diff" | "text";
  text: string;
  path: string;
  old: string;
  new: string;
  patch: string;
}

export interface RequestPrompt {
  type: "text" | "options" | "approval";
  label: string;
  default?: string;
  question?: string;
  default_index?: number;
  choices?: Choice[];
  tool_name?: string;
  action?: string;
  target?: string;
  reason?: string;
  rule?: string | null;
  preview?: Preview;
  details?: string;
  foreground_agent?: boolean;
}

export interface InputRequest {
  id: string;
  kind: string;
  secret: boolean;
  context: string;
  requester: string;
  prompt: RequestPrompt;
}

export interface QueueEntry {
  id: string;
  text: string;
  held: boolean;
}

export interface Todo {
  id: string;
  content: string;
  status: "pending" | "in_progress" | "completed" | string;
  priority: string;
}

export interface Status {
  session_id?: string;
  cwd?: string;
  title?: string | null;
  model?: string;
  model_name?: string;
  effort?: string;
  permission_mode?: string | null;
  plan_mode?: boolean;
  branch?: string | null;
  context?: {
    window: number;
    used_percentage: number;
    input: number;
    output: number;
    cache_read: number;
    cache_write: number;
    cache_hit_rate: number | null;
  };
  cost?: { total: number; unavailable: boolean; completeness: string };
  pr?: { number: number; url: string; state: string } | null;
  todos?: Todo[];
  goal?: {
    objective: string;
    status: string;
    token_budget: number | null;
    tokens_used: number;
  } | null;
}

export interface Activity {
  word: string;
  elapsed: string;
  detail: string[];
  paused?: boolean;
  retry?: { attempt: number; max: number } | null;
}

export type CompletionKind =
  | "command"
  | "skill"
  | "mcp_prompt"
  | "agent"
  | "mcp_resource"
  | "file"
  | "dir"
  | "session"
  | "shell_history"
  | "shell_path";

export interface Command {
  name: string;
  description: string;
  kind?: CompletionKind;
}

export type Mode =
  | "stored"
  | "starting"
  | "idle"
  | "running"
  | "awaiting_input"
  | "cancelling"
  | "closed";

export interface Snapshot {
  blocks: Block[];
  omitted: number;
  requests: InputRequest[];
  queue: QueueEntry[];
  status: Status;
  commands: Command[];
  agents: Command[];
  mode: Mode;
  activity: Activity | null;
  ready: { modes?: string[]; mcp_issues?: string[]; version?: string } | null;
  suggestion: string;
  exit: { code: number; error: string } | null;
}

export type SessionState =
  | "stored"
  | "draft"
  | "starting"
  | "idle"
  | "running"
  | "needs_input"
  | "stopped";

export interface SessionItem {
  id: string;
  title: string | null;
  cwd: string | null;
  agent?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  messages: number;
  live: boolean;
  state: SessionState;
  activity?: string | null;
  /** Another process (a terminal, another gateway) is driving this session. */
  held?: Holder | null;
}

export interface Holder {
  kind: "terminal" | "web" | "headless" | string;
  pid: number;
}

export interface Completion {
  text: string;
  start: number;
  display: string;
  meta: string;
  kind?: CompletionKind;
}

export interface Bootstrap {
  version: string;
  cwd: string;
  home: string;
  platform: string;
}
