// Agent definitions across built-in, user, project and plugin sources,
// plus default agent and allow/deny settings in `settings.json`.

import { Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { errorText, http, withQuery } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/extensions.css";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Field,
  ListInput,
  Page,
  Row,
  Section,
  Segmented,
  TextArea,
  TextInput,
  Toggle,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Agents",
    lead: "Built-in and custom agent definitions loaded for this project. Default selection and deny rules are stored in settings.json.",
    loading: "Reading agent definitions…",
    retry: "Try again",
    newAgent: "New agent",
    settingsSection: "Session defaults",
    settingsScopeLabel: "Save changes to",
    settingsScopeHint: "Target file: {path}",
    settingsInEffect: "Currently read from {path}.",
    settingsNotRead: "A nearer settings file ({path}) takes precedence for this project, so edits to this scope will not take effect here.",
    settingsDamaged: "{path} is damaged and cannot be read. Repair it under Files before saving changes.",
    defaultLabel: "Default agent",
    defaultNone: "Built-in default",
    defaultUnresolved: "Configured default agent “{name}” cannot be resolved; new sessions will not start until another default is chosen or cleared.",
    clearDefault: "Clear default",
    clearedDefault: "Cleared default agent",
    setDefaultDone: "Set default agent to {name}",
    agentsSection: "Definitions",
    agentsCount: "{count} agents",
    searchPlaceholder: "Filter agents by name, description, model or path",
    searchLabel: "Search agents",
    filterLabel: "Filter by source",
    all: "All",
    sourceProject: "Project",
    sourceUser: "User",
    sourcePlugin: "Plugin",
    sourceBuiltin: "Built-in",
    sourceCli: "CLI",
    emptyAll: "No agent definitions found.",
    emptyFiltered: "No agents match the current filter.",
    defaultBadge: "default",
    deniedBadge: "denied",
    shadowedBadge: "shadowed",
    shadowedNotice: "Shadowed by a {source} agent ({path}).",
    shadowedNoticeNoPath: "Shadowed by a {source} agent.",
    metaModel: "model",
    metaMode: "mode",
    metaEffort: "effort",
    metaMaxTurns: "max turns",
    metaTools: "tools",
    metaToolsCount: "{count} tools",
    metaDisallowed: "{count} disallowed",
    metaBackground: "background",
    metaMemory: "memory",
    metaIsolation: "isolation",
    metaSandbox: "sandbox",
    metaSandboxCustom: "custom",
    metaSandboxOn: "on",
    metaSandboxOff: "off",
    metaSkills: "{count} skills",
    metaHandoffs: "{count} handoffs",
    metaAgentTools: "{count} agent tools",
    metaMcp: "MCP",
    metaHooks: "hooks",
    toggleLabel: "Allow or deny agent {name}",
    allowedDone: "Allowed agent {name}",
    deniedDone: "Denied agent {name}",
    setDefault: "Set as default",
    view: "View",
    edit: "Edit",
    delete: "Delete",
    deleteConfirm: "Delete {scope} agent “{name}”?",
    deleted: "Deleted {name}",
    groupCount: "{count} agents",
    // Create dialog
    createTitle: "New agent",
    scopeLabel: "Scope",
    scopeDirHint: "Saved in {dir}.",
    nameLabel: "Name",
    namePlaceholder: "code-reviewer",
    nameHint: "Up to 64 letters, digits, dots, hyphens or underscores.",
    descriptionLabel: "Description",
    descriptionPlaceholder: "Reviews pull requests for correctness and edge cases",
    modelLabel: "Model (optional)",
    modelPlaceholder: "inherit or model name",
    toolsLabel: "Allowed tools (optional)",
    toolsPlaceholder: "read_file",
    toolsHint: "Leave empty to allow every tool. Press Enter or click + after each tool.",
    promptLabel: "System prompt",
    promptPlaceholder: "You are a careful code reviewer…",
    createAction: "Create agent",
    created: "Created {name}",
    cancel: "Cancel",
    close: "Close",
    // View / Edit dialog
    viewTitle: "Agent",
    editTitle: "Edit agent",
    loadingDetail: "Reading agent definition…",
    readOnlyBuiltin: "Built-in agent (read-only). Showing its system prompt.",
    readOnlyNote: "This {source} agent is read-only.",
    maskedNote: "Frontmatter credentials were masked before leaving the gateway, so this agent is read-only here. Edit the file directly on disk.",
    markdownLabel: "Markdown file (frontmatter and system prompt)",
    markdownHint: "Keep frontmatter `name` unchanged; create a new agent to rename it.",
    copy: "Copy",
    copied: "Copied",
    copyFailed: "Could not copy to clipboard",
    save: "Save",
    saved: "Saved {name}",
  },
  {
    title: "代理",
    lead: "为此项目加载的内置和自定义代理定义。默认代理与禁用规则保存在 settings.json 中。",
    loading: "正在读取代理定义…",
    retry: "重试",
    newAgent: "新建代理",
    settingsSection: "会话默认设置",
    settingsScopeLabel: "保存更改到",
    settingsScopeHint: "目标文件：{path}",
    settingsInEffect: "当前生效文件：{path}。",
    settingsNotRead: "此项目存在更近的配置文件（{path}），写入当前所选作用域不会在此项目中生效。",
    settingsDamaged: "{path} 已损坏且无法读取。请先在“文件”中修复后再保存更改。",
    defaultLabel: "默认代理",
    defaultNone: "内置默认",
    defaultUnresolved: "配置的默认代理“{name}”无法解析；在更换或清除默认代理前，新会话将无法启动。",
    clearDefault: "清除默认",
    clearedDefault: "已清除默认代理",
    setDefaultDone: "已将默认代理设为 {name}",
    agentsSection: "代理定义",
    agentsCount: "{count} 个代理",
    searchPlaceholder: "按名称、说明、模型或路径筛选代理",
    searchLabel: "搜索代理",
    filterLabel: "按来源筛选",
    all: "全部",
    sourceProject: "项目",
    sourceUser: "用户",
    sourcePlugin: "插件",
    sourceBuiltin: "内置",
    sourceCli: "命令行",
    emptyAll: "未找到任何代理定义。",
    emptyFiltered: "没有匹配当前筛选条件的代理。",
    defaultBadge: "默认",
    deniedBadge: "已禁用",
    shadowedBadge: "已被覆盖",
    shadowedNotice: "被{source}来源的代理覆盖（{path}）。",
    shadowedNoticeNoPath: "被{source}来源的代理覆盖。",
    metaModel: "模型",
    metaMode: "权限模式",
    metaEffort: "推理强度",
    metaMaxTurns: "最大轮数",
    metaTools: "工具",
    metaToolsCount: "{count} 个工具",
    metaDisallowed: "禁用 {count} 个工具",
    metaBackground: "后台运行",
    metaMemory: "记忆",
    metaIsolation: "隔离",
    metaSandbox: "沙箱",
    metaSandboxCustom: "自定义",
    metaSandboxOn: "开启",
    metaSandboxOff: "关闭",
    metaSkills: "{count} 个技能",
    metaHandoffs: "{count} 个交接",
    metaAgentTools: "{count} 个代理工具",
    metaMcp: "MCP",
    metaHooks: "钩子",
    toggleLabel: "允许或禁用代理 {name}",
    allowedDone: "已允许代理 {name}",
    deniedDone: "已禁用代理 {name}",
    setDefault: "设为默认",
    view: "查看",
    edit: "编辑",
    delete: "删除",
    deleteConfirm: "删除{scope}代理“{name}”？",
    deleted: "已删除 {name}",
    groupCount: "{count} 个代理",
    createTitle: "新建代理",
    scopeLabel: "作用域",
    scopeDirHint: "保存在 {dir}。",
    nameLabel: "名称",
    namePlaceholder: "code-reviewer",
    nameHint: "最多 64 个字母、数字、点号、连字符或下划线。",
    descriptionLabel: "说明",
    descriptionPlaceholder: "审查变更的正确性与边界情况",
    modelLabel: "模型（可选）",
    modelPlaceholder: "inherit 或模型名",
    toolsLabel: "允许的工具（可选）",
    toolsPlaceholder: "read_file",
    toolsHint: "留空表示允许全部工具。输入每个工具名后按回车或点击 +。",
    promptLabel: "系统提示词",
    promptPlaceholder: "你是一名严谨的代码审查者…",
    createAction: "创建代理",
    created: "已创建 {name}",
    cancel: "取消",
    close: "关闭",
    viewTitle: "代理详情",
    editTitle: "编辑代理",
    loadingDetail: "正在读取代理定义…",
    readOnlyBuiltin: "内置代理（只读），以下为其系统提示词。",
    readOnlyNote: "此{source}代理为只读。",
    maskedNote: "前置元数据中的凭据在离开网关前已被隐藏，因此此处仅可只读查看。请直接在磁盘上编辑该文件。",
    markdownLabel: "Markdown 文件（前置元数据与系统提示词）",
    markdownHint: "请保持前置元数据中的 `name` 不变；如需改名，请新建代理。",
    copy: "复制",
    copied: "已复制",
    copyFailed: "无法复制到剪贴板",
    save: "保存",
    saved: "已保存 {name}",
  },
);

type EditableScope = "user" | "project";
type AgentSource = "project" | "user" | "plugin" | "builtin" | "cli";

interface AgentItem {
  name: string;
  description: string;
  source: string;
  plugin: string | null;
  path: string | null;
  scope: EditableScope | null;
  shadowed: boolean;
  shadowed_by: { source: string; path: string | null } | null;
  denied: boolean;
  default: boolean;
  tools: string[] | null;
  disallowed_tools: string[] | null;
  model: string | null;
  permission_mode: string | null;
  max_turns: number | null;
  background: boolean | null;
  memory: string | null;
  isolation: string | null;
  effort: string | null;
  color: string | null;
  skills: string[] | null;
  handoffs: string[] | null;
  agent_tools: Record<string, unknown> | null;
  sandbox: boolean | "custom" | null;
  mcp_servers: string[] | null;
  hooks: string[] | null;
}

interface AgentSettingsView {
  path: string | null;
  damaged: boolean;
  scope: EditableScope | null;
  scopes: {
    user: { path: string; read: boolean };
    project: { path: string; read: boolean };
  };
}

interface AgentsData {
  agents: AgentItem[];
  default: { name: string; resolves: boolean } | null;
  settings: AgentSettingsView;
  directories: { user: string; project: string };
  errors: { path: string; error: string }[];
}

interface AgentDetail {
  agent: AgentItem;
  text: string;
  format: "prompt" | "markdown";
  masked: boolean;
}

const SOURCE_ORDER: AgentSource[] = ["project", "user", "plugin", "builtin", "cli"];

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const agentKey = (agent: AgentItem) => `${agent.source}:${agent.path ?? ""}:${agent.name}`;

function sourceLabel(source: string): string {
  if (source === "project") return m("sourceProject");
  if (source === "user") return m("sourceUser");
  if (source === "plugin") return m("sourcePlugin");
  if (source === "builtin") return m("sourceBuiltin");
  if (source === "cli") return m("sourceCli");
  return source;
}

/* Create agent dialog ----------------------------------------------------- */

function CreateAgentDialog({
  cwd,
  home,
  directories,
  onCreated,
  onClose,
}: {
  cwd?: string;
  home?: string;
  directories: { user: string; project: string };
  onCreated: (name: string) => void;
  onClose: () => void;
}) {
  useLang();
  const [scope, setScope] = useState<EditableScope>("user");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [model, setModel] = useState("");
  const [tools, setTools] = useState<string[]>([]);
  const [prompt, setPrompt] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const canSubmit = !saving && Boolean(name.trim() && description.trim() && prompt.trim());

  const submit = async () => {
    setError(null);
    setSaving(true);
    try {
      const body: Record<string, unknown> = {
        scope,
        name: name.trim(),
        description: description.trim(),
        prompt,
      };
      if (cwd) body.cwd = cwd;
      if (model.trim()) body.model = model.trim();
      if (tools.length > 0) body.tools = tools;
      await http.post("/api/agents", body);
      onCreated(name.trim());
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={m("createTitle")}
      size="lg"
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" disabled={!canSubmit} busy={saving} onClick={submit}>
            {m("createAction")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field
        label={m("scopeLabel")}
        hint={m("scopeDirHint", { dir: tilde(directories[scope], home) })}
      >
        <Segmented<EditableScope>
          value={scope}
          label={m("scopeLabel")}
          options={[
            { value: "user", label: m("sourceUser") },
            { value: "project", label: m("sourceProject") },
          ]}
          onChange={setScope}
        />
      </Field>
      <div className="field-pair">
        <Field label={m("nameLabel")} hint={m("nameHint")}>
          <TextInput
            value={name}
            mono
            live
            autoFocus
            label={m("nameLabel")}
            placeholder={m("namePlaceholder")}
            onCommit={setName}
          />
        </Field>
        <Field label={m("modelLabel")}>
          <TextInput
            value={model}
            mono
            live
            label={m("modelLabel")}
            placeholder={m("modelPlaceholder")}
            onCommit={setModel}
          />
        </Field>
      </div>
      <Field label={m("descriptionLabel")}>
        <TextInput
          value={description}
          live
          label={m("descriptionLabel")}
          placeholder={m("descriptionPlaceholder")}
          onCommit={setDescription}
        />
      </Field>
      <Field label={m("toolsLabel")} hint={m("toolsHint")}>
        <ListInput
          value={tools}
          label={m("toolsLabel")}
          placeholder={m("toolsPlaceholder")}
          onChange={setTools}
        />
      </Field>
      <Field label={m("promptLabel")}>
        <TextArea
          value={prompt}
          mono
          live
          rows={10}
          label={m("promptLabel")}
          placeholder={m("promptPlaceholder")}
          onCommit={setPrompt}
        />
      </Field>
    </Dialog>
  );
}

/* View / Edit agent dialog ------------------------------------------------ */

function AgentDetailDialog({
  agent,
  cwd,
  home,
  onSaved,
  onDeleted,
  onClose,
}: {
  agent: AgentItem;
  cwd?: string;
  home?: string;
  onSaved: (name: string) => void;
  onDeleted: () => void;
  onClose: () => void;
}) {
  useLang();
  const [detail, setDetail] = useState<AgentDetail | null>(null);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setLoadError(null);
    http
      .get<AgentDetail>(`/api/agents/${encodeURIComponent(agent.name)}`, {
        cwd,
        path: agent.path ?? undefined,
      })
      .then((res) => {
        if (!active) return;
        setDetail(res);
        setDraft(res.text);
        setLoading(false);
      })
      .catch((failure) => {
        if (!active) return;
        setLoadError(errorText(failure));
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [agent.name, agent.path, cwd]);

  const editable = Boolean(
    agent.scope && detail && detail.format === "markdown" && !detail.masked,
  );
  const dirty = detail !== null && draft !== detail.text;

  const save = async () => {
    if (!agent.scope) return;
    setSaveError(null);
    setSaving(true);
    try {
      const body: Record<string, unknown> = { scope: agent.scope, text: draft };
      if (cwd) body.cwd = cwd;
      await http.put(`/api/agents/${encodeURIComponent(agent.name)}`, body);
      onSaved(agent.name);
    } catch (failure) {
      setSaveError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!agent.scope) return;
    if (!confirmAction(m("deleteConfirm", { scope: sourceLabel(agent.scope), name: agent.name }))) {
      return;
    }
    const ok = await attempt(async () => {
      await http.del(
        withQuery(`/api/agents/${encodeURIComponent(agent.name)}`, { scope: agent.scope, cwd }),
      );
    }, m("deleted", { name: agent.name }));
    if (ok) onDeleted();
  };

  const copyText = async () => {
    if (!detail) return;
    try {
      await navigator.clipboard.writeText(detail.text);
      toast(m("copied"));
    } catch {
      toast(m("copyFailed"), "error");
    }
  };

  return (
    <Dialog
      title={editable ? m("editTitle") : m("viewTitle")}
      detail={agent.name}
      size="lg"
      onClose={onClose}
      footer={
        editable ? (
          <>
            <span className="ext-footer-left">
              <Button kind="danger" onClick={remove}>
                {m("delete")}
              </Button>
            </span>
            <Button kind="quiet" onClick={onClose}>
              {m("cancel")}
            </Button>
            <Button kind="decide" disabled={!dirty || saving} busy={saving} onClick={save}>
              {m("save")}
            </Button>
          </>
        ) : (
          <>
            {detail && (
              <Button kind="quiet" onClick={copyText}>
                <Copy size={14} strokeWidth={1.75} aria-hidden />
                {m("copy")}
              </Button>
            )}
            <Button onClick={onClose}>{m("close")}</Button>
          </>
        )
      }
    >
      <div className="ext-badges">
        <Badge>{sourceLabel(agent.source)}</Badge>
        {agent.plugin && <Badge>{agent.plugin}</Badge>}
        {agent.default && <Badge tone="live">{m("defaultBadge")}</Badge>}
        {agent.denied && <Badge tone="warn">{m("deniedBadge")}</Badge>}
        {agent.shadowed && <Badge tone="off">{m("shadowedBadge")}</Badge>}
        {agent.path && <code className="row-code">{tilde(agent.path, home)}</code>}
      </div>

      {loading && <p className="quiet">{m("loadingDetail")}</p>}
      {loadError && <p className="inline-error">{loadError}</p>}
      {saveError && <p className="inline-error">{saveError}</p>}

      {detail && !editable && (
        <>
          <div className="ext-notice" data-tone={detail.masked ? "live" : undefined}>
            <div className="ext-notice-body">
              {detail.masked
                ? m("maskedNote")
                : detail.format === "prompt"
                  ? m("readOnlyBuiltin")
                  : m("readOnlyNote", { source: sourceLabel(agent.source) })}
            </div>
          </div>
          <pre className="ext-source-view">{detail.text}</pre>
        </>
      )}

      {detail && editable && (
        <Field label={m("markdownLabel")} hint={inlineCode(m("markdownHint"))}>
          <textarea
            className="input textarea ext-editor"
            value={draft}
            aria-label={m("markdownLabel")}
            spellCheck={false}
            onChange={(event) => setDraft(event.target.value)}
          />
        </Field>
      )}
    </Dialog>
  );
}

/* Agent row --------------------------------------------------------------- */

function AgentRow({
  agent,
  home,
  busy,
  onToggleDenied,
  onSetDefault,
  onOpen,
  onDelete,
}: {
  agent: AgentItem;
  home?: string;
  busy: boolean;
  onToggleDenied: (denied: boolean) => void;
  onSetDefault: () => void | Promise<unknown>;
  onOpen: () => void;
  onDelete: () => void | Promise<unknown>;
}) {
  const toolsSummary =
    agent.tools && agent.tools.length > 0
      ? agent.tools.length <= 4
        ? agent.tools.join(", ")
        : m("metaToolsCount", { count: agent.tools.length })
      : null;

  return (
    <div className="item">
      <div className="item-main">
        <div className="item-title" data-mono>
          <span title={agent.name}>{agent.name}</span>
        </div>
        <div className="ext-badges">
          <Badge>{sourceLabel(agent.source)}</Badge>
          {agent.plugin && <Badge>{agent.plugin}</Badge>}
          {agent.default && <Badge tone="live">{m("defaultBadge")}</Badge>}
          {agent.denied && <Badge tone="warn">{m("deniedBadge")}</Badge>}
          {agent.shadowed && <Badge tone="off">{m("shadowedBadge")}</Badge>}
        </div>
        {agent.description && (
          <div className="item-detail" title={agent.description}>
            {agent.description}
          </div>
        )}
        <div className="ext-meta-list">
          {agent.model && (
            <span>
              {m("metaModel")}: <code>{agent.model}</code>
            </span>
          )}
          {agent.permission_mode && (
            <span>
              {m("metaMode")}: <code>{agent.permission_mode}</code>
            </span>
          )}
          {agent.effort && (
            <span>
              {m("metaEffort")}: <code>{agent.effort}</code>
            </span>
          )}
          {agent.max_turns !== null && (
            <span className="num">
              {m("metaMaxTurns")}: <code>{agent.max_turns}</code>
            </span>
          )}
          {toolsSummary && (
            <span title={agent.tools?.join(", ")}>
              {m("metaTools")}: <code>{toolsSummary}</code>
            </span>
          )}
          {agent.disallowed_tools && agent.disallowed_tools.length > 0 && (
            <span className="num" title={agent.disallowed_tools.join(", ")}>
              {m("metaDisallowed", { count: agent.disallowed_tools.length })}
            </span>
          )}
          {agent.background && <span>{m("metaBackground")}</span>}
          {agent.memory && (
            <span>
              {m("metaMemory")}: <code>{agent.memory}</code>
            </span>
          )}
          {agent.isolation && (
            <span>
              {m("metaIsolation")}: <code>{agent.isolation}</code>
            </span>
          )}
          {agent.sandbox !== null && (
            <span>
              {m("metaSandbox")}:{" "}
              <code>
                {agent.sandbox === "custom"
                  ? m("metaSandboxCustom")
                  : agent.sandbox
                    ? m("metaSandboxOn")
                    : m("metaSandboxOff")}
              </code>
            </span>
          )}
          {agent.skills && agent.skills.length > 0 && (
            <span className="num" title={agent.skills.join(", ")}>
              {m("metaSkills", { count: agent.skills.length })}
            </span>
          )}
          {agent.handoffs && agent.handoffs.length > 0 && (
            <span className="num" title={agent.handoffs.join(", ")}>
              {m("metaHandoffs", { count: agent.handoffs.length })}
            </span>
          )}
          {agent.agent_tools && Object.keys(agent.agent_tools).length > 0 && (
            <span className="num" title={Object.keys(agent.agent_tools).join(", ")}>
              {m("metaAgentTools", { count: Object.keys(agent.agent_tools).length })}
            </span>
          )}
          {agent.mcp_servers && agent.mcp_servers.length > 0 && (
            <span>
              {m("metaMcp")}: <code>{agent.mcp_servers.join(", ")}</code>
            </span>
          )}
          {agent.hooks && agent.hooks.length > 0 && (
            <span>
              {m("metaHooks")}: <code>{agent.hooks.join(", ")}</code>
            </span>
          )}
        </div>
        {agent.shadowed && agent.shadowed_by && (
          <div className="ext-note">
            {agent.shadowed_by.path
              ? m("shadowedNotice", {
                  source: sourceLabel(agent.shadowed_by.source),
                  path: tilde(agent.shadowed_by.path, home),
                })
              : m("shadowedNoticeNoPath", { source: sourceLabel(agent.shadowed_by.source) })}
          </div>
        )}
        {agent.path && (
          <div className="item-meta" title={agent.path}>
            {tilde(agent.path, home)}
          </div>
        )}
      </div>

      <div className="item-actions">
        {!agent.shadowed && (
          <span className="ext-inline-toggle">
            <Toggle
              checked={!agent.denied}
              disabled={busy}
              label={m("toggleLabel", { name: agent.name })}
              onChange={(nextAllowed) => onToggleDenied(!nextAllowed)}
            />
          </span>
        )}
        {!agent.default && !agent.shadowed && !agent.denied && (
          <Button kind="quiet" disabled={busy} onClick={onSetDefault}>
            {m("setDefault")}
          </Button>
        )}
        <Button kind="quiet" onClick={onOpen}>
          {agent.scope ? m("edit") : m("view")}
        </Button>
        {agent.scope && (
          <Button kind="danger" onClick={onDelete}>
            {m("delete")}
          </Button>
        )}
      </div>
    </div>
  );
}

/* Main Agents page -------------------------------------------------------- */

export function Agents({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<AgentsData>("/api/agents", { cwd }),
    `agents:${cwd ?? ""}`,
  );
  const [pickedScope, setPickedScope] = useState<EditableScope | null>(null);
  const [sourceFilter, setSourceFilter] = useState<"all" | AgentSource>("all");
  const [query, setQuery] = useState("");
  const [creating, setCreating] = useState(false);
  const [selected, setSelected] = useState<AgentItem | null>(null);
  const [mutating, setMutating] = useState<Record<string, boolean>>({});

  useEffect(() => setPickedScope(null), [cwd]);

  if (!resource.data) {
    return (
      <div className="ext-root">
        <Page title={m("title")} lead={m("lead")}>
          {resource.error ? (
            <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
              <span className="inline-error">{resource.error}</span>
            </Empty>
          ) : (
            <p className="quiet">{m("loading")}</p>
          )}
        </Page>
      </div>
    );
  }

  const data = resource.data;
  const fallbackScope: EditableScope =
    data.settings.scope ?? (data.settings.scopes.project.read ? "project" : "user");
  const settingsScope: EditableScope = pickedScope ?? fallbackScope;
  const chosenSettings = data.settings.scopes[settingsScope];

  const setDefault = async (name: string | null) => {
    const key = `default:${name ?? ""}`;
    setMutating((prev) => ({ ...prev, [key]: true }));
    try {
      const body: Record<string, unknown> = { scope: settingsScope, name };
      if (cwd) body.cwd = cwd;
      await attempt(async () => {
        await http.patch("/api/agents/default", body);
        await resource.reload();
      }, name ? m("setDefaultDone", { name }) : m("clearedDefault"));
    } finally {
      setMutating((prev) => ({ ...prev, [key]: false }));
    }
  };

  const setDenied = async (agent: AgentItem, denied: boolean) => {
    const key = `deny:${agent.name}`;
    setMutating((prev) => ({ ...prev, [key]: true }));
    try {
      const body: Record<string, unknown> = { scope: settingsScope, denied };
      if (cwd) body.cwd = cwd;
      const ok = await attempt(async () => {
        await http.patch(`/api/agents/${encodeURIComponent(agent.name)}/denied`, body);
        await resource.reload();
      }, denied ? m("deniedDone", { name: agent.name }) : m("allowedDone", { name: agent.name }));
      if (!ok) await resource.reload();
    } finally {
      setMutating((prev) => ({ ...prev, [key]: false }));
    }
  };

  const deleteAgent = async (agent: AgentItem) => {
    if (!agent.scope) return;
    if (!confirmAction(m("deleteConfirm", { scope: sourceLabel(agent.scope), name: agent.name }))) {
      return;
    }
    await attempt(async () => {
      await http.del(
        withQuery(`/api/agents/${encodeURIComponent(agent.name)}`, { scope: agent.scope, cwd }),
      );
      await resource.reload();
    }, m("deleted", { name: agent.name }));
  };

  const trimmed = query.trim().toLowerCase();
  const hasCli = data.agents.some((item) => item.source === "cli");
  const filterOptions: { value: "all" | AgentSource; label: string }[] = [
    { value: "all", label: m("all") },
    {
      value: "project",
      label: `${m("sourceProject")} (${data.agents.filter((a) => a.source === "project").length})`,
    },
    {
      value: "user",
      label: `${m("sourceUser")} (${data.agents.filter((a) => a.source === "user").length})`,
    },
    {
      value: "plugin",
      label: `${m("sourcePlugin")} (${data.agents.filter((a) => a.source === "plugin").length})`,
    },
    {
      value: "builtin",
      label: `${m("sourceBuiltin")} (${data.agents.filter((a) => a.source === "builtin").length})`,
    },
    ...(hasCli
      ? [
          {
            value: "cli" as const,
            label: `${m("sourceCli")} (${data.agents.filter((a) => a.source === "cli").length})`,
          },
        ]
      : []),
  ];
  const activeFilter = filterOptions.some((opt) => opt.value === sourceFilter)
    ? sourceFilter
    : "all";

  const filtered = data.agents.filter((agent) => {
    if (activeFilter !== "all" && agent.source !== activeFilter) return false;
    if (!trimmed) return true;
    return (
      agent.name.toLowerCase().includes(trimmed) ||
      agent.description.toLowerCase().includes(trimmed) ||
      (agent.model?.toLowerCase().includes(trimmed) ?? false) ||
      (agent.path?.toLowerCase().includes(trimmed) ?? false) ||
      (agent.plugin?.toLowerCase().includes(trimmed) ?? false)
    );
  });

  const grouped: { source: string; items: AgentItem[] }[] =
    activeFilter === "all"
      ? [
          ...SOURCE_ORDER.map((source) => ({
            source,
            items: filtered.filter((agent) => agent.source === source),
          })),
          ...[
            ...new Set(
              filtered
                .map((agent) => agent.source)
                .filter((src) => !(SOURCE_ORDER as readonly string[]).includes(src)),
            ),
          ].map((source) => ({
            source,
            items: filtered.filter((agent) => agent.source === source),
          })),
        ].filter((group) => group.items.length > 0)
      : filtered.length > 0
        ? [{ source: activeFilter, items: filtered }]
        : [];

  return (
    <div className="ext-root">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={<Button onClick={() => setCreating(true)}>{m("newAgent")}</Button>}
      >
        {(data.settings.damaged ||
          (data.default && !data.default.resolves) ||
          data.errors.length > 0) && (
          <div className="ext-notices">
            {data.settings.damaged && data.settings.path && (
              <div className="ext-notice" data-tone="warn">
                <div className="ext-notice-body">
                  {m("settingsDamaged", { path: tilde(data.settings.path, home) })}
                </div>
              </div>
            )}
            {data.default && !data.default.resolves && (
              <div className="ext-notice" data-tone="warn">
                <div className="ext-notice-body">
                  {m("defaultUnresolved", { name: data.default.name })}
                </div>
                <div className="ext-notice-actions">
                  <Button
                    kind="plain"
                    disabled={data.settings.damaged}
                    onClick={() => setDefault(null)}
                  >
                    {m("clearDefault")}
                  </Button>
                </div>
              </div>
            )}
            {data.errors.map((item, idx) => (
              <div className="ext-notice" data-tone="warn" key={`${idx}:${item.path}`}>
                <div className="ext-notice-body">
                  <code className="mono">{tilde(item.path, home)}</code>: {item.error}
                </div>
              </div>
            ))}
          </div>
        )}

        <Section
          title={m("settingsSection")}
          note={
            data.settings.path
              ? m("settingsInEffect", { path: tilde(data.settings.path, home) })
              : undefined
          }
        >
          <Row
            label={m("defaultLabel")}
            code="agent"
            note={
              !chosenSettings.read && data.settings.path
                ? m("settingsNotRead", { path: tilde(data.settings.path, home) })
                : undefined
            }
          >
            <div className="item-actions">
              {data.default ? (
                <>
                  <Badge tone={data.default.resolves ? "live" : "warn"}>
                    {data.default.name}
                  </Badge>
                  <Button
                    kind="quiet"
                    disabled={data.settings.damaged}
                    onClick={() => setDefault(null)}
                  >
                    {m("clearDefault")}
                  </Button>
                </>
              ) : (
                <Badge tone="off">{m("defaultNone")}</Badge>
              )}
            </div>
          </Row>
          <Row
            label={m("settingsScopeLabel")}
            hint={m("settingsScopeHint", { path: tilde(chosenSettings.path, home) })}
          >
            <Segmented<EditableScope>
              value={settingsScope}
              label={m("settingsScopeLabel")}
              options={[
                { value: "project", label: m("sourceProject") },
                { value: "user", label: m("sourceUser") },
              ]}
              onChange={setPickedScope}
            />
          </Row>
        </Section>

        <Section
          title={m("agentsSection")}
          note={m("agentsCount", { count: data.agents.length })}
        >
          <div className="ext-toolbar">
            <div className="ext-search">
              <TextInput
                value={query}
                live
                label={m("searchLabel")}
                placeholder={m("searchPlaceholder")}
                onCommit={setQuery}
              />
            </div>
            <div className="ext-filter-wrap">
              <Segmented<"all" | AgentSource>
                value={activeFilter}
                label={m("filterLabel")}
                options={filterOptions}
                onChange={setSourceFilter}
              />
            </div>
          </div>

          {grouped.length === 0 && (
            <Empty>{data.agents.length === 0 ? m("emptyAll") : m("emptyFiltered")}</Empty>
          )}
        </Section>

        {grouped.map((group) => (
          <Section
            key={group.source}
            title={sourceLabel(group.source)}
            note={m("groupCount", { count: group.items.length })}
          >
            <div className="items">
              {group.items.map((agent) => (
                <AgentRow
                  key={agentKey(agent)}
                  agent={agent}
                  home={home}
                  busy={
                    data.settings.damaged ||
                    Boolean(mutating[`deny:${agent.name}`]) ||
                    Boolean(mutating[`default:${agent.name}`])
                  }
                  onToggleDenied={(denied) => void setDenied(agent, denied)}
                  onSetDefault={() => setDefault(agent.name)}
                  onOpen={() => setSelected(agent)}
                  onDelete={() => deleteAgent(agent)}
                />
              ))}
            </div>
          </Section>
        ))}
      </Page>

      {creating && (
        <CreateAgentDialog
          cwd={cwd}
          home={home}
          directories={data.directories}
          onClose={() => setCreating(false)}
          onCreated={(createdName) => {
            setCreating(false);
            toast(m("created", { name: createdName }));
            void resource.reload();
          }}
        />
      )}

      {selected && (
        <AgentDetailDialog
          agent={selected}
          cwd={cwd}
          home={home}
          onClose={() => setSelected(null)}
          onSaved={(savedName) => {
            setSelected(null);
            toast(m("saved", { name: savedName }));
            void resource.reload();
          }}
          onDeleted={() => {
            setSelected(null);
            void resource.reload();
          }}
        />
      )}
    </div>
  );
}
