// MCP servers across user, project and local scopes, matching `koder mcp`.
// Secrets (env values, headers, OAuth secrets) never leave the gateway:
// existing entries stay masked and are kept via `{ $secret: true }` unless replaced.

import { Eye, EyeOff, Plus, RotateCcw, X } from "lucide-react";
import { type RefObject, useRef, useState } from "react";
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
    title: "MCP servers",
    lead: "Model Context Protocol servers that sessions load. Secrets in environment variables and headers never leave the gateway.",
    loading: "Reading MCP servers…",
    retry: "Try again",
    addServer: "Add server",
    importJson: "Import JSON",
    resetChoices: "Reset approvals",
    resetChoicesConfirm: "Reset all saved project MCP approval choices for this repository?",
    resetChoicesDone: "Project approval choices cleared",
    noProjectNote: "No project folder is active, so only user-scoped servers are shown.",
    scopeError: "{scope} scope ({path}): {error}",
    filterLabel: "Filter by scope",
    all: "All",
    scopeUser: "User",
    scopeProject: "Project",
    scopeLocal: "Local",
    scopePlugin: "Plugin",
    emptyAll: "No MCP servers configured yet. Add one directly or import a JSON configuration.",
    emptyFiltered: "No MCP servers in the {scope} scope.",
    oauthSignedIn: "OAuth signed in",
    oauthNeeded: "OAuth sign-in needed",
    oauthConfigured: "OAuth configured",
    approved: "approved",
    pendingApproval: "approval needed",
    rejected: "denied",
    overriddenBadge: "overridden",
    notLoadedBadge: "not loaded",
    workspaceBadge: "workspace",
    overriddenNotice: "Overridden by a {scope} server with the same name.",
    headersHelper: "headers helper",
    cachedTools: "caches tool list",
    envCount: "{count} env",
    headersCount: "{count} headers",
    allowedCount: "{count} allowed tools",
    blockedCount: "{count} blocked tools",
    test: "Test",
    testing: "Testing…",
    approve: "Approve",
    deny: "Deny",
    review: "Review",
    edit: "Edit",
    delete: "Delete",
    deleteConfirm: "Remove MCP server “{name}” from the {scope} scope?",
    deleted: "Removed {name}",
    approvedDone: "Approved project MCP file",
    rejectedDone: "Denied project MCP file",
    connectedTools: "Connected · {count} tools",
    connectedNoTools: "Connected · no tools reported",
    testFailed: "Connection failed",
    dismiss: "Dismiss",
    // Add / edit dialog
    addTitle: "Add MCP server",
    editTitle: "Edit MCP server",
    scopeLabel: "Scope",
    scopeHintUser: "Stored in your config.yaml and shared across projects.",
    scopeHintProject: "Stored in .mcp.json inside the project (requires approval before running).",
    scopeHintLocal: "Stored in your config.yaml for this project only.",
    scopeUnwritable: "This scope cannot be written right now: {error}",
    nameLabel: "Name",
    namePlaceholder: "filesystem",
    nameHint: "Letters, digits, hyphens or underscores. Cannot be changed after creation.",
    transportLabel: "Transport",
    commandLabel: "Command",
    commandPlaceholder: "npx",
    argsLabel: "Arguments",
    argsPlaceholder: "-y",
    argsHint: "Press Enter or click + after each argument.",
    urlLabel: "Server URL",
    urlPlaceholder: "https://mcp.example.com/mcp",
    envLabel: "Environment variables",
    envHint: "Stored values are never shown. Keep existing entries or replace them individually.",
    headersLabel: "HTTP headers",
    headersHint: "Header values are treated as secrets and never returned by the gateway.",
    oauthLabel: "OAuth",
    oauthEnable: "Configure OAuth 2.0",
    oauthEnableHint: "Set client credentials, callback port, metadata URL, or scopes for this remote server.",
    oauthClientId: "Client ID",
    oauthClientIdPlaceholder: "Optional — dynamic registration used when empty",
    oauthClientSecret: "Client secret",
    oauthClientSecretKept: "Stored secret kept",
    oauthClientSecretPlaceholder: "Optional client secret",
    oauthCallbackPort: "Callback port",
    oauthCallbackPortPlaceholder: "Auto (ephemeral)",
    oauthMetadataUrl: "Auth server metadata URL",
    oauthMetadataUrlPlaceholder: "https://auth.example.com/.well-known/oauth-authorization-server",
    oauthScopes: "OAuth scopes",
    oauthScopesPlaceholder: "read:tools",
    oauthPreserved: "Existing OAuth configuration is kept when saving.",
    oauthNewHint: "Enable OAuth below to configure client credentials or discovery settings.",
    allowedToolsLabel: "Allowed tools",
    allowedToolsPlaceholder: "read_file",
    allowedToolsHint: "Leave empty to allow every tool the server exposes.",
    blockedToolsLabel: "Blocked tools",
    blockedToolsPlaceholder: "delete_file",
    cacheToolsLabel: "Cache tools list",
    cacheToolsHint: "Reuse the server's tool definitions across turns.",
    cancel: "Cancel",
    save: "Save",
    create: "Add server",
    saved: "Saved {name}",
    added: "Added {name}",
    replace: "Replace",
    keep: "Keep",
    emptyValue: "empty",
    addPair: "Add",
    keyPlaceholderEnv: "API_KEY",
    keyPlaceholderHeader: "Authorization",
    valuePlaceholder: "value",
    showValue: "Show value",
    hideValue: "Hide value",
    removeEntry: "Remove {key}",
    // Import JSON dialog
    importTitle: "Import MCP servers from JSON",
    importNameLabel: "Server name (optional)",
    importNamePlaceholder: "Leave empty for mcpServers JSON",
    importNameHint: "Required only when pasting a single definition (`{\"command\": ...}`). Leave empty for `{\"mcpServers\": {...}}`.",
    importJsonLabel: "JSON configuration",
    importJsonPlaceholder: "{\n  \"mcpServers\": {\n    \"filesystem\": {\n      \"command\": \"npx\",\n      \"args\": [\"-y\", \"@modelcontextprotocol/server-filesystem\", \".\"]\n    }\n  }\n}",
    importAction: "Import",
    importedCount: "Imported {count} server(s): {names}",
    // Approval review dialog
    reviewTitle: "Review project MCP file",
    reviewLead: "Approval applies to this exact file digest. All servers declared in it are approved or denied together.",
    reviewPath: "File",
    reviewCwd: "Working dir",
    reviewDigest: "Digest",
    reviewExecutable: "Executable",
    reviewCommand: "Command",
    reviewSha256: "SHA-256",
    reviewUrl: "URL",
    reviewEnv: "Env keys",
    reviewHeaders: "Header keys",
    reviewOAuth: "OAuth keys",
    reviewHeadersHelper: "Headers helper",
    close: "Close",
    serversCount: "{count} servers",
  },
  {
    title: "MCP 服务器",
    lead: "会话加载的 Model Context Protocol 服务器。环境变量和请求头中的密钥不会离开网关。",
    loading: "正在读取 MCP 服务器…",
    retry: "重试",
    addServer: "添加服务器",
    importJson: "从 JSON 导入",
    resetChoices: "重置审批记录",
    resetChoicesConfirm: "清除此仓库中所有已保存的项目 MCP 审批选择？",
    resetChoicesDone: "已清除项目审批选择",
    noProjectNote: "当前没有活动的项目目录，因此仅显示用户级服务器。",
    scopeError: "{scope}作用域（{path}）：{error}",
    filterLabel: "按作用域筛选",
    all: "全部",
    scopeUser: "用户",
    scopeProject: "项目",
    scopeLocal: "本地",
    scopePlugin: "插件",
    emptyAll: "还没有配置 MCP 服务器。可以直接添加，或从 JSON 配置导入。",
    emptyFiltered: "{scope}作用域中没有 MCP 服务器。",
    oauthSignedIn: "OAuth 已登录",
    oauthNeeded: "需要 OAuth 登录",
    oauthConfigured: "已配置 OAuth",
    approved: "已批准",
    pendingApproval: "待审批",
    rejected: "已拒绝",
    overriddenBadge: "已被覆盖",
    notLoadedBadge: "未加载",
    workspaceBadge: "工作区",
    overriddenNotice: "已被同名的{scope}作用域服务器覆盖。",
    headersHelper: "请求头助手",
    cachedTools: "缓存工具列表",
    envCount: "{count} 个环境变量",
    headersCount: "{count} 个请求头",
    allowedCount: "允许 {count} 个工具",
    blockedCount: "屏蔽 {count} 个工具",
    test: "测试连接",
    testing: "测试中…",
    approve: "批准",
    deny: "拒绝",
    review: "审阅",
    edit: "编辑",
    delete: "删除",
    deleteConfirm: "从{scope}作用域移除 MCP 服务器“{name}”？",
    deleted: "已移除 {name}",
    approvedDone: "已批准项目 MCP 文件",
    rejectedDone: "已拒绝项目 MCP 文件",
    connectedTools: "已连接 · {count} 个工具",
    connectedNoTools: "已连接 · 未报告工具",
    testFailed: "连接失败",
    dismiss: "收起",
    addTitle: "添加 MCP 服务器",
    editTitle: "编辑 MCP 服务器",
    scopeLabel: "作用域",
    scopeHintUser: "保存在 config.yaml 中，所有项目共用。",
    scopeHintProject: "保存在项目的 .mcp.json 中（运行前需要批准）。",
    scopeHintLocal: "保存在 config.yaml 中，仅用于当前项目。",
    scopeUnwritable: "当前无法写入该作用域：{error}",
    nameLabel: "名称",
    namePlaceholder: "filesystem",
    nameHint: "字母、数字、连字符或下划线。创建后不可重命名。",
    transportLabel: "传输方式",
    commandLabel: "命令",
    commandPlaceholder: "npx",
    argsLabel: "参数",
    argsPlaceholder: "-y",
    argsHint: "输入每个参数后按回车或点击 +。",
    urlLabel: "服务器地址",
    urlPlaceholder: "https://mcp.example.com/mcp",
    envLabel: "环境变量",
    envHint: "已保存的值不会显示。可以保留原值，或逐项替换。",
    headersLabel: "HTTP 请求头",
    headersHint: "请求头的值按密钥处理，网关不会返回明文。",
    oauthLabel: "OAuth",
    oauthEnable: "配置 OAuth 2.0",
    oauthEnableHint: "为此远程服务器配置客户端凭据、回调端口、元数据地址或权限范围。",
    oauthClientId: "Client ID",
    oauthClientIdPlaceholder: "可选 — 留空时尝试动态客户端注册",
    oauthClientSecret: "Client Secret",
    oauthClientSecretKept: "保留已保存的密钥",
    oauthClientSecretPlaceholder: "可选客户端密钥",
    oauthCallbackPort: "回调端口",
    oauthCallbackPortPlaceholder: "自动分配",
    oauthMetadataUrl: "授权服务器元数据 URL",
    oauthMetadataUrlPlaceholder: "https://auth.example.com/.well-known/oauth-authorization-server",
    oauthScopes: "OAuth Scopes",
    oauthScopesPlaceholder: "read:tools",
    oauthPreserved: "保存时会保留现有的 OAuth 配置。",
    oauthNewHint: "开启下方开关即可直接配置 OAuth 凭据或发现地址。",
    allowedToolsLabel: "允许的工具",
    allowedToolsPlaceholder: "read_file",
    allowedToolsHint: "留空表示允许服务器暴露的全部工具。",
    blockedToolsLabel: "屏蔽的工具",
    blockedToolsPlaceholder: "delete_file",
    cacheToolsLabel: "缓存工具列表",
    cacheToolsHint: "在多轮对话中复用该服务器的工具定义。",
    cancel: "取消",
    save: "保存",
    create: "添加服务器",
    saved: "已保存 {name}",
    added: "已添加 {name}",
    replace: "更换",
    keep: "保留原值",
    emptyValue: "空值",
    addPair: "添加",
    keyPlaceholderEnv: "API_KEY",
    keyPlaceholderHeader: "Authorization",
    valuePlaceholder: "值",
    showValue: "显示值",
    hideValue: "隐藏值",
    removeEntry: "移除 {key}",
    importTitle: "从 JSON 导入 MCP 服务器",
    importNameLabel: "服务器名称（可选）",
    importNamePlaceholder: "导入 mcpServers JSON 时留空",
    importNameHint: "仅粘贴单个服务器定义（`{\"command\": ...}`）时必填；粘贴 `{\"mcpServers\": {...}}` 时留空。",
    importJsonLabel: "JSON 配置",
    importJsonPlaceholder: "{\n  \"mcpServers\": {\n    \"filesystem\": {\n      \"command\": \"npx\",\n      \"args\": [\"-y\", \"@modelcontextprotocol/server-filesystem\", \".\"]\n    }\n  }\n}",
    importAction: "导入",
    importedCount: "已导入 {count} 个服务器：{names}",
    reviewTitle: "审阅项目 MCP 文件",
    reviewLead: "审批针对该文件的当前摘要生效，文件内声明的所有服务器将一并批准或拒绝。",
    reviewPath: "文件",
    reviewCwd: "工作目录",
    reviewDigest: "摘要",
    reviewExecutable: "可执行文件",
    reviewCommand: "命令",
    reviewSha256: "SHA-256",
    reviewUrl: "地址",
    reviewEnv: "环境变量名",
    reviewHeaders: "请求头名",
    reviewOAuth: "OAuth 字段",
    reviewHeadersHelper: "请求头助手",
    close: "关闭",
    serversCount: "{count} 个服务器",
  },
);

type EditableScope = "user" | "project" | "local";
type AnyScope = EditableScope | "plugin";
type Transport = "stdio" | "http" | "sse";

interface McpScopeState {
  scope: EditableScope;
  path: string;
  writable: boolean;
  error: string | null;
}

interface McpMaskedEntry {
  $secret: true;
  set: boolean;
}

interface McpOAuthState {
  configured: boolean;
  authenticated: boolean | null;
}

interface McpOAuthConfig {
  client_id: string | null;
  client_secret_set: boolean;
  callback_port: number | null;
  auth_server_metadata_url: string | null;
  scopes: string[];
}

interface McpExecution {
  location: string;
  package: string | null;
  required: boolean;
  file_adapters: string[];
  launch?: {
    command: string;
    cwd: string | null;
    env: string[];
  };
}

interface McpServer {
  name: string;
  scope: AnyScope;
  transport: Transport | null;
  command: string | null;
  args: string[];
  url: string | null;
  target: string;
  env: Record<string, McpMaskedEntry>;
  headers: Record<string, McpMaskedEntry>;
  headers_helper: boolean;
  cache_tools_list: boolean;
  allowed_tools: string[];
  blocked_tools: string[];
  execution: McpExecution | null;
  oauth: McpOAuthState;
  oauth_config?: McpOAuthConfig | null;
  source: string;
  directory: string | null;
  editable: boolean;
  loaded: boolean;
  problem: string | null;
  approval: "approved" | "rejected" | "pending" | null;
  overridden_by: string | null;
}

interface McpReviewedServer {
  name: string;
  transport: string;
  cwd: string | null;
  path: string | null;
  env: string[];
  headers: string[];
  oauth: string[];
  executable?: string | null;
  argv?: string[];
  sha256?: string | null;
  url?: string;
  headers_helper?: string[];
}

interface McpProjectSource {
  path: string;
  project_root: string;
  execution_cwd: string;
  digest: string;
  approval: "approved" | "rejected" | "pending";
  servers: McpReviewedServer[];
}

interface McpListing {
  cwd: string | null;
  scopes: McpScopeState[];
  servers: McpServer[];
  sources: McpProjectSource[];
}

interface McpTestTool {
  name: string;
  description: string;
}

interface McpTestResult {
  ok: boolean;
  tools: McpTestTool[];
  error: string | null;
  output: string | null;
}

interface SecretPair {
  key: string;
  /** `kept` sends `{ $secret: true }` back to the server; `replace` and `new` send plain text. */
  mode: "kept" | "replace" | "new";
  set: boolean;
  value: string;
}

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const serverKey = (server: McpServer) => `${server.scope}:${server.source}:${server.name}`;

const scopeLabel = (scope: string) => {
  if (scope === "user") return m("scopeUser");
  if (scope === "project") return m("scopeProject");
  if (scope === "local") return m("scopeLocal");
  if (scope === "plugin") return m("scopePlugin");
  return scope;
};

function pairsFromMasked(masked: Record<string, McpMaskedEntry>): SecretPair[] {
  return Object.entries(masked).map(([key, entry]) => ({
    key,
    mode: "kept",
    set: Boolean(entry.set),
    value: "",
  }));
}

function pairsToPayload(pairs: SecretPair[]): Record<string, string | { $secret: true }> {
  const result: Record<string, string | { $secret: true }> = {};
  for (const item of pairs) {
    result[item.key] = item.mode === "kept" ? { $secret: true } : item.value;
  }
  return result;
}

/* Secret-preserving key-value editor -------------------------------------- */

function SecretPairsInput({
  pairs,
  onChange,
  keyPlaceholder,
  maskByDefault,
  disabled,
  flushRef,
}: {
  pairs: SecretPair[];
  onChange: (next: SecretPair[]) => void;
  keyPlaceholder: string;
  maskByDefault: boolean;
  disabled?: boolean;
  flushRef?: RefObject<(() => SecretPair[]) | null>;
}) {
  useLang();
  const [draftKey, setDraftKey] = useState("");
  const [draftValue, setDraftValue] = useState("");
  const [revealed, setRevealed] = useState<Record<string, boolean>>({});
  const [draftRevealed, setDraftRevealed] = useState(!maskByDefault);

  const mergedWithDraft = (): SecretPair[] => {
    const key = draftKey.trim();
    if (!key) return pairs;
    const existing = pairs.find((item) => item.key === key);
    if (existing) {
      return pairs.map((item) =>
        item.key === key
          ? { ...item, mode: item.mode === "new" ? "new" : "replace", value: draftValue }
          : item,
      );
    }
    return [...pairs, { key, mode: "new", set: false, value: draftValue }];
  };

  if (flushRef) {
    flushRef.current = mergedWithDraft;
  }

  const add = () => {
    const key = draftKey.trim();
    if (!key) return;
    onChange(mergedWithDraft());
    setDraftKey("");
    setDraftValue("");
  };

  return (
    <div className="ext-kv">
      {pairs.map((item) => {
        const shown = revealed[item.key] ?? !maskByDefault;
        return (
          <div className="ext-kv-row" key={item.key}>
            <code className="ext-kv-key" title={item.key}>
              {item.key}
            </code>
            {item.mode === "kept" ? (
              <div className="ext-kv-kept">
                <span className="secret-mask" aria-hidden>
                  {item.set ? "••••••••" : m("emptyValue")}
                </span>
                <span className="spacer" />
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={disabled}
                  onClick={() =>
                    onChange(
                      pairs.map((entry) =>
                        entry.key === item.key ? { ...entry, mode: "replace", value: "" } : entry,
                      ),
                    )
                  }
                >
                  {m("replace")}
                </button>
              </div>
            ) : (
              <div className="ext-kv-val">
                <input
                  className="input"
                  data-mono
                  type={shown ? "text" : "password"}
                  value={item.value}
                  placeholder={m("valuePlaceholder")}
                  disabled={disabled}
                  aria-label={item.key}
                  spellCheck={false}
                  autoComplete="new-password"
                  onChange={(event) =>
                    onChange(
                      pairs.map((entry) =>
                        entry.key === item.key ? { ...entry, value: event.target.value } : entry,
                      ),
                    )
                  }
                />
                <button
                  type="button"
                  className="icon-btn"
                  disabled={disabled}
                  aria-label={shown ? m("hideValue") : m("showValue")}
                  title={shown ? m("hideValue") : m("showValue")}
                  onClick={() => setRevealed((prev) => ({ ...prev, [item.key]: !shown }))}
                >
                  {shown ? <EyeOff size={14} strokeWidth={1.75} aria-hidden /> : <Eye size={14} strokeWidth={1.75} aria-hidden />}
                </button>
              </div>
            )}
            <div className="ext-kv-actions">
              {item.mode === "replace" && (
                <button
                  type="button"
                  className="icon-btn"
                  disabled={disabled}
                  title={m("keep")}
                  aria-label={m("keep")}
                  onClick={() =>
                    onChange(
                      pairs.map((entry) =>
                        entry.key === item.key ? { ...entry, mode: "kept", value: "" } : entry,
                      ),
                    )
                  }
                >
                  <RotateCcw size={13} strokeWidth={1.75} aria-hidden />
                </button>
              )}
              <button
                type="button"
                className="icon-btn"
                disabled={disabled}
                aria-label={m("removeEntry", { key: item.key })}
                onClick={() => onChange(pairs.filter((entry) => entry.key !== item.key))}
              >
                <X size={13} strokeWidth={1.75} aria-hidden />
              </button>
            </div>
          </div>
        );
      })}
      <div className="ext-kv-row">
        <input
          className="input"
          data-mono
          value={draftKey}
          placeholder={keyPlaceholder}
          disabled={disabled}
          aria-label={keyPlaceholder}
          spellCheck={false}
          onChange={(event) => setDraftKey(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              add();
            }
          }}
        />
        <div className="ext-kv-val">
          <input
            className="input"
            data-mono
            type={draftRevealed ? "text" : "password"}
            value={draftValue}
            placeholder={m("valuePlaceholder")}
            disabled={disabled}
            aria-label={m("valuePlaceholder")}
            spellCheck={false}
            autoComplete="new-password"
            onChange={(event) => setDraftValue(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                add();
              }
            }}
          />
          <button
            type="button"
            className="icon-btn"
            disabled={disabled}
            aria-label={draftRevealed ? m("hideValue") : m("showValue")}
            title={draftRevealed ? m("hideValue") : m("showValue")}
            onClick={() => setDraftRevealed((prev) => !prev)}
          >
            {draftRevealed ? <EyeOff size={14} strokeWidth={1.75} aria-hidden /> : <Eye size={14} strokeWidth={1.75} aria-hidden />}
          </button>
        </div>
        <button
          type="button"
          className="icon-btn"
          disabled={disabled || !draftKey.trim()}
          aria-label={m("addPair")}
          title={m("addPair")}
          onClick={add}
        >
          <Plus size={14} strokeWidth={1.75} aria-hidden />
        </button>
      </div>
    </div>
  );
}

/* Add / Edit server dialog ------------------------------------------------ */

function ServerDialog({
  editing,
  cwd,
  scopes,
  onSaved,
  onClose,
}: {
  editing: McpServer | null;
  cwd?: string;
  scopes: McpScopeState[];
  onSaved: (listing: McpListing, reloadRequired: boolean, name: string) => void;
  onClose: () => void;
}) {
  useLang();
  const isEdit = editing !== null;
  const availableScopes: EditableScope[] = cwd ? ["user", "project", "local"] : ["user"];
  const firstWritable =
    scopes.find((item) => availableScopes.includes(item.scope) && item.writable)?.scope ?? "user";

  const [scope, setScope] = useState<EditableScope>(
    editing && editing.scope !== "plugin" ? editing.scope : firstWritable,
  );
  const [name, setName] = useState(editing?.name ?? "");
  const [transport, setTransport] = useState<Transport>(editing?.transport ?? "stdio");
  const [command, setCommand] = useState(editing?.command ?? "");
  const [args, setArgs] = useState<string[]>(editing?.args ?? []);
  const [envPairs, setEnvPairs] = useState<SecretPair[]>(editing ? pairsFromMasked(editing.env) : []);
  const [url, setUrl] = useState(editing?.url ?? "");
  const [headerPairs, setHeaderPairs] = useState<SecretPair[]>(
    editing ? pairsFromMasked(editing.headers) : [],
  );
  const [allowedTools, setAllowedTools] = useState<string[]>(editing?.allowed_tools ?? []);
  const [blockedTools, setBlockedTools] = useState<string[]>(editing?.blocked_tools ?? []);
  const [cacheTools, setCacheTools] = useState(editing?.cache_tools_list ?? false);
  const existingOAuth = editing?.oauth_config ?? null;
  const [oauthEnabled, setOauthEnabled] = useState(Boolean(editing?.oauth.configured));
  const [oauthClientId, setOauthClientId] = useState(existingOAuth?.client_id ?? "");
  const [oauthSecretMode, setOauthSecretMode] = useState<"keep" | "replace">(
    existingOAuth?.client_secret_set ? "keep" : "replace",
  );
  const [oauthClientSecret, setOauthClientSecret] = useState("");
  const [oauthCallbackPort, setOauthCallbackPort] = useState(
    existingOAuth?.callback_port ? String(existingOAuth.callback_port) : "",
  );
  const [oauthMetadataUrl, setOauthMetadataUrl] = useState(
    existingOAuth?.auth_server_metadata_url ?? "",
  );
  const [oauthScopes, setOauthScopes] = useState<string[]>(existingOAuth?.scopes ?? []);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const flushEnv = useRef<(() => SecretPair[]) | null>(null);
  const flushHeaders = useRef<(() => SecretPair[]) | null>(null);

  const scopeState = scopes.find((item) => item.scope === scope);
  const scopeBlocked = scopeState ? !scopeState.writable : false;
  const canSubmit =
    !saving &&
    !scopeBlocked &&
    Boolean(name.trim()) &&
    (transport === "stdio" ? Boolean(command.trim()) : Boolean(url.trim()));

  const submit = async () => {
    setError(null);
    setSaving(true);
    try {
      const serverPayload: Record<string, unknown> = {
        transport,
        cache_tools_list: cacheTools,
        allowed_tools: allowedTools,
        blocked_tools: blockedTools,
      };
      if (transport === "stdio") {
        serverPayload.command = command.trim();
        serverPayload.args = args;
        serverPayload.env = pairsToPayload(flushEnv.current?.() ?? envPairs);
      } else {
        serverPayload.url = url.trim();
        serverPayload.headers = pairsToPayload(flushHeaders.current?.() ?? headerPairs);
        if (oauthEnabled) {
          const oauthObj: Record<string, unknown> = {};
          if (oauthClientId.trim()) oauthObj.client_id = oauthClientId.trim();
          if (oauthSecretMode === "keep" && existingOAuth?.client_secret_set) {
            oauthObj.client_secret = { $secret: true };
          } else if (oauthClientSecret.trim()) {
            oauthObj.client_secret = oauthClientSecret.trim();
          }
          if (oauthCallbackPort.trim()) {
            oauthObj.callback_port = Number(oauthCallbackPort.trim());
          }
          if (oauthMetadataUrl.trim()) {
            oauthObj.auth_server_metadata_url = oauthMetadataUrl.trim();
          }
          if (oauthScopes.length > 0) {
            oauthObj.scopes = oauthScopes;
          }
          serverPayload.oauth = oauthObj;
        } else if (isEdit && editing?.oauth.configured) {
          serverPayload.oauth = null;
        }
      }
      if (!isEdit) {
        serverPayload.name = name.trim();
      }
      const targetCwd =
        isEdit && editing.scope !== "user" ? editing.directory ?? cwd : cwd;
      const body: Record<string, unknown> = {
        scope,
        server: serverPayload,
      };
      if (targetCwd) body.cwd = targetCwd;

      const listing = isEdit
        ? await http.put<McpListing>(`/api/mcp/${encodeURIComponent(editing.name)}`, body)
        : await http.post<McpListing>("/api/mcp", body);
      const reloadRequired = Boolean(isEdit && editing.scope !== "user" && targetCwd && targetCwd !== cwd);
      onSaved(listing, reloadRequired, isEdit ? editing.name : name.trim());
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={isEdit ? m("editTitle") : m("addTitle")}
      detail={isEdit ? editing.name : undefined}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" disabled={!canSubmit} busy={saving} onClick={submit}>
            {isEdit ? m("save") : m("create")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field
        label={m("scopeLabel")}
        hint={
          scopeBlocked && scopeState?.error
            ? m("scopeUnwritable", { error: scopeState.error })
            : scope === "project"
              ? m("scopeHintProject")
              : scope === "local"
                ? m("scopeHintLocal")
                : m("scopeHintUser")
        }
      >
        <Segmented<EditableScope>
          value={scope}
          label={m("scopeLabel")}
          disabled={isEdit}
          options={availableScopes.map((item) => ({ value: item, label: scopeLabel(item) }))}
          onChange={setScope}
        />
      </Field>

      <div className="field-pair">
        <Field label={m("nameLabel")} hint={!isEdit ? m("nameHint") : undefined}>
          <TextInput
            value={name}
            mono
            live
            disabled={isEdit}
            autoFocus={!isEdit}
            label={m("nameLabel")}
            placeholder={m("namePlaceholder")}
            onCommit={setName}
          />
        </Field>
        <Field label={m("transportLabel")}>
          <Segmented<Transport>
            value={transport}
            label={m("transportLabel")}
            options={[
              { value: "stdio", label: "stdio" },
              { value: "http", label: "http" },
              { value: "sse", label: "sse" },
            ]}
            onChange={setTransport}
          />
        </Field>
      </div>

      {transport === "stdio" ? (
        <>
          <Field label={m("commandLabel")}>
            <TextInput
              value={command}
              mono
              live
              label={m("commandLabel")}
              placeholder={m("commandPlaceholder")}
              onCommit={setCommand}
            />
          </Field>
          <Field label={m("argsLabel")} hint={m("argsHint")}>
            <ListInput
              value={args}
              label={m("argsLabel")}
              placeholder={m("argsPlaceholder")}
              onChange={setArgs}
            />
          </Field>
          <Field label={m("envLabel")} hint={m("envHint")}>
            <SecretPairsInput
              pairs={envPairs}
              onChange={setEnvPairs}
              keyPlaceholder={m("keyPlaceholderEnv")}
              maskByDefault={false}
              disabled={saving}
              flushRef={flushEnv}
            />
          </Field>
        </>
      ) : (
        <>
          <Field label={m("urlLabel")}>
            <TextInput
              value={url}
              mono
              live
              type="url"
              label={m("urlLabel")}
              placeholder={m("urlPlaceholder")}
              onCommit={setUrl}
            />
          </Field>
          <Field label={m("headersLabel")} hint={m("headersHint")}>
            <SecretPairsInput
              pairs={headerPairs}
              onChange={setHeaderPairs}
              keyPlaceholder={m("keyPlaceholderHeader")}
              maskByDefault={true}
              disabled={saving}
              flushRef={flushHeaders}
            />
          </Field>
          <Field label={m("oauthLabel")} hint={m("oauthEnableHint")}>
            <div className="ext-secret-keep">
              <Toggle
                checked={oauthEnabled}
                label={m("oauthEnable")}
                onChange={setOauthEnabled}
              />
              {editing?.oauth.configured && (
                <Badge
                  tone={
                    editing.oauth.authenticated === false
                      ? "live"
                      : editing.oauth.authenticated === null
                        ? "off"
                        : "plain"
                  }
                >
                  {editing.oauth.authenticated === true
                    ? m("oauthSignedIn")
                    : editing.oauth.authenticated === false
                      ? m("oauthNeeded")
                      : m("oauthConfigured")}
                </Badge>
              )}
            </div>
          </Field>
          {oauthEnabled && (
            <div className="ext-oauth-fields">
              <div className="field-pair">
                <Field label={m("oauthClientId")}>
                  <TextInput
                    value={oauthClientId}
                    mono
                    live
                    label={m("oauthClientId")}
                    placeholder={m("oauthClientIdPlaceholder")}
                    onCommit={setOauthClientId}
                  />
                </Field>
                <Field label={m("oauthCallbackPort")}>
                  <TextInput
                    value={oauthCallbackPort}
                    mono
                    live
                    label={m("oauthCallbackPort")}
                    placeholder={m("oauthCallbackPortPlaceholder")}
                    onCommit={setOauthCallbackPort}
                  />
                </Field>
              </div>
              <Field label={m("oauthClientSecret")}>
                {oauthSecretMode === "keep" && existingOAuth?.client_secret_set ? (
                  <div className="ext-secret-keep">
                    <Badge>{m("oauthClientSecretKept")}</Badge>
                    <Button kind="quiet" onClick={() => setOauthSecretMode("replace")}>
                      {m("replace")}
                    </Button>
                  </div>
                ) : (
                  <div className="ext-secret-keep">
                    <TextInput
                      value={oauthClientSecret}
                      type="password"
                      mono
                      live
                      label={m("oauthClientSecret")}
                      placeholder={m("oauthClientSecretPlaceholder")}
                      onCommit={setOauthClientSecret}
                    />
                    {existingOAuth?.client_secret_set && (
                      <Button
                        kind="quiet"
                        onClick={() => {
                          setOauthClientSecret("");
                          setOauthSecretMode("keep");
                        }}
                      >
                        {m("keep")}
                      </Button>
                    )}
                  </div>
                )}
              </Field>
              <Field label={m("oauthMetadataUrl")}>
                <TextInput
                  value={oauthMetadataUrl}
                  mono
                  live
                  type="url"
                  label={m("oauthMetadataUrl")}
                  placeholder={m("oauthMetadataUrlPlaceholder")}
                  onCommit={setOauthMetadataUrl}
                />
              </Field>
              <Field label={m("oauthScopes")}>
                <ListInput
                  value={oauthScopes}
                  label={m("oauthScopes")}
                  placeholder={m("oauthScopesPlaceholder")}
                  onChange={setOauthScopes}
                />
              </Field>
            </div>
          )}
        </>
      )}

      <Field label={m("allowedToolsLabel")} hint={m("allowedToolsHint")}>
        <ListInput
          value={allowedTools}
          label={m("allowedToolsLabel")}
          placeholder={m("allowedToolsPlaceholder")}
          onChange={setAllowedTools}
        />
      </Field>
      <Field label={m("blockedToolsLabel")}>
        <ListInput
          value={blockedTools}
          label={m("blockedToolsLabel")}
          placeholder={m("blockedToolsPlaceholder")}
          onChange={setBlockedTools}
        />
      </Field>

      <div className="ext-toggle-row">
        <div className="ext-toggle-text">
          <span className="row-label">{m("cacheToolsLabel")}</span>
          <span className="field-hint">{m("cacheToolsHint")}</span>
        </div>
        <Toggle checked={cacheTools} label={m("cacheToolsLabel")} onChange={setCacheTools} />
      </div>
    </Dialog>
  );
}

/* Import JSON dialog ------------------------------------------------------ */

function ImportJsonDialog({
  cwd,
  scopes,
  onImported,
  onClose,
}: {
  cwd?: string;
  scopes: McpScopeState[];
  onImported: (listing: McpListing, added: string[]) => void;
  onClose: () => void;
}) {
  useLang();
  const availableScopes: EditableScope[] = cwd ? ["user", "project", "local"] : ["user"];
  const firstWritable =
    scopes.find((item) => availableScopes.includes(item.scope) && item.writable)?.scope ?? "user";

  const [scope, setScope] = useState<EditableScope>(firstWritable);
  const [name, setName] = useState("");
  const [jsonText, setJsonText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const scopeState = scopes.find((item) => item.scope === scope);
  const scopeBlocked = scopeState ? !scopeState.writable : false;

  const submit = async () => {
    setError(null);
    setBusy(true);
    try {
      const body: Record<string, unknown> = { scope, json: jsonText };
      if (cwd) body.cwd = cwd;
      if (name.trim()) body.name = name.trim();
      const result = await http.post<McpListing & { added: string[] }>("/api/mcp/import", body);
      onImported(result, result.added ?? []);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={m("importTitle")}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button
            kind="decide"
            disabled={busy || scopeBlocked || !jsonText.trim()}
            busy={busy}
            onClick={submit}
          >
            {m("importAction")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field
        label={m("scopeLabel")}
        hint={
          scopeBlocked && scopeState?.error
            ? m("scopeUnwritable", { error: scopeState.error })
            : undefined
        }
      >
        <Segmented<EditableScope>
          value={scope}
          label={m("scopeLabel")}
          options={availableScopes.map((item) => ({ value: item, label: scopeLabel(item) }))}
          onChange={setScope}
        />
      </Field>
      <Field label={m("importNameLabel")} hint={inlineCode(m("importNameHint"))}>
        <TextInput
          value={name}
          mono
          live
          label={m("importNameLabel")}
          placeholder={m("importNamePlaceholder")}
          onCommit={setName}
        />
      </Field>
      <Field label={m("importJsonLabel")}>
        <TextArea
          value={jsonText}
          mono
          live
          rows={10}
          label={m("importJsonLabel")}
          placeholder={m("importJsonPlaceholder")}
          onCommit={setJsonText}
        />
      </Field>
    </Dialog>
  );
}

/* Project approval review dialog ------------------------------------------ */

function ApprovalReviewDialog({
  source,
  home,
  onDecide,
  onClose,
}: {
  source: McpProjectSource;
  home?: string;
  onDecide: (decision: "approve" | "reject") => Promise<void>;
  onClose: () => void;
}) {
  useLang();
  return (
    <Dialog
      title={m("reviewTitle")}
      detail={tilde(source.path, home)}
      size="lg"
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("close")}
          </Button>
          <Button
            kind="danger"
            onClick={async () => {
              await onDecide("reject");
              onClose();
            }}
          >
            {m("deny")}
          </Button>
          <Button
            kind="decide"
            onClick={async () => {
              await onDecide("approve");
              onClose();
            }}
          >
            {m("approve")}
          </Button>
        </>
      }
    >
      <p className="field-hint">{m("reviewLead")}</p>
      <dl className="ext-review-kv">
        <dt>{m("reviewPath")}</dt>
        <dd className="mono">{tilde(source.path, home)}</dd>
        <dt>{m("reviewCwd")}</dt>
        <dd className="mono">{tilde(source.execution_cwd, home)}</dd>
        <dt>{m("reviewDigest")}</dt>
        <dd className="mono">{source.digest}</dd>
      </dl>
      <div className="ext-review-list">
        {source.servers.map((srv) => (
          <div className="ext-review-item" key={srv.name}>
            <div className="item-title" data-mono>
              <span>{srv.name}</span>
              <Badge>{srv.transport}</Badge>
            </div>
            <dl className="ext-review-kv">
              {srv.executable && (
                <>
                  <dt>{m("reviewExecutable")}</dt>
                  <dd className="mono">{srv.executable}</dd>
                </>
              )}
              {srv.argv && srv.argv.length > 0 && (
                <>
                  <dt>{m("reviewCommand")}</dt>
                  <dd className="mono">{srv.argv.join(" ")}</dd>
                </>
              )}
              {srv.sha256 && (
                <>
                  <dt>{m("reviewSha256")}</dt>
                  <dd className="mono">{srv.sha256}</dd>
                </>
              )}
              {srv.url && (
                <>
                  <dt>{m("reviewUrl")}</dt>
                  <dd className="mono">{srv.url}</dd>
                </>
              )}
              {srv.headers_helper && srv.headers_helper.length > 0 && (
                <>
                  <dt>{m("reviewHeadersHelper")}</dt>
                  <dd className="mono">{srv.headers_helper.join(" ")}</dd>
                </>
              )}
              {srv.env.length > 0 && (
                <>
                  <dt>{m("reviewEnv")}</dt>
                  <dd className="mono">{srv.env.join(", ")}</dd>
                </>
              )}
              {srv.headers.length > 0 && (
                <>
                  <dt>{m("reviewHeaders")}</dt>
                  <dd className="mono">{srv.headers.join(", ")}</dd>
                </>
              )}
              {srv.oauth.length > 0 && (
                <>
                  <dt>{m("reviewOAuth")}</dt>
                  <dd className="mono">{srv.oauth.join(", ")}</dd>
                </>
              )}
            </dl>
          </div>
        ))}
      </div>
    </Dialog>
  );
}

/* Main MCP servers page --------------------------------------------------- */

export function Mcp({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<McpListing>("/api/mcp", { cwd }),
    `mcp:${cwd ?? ""}`,
  );
  const [scopeFilter, setScopeFilter] = useState<"all" | AnyScope>("all");
  const [dialog, setDialog] = useState<
    | { kind: "add" }
    | { kind: "edit"; server: McpServer }
    | { kind: "import" }
    | { kind: "review"; source: McpProjectSource; serverName: string }
    | null
  >(null);
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [testResults, setTestResults] = useState<Record<string, McpTestResult>>({});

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
  const scopeMap = new Map(data.scopes.map((item) => [item.scope, item]));
  const sourceByPath = new Map(data.sources.map((item) => [item.path, item]));
  const hasPluginServers = data.servers.some((item) => item.scope === "plugin");
  const scopeErrors = data.scopes.filter((item) => item.error);
  const anyWritable = data.scopes.some((item) => item.writable);
  const hasSavedApproval = Boolean(cwd && data.sources.some((item) => item.approval !== "pending"));

  const filterOptions: { value: "all" | AnyScope; label: string }[] = [
    { value: "all", label: m("all") },
    { value: "user", label: m("scopeUser") },
    ...(cwd
      ? [
          { value: "project" as const, label: m("scopeProject") },
          { value: "local" as const, label: m("scopeLocal") },
        ]
      : []),
    ...(hasPluginServers ? [{ value: "plugin" as const, label: m("scopePlugin") }] : []),
  ];

  const activeFilter = filterOptions.some((opt) => opt.value === scopeFilter) ? scopeFilter : "all";
  const visible = data.servers.filter(
    (item) => activeFilter === "all" || item.scope === activeFilter,
  );

  const runTest = async (server: McpServer) => {
    if (server.scope === "plugin") return;
    const key = serverKey(server);
    setTesting((prev) => ({ ...prev, [key]: true }));
    try {
      const body: Record<string, unknown> = { scope: server.scope };
      const testCwd = cwd ?? server.directory;
      if (testCwd) body.cwd = testCwd;
      const result = await http.post<McpTestResult>(
        `/api/mcp/${encodeURIComponent(server.name)}/test`,
        body,
      );
      setTestResults((prev) => ({ ...prev, [key]: result }));
    } catch (failure) {
      setTestResults((prev) => ({
        ...prev,
        [key]: { ok: false, tools: [], error: errorText(failure), output: null },
      }));
    } finally {
      setTesting((prev) => ({ ...prev, [key]: false }));
    }
  };

  const decideApproval = async (
    serverName: string,
    decision: "approve" | "reject",
    source?: McpProjectSource,
  ) => {
    if (!cwd) return;
    const body: Record<string, unknown> = { decision, cwd };
    if (source?.digest) body.digest = source.digest;
    await attempt(async () => {
      const listing = await http.post<McpListing>(
        `/api/mcp/${encodeURIComponent(serverName)}/approval`,
        body,
      );
      resource.set(listing);
    }, decision === "approve" ? m("approvedDone") : m("rejectedDone"));
  };

  const resetApprovals = async () => {
    if (!cwd || !confirmAction(m("resetChoicesConfirm"))) return;
    const targetName = data.sources[0]?.servers[0]?.name ?? "_";
    await attempt(async () => {
      const listing = await http.post<McpListing>(
        `/api/mcp/${encodeURIComponent(targetName)}/approval`,
        { decision: "reset", cwd },
      );
      resource.set(listing);
    }, m("resetChoicesDone"));
  };

  const removeServer = async (server: McpServer) => {
    if (server.scope === "plugin") return;
    if (!confirmAction(m("deleteConfirm", { name: server.name, scope: scopeLabel(server.scope) }))) {
      return;
    }
    const targetCwd = server.scope === "user" ? cwd : server.directory ?? cwd;
    const url = withQuery(`/api/mcp/${encodeURIComponent(server.name)}`, {
      scope: server.scope,
      cwd: targetCwd,
    });
    const ok = await attempt(async () => {
      const listing = await http.del<McpListing>(url);
      if (server.scope !== "user" && targetCwd && targetCwd !== cwd) {
        await resource.reload();
      } else {
        resource.set(listing);
      }
    }, m("deleted", { name: server.name }));
    if (ok) {
      const key = serverKey(server);
      setTestResults((prev) => {
        if (!(key in prev)) return prev;
        const copy = { ...prev };
        delete copy[key];
        return copy;
      });
    }
  };

  return (
    <div className="ext-root">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={
          <>
            <Button kind="quiet" disabled={!anyWritable} onClick={() => setDialog({ kind: "import" })}>
              {m("importJson")}
            </Button>
            <Button disabled={!anyWritable} onClick={() => setDialog({ kind: "add" })}>
              {m("addServer")}
            </Button>
          </>
        }
      >
        {(!cwd || scopeErrors.length > 0) && (
          <div className="ext-notices">
            {!cwd && (
              <div className="ext-notice">
                <div className="ext-notice-body">{m("noProjectNote")}</div>
              </div>
            )}
            {scopeErrors.map((scope) => (
              <div className="ext-notice" data-tone="warn" key={scope.scope}>
                <div className="ext-notice-body">
                  {m("scopeError", {
                    scope: scopeLabel(scope.scope),
                    path: tilde(scope.path, home),
                    error: scope.error ?? "",
                  })}
                </div>
              </div>
            ))}
          </div>
        )}

        <Section
          note={data.servers.length > 0 ? m("serversCount", { count: data.servers.length }) : undefined}
          actions={
            hasSavedApproval ? (
              <Button kind="quiet" onClick={resetApprovals}>
                {m("resetChoices")}
              </Button>
            ) : undefined
          }
        >
          {filterOptions.length > 2 && data.servers.length > 0 && (
            <div className="ext-toolbar">
              <div className="ext-filter-wrap">
                <Segmented
                  value={activeFilter}
                  label={m("filterLabel")}
                  options={filterOptions}
                  onChange={setScopeFilter}
                />
              </div>
            </div>
          )}

          {visible.length === 0 ? (
            <Empty
              action={
                activeFilter === "all" && anyWritable ? (
                  <Button onClick={() => setDialog({ kind: "add" })}>{m("addServer")}</Button>
                ) : undefined
              }
            >
              {activeFilter === "all"
                ? m("emptyAll")
                : m("emptyFiltered", { scope: scopeLabel(activeFilter) })}
            </Empty>
          ) : (
            <div className="items">
              {visible.map((server) => {
                const key = serverKey(server);
                const envCount = Object.keys(server.env).length;
                const headersCount = Object.keys(server.headers).length;
                const projectSource =
                  server.scope === "project" ? sourceByPath.get(server.source) : undefined;
                const scopeWritable =
                  server.scope !== "plugin" && (scopeMap.get(server.scope)?.writable ?? true);
                const result = testResults[key];
                const isTesting = Boolean(testing[key]);

                return (
                  <div className="ext-entry" key={key}>
                    <div className="item">
                      <div className="item-main">
                        <div className="item-title" data-mono>
                          <span title={server.name}>{server.name}</span>
                        </div>
                        <div className="ext-badges">
                          <Badge>{scopeLabel(server.scope)}</Badge>
                          {server.transport && <Badge>{server.transport}</Badge>}
                          {server.oauth.configured && (
                            <Badge
                              tone={
                                server.oauth.authenticated === false
                                  ? "live"
                                  : server.oauth.authenticated === null
                                    ? "off"
                                    : "plain"
                              }
                            >
                              {server.oauth.authenticated === true
                                ? m("oauthSignedIn")
                                : server.oauth.authenticated === false
                                  ? m("oauthNeeded")
                                  : m("oauthConfigured")}
                            </Badge>
                          )}
                          {server.approval === "approved" && <Badge>{m("approved")}</Badge>}
                          {server.approval === "pending" && (
                            <Badge tone="live">{m("pendingApproval")}</Badge>
                          )}
                          {server.approval === "rejected" && (
                            <Badge tone="warn">{m("rejected")}</Badge>
                          )}
                          {server.overridden_by && (
                            <Badge tone="off">{m("overriddenBadge")}</Badge>
                          )}
                          {!server.loaded && <Badge tone="warn">{m("notLoadedBadge")}</Badge>}
                          {server.execution && (
                            <Badge>{server.execution.location || m("workspaceBadge")}</Badge>
                          )}
                        </div>
                        {server.target && (
                          <div className="item-meta" title={server.target}>
                            {server.target}
                          </div>
                        )}
                        <div className="ext-meta-list">
                          <code title={server.source}>{tilde(server.source, home)}</code>
                          {envCount > 0 && (
                            <span className="num">{m("envCount", { count: envCount })}</span>
                          )}
                          {headersCount > 0 && (
                            <span className="num">
                              {m("headersCount", { count: headersCount })}
                            </span>
                          )}
                          {server.headers_helper && <span>{m("headersHelper")}</span>}
                          {server.cache_tools_list && <span>{m("cachedTools")}</span>}
                          {server.allowed_tools.length > 0 && (
                            <span className="num" title={server.allowed_tools.join(", ")}>
                              {m("allowedCount", { count: server.allowed_tools.length })}
                            </span>
                          )}
                          {server.blocked_tools.length > 0 && (
                            <span className="num" title={server.blocked_tools.join(", ")}>
                              {m("blockedCount", { count: server.blocked_tools.length })}
                            </span>
                          )}
                        </div>
                        {server.overridden_by && (
                          <div className="ext-note">
                            {m("overriddenNotice", { scope: scopeLabel(server.overridden_by) })}
                          </div>
                        )}
                        {server.problem && <div className="ext-problem">{server.problem}</div>}
                      </div>

                      <div className="item-actions">
                        {server.approval !== null && cwd && (
                          <>
                            {projectSource && (
                              <Button
                                kind="quiet"
                                onClick={() =>
                                  setDialog({
                                    kind: "review",
                                    source: projectSource,
                                    serverName: server.name,
                                  })
                                }
                              >
                                {m("review")}
                              </Button>
                            )}
                            {server.approval !== "approved" && (
                              <Button
                                onClick={() =>
                                  decideApproval(server.name, "approve", projectSource)
                                }
                              >
                                {m("approve")}
                              </Button>
                            )}
                            {server.approval !== "rejected" && (
                              <Button
                                kind="quiet"
                                onClick={() => decideApproval(server.name, "reject", projectSource)}
                              >
                                {m("deny")}
                              </Button>
                            )}
                          </>
                        )}
                        {server.scope !== "plugin" && (
                          <Button
                            kind="quiet"
                            disabled={!server.loaded}
                            busy={isTesting}
                            onClick={() => runTest(server)}
                          >
                            {isTesting ? m("testing") : m("test")}
                          </Button>
                        )}
                        {server.scope !== "plugin" && server.editable && scopeWritable && (
                          <Button
                            kind="quiet"
                            onClick={() => setDialog({ kind: "edit", server })}
                          >
                            {m("edit")}
                          </Button>
                        )}
                        {server.scope !== "plugin" && scopeWritable && (
                          <Button kind="danger" onClick={() => removeServer(server)}>
                            {m("delete")}
                          </Button>
                        )}
                      </div>
                    </div>

                    {result && (
                      <div className="ext-panel" data-tone={result.ok ? undefined : "warn"}>
                        <div className="ext-panel-head">
                          <span className="ext-panel-title num">
                            {result.ok
                              ? result.tools.length > 0
                                ? m("connectedTools", { count: result.tools.length })
                                : m("connectedNoTools")
                              : m("testFailed")}
                          </span>
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label={m("dismiss")}
                            onClick={() =>
                              setTestResults((prev) => {
                                const copy = { ...prev };
                                delete copy[key];
                                return copy;
                              })
                            }
                          >
                            <X size={14} strokeWidth={1.75} aria-hidden />
                          </button>
                        </div>
                        {result.error && <div className="ext-problem">{result.error}</div>}
                        {result.output && <pre className="ext-pre">{result.output}</pre>}
                        {result.ok && result.tools.length > 0 && (
                          <div className="ext-tools">
                            {result.tools.map((tool) => (
                              <div className="ext-tool-row" key={tool.name}>
                                <span className="ext-tool-name">{tool.name}</span>
                                {tool.description && (
                                  <span className="ext-tool-desc">{tool.description}</span>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </Section>
      </Page>

      {(dialog?.kind === "add" || dialog?.kind === "edit") && (
        <ServerDialog
          editing={dialog.kind === "edit" ? dialog.server : null}
          cwd={cwd}
          scopes={data.scopes}
          onClose={() => setDialog(null)}
          onSaved={(listing, reloadRequired, savedName) => {
            setDialog(null);
            toast(dialog.kind === "edit" ? m("saved", { name: savedName }) : m("added", { name: savedName }));
            if (reloadRequired) {
              void resource.reload();
            } else {
              resource.set(listing);
            }
          }}
        />
      )}

      {dialog?.kind === "import" && (
        <ImportJsonDialog
          cwd={cwd}
          scopes={data.scopes}
          onClose={() => setDialog(null)}
          onImported={(listing, added) => {
            setDialog(null);
            resource.set(listing);
            toast(m("importedCount", { count: added.length, names: added.join(", ") }));
          }}
        />
      )}

      {dialog?.kind === "review" && (
        <ApprovalReviewDialog
          source={dialog.source}
          home={home}
          onClose={() => setDialog(null)}
          onDecide={(decision) => decideApproval(dialog.serverName, decision, dialog.source)}
        />
      )}
    </div>
  );
}
