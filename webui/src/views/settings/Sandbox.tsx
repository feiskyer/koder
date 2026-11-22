// Effective sandbox policy, per-scope overrides, backend availability and file sources.

import { type ReactNode, useState } from "react";
import { http } from "../../core/http";
import { navigate } from "../../core/router";
import { defineMessages, useLang } from "../../i18n";
import {
  attempt,
  Badge,
  Button,
  Empty,
  ListInput,
  Page,
  Row,
  Section,
  Segmented,
  Select,
  Toggle,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";
import "../../styles/settings-core.css";

const m = defineMessages(
  {
    title: "Sandbox",
    lead: "Isolate shell commands and restrict filesystem or network access. Koder merges managed, local, project and user settings before each shell command.",
    loading: "Reading sandbox configuration…",
    retry: "Try again",
    saved: "Saved",
    openFiles: "Open Files",
    summaryTitle: "Effective policy",
    summaryNote: "The resolved sandbox state for this project.",
    policyLockedTitle: "Locked by managed policy",
    policyLockedBody: "Managed settings in `{path}` lock sandbox policy controls on this machine.",
    partialLockBody: "Some sandbox keys are set by `{path}` and cannot be overridden.",
    resolveErrorTitle: "Sandbox configuration could not be resolved",
    status: "Status",
    enabled: "Enabled",
    disabled: "Disabled",
    backend: "Backend",
    available: "available",
    unavailable: "unavailable",
    selected: "selected",
    sourcesLabel: "Active sources",
    defaultSource: "Built-in defaults",
    platform: "Platform",
    platformUnsupported: "platform unsupported",
    enforcement: "Network enforcement",
    networkEnforcementNote: "Network: {network} · Domains: {domain}",
    dependencyErrors: "Dependency issues",
    editTitle: "Edit scope",
    editNote: "Choose which settings file to edit. Local overrides project; project overrides user; managed overrides all.",
    scope: "Settings scope",
    user: "User",
    project: "Project",
    local: "Local",
    managed: "Managed",
    inherited: "Inherited",
    fileDamaged: "Cannot read `{path}`: {error}. Repair it under Files.",
    coreTitle: "Runtime and backend",
    commandsTitle: "Commands and filesystem",
    networkTitle: "Network",
    networkUnenforced: "The active backend does not enforce all network or domain rules ({network} / {domain}); values are still saved.",
    lockedPolicy: "locked by policy",
    lockedVersion: "v1 policy",
    lockedPolicyNote: "Locked by managed policy.",
    lockedVersionNote: "Controlled by `sandbox.network` under version 1 policy; edit in Files.",
    reset: "Reset",
    setInScope: "set in {scope}",
    overriddenBy: "Overridden by {scope} ({path}). Effective: {value}",
    inheritedFrom: "Inherited from {scopes}.",
    inheritedWithValue: "Inherited from {scopes}: {value}",
    mergedWith: "Combined with {scopes}. Effective: {value}",
    none: "none",
    extraTitle: "Additional sandbox options",
    extraNote: "Advanced options such as `version`, `network`, `filesystem`, container, manifest or provider settings are shown read-only here and edited in Files.",
    noExtra: "No additional container, filesystem, network v1 or provider options are configured. Add them directly in `settings.json` under Files when needed.",
    backendsTitle: "Backends",
    backendsNote: "Availability detected on this machine.",
    noBackends: "No backend status was reported.",
    sourcesTitle: "Configuration sources",
    sourcesNote: "Read from top to bottom; the first file that sets a key wins, except `excludedCommands` which is merged across all files.",
    exists: "active",
    missing: "not created",
    damaged: "damaged",
    keysCount: "{count} keys",
    key_enabled_label: "Enable sandbox",
    key_enabled_hint: "Run shell commands inside the selected sandbox backend. Automatically pairs `mode`.",
    key_mode_label: "Sandbox mode",
    key_mode_hint: "Controls write access inside the sandbox. Changing mode updates `enabled` to match.",
    key_backend_label: "Sandbox backend",
    key_backend_hint: "Execution engine used to isolate shell commands.",
    key_executionMode_label: "Execution mode",
    key_executionMode_hint: "Whether commands run inside a persistent workspace session or per-shell execution.",
    key_autoAllowBashIfSandboxed_label: "Auto-allow Bash when sandboxed",
    key_autoAllowBashIfSandboxed_hint: "Skip approval prompts for shell commands while the sandbox is active.",
    key_excludedCommands_label: "Excluded commands",
    key_excludedCommands_hint: "Command prefixes that bypass the sandbox. Merged across every settings file.",
    key_excludedCommands_ph: "git, docker…",
    key_protectedPaths_label: "Protected paths",
    key_protectedPaths_hint: "Paths guarded from modification inside the sandbox.",
    key_protectedPaths_ph: ".git, .env…",
    key_denyWrite_label: "Write-denied paths",
    key_denyWrite_hint: "Paths the sandbox write check explicitly blocks from modification.",
    key_denyWrite_ph: "/etc, ~/.ssh…",
    key_networkAccess_label: "Allow network access",
    key_networkAccess_hint: "Permit outbound network connections from sandboxed commands.",
    key_allowedDomains_label: "Allowed domains",
    key_allowedDomains_hint: "Domains allowed when network access is restricted.",
    key_allowedDomains_ph: "registry.npmjs.org",
    key_deniedDomains_label: "Denied domains",
    key_deniedDomains_hint: "Domains blocked from sandboxed commands.",
    key_deniedDomains_ph: "example.com",
    mode_read_only: "Read only (read-only)",
    mode_workspace_write: "Workspace write (workspace-write)",
    mode_danger_full_access: "Full access / off (danger-full-access)",
    exec_workspace: "Workspace",
    exec_shell: "Shell",
    backendUnavailableSuffix: "{id} (unavailable)",
  },
  {
    title: "沙箱",
    lead: "隔离 shell 命令并限制文件系统或网络访问。Koder 会在每次执行 shell 命令前合并受管、本地、项目与用户设置。",
    loading: "正在读取沙箱配置…",
    retry: "重试",
    saved: "已保存",
    openFiles: "打开文件",
    summaryTitle: "当前生效策略",
    summaryNote: "此项目最终解析出的沙箱状态。",
    policyLockedTitle: "已被受管策略锁定",
    policyLockedBody: "`{path}` 中的受管设置锁定了此设备上的沙箱策略控件。",
    partialLockBody: "部分沙箱配置项由 `{path}` 设定，无法被覆盖。",
    resolveErrorTitle: "无法解析沙箱配置",
    status: "状态",
    enabled: "已启用",
    disabled: "已关闭",
    backend: "后端",
    available: "可用",
    unavailable: "不可用",
    selected: "当前选用",
    sourcesLabel: "生效来源",
    defaultSource: "内置默认",
    platform: "平台",
    platformUnsupported: "平台不支持",
    enforcement: "网络强制执行",
    networkEnforcementNote: "网络：{network} · 域名：{domain}",
    dependencyErrors: "依赖问题",
    editTitle: "编辑范围",
    editNote: "选择要修改的设置文件。本地覆盖项目，项目覆盖用户，受管策略覆盖全部。",
    scope: "设置范围",
    user: "用户",
    project: "项目",
    local: "本地",
    managed: "受管",
    inherited: "继承",
    fileDamaged: "无法读取 `{path}`：{error}。请在“文件”中修复。",
    coreTitle: "运行时与后端",
    commandsTitle: "命令与文件系统",
    networkTitle: "网络",
    networkUnenforced: "当前后端不会强制执行全部网络或域名规则（{network} / {domain}），但配置仍会被保存。",
    lockedPolicy: "受管策略锁定",
    lockedVersion: "v1 策略",
    lockedPolicyNote: "已被受管策略锁定。",
    lockedVersionNote: "版本 1 策略下由 `sandbox.network` 控制；请在“文件”中编辑。",
    reset: "恢复继承",
    setInScope: "设于{scope}",
    overriddenBy: "被{scope}（{path}）覆盖。生效值：{value}",
    inheritedFrom: "继承自{scopes}。",
    inheritedWithValue: "继承自{scopes}：{value}",
    mergedWith: "与{scopes}合并。生效值：{value}",
    none: "无",
    extraTitle: "其他沙箱选项",
    extraNote: "`version`、`network`、`filesystem`、容器、清单或供应商专属选项在此只读显示，可在“文件”中编辑。",
    noExtra: "未配置额外的容器、文件系统、v1 网络或供应商选项。需要时可在“文件”中直接编辑 `settings.json`。",
    backendsTitle: "可用后端",
    backendsNote: "本机检测到的各沙箱后端状态。",
    noBackends: "未报告后端状态。",
    sourcesTitle: "配置来源",
    sourcesNote: "按从上到下的优先级读取；除 `excludedCommands` 合并所有文件外，其余键以最先定义者为准。",
    exists: "已存在",
    missing: "未创建",
    damaged: "已损坏",
    keysCount: "{count} 项",
    key_enabled_label: "启用沙箱",
    key_enabled_hint: "在选定的沙箱后端中运行 shell 命令，会自动同步 `mode`。",
    key_mode_label: "沙箱模式",
    key_mode_hint: "控制沙箱内的写入权限。更改模式会同步更新 `enabled`。",
    key_backend_label: "沙箱后端",
    key_backend_hint: "用于隔离 shell 命令的执行引擎。",
    key_executionMode_label: "执行模式",
    key_executionMode_hint: "命令是在持久工作区会话中运行，还是按单次 shell 执行。",
    key_autoAllowBashIfSandboxed_label: "沙箱中自动允许 Bash",
    key_autoAllowBashIfSandboxed_hint: "启用沙箱时跳过 shell 命令的审批提示。",
    key_excludedCommands_label: "排除的命令",
    key_excludedCommands_hint: "绕过沙箱直接运行的命令前缀，会合并所有设置文件中的条目。",
    key_excludedCommands_ph: "git、docker…",
    key_protectedPaths_label: "受保护路径",
    key_protectedPaths_hint: "沙箱内防止被修改的路径。",
    key_protectedPaths_ph: ".git、.env…",
    key_denyWrite_label: "禁止写入路径",
    key_denyWrite_hint: "沙箱写入检查明确阻止修改的路径。",
    key_denyWrite_ph: "/etc、~/.ssh…",
    key_networkAccess_label: "允许网络访问",
    key_networkAccess_hint: "允许沙箱内的命令发起出站网络连接。",
    key_allowedDomains_label: "允许的域名",
    key_allowedDomains_hint: "限制网络访问时允许连接的域名。",
    key_allowedDomains_ph: "registry.npmjs.org",
    key_deniedDomains_label: "禁止的域名",
    key_deniedDomains_hint: "禁止沙箱内命令访问的域名。",
    key_deniedDomains_ph: "example.com",
    mode_read_only: "只读 (read-only)",
    mode_workspace_write: "工作区可写 (workspace-write)",
    mode_danger_full_access: "完全访问 / 关闭 (danger-full-access)",
    exec_workspace: "工作区",
    exec_shell: "Shell",
    backendUnavailableSuffix: "{id}（不可用）",
  },
);

type EditableScope = "user" | "project" | "local";
type SourceScope = "managed" | "local" | "project" | "inherited" | "user";

interface SandboxState {
  enabled: boolean;
  mode: string;
  backend: string;
  backend_available: boolean;
  backend_reason: string;
  network_enforcement: string;
  domain_enforcement: string;
  platform: string;
  platform_supported: boolean;
  platform_enabled: boolean;
  dependency_errors: string[];
  version: number | null;
}

interface SandboxSource {
  scope: SourceScope;
  path: string;
  exists: boolean;
  error: string | null;
  sandbox: Record<string, unknown> | null;
}

interface SandboxKey {
  key: string;
  type: "boolean" | "list" | "enum";
  options: string[] | null;
  merge: "union" | "first";
  default: unknown;
  value: unknown;
  origins: { scope: SourceScope; path: string }[];
  lock: "policy" | "version" | null;
}

interface SandboxBackendStatus {
  id: string;
  selected: boolean;
  available: boolean;
  reason: string;
  setup_hint: string | null;
}

interface SandboxData {
  cwd: string;
  error: string | null;
  state: SandboxState | null;
  policy_locked: boolean;
  sources: SandboxSource[];
  keys: SandboxKey[];
  backends: SandboxBackendStatus[];
}

const CORE_KEYS = ["enabled", "mode", "backend", "executionMode", "autoAllowBashIfSandboxed"] as const;
const COMMAND_FS_KEYS = ["excludedCommands", "protectedPaths", "denyWrite"] as const;
const NETWORK_KEYS = ["networkAccess", "allowedDomains", "deniedDomains"] as const;
const EDITABLE_KEY_SET = new Set<string>([...CORE_KEYS, ...COMMAND_FS_KEYS, ...NETWORK_KEYS]);

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const scopeLabel = (scope: SourceScope) => m(scope);

function formatValue(value: unknown): string {
  if (Array.isArray(value)) return value.length ? value.join(", ") : m("none");
  if (typeof value === "boolean") return value ? m("enabled") : m("disabled");
  if (value === null || value === undefined) return m("none");
  return String(value);
}

/** Replace masked secret markers with bullets before formatting read-only extra JSON. */
function redactForDisplay(value: unknown): unknown {
  if (value && typeof value === "object") {
    if (!Array.isArray(value)) {
      const record = value as Record<string, unknown>;
      if (record.$secret === true && record.set === true && Object.keys(record).length === 2) {
        return "••••••••";
      }
      const next: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(record)) {
        next[k] = redactForDisplay(v);
      }
      return next;
    }
    return value.map(redactForDisplay);
  }
  return value;
}

function keyLabel(key: string): string {
  switch (key) {
    case "enabled":
      return m("key_enabled_label");
    case "mode":
      return m("key_mode_label");
    case "backend":
      return m("key_backend_label");
    case "executionMode":
      return m("key_executionMode_label");
    case "autoAllowBashIfSandboxed":
      return m("key_autoAllowBashIfSandboxed_label");
    case "excludedCommands":
      return m("key_excludedCommands_label");
    case "protectedPaths":
      return m("key_protectedPaths_label");
    case "denyWrite":
      return m("key_denyWrite_label");
    case "networkAccess":
      return m("key_networkAccess_label");
    case "allowedDomains":
      return m("key_allowedDomains_label");
    case "deniedDomains":
      return m("key_deniedDomains_label");
    default:
      return key;
  }
}

function keyHint(key: string): string | undefined {
  switch (key) {
    case "enabled":
      return m("key_enabled_hint");
    case "mode":
      return m("key_mode_hint");
    case "backend":
      return m("key_backend_hint");
    case "executionMode":
      return m("key_executionMode_hint");
    case "autoAllowBashIfSandboxed":
      return m("key_autoAllowBashIfSandboxed_hint");
    case "excludedCommands":
      return m("key_excludedCommands_hint");
    case "protectedPaths":
      return m("key_protectedPaths_hint");
    case "denyWrite":
      return m("key_denyWrite_hint");
    case "networkAccess":
      return m("key_networkAccess_hint");
    case "allowedDomains":
      return m("key_allowedDomains_hint");
    case "deniedDomains":
      return m("key_deniedDomains_hint");
    default:
      return undefined;
  }
}

function listPlaceholder(key: string): string | undefined {
  switch (key) {
    case "excludedCommands":
      return m("key_excludedCommands_ph");
    case "protectedPaths":
      return m("key_protectedPaths_ph");
    case "denyWrite":
      return m("key_denyWrite_ph");
    case "allowedDomains":
      return m("key_allowedDomains_ph");
    case "deniedDomains":
      return m("key_deniedDomains_ph");
    default:
      return undefined;
  }
}

function optionLabel(key: string, option: string, backends: Map<string, SandboxBackendStatus>): string {
  if (key === "mode") {
    if (option === "read-only") return m("mode_read_only");
    if (option === "workspace-write") return m("mode_workspace_write");
    if (option === "danger-full-access") return m("mode_danger_full_access");
    return option;
  }
  if (key === "executionMode") {
    if (option === "workspace") return m("exec_workspace");
    if (option === "shell") return m("exec_shell");
    return option;
  }
  if (key === "backend") {
    const status = backends.get(option);
    if (status && !status.available) return m("backendUnavailableSuffix", { id: option });
    return option;
  }
  return option;
}

export function Sandbox({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<SandboxData>("/api/sandbox", { cwd }),
    `sandbox:${cwd ?? ""}`,
  );
  const [scope, setScope] = useState<EditableScope>("user");

  const editableScopes: EditableScope[] = cwd ? ["user", "project", "local"] : ["user"];
  const activeScope: EditableScope = editableScopes.includes(scope) ? scope : "user";
  const openFiles = () => navigate("/settings/files");

  if (!resource.data) {
    return (
      <div className="sc-page">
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
  const state = data.state;
  const visibleSources = data.sources.filter(
    (source) => cwd || source.scope === "managed" || source.scope === "user",
  );
  const managedSource = data.sources.find((source) => source.scope === "managed");
  const selectedSource = data.sources.find((source) => source.scope === activeScope);
  const selectedSandbox = selectedSource?.sandbox ?? null;
  const selectedDamaged = Boolean(selectedSource?.error);

  const keyMap = new Map(data.keys.map((item) => [item.key, item]));
  const backendMap = new Map(data.backends.map((item) => [item.id, item]));

  const contributingScopes = Array.from(
    new Set(data.keys.flatMap((item) => item.origins.map((origin) => origin.scope))),
  );
  const hasPartialPolicyLock = !data.policy_locked && data.keys.some((item) => item.lock === "policy");

  const patch = async (body: { set?: Record<string, unknown>; unset?: string[] }) => {
    const ok = await attempt(async () => {
      const next = await http.patch<SandboxData>("/api/sandbox", {
        cwd,
        scope: activeScope,
        ...body,
      });
      resource.set(next);
    }, m("saved"));
    if (!ok) await resource.reload();
  };

  const renderKeyRow = (keyName: string) => {
    const info = keyMap.get(keyName);
    if (!info) return null;

    const hasOwn =
      selectedSandbox !== null && Object.prototype.hasOwnProperty.call(selectedSandbox, info.key);
    const ownValue = hasOwn ? selectedSandbox[info.key] : undefined;
    const locked = info.lock !== null;
    const disabled = locked || selectedDamaged;

    let note: ReactNode;
    if (info.lock === "policy") {
      note = m("lockedPolicyNote");
    } else if (info.lock === "version") {
      note = inlineCode(m("lockedVersionNote"));
    } else if (hasOwn) {
      if (info.merge === "first" && info.origins.length > 0 && info.origins[0].scope !== activeScope) {
        note = m("overriddenBy", {
          scope: scopeLabel(info.origins[0].scope),
          path: tilde(info.origins[0].path, home),
          value: formatValue(info.value),
        });
      } else if (info.merge === "union") {
        const otherScopes = Array.from(
          new Set(info.origins.map((origin) => origin.scope).filter((s) => s !== activeScope)),
        );
        if (otherScopes.length > 0) {
          note = m("mergedWith", {
            scopes: otherScopes.map(scopeLabel).join(", "),
            value: formatValue(info.value),
          });
        }
      }
    } else if (info.origins.length > 0) {
      const originScopes = Array.from(new Set(info.origins.map((origin) => scopeLabel(origin.scope)))).join(
        ", ",
      );
      note =
        info.type === "list"
          ? m("inheritedWithValue", { scopes: originScopes, value: formatValue(info.value) })
          : m("inheritedFrom", { scopes: originScopes });
    }

    const labelNode = (
      <span className="sc-inline">
        <span>{keyLabel(info.key)}</span>
        {info.lock === "policy" && <Badge tone="warn">{m("lockedPolicy")}</Badge>}
        {info.lock === "version" && <Badge tone="live">{m("lockedVersion")}</Badge>}
        {!info.lock && hasOwn && (
          <Badge tone="plain">{m("setInScope", { scope: scopeLabel(activeScope) })}</Badge>
        )}
      </span>
    );

    const resetBtn =
      hasOwn && !disabled ? (
        <Button kind="quiet" onClick={() => patch({ unset: [info.key] })}>
          {m("reset")}
        </Button>
      ) : null;

    if (info.type === "boolean") {
      const checked = hasOwn ? Boolean(ownValue) : Boolean(info.value ?? info.default);
      return (
        <Row
          key={info.key}
          label={labelNode}
          hint={keyHint(info.key) ? inlineCode(keyHint(info.key)!) : undefined}
          code={`sandbox.${info.key}`}
          note={note}
        >
          <span className="sc-inline-end">
            {resetBtn}
            <Toggle
              checked={checked}
              disabled={disabled}
              label={keyLabel(info.key)}
              onChange={(next) => void patch({ set: { [info.key]: next } })}
            />
          </span>
        </Row>
      );
    }

    if (info.type === "enum") {
      const rawValue = hasOwn ? String(ownValue ?? "") : String(info.value ?? info.default ?? "");
      const baseOptions = (info.options ?? []).map((opt) => ({
        value: opt,
        label: optionLabel(info.key, opt, backendMap),
      }));
      const options =
        rawValue && !baseOptions.some((opt) => opt.value === rawValue)
          ? [...baseOptions, { value: rawValue, label: rawValue }]
          : baseOptions;
      const useSegmented = info.key === "executionMode" && options.length <= 3;
      return (
        <Row
          key={info.key}
          label={labelNode}
          hint={keyHint(info.key) ? inlineCode(keyHint(info.key)!) : undefined}
          code={`sandbox.${info.key}`}
          note={note}
        >
          <span className="sc-inline-end">
            {useSegmented ? (
              <Segmented
                value={rawValue}
                options={options}
                disabled={disabled}
                label={keyLabel(info.key)}
                onChange={(next) => void patch({ set: { [info.key]: next } })}
              />
            ) : (
              <Select
                value={rawValue}
                options={options}
                disabled={disabled}
                label={keyLabel(info.key)}
                onChange={(next) => void patch({ set: { [info.key]: next } })}
              />
            )}
            {resetBtn}
          </span>
        </Row>
      );
    }

    const listValue = hasOwn && Array.isArray(ownValue) ? ownValue.map(String) : [];
    return (
      <Row
        key={info.key}
        label={labelNode}
        hint={keyHint(info.key) ? inlineCode(keyHint(info.key)!) : undefined}
        code={`sandbox.${info.key}`}
        note={note}
        stack
      >
        <ListInput
          value={listValue}
          disabled={disabled}
          label={keyLabel(info.key)}
          placeholder={listPlaceholder(info.key)}
          onChange={(next) => void patch({ set: { [info.key]: next } })}
        />
        {resetBtn}
      </Row>
    );
  };

  // Extra sandbox keys (version 1 network block, filesystem, container, providers, manifest, etc.)
  const extraBySource = visibleSources
    .map((source) => {
      if (!source.sandbox) return null;
      const entries = Object.entries(source.sandbox).filter(([k]) => !EDITABLE_KEY_SET.has(k));
      if (entries.length === 0) return null;
      return {
        source,
        extra: Object.fromEntries(entries.map(([k, v]) => [k, redactForDisplay(v)])),
      };
    })
    .filter((item): item is { source: SandboxSource; extra: Record<string, unknown> } => item !== null);

  const networkUnenforced =
    state !== null &&
    (state.network_enforcement !== "enforced" || state.domain_enforcement !== "enforced");

  return (
    <div className="sc-page">
      <Page title={m("title")} lead={m("lead")}>
        {data.policy_locked && (
          <div className="sc-banner" data-tone="warn">
            <div className="sc-banner-head">
              <span>{m("policyLockedTitle")}</span>
              <Badge tone="warn">{m("lockedPolicy")}</Badge>
            </div>
            <div className="sc-banner-body">
              {inlineCode(
                m("policyLockedBody", { path: tilde(managedSource?.path ?? "", home) }),
              )}
            </div>
          </div>
        )}

        {hasPartialPolicyLock && managedSource && (
          <div className="sc-banner" data-tone="live">
            <div className="sc-banner-body">
              {inlineCode(m("partialLockBody", { path: tilde(managedSource.path, home) }))}
            </div>
          </div>
        )}

        {data.error && (
          <div className="sc-banner" data-tone="warn">
            <div className="sc-banner-head">{m("resolveErrorTitle")}</div>
            <div className="sc-banner-body">{data.error}</div>
            <div className="sc-banner-actions">
              <Button onClick={openFiles}>{m("openFiles")}</Button>
            </div>
          </div>
        )}

        {state && (
          <Section title={m("summaryTitle")} note={m("summaryNote")}>
            <div className="sc-facts">
              <div className="sc-fact">
                <span className="sc-fact-label">{m("status")}</span>
                <span className="sc-fact-value">
                  <Badge tone={state.enabled ? "live" : "off"}>
                    {state.enabled ? m("enabled") : m("disabled")}
                  </Badge>
                  <Badge>{state.mode}</Badge>
                  {state.version !== null && <Badge>v{state.version}</Badge>}
                  {data.policy_locked && <Badge tone="warn">{m("lockedPolicy")}</Badge>}
                </span>
              </div>
              <div className="sc-fact">
                <span className="sc-fact-label">{m("backend")}</span>
                <span className="sc-fact-value">
                  <code className="mono">{state.backend}</code>
                  <Badge tone={state.backend_available ? "plain" : "warn"}>
                    {state.backend_available ? m("available") : m("unavailable")}
                  </Badge>
                  {state.backend_reason && <span className="sc-muted">{state.backend_reason}</span>}
                </span>
              </div>
              <div className="sc-fact">
                <span className="sc-fact-label">{m("sourcesLabel")}</span>
                <span className="sc-fact-value">
                  {contributingScopes.length > 0 ? (
                    contributingScopes.map((item) => (
                      <Badge key={item} tone={item === "managed" ? "warn" : "plain"}>
                        {scopeLabel(item)}
                      </Badge>
                    ))
                  ) : (
                    <span className="quiet">{m("defaultSource")}</span>
                  )}
                </span>
              </div>
              <div className="sc-fact">
                <span className="sc-fact-label">{m("platform")}</span>
                <span className="sc-fact-value">
                  <code className="mono">{state.platform}</code>
                  {!state.platform_supported && (
                    <Badge tone="warn">{m("platformUnsupported")}</Badge>
                  )}
                </span>
              </div>
              <div className="sc-fact">
                <span className="sc-fact-label">{m("enforcement")}</span>
                <span className="sc-fact-value">
                  <span className="sc-code-inline">
                    {m("networkEnforcementNote", {
                      network: state.network_enforcement,
                      domain: state.domain_enforcement,
                    })}
                  </span>
                </span>
              </div>
              {state.dependency_errors.length > 0 && (
                <div className="sc-fact">
                  <span className="sc-fact-label">{m("dependencyErrors")}</span>
                  <span className="sc-fact-value">
                    <span className="inline-error">{state.dependency_errors.join("; ")}</span>
                  </span>
                </div>
              )}
            </div>
          </Section>
        )}

        <Section title={m("editTitle")} note={m("editNote")}>
          <Row
            label={m("scope")}
            hint={
              selectedSource ? (
                <span className="mono">{tilde(selectedSource.path, home)}</span>
              ) : undefined
            }
          >
            {editableScopes.length > 1 ? (
              <Segmented<EditableScope>
                value={activeScope}
                label={m("scope")}
                options={editableScopes.map((item) => ({ value: item, label: scopeLabel(item) }))}
                onChange={setScope}
              />
            ) : (
              <Badge>{scopeLabel("user")}</Badge>
            )}
          </Row>
          {selectedSource?.error && (
            <div className="sc-banner sc-margin-top" data-tone="warn">
              <div className="sc-banner-body">
                {inlineCode(
                  m("fileDamaged", {
                    path: tilde(selectedSource.path, home),
                    error: selectedSource.error,
                  }),
                )}
              </div>
              <div className="sc-banner-actions">
                <Button onClick={openFiles}>{m("openFiles")}</Button>
              </div>
            </div>
          )}
        </Section>

        <Section title={m("coreTitle")}>
          {CORE_KEYS.map(renderKeyRow)}
        </Section>

        <Section title={m("commandsTitle")}>
          {COMMAND_FS_KEYS.map(renderKeyRow)}
        </Section>

        <Section
          title={m("networkTitle")}
          note={
            networkUnenforced && state
              ? m("networkUnenforced", {
                  network: state.network_enforcement,
                  domain: state.domain_enforcement,
                })
              : undefined
          }
        >
          {NETWORK_KEYS.map(renderKeyRow)}
        </Section>

        <Section
          title={m("extraTitle")}
          note={inlineCode(m("extraNote"))}
          actions={<Button onClick={openFiles}>{m("openFiles")}</Button>}
        >
          {extraBySource.length === 0 ? (
            <Empty>{inlineCode(m("noExtra"))}</Empty>
          ) : (
            <div className="sc-stack sc-gap-top">
              {extraBySource.map(({ source, extra }) => (
                <div key={`${source.scope}:${source.path}`}>
                  <div className="sc-subhead">
                    <span className="sc-subhead-title">{scopeLabel(source.scope)}</span>
                    <span className="sc-subhead-path">{tilde(source.path, home)}</span>
                  </div>
                  <pre className="sc-code-block">{JSON.stringify(extra, null, 2)}</pre>
                </div>
              ))}
            </div>
          )}
        </Section>

        <Section title={m("backendsTitle")} note={m("backendsNote")}>
          {data.backends.length === 0 ? (
            <Empty>{m("noBackends")}</Empty>
          ) : (
            <div className="items">
              {data.backends.map((item) => (
                <div className="item" key={item.id}>
                  <div className="item-main">
                    <div className="item-title" data-mono>
                      <span>{item.id}</span>
                      {item.selected && <Badge tone="live">{m("selected")}</Badge>}
                      <Badge tone={item.available ? "plain" : "off"}>
                        {item.available ? m("available") : m("unavailable")}
                      </Badge>
                    </div>
                    {item.reason && <div className="item-detail">{item.reason}</div>}
                    {!item.available && item.setup_hint && (
                      <div className="sc-muted">{item.setup_hint}</div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Section>

        <Section title={m("sourcesTitle")} note={inlineCode(m("sourcesNote"))}>
          <div className="items">
            {visibleSources.map((source) => {
              const keyCount = source.sandbox ? Object.keys(source.sandbox).length : 0;
              return (
                <div className="item" key={`${source.scope}:${source.path}`}>
                  <div className="item-main">
                    <div className="item-title">
                      <span>{scopeLabel(source.scope)}</span>
                      <Badge
                        tone={source.error ? "warn" : source.exists ? "plain" : "off"}
                      >
                        {source.error ? m("damaged") : source.exists ? m("exists") : m("missing")}
                      </Badge>
                      {keyCount > 0 && <Badge>{m("keysCount", { count: keyCount })}</Badge>}
                    </div>
                    <div className="item-meta" title={source.path}>
                      {tilde(source.path, home)}
                    </div>
                    {source.error && <div className="inline-error">{source.error}</div>}
                  </div>
                  {source.error && (
                    <div className="item-actions">
                      <Button onClick={openFiles}>{m("openFiles")}</Button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </Section>
      </Page>
    </div>
  );
}
