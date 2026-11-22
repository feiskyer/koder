// Lifecycle hooks across settings scopes, global disable switches, and project hook approval.

import { useState } from "react";
import { errorText, http, withQuery } from "../../core/http";
import { navigate } from "../../core/router";
import { defineMessages, useLang } from "../../i18n";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Field,
  Page,
  Row,
  Section,
  Segmented,
  Select,
  TextArea,
  TextInput,
  Toggle,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";
import "../../styles/settings-core.css";

const m = defineMessages(
  {
    title: "Hooks",
    lead: "Commands, webhooks or prompts Koder runs at lifecycle events. Edits apply immediately to running sessions.",
    loading: "Reading hooks…",
    retry: "Try again",
    saved: "Saved",
    openFiles: "Open Files",
    disableTitle: "Disable all hooks",
    disableNote: "When enabled in any active settings file, Koder skips running hooks.",
    managedDisabledTitle: "All hooks are disabled by managed policy",
    managedDisabledBody: "`{path}` sets `disableAllHooks: true`, so hooks will not run on this machine.",
    approvalTitle: "Project hook approval",
    approvalNeeded: "approval required",
    approvalGranted: "approved",
    approvalApprove: "Approve project hooks",
    approvalRevoke: "Revoke approval",
    approvalApprovedToast: "Project hooks approved",
    approvalRevokedToast: "Project hook approval revoked",
    confirmRevokeApproval: "Revoke approval for this project's hooks? They will stop running until approved again.",
    approvalProject: "Project: `{path}`",
    approvalDigest: "Digest: `{digest}`",
    approvalInspect: "Review exact project hooks payload",
    approvalHint: "Project hooks do not run until you review and approve their exact content.",
    fileDamagedTitle: "{scope} settings file cannot be read",
    eventsTitle: "Lifecycle events",
    eventsNote: "Hooks run in response to each event. Add, edit or remove hooks in editable settings files.",
    addHook: "Add hook",
    addShort: "Add",
    viewFilter: "Events shown",
    allEvents: "All ({count})",
    configuredEvents: "Configured ({count})",
    scopeFilter: "Scope filter",
    all: "All",
    user: "User",
    project: "Project",
    local: "Local",
    managed: "Managed",
    readonly: "read-only",
    matches: "matches {kind}",
    noMatcher: "no matcher",
    matcherAny: "*",
    timeoutSec: "{seconds}s",
    edit: "Edit",
    remove: "Remove",
    confirmRemoveHook: "Remove this {type} hook from {event} ({scope})?",
    hookAdded: "Hook added",
    hookUpdated: "Hook updated",
    hookRemoved: "Hook removed",
    noConfigured: "No hooks are configured for this filter yet. Add a hook to run a command, webhook or prompt on an event.",
    unknownEventsTitle: "Unknown event names",
    unknownEventsNote: "These event keys are not recognized by Koder (event names are case-sensitive) and will not fire. Remove them to clean up the file.",
    unknownBadge: "unknown event",
    dialogAddTitle: "Add hook",
    dialogEditTitle: "Edit hook",
    fieldScope: "Scope",
    fieldEvent: "Event",
    fieldMatcher: "Matcher (optional)",
    fieldMatcherHint: "Regular expression tested against the event's `{kind}` value. Leave empty to match all.",
    fieldMatcherNone: "This event has no matcher target; leave empty so the hook can run.",
    fieldType: "Hook type",
    type_command: "Command",
    type_http: "HTTP",
    type_prompt: "Prompt",
    type_agent: "Agent",
    fieldCommand: "Shell command",
    fieldCommandPlaceholder: "echo \"$HOOK_INPUT\"",
    fieldUrl: "Webhook URL",
    fieldUrlPlaceholder: "https://example.com/hook",
    fieldUrlHint: "Must start with `http://` or `https://`.",
    fieldPrompt: "Prompt",
    fieldPromptPlaceholder: "Review the tool input and return JSON…",
    fieldTimeout: "Timeout (seconds, optional)",
    fieldTimeoutHint: "Positive number of seconds. Leave empty for the default timeout.",
    invalidTimeout: "Timeout must be a positive number of seconds.",
    cancel: "Cancel",
    saveAdd: "Add hook",
    saveEdit: "Save changes",
    hookCount: "{count}",
  },
  {
    title: "钩子",
    lead: "在生命周期事件触发时运行的命令、Webhook 或提示词。更改会立即对运行中的会话生效。",
    loading: "正在读取钩子配置…",
    retry: "重试",
    saved: "已保存",
    openFiles: "打开文件",
    disableTitle: "禁用全部钩子",
    disableNote: "只要任一生效设置文件开启此项，Koder 就会跳过所有钩子。",
    managedDisabledTitle: "受管策略已禁用全部钩子",
    managedDisabledBody: "`{path}` 设置了 `disableAllHooks: true`，因此本机不会运行任何钩子。",
    approvalTitle: "项目钩子审批",
    approvalNeeded: "需要审批",
    approvalGranted: "已批准",
    approvalApprove: "批准项目钩子",
    approvalRevoke: "撤销批准",
    approvalApprovedToast: "已批准项目钩子",
    approvalRevokedToast: "已撤销项目钩子批准",
    confirmRevokeApproval: "要撤销此项目钩子的批准吗？在重新批准之前它们将不会运行。",
    approvalProject: "项目：`{path}`",
    approvalDigest: "摘要：`{digest}`",
    approvalInspect: "查看待审批的项目钩子完整内容",
    approvalHint: "项目钩子必须经你审阅并批准其确切内容后才会运行。",
    fileDamagedTitle: "无法读取{scope}设置文件",
    eventsTitle: "生命周期事件",
    eventsNote: "每个事件触发时执行对应的钩子。可在可编辑的设置文件中添加、编辑或删除钩子。",
    addHook: "添加钩子",
    addShort: "添加",
    viewFilter: "显示的事件",
    allEvents: "全部（{count}）",
    configuredEvents: "已配置（{count}）",
    scopeFilter: "范围筛选",
    all: "全部",
    user: "用户",
    project: "项目",
    local: "本地",
    managed: "受管",
    readonly: "只读",
    matches: "匹配 {kind}",
    noMatcher: "无匹配器",
    matcherAny: "*",
    timeoutSec: "{seconds}秒",
    edit: "编辑",
    remove: "删除",
    confirmRemoveHook: "要从 {event}（{scope}）中删除这条 {type} 钩子吗？",
    hookAdded: "已添加钩子",
    hookUpdated: "已更新钩子",
    hookRemoved: "已删除钩子",
    noConfigured: "当前筛选条件下还没有已配置的钩子。添加一条钩子以在事件发生时运行命令、Webhook 或提示词。",
    unknownEventsTitle: "未知事件名称",
    unknownEventsNote: "以下事件名称不被 Koder 识别（事件名区分大小写），不会触发。可将其删除以清理文件。",
    unknownBadge: "未知事件",
    dialogAddTitle: "添加钩子",
    dialogEditTitle: "编辑钩子",
    fieldScope: "范围",
    fieldEvent: "事件",
    fieldMatcher: "匹配器（可选）",
    fieldMatcherHint: "用于匹配此事件的 `{kind}` 值的正则表达式。留空表示匹配全部。",
    fieldMatcherNone: "此事件没有匹配目标；请留空以使钩子正常运行。",
    fieldType: "钩子类型",
    type_command: "命令",
    type_http: "HTTP",
    type_prompt: "提示词",
    type_agent: "代理",
    fieldCommand: "Shell 命令",
    fieldCommandPlaceholder: "echo \"$HOOK_INPUT\"",
    fieldUrl: "Webhook 地址",
    fieldUrlPlaceholder: "https://example.com/hook",
    fieldUrlHint: "必须以 `http://` 或 `https://` 开头。",
    fieldPrompt: "提示词",
    fieldPromptPlaceholder: "检查工具输入并返回 JSON…",
    fieldTimeout: "超时时间（秒，可选）",
    fieldTimeoutHint: "大于 0 的秒数，留空则使用默认超时。",
    invalidTimeout: "超时时间必须是大于 0 的数字。",
    cancel: "取消",
    saveAdd: "添加钩子",
    saveEdit: "保存更改",
    hookCount: "{count}",
  },
);

const EVENT_ZH: Record<string, string> = {
  PreToolUse: "每次工具调用前触发。",
  PostToolUse: "每次工具调用完成后触发。",
  PostToolUseFailure: "工具调用抛出错误时触发。",
  PermissionRequest: "受保护的工具调用需要审批时触发；钩子可直接做出决定。",
  PermissionDenied: "受保护的工具调用被拒绝时触发。",
  Notification: "显示审批提示时触发。",
  UserPromptSubmit: "每次提交提示词时触发；阻断将拒绝该提示词。",
  SessionStart: "会话启动时触发一次；阻断将中止启动。",
  SessionEnd: "会话退出时触发。",
  Stop: "代理结束本轮回复时触发；阻断将以错误中止本轮。",
  StopFailure: "本轮因错误失败时触发。",
  Setup: "启动时缺少初始化步骤时触发。",
  PreCompact: "压缩对话历史前触发。",
  PostCompact: "压缩对话历史后触发。",
  InstructionsLoaded: "会话启动加载 AGENTS.md 时触发；阻断将跳过其内容。",
  CwdChanged: "工作目录发生变化时触发。",
  FileChanged: "被监视的文件发生变化时触发。",
  ConfigChange: "保存配置时触发；阻断将回滚更改。",
  SubagentStart: "子代理启动前触发。",
  SubagentStop: "子代理结束后触发。",
  TaskCreated: "创建团队任务时触发；阻断将撤销创建。",
  TaskCompleted: "完成团队任务时触发；阻断将撤销完成。",
  TeammateIdle: "队友变为空闲时触发。",
  WorktreeCreate: "创建代理 worktree 时触发；钩子可移动其位置。",
  WorktreeRemove: "移除干净的代理 worktree 时触发。",
  Elicitation: "MCP 服务器请求用户输入时触发；钩子可直接回答。",
  ElicitationResult: "MCP 输入请求获得回答后触发。",
};

const MATCH_KIND_ZH: Record<string, string> = {
  tool: "工具",
  notification: "通知",
  session: "会话",
  compaction: "压缩",
  file: "文件",
  settings: "设置",
  agent: "代理",
  task: "任务",
  teammate: "队友",
};

type EditableScope = "user" | "project" | "local";
type ScopeName = EditableScope | "managed";
type HookType = "command" | "http" | "prompt" | "agent";

interface HookEventDef {
  name: string;
  meaning: string;
  matches: string | null;
}

interface HookEntry {
  type: HookType;
  command?: string;
  url?: string;
  prompt?: string;
  timeout?: number;
  [key: string]: unknown;
}

interface HookGroup {
  matcher?: string;
  hooks: HookEntry[];
  [key: string]: unknown;
}

interface HookScopeData {
  scope: ScopeName;
  path: string;
  exists: boolean;
  error: string | null;
  readonly: boolean;
  disableAllHooks: boolean;
  hooks: Record<string, HookGroup[]>;
}

interface OtherHook {
  event: string;
  matcher: string | null;
  type: string;
  command: string | null;
  source: string;
  path: string;
}

interface HookApproval {
  project_root: string;
  required: boolean;
  approved: boolean;
  reason: string | null;
  digest: string;
  payload: Record<string, unknown>;
}

interface HooksData {
  cwd: string;
  events: HookEventDef[];
  types: HookType[];
  scopes: HookScopeData[];
  others: OtherHook[];
  approval: HookApproval;
}

interface FlattenedHook {
  scope: ScopeName;
  readonly: boolean;
  damaged: boolean;
  event: string;
  groupIndex: number;
  hookIndex: number;
  matcher: string;
  entry: HookEntry;
}

interface DialogTarget {
  mode: "add" | "edit";
  scope: EditableScope;
  event: string;
  groupIndex?: number;
  hookIndex?: number;
  matcher: string;
  entry?: HookEntry;
}

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const scopeLabel = (scope: ScopeName) => m(scope);

function hookTypeLabel(kind: string): string {
  if (kind === "command") return m("type_command");
  if (kind === "http") return m("type_http");
  if (kind === "prompt") return m("type_prompt");
  if (kind === "agent") return m("type_agent");
  return kind;
}

function hookPayloadText(entry: HookEntry): string {
  if (entry.type === "command") return String(entry.command ?? "");
  if (entry.type === "http") return String(entry.url ?? "");
  return String(entry.prompt ?? "");
}

function cloneGroups(raw: HookGroup[] | undefined): HookGroup[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((group) => ({
    ...group,
    hooks: Array.isArray(group.hooks) ? group.hooks.map((item) => ({ ...item })) : [],
  }));
}

function insertHook(groups: HookGroup[], matcher: string, entry: HookEntry): HookGroup[] {
  const normalized = matcher.trim();
  const next = cloneGroups(groups);
  const existing = next.find((group) => (group.matcher ?? "").trim() === normalized);
  if (existing) {
    existing.hooks.push(entry);
    return next;
  }
  const created: HookGroup = normalized ? { matcher: normalized, hooks: [entry] } : { hooks: [entry] };
  next.push(created);
  return next;
}

function updateHookAt(
  groups: HookGroup[],
  groupIndex: number,
  hookIndex: number,
  matcher: string,
  entry: HookEntry,
): HookGroup[] {
  const next = cloneGroups(groups);
  const group = next[groupIndex];
  if (!group || !group.hooks[hookIndex]) return insertHook(next, matcher, entry);

  const oldMatcher = (group.matcher ?? "").trim();
  const newMatcher = matcher.trim();
  if (oldMatcher === newMatcher) {
    group.hooks[hookIndex] = entry;
    return next;
  }

  group.hooks.splice(hookIndex, 1);
  if (group.hooks.length === 0) next.splice(groupIndex, 1);
  return insertHook(next, newMatcher, entry);
}

function removeHookAt(groups: HookGroup[], groupIndex: number, hookIndex: number): HookGroup[] {
  const next = cloneGroups(groups);
  const group = next[groupIndex];
  if (!group) return next;
  group.hooks.splice(hookIndex, 1);
  if (group.hooks.length === 0) next.splice(groupIndex, 1);
  return next;
}

function HookDialog({
  cwd,
  home,
  target,
  events,
  types,
  editableScopes,
  scopesData,
  chinese,
  onClose,
  onSaved,
}: {
  cwd?: string;
  home?: string;
  target: DialogTarget;
  events: HookEventDef[];
  types: HookType[];
  editableScopes: EditableScope[];
  scopesData: HookScopeData[];
  chinese: boolean;
  onClose: () => void;
  onSaved: (next: HooksData, edited: boolean) => void;
}) {
  useLang();
  const initialType: HookType =
    target.entry && types.includes(target.entry.type) ? target.entry.type : types[0] ?? "command";

  const [scope, setScope] = useState<EditableScope>(
    editableScopes.includes(target.scope) ? target.scope : editableScopes[0],
  );
  const [eventName, setEventName] = useState<string>(target.event || events[0]?.name || "PreToolUse");
  const [matcher, setMatcher] = useState<string>(target.matcher);
  const [hookType, setHookType] = useState<HookType>(initialType);
  const [bodyText, setBodyText] = useState<string>(target.entry ? hookPayloadText(target.entry) : "");
  const [timeoutText, setTimeoutText] = useState<string>(
    target.entry?.timeout !== undefined ? String(target.entry.timeout) : "",
  );
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const selectedScopeData = scopesData.find((item) => item.scope === scope);
  const selectedEvent = events.find((item) => item.name === eventName);
  const scopeDamaged = Boolean(selectedScopeData?.error);
  const isEdit = target.mode === "edit";

  const eventMeaning = selectedEvent
    ? (chinese && EVENT_ZH[selectedEvent.name]) || selectedEvent.meaning
    : "";
  const matchKind = selectedEvent?.matches
    ? (chinese && MATCH_KIND_ZH[selectedEvent.matches]) || selectedEvent.matches
    : null;

  const trimmedBody = bodyText.trim();
  const canSubmit = Boolean(trimmedBody && !scopeDamaged && !saving);

  const submit = async () => {
    if (!canSubmit || !selectedScopeData) return;
    setError(null);

    let parsedTimeout: number | undefined;
    if (timeoutText.trim() !== "") {
      const value = Number(timeoutText.trim());
      if (!Number.isFinite(value) || value <= 0) {
        setError(m("invalidTimeout"));
        return;
      }
      parsedTimeout = value;
    }

    // Preserve unknown fields when editing an existing entry; drop stale type-specific keys.
    const nextEntry: HookEntry = { ...(target.entry ?? {}), type: hookType };
    delete nextEntry.command;
    delete nextEntry.url;
    delete nextEntry.prompt;
    if (hookType === "command") nextEntry.command = trimmedBody;
    else if (hookType === "http") nextEntry.url = trimmedBody;
    else nextEntry.prompt = trimmedBody;

    if (parsedTimeout !== undefined) nextEntry.timeout = parsedTimeout;
    else delete nextEntry.timeout;

    const currentGroups = selectedScopeData.hooks[eventName];
    const nextGroups =
      isEdit && target.groupIndex !== undefined && target.hookIndex !== undefined
        ? updateHookAt(currentGroups, target.groupIndex, target.hookIndex, matcher, nextEntry)
        : insertHook(currentGroups, matcher, nextEntry);

    setSaving(true);
    try {
      const next = await http.put<HooksData>("/api/hooks", {
        cwd,
        scope,
        event: eventName,
        groups: nextGroups,
      });
      onSaved(next, isEdit);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={isEdit ? m("dialogEditTitle") : m("dialogAddTitle")}
      detail={isEdit ? `${eventName} · ${scopeLabel(scope)}` : undefined}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" disabled={!canSubmit} busy={saving} onClick={submit}>
            {isEdit ? m("saveEdit") : m("saveAdd")}
          </Button>
        </>
      }
    >
      {!isEdit && editableScopes.length > 1 && (
        <Field
          label={m("fieldScope")}
          hint={selectedScopeData ? <span className="mono">{tilde(selectedScopeData.path, home)}</span> : undefined}
        >
          <Segmented<EditableScope>
            value={scope}
            label={m("fieldScope")}
            options={editableScopes.map((item) => ({ value: item, label: scopeLabel(item) }))}
            onChange={(next) => {
              setScope(next);
              setError(null);
            }}
          />
        </Field>
      )}

      {selectedScopeData?.error && (
        <p className="inline-error">
          {tilde(selectedScopeData.path, home)}: {selectedScopeData.error}
        </p>
      )}

      {!isEdit && (
        <Field label={m("fieldEvent")} hint={eventMeaning || undefined}>
          <Select
            value={eventName}
            label={m("fieldEvent")}
            options={events.map((ev) => ({ value: ev.name, label: ev.name }))}
            onChange={(next) => {
              setEventName(next);
              setError(null);
            }}
          />
        </Field>
      )}

      <Field
        label={m("fieldMatcher")}
        hint={
          matchKind
            ? inlineCode(m("fieldMatcherHint", { kind: matchKind }))
            : m("fieldMatcherNone")
        }
      >
        <TextInput
          value={matcher}
          label={m("fieldMatcher")}
          placeholder={selectedEvent?.matches === "tool" ? "Bash|Write" : ""}
          mono
          live
          onCommit={(next) => {
            setMatcher(next);
            setError(null);
          }}
        />
      </Field>

      <Field label={m("fieldType")}>
        <Segmented<HookType>
          value={hookType}
          label={m("fieldType")}
          options={types.map((kind) => ({ value: kind, label: hookTypeLabel(kind) }))}
          onChange={(next) => {
            setHookType(next);
            setError(null);
          }}
        />
      </Field>

      {hookType === "http" ? (
        <Field label={m("fieldUrl")} hint={inlineCode(m("fieldUrlHint"))}>
          <TextInput
            value={bodyText}
            type="url"
            label={m("fieldUrl")}
            placeholder={m("fieldUrlPlaceholder")}
            mono
            live
            autoFocus
            onCommit={(next) => {
              setBodyText(next);
              setError(null);
            }}
          />
        </Field>
      ) : hookType === "command" ? (
        <Field label={m("fieldCommand")}>
          <TextArea
            value={bodyText}
            label={m("fieldCommand")}
            placeholder={m("fieldCommandPlaceholder")}
            mono
            live
            rows={3}
            onCommit={(next) => {
              setBodyText(next);
              setError(null);
            }}
          />
        </Field>
      ) : (
        <Field label={m("fieldPrompt")}>
          <TextArea
            value={bodyText}
            label={m("fieldPrompt")}
            placeholder={m("fieldPromptPlaceholder")}
            mono
            live
            rows={4}
            onCommit={(next) => {
              setBodyText(next);
              setError(null);
            }}
          />
        </Field>
      )}

      <Field label={m("fieldTimeout")} hint={m("fieldTimeoutHint")}>
        <input
          className="input"
          data-mono
          data-narrow
          inputMode="decimal"
          value={timeoutText}
          placeholder="30"
          aria-label={m("fieldTimeout")}
          onChange={(event) => {
            setTimeoutText(event.target.value);
            setError(null);
          }}
        />
      </Field>

      {error && <p className="inline-error">{error}</p>}
    </Dialog>
  );
}

export function Hooks({ cwd, home }: { cwd?: string; home?: string }) {
  const chinese = useLang() === "zh";
  const resource = useResource(
    () => http.get<HooksData>("/api/hooks", { cwd }),
    `hooks:${cwd ?? ""}`,
  );
  const [viewMode, setViewMode] = useState<"all" | "configured">("all");
  const [scopeFilter, setScopeFilter] = useState<"all" | ScopeName>("all");
  const [dialog, setDialog] = useState<DialogTarget | null>(null);

  const editableScopes: EditableScope[] = cwd ? ["user", "project", "local"] : ["user"];
  const visibleScopeNames: ScopeName[] = cwd
    ? ["user", "project", "local", "managed"]
    : ["user", "managed"];
  const activeScopeFilter: "all" | ScopeName =
    scopeFilter === "all" || visibleScopeNames.includes(scopeFilter) ? scopeFilter : "all";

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
  const visibleScopes = data.scopes.filter((item) => visibleScopeNames.includes(item.scope));
  const managedScope = data.scopes.find((item) => item.scope === "managed");
  const editableScopeObjects = data.scopes.filter(
    (item): item is HookScopeData & { scope: EditableScope } =>
      editableScopes.includes(item.scope as EditableScope),
  );
  const damagedScopes = visibleScopes.filter((item) => Boolean(item.error));
  const canAddAny = editableScopeObjects.some((item) => !item.error);

  const setDisableAll = async (scope: EditableScope, value: boolean) => {
    const ok = await attempt(async () => {
      const next = await http.patch<HooksData>("/api/hooks/disabled", { cwd, scope, value });
      resource.set(next);
    }, m("saved"));
    if (!ok) await resource.reload();
  };

  const approveProject = async () => {
    const ok = await attempt(async () => {
      const next = await http.post<HooksData>("/api/hooks/approval", {
        cwd,
        digest: data.approval.digest,
      });
      resource.set(next);
    }, m("approvalApprovedToast"));
    if (!ok) await resource.reload();
  };

  const revokeProject = async () => {
    if (!confirmAction(m("confirmRevokeApproval"))) return;
    const ok = await attempt(async () => {
      const next = await http.del<HooksData>(withQuery("/api/hooks/approval", { cwd }));
      resource.set(next);
    }, m("approvalRevokedToast"));
    if (!ok) await resource.reload();
  };

  const removeHook = async (item: FlattenedHook) => {
    if (item.readonly || item.damaged) return;
    if (
      !confirmAction(
        m("confirmRemoveHook", {
          type: hookTypeLabel(item.entry.type),
          event: item.event,
          scope: scopeLabel(item.scope),
        }),
      )
    ) {
      return;
    }
    const scopeObj = data.scopes.find((s) => s.scope === item.scope);
    if (!scopeObj) return;
    const nextGroups = removeHookAt(scopeObj.hooks[item.event], item.groupIndex, item.hookIndex);
    const ok = await attempt(async () => {
      const next = await http.put<HooksData>("/api/hooks", {
        cwd,
        scope: item.scope,
        event: item.event,
        groups: nextGroups,
      });
      resource.set(next);
    }, m("hookRemoved"));
    if (!ok) await resource.reload();
  };

  // Index configured hooks by event across visible scopes (respecting active scope filter).
  const hooksByEvent = new Map<string, FlattenedHook[]>();
  const knownEventSet = new Set(data.events.map((ev) => ev.name));
  const unknownEventNames = new Set<string>();

  for (const scopeObj of visibleScopes) {
    if (activeScopeFilter !== "all" && scopeObj.scope !== activeScopeFilter) continue;
    for (const [evName, groups] of Object.entries(scopeObj.hooks)) {
      if (!Array.isArray(groups)) continue;
      if (!knownEventSet.has(evName)) unknownEventNames.add(evName);
      const list = hooksByEvent.get(evName) ?? [];
      groups.forEach((group, groupIndex) => {
        if (!group || !Array.isArray(group.hooks)) return;
        const matcher = typeof group.matcher === "string" ? group.matcher : "";
        group.hooks.forEach((entry, hookIndex) => {
          if (!entry || typeof entry !== "object") return;
          list.push({
            scope: scopeObj.scope,
            readonly: scopeObj.readonly,
            damaged: Boolean(scopeObj.error),
            event: evName,
            groupIndex,
            hookIndex,
            matcher,
            entry,
          });
        });
      });
      hooksByEvent.set(evName, list);
    }
  }

  const othersByEvent = new Map<string, OtherHook[]>();
  if (activeScopeFilter === "all") {
    for (const other of data.others) {
      const list = othersByEvent.get(other.event) ?? [];
      list.push(other);
      othersByEvent.set(other.event, list);
      if (!knownEventSet.has(other.event)) unknownEventNames.add(other.event);
    }
  }

  const configuredEventCount = data.events.filter(
    (ev) => (hooksByEvent.get(ev.name)?.length ?? 0) + (othersByEvent.get(ev.name)?.length ?? 0) > 0,
  ).length;

  const shownEvents = data.events.filter(
    (ev) =>
      viewMode === "all" ||
      (hooksByEvent.get(ev.name)?.length ?? 0) + (othersByEvent.get(ev.name)?.length ?? 0) > 0,
  );

  const openAdd = (event?: string) => {
    const defaultScope: EditableScope =
      activeScopeFilter !== "all" && activeScopeFilter !== "managed"
        ? activeScopeFilter
        : editableScopeObjects.find((s) => !s.error)?.scope ?? editableScopes[0];
    setDialog({
      mode: "add",
      scope: defaultScope,
      event: event ?? data.events[0]?.name ?? "PreToolUse",
      matcher: "",
    });
  };

  const openEdit = (item: FlattenedHook) => {
    if (item.scope === "managed") return;
    setDialog({
      mode: "edit",
      scope: item.scope,
      event: item.event,
      groupIndex: item.groupIndex,
      hookIndex: item.hookIndex,
      matcher: item.matcher,
      entry: item.entry,
    });
  };

  const renderHookItems = (hooks: FlattenedHook[], others: OtherHook[], allowEdit = true) => (
    <div className="sc-event-hooks">
      <div className="items">
        {hooks.map((item) => {
          const body = hookPayloadText(item.entry);
          return (
            <div
              className="item"
              key={`${item.scope}:${item.event}:${item.groupIndex}:${item.hookIndex}`}
            >
              <div className="item-main">
                <div className="sc-meta-row">
                  <Badge tone={item.scope === "managed" ? "warn" : "plain"}>
                    {scopeLabel(item.scope)}
                  </Badge>
                  <Badge>{hookTypeLabel(item.entry.type)}</Badge>
                  <Badge tone={item.matcher ? "plain" : "off"}>
                    {item.matcher || m("matcherAny")}
                  </Badge>
                  {typeof item.entry.timeout === "number" && (
                    <Badge tone="live">{m("timeoutSec", { seconds: item.entry.timeout })}</Badge>
                  )}
                  {item.readonly && <Badge tone="off">{m("readonly")}</Badge>}
                </div>
                <div className="sc-hook-body" title={body}>
                  {body}
                </div>
              </div>
              {!item.readonly && (
                <div className="item-actions">
                  {allowEdit && (
                    <Button kind="quiet" disabled={item.damaged} onClick={() => openEdit(item)}>
                      {m("edit")}
                    </Button>
                  )}
                  <Button kind="danger" disabled={item.damaged} onClick={() => removeHook(item)}>
                    {m("remove")}
                  </Button>
                </div>
              )}
            </div>
          );
        })}
        {others.map((other, idx) => (
          <div className="item" key={`other:${other.source}:${other.path}:${idx}`}>
            <div className="item-main">
              <div className="sc-meta-row">
                <Badge tone="off">{other.source}</Badge>
                <Badge>{hookTypeLabel(other.type)}</Badge>
                <Badge tone={other.matcher ? "plain" : "off"}>
                  {other.matcher || m("matcherAny")}
                </Badge>
                <Badge tone="off">{m("readonly")}</Badge>
              </div>
              {other.command && (
                <div className="sc-hook-body" title={other.command}>
                  {other.command}
                </div>
              )}
              <div className="item-meta" title={other.path}>
                {tilde(other.path, home)}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="sc-page">
      <Page title={m("title")} lead={m("lead")}>
        {managedScope?.disableAllHooks && (
          <div className="sc-banner" data-tone="warn">
            <div className="sc-banner-head">{m("managedDisabledTitle")}</div>
            <div className="sc-banner-body">
              {inlineCode(m("managedDisabledBody", { path: tilde(managedScope.path, home) }))}
            </div>
          </div>
        )}

        {cwd && data.approval.required && (
          <div
            className="sc-banner"
            data-tone={data.approval.approved ? undefined : "warn"}
          >
            <div className="sc-banner-head">
              <span>{m("approvalTitle")}</span>
              <Badge tone={data.approval.approved ? "plain" : "warn"}>
                {data.approval.approved ? m("approvalGranted") : m("approvalNeeded")}
              </Badge>
            </div>
            <div className="sc-banner-body">
              {data.approval.reason ?? m("approvalHint")}
            </div>
            <div className="sc-meta-row">
              <span className="sc-muted">
                {inlineCode(m("approvalProject", { path: tilde(data.approval.project_root, home) }))}
              </span>
              <span className="sc-muted" title={data.approval.digest}>
                {inlineCode(
                  m("approvalDigest", { digest: data.approval.digest.slice(0, 16) }),
                )}
              </span>
            </div>
            <details className="sc-details">
              <summary>{m("approvalInspect")}</summary>
              <pre className="sc-code-block">{JSON.stringify(data.approval.payload, null, 2)}</pre>
            </details>
            <div className="sc-banner-actions">
              {!data.approval.approved ? (
                <Button kind="decide" onClick={approveProject}>
                  {m("approvalApprove")}
                </Button>
              ) : (
                <Button kind="danger" onClick={revokeProject}>
                  {m("approvalRevoke")}
                </Button>
              )}
            </div>
          </div>
        )}

        {damagedScopes.length > 0 && (
          <div className="sc-stack">
            {damagedScopes.map((scopeObj) => (
              <div className="sc-banner" data-tone="warn" key={scopeObj.scope}>
                <div className="sc-banner-head">
                  <span>{m("fileDamagedTitle", { scope: scopeLabel(scopeObj.scope) })}</span>
                </div>
                <div className="sc-banner-body">
                  <span className="mono">{tilde(scopeObj.path, home)}</span> — {scopeObj.error}
                </div>
                <div className="sc-banner-actions">
                  <Button onClick={openFiles}>{m("openFiles")}</Button>
                </div>
              </div>
            ))}
          </div>
        )}

        <Section title={m("disableTitle")} note={m("disableNote")}>
          {editableScopeObjects.map((scopeObj) => (
            <Row
              key={scopeObj.scope}
              label={scopeLabel(scopeObj.scope)}
              hint={<span className="mono">{tilde(scopeObj.path, home)}</span>}
              code="disableAllHooks"
              error={scopeObj.error}
            >
              <Toggle
                checked={scopeObj.disableAllHooks}
                disabled={Boolean(scopeObj.error)}
                label={`${m("disableTitle")} (${scopeLabel(scopeObj.scope)})`}
                onChange={(next) => void setDisableAll(scopeObj.scope, next)}
              />
            </Row>
          ))}
        </Section>

        <Section
          title={m("eventsTitle")}
          note={m("eventsNote")}
          actions={
            <Button disabled={!canAddAny} onClick={() => openAdd()}>
              {m("addHook")}
            </Button>
          }
        >
          <div className="sc-toolbar">
            <Segmented<"all" | "configured">
              value={viewMode}
              label={m("viewFilter")}
              options={[
                { value: "all", label: m("allEvents", { count: data.events.length }) },
                { value: "configured", label: m("configuredEvents", { count: configuredEventCount }) },
              ]}
              onChange={setViewMode}
            />
            <Segmented<"all" | ScopeName>
              value={activeScopeFilter}
              label={m("scopeFilter")}
              options={[
                { value: "all", label: m("all") },
                ...visibleScopeNames.map((s) => ({ value: s, label: scopeLabel(s) })),
              ]}
              onChange={setScopeFilter}
            />
          </div>

          {shownEvents.length === 0 ? (
            <Empty
              action={canAddAny ? <Button onClick={() => openAdd()}>{m("addHook")}</Button> : undefined}
            >
              {m("noConfigured")}
            </Empty>
          ) : (
            <div>
              {shownEvents.map((ev) => {
                const hooks = hooksByEvent.get(ev.name) ?? [];
                const others = othersByEvent.get(ev.name) ?? [];
                const count = hooks.length + others.length;
                const meaning = (chinese && EVENT_ZH[ev.name]) || ev.meaning;
                const matchKind = ev.matches
                  ? (chinese && MATCH_KIND_ZH[ev.matches]) || ev.matches
                  : null;
                return (
                  <div className="sc-event" key={ev.name}>
                    <div className="sc-event-head">
                      <div className="sc-event-info">
                        <div className="sc-event-name">
                          <code>{ev.name}</code>
                          {count > 0 && <Badge tone="live">{m("hookCount", { count })}</Badge>}
                          <Badge tone="off">
                            {matchKind ? m("matches", { kind: matchKind }) : m("noMatcher")}
                          </Badge>
                        </div>
                        {meaning && <div className="sc-event-desc">{meaning}</div>}
                      </div>
                      <Button kind="quiet" disabled={!canAddAny} onClick={() => openAdd(ev.name)}>
                        {m("addShort")}
                      </Button>
                    </div>
                    {count > 0 && renderHookItems(hooks, others)}
                  </div>
                );
              })}
            </div>
          )}
        </Section>

        {unknownEventNames.size > 0 && (
          <Section title={m("unknownEventsTitle")} note={m("unknownEventsNote")}>
            <div>
              {Array.from(unknownEventNames)
                .sort()
                .map((evName) => {
                  const hooks = hooksByEvent.get(evName) ?? [];
                  const others = othersByEvent.get(evName) ?? [];
                  return (
                    <div className="sc-event" key={evName}>
                      <div className="sc-event-head">
                        <div className="sc-event-info">
                          <div className="sc-event-name">
                            <code>{evName}</code>
                            <Badge tone="warn">{m("unknownBadge")}</Badge>
                          </div>
                        </div>
                      </div>
                      {renderHookItems(hooks, others, false)}
                    </div>
                  );
                })}
            </div>
          </Section>
        )}

        {dialog && (
          <HookDialog
            cwd={cwd}
            home={home}
            target={dialog}
            events={data.events}
            types={data.types}
            editableScopes={editableScopes}
            scopesData={data.scopes}
            chinese={chinese}
            onClose={() => setDialog(null)}
            onSaved={(next, edited) => {
              resource.set(next);
              setDialog(null);
              toast(edited ? m("hookUpdated") : m("hookAdded"));
            }}
          />
        )}
      </Page>
    </div>
  );
}
