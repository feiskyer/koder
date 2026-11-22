// Permission mode, allow/deny rules across settings files, and saved "always" approvals.

import { useState } from "react";
import { errorText, http } from "../../core/http";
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
  Section,
  Segmented,
  TextInput,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";
import { ConfigRow } from "./config";
import "../../styles/settings-core.css";

const m = defineMessages(
  {
    title: "Permissions",
    lead: "What a session may run without asking, and which rules allow or block specific tool calls. Changes take effect in sessions started after you save.",
    loading: "Reading permission rules…",
    retry: "Try again",
    defaultMode: "Default mode",
    defaultModeNote: "Stored in `config.yaml` and used when a session starts without a mode flag.",
    rulesTitle: "Allow and deny rules",
    rulesNote: "Rules in `settings.json` files take the form `tool(pattern)`. Deny rules win over allow rules.",
    addRule: "Add rule",
    scopeFilter: "Scope filter",
    behaviorFilter: "Behavior filter",
    all: "All",
    user: "User",
    project: "Project",
    local: "Local",
    allow: "Allow",
    deny: "Deny",
    noRules: "No permission rules match this filter. Add a rule to allow or deny a tool pattern across sessions.",
    noRulesScope: "No permission rules in the {scope} settings file yet.",
    matchesField: "Matches `{field}`",
    delete: "Delete",
    confirmDeleteRule: "Remove {rule} from {scope} settings?",
    ruleAdded: "Rule added",
    ruleRemoved: "Rule removed",
    filesTitle: "Rule files",
    filesNote: "Each file holds `permissions.allow` and `permissions.deny`. Repair damaged files under Files.",
    exists: "active",
    missing: "not created",
    damaged: "damaged",
    fileErrorTitle: "{scope} settings file cannot be read",
    fileErrorHint: "Edits to this scope are blocked until the file is fixed.",
    openFiles: "Open Files",
    ignoredTitle: "Skipped entries in {scope} settings",
    ignoredHint: "Sessions ignore entries that are not written as `tool(pattern)`:",
    approvalsTitle: "Saved “always” approvals",
    approvalsNote: "Answers recorded in `{path}` when you chose “Always” during a session.",
    noApprovals: "No saved approvals yet. Choosing “Always” on an approval prompt records it here.",
    revoke: "Revoke",
    confirmRevoke: "Revoke saved approval {rule}?",
    approvalRevoked: "Approval revoked",
    approvalsDamaged: "Cannot read `{path}`: {error}",
    dialogTitle: "Add permission rule",
    fieldScope: "Scope",
    fieldBehavior: "Behavior",
    fieldTool: "Tool",
    fieldToolHint: "Letters, digits and underscores, for example `Bash`, `Write`, or `Read`.",
    fieldToolTarget: "Rules for `{tool}` match its `{field}` argument.",
    fieldContent: "Pattern",
    fieldContentHint: "Single-line pattern matched against the tool call. Stored as `{preview}`.",
    fieldContentHintEmpty: "Single-line pattern matched against the tool call, stored as `tool(pattern)`.",
    cancel: "Cancel",
    save: "Add rule",
    ruleCount: "{count}",
  },
  {
    title: "权限",
    lead: "控制会话无需询问即可执行的操作，以及允许或拒绝特定工具调用的规则。更改对之后启动的新会话生效。",
    loading: "正在读取权限规则…",
    retry: "重试",
    defaultMode: "默认模式",
    defaultModeNote: "保存在 `config.yaml` 中，启动会话未指定模式参数时使用。",
    rulesTitle: "允许与拒绝规则",
    rulesNote: "`settings.json` 中的规则写作 `tool(pattern)`。拒绝规则优先于允许规则。",
    addRule: "添加规则",
    scopeFilter: "范围筛选",
    behaviorFilter: "行为筛选",
    all: "全部",
    user: "用户",
    project: "项目",
    local: "本地",
    allow: "允许",
    deny: "拒绝",
    noRules: "当前筛选条件下没有权限规则。添加一条规则以在会话中自动允许或拒绝某个工具调用模式。",
    noRulesScope: "{scope} 设置文件中还没有权限规则。",
    matchesField: "匹配 `{field}`",
    delete: "删除",
    confirmDeleteRule: "要从{scope}设置中删除 {rule} 吗？",
    ruleAdded: "已添加规则",
    ruleRemoved: "已删除规则",
    filesTitle: "规则文件",
    filesNote: "每个文件保存各自的 `permissions.allow` 与 `permissions.deny`。损坏的文件可在“文件”中修复。",
    exists: "已存在",
    missing: "未创建",
    damaged: "已损坏",
    fileErrorTitle: "无法读取{scope}设置文件",
    fileErrorHint: "在修复该文件之前，无法编辑此范围的规则。",
    openFiles: "打开文件",
    ignoredTitle: "{scope}设置中有已跳过的条目",
    ignoredHint: "会话会忽略不符合 `tool(pattern)` 格式的条目：",
    approvalsTitle: "已保存的“始终允许”审批",
    approvalsNote: "在会话中选择“始终”时记录在 `{path}` 中的回答。",
    noApprovals: "还没有已保存的审批。在审批提示中选择“始终”后，记录会显示在这里。",
    revoke: "撤销",
    confirmRevoke: "要撤销已保存的审批 {rule} 吗？",
    approvalRevoked: "已撤销审批",
    approvalsDamaged: "无法读取 `{path}`：{error}",
    dialogTitle: "添加权限规则",
    fieldScope: "范围",
    fieldBehavior: "行为",
    fieldTool: "工具",
    fieldToolHint: "仅限字母、数字和下划线，例如 `Bash`、`Write` 或 `Read`。",
    fieldToolTarget: "`{tool}` 的规则匹配其 `{field}` 参数。",
    fieldContent: "模式",
    fieldContentHint: "用于匹配工具调用的单行模式，将保存为 `{preview}`。",
    fieldContentHintEmpty: "用于匹配工具调用的单行模式，保存格式为 `tool(pattern)`。",
    cancel: "取消",
    save: "添加规则",
    ruleCount: "{count}",
  },
);

type RuleScope = "user" | "project" | "local";
type Behavior = "allow" | "deny";

interface PermissionFile {
  scope: RuleScope;
  path: string;
  exists: boolean;
  error: string | null;
  ignored: string[];
}

interface PermissionRule {
  scope: RuleScope;
  behavior: Behavior;
  tool: string;
  content: string;
  raw: string;
}

interface ApprovalEntry {
  behavior: Behavior;
  tool: string;
  content: string;
  raw: string;
}

interface PermissionsData {
  cwd: string;
  mode: {
    key: string;
    options: string[];
    configured: string;
    effective: string;
    env: { name: string; active: boolean; value: string | null };
  };
  files: PermissionFile[];
  rules: PermissionRule[];
  approvals: {
    path: string;
    exists: boolean;
    error: string | null;
    entries: ApprovalEntry[];
  };
  tools: string[];
  targets: Record<string, string>;
}

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const scopeLabel = (scope: RuleScope) => m(scope);

function AddRuleDialog({
  cwd,
  home,
  scopes,
  files,
  tools,
  targets,
  initialScope,
  onClose,
  onSaved,
}: {
  cwd?: string;
  home?: string;
  scopes: RuleScope[];
  files: PermissionFile[];
  tools: string[];
  targets: Record<string, string>;
  initialScope: RuleScope;
  onClose: () => void;
  onSaved: (next: PermissionsData) => void;
}) {
  useLang();
  const [scope, setScope] = useState<RuleScope>(scopes.includes(initialScope) ? initialScope : scopes[0]);
  const [behavior, setBehavior] = useState<Behavior>("allow");
  const [tool, setTool] = useState("");
  const [content, setContent] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const selectedFile = files.find((item) => item.scope === scope);
  const trimmedTool = tool.trim();
  const trimmedContent = content.trim();
  const targetField = trimmedTool ? targets[trimmedTool] : undefined;
  const blocked = Boolean(selectedFile?.error);
  const canSubmit = Boolean(trimmedTool && trimmedContent && !blocked && !saving);

  const submit = async () => {
    if (!canSubmit) return;
    setError(null);
    setSaving(true);
    try {
      const next = await http.post<PermissionsData>("/api/permissions/rules", {
        cwd,
        scope,
        behavior,
        tool: trimmedTool,
        content: trimmedContent,
      });
      onSaved(next);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={m("dialogTitle")}
      detail={scopes.length === 1 && selectedFile ? tilde(selectedFile.path, home) : undefined}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" disabled={!canSubmit} busy={saving} onClick={submit}>
            {m("save")}
          </Button>
        </>
      }
    >
      {scopes.length > 1 && (
        <Field
          label={m("fieldScope")}
          hint={selectedFile ? <span className="mono">{tilde(selectedFile.path, home)}</span> : undefined}
        >
          <Segmented<RuleScope>
            value={scope}
            label={m("fieldScope")}
            options={scopes.map((item) => ({ value: item, label: scopeLabel(item) }))}
            onChange={(next) => {
              setScope(next);
              setError(null);
            }}
          />
        </Field>
      )}
      {selectedFile?.error && (
        <p className="inline-error">
          {tilde(selectedFile.path, home)}: {selectedFile.error}
        </p>
      )}
      <Field label={m("fieldBehavior")}>
        <Segmented<Behavior>
          value={behavior}
          label={m("fieldBehavior")}
          options={[
            { value: "allow", label: m("allow") },
            { value: "deny", label: m("deny") },
          ]}
          onChange={setBehavior}
        />
      </Field>
      <Field
        label={m("fieldTool")}
        hint={inlineCode(
          targetField
            ? m("fieldToolTarget", { tool: trimmedTool, field: targetField })
            : m("fieldToolHint"),
        )}
      >
        <TextInput
          value={tool}
          label={m("fieldTool")}
          placeholder="Bash"
          mono
          live
          autoFocus
          suggest={tools}
          onCommit={(next) => {
            setTool(next);
            setError(null);
          }}
        />
      </Field>
      <Field
        label={m("fieldContent")}
        hint={inlineCode(
          trimmedTool && trimmedContent
            ? m("fieldContentHint", { preview: `${trimmedTool}(${trimmedContent})` })
            : m("fieldContentHintEmpty"),
        )}
      >
        <TextInput
          value={content}
          label={m("fieldContent")}
          placeholder="git status"
          mono
          live
          onCommit={(next) => {
            setContent(next);
            setError(null);
          }}
        />
      </Field>
      {error && <p className="inline-error">{error}</p>}
    </Dialog>
  );
}

export function Permissions({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<PermissionsData>("/api/permissions", { cwd }),
    `permissions:${cwd ?? ""}`,
  );
  const [scopeFilter, setScopeFilter] = useState<"all" | RuleScope>("all");
  const [behaviorFilter, setBehaviorFilter] = useState<"all" | Behavior>("all");
  const [adding, setAdding] = useState(false);

  const visibleScopes: RuleScope[] = cwd ? ["user", "project", "local"] : ["user"];
  const activeScopeFilter: "all" | RuleScope =
    scopeFilter === "all" || visibleScopes.includes(scopeFilter) ? scopeFilter : "all";

  const openFiles = () => navigate("/settings/files");

  const removeRule = async (rule: PermissionRule) => {
    if (!confirmAction(m("confirmDeleteRule", { rule: rule.raw, scope: scopeLabel(rule.scope) }))) return;
    const ok = await attempt(async () => {
      const next = await http.del<PermissionsData>("/api/permissions/rules", {
        cwd,
        scope: rule.scope,
        behavior: rule.behavior,
        tool: rule.tool,
        content: rule.content,
      });
      resource.set(next);
    }, m("ruleRemoved"));
    if (!ok) await resource.reload();
  };

  const revokeApproval = async (entry: ApprovalEntry) => {
    if (!confirmAction(m("confirmRevoke", { rule: entry.raw }))) return;
    const ok = await attempt(async () => {
      const next = await http.del<PermissionsData>("/api/permissions/approvals", {
        cwd,
        tool: entry.tool,
        content: entry.content,
        behavior: entry.behavior,
      });
      resource.set(next);
    }, m("approvalRevoked"));
    if (!ok) await resource.reload();
  };

  const data = resource.data;
  const visibleFiles = data ? data.files.filter((file) => visibleScopes.includes(file.scope)) : [];
  const fileByScope = new Map(visibleFiles.map((file) => [file.scope, file]));
  const visibleRules = data
    ? data.rules.filter(
        (rule) =>
          visibleScopes.includes(rule.scope) &&
          (activeScopeFilter === "all" || rule.scope === activeScopeFilter) &&
          (behaviorFilter === "all" || rule.behavior === behaviorFilter),
      )
    : [];

  const groupedScopes = (
    activeScopeFilter === "all" ? visibleScopes : [activeScopeFilter]
  ).filter((scope) => visibleRules.some((rule) => rule.scope === scope));

  const damagedFiles = visibleFiles.filter((file) => Boolean(file.error));
  const filesWithIgnored = visibleFiles.filter((file) => file.ignored.length > 0);
  const canAddAny = visibleFiles.some((file) => !file.error);

  return (
    <div className="sc-page">
      <Page title={m("title")} lead={m("lead")}>
        <Section title={m("defaultMode")} note={inlineCode(m("defaultModeNote"))}>
          <ConfigRow path="harness.permission_mode" />
        </Section>

        {!data ? (
          <Section title={m("rulesTitle")} note={inlineCode(m("rulesNote"))}>
            {resource.error ? (
              <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{resource.error}</span>
              </Empty>
            ) : (
              <p className="quiet">{m("loading")}</p>
            )}
          </Section>
        ) : (
          <>
            <Section
              title={m("rulesTitle")}
              note={inlineCode(m("rulesNote"))}
              actions={
                <Button disabled={!canAddAny} onClick={() => setAdding(true)}>
                  {m("addRule")}
                </Button>
              }
            >
              <div className="sc-toolbar">
                {visibleScopes.length > 1 && (
                  <Segmented<"all" | RuleScope>
                    value={activeScopeFilter}
                    label={m("scopeFilter")}
                    options={[
                      { value: "all", label: m("all") },
                      ...visibleScopes.map((scope) => ({ value: scope, label: scopeLabel(scope) })),
                    ]}
                    onChange={setScopeFilter}
                  />
                )}
                <Segmented<"all" | Behavior>
                  value={behaviorFilter}
                  label={m("behaviorFilter")}
                  options={[
                    { value: "all", label: m("all") },
                    { value: "allow", label: m("allow") },
                    { value: "deny", label: m("deny") },
                  ]}
                  onChange={setBehaviorFilter}
                />
              </div>

              {damagedFiles.length > 0 && (
                <div className="sc-stack sc-gap-top">
                  {damagedFiles.map((file) => (
                    <div className="sc-banner" data-tone="warn" key={file.scope}>
                      <div className="sc-banner-head">
                        <span>{m("fileErrorTitle", { scope: scopeLabel(file.scope) })}</span>
                        <Badge tone="warn">{m("damaged")}</Badge>
                      </div>
                      <div className="sc-banner-body">
                        <span className="mono">{tilde(file.path, home)}</span> — {file.error}
                      </div>
                      <div className="sc-banner-body">{m("fileErrorHint")}</div>
                      <div className="sc-banner-actions">
                        <Button onClick={openFiles}>{m("openFiles")}</Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {filesWithIgnored.length > 0 && (
                <div className="sc-stack sc-gap-top">
                  {filesWithIgnored.map((file) => (
                    <div className="sc-banner" data-tone="live" key={`ignored:${file.scope}`}>
                      <div className="sc-banner-head">
                        <span>{m("ignoredTitle", { scope: scopeLabel(file.scope) })}</span>
                        <span className="sc-subhead-path">{tilde(file.path, home)}</span>
                      </div>
                      <div className="sc-banner-body">{inlineCode(m("ignoredHint"))}</div>
                      <div className="sc-meta-row">
                        {file.ignored.map((entry, idx) => (
                          <Badge key={`${idx}:${entry}`} tone="live">
                            {entry}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {visibleRules.length === 0 ? (
                <Empty
                  action={
                    canAddAny ? <Button onClick={() => setAdding(true)}>{m("addRule")}</Button> : undefined
                  }
                >
                  {activeScopeFilter === "all" || behaviorFilter !== "all"
                    ? m("noRules")
                    : m("noRulesScope", { scope: scopeLabel(activeScopeFilter) })}
                </Empty>
              ) : (
                groupedScopes.map((scope) => {
                  const scopeRules = visibleRules.filter((rule) => rule.scope === scope);
                  const file = fileByScope.get(scope);
                  const fileDamaged = Boolean(file?.error);
                  return (
                    <div key={scope}>
                      <div className="sc-subhead">
                        <span className="sc-subhead-title">{scopeLabel(scope)}</span>
                        {file && <span className="sc-subhead-path">{tilde(file.path, home)}</span>}
                        <Badge>{m("ruleCount", { count: scopeRules.length })}</Badge>
                      </div>
                      <div className="items">
                        {scopeRules.map((rule, index) => {
                          const target = data.targets[rule.tool];
                          return (
                            <div
                              className="item"
                              key={`${rule.scope}:${rule.behavior}:${rule.raw}:${index}`}
                            >
                              <div className="item-main">
                                <div className="item-title" data-mono>
                                  <span title={rule.raw}>{rule.raw}</span>
                                </div>
                                <div className="sc-meta-row">
                                  <Badge tone={rule.behavior === "deny" ? "warn" : "plain"}>
                                    {m(rule.behavior)}
                                  </Badge>
                                  <Badge tone="off">{scopeLabel(rule.scope)}</Badge>
                                  {target && (
                                    <span className="sc-muted">
                                      {inlineCode(m("matchesField", { field: target }))}
                                    </span>
                                  )}
                                </div>
                              </div>
                              <div className="item-actions">
                                <Button
                                  kind="danger"
                                  disabled={fileDamaged}
                                  onClick={() => removeRule(rule)}
                                >
                                  {m("delete")}
                                </Button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })
              )}
            </Section>

            <Section title={m("filesTitle")} note={inlineCode(m("filesNote"))}>
              <div className="items">
                {visibleFiles.map((file) => (
                  <div className="item" key={file.scope}>
                    <div className="item-main">
                      <div className="item-title">
                        <span>{scopeLabel(file.scope)}</span>
                        <Badge
                          tone={file.error ? "warn" : file.exists ? "plain" : "off"}
                        >
                          {file.error ? m("damaged") : file.exists ? m("exists") : m("missing")}
                        </Badge>
                      </div>
                      <div className="item-meta" title={file.path}>
                        {tilde(file.path, home)}
                      </div>
                      {file.error && <div className="inline-error">{file.error}</div>}
                    </div>
                    {file.error && (
                      <div className="item-actions">
                        <Button onClick={openFiles}>{m("openFiles")}</Button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Section>

            <Section
              title={m("approvalsTitle")}
              note={inlineCode(m("approvalsNote", { path: tilde(data.approvals.path, home) }))}
            >
              {data.approvals.error && (
                <div className="sc-banner sc-margin-top" data-tone="warn">
                  <div className="sc-banner-body">
                    {inlineCode(
                      m("approvalsDamaged", {
                        path: tilde(data.approvals.path, home),
                        error: data.approvals.error,
                      }),
                    )}
                  </div>
                  <div className="sc-banner-actions">
                    <Button onClick={openFiles}>{m("openFiles")}</Button>
                  </div>
                </div>
              )}

              {data.approvals.entries.length === 0 ? (
                <Empty>{m("noApprovals")}</Empty>
              ) : (
                <div className="items">
                  {data.approvals.entries.map((entry, index) => {
                    const target = data.targets[entry.tool];
                    return (
                      <div
                        className="item"
                        key={`${entry.behavior}:${entry.raw}:${index}`}
                      >
                        <div className="item-main">
                          <div className="item-title" data-mono>
                            <span title={entry.raw}>{entry.raw}</span>
                          </div>
                          <div className="sc-meta-row">
                            <Badge tone={entry.behavior === "deny" ? "warn" : "plain"}>
                              {m(entry.behavior)}
                            </Badge>
                            {target && (
                              <span className="sc-muted">
                                {inlineCode(m("matchesField", { field: target }))}
                              </span>
                            )}
                          </div>
                        </div>
                        <div className="item-actions">
                          <Button
                            kind="danger"
                            disabled={Boolean(data.approvals.error)}
                            onClick={() => revokeApproval(entry)}
                          >
                            {m("revoke")}
                          </Button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </Section>
          </>
        )}

        {adding && data && (
          <AddRuleDialog
            cwd={cwd}
            home={home}
            scopes={visibleScopes}
            files={visibleFiles}
            tools={data.tools}
            targets={data.targets}
            initialScope={activeScopeFilter === "all" ? visibleScopes[0] : activeScopeFilter}
            onClose={() => setAdding(false)}
            onSaved={(next) => {
              resource.set(next);
              setAdding(false);
              toast(m("ruleAdded"));
            }}
          />
        )}
      </Page>
    </div>
  );
}
