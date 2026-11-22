// Skill configuration (`config.yaml`) and discovered skills across bundled,
// user, project and plugin sources.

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
  Page,
  Section,
  Segmented,
  TextArea,
  TextInput,
  toast,
  useResource,
} from "../../ui/form";
import { ConfigRows, useConfig } from "./config";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Skills",
    lead: "Reusable instructions loaded as slash commands and model skills. User and project skills are Markdown files with YAML frontmatter.",
    loading: "Discovering skills…",
    retry: "Try again",
    newSkill: "New skill",
    configSection: "Settings",
    disabledNotice: "Skills are currently disabled in config.yaml. Sessions will not load them until re-enabled.",
    discoveredSection: "Discovered skills",
    discoveredCount: "{count} skills",
    searchPlaceholder: "Filter skills by name, description or path",
    searchLabel: "Search skills",
    filterLabel: "Filter by source",
    all: "All",
    sourceProject: "Project",
    sourceUser: "User",
    sourcePlugin: "Plugin",
    sourceBundled: "Bundled",
    emptyAll: "No skills discovered for this project. Create a user or project skill to add one.",
    emptyFiltered: "No skills match the current filter.",
    shadowedBadge: "shadowed",
    shadowedNotice: "Shadowed by a {source} skill ({path}).",
    shadowedNoticeNoPath: "Shadowed by a {source} skill.",
    modelOnly: "model only",
    manualOnly: "manual only",
    flagArgs: "args",
    flagModel: "model",
    flagEffort: "effort",
    flagContext: "context",
    flagAgent: "agent",
    flagShell: "shell",
    flagTools: "{count} allowed tools",
    flagPaths: "{count} paths",
    flagHooks: "hooks",
    view: "View",
    edit: "Edit",
    delete: "Delete",
    deleteConfirm: "Delete {scope} skill “{name}”?",
    deleted: "Deleted {name}",
    deletedKept: "Deleted {name} (other files kept in {dir})",
    // Create dialog
    createTitle: "New skill",
    scopeLabel: "Scope",
    scopeDirHint: "Saved in {dir}.",
    nameLabel: "Name",
    namePlaceholder: "release-notes",
    nameHint: "Lowercase letters, digits, dots and hyphens; starts and ends with a letter or digit.",
    descriptionLabel: "Description",
    descriptionPlaceholder: "Write release notes from recent commits",
    bodyLabel: "Instructions (Markdown)",
    bodyPlaceholder: "Summarize commits since the last tag…",
    createAction: "Create skill",
    created: "Created {name}",
    cancel: "Cancel",
    close: "Close",
    // View / Edit dialog
    viewTitle: "Skill",
    editTitle: "Edit skill",
    loadingDetail: "Reading skill file…",
    readOnlyNote: "This {source} skill is read-only.",
    maskedNote: "Frontmatter credentials were masked before leaving the gateway, so this skill is read-only here. Edit the file directly on disk.",
    markdownLabel: "Markdown file (frontmatter and body)",
    markdownHint: "Keep the frontmatter `name` unchanged; create a new skill to rename it.",
    copy: "Copy",
    copied: "Copied",
    copyFailed: "Could not copy to clipboard",
    save: "Save",
    saved: "Saved {name}",
    groupCount: "{count} skills",
  },
  {
    title: "技能",
    lead: "可作为斜杠命令和模型技能加载的指令。用户和项目技能是带 YAML 前置元数据的 Markdown 文件。",
    loading: "正在发现技能…",
    retry: "重试",
    newSkill: "新建技能",
    configSection: "配置",
    disabledNotice: "技能当前在 config.yaml 中已停用，重新启用前会话不会加载它们。",
    discoveredSection: "已发现的技能",
    discoveredCount: "{count} 个技能",
    searchPlaceholder: "按名称、说明或路径筛选技能",
    searchLabel: "搜索技能",
    filterLabel: "按来源筛选",
    all: "全部",
    sourceProject: "项目",
    sourceUser: "用户",
    sourcePlugin: "插件",
    sourceBundled: "内置",
    emptyAll: "此项目未发现任何技能。可以创建一个用户或项目技能。",
    emptyFiltered: "没有匹配当前筛选条件的技能。",
    shadowedBadge: "已被覆盖",
    shadowedNotice: "被{source}来源的技能覆盖（{path}）。",
    shadowedNoticeNoPath: "被{source}来源的技能覆盖。",
    modelOnly: "仅模型调用",
    manualOnly: "仅手动调用",
    flagArgs: "参数",
    flagModel: "模型",
    flagEffort: "推理强度",
    flagContext: "上下文",
    flagAgent: "代理",
    flagShell: "Shell",
    flagTools: "允许 {count} 个工具",
    flagPaths: "{count} 个路径规则",
    flagHooks: "钩子",
    view: "查看",
    edit: "编辑",
    delete: "删除",
    deleteConfirm: "删除{scope}技能“{name}”？",
    deleted: "已删除 {name}",
    deletedKept: "已删除 {name}（其余文件保留在 {dir}）",
    createTitle: "新建技能",
    scopeLabel: "作用域",
    scopeDirHint: "保存在 {dir}。",
    nameLabel: "名称",
    namePlaceholder: "release-notes",
    nameHint: "小写字母、数字、点号和连字符，并以字母或数字开头和结尾。",
    descriptionLabel: "说明",
    descriptionPlaceholder: "根据近期提交生成发布说明",
    bodyLabel: "指令内容（Markdown）",
    bodyPlaceholder: "总结自上一个标签以来的提交…",
    createAction: "创建技能",
    created: "已创建 {name}",
    cancel: "取消",
    close: "关闭",
    viewTitle: "技能详情",
    editTitle: "编辑技能",
    loadingDetail: "正在读取技能文件…",
    readOnlyNote: "此{source}技能为只读。",
    maskedNote: "前置元数据中的凭据在离开网关前已被隐藏，因此此处仅可只读查看。请直接在磁盘上编辑该文件。",
    markdownLabel: "Markdown 文件（前置元数据与正文）",
    markdownHint: "请保持前置元数据中的 `name` 不变；如需改名，请新建技能。",
    copy: "复制",
    copied: "已复制",
    copyFailed: "无法复制到剪贴板",
    save: "保存",
    saved: "已保存 {name}",
    groupCount: "{count} 个技能",
  },
);

type EditableScope = "user" | "project";
type SkillSource = "bundled" | "user" | "project" | "plugin";

interface SkillItem {
  name: string;
  description: string;
  source: string;
  plugin: string | null;
  path: string | null;
  scope: EditableScope | null;
  shadowed: boolean;
  shadowed_by: { source: string; path: string | null } | null;
  user_invocable: boolean;
  disable_model_invocation: boolean;
  allowed_tools: string[] | null;
  argument_hint: string | null;
  model: string | null;
  effort: string | null;
  context: string | null;
  agent: string | null;
  paths: string[] | null;
  shell: string | null;
  hooks: string[] | null;
}

interface SkillsData {
  enabled: boolean;
  directories: { user: string; project: string };
  skills: SkillItem[];
}

interface SkillDetail {
  skill: SkillItem;
  text: string;
  masked: boolean;
}

const SOURCE_ORDER: SkillSource[] = ["project", "user", "plugin", "bundled"];

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

const skillKey = (skill: SkillItem) => `${skill.source}:${skill.path ?? ""}:${skill.name}`;

function sourceLabel(source: string): string {
  if (source === "project") return m("sourceProject");
  if (source === "user") return m("sourceUser");
  if (source === "plugin") return m("sourcePlugin");
  if (source === "bundled") return m("sourceBundled");
  return source;
}

/* Create skill dialog ----------------------------------------------------- */

function CreateSkillDialog({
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
  const [body, setBody] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const canSubmit = !saving && Boolean(name.trim() && description.trim() && body.trim());

  const submit = async () => {
    setError(null);
    setSaving(true);
    try {
      const payload: Record<string, unknown> = {
        scope,
        name: name.trim(),
        description: description.trim(),
        body,
      };
      if (cwd) payload.cwd = cwd;
      await http.post("/api/skills", payload);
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
      <Field label={m("descriptionLabel")}>
        <TextInput
          value={description}
          live
          label={m("descriptionLabel")}
          placeholder={m("descriptionPlaceholder")}
          onCommit={setDescription}
        />
      </Field>
      <Field label={m("bodyLabel")}>
        <TextArea
          value={body}
          mono
          live
          rows={10}
          label={m("bodyLabel")}
          placeholder={m("bodyPlaceholder")}
          onCommit={setBody}
        />
      </Field>
    </Dialog>
  );
}

/* View / Edit skill dialog ------------------------------------------------ */

function SkillDetailDialog({
  skill,
  cwd,
  home,
  onSaved,
  onDeleted,
  onClose,
}: {
  skill: SkillItem;
  cwd?: string;
  home?: string;
  onSaved: (name: string) => void;
  onDeleted: () => void;
  onClose: () => void;
}) {
  useLang();
  const [detail, setDetail] = useState<SkillDetail | null>(null);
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
      .get<SkillDetail>(`/api/skills/${encodeURIComponent(skill.name)}`, {
        cwd,
        path: skill.path ?? undefined,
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
  }, [skill.name, skill.path, cwd]);

  const editable = Boolean(skill.scope && detail && !detail.masked);
  const dirty = detail !== null && draft !== detail.text;

  const save = async () => {
    if (!skill.scope) return;
    setSaveError(null);
    setSaving(true);
    try {
      const body: Record<string, unknown> = { scope: skill.scope, text: draft };
      if (cwd) body.cwd = cwd;
      await http.put(`/api/skills/${encodeURIComponent(skill.name)}`, body);
      onSaved(skill.name);
    } catch (failure) {
      setSaveError(errorText(failure));
    } finally {
      setSaving(false);
    }
  };

  const remove = async () => {
    if (!skill.scope) return;
    if (!confirmAction(m("deleteConfirm", { scope: sourceLabel(skill.scope), name: skill.name }))) {
      return;
    }
    const ok = await attempt(async () => {
      const res = await http.del<{ kept?: string | null }>(
        withQuery(`/api/skills/${encodeURIComponent(skill.name)}`, { scope: skill.scope, cwd }),
      );
      if (res.kept) {
        toast(m("deletedKept", { name: skill.name, dir: tilde(res.kept, home) }));
      } else {
        toast(m("deleted", { name: skill.name }));
      }
    });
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
      detail={skill.name}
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
        <Badge>{sourceLabel(skill.source)}</Badge>
        {skill.plugin && <Badge>{skill.plugin}</Badge>}
        {skill.shadowed && <Badge tone="off">{m("shadowedBadge")}</Badge>}
        {skill.path && <code className="row-code">{tilde(skill.path, home)}</code>}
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
                : m("readOnlyNote", { source: sourceLabel(skill.source) })}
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

/* Skill list item --------------------------------------------------------- */

function SkillRow({
  skill,
  home,
  onOpen,
  onDelete,
}: {
  skill: SkillItem;
  home?: string;
  onOpen: () => void;
  onDelete: () => void | Promise<unknown>;
}) {
  return (
    <div className="item">
      <div className="item-main">
        <div className="item-title" data-mono>
          <span title={skill.name}>{skill.name}</span>
        </div>
        <div className="ext-badges">
          <Badge>{sourceLabel(skill.source)}</Badge>
          {skill.plugin && <Badge>{skill.plugin}</Badge>}
          {skill.shadowed && <Badge tone="off">{m("shadowedBadge")}</Badge>}
          {!skill.user_invocable && <Badge tone="off">{m("modelOnly")}</Badge>}
          {skill.disable_model_invocation && <Badge>{m("manualOnly")}</Badge>}
          {skill.context && <Badge>{skill.context}</Badge>}
        </div>
        {skill.description && (
          <div className="item-detail" title={skill.description}>
            {skill.description}
          </div>
        )}
        <div className="ext-meta-list">
          {skill.argument_hint && (
            <span>
              {m("flagArgs")}: <code>{skill.argument_hint}</code>
            </span>
          )}
          {skill.model && (
            <span>
              {m("flagModel")}: <code>{skill.model}</code>
            </span>
          )}
          {skill.effort && (
            <span>
              {m("flagEffort")}: <code>{skill.effort}</code>
            </span>
          )}
          {skill.agent && (
            <span>
              {m("flagAgent")}: <code>{skill.agent}</code>
            </span>
          )}
          {skill.shell && (
            <span>
              {m("flagShell")}: <code>{skill.shell}</code>
            </span>
          )}
          {skill.allowed_tools && skill.allowed_tools.length > 0 && (
            <span className="num" title={skill.allowed_tools.join(", ")}>
              {m("flagTools", { count: skill.allowed_tools.length })}
            </span>
          )}
          {skill.paths && skill.paths.length > 0 && (
            <span className="num" title={skill.paths.join(", ")}>
              {m("flagPaths", { count: skill.paths.length })}
            </span>
          )}
          {skill.hooks && skill.hooks.length > 0 && (
            <span>
              {m("flagHooks")}: <code>{skill.hooks.join(", ")}</code>
            </span>
          )}
        </div>
        {skill.shadowed && skill.shadowed_by && (
          <div className="ext-note">
            {skill.shadowed_by.path
              ? m("shadowedNotice", {
                  source: sourceLabel(skill.shadowed_by.source),
                  path: tilde(skill.shadowed_by.path, home),
                })
              : m("shadowedNoticeNoPath", { source: sourceLabel(skill.shadowed_by.source) })}
          </div>
        )}
        {skill.path && (
          <div className="item-meta" title={skill.path}>
            {tilde(skill.path, home)}
          </div>
        )}
      </div>
      <div className="item-actions">
        <Button kind="quiet" onClick={onOpen}>
          {skill.scope ? m("edit") : m("view")}
        </Button>
        {skill.scope && (
          <Button kind="danger" onClick={onDelete}>
            {m("delete")}
          </Button>
        )}
      </div>
    </div>
  );
}

/* Main Skills page -------------------------------------------------------- */

export function Skills({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const config = useConfig();
  const skillsConfigKey = JSON.stringify(config.data.values.skills ?? null);
  const resource = useResource(
    () => http.get<SkillsData>("/api/skills", { cwd }),
    `skills:${cwd ?? ""}:${skillsConfigKey}`,
  );
  const [sourceFilter, setSourceFilter] = useState<"all" | SkillSource>("all");
  const [query, setQuery] = useState("");
  const [creating, setCreating] = useState(false);
  const [selected, setSelected] = useState<SkillItem | null>(null);

  const removeSkill = async (skill: SkillItem) => {
    if (!skill.scope) return;
    if (!confirmAction(m("deleteConfirm", { scope: sourceLabel(skill.scope), name: skill.name }))) {
      return;
    }
    await attempt(async () => {
      const res = await http.del<{ kept?: string | null }>(
        withQuery(`/api/skills/${encodeURIComponent(skill.name)}`, { scope: skill.scope, cwd }),
      );
      await resource.reload();
      if (res.kept) {
        toast(m("deletedKept", { name: skill.name, dir: tilde(res.kept, home) }));
      } else {
        toast(m("deleted", { name: skill.name }));
      }
    });
  };

  const data = resource.data;
  const trimmed = query.trim().toLowerCase();
  const filtered = (data?.skills ?? []).filter((skill) => {
    if (sourceFilter !== "all" && skill.source !== sourceFilter) return false;
    if (!trimmed) return true;
    return (
      skill.name.toLowerCase().includes(trimmed) ||
      skill.description.toLowerCase().includes(trimmed) ||
      (skill.path?.toLowerCase().includes(trimmed) ?? false) ||
      (skill.plugin?.toLowerCase().includes(trimmed) ?? false)
    );
  });

  const countBySource = (source: SkillSource) =>
    (data?.skills ?? []).filter((skill) => skill.source === source).length;

  const grouped: { source: string; items: SkillItem[] }[] =
    sourceFilter === "all"
      ? [
          ...SOURCE_ORDER.map((source) => ({
            source,
            items: filtered.filter((skill) => skill.source === source),
          })),
          ...[
            ...new Set(
              filtered
                .map((skill) => skill.source)
                .filter((src) => !(SOURCE_ORDER as readonly string[]).includes(src)),
            ),
          ].map((source) => ({
            source,
            items: filtered.filter((skill) => skill.source === source),
          })),
        ].filter((group) => group.items.length > 0)
      : filtered.length > 0
        ? [{ source: sourceFilter, items: filtered }]
        : [];

  return (
    <div className="ext-root">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={
          <Button disabled={!data} onClick={() => setCreating(true)}>
            {m("newSkill")}
          </Button>
        }
      >
        <Section title={m("configSection")}>
          <ConfigRows
            paths={["skills.enabled", "skills.project_skills_dir", "skills.user_skills_dir"]}
          />
        </Section>

        {!data ? (
          resource.error ? (
            <Section title={m("discoveredSection")}>
              <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{resource.error}</span>
              </Empty>
            </Section>
          ) : (
            <Section title={m("discoveredSection")}>
              <p className="quiet">{m("loading")}</p>
            </Section>
          )
        ) : (
          <>
            {!data.enabled && (
              <div className="ext-notice" data-tone="live">
                <div className="ext-notice-body">{m("disabledNotice")}</div>
              </div>
            )}

            <Section
              title={m("discoveredSection")}
              note={m("discoveredCount", { count: data.skills.length })}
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
                  <Segmented<"all" | SkillSource>
                    value={sourceFilter}
                    label={m("filterLabel")}
                    options={[
                      { value: "all", label: m("all") },
                      {
                        value: "project",
                        label: `${m("sourceProject")} (${countBySource("project")})`,
                      },
                      { value: "user", label: `${m("sourceUser")} (${countBySource("user")})` },
                      {
                        value: "plugin",
                        label: `${m("sourcePlugin")} (${countBySource("plugin")})`,
                      },
                      {
                        value: "bundled",
                        label: `${m("sourceBundled")} (${countBySource("bundled")})`,
                      },
                    ]}
                    onChange={setSourceFilter}
                  />
                </div>
              </div>

              {grouped.length === 0 && (
                <Empty
                  action={
                    data.skills.length === 0 ? (
                      <Button onClick={() => setCreating(true)}>{m("newSkill")}</Button>
                    ) : undefined
                  }
                >
                  {data.skills.length === 0 ? m("emptyAll") : m("emptyFiltered")}
                </Empty>
              )}
            </Section>

            {grouped.map((group) => (
              <Section
                key={group.source}
                title={sourceLabel(group.source)}
                note={m("groupCount", { count: group.items.length })}
              >
                <div className="items">
                  {group.items.map((skill) => (
                    <SkillRow
                      key={skillKey(skill)}
                      skill={skill}
                      home={home}
                      onOpen={() => setSelected(skill)}
                      onDelete={() => removeSkill(skill)}
                    />
                  ))}
                </div>
              </Section>
            ))}
          </>
        )}
      </Page>

      {creating && data && (
        <CreateSkillDialog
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
        <SkillDetailDialog
          skill={selected}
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
