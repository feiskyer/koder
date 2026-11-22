// Installed plugins and marketplaces, matching `koder plugin`.
// Plugins live under one root (~/.koder/plugins); enabling or disabling applies
// across every session.

import { ChevronDown, ChevronRight, ExternalLink, X } from "lucide-react";
import { useState } from "react";
import { errorText, http } from "../../core/http";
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
  TextInput,
  Toggle,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Plugins",
    lead: "Manage installed plugins and marketplaces. Enabling or disabling a plugin applies to every session.",
    loading: "Reading plugins…",
    retry: "Try again",
    installPlugin: "Install plugin",
    validatePath: "Validate path",
    addMarketplace: "Add marketplace",
    installedSection: "Installed plugins",
    installedNote: "Stored in {root}.",
    installedEmpty: "No plugins installed yet. Install one from a local directory or a marketplace below.",
    marketplacesSection: "Marketplaces",
    marketplacesNote: "Local directories or Git repositories that publish plugin catalogs.",
    marketplacesEmpty: "No marketplaces added yet. Add a local folder or repository to browse and install plugins.",
    scopeUser: "User",
    scopeProject: "Project",
    scopeLocal: "Local",
    disabledBadge: "disabled",
    unavailableBadge: "unavailable",
    installedBadge: "installed",
    installedVersionBadge: "installed v{version}",
    byAuthor: "by {author}",
    installedAt: "installed {date}",
    updatedAt: "updated {date}",
    homepage: "Homepage",
    capabilitiesShow: "Details",
    capabilitiesHide: "Hide details",
    capSkills: "Skills",
    capCommands: "Commands",
    capAgents: "Agents",
    capHooks: "Hooks",
    capMcp: "MCP servers",
    capCount: "{label}: {count}",
    toggleLabel: "Enable or disable {name}",
    enabledDone: "Enabled {name}",
    disabledDone: "Disabled {name}",
    validate: "Validate",
    validating: "Validating…",
    validOk: "Validation passed",
    validFailed: "Validation failed",
    dismiss: "Dismiss",
    uninstall: "Uninstall",
    uninstallConfirm: "Uninstall plugin “{name}”? Its files under the plugin root will be removed.",
    uninstalledDone: "Uninstalled {name}",
    update: "Update",
    updating: "Updating…",
    remove: "Remove",
    removeMarketplaceConfirm: "Remove marketplace “{name}”? Already installed plugins will remain.",
    removedMarketplaceDone: "Removed marketplace {name}",
    catalogToggle: "{count} plugins",
    catalogEmpty: "No plugins found in this marketplace.",
    install: "Install",
    reinstall: "Reinstall",
    installing: "Installing…",
    installFailed: "Install failed.",
    installedDone: "Installed {name}",
    installedGeneric: "Plugin installed",
    addedGeneric: "Marketplace added",
    // Dialogs
    installTitle: "Install plugin",
    sourceLabel: "Source",
    sourcePlaceholder: "plugin@marketplace or /path/to/plugin",
    sourceHint: "Give `name@marketplace` for a marketplace plugin, or a local directory path (relative paths start at the active project).",
    scopeLabel: "Scope label",
    scopeHint: "Recorded with the plugin metadata. Enabling or disabling always applies globally.",
    cancel: "Cancel",
    close: "Close",
    validateTitle: "Validate plugin directory",
    pathLabel: "Directory path",
    pathPlaceholder: "./my-plugin or /path/to/plugin",
    pathHint: "Checks `plugin.json` and component paths without installing.",
    addMarketplaceTitle: "Add marketplace",
    marketplaceSourceLabel: "Marketplace source",
    marketplaceSourcePlaceholder: "owner/repo, https://…git, or /path/to/dir",
    marketplaceSourceHint: "A GitHub `owner/repo`, a Git URL, or a local directory containing plugins.",
    addedMarketplaceDone: "Added marketplace {name}",
  },
  {
    title: "插件",
    lead: "管理已安装的插件和插件市场。启用或停用插件对所有会话生效。",
    loading: "正在读取插件…",
    retry: "重试",
    installPlugin: "安装插件",
    validatePath: "校验目录",
    addMarketplace: "添加市场",
    installedSection: "已安装插件",
    installedNote: "保存在 {root}。",
    installedEmpty: "还没有安装插件。可以从本地目录或下方的市场安装。",
    marketplacesSection: "插件市场",
    marketplacesNote: "提供插件目录的本地文件夹或 Git 仓库。",
    marketplacesEmpty: "还没有添加市场。添加一个本地目录或仓库后即可浏览并安装插件。",
    scopeUser: "用户",
    scopeProject: "项目",
    scopeLocal: "本地",
    disabledBadge: "已停用",
    unavailableBadge: "不可用",
    installedBadge: "已安装",
    installedVersionBadge: "已安装 v{version}",
    byAuthor: "作者 {author}",
    installedAt: "安装于 {date}",
    updatedAt: "更新于 {date}",
    homepage: "主页",
    capabilitiesShow: "详情",
    capabilitiesHide: "收起详情",
    capSkills: "技能",
    capCommands: "命令",
    capAgents: "代理",
    capHooks: "钩子",
    capMcp: "MCP 服务器",
    capCount: "{label}：{count}",
    toggleLabel: "启用或停用 {name}",
    enabledDone: "已启用 {name}",
    disabledDone: "已停用 {name}",
    validate: "校验",
    validating: "校验中…",
    validOk: "校验通过",
    validFailed: "校验未通过",
    dismiss: "收起",
    uninstall: "卸载",
    uninstallConfirm: "卸载插件“{name}”？其在插件根目录下的文件将被删除。",
    uninstalledDone: "已卸载 {name}",
    update: "更新",
    updating: "更新中…",
    remove: "移除",
    removeMarketplaceConfirm: "移除插件市场“{name}”？已安装的插件不会被删除。",
    removedMarketplaceDone: "已移除市场 {name}",
    catalogToggle: "{count} 个插件",
    catalogEmpty: "此市场中没有发现插件。",
    install: "安装",
    reinstall: "重新安装",
    installing: "安装中…",
    installFailed: "安装失败。",
    installedDone: "已安装 {name}",
    installedGeneric: "已安装插件",
    addedGeneric: "已添加市场",
    installTitle: "安装插件",
    sourceLabel: "来源",
    sourcePlaceholder: "plugin@marketplace 或 /path/to/plugin",
    sourceHint: "输入 `name@marketplace` 从市场安装，或填写本地目录路径（相对路径基于当前项目）。",
    scopeLabel: "作用域标签",
    scopeHint: "随插件元数据记录；启用与停用始终全局生效。",
    cancel: "取消",
    close: "关闭",
    validateTitle: "校验插件目录",
    pathLabel: "目录路径",
    pathPlaceholder: "./my-plugin 或 /path/to/plugin",
    pathHint: "检查 `plugin.json` 及各组件路径，不会执行安装。",
    addMarketplaceTitle: "添加插件市场",
    marketplaceSourceLabel: "市场来源",
    marketplaceSourcePlaceholder: "owner/repo、https://…git 或 /path/to/dir",
    marketplaceSourceHint: "GitHub `owner/repo`、Git 地址或包含插件的本地目录。",
    addedMarketplaceDone: "已添加市场 {name}",
  },
);

type InstallScope = "user" | "project" | "local";

interface PluginContribution {
  count: number;
  names: string[];
}

interface InstalledPlugin {
  name: string;
  version: string;
  description: string;
  author: string;
  homepage: string;
  scope: string;
  enabled: boolean;
  installed_at: string | null;
  marketplace: string | null;
  path: string;
  contributes: Record<string, PluginContribution>;
}

interface CatalogPlugin {
  name: string;
  version: string;
  description: string;
  installed: boolean;
  installed_version: string | null;
}

interface Marketplace {
  name: string;
  type: string;
  source: string;
  path: string;
  available: boolean;
  updated_at: string | null;
  plugin_count: number;
  plugins: CatalogPlugin[];
}

interface PluginsData {
  root: string;
  plugins: InstalledPlugin[];
  marketplaces: Marketplace[];
  errors: { path: string; error: string }[];
}

interface ActionResult {
  ok: boolean;
  output: string;
  name?: string;
}

const CAP_ORDER = ["skills", "commands", "agents", "hooks", "mcp"] as const;

const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

function formatDate(iso: string | null): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function capLabel(kind: string): string {
  if (kind === "skills") return m("capSkills");
  if (kind === "commands") return m("capCommands");
  if (kind === "agents") return m("capAgents");
  if (kind === "hooks") return m("capHooks");
  if (kind === "mcp") return m("capMcp");
  return kind;
}

function scopeLabel(scope: string): string {
  if (scope === "user") return m("scopeUser");
  if (scope === "project") return m("scopeProject");
  if (scope === "local") return m("scopeLocal");
  return scope;
}

/* Install plugin dialog --------------------------------------------------- */

function InstallPluginDialog({
  cwd,
  onInstalled,
  onClose,
}: {
  cwd?: string;
  onInstalled: (output: string) => void;
  onClose: () => void;
}) {
  useLang();
  const [source, setSource] = useState("");
  const [scope, setScope] = useState<InstallScope>("user");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setError(null);
    setBusy(true);
    try {
      const body: Record<string, unknown> = { source: source.trim(), scope };
      if (cwd) body.cwd = cwd;
      const result = await http.post<ActionResult>("/api/plugins/install", body);
      if (!result.ok) {
        setError(result.output || m("installFailed"));
        return;
      }
      onInstalled(result.output);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={m("installTitle")}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button
            kind="decide"
            disabled={busy || !source.trim()}
            busy={busy}
            onClick={submit}
          >
            {busy ? m("installing") : m("install")}
          </Button>
        </>
      }
    >
      {error && (
        <pre className="ext-pre" data-tone="warn">
          {error}
        </pre>
      )}
      <Field label={m("sourceLabel")} hint={inlineCode(m("sourceHint"))}>
        <TextInput
          value={source}
          mono
          live
          autoFocus
          label={m("sourceLabel")}
          placeholder={m("sourcePlaceholder")}
          onCommit={setSource}
        />
      </Field>
      <Field label={m("scopeLabel")} hint={m("scopeHint")}>
        <Segmented<InstallScope>
          value={scope}
          label={m("scopeLabel")}
          options={[
            { value: "user", label: m("scopeUser") },
            { value: "project", label: m("scopeProject") },
            { value: "local", label: m("scopeLocal") },
          ]}
          onChange={setScope}
        />
      </Field>
    </Dialog>
  );
}

/* Validate directory dialog ----------------------------------------------- */

function ValidatePathDialog({ cwd, onClose }: { cwd?: string; onClose: () => void }) {
  useLang();
  const [path, setPath] = useState("");
  const [result, setResult] = useState<ActionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setError(null);
    setResult(null);
    setBusy(true);
    try {
      const body: Record<string, unknown> = { path: path.trim() };
      if (cwd) body.cwd = cwd;
      setResult(await http.post<ActionResult>("/api/plugins/validate", body));
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={m("validateTitle")}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("close")}
          </Button>
          <Button
            kind="decide"
            disabled={busy || !path.trim()}
            busy={busy}
            onClick={submit}
          >
            {busy ? m("validating") : m("validate")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field label={m("pathLabel")} hint={inlineCode(m("pathHint"))}>
        <TextInput
          value={path}
          mono
          live
          autoFocus
          label={m("pathLabel")}
          placeholder={m("pathPlaceholder")}
          onCommit={setPath}
        />
      </Field>
      {result && (
        <div className="ext-panel" data-tone={result.ok ? undefined : "warn"}>
          <div className="ext-panel-head">
            <span className="ext-panel-title">
              {result.ok ? m("validOk") : m("validFailed")}
            </span>
          </div>
          {result.output && <pre className="ext-pre">{result.output}</pre>}
        </div>
      )}
    </Dialog>
  );
}

/* Add marketplace dialog -------------------------------------------------- */

function AddMarketplaceDialog({
  cwd,
  onAdded,
  onClose,
}: {
  cwd?: string;
  onAdded: (output: string, name?: string) => void;
  onClose: () => void;
}) {
  useLang();
  const [source, setSource] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setError(null);
    setBusy(true);
    try {
      const body: Record<string, unknown> = { source: source.trim() };
      if (cwd) body.cwd = cwd;
      const result = await http.post<ActionResult>("/api/plugins/marketplaces", body);
      onAdded(result.output, result.name);
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={m("addMarketplaceTitle")}
      onClose={onClose}
      footer={
        <>
          <Button kind="quiet" onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button
            kind="decide"
            disabled={busy || !source.trim()}
            busy={busy}
            onClick={submit}
          >
            {m("addMarketplace")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field label={m("marketplaceSourceLabel")} hint={inlineCode(m("marketplaceSourceHint"))}>
        <TextInput
          value={source}
          mono
          live
          autoFocus
          label={m("marketplaceSourceLabel")}
          placeholder={m("marketplaceSourcePlaceholder")}
          onCommit={setSource}
        />
      </Field>
    </Dialog>
  );
}

/* Main Plugins page ------------------------------------------------------- */

export function Plugins({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(() => http.get<PluginsData>("/api/plugins"), "plugins");
  const [dialog, setDialog] = useState<"install" | "validate" | "marketplace" | null>(null);
  const [expandedCaps, setExpandedCaps] = useState<Record<string, boolean>>({});
  const [collapsedCatalogs, setCollapsedCatalogs] = useState<Record<string, boolean>>({});
  const [validating, setValidating] = useState<Record<string, boolean>>({});
  const [validations, setValidations] = useState<Record<string, ActionResult>>({});
  const [toggling, setToggling] = useState<Record<string, boolean>>({});
  const [installingKey, setInstallingKey] = useState<Record<string, boolean>>({});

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

  const togglePlugin = async (plugin: InstalledPlugin, nextEnabled: boolean) => {
    setToggling((prev) => ({ ...prev, [plugin.name]: true }));
    try {
      const action = nextEnabled ? "enable" : "disable";
      const ok = await attempt(async () => {
        await http.post<ActionResult>(
          `/api/plugins/${encodeURIComponent(plugin.name)}/${action}`,
        );
        await resource.reload();
      }, nextEnabled ? m("enabledDone", { name: plugin.name }) : m("disabledDone", { name: plugin.name }));
      if (!ok) await resource.reload();
    } finally {
      setToggling((prev) => ({ ...prev, [plugin.name]: false }));
    }
  };

  const validateInstalled = async (plugin: InstalledPlugin) => {
    setValidating((prev) => ({ ...prev, [plugin.name]: true }));
    try {
      const body: Record<string, unknown> = { path: plugin.path };
      if (cwd) body.cwd = cwd;
      const result = await http.post<ActionResult>("/api/plugins/validate", body);
      setValidations((prev) => ({ ...prev, [plugin.name]: result }));
    } catch (failure) {
      setValidations((prev) => ({
        ...prev,
        [plugin.name]: { ok: false, output: errorText(failure) },
      }));
    } finally {
      setValidating((prev) => ({ ...prev, [plugin.name]: false }));
    }
  };

  const uninstallPlugin = async (plugin: InstalledPlugin) => {
    if (!confirmAction(m("uninstallConfirm", { name: plugin.name }))) return;
    await attempt(async () => {
      await http.del<ActionResult>(`/api/plugins/${encodeURIComponent(plugin.name)}`);
      await resource.reload();
    }, m("uninstalledDone", { name: plugin.name }));
  };

  const updateMarketplace = async (market: Marketplace) => {
    await attempt(async () => {
      const result = await http.post<ActionResult>(
        `/api/plugins/marketplaces/${encodeURIComponent(market.name)}/update`,
      );
      await resource.reload();
      if (result.output) toast(result.output);
    });
  };

  const removeMarketplace = async (market: Marketplace) => {
    if (!confirmAction(m("removeMarketplaceConfirm", { name: market.name }))) return;
    await attempt(async () => {
      await http.del<ActionResult>(
        `/api/plugins/marketplaces/${encodeURIComponent(market.name)}`,
      );
      await resource.reload();
    }, m("removedMarketplaceDone", { name: market.name }));
  };

  const quickInstall = async (market: Marketplace, entry: CatalogPlugin) => {
    const key = `${entry.name}@${market.name}`;
    setInstallingKey((prev) => ({ ...prev, [key]: true }));
    try {
      const body: Record<string, unknown> = { source: key, scope: "user" };
      if (cwd) body.cwd = cwd;
      const result = await http.post<ActionResult>("/api/plugins/install", body);
      if (!result.ok) {
        toast(result.output || m("installFailed"), "error");
        return;
      }
      toast(result.output || m("installedDone", { name: entry.name }));
      await resource.reload();
    } catch (failure) {
      toast(errorText(failure), "error");
    } finally {
      setInstallingKey((prev) => ({ ...prev, [key]: false }));
    }
  };

  return (
    <div className="ext-root">
      <Page
        title={m("title")}
        lead={m("lead")}
        actions={
          <>
            <Button kind="quiet" onClick={() => setDialog("validate")}>
              {m("validatePath")}
            </Button>
            <Button onClick={() => setDialog("install")}>{m("installPlugin")}</Button>
          </>
        }
      >
        {data.errors.length > 0 && (
          <div className="ext-notices">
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
          title={m("installedSection")}
          note={m("installedNote", { root: tilde(data.root, home) })}
        >
          {data.plugins.length === 0 ? (
            <Empty
              action={
                <Button onClick={() => setDialog("install")}>{m("installPlugin")}</Button>
              }
            >
              {m("installedEmpty")}
            </Empty>
          ) : (
            <div className="items">
              {data.plugins.map((plugin) => {
                const contributions = CAP_ORDER.map((kind) => ({
                  kind,
                  data: plugin.contributes[kind],
                })).filter((entry): entry is { kind: (typeof CAP_ORDER)[number]; data: PluginContribution } =>
                  Boolean(entry.data && entry.data.count > 0),
                );
                const capsOpen = Boolean(expandedCaps[plugin.name]);
                const validation = validations[plugin.name];
                const isValidating = Boolean(validating[plugin.name]);
                const isToggling = Boolean(toggling[plugin.name]);

                return (
                  <div className="ext-entry" key={plugin.name}>
                    <div className="item">
                      <div className="item-main">
                        <div className="item-title" data-mono>
                          <span title={plugin.name}>{plugin.name}</span>
                        </div>
                        <div className="ext-badges">
                          {plugin.version && (
                            <Badge>
                              <span className="num">v{plugin.version}</span>
                            </Badge>
                          )}
                          {plugin.scope && <Badge>{scopeLabel(plugin.scope)}</Badge>}
                          {plugin.marketplace && <Badge>@{plugin.marketplace}</Badge>}
                          {!plugin.enabled && (
                            <Badge tone="off">{m("disabledBadge")}</Badge>
                          )}
                        </div>
                        {plugin.description && (
                          <div className="item-detail" title={plugin.description}>
                            {plugin.description}
                          </div>
                        )}
                        <div className="ext-meta-list">
                          {plugin.author && <span>{m("byAuthor", { author: plugin.author })}</span>}
                          {plugin.installed_at && (
                            <span className="num">
                              {m("installedAt", { date: formatDate(plugin.installed_at) })}
                            </span>
                          )}
                          {plugin.homepage && (
                            <a
                              href={plugin.homepage}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="link"
                            >
                              {m("homepage")}{" "}
                              <ExternalLink size={11} strokeWidth={1.75} aria-hidden />
                            </a>
                          )}
                          <code title={plugin.path}>{tilde(plugin.path, home)}</code>
                        </div>
                        {contributions.length > 0 && (
                          <div className="ext-meta-list">
                            {contributions.map(({ kind, data: contrib }) => (
                              <span key={kind} className="num">
                                {m("capCount", { label: capLabel(kind), count: contrib.count })}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="item-actions">
                        <span className="ext-inline-toggle">
                          <Toggle
                            checked={plugin.enabled}
                            disabled={isToggling}
                            label={m("toggleLabel", { name: plugin.name })}
                            onChange={(next) => void togglePlugin(plugin, next)}
                          />
                        </span>
                        {contributions.length > 0 && (
                          <Button
                            kind="quiet"
                            onClick={() =>
                              setExpandedCaps((prev) => ({
                                ...prev,
                                [plugin.name]: !prev[plugin.name],
                              }))
                            }
                          >
                            {capsOpen ? m("capabilitiesHide") : m("capabilitiesShow")}
                          </Button>
                        )}
                        <Button
                          kind="quiet"
                          busy={isValidating}
                          onClick={() => validateInstalled(plugin)}
                        >
                          {isValidating ? m("validating") : m("validate")}
                        </Button>
                        <Button kind="danger" onClick={() => uninstallPlugin(plugin)}>
                          {m("uninstall")}
                        </Button>
                      </div>
                    </div>

                    {capsOpen && contributions.length > 0 && (
                      <div className="ext-panel">
                        <div className="ext-contrib-grid">
                          {contributions.map(({ kind, data: contrib }) => (
                            <div className="ext-contrib-row" key={kind}>
                              <span className="ext-contrib-kind">{capLabel(kind)}</span>
                              <div className="ext-contrib-names">
                                {contrib.names.map((itemName) => (
                                  <code key={itemName}>{itemName}</code>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {validation && (
                      <div className="ext-panel" data-tone={validation.ok ? undefined : "warn"}>
                        <div className="ext-panel-head">
                          <span className="ext-panel-title">
                            {validation.ok ? m("validOk") : m("validFailed")}
                          </span>
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label={m("dismiss")}
                            onClick={() =>
                              setValidations((prev) => {
                                const copy = { ...prev };
                                delete copy[plugin.name];
                                return copy;
                              })
                            }
                          >
                            <X size={14} strokeWidth={1.75} aria-hidden />
                          </button>
                        </div>
                        {validation.output && <pre className="ext-pre">{validation.output}</pre>}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </Section>

        <Section
          title={m("marketplacesSection")}
          note={m("marketplacesNote")}
          actions={
            <Button onClick={() => setDialog("marketplace")}>{m("addMarketplace")}</Button>
          }
        >
          {data.marketplaces.length === 0 ? (
            <Empty
              action={
                <Button onClick={() => setDialog("marketplace")}>{m("addMarketplace")}</Button>
              }
            >
              {m("marketplacesEmpty")}
            </Empty>
          ) : (
            <div className="items">
              {data.marketplaces.map((market) => {
                const catalogOpen = !collapsedCatalogs[market.name];
                return (
                  <div className="ext-entry" key={market.name}>
                    <div className="item">
                      <div className="item-main">
                        <div className="item-title" data-mono>
                          <span title={market.name}>{market.name}</span>
                        </div>
                        <div className="ext-badges">
                          <Badge>{market.type}</Badge>
                          <Badge>
                            <span className="num">
                              {m("catalogToggle", { count: market.plugin_count })}
                            </span>
                          </Badge>
                          {!market.available && (
                            <Badge tone="warn">{m("unavailableBadge")}</Badge>
                          )}
                        </div>
                        <div className="item-meta" title={market.source}>
                          {tilde(market.source, home)}
                        </div>
                        {market.updated_at && (
                          <div className="ext-meta-list">
                            <span className="num">
                              {m("updatedAt", { date: formatDate(market.updated_at) })}
                            </span>
                          </div>
                        )}
                      </div>

                      <div className="item-actions">
                        {market.plugins.length > 0 && (
                          <Button
                            kind="quiet"
                            onClick={() =>
                              setCollapsedCatalogs((prev) => ({
                                ...prev,
                                [market.name]: !prev[market.name],
                              }))
                            }
                          >
                            {catalogOpen ? (
                              <ChevronDown size={14} strokeWidth={1.75} aria-hidden />
                            ) : (
                              <ChevronRight size={14} strokeWidth={1.75} aria-hidden />
                            )}
                            <span className="num">
                              {m("catalogToggle", { count: market.plugin_count })}
                            </span>
                          </Button>
                        )}
                        <Button kind="quiet" onClick={() => updateMarketplace(market)}>
                          {m("update")}
                        </Button>
                        <Button kind="danger" onClick={() => removeMarketplace(market)}>
                          {m("remove")}
                        </Button>
                      </div>
                    </div>

                    {catalogOpen && market.plugins.length > 0 && (
                      <div className="ext-sublist">
                        {market.plugins.map((entry) => {
                          const key = `${entry.name}@${market.name}`;
                          const busy = Boolean(installingKey[key]);
                          const versionDiffers =
                            entry.installed &&
                            Boolean(entry.version) &&
                            Boolean(entry.installed_version) &&
                            entry.installed_version !== entry.version;

                          return (
                            <div className="ext-subrow" key={entry.name}>
                              <div className="item-main">
                                <div className="item-title" data-mono>
                                  <span title={entry.name}>{entry.name}</span>
                                  {entry.version && (
                                    <Badge>
                                      <span className="num">v{entry.version}</span>
                                    </Badge>
                                  )}
                                </div>
                                {entry.description && (
                                  <div className="item-detail" title={entry.description}>
                                    {entry.description}
                                  </div>
                                )}
                              </div>
                              <div className="item-actions">
                                {entry.installed && (
                                  <Badge tone="live">
                                    {entry.installed_version
                                      ? m("installedVersionBadge", {
                                          version: entry.installed_version,
                                        })
                                      : m("installedBadge")}
                                  </Badge>
                                )}
                                {(!entry.installed || versionDiffers) && (
                                  <Button
                                    kind="plain"
                                    busy={busy}
                                    onClick={() => quickInstall(market, entry)}
                                  >
                                    {busy
                                      ? m("installing")
                                      : versionDiffers
                                        ? m("reinstall")
                                        : m("install")}
                                  </Button>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                    {catalogOpen && market.plugins.length === 0 && (
                      <p className="ext-empty-note">{m("catalogEmpty")}</p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </Section>
      </Page>

      {dialog === "install" && (
        <InstallPluginDialog
          cwd={cwd}
          onClose={() => setDialog(null)}
          onInstalled={(output) => {
            setDialog(null);
            toast(output || m("installedGeneric"));
            void resource.reload();
          }}
        />
      )}

      {dialog === "validate" && (
        <ValidatePathDialog cwd={cwd} onClose={() => setDialog(null)} />
      )}

      {dialog === "marketplace" && (
        <AddMarketplaceDialog
          cwd={cwd}
          onClose={() => setDialog(null)}
          onAdded={(output, name) => {
            setDialog(null);
            toast(output || (name ? m("addedMarketplaceDone", { name }) : m("addedGeneric")));
            void resource.reload();
          }}
        />
      )}
    </div>
  );
}
