// Repository status, local branches and Git worktrees for the active project.

import { Plus, RefreshCw } from "lucide-react";
import { useState } from "react";
import { relativeTime, shortPath } from "../../core/format";
import { errorText, http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/settings-system.css";
import {
  attempt,
  Badge,
  Button,
  Dialog,
  Empty,
  Field,
  Page,
  Row,
  Section,
  TextInput,
  Toggle,
  toast,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Git & Worktrees",
    lead: "Repository status, local branches and linked worktrees for the current project.",
    refresh: "Refresh",
    loading: "Reading Git status…",
    retry: "Try again",
    notRepo: "This folder is not a Git repository.",
    status: "Repository status",
    branch: "Branch",
    detached: "detached",
    noCommits: "No commits yet",
    upstream: "Upstream",
    noUpstream: "None",
    aheadBehind: "+{ahead} ahead · -{behind} behind",
    workingTree: "Working tree",
    clean: "Clean",
    dirtyCount: "{count} changed",
    dirtyBreakdown: "{staged} staged · {unstaged} unstaged · {untracked} untracked",
    conflictsNote: "{count} conflicted file(s) need resolution.",
    rootLabel: "Repository root",
    truncatedNote: "Status listing exceeded the display limit and was truncated.",
    branches: "Branches",
    branchesNote: "Local branches ordered by most recent commit.",
    branchesEmpty: "No local branches yet.",
    branchFilter: "Filter branches",
    newBranch: "New branch",
    current: "current",
    checkout: "Checkout",
    checkedOut: "Switched to {name}.",
    branchCreated: "Created branch {name}.",
    branchCreatedSwitched: "Created and switched to {name}.",
    branchDialogTitle: "Create or checkout branch",
    branchNameLabel: "Branch name",
    branchNamePlaceholder: "feat/my-change",
    branchExistingHint: "This branch already exists and will be checked out.",
    branchFromLabel: "Start point (optional)",
    branchFromPlaceholder: "HEAD, branch, tag or commit",
    branchFromHint: "Leave empty to branch from the current HEAD.",
    branchSwitchLabel: "Checkout after creating",
    createBranch: "Create branch",
    switchBranch: "Checkout",
    worktrees: "Worktrees",
    worktreesNote: "New worktrees default to `{dir}` inside the project.",
    worktreesEmpty: "No linked worktrees yet. Create one to work on a branch in a separate folder.",
    newWorktree: "New worktree",
    mainWorktree: "main",
    locked: "locked",
    prunable: "prunable",
    outsideProject: "outside project",
    remove: "Remove",
    worktreeCreated: "Worktree created for {branch}.",
    worktreeRemoved: "Worktree removed.",
    wtDialogTitle: "New worktree",
    wtBranchLabel: "Branch",
    wtBranchHint: "Uses an existing branch, or creates a new branch if it does not exist yet.",
    wtPathLabel: "Path (optional)",
    wtPathHint: "Relative to the project folder. Leave empty to use `{default}`.",
    createWorktree: "Create worktree",
    removeDialogTitle: "Remove worktree",
    removeDialogBody: "Remove the linked worktree at `{path}`? The branch itself is kept.",
    removeForceLabel: "Force remove",
    removeForceHint: "Discard uncommitted changes inside this worktree.",
    removeConfirm: "Remove worktree",
    cancel: "Cancel",
  },
  {
    title: "Git 与工作树",
    lead: "当前项目的仓库状态、本地分支以及关联工作树。",
    refresh: "刷新",
    loading: "正在读取 Git 状态…",
    retry: "重试",
    notRepo: "此目录不是 Git 仓库。",
    status: "仓库状态",
    branch: "当前分支",
    detached: "游离 HEAD",
    noCommits: "尚无提交",
    upstream: "上游分支",
    noUpstream: "无",
    aheadBehind: "领先 +{ahead} · 落后 -{behind}",
    workingTree: "工作区",
    clean: "干净",
    dirtyCount: "{count} 项变更",
    dirtyBreakdown: "暂存 {staged} · 未暂存 {unstaged} · 未跟踪 {untracked}",
    conflictsNote: "有 {count} 个冲突文件需要处理。",
    rootLabel: "仓库根目录",
    truncatedNote: "变更文件超过显示上限，已截断。",
    branches: "分支",
    branchesNote: "按最近提交排序的本地分支。",
    branchesEmpty: "还没有本地分支。",
    branchFilter: "筛选分支",
    newBranch: "新建分支",
    current: "当前",
    checkout: "切换",
    checkedOut: "已切换到 {name}。",
    branchCreated: "已创建分支 {name}。",
    branchCreatedSwitched: "已创建并切换到 {name}。",
    branchDialogTitle: "创建或切换分支",
    branchNameLabel: "分支名称",
    branchNamePlaceholder: "feat/my-change",
    branchExistingHint: "该分支已存在，提交后会切换到该分支。",
    branchFromLabel: "起始点（可选）",
    branchFromPlaceholder: "HEAD、分支、标签或提交哈希",
    branchFromHint: "留空则从当前 HEAD 创建。",
    branchSwitchLabel: "创建后立即切换",
    createBranch: "创建分支",
    switchBranch: "切换分支",
    worktrees: "工作树",
    worktreesNote: "新工作树默认创建在项目内的 `{dir}` 目录中。",
    worktreesEmpty: "还没有关联工作树。创建一个工作树，即可在独立目录中处理分支。",
    newWorktree: "新建工作树",
    mainWorktree: "主工作树",
    locked: "已锁定",
    prunable: "可清理",
    outsideProject: "位于项目外",
    remove: "移除",
    worktreeCreated: "已为 {branch} 创建工作树。",
    worktreeRemoved: "已移除工作树。",
    wtDialogTitle: "新建工作树",
    wtBranchLabel: "分支",
    wtBranchHint: "若分支已存在则直接检出，否则自动创建新分支。",
    wtPathLabel: "路径（可选）",
    wtPathHint: "相对于项目目录。留空则默认使用 `{default}`。",
    createWorktree: "创建工作树",
    removeDialogTitle: "移除工作树",
    removeDialogBody: "确定移除位于 `{path}` 的工作树？分支本身会保留。",
    removeForceLabel: "强制移除",
    removeForceHint: "同时丢弃该工作树中未提交的更改。",
    removeConfirm: "移除工作树",
    cancel: "取消",
  },
);

interface StatusEntry {
  path: string;
  status: string;
}

interface GitStatusData {
  repository: boolean;
  root: string | null;
  branch: string | null;
  detached: boolean;
  head: string | null;
  upstream: string | null;
  ahead: number | null;
  behind: number | null;
  staged: StatusEntry[];
  unstaged: StatusEntry[];
  untracked: StatusEntry[];
  conflicted: StatusEntry[];
  truncated: boolean;
}

interface GitBranch {
  name: string;
  current: boolean;
  upstream: string | null;
  ahead: number | null;
  behind: number | null;
  sha: string;
  time: number | null;
  subject: string;
}

interface GitBranchesData {
  branches: GitBranch[];
  current: string | null;
}

interface GitWorktree {
  path: string;
  relative: string | null;
  branch: string | null;
  head: string | null;
  detached: boolean;
  locked: boolean;
  prunable: boolean;
  main: boolean;
  current: boolean;
}

interface GitWorktreesData {
  worktrees: GitWorktree[];
  directory: string;
}

interface GitPageData {
  status: GitStatusData;
  branches: GitBranchesData | null;
  worktrees: GitWorktreesData | null;
}

interface BranchActionResponse {
  branch: string;
  created: boolean;
  checked_out: boolean;
}

function unixToIso(seconds: number | null): string | null {
  if (!seconds) return null;
  return new Date(seconds * 1000).toISOString();
}

function CreateBranchDialog({
  cwd,
  existingNames,
  onClose,
  onDone,
}: {
  cwd?: string;
  existingNames: string[];
  onClose: () => void;
  onDone: () => Promise<void>;
}) {
  const [name, setName] = useState("");
  const [fromRef, setFromRef] = useState("");
  const [checkout, setCheckout] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const trimmed = name.trim();
  const exists = existingNames.includes(trimmed);

  const submit = async () => {
    if (!trimmed) return;
    setSaving(true);
    setError(null);
    try {
      const body: Record<string, unknown> = {
        cwd,
        name: trimmed,
        checkout: exists ? true : checkout,
      };
      if (!exists && fromRef.trim()) {
        body.from = fromRef.trim();
      }
      const res = await http.post<BranchActionResponse>("/api/git/branch", body);
      toast(
        !res.created
          ? m("checkedOut", { name: res.branch })
          : res.checked_out
            ? m("branchCreatedSwitched", { name: res.branch })
            : m("branchCreated", { name: res.branch }),
      );
      await onDone();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={m("branchDialogTitle")}
      onClose={onClose}
      size="sm"
      footer={
        <>
          <Button kind="quiet" disabled={saving} onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" busy={saving} disabled={!trimmed} onClick={submit}>
            {exists ? m("switchBranch") : m("createBranch")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field
        label={m("branchNameLabel")}
        hint={exists ? m("branchExistingHint") : undefined}
      >
        <TextInput
          value={name}
          onCommit={setName}
          label={m("branchNameLabel")}
          placeholder={m("branchNamePlaceholder")}
          suggest={existingNames}
          mono
          live
          autoFocus
          disabled={saving}
        />
      </Field>
      {!exists && (
        <>
          <Field label={m("branchFromLabel")} hint={m("branchFromHint")}>
            <TextInput
              value={fromRef}
              onCommit={setFromRef}
              label={m("branchFromLabel")}
              placeholder={m("branchFromPlaceholder")}
              suggest={existingNames}
              mono
              live
              disabled={saving}
            />
          </Field>
          <Row label={m("branchSwitchLabel")}>
            <Toggle
              checked={checkout}
              label={m("branchSwitchLabel")}
              disabled={saving}
              onChange={setCheckout}
            />
          </Row>
        </>
      )}
    </Dialog>
  );
}

function CreateWorktreeDialog({
  cwd,
  directory,
  branchNames,
  onClose,
  onDone,
}: {
  cwd?: string;
  directory: string;
  branchNames: string[];
  onClose: () => void;
  onDone: () => Promise<void>;
}) {
  const [branch, setBranch] = useState("");
  const [path, setPath] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const trimmedBranch = branch.trim();
  const defaultPath = `${directory}/${(trimmedBranch || "branch").replace(/\//g, "-")}`;

  const submit = async () => {
    if (!trimmedBranch) return;
    setSaving(true);
    setError(null);
    try {
      const body: Record<string, unknown> = { cwd, branch: trimmedBranch };
      if (path.trim()) body.path = path.trim();
      await http.post("/api/git/worktrees", body);
      toast(m("worktreeCreated", { branch: trimmedBranch }));
      await onDone();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={m("wtDialogTitle")}
      onClose={onClose}
      size="sm"
      footer={
        <>
          <Button kind="quiet" disabled={saving} onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="decide" busy={saving} disabled={!trimmedBranch} onClick={submit}>
            {m("createWorktree")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <Field label={m("wtBranchLabel")} hint={m("wtBranchHint")}>
        <TextInput
          value={branch}
          onCommit={setBranch}
          label={m("wtBranchLabel")}
          placeholder={m("branchNamePlaceholder")}
          suggest={branchNames}
          mono
          live
          autoFocus
          disabled={saving}
        />
      </Field>
      <Field
        label={m("wtPathLabel")}
        hint={inlineCode(m("wtPathHint", { default: defaultPath }))}
      >
        <TextInput
          value={path}
          onCommit={setPath}
          label={m("wtPathLabel")}
          placeholder={defaultPath}
          mono
          live
          disabled={saving}
        />
      </Field>
    </Dialog>
  );
}

function RemoveWorktreeDialog({
  cwd,
  worktree,
  onClose,
  onDone,
}: {
  cwd?: string;
  worktree: GitWorktree;
  onClose: () => void;
  onDone: () => Promise<void>;
}) {
  const [force, setForce] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const relative = worktree.relative ?? "";

  const submit = async () => {
    if (!relative) return;
    setRemoving(true);
    setError(null);
    try {
      await http.del("/api/git/worktrees", { cwd, path: relative, force });
      toast(m("worktreeRemoved"));
      await onDone();
      onClose();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setRemoving(false);
    }
  };

  return (
    <Dialog
      title={m("removeDialogTitle")}
      detail={worktree.branch ?? undefined}
      onClose={onClose}
      size="sm"
      footer={
        <>
          <Button kind="quiet" disabled={removing} onClick={onClose}>
            {m("cancel")}
          </Button>
          <Button kind="danger" busy={removing} onClick={submit}>
            {m("removeConfirm")}
          </Button>
        </>
      }
    >
      {error && <p className="inline-error">{error}</p>}
      <p className="quiet">{inlineCode(m("removeDialogBody", { path: relative }))}</p>
      <Row label={m("removeForceLabel")} hint={m("removeForceHint")}>
        <Toggle
          checked={force}
          label={m("removeForceLabel")}
          disabled={removing}
          onChange={setForce}
        />
      </Row>
    </Dialog>
  );
}

export function GitWorktrees({ cwd, home }: { cwd?: string; home?: string }) {
  const lang = useLang();
  const resource = useResource<GitPageData>(async () => {
    const status = await http.get<GitStatusData>("/api/git/status", { cwd });
    if (!status.repository) {
      return { status, branches: null, worktrees: null };
    }
    const [branches, worktrees] = await Promise.all([
      http.get<GitBranchesData>("/api/git/branches", { cwd }),
      http.get<GitWorktreesData>("/api/git/worktrees", { cwd }),
    ]);
    return { status, branches, worktrees };
  }, `git:${cwd ?? ""}`);

  const [branchFilter, setBranchFilter] = useState("");
  const [branchDialog, setBranchDialog] = useState(false);
  const [worktreeDialog, setWorktreeDialog] = useState(false);
  const [removingWorktree, setRemovingWorktree] = useState<GitWorktree | null>(null);

  const checkoutBranch = async (name: string) => {
    const ok = await attempt(async () => {
      await http.post("/api/git/branch", { cwd, name, checkout: true });
    }, m("checkedOut", { name }));
    if (ok) await resource.reload();
  };

  const refreshAction = (
    <Button kind="quiet" onClick={resource.reload}>
      <RefreshCw size={14} aria-hidden />
      {m("refresh")}
    </Button>
  );

  if (!resource.data) {
    return (
      <div className="sys-page">
        <Page title={m("title")} lead={m("lead")} actions={refreshAction}>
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

  const { status, branches, worktrees } = resource.data;

  if (!status.repository) {
    return (
      <div className="sys-page">
        <Page title={m("title")} lead={m("lead")} actions={refreshAction}>
          <Section note={cwd ? <span className="mono">{shortPath(cwd, home)}</span> : undefined}>
            <Empty>{m("notRepo")}</Empty>
          </Section>
        </Page>
      </div>
    );
  }

  const dirtyTotal =
    status.staged.length +
    status.unstaged.length +
    status.untracked.length +
    status.conflicted.length;
  const shortHead = status.head ? status.head.slice(0, 7) : null;
  const branchList = branches?.branches ?? [];
  const branchNames = branchList.map((item) => item.name);
  const filterQuery = branchFilter.trim().toLowerCase();
  const visibleBranches = filterQuery
    ? branchList.filter(
        (item) =>
          item.name.toLowerCase().includes(filterQuery) ||
          item.subject.toLowerCase().includes(filterQuery),
      )
    : branchList;
  const worktreeList = worktrees?.worktrees ?? [];
  const worktreeDir = worktrees?.directory ?? ".koder/worktrees";

  return (
    <div className="sys-page">
      <Page title={m("title")} lead={m("lead")} actions={refreshAction}>
        <Section
          title={m("status")}
          note={
            status.root ? (
              <span className="mono" title={status.root}>
                {shortPath(status.root, home)}
              </span>
            ) : undefined
          }
        >
          <div className="sys-stats">
            <div className="sys-stat">
              <span className="sys-stat-label">{m("branch")}</span>
              <span
                className="sys-stat-value"
                title={status.branch ?? shortHead ?? undefined}
              >
                {status.branch ?? (status.detached ? m("detached") : m("noCommits"))}
              </span>
              {shortHead && <span className="sys-stat-sub">{shortHead}</span>}
            </div>

            <div className="sys-stat">
              <span className="sys-stat-label">{m("upstream")}</span>
              <span className="sys-stat-value" title={status.upstream ?? undefined}>
                {status.upstream ?? m("noUpstream")}
              </span>
              {status.upstream && (status.ahead !== null || status.behind !== null) && (
                <span className="sys-stat-sub">
                  {m("aheadBehind", {
                    ahead: status.ahead ?? 0,
                    behind: status.behind ?? 0,
                  })}
                </span>
              )}
            </div>

            <div className="sys-stat">
              <span className="sys-stat-label">{m("workingTree")}</span>
              <span className="sys-stat-value">
                {dirtyTotal === 0 ? m("clean") : m("dirtyCount", { count: dirtyTotal })}
              </span>
              {dirtyTotal > 0 && (
                <span className="sys-stat-sub">
                  {m("dirtyBreakdown", {
                    staged: status.staged.length,
                    unstaged: status.unstaged.length,
                    untracked: status.untracked.length,
                  })}
                </span>
              )}
            </div>
          </div>

          {status.conflicted.length > 0 && (
            <p className="inline-error sys-note-bar">
              {m("conflictsNote", { count: status.conflicted.length })}
            </p>
          )}
          {status.truncated && <p className="sys-note-bar">{m("truncatedNote")}</p>}
        </Section>

        <Section
          title={m("branches")}
          note={m("branchesNote")}
          actions={
            <Button kind="plain" onClick={() => setBranchDialog(true)}>
              <Plus size={14} aria-hidden />
              {m("newBranch")}
            </Button>
          }
        >
          {branchList.length > 8 && (
            <div className="sys-filter-bar">
              <TextInput
                value={branchFilter}
                onCommit={setBranchFilter}
                label={m("branchFilter")}
                placeholder={m("branchFilter")}
                live
              />
            </div>
          )}

          {visibleBranches.length === 0 ? (
            <Empty>{m("branchesEmpty")}</Empty>
          ) : (
            <div className="items">
              {visibleBranches.map((item) => {
                const when = relativeTime(unixToIso(item.time), lang);
                const metaParts: string[] = [item.sha];
                if (item.upstream) {
                  const track =
                    item.ahead || item.behind
                      ? ` (+${item.ahead ?? 0}/-${item.behind ?? 0})`
                      : "";
                  metaParts.push(`${item.upstream}${track}`);
                }
                if (when) metaParts.push(when);

                return (
                  <div className="item sys-item" key={item.name}>
                    <div className="item-main">
                      <div className="item-title" data-mono>
                        <span title={item.name}>{item.name}</span>
                        {item.current && <Badge tone="live">{m("current")}</Badge>}
                      </div>
                      {item.subject && (
                        <div className="item-detail" title={item.subject}>
                          {item.subject}
                        </div>
                      )}
                      <div className="item-meta" title={metaParts.join(" · ")}>
                        {metaParts.join(" · ")}
                      </div>
                    </div>
                    <div className="item-actions">
                      {!item.current && (
                        <Button kind="plain" onClick={() => checkoutBranch(item.name)}>
                          {m("checkout")}
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Section>

        <Section
          title={m("worktrees")}
          note={inlineCode(m("worktreesNote", { dir: worktreeDir }))}
          actions={
            <Button kind="plain" onClick={() => setWorktreeDialog(true)}>
              <Plus size={14} aria-hidden />
              {m("newWorktree")}
            </Button>
          }
        >
          {worktreeList.length === 0 ? (
            <Empty
              action={
                <Button kind="plain" onClick={() => setWorktreeDialog(true)}>
                  <Plus size={14} aria-hidden />
                  {m("newWorktree")}
                </Button>
              }
            >
              {m("worktreesEmpty")}
            </Empty>
          ) : (
            <div className="items">
              {worktreeList.map((wt) => {
                const label =
                  wt.branch ??
                  (wt.head ? `${m("detached")} @ ${wt.head.slice(0, 7)}` : m("detached"));
                const removable = !wt.main && Boolean(wt.relative);
                const metaParts: string[] = [];
                if (wt.relative) metaParts.push(wt.relative);
                metaParts.push(shortPath(wt.path, home));
                if (wt.head) metaParts.push(wt.head.slice(0, 7));

                return (
                  <div className="item sys-item" key={wt.path}>
                    <div className="item-main">
                      <div className="item-title" data-mono>
                        <span title={label}>{label}</span>
                        {wt.main && <Badge>{m("mainWorktree")}</Badge>}
                        {wt.current && <Badge tone="live">{m("current")}</Badge>}
                        {wt.detached && <Badge tone="off">{m("detached")}</Badge>}
                        {wt.locked && <Badge tone="warn">{m("locked")}</Badge>}
                        {wt.prunable && <Badge tone="warn">{m("prunable")}</Badge>}
                        {!wt.main && !wt.relative && (
                          <Badge tone="off">{m("outsideProject")}</Badge>
                        )}
                      </div>
                      <div className="item-meta" title={wt.path}>
                        {metaParts.join(" · ")}
                      </div>
                    </div>
                    <div className="item-actions">
                      {removable && (
                        <Button
                          kind="danger"
                          onClick={() => setRemovingWorktree(wt)}
                        >
                          {m("remove")}
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Section>
      </Page>

      {branchDialog && (
        <CreateBranchDialog
          cwd={cwd}
          existingNames={branchNames}
          onClose={() => setBranchDialog(false)}
          onDone={resource.reload}
        />
      )}

      {worktreeDialog && (
        <CreateWorktreeDialog
          cwd={cwd}
          directory={worktreeDir}
          branchNames={branchNames}
          onClose={() => setWorktreeDialog(false)}
          onDone={resource.reload}
        />
      )}

      {removingWorktree && (
        <RemoveWorktreeDialog
          cwd={cwd}
          worktree={removingWorktree}
          onClose={() => setRemovingWorktree(null)}
          onDone={resource.reload}
        />
      )}
    </div>
  );
}
