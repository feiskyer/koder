// Scheduled prompts run by this gateway, each in its own session.

import {
  ArrowUp,
  ChevronRight,
  Clock,
  ExternalLink,
  Folder,
  FolderGit2,
  Menu,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type DirectoryListing } from "../../core/api";
import { parseTime, relativeTime, shortPath } from "../../core/format";
import { errorText, http } from "../../core/http";
import { navigate, sessionPath } from "../../core/router";
import { store } from "../../core/store";
import { defineMessages, t, useLang } from "../../i18n";
import {
  attempt,
  Badge,
  Button,
  confirmAction,
  Dialog,
  Empty,
  Field,
  Segmented,
  Select,
  TextArea,
  TextInput,
  toast,
  Toggle,
  useResource,
  type Option,
} from "../../ui/form";
import { TailPath } from "../../ui/Inline";
import "../../styles/automations.css";

/* Types matching koder_agent/web/api/automations.py ------------------------- */

type ScheduleKind = "interval" | "daily" | "cron";

type Schedule =
  | { kind: "interval"; minutes: number }
  | { kind: "daily"; time: string; weekdays?: number[] }
  | { kind: "cron"; expression: string };

type PermissionModeValue = "default" | "acceptEdits" | "plan" | "dontAsk" | "strict" | "bypass";

interface AutomationRun {
  at: string;
  trigger: string;
  session_id: string | null;
  outcome: string;
  error?: string;
}

interface AutomationItem {
  id: string;
  name: string;
  prompt: string;
  cwd: string;
  schedule: Schedule;
  enabled: boolean;
  permission_mode: PermissionModeValue;
  created_at: string | null;
  next_run: string | null;
  last_run: AutomationRun | null;
  runs: AutomationRun[];
  activity: "starting" | "running" | "needs_input" | null;
}

interface AutomationsResponse {
  automations: AutomationItem[];
  now: string;
  timezone: string;
  home: string;
  limit: number;
}

interface PreviewResponse {
  runs: string[];
  timezone: string;
}

interface AutomationDraft {
  id: string | null;
  name: string;
  prompt: string;
  cwd: string;
  permission_mode: PermissionModeValue;
  enabled: boolean;
  scheduleKind: ScheduleKind;
  intervalMinutes: string;
  dailyTime: string;
  dailyWeekdays: number[];
  cronExpression: string;
}

/* Copy --------------------------------------------------------------------- */

const m = defineMessages(
  {
    title: "Automations",
    lead: "Scheduled prompts run by this gateway in local time, each starting a session of its own.",
    newAutomation: "New automation",
    fromTemplate: "From template",
    hideTemplates: "Hide templates",
    refresh: "Refresh",
    loading: "Loading automations…",
    retry: "Try again",
    limitReached: "Limit of {limit} automations reached. Delete one before creating another.",
    filterLabel: "Filter automations",
    filterAll: "All ({count})",
    filterEnabled: "Enabled ({count})",
    filterPaused: "Paused ({count})",
    searchPlaceholder: "Filter by name, prompt, project or schedule",
    clearSearch: "Clear search",
    emptyTitle:
      "No automations yet. Create one or start from a template below to run recurring prompts automatically.",
    emptyFiltered: "No automation matches the current filter.",
    clearFilter: "Show all",
    templatesTitle: "Recommended templates",
    templatesNote: "Pick a starting point and adjust the prompt, project or schedule before saving.",
    tplDailyName: "Daily brief",
    tplDailyDesc: "Summarize recent commits, open TODOs and working tree status every weekday morning.",
    tplDailyPrompt:
      "Prepare a concise daily brief for this project: summarize commits from the last 24 hours, list any uncommitted changes or failing checks, and highlight open TODOs worth attention today.",
    tplWeeklyName: "Weekly review",
    tplWeeklyDesc: "Compile the week's progress, key diffs and unfinished items every Friday afternoon.",
    tplWeeklyPrompt:
      "Write a concise weekly engineering review for this project: summarize completed work and notable commits from the past 7 days, call out open risks or regressions, and list recommended priorities for next week.",
    tplIssueName: "Issue scan",
    tplIssueDesc: "Inspect recent changes for bugs, edge cases and missing test coverage.",
    tplIssuePrompt:
      "Review recent changes in this repository and scan for potential bugs, unhandled error paths, security concerns and missing tests. Report concrete findings with file paths and line numbers without editing files.",
    tplBranchName: "Branch cleanup",
    tplBranchDesc: "Check local branches for merged or stale work and propose a cleanup list.",
    tplBranchPrompt:
      "Inspect local and remote-tracking Git branches in this repository. List branches that are already merged or appear stale with their last commit date, and ask before deleting any branch.",
    statusEnabled: "Enabled",
    statusPaused: "Paused",
    statusRunning: "Running",
    statusStarting: "Starting",
    statusNeedsInput: "Needs you",
    pauseLabel: "Pause {name}",
    resumeLabel: "Resume {name}",
    pausedToast: "Paused “{name}”.",
    resumedToast: "Resumed “{name}”.",
    runNow: "Run now",
    runningNow: "Starting…",
    runStarted: "Started a session for “{name}”.",
    runFailed: "Run failed: {error}",
    openSession: "Open session",
    edit: "Edit",
    delete: "Delete",
    deleteConfirm: "Delete automation “{name}” and its run history? Past sessions are kept.",
    deletedToast: "Deleted “{name}”.",
    nextRun: "Next: {time}",
    lastRun: "Last: {time}",
    noRunsYet: "No runs yet",
    historyCount: "Run history ({count})",
    triggerManual: "manual",
    triggerSchedule: "scheduled",
    outcomeStarted: "started",
    outcomeFailed: "failed",
    schedEveryMinute: "Every minute",
    schedEveryMinutes: "Every {n} minutes",
    schedEveryHour: "Every hour",
    schedEveryHours: "Every {n} hours",
    schedEveryDay: "Every day",
    schedEveryDays: "Every {n} days",
    schedEveryHM: "Every {h}h {m}m",
    schedDaily: "Daily at {time}",
    schedWeekdays: "Weekdays at {time}",
    schedWeekends: "Weekends at {time}",
    schedDaysAt: "{days} at {time}",
    schedCron: "Cron",
    day0: "Sun",
    day1: "Mon",
    day2: "Tue",
    day3: "Wed",
    day4: "Thu",
    day5: "Fri",
    day6: "Sat",
    dialogCreate: "New automation",
    dialogEdit: "Edit automation",
    fieldName: "Name",
    fieldNamePlaceholder: "Daily project brief",
    fieldNameHintCreate: "Optional. Leave blank to derive a name from the prompt.",
    fieldPrompt: "Prompt",
    fieldPromptPlaceholder: "Describe the task Koder should run on each occurrence…",
    fieldCwd: "Project directory",
    fieldCwdPlaceholder: "/path/to/project",
    browse: "Browse",
    closeBrowse: "Hide",
    useFolder: "Use folder",
    parentFolder: "Parent folder",
    noSubfolders: "No folders here.",
    fieldMode: "Permission mode",
    modeDefault: "Ask before changes (default)",
    modeAcceptEdits: "Accept edits (acceptEdits)",
    modePlan: "Plan only (plan)",
    modeDontAsk: "Don't ask (dontAsk)",
    modeStrict: "Strict (strict)",
    modeBypass: "Bypass approvals (bypass)",
    modeBypassWarn:
      "Bypass runs commands and edits files without asking. Use it only in a directory you can afford to lose.",
    fieldSchedule: "Schedule",
    kindInterval: "Interval",
    kindDaily: "Daily",
    kindCron: "Cron",
    intervalMinutes: "Minutes between runs",
    dailyTime: "Time (local 24-hour)",
    dailyDays: "Days of week",
    presetEveryDay: "Every day",
    presetWeekdays: "Weekdays",
    cronExpression: "Cron expression (5 fields)",
    cronHint: "minute hour day month weekday · local time (0 = Sunday)",
    previewTitle: "Upcoming runs",
    previewChecking: "Checking schedule…",
    fieldEnabled: "Enabled",
    fieldEnabledHint: "Paused automations keep their schedule but do not start automatically.",
    cancel: "Cancel",
    create: "Create automation",
    save: "Save changes",
    createdToast: "Created “{name}”.",
    savedToast: "Saved “{name}”.",
    errInterval: "Enter a whole number of minutes from 1 to 527040.",
    errTime: "Enter a valid time in HH:MM format (00:00 to 23:59).",
    errCron: "Enter a 5-field cron expression.",
    errNameRequired: "Name is required.",
    errPromptRequired: "Prompt is required.",
  },
  {
    title: "自动化",
    lead: "由当前网关按本机时间定时运行的提示，每次执行都会启动一个独立会话。",
    newAutomation: "新建自动化",
    fromTemplate: "从模板创建",
    hideTemplates: "收起模板",
    refresh: "刷新",
    loading: "正在加载自动化…",
    retry: "重试",
    limitReached: "已达到 {limit} 个自动化上限，请先删除一个再新建。",
    filterLabel: "筛选自动化",
    filterAll: "全部（{count}）",
    filterEnabled: "已启用（{count}）",
    filterPaused: "已暂停（{count}）",
    searchPlaceholder: "按名称、提示词、项目路径或计划搜索",
    clearSearch: "清空搜索",
    emptyTitle: "还没有自动化。新建一个，或从下方推荐模板开始定期运行任务。",
    emptyFiltered: "没有符合当前筛选条件的自动化。",
    clearFilter: "显示全部",
    templatesTitle: "推荐模板",
    templatesNote: "选一个模板作为起点，保存前可以自由调整提示词、项目目录和计划。",
    tplDailyName: "每日简报",
    tplDailyDesc: "每个工作日早上汇总最近提交、待办 TODO 与工作区状态。",
    tplDailyPrompt:
      "为当前项目生成一份简明的每日简报：汇总过去 24 小时的提交记录、列出未提交的改动或失败检查，并标出今天值得关注的 TODO。",
    tplWeeklyName: "每周回顾",
    tplWeeklyDesc: "每周五下午整理本周进展、关键改动与待跟进事项。",
    tplWeeklyPrompt:
      "为当前项目撰写一份简明的每周研发回顾：总结过去 7 天完成的工作与重要提交，指出尚未解决的风险或回归问题，并列出下周建议优先级。",
    tplIssueName: "问题扫描",
    tplIssueDesc: "检查近期改动中的潜在缺陷、边界情况与缺失测试。",
    tplIssuePrompt:
      "审查此仓库近期的改动，排查潜在 bug、未处理的错误路径、安全隐患以及缺少测试的地方。只报告带文件路径和行号的具体发现，不要修改文件。",
    tplBranchName: "分支清理",
    tplBranchDesc: "检查已合并或过期的本地分支，给出清理建议清单。",
    tplBranchPrompt:
      "检查当前仓库的本地分支与远程跟踪分支，列出已合并或长期未更新的分支及其最近提交日期，并在删除任何分支前先征求确认。",
    statusEnabled: "已启用",
    statusPaused: "已暂停",
    statusRunning: "运行中",
    statusStarting: "启动中",
    statusNeedsInput: "等你处理",
    pauseLabel: "暂停 {name}",
    resumeLabel: "恢复 {name}",
    pausedToast: "已暂停“{name}”。",
    resumedToast: "已启用“{name}”。",
    runNow: "立即运行",
    runningNow: "正在启动…",
    runStarted: "已为“{name}”启动会话。",
    runFailed: "运行失败：{error}",
    openSession: "打开会话",
    edit: "编辑",
    delete: "删除",
    deleteConfirm: "删除自动化“{name}”及其运行记录？已生成的历史会话会保留。",
    deletedToast: "已删除“{name}”。",
    nextRun: "下次：{time}",
    lastRun: "上次：{time}",
    noRunsYet: "暂无运行记录",
    historyCount: "运行历史（{count}）",
    triggerManual: "手动",
    triggerSchedule: "定时",
    outcomeStarted: "已启动",
    outcomeFailed: "失败",
    schedEveryMinute: "每分钟",
    schedEveryMinutes: "每 {n} 分钟",
    schedEveryHour: "每小时",
    schedEveryHours: "每 {n} 小时",
    schedEveryDay: "每天",
    schedEveryDays: "每 {n} 天",
    schedEveryHM: "每 {h} 小时 {m} 分钟",
    schedDaily: "每天 {time}",
    schedWeekdays: "工作日 {time}",
    schedWeekends: "周末 {time}",
    schedDaysAt: "{days} {time}",
    schedCron: "Cron",
    day0: "周日",
    day1: "周一",
    day2: "周二",
    day3: "周三",
    day4: "周四",
    day5: "周五",
    day6: "周六",
    dialogCreate: "新建自动化",
    dialogEdit: "编辑自动化",
    fieldName: "名称",
    fieldNamePlaceholder: "每日项目简报",
    fieldNameHintCreate: "可选。留空将自动取提示词开头作为名称。",
    fieldPrompt: "提示词",
    fieldPromptPlaceholder: "描述 Koder 每次触发时需要执行的任务…",
    fieldCwd: "项目目录",
    fieldCwdPlaceholder: "/path/to/project",
    browse: "浏览",
    closeBrowse: "收起",
    useFolder: "使用此目录",
    parentFolder: "上级目录",
    noSubfolders: "这里没有子目录。",
    fieldMode: "权限模式",
    modeDefault: "修改前询问 (default)",
    modeAcceptEdits: "自动接受编辑 (acceptEdits)",
    modePlan: "仅计划 (plan)",
    modeDontAsk: "不询问 (dontAsk)",
    modeStrict: "严格 (strict)",
    modeBypass: "跳过审批 (bypass)",
    modeBypassWarn: "跳过审批会不经询问运行命令和修改文件，只应在可承受损失的目录中使用。",
    fieldSchedule: "计划",
    kindInterval: "定时间隔",
    kindDaily: "每日定时",
    kindCron: "Cron 表达式",
    intervalMinutes: "间隔分钟数",
    dailyTime: "触发时间（本机 24 小时制）",
    dailyDays: "重复日期",
    presetEveryDay: "每天",
    presetWeekdays: "工作日",
    cronExpression: "Cron 表达式（5 段）",
    cronHint: "分 时 日 月 周 · 本机时间（0 表示周日）",
    previewTitle: "接下来的运行时间",
    previewChecking: "正在校验计划…",
    fieldEnabled: "启用此自动化",
    fieldEnabledHint: "暂停后会保留计划配置，但不会自动触发运行。",
    cancel: "取消",
    create: "创建自动化",
    save: "保存修改",
    createdToast: "已创建“{name}”。",
    savedToast: "已保存“{name}”。",
    errInterval: "请输入 1 到 527040 之间的整数分钟。",
    errTime: "请输入有效的 HH:MM 时间（00:00 至 23:59）。",
    errCron: "请输入 5 段 Cron 表达式。",
    errNameRequired: "名称不能为空。",
    errPromptRequired: "提示词不能为空。",
  },
);

/* Constants & helpers ------------------------------------------------------- */

const WEEKDAY_ORDER = [1, 2, 3, 4, 5, 6, 0] as const;
const MAX_INTERVAL_MINUTES = 366 * 24 * 60;
const TIME_RE = /^([01]\d|2[0-3]):([0-5]\d)$/;

interface TemplateDef {
  id: string;
  nameKey: "tplDailyName" | "tplWeeklyName" | "tplIssueName" | "tplBranchName";
  descKey: "tplDailyDesc" | "tplWeeklyDesc" | "tplIssueDesc" | "tplBranchDesc";
  promptKey: "tplDailyPrompt" | "tplWeeklyPrompt" | "tplIssuePrompt" | "tplBranchPrompt";
  schedule: Schedule;
  permission_mode: PermissionModeValue;
}

const TEMPLATES: TemplateDef[] = [
  {
    id: "daily-brief",
    nameKey: "tplDailyName",
    descKey: "tplDailyDesc",
    promptKey: "tplDailyPrompt",
    schedule: { kind: "daily", time: "09:00", weekdays: [1, 2, 3, 4, 5] },
    permission_mode: "plan",
  },
  {
    id: "weekly-review",
    nameKey: "tplWeeklyName",
    descKey: "tplWeeklyDesc",
    promptKey: "tplWeeklyPrompt",
    schedule: { kind: "daily", time: "17:00", weekdays: [5] },
    permission_mode: "plan",
  },
  {
    id: "issue-scan",
    nameKey: "tplIssueName",
    descKey: "tplIssueDesc",
    promptKey: "tplIssuePrompt",
    schedule: { kind: "daily", time: "08:30", weekdays: [1, 2, 3, 4, 5] },
    permission_mode: "plan",
  },
  {
    id: "branch-cleanup",
    nameKey: "tplBranchName",
    descKey: "tplBranchDesc",
    promptKey: "tplBranchPrompt",
    schedule: { kind: "cron", expression: "0 10 * * 1" },
    permission_mode: "default",
  },
];

const INTERVAL_PRESETS = [
  { label: "15m", minutes: 15 },
  { label: "30m", minutes: 30 },
  { label: "1h", minutes: 60 },
  { label: "6h", minutes: 360 },
  { label: "24h", minutes: 1440 },
];

const CRON_PRESETS = ["*/30 * * * *", "0 9 * * 1-5", "0 18 * * 5", "0 10 * * 1"];

function dayName(day: number): string {
  return m(`day${day}` as "day0");
}

function sameDays(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function formatIntervalMono(minutes: number): string {
  if (minutes % 1440 === 0) return `${minutes / 1440}d`;
  if (minutes % 60 === 0) return `${minutes / 60}h`;
  return `${minutes}m`;
}

function describeSchedule(schedule: Schedule): { human: string; mono: string } {
  if (schedule.kind === "interval") {
    const n = schedule.minutes;
    let human: string;
    if (n === 1) human = m("schedEveryMinute");
    else if (n < 60) human = m("schedEveryMinutes", { n });
    else if (n === 60) human = m("schedEveryHour");
    else if (n === 1440) human = m("schedEveryDay");
    else if (n % 1440 === 0) human = m("schedEveryDays", { n: n / 1440 });
    else if (n % 60 === 0) human = m("schedEveryHours", { n: n / 60 });
    else human = m("schedEveryHM", { h: Math.floor(n / 60), m: n % 60 });
    return { human, mono: `every ${formatIntervalMono(n)}` };
  }
  if (schedule.kind === "daily") {
    const days = schedule.weekdays ? [...schedule.weekdays].sort((a, b) => a - b) : [];
    const monoDays =
      days.length === 0 || days.length === 7
        ? "*"
        : sameDays(days, [1, 2, 3, 4, 5])
          ? "1-5"
          : days.join(",");
    const mono = `${schedule.time} · dow:${monoDays}`;
    if (days.length === 0 || days.length === 7) {
      return { human: m("schedDaily", { time: schedule.time }), mono: schedule.time };
    }
    if (sameDays(days, [1, 2, 3, 4, 5])) {
      return { human: m("schedWeekdays", { time: schedule.time }), mono };
    }
    if (sameDays(days, [0, 6])) {
      return { human: m("schedWeekends", { time: schedule.time }), mono };
    }
    const ordered = WEEKDAY_ORDER.filter((d) => days.includes(d));
    return {
      human: m("schedDaysAt", { days: ordered.map(dayName).join(", "), time: schedule.time }),
      mono,
    };
  }
  return { human: m("schedCron"), mono: schedule.expression };
}

function formatDateTime(stamp: string | null | undefined, lang: string): string {
  const date = parseTime(stamp);
  if (!date) return "";
  return date.toLocaleString(lang === "zh" ? "zh-CN" : "en-US", {
    month: "short",
    day: "numeric",
    weekday: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function modeBadgeTone(mode: PermissionModeValue): "plain" | "live" | "warn" {
  if (mode === "bypass" || mode === "dontAsk") return "warn";
  if (mode === "plan") return "live";
  return "plain";
}

function modeOptions(): Option<PermissionModeValue>[] {
  return [
    { value: "default", label: m("modeDefault") },
    { value: "acceptEdits", label: m("modeAcceptEdits") },
    { value: "plan", label: m("modePlan") },
    { value: "dontAsk", label: m("modeDontAsk") },
    { value: "strict", label: m("modeStrict") },
    { value: "bypass", label: m("modeBypass") },
  ];
}

function draftFromDefault(defaultCwd: string): AutomationDraft {
  return {
    id: null,
    name: "",
    prompt: "",
    cwd: defaultCwd,
    permission_mode: "default",
    enabled: true,
    scheduleKind: "daily",
    intervalMinutes: "60",
    dailyTime: "09:00",
    dailyWeekdays: [1, 2, 3, 4, 5],
    cronExpression: "0 9 * * 1-5",
  };
}

function draftFromTemplate(tpl: TemplateDef, defaultCwd: string): AutomationDraft {
  const base = draftFromDefault(defaultCwd);
  const sched = tpl.schedule;
  return {
    ...base,
    name: m(tpl.nameKey),
    prompt: m(tpl.promptKey),
    permission_mode: tpl.permission_mode,
    scheduleKind: sched.kind,
    intervalMinutes: sched.kind === "interval" ? String(sched.minutes) : base.intervalMinutes,
    dailyTime: sched.kind === "daily" ? sched.time : base.dailyTime,
    dailyWeekdays: sched.kind === "daily" ? (sched.weekdays ?? []) : base.dailyWeekdays,
    cronExpression: sched.kind === "cron" ? sched.expression : base.cronExpression,
  };
}

function draftFromItem(item: AutomationItem): AutomationDraft {
  const sched = item.schedule;
  return {
    id: item.id,
    name: item.name,
    prompt: item.prompt,
    cwd: item.cwd,
    permission_mode: item.permission_mode,
    enabled: item.enabled,
    scheduleKind: sched.kind,
    intervalMinutes: sched.kind === "interval" ? String(sched.minutes) : "60",
    dailyTime: sched.kind === "daily" ? sched.time : "09:00",
    dailyWeekdays: sched.kind === "daily" ? (sched.weekdays ?? []) : [],
    cronExpression: sched.kind === "cron" ? sched.expression : "0 9 * * 1-5",
  };
}

function buildSchedule(draft: AutomationDraft): { schedule: Schedule | null; error: string | null } {
  if (draft.scheduleKind === "interval") {
    const raw = draft.intervalMinutes.trim();
    if (!/^\d+$/.test(raw)) return { schedule: null, error: m("errInterval") };
    const minutes = Number(raw);
    if (!Number.isInteger(minutes) || minutes < 1 || minutes > MAX_INTERVAL_MINUTES) {
      return { schedule: null, error: m("errInterval") };
    }
    return { schedule: { kind: "interval", minutes }, error: null };
  }
  if (draft.scheduleKind === "daily") {
    const time = draft.dailyTime.trim().slice(0, 5);
    if (!TIME_RE.test(time)) return { schedule: null, error: m("errTime") };
    const chosen = [...new Set(draft.dailyWeekdays)].sort((a, b) => a - b);
    const schedule: Schedule =
      chosen.length > 0 && chosen.length < 7
        ? { kind: "daily", time, weekdays: chosen }
        : { kind: "daily", time };
    return { schedule, error: null };
  }
  const expression = draft.cronExpression.trim();
  if (!expression) return { schedule: null, error: m("errCron") };
  return { schedule: { kind: "cron", expression }, error: null };
}

/* Inline directory picker --------------------------------------------------- */

function DirectoryPicker({
  initial,
  home,
  onPick,
}: {
  initial: string;
  home?: string;
  onPick: (path: string) => void;
}) {
  const [listing, setListing] = useState<DirectoryListing | null>(null);
  const [error, setError] = useState("");

  const browse = useCallback((path?: string) => {
    void api
      .directory(path)
      .then((value) => {
        setListing(value);
        setError("");
      })
      .catch((failure) => setError(errorText(failure)));
  }, []);

  useEffect(() => {
    browse(initial.trim() || undefined);
  }, [initial, browse]);

  return (
    <div className="auto-picker">
      <div className="auto-picker-head">
        {listing ? <TailPath path={shortPath(listing.path, home)} /> : <span className="quiet">…</span>}
        <Button
          kind="plain"
          disabled={!listing}
          onClick={() => {
            if (listing) onPick(listing.path);
          }}
        >
          {m("useFolder")}
        </Button>
      </div>
      {error && <p className="inline-error auto-picker-error">{error}</p>}
      <ul className="auto-picker-list">
        {listing?.parent && (
          <li>
            <button type="button" onClick={() => browse(listing.parent!)}>
              <ArrowUp size={14} strokeWidth={1.75} aria-hidden />
              <span>{m("parentFolder")}</span>
            </button>
          </li>
        )}
        {listing?.entries.map((entry) => (
          <li key={entry.path}>
            <button type="button" onClick={() => browse(entry.path)}>
              {entry.project ? (
                <FolderGit2 size={14} strokeWidth={1.75} aria-hidden />
              ) : (
                <Folder size={14} strokeWidth={1.75} aria-hidden />
              )}
              <span>{entry.name}</span>
            </button>
          </li>
        ))}
        {listing && listing.entries.length === 0 && (
          <li className="auto-picker-empty">{m("noSubfolders")}</li>
        )}
      </ul>
    </div>
  );
}

/* Create / edit dialog ------------------------------------------------------ */

function AutomationDialog({
  initial,
  home,
  timezone,
  onClose,
  onSaved,
}: {
  initial: AutomationDraft;
  home?: string;
  timezone?: string;
  onClose: () => void;
  onSaved: (item: AutomationItem) => void;
}) {
  const lang = useLang();
  const editing = initial.id !== null;
  const [draft, setDraft] = useState<AutomationDraft>(initial);
  const [browsing, setBrowsing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [preview, setPreview] = useState<{
    loading: boolean;
    runs: string[];
    timezone: string;
    error: string | null;
  }>({ loading: false, runs: [], timezone: timezone ?? "", error: null });

  const previewTicket = useRef(0);
  const built = useMemo(() => buildSchedule(draft), [draft]);
  const scheduleKey = built.schedule ? JSON.stringify(built.schedule) : "";

  useEffect(() => {
    if (!built.schedule) {
      previewTicket.current += 1;
      setPreview({ loading: false, runs: [], timezone: timezone ?? "", error: built.error });
      return;
    }
    const schedule = built.schedule;
    const mine = ++previewTicket.current;
    setPreview((prev) => ({ ...prev, loading: true, error: null }));
    const timer = window.setTimeout(() => {
      void http
        .post<PreviewResponse>("/api/automations/preview", { schedule })
        .then((res) => {
          if (mine !== previewTicket.current) return;
          setPreview({ loading: false, runs: res.runs, timezone: res.timezone, error: null });
        })
        .catch((failure) => {
          if (mine !== previewTicket.current) return;
          setPreview({
            loading: false,
            runs: [],
            timezone: timezone ?? "",
            error: errorText(failure),
          });
        });
    }, 220);
    return () => window.clearTimeout(timer);
  }, [scheduleKey, built.error, timezone]);

  const toggleDay = (day: number) => {
    setDraft((prev) => {
      const has = prev.dailyWeekdays.includes(day);
      const next = has
        ? prev.dailyWeekdays.filter((item) => item !== day)
        : [...prev.dailyWeekdays, day].sort((a, b) => a - b);
      return { ...prev, dailyWeekdays: next };
    });
  };

  const canSave =
    !saving &&
    draft.prompt.trim().length > 0 &&
    (!editing || draft.name.trim().length > 0) &&
    built.schedule !== null &&
    !preview.error;

  const submit = async () => {
    if (!draft.prompt.trim()) {
      setSubmitError(m("errPromptRequired"));
      return;
    }
    if (editing && !draft.name.trim()) {
      setSubmitError(m("errNameRequired"));
      return;
    }
    if (!built.schedule) {
      setSubmitError(built.error ?? m("errCron"));
      return;
    }
    setSaving(true);
    setSubmitError(null);
    const payload: Record<string, unknown> = {
      prompt: draft.prompt.trim(),
      schedule: built.schedule,
      permission_mode: draft.permission_mode,
      enabled: draft.enabled,
    };
    const trimmedName = draft.name.trim();
    if (trimmedName || editing) payload.name = trimmedName;
    if (draft.cwd.trim()) payload.cwd = draft.cwd.trim();

    try {
      const response = editing
        ? await http.patch<{ automation: AutomationItem }>(
            `/api/automations/${encodeURIComponent(initial.id!)}`,
            payload,
          )
        : await http.post<{ automation: AutomationItem }>("/api/automations", payload);
      toast(
        editing
          ? m("savedToast", { name: response.automation.name })
          : m("createdToast", { name: response.automation.name }),
      );
      onSaved(response.automation);
    } catch (failure) {
      setSubmitError(errorText(failure));
      setSaving(false);
    }
  };

  return (
    <Dialog
      title={editing ? m("dialogEdit") : m("dialogCreate")}
      detail={preview.timezone || timezone}
      onClose={onClose}
      size="md"
      footer={
        <div className="auto-dialog-foot">
          {submitError && <span className="inline-error">{submitError}</span>}
          <Button kind="quiet" onClick={onClose} disabled={saving}>
            {m("cancel")}
          </Button>
          <Button kind="decide" disabled={!canSave} busy={saving} onClick={submit}>
            {editing ? m("save") : m("create")}
          </Button>
        </div>
      }
    >
      <Field label={m("fieldName")} hint={!editing ? m("fieldNameHintCreate") : undefined}>
        <TextInput
          value={draft.name}
          live
          autoFocus
          label={m("fieldName")}
          placeholder={m("fieldNamePlaceholder")}
          onCommit={(name) => setDraft((prev) => ({ ...prev, name }))}
        />
      </Field>

      <Field label={m("fieldPrompt")}>
        <TextArea
          value={draft.prompt}
          live
          rows={4}
          label={m("fieldPrompt")}
          placeholder={m("fieldPromptPlaceholder")}
          onCommit={(prompt) => setDraft((prev) => ({ ...prev, prompt }))}
        />
      </Field>

      <div className="field">
        <span className="field-label">{m("fieldCwd")}</span>
        <div className="auto-cwd-row">
          <TextInput
            value={draft.cwd}
            live
            mono
            label={m("fieldCwd")}
            placeholder={m("fieldCwdPlaceholder")}
            onCommit={(cwd) => setDraft((prev) => ({ ...prev, cwd }))}
          />
          <Button kind="plain" onClick={() => setBrowsing((open) => !open)}>
            <Folder size={14} strokeWidth={1.75} aria-hidden />
            {browsing ? m("closeBrowse") : m("browse")}
          </Button>
        </div>
        {browsing && (
          <DirectoryPicker
            initial={draft.cwd}
            home={home}
            onPick={(picked) => {
              setDraft((prev) => ({ ...prev, cwd: picked }));
              setBrowsing(false);
            }}
          />
        )}
      </div>

      <Field label={m("fieldMode")}>
        <Select
          value={draft.permission_mode}
          label={m("fieldMode")}
          options={modeOptions()}
          onChange={(permission_mode) => setDraft((prev) => ({ ...prev, permission_mode }))}
        />
        {draft.permission_mode === "bypass" && (
          <span className="auto-mode-warn">{m("modeBypassWarn")}</span>
        )}
      </Field>

      <div className="auto-sched-box">
        <div className="field">
          <span className="field-label">{m("fieldSchedule")}</span>
          <Segmented
            value={draft.scheduleKind}
            label={m("fieldSchedule")}
            options={[
              { value: "interval", label: m("kindInterval") },
              { value: "daily", label: m("kindDaily") },
              { value: "cron", label: m("kindCron") },
            ]}
            onChange={(scheduleKind) => setDraft((prev) => ({ ...prev, scheduleKind }))}
          />
        </div>

        {draft.scheduleKind === "interval" && (
          <div className="field">
            <span className="field-label">{m("intervalMinutes")}</span>
            <div className="auto-sched-row">
              <input
                className="input"
                data-mono
                data-narrow
                inputMode="numeric"
                value={draft.intervalMinutes}
                aria-label={m("intervalMinutes")}
                onChange={(event) =>
                  setDraft((prev) => ({ ...prev, intervalMinutes: event.target.value }))
                }
              />
              <div className="auto-preset-group">
                {INTERVAL_PRESETS.map((preset) => (
                  <button
                    key={preset.minutes}
                    type="button"
                    className="auto-chip-btn mono"
                    aria-pressed={draft.intervalMinutes.trim() === String(preset.minutes)}
                    onClick={() =>
                      setDraft((prev) => ({ ...prev, intervalMinutes: String(preset.minutes) }))
                    }
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {draft.scheduleKind === "daily" && (
          <>
            <Field label={m("dailyTime")}>
              <input
                type="time"
                className="input auto-time-input"
                data-mono
                value={draft.dailyTime}
                aria-label={m("dailyTime")}
                onChange={(event) =>
                  setDraft((prev) => ({ ...prev, dailyTime: event.target.value.slice(0, 5) }))
                }
              />
            </Field>
            <div className="field">
              <span className="field-label">{m("dailyDays")}</span>
              <div className="auto-weekdays">
                {WEEKDAY_ORDER.map((day) => {
                  const active = draft.dailyWeekdays.includes(day);
                  return (
                    <button
                      key={day}
                      type="button"
                      className="auto-chip-btn"
                      aria-pressed={active}
                      onClick={() => toggleDay(day)}
                    >
                      {dayName(day)}
                    </button>
                  );
                })}
              </div>
              <div className="auto-preset-group">
                <button
                  type="button"
                  className="auto-chip-btn"
                  aria-pressed={draft.dailyWeekdays.length === 0 || draft.dailyWeekdays.length === 7}
                  onClick={() => setDraft((prev) => ({ ...prev, dailyWeekdays: [] }))}
                >
                  {m("presetEveryDay")}
                </button>
                <button
                  type="button"
                  className="auto-chip-btn"
                  aria-pressed={sameDays(draft.dailyWeekdays, [1, 2, 3, 4, 5])}
                  onClick={() =>
                    setDraft((prev) => ({ ...prev, dailyWeekdays: [1, 2, 3, 4, 5] }))
                  }
                >
                  {m("presetWeekdays")}
                </button>
              </div>
            </div>
          </>
        )}

        {draft.scheduleKind === "cron" && (
          <Field label={m("cronExpression")} hint={m("cronHint")}>
            <TextInput
              value={draft.cronExpression}
              live
              mono
              label={m("cronExpression")}
              placeholder="0 9 * * 1-5"
              onCommit={(cronExpression) => setDraft((prev) => ({ ...prev, cronExpression }))}
            />
            <div className="auto-preset-group">
              {CRON_PRESETS.map((expr) => (
                <button
                  key={expr}
                  type="button"
                  className="auto-chip-btn mono"
                  aria-pressed={draft.cronExpression.trim() === expr}
                  onClick={() => setDraft((prev) => ({ ...prev, cronExpression: expr }))}
                >
                  {expr}
                </button>
              ))}
            </div>
          </Field>
        )}

        <div className="auto-preview" aria-live="polite">
          <div className="auto-preview-head">
            <span>{m("previewTitle")}</span>
            {(preview.timezone || timezone) && (
              <span className="mono">{preview.timezone || timezone}</span>
            )}
          </div>
          {preview.loading ? (
            <span className="quiet">{m("previewChecking")}</span>
          ) : preview.error ? (
            <span className="inline-error">{preview.error}</span>
          ) : (
            <ul className="auto-preview-list">
              {preview.runs.map((stamp) => (
                <li key={stamp} className="mono num">
                  {formatDateTime(stamp, lang)}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="auto-enabled-row">
        <div className="row-text">
          <span className="row-label">{m("fieldEnabled")}</span>
          <span className="row-hint">{m("fieldEnabledHint")}</span>
        </div>
        <Toggle
          checked={draft.enabled}
          label={m("fieldEnabled")}
          onChange={(enabled) => setDraft((prev) => ({ ...prev, enabled }))}
        />
      </div>
    </Dialog>
  );
}

/* Main Automations page ----------------------------------------------------- */

type FilterState = "all" | "enabled" | "paused";

export function Automations({ cwd, onNav }: { cwd?: string; onNav: () => void }) {
  const lang = useLang();
  const resource = useResource(
    () => http.get<AutomationsResponse>("/api/automations"),
    "automations",
  );
  const [filter, setFilter] = useState<FilterState>("all");
  const [query, setQuery] = useState("");
  const [showTemplates, setShowTemplates] = useState(false);
  const [editing, setEditing] = useState<AutomationDraft | null>(null);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [togglingIds, setTogglingIds] = useState<Record<string, boolean>>({});
  const [runningIds, setRunningIds] = useState<Record<string, boolean>>({});
  const [recentRuns, setRecentRuns] = useState<Record<string, AutomationRun>>({});

  const data = resource.data;
  const items = data?.automations ?? [];
  const hasInFlight = items.some((item) => item.activity !== null);

  // Poll gently while any automation run is in flight so activity badges stay current.
  useEffect(() => {
    if (!hasInFlight) return;
    const timer = window.setInterval(() => {
      void resource.reload();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [hasInFlight, resource.reload]);

  const counts = useMemo(() => {
    const enabled = items.filter((item) => item.enabled).length;
    return { all: items.length, enabled, paused: items.length - enabled };
  }, [items]);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return items.filter((item) => {
      if (filter === "enabled" && !item.enabled) return false;
      if (filter === "paused" && item.enabled) return false;
      if (!needle) return true;
      const sched = describeSchedule(item.schedule);
      return (
        item.name.toLowerCase().includes(needle) ||
        item.prompt.toLowerCase().includes(needle) ||
        item.cwd.toLowerCase().includes(needle) ||
        sched.mono.toLowerCase().includes(needle) ||
        sched.human.toLowerCase().includes(needle)
      );
    });
  }, [items, filter, query]);

  const defaultCwd = cwd ?? "";
  const atLimit = data ? items.length >= data.limit : false;

  const openCreate = () => {
    if (atLimit && data) {
      toast(m("limitReached", { limit: data.limit }), "error");
      return;
    }
    setEditing(draftFromDefault(defaultCwd));
  };

  const openTemplate = (tpl: TemplateDef) => {
    if (atLimit && data) {
      toast(m("limitReached", { limit: data.limit }), "error");
      return;
    }
    setEditing(draftFromTemplate(tpl, defaultCwd));
  };

  const replaceAutomation = (updated: AutomationItem) => {
    if (!data) return;
    const exists = data.automations.some((item) => item.id === updated.id);
    const automations = exists
      ? data.automations.map((item) => (item.id === updated.id ? updated : item))
      : [...data.automations, updated];
    resource.set({ ...data, automations });
  };

  const toggleEnabled = async (item: AutomationItem, next: boolean) => {
    if (togglingIds[item.id]) return;
    setTogglingIds((prev) => ({ ...prev, [item.id]: true }));
    try {
      await attempt(
        async () => {
          const response = await http.patch<{ automation: AutomationItem }>(
            `/api/automations/${encodeURIComponent(item.id)}`,
            { enabled: next },
          );
          replaceAutomation(response.automation);
        },
        next ? m("resumedToast", { name: item.name }) : m("pausedToast", { name: item.name }),
      );
    } finally {
      setTogglingIds((prev) => {
        const rest = { ...prev };
        delete rest[item.id];
        return rest;
      });
    }
  };

  const runNow = async (item: AutomationItem) => {
    setRunningIds((prev) => ({ ...prev, [item.id]: true }));
    try {
      const response = await http.post<{ automation: AutomationItem; run: AutomationRun }>(
        `/api/automations/${encodeURIComponent(item.id)}/run`,
        {},
      );
      replaceAutomation(response.automation);
      setRecentRuns((prev) => ({ ...prev, [item.id]: response.run }));
      void store.refreshIndex();
      if (response.run.outcome === "started") {
        toast(m("runStarted", { name: item.name }));
      } else {
        toast(m("runFailed", { error: response.run.error || m("outcomeFailed") }), "error");
      }
    } catch (failure) {
      toast(errorText(failure), "error");
    } finally {
      setRunningIds((prev) => {
        const next = { ...prev };
        delete next[item.id];
        return next;
      });
    }
  };

  const removeAutomation = async (item: AutomationItem) => {
    if (!confirmAction(m("deleteConfirm", { name: item.name }))) return;
    await attempt(async () => {
      await http.del(`/api/automations/${encodeURIComponent(item.id)}`);
      if (data) {
        resource.set({
          ...data,
          automations: data.automations.filter((entry) => entry.id !== item.id),
        });
      }
    }, m("deletedToast", { name: item.name }));
  };

  const statusBadge = (item: AutomationItem) => {
    if (item.activity === "needs_input") return <Badge tone="warn">{m("statusNeedsInput")}</Badge>;
    if (item.activity === "running") return <Badge tone="live">{m("statusRunning")}</Badge>;
    if (item.activity === "starting") return <Badge tone="live">{m("statusStarting")}</Badge>;
    if (item.enabled) return <Badge tone="plain">{m("statusEnabled")}</Badge>;
    return <Badge tone="off">{m("statusPaused")}</Badge>;
  };

  const templatesVisible = (data && items.length === 0) || showTemplates;

  return (
    <main className="main auto-page">
      <header className="topbar">
        <button
          type="button"
          className="icon-btn nav-toggle"
          onClick={onNav}
          aria-label={t("app.name")}
        >
          <Menu size={17} strokeWidth={1.75} />
        </button>
        <h1>{m("title")}</h1>
        {data?.timezone && <span className="mono crumb">{data.timezone}</span>}
        <span className="spacer" />
        <button
          type="button"
          className="icon-btn"
          title={m("refresh")}
          aria-label={m("refresh")}
          onClick={() => void resource.reload()}
        >
          <RefreshCw size={15} strokeWidth={1.75} aria-hidden />
        </button>
        <Button
          kind="decide"
          disabled={atLimit}
          title={atLimit && data ? m("limitReached", { limit: data.limit }) : undefined}
          onClick={openCreate}
        >
          <Plus size={15} strokeWidth={1.75} aria-hidden />
          {m("newAutomation")}
        </Button>
      </header>

      <div className="auto-scroll">
        <div className="auto-body">
          <p className="auto-lead">{m("lead")}</p>

          {!data ? (
            resource.error ? (
              <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
                <span className="inline-error">{resource.error}</span>
              </Empty>
            ) : (
              <p className="quiet">{m("loading")}</p>
            )
          ) : (
            <>
              {items.length > 0 && (
                <div className="auto-toolbar">
                  <Segmented
                    value={filter}
                    label={m("filterLabel")}
                    options={[
                      { value: "all", label: m("filterAll", { count: counts.all }) },
                      { value: "enabled", label: m("filterEnabled", { count: counts.enabled }) },
                      { value: "paused", label: m("filterPaused", { count: counts.paused }) },
                    ]}
                    onChange={setFilter}
                  />
                  <label className="search auto-search">
                    <Search size={14} strokeWidth={1.75} aria-hidden />
                    <input
                      type="text"
                      value={query}
                      placeholder={m("searchPlaceholder")}
                      aria-label={m("searchPlaceholder")}
                      onChange={(event) => setQuery(event.target.value)}
                    />
                    {query && (
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={m("clearSearch")}
                        onClick={() => setQuery("")}
                      >
                        <X size={13} strokeWidth={1.75} aria-hidden />
                      </button>
                    )}
                  </label>
                  <div className="auto-toolbar-actions">
                    <Button
                      kind="quiet"
                      onClick={() => setShowTemplates((open) => !open)}
                    >
                      <Sparkles size={14} strokeWidth={1.75} aria-hidden />
                      {showTemplates ? m("hideTemplates") : m("fromTemplate")}
                    </Button>
                  </div>
                </div>
              )}

              {items.length === 0 && (
                <Empty
                  action={
                    <Button kind="plain" onClick={openCreate}>
                      <Plus size={14} strokeWidth={1.75} aria-hidden />
                      {m("newAutomation")}
                    </Button>
                  }
                >
                  {m("emptyTitle")}
                </Empty>
              )}

              {templatesVisible && (
                <section className="auto-templates" aria-label={m("templatesTitle")}>
                  <div className="auto-templates-head">
                    <div>
                      <h2>{m("templatesTitle")}</h2>
                      <p>{m("templatesNote")}</p>
                    </div>
                    {items.length > 0 && (
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={m("hideTemplates")}
                        onClick={() => setShowTemplates(false)}
                      >
                        <X size={15} strokeWidth={1.75} aria-hidden />
                      </button>
                    )}
                  </div>
                  <div className="auto-template-grid">
                    {TEMPLATES.map((tpl) => {
                      const sched = describeSchedule(tpl.schedule);
                      return (
                        <button
                          key={tpl.id}
                          type="button"
                          className="auto-template-card"
                          onClick={() => openTemplate(tpl)}
                        >
                          <div className="auto-template-top">
                            <span className="auto-template-name">{m(tpl.nameKey)}</span>
                            <Badge tone={modeBadgeTone(tpl.permission_mode)}>
                              {tpl.permission_mode}
                            </Badge>
                          </div>
                          <span className="auto-template-desc">{m(tpl.descKey)}</span>
                          <span className="auto-template-sched mono">
                            {sched.human} · {sched.mono}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </section>
              )}

              {items.length === 0 ? null : visible.length === 0 ? (
                <Empty
                  action={
                    <Button
                      kind="plain"
                      onClick={() => {
                        setFilter("all");
                        setQuery("");
                      }}
                    >
                      {m("clearFilter")}
                    </Button>
                  }
                >
                  {m("emptyFiltered")}
                </Empty>
              ) : (
                <div className="auto-list">
                  {visible.map((item) => {
                    const sched = describeSchedule(item.schedule);
                    const isExpanded = Boolean(expanded[item.id]);
                    const isRunningNow = Boolean(runningIds[item.id]);
                    const busy = isRunningNow || item.activity !== null;
                    const recent = recentRuns[item.id];
                    return (
                      <article
                        key={item.id}
                        className="auto-card"
                        data-paused={!item.enabled || undefined}
                      >
                        <div className="auto-card-head">
                          <div className="auto-title-wrap">
                            <h2 className="auto-name" title={item.name}>
                              {item.name}
                            </h2>
                            {statusBadge(item)}
                            <Badge tone={modeBadgeTone(item.permission_mode)}>
                              {item.permission_mode}
                            </Badge>
                          </div>
                          <div className="auto-actions">
                            <Toggle
                              checked={item.enabled}
                              disabled={Boolean(togglingIds[item.id])}
                              label={
                                item.enabled
                                  ? m("pauseLabel", { name: item.name })
                                  : m("resumeLabel", { name: item.name })
                              }
                              onChange={(next) => void toggleEnabled(item, next)}
                            />
                            <Button
                              kind="plain"
                              disabled={busy}
                              busy={isRunningNow}
                              onClick={() => runNow(item)}
                            >
                              <Play size={13} strokeWidth={1.75} aria-hidden />
                              {isRunningNow ? m("runningNow") : m("runNow")}
                            </Button>
                            <button
                              type="button"
                              className="icon-btn"
                              aria-label={m("edit")}
                              title={m("edit")}
                              onClick={() => setEditing(draftFromItem(item))}
                            >
                              <Pencil size={15} strokeWidth={1.75} aria-hidden />
                            </button>
                            <button
                              type="button"
                              className="icon-btn auto-delete-btn"
                              aria-label={m("delete")}
                              title={m("delete")}
                              onClick={() => void removeAutomation(item)}
                            >
                              <Trash2 size={15} strokeWidth={1.75} aria-hidden />
                            </button>
                          </div>
                        </div>

                        <p className="auto-prompt" title={item.prompt}>
                          {item.prompt}
                        </p>

                        <div className="auto-meta">
                          <span className="auto-meta-item">
                            <Clock size={13} strokeWidth={1.75} aria-hidden />
                            <span>{sched.human}</span>
                            <code className="auto-sched-expr">{sched.mono}</code>
                          </span>
                          <span className="auto-meta-item">
                            <Folder size={13} strokeWidth={1.75} aria-hidden />
                            <TailPath path={shortPath(item.cwd, data.home)} />
                          </span>
                        </div>

                        <div className="auto-status-line">
                          {item.enabled && item.next_run ? (
                            <span className="mono num">
                              {m("nextRun", { time: formatDateTime(item.next_run, lang) })}
                            </span>
                          ) : (
                            <span>{m("statusPaused")}</span>
                          )}
                          {item.last_run && (
                            <>
                              <span className="mono num" title={formatDateTime(item.last_run.at, lang)}>
                                {m("lastRun", {
                                  time:
                                    relativeTime(item.last_run.at, lang) ||
                                    formatDateTime(item.last_run.at, lang),
                                })}
                              </span>
                              <Badge
                                tone={item.last_run.outcome === "failed" ? "warn" : "plain"}
                              >
                                {item.last_run.outcome === "failed"
                                  ? m("outcomeFailed")
                                  : m("outcomeStarted")}
                              </Badge>
                              {item.last_run.error && (
                                <span className="auto-last-error">{item.last_run.error}</span>
                              )}
                              {item.last_run.session_id && (
                                <button
                                  type="button"
                                  className="auto-open-session"
                                  onClick={() => navigate(sessionPath(item.last_run!.session_id!))}
                                >
                                  {m("openSession")}
                                  <ExternalLink size={12} strokeWidth={1.75} aria-hidden />
                                </button>
                              )}
                            </>
                          )}
                        </div>

                        {recent && (
                          <div
                            className="auto-run-banner"
                            data-failed={recent.outcome === "failed" || undefined}
                          >
                            <span>
                              {recent.outcome === "started"
                                ? m("runStarted", { name: item.name })
                                : m("runFailed", { error: recent.error || m("outcomeFailed") })}
                            </span>
                            {recent.session_id && (
                              <button
                                type="button"
                                className="auto-open-session"
                                onClick={() => navigate(sessionPath(recent.session_id!))}
                              >
                                {m("openSession")}
                                <ExternalLink size={12} strokeWidth={1.75} aria-hidden />
                              </button>
                            )}
                          </div>
                        )}

                        <div className="auto-history">
                          <button
                            type="button"
                            className="auto-history-toggle"
                            aria-expanded={isExpanded}
                            disabled={item.runs.length === 0}
                            onClick={() =>
                              setExpanded((prev) => ({ ...prev, [item.id]: !prev[item.id] }))
                            }
                          >
                            <ChevronRight
                              size={14}
                              strokeWidth={2}
                              className="auto-chev"
                              aria-hidden
                            />
                            <span>
                              {item.runs.length === 0
                                ? m("noRunsYet")
                                : m("historyCount", { count: item.runs.length })}
                            </span>
                          </button>

                          {isExpanded && item.runs.length > 0 && (
                            <ul className="auto-runs">
                              {item.runs.map((run, index) => (
                                <li
                                  key={`${run.at}:${run.session_id ?? index}`}
                                  className="auto-run-row"
                                >
                                  <time className="auto-run-time mono num">
                                    {formatDateTime(run.at, lang)}
                                  </time>
                                  <Badge tone="plain">
                                    {run.trigger === "manual"
                                      ? m("triggerManual")
                                      : m("triggerSchedule")}
                                  </Badge>
                                  <Badge tone={run.outcome === "failed" ? "warn" : "plain"}>
                                    {run.outcome === "failed"
                                      ? m("outcomeFailed")
                                      : m("outcomeStarted")}
                                  </Badge>
                                  {run.error && <span className="auto-run-err">{run.error}</span>}
                                  {run.session_id && (
                                    <button
                                      type="button"
                                      className="auto-open-session"
                                      onClick={() => navigate(sessionPath(run.session_id!))}
                                    >
                                      {m("openSession")}
                                      <ExternalLink size={12} strokeWidth={1.75} aria-hidden />
                                    </button>
                                  )}
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      </article>
                    );
                  })}
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {editing && (
        <AutomationDialog
          initial={editing}
          home={data?.home}
          timezone={data?.timezone}
          onClose={() => setEditing(null)}
          onSaved={(saved) => {
            replaceAutomation(saved);
            setEditing(null);
            setShowTemplates(false);
          }}
        />
      )}
    </main>
  );
}
