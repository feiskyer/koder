// Dedicated chronological Activity Inbox aggregating decisions waiting, running
// turns, unread session activity, and recent automation runs in one timeline.

import {
  AlertCircle,
  CalendarClock,
  CheckCheck,
  Inbox as InboxIcon,
  Menu as MenuIcon,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { baseName, relativeTime } from "../../core/format";
import { http } from "../../core/http";
import { store, useStore, type LibraryFlags } from "../../core/store";
import type { SessionItem } from "../../core/types";
import { defineMessages, t, useLang } from "../../i18n";
import { Seal } from "../../ui/Seal";
import { Segmented } from "../../ui/form";
import "../../styles/inbox.css";

const m = defineMessages(
  {
    title: "Inbox",
    subtitle: "Approvals, live sessions, unread replies, and automation runs in chronological order.",
    filterLabel: "Inbox filter",
    filterAll: "All",
    filterAttention: "Needs attention",
    filterRunning: "Running",
    filterAutomations: "Automations",
    markAllRead: "Mark all read",
    refresh: "Refresh",
    sectionAction: "Needs your decision",
    sectionToday: "Today",
    sectionEarlier: "Earlier",
    emptyAll: "All caught up. Session activity and automation runs appear here.",
    emptyAttention: "Nothing waiting for your attention right now.",
    emptyRunning: "No sessions are currently running.",
    emptyAutomations: "No automation runs recorded yet.",
    kindApproval: "Awaiting decision",
    kindRunning: "Running",
    kindUnread: "Unread reply",
    kindSession: "Updated",
    kindAutoOk: "Automation started",
    kindAutoFail: "Automation failed",
    triggerManual: "manual",
    triggerSchedule: "scheduled",
    openSession: "Open",
    openAutomations: "Automations",
    messages: "{count} messages",
    oneMessage: "1 message",
    held: "In terminal",
  },
  {
    title: "收件箱",
    subtitle: "按时间线汇总待处理审批、运行中会话、未读回复与自动化运行记录。",
    filterLabel: "收件箱筛选",
    filterAll: "全部",
    filterAttention: "待处理",
    filterRunning: "运行中",
    filterAutomations: "自动化",
    markAllRead: "全部标为已读",
    refresh: "刷新",
    sectionAction: "需要你的决策",
    sectionToday: "今天",
    sectionEarlier: "更早",
    emptyAll: "暂无动态。会话更新与自动化运行记录会按时间线汇总于此。",
    emptyAttention: "当前没有需要处理的审批或未读消息。",
    emptyRunning: "当前没有正在运行的会话。",
    emptyAutomations: "尚无自动化运行记录。",
    kindApproval: "等待决策",
    kindRunning: "运行中",
    kindUnread: "未读回复",
    kindSession: "已更新",
    kindAutoOk: "自动化已启动",
    kindAutoFail: "自动化启动失败",
    triggerManual: "手动触发",
    triggerSchedule: "定时触发",
    openSession: "打开",
    openAutomations: "自动化",
    messages: "{count} 条消息",
    oneMessage: "1 条消息",
    held: "终端打开中",
  },
);

type InboxFilter = "all" | "attention" | "running" | "automations";

interface AutomationRun {
  at?: string;
  trigger?: string;
  session_id?: string | null;
  outcome?: string;
  error?: string;
}

interface AutomationRecord {
  id: string;
  name: string;
  cwd?: string;
  runs?: AutomationRun[];
}

interface ActivityEntry {
  key: string;
  kind: "approval" | "running" | "unread" | "session" | "automation_ok" | "automation_fail";
  priority: boolean;
  timestamp: string;
  tsMs: number;
  title: string;
  detail: string;
  project: string;
  sessionId?: string | null;
  unread?: boolean;
  held?: boolean;
}

function isUnreadSession(item: SessionItem, flags: LibraryFlags | undefined): boolean {
  if (!item.updated_at || !item.messages) return false;
  const read = flags?.read_at;
  return Boolean(read) && Date.parse(item.updated_at) > Date.parse(read!) + 1500;
}

function parseMs(stamp: string | null | undefined): number {
  if (!stamp) return 0;
  // SQLite UTC strings look like `YYYY-MM-DD HH:MM:SS` (without Z).
  const normalized = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(stamp)
    ? `${stamp.replace(" ", "T")}Z`
    : stamp;
  const parsed = Date.parse(normalized);
  return Number.isFinite(parsed) ? parsed : 0;
}

interface Props {
  onNav: () => void;
  onOpen: (id: string) => void;
  onAutomations: () => void;
}

export function Inbox({ onNav, onOpen, onAutomations }: Props) {
  const lang = useLang();
  const sessions = useStore((s) => s.index);
  const library = useStore((s) => s.library);
  const [filter, setFilter] = useState<InboxFilter>("all");
  const [automations, setAutomations] = useState<AutomationRecord[]>([]);
  const [refreshing, setRefreshing] = useState(false);

  const load = useCallback(async () => {
    setRefreshing(true);
    try {
      const [, autoRes] = await Promise.allSettled([
        store.refreshIndex(),
        http.get<{ automations?: AutomationRecord[] }>("/api/automations"),
      ]);
      if (autoRes.status === "fulfilled") {
        setAutomations(autoRes.value.automations ?? []);
      }
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const entries = useMemo<ActivityEntry[]>(() => {
    const out: ActivityEntry[] = [];
    for (const item of sessions) {
      const flags = library[item.id];
      if (flags?.archived) continue;
      const unread = isUnreadSession(item, flags);
      const stamp = item.updated_at ?? item.created_at ?? "";
      const tsMs = parseMs(stamp);
      const title = item.title || item.id;
      const project = item.cwd ? baseName(item.cwd) : "";

      let kind: ActivityEntry["kind"] = "session";
      let detail = item.messages === 1 ? m("oneMessage") : m("messages", { count: item.messages });
      let priority = false;

      if (item.state === "needs_input") {
        kind = "approval";
        detail = item.activity || m("kindApproval");
        priority = true;
      } else if (item.state === "running" || item.state === "starting") {
        kind = "running";
        detail = item.activity || m("kindRunning");
      } else if (unread) {
        kind = "unread";
        detail = `${m("kindUnread")} · ${detail}`;
      }

      out.push({
        key: `s:${item.id}`,
        kind,
        priority,
        timestamp: stamp,
        tsMs,
        title,
        detail,
        project,
        sessionId: item.id,
        unread,
        held: Boolean(item.held),
      });
    }

    for (const auto of automations) {
      const runs = Array.isArray(auto.runs) ? auto.runs : [];
      for (let i = 0; i < runs.length; i += 1) {
        const run = runs[i];
        const failed = run.outcome === "failed";
        const stamp = run.at ?? "";
        const trigger = run.trigger === "manual" ? m("triggerManual") : m("triggerSchedule");
        out.push({
          key: `a:${auto.id}:${stamp}:${i}`,
          kind: failed ? "automation_fail" : "automation_ok",
          priority: failed,
          timestamp: stamp,
          tsMs: parseMs(stamp),
          title: auto.name,
          detail: failed ? run.error || m("kindAutoFail") : `${m("kindAutoOk")} · ${trigger}`,
          project: auto.cwd ? baseName(auto.cwd) : "",
          sessionId: run.session_id,
        });
      }
    }

    out.sort((a, b) => b.tsMs - a.tsMs || a.key.localeCompare(b.key));
    return out;
  }, [sessions, library, automations]);

  const filtered = useMemo(() => {
    if (filter === "attention") {
      return entries.filter(
        (entry) =>
          entry.kind === "approval" || entry.kind === "unread" || entry.kind === "automation_fail",
      );
    }
    if (filter === "running") {
      return entries.filter((entry) => entry.kind === "running");
    }
    if (filter === "automations") {
      return entries.filter((entry) => entry.kind === "automation_ok" || entry.kind === "automation_fail");
    }
    return entries;
  }, [entries, filter]);

  const unreadIds = useMemo(
    () =>
      sessions
        .filter((item) => !library[item.id]?.archived && isUnreadSession(item, library[item.id]))
        .map((item) => item.id),
    [sessions, library],
  );

  const attentionCount = useMemo(
    () =>
      entries.filter(
        (entry) =>
          entry.kind === "approval" || entry.kind === "unread" || entry.kind === "automation_fail",
      ).length,
    [entries],
  );

  const runningCount = useMemo(
    () => entries.filter((entry) => entry.kind === "running").length,
    [entries],
  );

  const markAllRead = async () => {
    await Promise.all(unreadIds.map((sid) => store.flag(sid, { read: true })));
  };

  const todayStart = useMemo(() => {
    const now = new Date();
    return new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  }, [entries.length]);

  const groups = useMemo(() => {
    const action: ActivityEntry[] = [];
    const today: ActivityEntry[] = [];
    const earlier: ActivityEntry[] = [];
    for (const entry of filtered) {
      if (entry.kind === "approval") {
        action.push(entry);
      } else if (entry.tsMs >= todayStart) {
        today.push(entry);
      } else {
        earlier.push(entry);
      }
    }
    const result: { key: string; label: string; items: ActivityEntry[] }[] = [];
    if (action.length) result.push({ key: "action", label: m("sectionAction"), items: action });
    if (today.length) result.push({ key: "today", label: m("sectionToday"), items: today });
    if (earlier.length) result.push({ key: "earlier", label: m("sectionEarlier"), items: earlier });
    return result;
  }, [filtered, todayStart]);

  const emptyMessage =
    filter === "attention"
      ? m("emptyAttention")
      : filter === "running"
        ? m("emptyRunning")
        : filter === "automations"
          ? m("emptyAutomations")
          : m("emptyAll");

  return (
    <main className="main inbox-page">
      <header className="topbar inbox-topbar">
        <button type="button" className="icon-btn nav-toggle" onClick={onNav} aria-label={t("app.name")}>
          <MenuIcon size={17} strokeWidth={1.75} />
        </button>
        <h1>
          <InboxIcon size={16} strokeWidth={1.8} aria-hidden />
          <span>{m("title")}</span>
        </h1>
        <span className="spacer" />
        {unreadIds.length > 0 && (
          <button type="button" className="btn btn-quiet" onClick={() => void markAllRead()}>
            <CheckCheck size={14} strokeWidth={1.75} aria-hidden />
            {m("markAllRead")}
          </button>
        )}
        <button
          type="button"
          className="icon-btn"
          aria-label={m("refresh")}
          title={m("refresh")}
          disabled={refreshing}
          onClick={() => void load()}
        >
          <RefreshCw size={15} strokeWidth={1.75} />
        </button>
      </header>

      <div className="inbox-body">
        <div className="inbox-column">
          <div className="inbox-intro">
            <p className="quiet">{m("subtitle")}</p>
            <Segmented<InboxFilter>
              label={m("filterLabel")}
              value={filter}
              options={[
                { value: "all", label: m("filterAll") },
                {
                  value: "attention",
                  label: attentionCount ? `${m("filterAttention")} (${attentionCount})` : m("filterAttention"),
                },
                {
                  value: "running",
                  label: runningCount ? `${m("filterRunning")} (${runningCount})` : m("filterRunning"),
                },
                { value: "automations", label: m("filterAutomations") },
              ]}
              onChange={setFilter}
            />
          </div>

          {groups.length === 0 ? (
            <div className="inbox-empty">
              <InboxIcon size={24} strokeWidth={1.5} aria-hidden />
              <p>{emptyMessage}</p>
            </div>
          ) : (
            groups.map((group) => (
              <section key={group.key} className="inbox-group" data-group={group.key}>
                <h2>
                  <span>{group.label}</span>
                  <span className="mono num">{group.items.length}</span>
                </h2>
                <ul className="inbox-list">
                  {group.items.map((entry) => (
                    <li key={entry.key} className="inbox-row" data-kind={entry.kind}>
                      <button
                        type="button"
                        className="inbox-row-btn"
                        onClick={() => {
                          if (entry.sessionId) onOpen(entry.sessionId);
                          else onAutomations();
                        }}
                      >
                        <span className="inbox-icon" aria-hidden>
                          {entry.kind === "approval" ? (
                            <Seal size={15} variant="empty" />
                          ) : entry.kind === "running" ? (
                            <span className="mark mark-running" />
                          ) : entry.kind === "unread" ? (
                            <span className="mark mark-unread" />
                          ) : entry.kind === "automation_fail" ? (
                            <AlertCircle size={14} strokeWidth={1.8} />
                          ) : entry.kind === "automation_ok" ? (
                            <CalendarClock size={14} strokeWidth={1.75} />
                          ) : (
                            <MessageSquare size={14} strokeWidth={1.75} />
                          )}
                        </span>
                        <span className="inbox-row-main">
                          <span className="inbox-row-top">
                            <strong>{entry.title}</strong>
                            {entry.project && <span className="inbox-pill mono">{entry.project}</span>}
                            {entry.held && <span className="inbox-pill">{m("held")}</span>}
                          </span>
                          <span className="inbox-row-detail">{entry.detail}</span>
                        </span>
                        <span className="inbox-row-right mono num">
                          {entry.timestamp ? relativeTime(entry.timestamp, lang) : ""}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            ))
          )}
        </div>
      </div>
    </main>
  );
}
