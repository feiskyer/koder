// Recorded token usage and cost across sessions for a period.

import { ChevronRight } from "lucide-react";
import { useState } from "react";
import { relativeTime, tokens } from "../../core/format";
import { http } from "../../core/http";
import { navigate, sessionPath } from "../../core/router";
import { defineMessages, useLang } from "../../i18n";
import "../../styles/settings-system.css";
import { Button, Empty, Page, Section, Segmented, useResource } from "../../ui/form";

const m = defineMessages(
  {
    title: "Usage",
    lead: "Tokens and cost recorded across sessions. Each session is counted on the day it was last used.",
    loading: "Reading usage records…",
    retry: "Try again",
    periodLabel: "Time period",
    days7: "7 days",
    days30: "30 days",
    days90: "90 days",
    rangeNote: "{from} to {to}",
    metricLabel: "Chart metric",
    metricTokens: "Tokens",
    metricCost: "Cost",
    input: "Input",
    output: "Output",
    cached: "Cached",
    cacheSub: "{read} read · {write} write",
    cost: "Cost",
    costPartial: "partial (unpriced calls)",
    costUnknown: "unpriced",
    sessions: "Sessions",
    requestsSub: "{count} requests",
    daily: "By day",
    dailyNote: "Hover or focus a bar to inspect that day.",
    dailyEmpty: "No usage recorded in the last {days} days. Start a session and its tokens and cost will appear here.",
    daySummary: "{date} · {in} in · {out} out · {cost} · {sessions} sessions",
    dayEmpty: "{date} · no activity",
    peak: "Peak: {value}",
    models: "By model",
    modelsEmpty: "No per-model usage recorded in this period.",
    colModel: "Model",
    colRequests: "Requests",
    colInput: "Input",
    colOutput: "Output",
    colCache: "Cache",
    colCost: "Cost",
    topSessions: "Top sessions",
    topSessionsNote: "Highest token usage in this period. Click a session to open it.",
    topSessionsEmpty: "No sessions recorded in this period.",
    untitled: "Untitled session",
    sessionMeta: "{total} tokens ({in} in · {out} out) · {requests} requests · {when}",
    unreadableNote: "{count} usage snapshot(s) could not be read and were skipped.",
    truncatedNote: "Only the most recent 5,000 sessions in this period are included.",
  },
  {
    title: "用量",
    lead: "各会话记录的令牌与费用。每个会话按最后使用日期计入当天。",
    loading: "正在读取用量记录…",
    retry: "重试",
    periodLabel: "统计周期",
    days7: "7 天",
    days30: "30 天",
    days90: "90 天",
    rangeNote: "{from} 至 {to}",
    metricLabel: "图表指标",
    metricTokens: "令牌",
    metricCost: "费用",
    input: "输入",
    output: "输出",
    cached: "缓存",
    cacheSub: "读取 {read} · 写入 {write}",
    cost: "费用",
    costPartial: "部分估算（含未计价调用）",
    costUnknown: "未计价",
    sessions: "会话",
    requestsSub: "{count} 次请求",
    daily: "按日统计",
    dailyNote: "悬停或聚焦柱条查看当天明细。",
    dailyEmpty: "最近 {days} 天没有用量记录。开始一次会话后，令牌和费用会显示在这里。",
    daySummary: "{date} · 输入 {in} · 输出 {out} · {cost} · {sessions} 个会话",
    dayEmpty: "{date} · 无活动",
    peak: "峰值：{value}",
    models: "按模型分布",
    modelsEmpty: "此周期内没有按模型记录的用量。",
    colModel: "模型",
    colRequests: "请求数",
    colInput: "输入",
    colOutput: "输出",
    colCache: "缓存",
    colCost: "费用",
    topSessions: "高用量会话",
    topSessionsNote: "此周期内令牌用量最高的会话。点击可打开该会话。",
    topSessionsEmpty: "此周期内没有会话记录。",
    untitled: "未命名会话",
    sessionMeta: "{total} 令牌（输入 {in} · 输出 {out}）· {requests} 次请求 · {when}",
    unreadableNote: "有 {count} 份用量快照无法读取，已跳过。",
    truncatedNote: "仅统计此周期内最近的 5,000 个会话。",
  },
);

type Period = "7" | "30" | "90";
type Metric = "tokens" | "cost";

interface UsageFigures {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  requests: number;
  cost: number | null;
  cost_known: boolean;
}

interface DailyUsage extends UsageFigures {
  date: string;
  sessions: number;
}

interface ModelUsage extends UsageFigures {
  model: string;
}

interface SessionUsageItem extends UsageFigures {
  id: string;
  title: string | null;
  last_used: string;
}

interface UsageReport {
  days: number;
  from: string;
  to: string;
  attribution: string;
  totals: UsageFigures & { sessions: number };
  daily: DailyUsage[];
  models: ModelUsage[];
  sessions: SessionUsageItem[];
  unreadable: number;
  truncated: boolean;
}

function formatCostValue(value: number | null, known: boolean): string {
  if (value === null) return "—";
  const formatted =
    value === 0
      ? "$0.00"
      : value < 0.01
        ? `$${value.toFixed(4)}`
        : `$${value.toFixed(2)}`;
  return known ? formatted : `${formatted}+`;
}

function formatExactCount(value: number): string {
  return value.toLocaleString();
}

function shortDate(iso: string): string {
  return iso.length >= 10 ? iso.slice(5, 10) : iso;
}

function DailyBarChart({
  daily,
  metric,
  onMetricChange,
  hasCost,
}: {
  daily: DailyUsage[];
  metric: Metric;
  onMetricChange: (next: Metric) => void;
  hasCost: boolean;
}) {
  const [selectedDate, setSelectedDate] = useState<string | null>(null);
  const effectiveMetric: Metric = metric === "cost" && hasCost ? "cost" : "tokens";

  const maxTokens = Math.max(
    1,
    ...daily.map((day) => day.input_tokens + day.output_tokens),
  );
  const maxCost = Math.max(0.0001, ...daily.map((day) => day.cost ?? 0));

  const activeDay =
    (selectedDate ? daily.find((day) => day.date === selectedDate) : null) ??
    [...daily].reverse().find((day) => day.sessions > 0) ??
    null;

  const density = daily.length <= 10 ? "wide" : daily.length > 45 ? "dense" : "normal";
  const midDay = daily.length > 2 ? daily[Math.floor(daily.length / 2)] : null;

  return (
    <div className="sys-chart">
      <div className="sys-chart-head">
        <div className="sys-chart-legend">
          {effectiveMetric === "tokens" ? (
            <>
              <span className="sys-legend-item">
                <span className="sys-swatch" data-kind="ink" aria-hidden />
                {m("input")}
              </span>
              <span className="sys-legend-item">
                <span className="sys-swatch" data-kind="gold" aria-hidden />
                {m("output")}
              </span>
            </>
          ) : (
            <span className="sys-legend-item">
              <span className="sys-swatch" data-kind="gold" aria-hidden />
              {m("cost")}
            </span>
          )}
        </div>

        {hasCost && (
          <Segmented<Metric>
            value={effectiveMetric}
            label={m("metricLabel")}
            options={[
              { value: "tokens", label: m("metricTokens") },
              { value: "cost", label: m("metricCost") },
            ]}
            onChange={onMetricChange}
          />
        )}
      </div>

      <div className="sys-chart-readout" aria-live="polite">
        {activeDay ? (
          activeDay.sessions > 0 ? (
            <span>
              {m("daySummary", {
                date: activeDay.date,
                in: tokens(activeDay.input_tokens),
                out: tokens(activeDay.output_tokens),
                cost: formatCostValue(activeDay.cost, activeDay.cost_known),
                sessions: activeDay.sessions,
              })}
            </span>
          ) : (
            <span>{m("dayEmpty", { date: activeDay.date })}</span>
          )
        ) : (
          <span>{m("dailyNote")}</span>
        )}
      </div>

      <div className="sys-chart-frame">
        <div className="sys-chart-scale">
          <span>
            {m("peak", {
              value:
                effectiveMetric === "tokens"
                  ? tokens(maxTokens)
                  : formatCostValue(maxCost, true),
            })}
          </span>
        </div>

        <div className="sys-bars" data-density={density} role="list">
          {daily.map((day) => {
            const totalTok = day.input_tokens + day.output_tokens;
            const costVal = day.cost ?? 0;
            const ratio =
              effectiveMetric === "tokens"
                ? totalTok / maxTokens
                : costVal / maxCost;
            const pct = ratio > 0 ? Math.max(2, Math.round(ratio * 1000) / 10) : 0;
            const inShare = totalTok > 0 ? (day.input_tokens / totalTok) * 100 : 0;
            const outShare = totalTok > 0 ? (day.output_tokens / totalTok) * 100 : 0;
            const isActive = activeDay?.date === day.date;
            const empty = pct === 0;
            const tip =
              day.sessions > 0
                ? m("daySummary", {
                    date: day.date,
                    in: tokens(day.input_tokens),
                    out: tokens(day.output_tokens),
                    cost: formatCostValue(day.cost, day.cost_known),
                    sessions: day.sessions,
                  })
                : m("dayEmpty", { date: day.date });

            return (
              <button
                key={day.date}
                type="button"
                role="listitem"
                className="sys-bar-col"
                data-active={isActive || undefined}
                data-empty={empty || undefined}
                title={tip}
                aria-label={tip}
                onMouseEnter={() => setSelectedDate(day.date)}
                onFocus={() => setSelectedDate(day.date)}
                onClick={() => setSelectedDate(day.date)}
              >
                <span
                  className="sys-bar-stack"
                  style={{ height: empty ? undefined : `${pct}%` }}
                >
                  {effectiveMetric === "tokens" ? (
                    <>
                      {outShare > 0 && (
                        <span
                          className="sys-bar-seg"
                          data-series="out"
                          style={{ height: `${outShare}%` }}
                        />
                      )}
                      {inShare > 0 && (
                        <span
                          className="sys-bar-seg"
                          data-series="in"
                          style={{ height: `${inShare}%` }}
                        />
                      )}
                    </>
                  ) : (
                    !empty && (
                      <span
                        className="sys-bar-seg"
                        data-series="cost"
                        style={{ height: "100%" }}
                      />
                    )
                  )}
                </span>
              </button>
            );
          })}
        </div>

        <div className="sys-chart-axis">
          <span>{shortDate(daily[0].date)}</span>
          {midDay && <span>{shortDate(midDay.date)}</span>}
          <span>{shortDate(daily[daily.length - 1].date)}</span>
        </div>
      </div>
    </div>
  );
}

export function Usage() {
  const lang = useLang();
  const [period, setPeriod] = useState<Period>("30");
  const [metric, setMetric] = useState<Metric>("tokens");
  const resource = useResource(
    () => http.get<UsageReport>("/api/usage", { days: period }),
    `usage:${period}`,
  );

  const periodControl = (
    <Segmented<Period>
      value={period}
      label={m("periodLabel")}
      options={[
        { value: "7", label: m("days7") },
        { value: "30", label: m("days30") },
        { value: "90", label: m("days90") },
      ]}
      onChange={setPeriod}
    />
  );

  if (!resource.data) {
    return (
      <div className="sys-page">
        <Page title={m("title")} lead={m("lead")} actions={periodControl}>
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
  const totals = data.totals;
  const cachedTotal = totals.cache_read_tokens + totals.cache_write_tokens;
  const hasCost = data.daily.some((day) => (day.cost ?? 0) > 0);
  const costSub =
    totals.cost === null
      ? m("costUnknown")
      : !totals.cost_known
        ? m("costPartial")
        : undefined;

  return (
    <div className="sys-page">
      <Page title={m("title")} lead={m("lead")} actions={periodControl}>
        <Section
          title={m("rangeNote", { from: data.from, to: data.to })}
          note={
            data.truncated
              ? m("truncatedNote")
              : data.unreadable > 0
                ? m("unreadableNote", { count: data.unreadable })
                : undefined
          }
        >
          <div className="sys-stats">
            <div className="sys-stat">
              <span className="sys-stat-label">{m("input")}</span>
              <span
                className="sys-stat-value"
                title={formatExactCount(totals.input_tokens)}
              >
                {tokens(totals.input_tokens)}
              </span>
            </div>
            <div className="sys-stat">
              <span className="sys-stat-label">{m("output")}</span>
              <span
                className="sys-stat-value"
                title={formatExactCount(totals.output_tokens)}
              >
                {tokens(totals.output_tokens)}
              </span>
            </div>
            <div className="sys-stat">
              <span className="sys-stat-label">{m("cached")}</span>
              <span className="sys-stat-value" title={formatExactCount(cachedTotal)}>
                {tokens(cachedTotal)}
              </span>
              {cachedTotal > 0 && (
                <span className="sys-stat-sub">
                  {m("cacheSub", {
                    read: tokens(totals.cache_read_tokens),
                    write: tokens(totals.cache_write_tokens),
                  })}
                </span>
              )}
            </div>
            <div className="sys-stat">
              <span className="sys-stat-label">{m("cost")}</span>
              <span className="sys-stat-value">
                {formatCostValue(totals.cost, totals.cost_known)}
              </span>
              {costSub && <span className="sys-stat-sub">{costSub}</span>}
            </div>
            <div className="sys-stat">
              <span className="sys-stat-label">{m("sessions")}</span>
              <span className="sys-stat-value">{formatExactCount(totals.sessions)}</span>
              <span className="sys-stat-sub">
                {m("requestsSub", { count: formatExactCount(totals.requests) })}
              </span>
            </div>
          </div>

          {data.truncated && data.unreadable > 0 && (
            <p className="sys-note-bar">{m("unreadableNote", { count: data.unreadable })}</p>
          )}
        </Section>

        <Section title={m("daily")}>
          {data.daily.length === 0 ? (
            <Empty>{m("dailyEmpty", { days: data.days })}</Empty>
          ) : (
            <DailyBarChart
              daily={data.daily}
              metric={metric}
              onMetricChange={setMetric}
              hasCost={hasCost}
            />
          )}
        </Section>

        <Section title={m("models")}>
          {data.models.length === 0 ? (
            <Empty>{m("modelsEmpty")}</Empty>
          ) : (
            <div className="sys-table-wrap">
              <table className="sys-table">
                <thead>
                  <tr>
                    <th>{m("colModel")}</th>
                    <th className="sys-num">{m("colRequests")}</th>
                    <th className="sys-num">{m("colInput")}</th>
                    <th className="sys-num">{m("colOutput")}</th>
                    <th className="sys-num">{m("colCache")}</th>
                    <th className="sys-num">{m("colCost")}</th>
                  </tr>
                </thead>
                <tbody>
                  {data.models.map((row) => {
                    const rowCache = row.cache_read_tokens + row.cache_write_tokens;
                    return (
                      <tr key={row.model}>
                        <td className="sys-model-cell" title={row.model}>
                          {row.model}
                        </td>
                        <td className="sys-num">{formatExactCount(row.requests)}</td>
                        <td
                          className="sys-num"
                          title={formatExactCount(row.input_tokens)}
                        >
                          {tokens(row.input_tokens)}
                        </td>
                        <td
                          className="sys-num"
                          title={formatExactCount(row.output_tokens)}
                        >
                          {tokens(row.output_tokens)}
                        </td>
                        <td className="sys-num" title={formatExactCount(rowCache)}>
                          {tokens(rowCache)}
                        </td>
                        <td className="sys-num">
                          {formatCostValue(row.cost, row.cost_known)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Section>

        <Section title={m("topSessions")} note={m("topSessionsNote")}>
          {data.sessions.length === 0 ? (
            <Empty>{m("topSessionsEmpty")}</Empty>
          ) : (
            <div className="items">
              {data.sessions.map((item) => {
                const totalTok = item.input_tokens + item.output_tokens;
                const when = relativeTime(item.last_used, lang) || item.last_used;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className="item sys-item"
                    onClick={() => navigate(sessionPath(item.id))}
                  >
                    <div className="item-main">
                      <div className="item-title">
                        <span title={item.title ?? item.id}>
                          {item.title || m("untitled")}
                        </span>
                      </div>
                      <div
                        className="item-meta"
                        title={item.last_used}
                      >
                        {m("sessionMeta", {
                          total: tokens(totalTok),
                          in: tokens(item.input_tokens),
                          out: tokens(item.output_tokens),
                          requests: formatExactCount(item.requests),
                          when,
                        })}
                      </div>
                    </div>
                    <div className="item-actions">
                      <span className="mono num">
                        {formatCostValue(item.cost, item.cost_known)}
                      </span>
                      <ChevronRight size={14} aria-hidden />
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </Section>
      </Page>
    </div>
  );
}
