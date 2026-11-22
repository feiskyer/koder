// Compact bottom-bar pickers shared by both the live Session composer and the
// Welcome (new session) composer: model, reasoning effort, and permission mode.

import {
  Brain,
  ChevronDown,
  Cpu,
  ListChecks,
  Shield,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
} from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../core/api";
import { modelName } from "../../core/format";
import { errorText, http } from "../../core/http";
import { navigate } from "../../core/router";
import { store } from "../../core/store";
import type { Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { toast } from "../../ui/form";
import { Menu } from "../../ui/Menu";

const m = defineMessages(
  {
    model: "Model",
    configuredModels: "Configured models",
    effort: "Reasoning effort",
    effortLow: "Low",
    effortMedium: "Medium",
    effortHigh: "High",
    effortXhigh: "XHigh",
    effortMax: "Max",
    effortAuto: "Auto",
    change: "Change model…",
    customModel: "Enter model name…",
    modelSettings: "Model settings…",
    mode: "Permission mode",
    default: "Ask before changes",
    defaultHint: "edits and risky commands wait for you",
    acceptEdits: "Accept edits",
    acceptEditsHint: "file edits in the project go ahead",
    plan: "Plan only",
    planHint: "reads and proposes, changes nothing",
    dontAsk: "Don't ask",
    dontAskHint: "anything that would ask is refused",
    strict: "Strict",
    strictHint: "ask as in the default mode",
    bypass: "Bypass approvals",
    bypassHint: "everything not denied by a rule runs",
    bypassConfirm:
      "Bypass lets this session run commands and edit files without asking. Use it only in a directory you can afford to lose. Continue?",
  },
  {
    model: "模型",
    configuredModels: "已配置模型",
    effort: "推理强度",
    effortLow: "低",
    effortMedium: "中",
    effortHigh: "高",
    effortXhigh: "极高",
    effortMax: "最大",
    effortAuto: "自动",
    change: "更换模型…",
    customModel: "输入模型名…",
    modelSettings: "模型设置…",
    mode: "权限模式",
    default: "修改前询问",
    defaultHint: "编辑和有风险的命令等你确认",
    acceptEdits: "自动接受编辑",
    acceptEditsHint: "项目内的文件编辑直接执行",
    plan: "仅计划",
    planHint: "只阅读并提出方案，不做修改",
    dontAsk: "不询问",
    dontAskHint: "需要询问的操作一律拒绝",
    strict: "严格",
    strictHint: "与默认模式一样询问",
    bypass: "跳过审批",
    bypassHint: "未被规则禁止的操作都会执行",
    bypassConfirm: "跳过审批后，此会话可以不经询问就运行命令和修改文件。只应在可以承受损失的目录中使用。继续吗？",
  },
);

export const EFFORTS = ["low", "medium", "high", "xhigh", "max", "auto"] as const;
export type EffortKey = (typeof EFFORTS)[number];
const EFFORT_LABELS: Record<
  EffortKey,
  "effortLow" | "effortMedium" | "effortHigh" | "effortXhigh" | "effortMax" | "effortAuto"
> = {
  low: "effortLow",
  medium: "effortMedium",
  high: "effortHigh",
  xhigh: "effortXhigh",
  max: "effortMax",
  auto: "effortAuto",
};

export type ModeKey = "default" | "acceptEdits" | "plan" | "dontAsk" | "strict" | "bypass";
export const KNOWN_MODES: ModeKey[] = ["default", "acceptEdits", "plan", "dontAsk", "strict", "bypass"];

export function modeLabel(mode: string): string {
  return KNOWN_MODES.includes(mode as ModeKey) ? m(mode as ModeKey) : mode;
}

export function modeHint(mode: ModeKey): string {
  return m(`${mode}Hint` as "defaultHint");
}

export function ModeIcon({ mode, size = 14 }: { mode: string; size?: number }) {
  switch (mode) {
    case "bypass":
      return <ShieldOff size={size} strokeWidth={1.75} aria-hidden />;
    case "acceptEdits":
      return <ShieldCheck size={size} strokeWidth={1.75} aria-hidden />;
    case "plan":
      return <ListChecks size={size} strokeWidth={1.75} aria-hidden />;
    case "dontAsk":
    case "strict":
      return <ShieldAlert size={size} strokeWidth={1.75} aria-hidden />;
    default:
      return <Shield size={size} strokeWidth={1.75} aria-hidden />;
  }
}

export function effortLabel(effort?: string | null): string {
  if (!effort) return m("effortAuto");
  const key = effort.toLowerCase() as EffortKey;
  return key in EFFORT_LABELS ? m(EFFORT_LABELS[key]) : effort;
}

interface RawConfigSummary {
  values?: {
    model?: {
      name?: string | null;
      provider?: string | null;
      reasoning_effort?: string | null;
      small_model?: string | null;
    };
    harness?: {
      advisor_model?: string | null;
    };
  };
  effective?: Record<string, string>;
}

export interface ConfigModelSummary {
  model: string;
  provider: string;
  effort: string;
  candidates: string[];
}

export async function readConfigModelSummary(): Promise<ConfigModelSummary> {
  const data = await http.get<RawConfigSummary>("/api/config");
  const modelCfg = data.values?.model;
  const effectiveModel = (data.effective?.["model.name"] || modelCfg?.name || "").trim();
  const effectiveEffort = (data.effective?.["model.reasoning_effort"] || modelCfg?.reasoning_effort || "medium").trim();
  const provider = (modelCfg?.provider || "").trim();
  const seen = new Set<string>();
  const candidates: string[] = [];
  for (const raw of [effectiveModel, modelCfg?.name, modelCfg?.small_model, data.values?.harness?.advisor_model]) {
    const value = (raw || "").trim();
    if (value && !seen.has(value)) {
      seen.add(value);
      candidates.push(value);
    }
  }
  return { model: effectiveModel, provider, effort: effectiveEffort, candidates };
}

export function ModelPicker({ session, status }: { session: string; status: Status }) {
  useLang();
  const [candidates, setCandidates] = useState<string[]>([]);

  useEffect(() => {
    let active = true;
    void readConfigModelSummary()
      .then((summary) => active && setCandidates(summary.candidates))
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [status.model]);

  if (!status.model) return null;
  const display = status.model_name || modelName(status.model);
  const current = status.model;
  const list = candidates.includes(current) || candidates.includes(display) ? candidates : [current, ...candidates];

  return (
    <Menu
      align="left"
      className="chip pick composer-ctrl"
      label={m("model")}
      groups={[
        {
          title: m("configuredModels"),
          items: list.map((entry) => {
            const label = modelName(entry);
            const activeChoice = entry === current || entry === display || label === display;
            return {
              label,
              hint: entry !== label ? entry : undefined,
              checked: activeChoice,
              onSelect: () => {
                if (!activeChoice) void api.submit(session, `/model ${entry}`);
              },
            };
          }),
        },
        {
          items: [
            { label: m("change"), onSelect: () => store.prefill(session, "/model ") },
            { label: m("modelSettings"), onSelect: () => navigate("/settings/models") },
          ],
        },
      ]}
    >
      <Cpu size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
      <b className="ctrl-label">{display}</b>
      <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
    </Menu>
  );
}

export function EffortPicker({ session, status }: { session: string; status: Status }) {
  useLang();
  if (!status.model) return null;
  const current = status.effort?.toLowerCase() || "auto";
  return (
    <Menu
      align="left"
      className="chip pick composer-ctrl"
      label={m("effort")}
      groups={[
        {
          title: m("effort"),
          items: EFFORTS.map((level) => ({
            label: m(EFFORT_LABELS[level]),
            hint: level,
            checked: current === level,
            // The same command the terminal uses, visible in the transcript.
            onSelect: () => void api.submit(session, `/effort ${level}`),
          })),
        },
      ]}
    >
      <Brain size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
      <span className="ctrl-label">{effortLabel(status.effort)}</span>
      <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
    </Menu>
  );
}

export function WelcomeModelPicker({
  value,
  defaultModel,
  candidates,
  onChange,
  onCustom,
}: {
  value: string;
  defaultModel: string;
  candidates: string[];
  onChange: (next: string) => void;
  onCustom: () => void;
}) {
  useLang();
  const active = value || defaultModel;
  const display = active ? modelName(active) : m("model");
  const list = active && !candidates.includes(active) ? [active, ...candidates] : candidates;

  return (
    <Menu
      align="left"
      className="chip pick composer-ctrl"
      label={active ? `${m("model")}: ${active}` : m("model")}
      groups={[
        ...(list.length > 0
          ? [
              {
                title: m("configuredModels"),
                items: list.map((entry) => {
                  const label = modelName(entry);
                  return {
                    label,
                    hint: entry !== label ? entry : undefined,
                    checked: entry === active,
                    onSelect: () => onChange(entry === defaultModel ? "" : entry),
                  };
                }),
              },
            ]
          : []),
        {
          items: [
            { label: m("customModel"), onSelect: onCustom },
            { label: m("modelSettings"), onSelect: () => navigate("/settings/models") },
          ],
        },
      ]}
    >
      <Cpu size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
      <b className="ctrl-label">{display}</b>
      <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
    </Menu>
  );
}

export function WelcomeEffortPicker({
  value,
  defaultEffort,
  onChange,
}: {
  value: string;
  defaultEffort: string;
  onChange: (next: string) => void;
}) {
  useLang();
  const current = (value || defaultEffort || "medium").toLowerCase();
  return (
    <Menu
      align="left"
      className="chip pick composer-ctrl"
      label={m("effort")}
      groups={[
        {
          title: m("effort"),
          items: EFFORTS.map((level) => ({
            label: m(EFFORT_LABELS[level]),
            hint: level,
            checked: current === level,
            onSelect: () => onChange(level === defaultEffort.toLowerCase() ? "" : level),
          })),
        },
      ]}
    >
      <Brain size={14} strokeWidth={1.75} className="ctrl-icon" aria-hidden />
      <span className="ctrl-label">{effortLabel(current)}</span>
      <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
    </Menu>
  );
}

export function ModePicker({ session, status, modes }: { session: string; status: Status; modes: string[] }) {
  useLang();
  const current = status.permission_mode ?? "";
  if (!current) return null;
  const offered = (modes.length ? modes : KNOWN_MODES).filter((mode) =>
    KNOWN_MODES.includes(mode as ModeKey),
  ) as ModeKey[];

  const choose = async (mode: ModeKey) => {
    if (mode === current) return;
    if (mode === "bypass" && !window.confirm(m("bypassConfirm"))) return;
    try {
      if (mode === "plan") {
        await api.submit(session, "/plan");
        return;
      }
      await api.rpc(session, "set_permission_mode", { mode });
      // Leaving plan mode restores the mode just chosen.
      if (status.plan_mode) await api.submit(session, "/plan");
    } catch (error) {
      toast(errorText(error), "error");
    }
  };

  return (
    <Menu
      align="left"
      className="chip pick composer-ctrl"
      label={m("mode")}
      dataMode={current}
      groups={[
        {
          title: m("mode"),
          items: offered.map((mode) => ({
            label: m(mode),
            hint: m(`${mode}Hint` as "defaultHint"),
            checked: mode === current,
            danger: mode === "bypass",
            onSelect: () => void choose(mode),
          })),
        },
      ]}
    >
      <span className="ctrl-icon">
        <ModeIcon mode={current} size={14} />
      </span>
      <span className="ctrl-label">{modeLabel(current)}</span>
      <ChevronDown size={13} strokeWidth={1.75} className="ctrl-caret" aria-hidden />
    </Menu>
  );
}
