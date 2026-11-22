// The two choices made per session, beside the message box: which model
// answers and what it may do without asking.

import { api } from "../../core/api";
import { modelName } from "../../core/format";
import { errorText } from "../../core/http";
import { store } from "../../core/store";
import type { Status } from "../../core/types";
import { defineMessages, useLang } from "../../i18n";
import { toast } from "../../ui/form";
import { Menu } from "../../ui/Menu";

const m = defineMessages(
  {
    model: "Model and reasoning effort",
    effort: "Reasoning effort",
    change: "Change model…",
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
    model: "模型与推理强度",
    effort: "推理强度",
    change: "更换模型…",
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

const EFFORTS = ["low", "medium", "high", "xhigh", "max", "auto"];
type ModeKey = "default" | "acceptEdits" | "plan" | "dontAsk" | "strict" | "bypass";
const KNOWN: ModeKey[] = ["default", "acceptEdits", "plan", "dontAsk", "strict", "bypass"];

export function modeLabel(mode: string): string {
  return KNOWN.includes(mode as ModeKey) ? m(mode as ModeKey) : mode;
}

export function ModelPicker({ session, status }: { session: string; status: Status }) {
  useLang();
  if (!status.model) return null;
  return (
    <Menu
      className="chip pick"
      label={m("model")}
      groups={[
        {
          title: m("effort"),
          items: EFFORTS.map((level) => ({
            label: level,
            checked: status.effort === level,
            // The same command the terminal uses, visible in the transcript.
            onSelect: () => void api.submit(session, `/effort ${level}`),
          })),
        },
        { items: [{ label: m("change"), onSelect: () => store.prefill(session, "/model ") }] },
      ]}
    >
      <b>{status.model_name || modelName(status.model)}</b>
      {status.effort ? <span>{status.effort}</span> : null}
    </Menu>
  );
}

export function ModePicker({ session, status, modes }: { session: string; status: Status; modes: string[] }) {
  useLang();
  const current = status.permission_mode ?? "";
  if (!current) return null;
  const offered = (modes.length ? modes : KNOWN).filter((mode) => KNOWN.includes(mode as ModeKey)) as ModeKey[];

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
      className="chip pick"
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
      {modeLabel(current)}
    </Menu>
  );
}
