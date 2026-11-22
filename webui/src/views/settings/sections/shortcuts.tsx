import { Keyboard } from "lucide-react";
import { useEffect, useState } from "react";
import { usePrefs } from "../../../core/prefs";
import {
  bind,
  chordFor,
  chordOf,
  COMMAND_IDS,
  conflict,
  DEFAULT_CHORDS,
  printChord,
  type CommandId,
} from "../../../core/shortcuts";
import { defineMessages, useLang } from "../../../i18n";
import { Button, Page, Row, Section } from "../../../ui/form";
import type { SectionDef } from "../section";

const m = defineMessages(
  {
    title: "Shortcuts",
    lead: "Keys for moving around this client. Press Change, then the keys you want.",
    palette: "Open the command palette",
    settings: "Open settings",
    find: "Find in the open session",
    searchSessions: "Search in conversations",
    newSession: "Start a new session",
    togglePanel: "Show or hide the side panel",
    toggleSidebar: "Show or hide the session list",
    focusComposer: "Go to the message box",
    nextSession: "Next session in the list",
    previousSession: "Previous session in the list",
    shortcuts: "Show the shortcut list",
    change: "Change",
    reset: "Reset",
    resetAll: "Reset all",
    press: "Press the keys…",
    taken: "Already used by “{command}”.",
    composer: "In the message box",
    composerNote: "These follow the terminal and cannot be changed.",
    send: "Send, or take the highlighted suggestion",
    newline: "New line",
    stop: "Stop the running turn and send what is queued",
    history: "Earlier and later messages, from an empty box",
    complete: "Commands, files and agents, shell line",
    approve: "Answer an approval: once, session, always, deny",
  },
  {
    title: "快捷键",
    lead: "在此客户端中移动的按键。点“更改”，然后按下想用的键。",
    palette: "打开命令面板",
    settings: "打开设置",
    find: "在当前会话中查找",
    searchSessions: "在对话内容中搜索",
    newSession: "新建会话",
    togglePanel: "显示或隐藏侧面板",
    toggleSidebar: "显示或隐藏会话列表",
    focusComposer: "跳到输入框",
    nextSession: "列表中的下一个会话",
    previousSession: "列表中的上一个会话",
    shortcuts: "显示快捷键列表",
    change: "更改",
    reset: "恢复默认",
    resetAll: "全部恢复默认",
    press: "请按下按键…",
    taken: "已被“{command}”使用。",
    composer: "在输入框中",
    composerNote: "与终端一致，不可更改。",
    send: "发送，或采用高亮的补全",
    newline: "换行",
    stop: "停止当前轮次并发送排队的消息",
    history: "输入框为空时，浏览之前和之后的消息",
    complete: "命令、文件与代理、shell 命令",
    approve: "回答审批：一次、本会话、始终、拒绝",
  },
);

const FIXED: [string, "send" | "newline" | "stop" | "history" | "complete" | "approve"][] = [
  ["enter", "send"],
  ["shift+enter", "newline"],
  ["esc", "stop"],
  ["↑ ↓", "history"],
  ["/  @  !", "complete"],
  ["y  s  a  n", "approve"],
];

function Shortcuts() {
  useLang();
  usePrefs(); // Re-render when a binding changes.
  const [recording, setRecording] = useState<CommandId | null>(null);
  const [problem, setProblem] = useState<{ id: CommandId; text: string } | null>(null);

  useEffect(() => {
    if (!recording) return;
    const onKey = (event: KeyboardEvent) => {
      event.preventDefault();
      event.stopPropagation();
      if (event.key === "Escape") return setRecording(null);
      const chord = chordOf(event);
      if (!chord) return;
      const other = conflict(recording, chord);
      if (other) return setProblem({ id: recording, text: m("taken", { command: m(other) }) });
      bind(recording, chord);
      setProblem(null);
      setRecording(null);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [recording]);

  return (
    <Page
      title={m("title")}
      lead={m("lead")}
      actions={<Button kind="quiet" onClick={() => COMMAND_IDS.forEach((id) => bind(id, null))}>{m("resetAll")}</Button>}
    >
      <Section>
        {COMMAND_IDS.map((id) => (
          <Row key={id} label={m(id)} error={problem?.id === id ? problem.text : null}>
            <span className="keys-row">
              <kbd className="keys" data-recording={recording === id || undefined}>
                {recording === id ? m("press") : printChord(chordFor(id))}
              </kbd>
              <Button kind="quiet" onClick={() => (setProblem(null), setRecording(recording === id ? null : id))}>
                {m("change")}
              </Button>
              {chordFor(id) !== DEFAULT_CHORDS[id] && (
                <Button kind="quiet" onClick={() => bind(id, null)}>
                  {m("reset")}
                </Button>
              )}
            </span>
          </Row>
        ))}
      </Section>
      <Section title={m("composer")} note={m("composerNote")}>
        {FIXED.map(([keys, label]) => (
          <Row key={label} label={m(label)}>
            <kbd className="keys">{keys}</kbd>
          </Row>
        ))}
      </Section>
    </Page>
  );
}

export const section: SectionDef = {
  id: "shortcuts",
  group: "client",
  order: 30,
  label: () => m("title"),
  icon: Keyboard,
  render: () => <Shortcuts />,
};
