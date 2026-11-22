import { Bell } from "lucide-react";
import { useState } from "react";
import { askNotifyPermission, notifyPermission, playSound, showNotice } from "../../../core/notify";
import { setPrefs, usePrefs } from "../../../core/prefs";
import { defineMessages, useLang } from "../../../i18n";
import { Button, Page, Row, Section, Segmented, Toggle } from "../../../ui/form";
import type { SectionDef } from "../section";

const m = defineMessages(
  {
    title: "Notifications",
    lead: "Koder can tell you when a session finishes or waits for you while you are looking at something else.",
    browser: "Browser notifications",
    granted: "Allowed in this browser.",
    denied: "Blocked in this browser. Allow notifications for this site in the browser's settings.",
    default: "Not allowed yet in this browser.",
    unsupported: "This browser does not support notifications.",
    allow: "Allow",
    test: "Send a test",
    testTitle: "Koder",
    testBody: "This is what a notification looks like.",
    when: "When",
    done: "A turn finishes",
    doneHint: "In the background: only when you are not looking at that session.",
    never: "Never",
    background: "In the background",
    always: "Always",
    input: "A session waits for you",
    inputHint: "An approval or a question is open.",
    sound: "Sound",
    soundNone: "None",
    soundTick: "Tick",
    soundBell: "Bell",
    play: "Play",
  },
  {
    title: "通知",
    lead: "当你在看别处时，Koder 可以在会话结束或等你处理时提醒你。",
    browser: "浏览器通知",
    granted: "此浏览器已允许。",
    denied: "此浏览器已阻止。请在浏览器设置中允许本站发送通知。",
    default: "此浏览器尚未允许。",
    unsupported: "此浏览器不支持通知。",
    allow: "允许",
    test: "发送测试通知",
    testTitle: "Koder",
    testBody: "通知就是这个样子。",
    when: "何时提醒",
    done: "一轮结束时",
    doneHint: "“在后台时”指你没有在看该会话的时候。",
    never: "从不",
    background: "在后台时",
    always: "总是",
    input: "会话等你处理时",
    inputHint: "有待批准的操作或待回答的问题。",
    sound: "提示音",
    soundNone: "无",
    soundTick: "滴答",
    soundBell: "铃声",
    play: "试听",
  },
);

function Notifications() {
  useLang();
  const prefs = usePrefs();
  const [permission, setPermission] = useState(notifyPermission);
  return (
    <Page title={m("title")} lead={m("lead")}>
      <Section title={m("browser")}>
        <Row label={m("browser")} hint={m(permission)}>
          {permission === "default" && (
            <Button onClick={async () => setPermission(await askNotifyPermission())}>{m("allow")}</Button>
          )}
          {permission === "granted" && (
            <Button onClick={() => void showNotice({ title: m("testTitle"), body: m("testBody") })}>{m("test")}</Button>
          )}
        </Row>
      </Section>
      <Section title={m("when")}>
        <Row label={m("done")} hint={m("doneHint")}>
          <Segmented
            value={prefs.notifyDone}
            label={m("done")}
            options={[
              { value: "never", label: m("never") },
              { value: "background", label: m("background") },
              { value: "always", label: m("always") },
            ]}
            onChange={(notifyDone) => setPrefs({ notifyDone })}
          />
        </Row>
        <Row label={m("input")} hint={m("inputHint")}>
          <Toggle checked={prefs.notifyInput} label={m("input")} onChange={(notifyInput) => setPrefs({ notifyInput })} />
        </Row>
        <Row label={m("sound")}>
          <Segmented
            value={prefs.sound}
            label={m("sound")}
            options={[
              { value: "none", label: m("soundNone") },
              { value: "tick", label: m("soundTick") },
              { value: "bell", label: m("soundBell") },
            ]}
            onChange={(sound) => {
              setPrefs({ sound });
              playSound(sound);
            }}
          />
        </Row>
      </Section>
    </Page>
  );
}

export const section: SectionDef = {
  id: "notifications",
  group: "client",
  order: 20,
  label: () => m("title"),
  icon: Bell,
  render: () => <Notifications />,
};
