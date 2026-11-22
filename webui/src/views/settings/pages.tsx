// The settings pages that are plain forms over `config.yaml` and the
// interface preferences. Pages with their own data live in their own files.

import { useState } from "react";
import { http } from "../../core/http";
import { setPrefs, usePrefs } from "../../core/prefs";
import { setTheme, useTheme, type Theme } from "../../core/theme";
import { defineMessages, setLang, useLang, type Lang } from "../../i18n";
import { Badge, Button, Page, Row, Section, Segmented, Toggle, toast, useResource } from "../../ui/form";
import { ConfigRows, unplacedKeys, useConfig } from "./config";

const m = defineMessages(
  {
    general: "General",
    generalLead: "Defaults for every session, in the browser and in the terminal. They are stored in config.yaml.",
    sessions: "Sessions",
    composer: "Composer",
    composerNote: "How this client sends what you type.",
    sendKey: "Send with",
    sendKeyHint: "The other key starts a new line.",
    sendEnter: "Enter",
    sendMod: "⌘/Ctrl + Enter",
    followUp: "While a turn is running, Enter",
    followUpHint: "A queued message reaches the agent at its next step or when the turn ends. Interrupting stops the turn and sends it at once.",
    queue: "Queues",
    steer: "Interrupts",
    vim: "Vim keys",
    vimHint: "Normal and insert modes in the message box.",
    delegation: "Delegation",
    delegationNote: "Limits for work the agent hands to sub-agents.",
    terminal: "Terminal",
    models: "Models",
    modelsLead: "Which model answers, where it is reached and how hard it thinks.",
    main: "Main model",
    connection: "Connection",
    helpers: "Helper models",
    cloud: "Cloud platforms",
    cloudNote: "Only needed for Azure OpenAI and Vertex AI.",
    cache: "Prompt cache",
    voice: "Voice",
    voiceLead: "Dictation turns speech into a message. It uses the model's provider unless another is set here.",
    appearance: "Appearance",
    appearanceLead: "How this client looks. These choices follow you to every browser that opens this gateway.",
    look: "Look",
    theme: "Theme",
    themeSystem: "System",
    themeLight: "Paper",
    themeDark: "Lacquer",
    language: "Language",
    fontSize: "Text size",
    small: "Small",
    normal: "Normal",
    large: "Large",
    width: "Reading width",
    narrow: "Narrow",
    wide: "Wide",
    density: "Spacing",
    comfortable: "Comfortable",
    compact: "Compact",
    transcript: "Transcript",
    detail: "Work shown",
    detailHint: "Compact keeps the answer and folds the steps; verbose opens every step and its output.",
    detailCompact: "Compact",
    detailNormal: "Normal",
    detailThinking: "Thinking",
    detailVerbose: "Verbose",
    wrap: "Wrap long code lines",
    other: "Other keys",
    otherLead: "Keys in config.yaml that have no page of their own yet.",
    otherNone: "Every key has a page.",
    testModel: "Test connection",
    testing: "Testing…",
    testOk: "Connected ({ms} ms).",
    voiceStatus: "Dictation status",
    voiceReady: "Ready",
    voiceUnavailable: "Unavailable",
  },
  {
    general: "通用",
    generalLead: "所有会话的默认值，浏览器与终端共用，保存在 config.yaml 中。",
    sessions: "会话",
    composer: "输入",
    composerNote: "此客户端如何发送你输入的内容。",
    sendKey: "发送键",
    sendKeyHint: "另一个键用于换行。",
    sendEnter: "回车",
    sendMod: "⌘/Ctrl + 回车",
    followUp: "运行中按回车",
    followUpHint: "排队的消息会在代理的下一步或本轮结束时送达；打断则停止本轮并立即发送。",
    queue: "排队",
    steer: "打断",
    vim: "Vim 键位",
    vimHint: "输入框支持普通模式与插入模式。",
    delegation: "委派",
    delegationNote: "代理把工作分给子代理时的上限。",
    terminal: "终端",
    models: "模型",
    modelsLead: "由哪个模型回答、从哪里访问、思考多深。",
    main: "主模型",
    connection: "连接",
    helpers: "辅助模型",
    cloud: "云平台",
    cloudNote: "仅 Azure OpenAI 与 Vertex AI 需要。",
    cache: "提示缓存",
    voice: "语音",
    voiceLead: "听写把语音转成消息。默认沿用模型的供应商，也可在此单独指定。",
    appearance: "外观",
    appearanceLead: "此客户端的样子。这些选择会跟随你到每个打开此网关的浏览器。",
    look: "样式",
    theme: "主题",
    themeSystem: "跟随系统",
    themeLight: "纸",
    themeDark: "漆",
    language: "语言",
    fontSize: "文字大小",
    small: "小",
    normal: "标准",
    large: "大",
    width: "阅读宽度",
    narrow: "窄",
    wide: "宽",
    density: "间距",
    comfortable: "宽松",
    compact: "紧凑",
    transcript: "转录",
    detail: "显示的工作量",
    detailHint: "精简只留回答并折叠步骤；详尽展开每一步及其输出。",
    detailCompact: "精简",
    detailNormal: "常规",
    detailThinking: "思考",
    detailVerbose: "详尽",
    wrap: "长代码行自动换行",
    other: "其他键",
    otherLead: "config.yaml 中尚无专门页面的键。",
    otherNone: "每个键都已有页面。",
    testModel: "测试连接",
    testing: "正在测试…",
    testOk: "连接正常（{ms} ms）。",
    voiceStatus: "听写状态",
    voiceReady: "可用",
    voiceUnavailable: "不可用",
  },
);

const GENERAL_SESSION = ["harness.permission_mode", "harness.reasoning_display", "harness.brief_mode_enabled", "cli.stream"];
const GENERAL_DELEGATION = ["harness.task_delegate_max_batch_size", "harness.task_delegate_max_concurrency", "harness.teammate_mode"];
const GENERAL_TERMINAL = ["cli.session"];
const MODEL_MAIN = ["model.provider", "model.name", "model.reasoning_effort", "model.context_window"];
const MODEL_CONNECTION = ["model.api_key", "model.base_url"];
const MODEL_HELPERS = ["model.small_model", "model.small_model_context_window", "harness.advisor_model"];
const MODEL_CLOUD = ["model.azure_api_version", "model.vertex_ai_location", "model.vertex_ai_credentials_path"];
const MODEL_CACHE = ["model.prompt_cache.mode", "model.prompt_cache.endpoint_protocol"];
const VOICE = ["voice.enabled", "voice.provider", "voice.model", "voice.api_key", "voice.base_url", "voice.api_version"];

/** Keys placed on a page, here or in a page of its own. */
export const PLACED_KEYS = new Set([
  ...GENERAL_SESSION,
  ...GENERAL_DELEGATION,
  ...GENERAL_TERMINAL,
  ...MODEL_MAIN,
  ...MODEL_CONNECTION,
  ...MODEL_HELPERS,
  ...MODEL_CLOUD,
  ...MODEL_CACHE,
  ...VOICE,
  "harness.auto_dream_write_mode",
  "skills.enabled",
  "skills.project_skills_dir",
  "skills.user_skills_dir",
]);

export function General() {
  useLang();
  const prefs = usePrefs();
  return (
    <Page title={m("general")} lead={m("generalLead")}>
      <Section title={m("sessions")}>
        <ConfigRows paths={GENERAL_SESSION} />
      </Section>
      <Section title={m("composer")} note={m("composerNote")}>
        <Row label={m("sendKey")} hint={m("sendKeyHint")}>
          <Segmented
            value={prefs.sendKey}
            label={m("sendKey")}
            options={[
              { value: "enter", label: m("sendEnter") },
              { value: "mod-enter", label: m("sendMod") },
            ]}
            onChange={(sendKey) => setPrefs({ sendKey })}
          />
        </Row>
        <Row label={m("followUp")} hint={m("followUpHint")}>
          <Segmented
            value={prefs.followUp}
            label={m("followUp")}
            options={[
              { value: "queue", label: m("queue") },
              { value: "steer", label: m("steer") },
            ]}
            onChange={(followUp) => setPrefs({ followUp })}
          />
        </Row>
        <Row label={m("vim")} hint={m("vimHint")}>
          <Toggle checked={prefs.vim} label={m("vim")} onChange={(vim) => setPrefs({ vim })} />
        </Row>
      </Section>
      <Section title={m("delegation")} note={m("delegationNote")}>
        <ConfigRows paths={GENERAL_DELEGATION} />
      </Section>
      <Section title={m("terminal")}>
        <ConfigRows paths={GENERAL_TERMINAL} />
      </Section>
    </Page>
  );
}

export function Models() {
  useLang();
  const [testing, setTesting] = useState(false);
  const testConnection = async () => {
    setTesting(true);
    try {
      const result = await http.post<{ ok: boolean; latency_ms?: number; error?: string }>(
        "/api/diagnostics/model-test",
        {},
      );
      if (result.ok) {
        toast(m("testOk", { ms: Math.round(result.latency_ms ?? 0) }));
      } else {
        toast(result.error || "Connection failed.", "error");
      }
    } catch (error) {
      toast((error as Error).message, "error");
    } finally {
      setTesting(false);
    }
  };
  return (
    <Page
      title={m("models")}
      lead={m("modelsLead")}
      actions={
        <Button onClick={() => void testConnection()} disabled={testing}>
          {m(testing ? "testing" : "testModel")}
        </Button>
      }
    >
      <Section title={m("main")}>
        <ConfigRows paths={MODEL_MAIN} />
      </Section>
      <Section title={m("connection")}>
        <ConfigRows paths={MODEL_CONNECTION} />
      </Section>
      <Section title={m("helpers")}>
        <ConfigRows paths={MODEL_HELPERS} />
      </Section>
      <Section title={m("cache")}>
        <ConfigRows paths={MODEL_CACHE} />
      </Section>
      <Section title={m("cloud")} note={m("cloudNote")}>
        <ConfigRows paths={MODEL_CLOUD} />
      </Section>
    </Page>
  );
}

interface VoiceStatus {
  enabled: boolean;
  provider: string | null;
  model: string | null;
  available: boolean;
  reason: string | null;
}

export function Voice() {
  useLang();
  const { data } = useConfig();
  const statusKey = JSON.stringify(data.values.voice ?? {});
  const voice = useResource(() => http.get<VoiceStatus>("/api/voice"), statusKey);
  return (
    <Page title={m("voice")} lead={m("voiceLead")}>
      {voice.data && (
        <Section>
          <Row
            label={m("voiceStatus")}
            hint={voice.data.reason ?? undefined}
            code={voice.data.provider && voice.data.model ? `${voice.data.provider} / ${voice.data.model}` : undefined}
          >
            <Badge tone={voice.data.available ? "live" : "off"}>
              {m(voice.data.available ? "voiceReady" : "voiceUnavailable")}
            </Badge>
          </Row>
        </Section>
      )}
      <Section>
        <ConfigRows paths={VOICE} />
      </Section>
    </Page>
  );
}

const THEMES: Theme[] = ["system", "light", "dark"];

export function Appearance() {
  const lang = useLang();
  const theme = useTheme();
  const prefs = usePrefs();
  return (
    <Page title={m("appearance")} lead={m("appearanceLead")}>
      <Section title={m("look")}>
        <Row label={m("theme")}>
          <Segmented
            value={theme}
            label={m("theme")}
            options={THEMES.map((value) => ({
              value,
              label: m(value === "system" ? "themeSystem" : value === "light" ? "themeLight" : "themeDark"),
            }))}
            onChange={setTheme}
          />
        </Row>
        <Row label={m("language")}>
          <Segmented<Lang>
            value={lang}
            label={m("language")}
            options={[
              { value: "en", label: "English" },
              { value: "zh", label: "简体中文" },
            ]}
            onChange={setLang}
          />
        </Row>
        <Row label={m("fontSize")}>
          <Segmented
            value={prefs.fontSize}
            label={m("fontSize")}
            options={[
              { value: "small", label: m("small") },
              { value: "normal", label: m("normal") },
              { value: "large", label: m("large") },
            ]}
            onChange={(fontSize) => setPrefs({ fontSize })}
          />
        </Row>
        <Row label={m("width")}>
          <Segmented
            value={prefs.width}
            label={m("width")}
            options={[
              { value: "narrow", label: m("narrow") },
              { value: "normal", label: m("normal") },
              { value: "wide", label: m("wide") },
            ]}
            onChange={(width) => setPrefs({ width })}
          />
        </Row>
        <Row label={m("density")}>
          <Segmented
            value={prefs.density}
            label={m("density")}
            options={[
              { value: "comfortable", label: m("comfortable") },
              { value: "compact", label: m("compact") },
            ]}
            onChange={(density) => setPrefs({ density })}
          />
        </Row>
      </Section>
      <Section title={m("transcript")}>
        <Row label={m("detail")} hint={m("detailHint")} stack>
          <Segmented
            value={prefs.detail}
            label={m("detail")}
            options={[
              { value: "compact", label: m("detailCompact") },
              { value: "normal", label: m("detailNormal") },
              { value: "thinking", label: m("detailThinking") },
              { value: "verbose", label: m("detailVerbose") },
            ]}
            onChange={(detail) => setPrefs({ detail })}
          />
        </Row>
        <Row label={m("wrap")}>
          <Toggle checked={prefs.wrapCode} label={m("wrap")} onChange={(wrapCode) => setPrefs({ wrapCode })} />
        </Row>
      </Section>
    </Page>
  );
}

/** Whatever the schema has that no page placed: nothing is left unreachable. */
export function OtherKeys() {
  useLang();
  const { data } = useConfig();
  const keys = unplacedKeys(data.schema, PLACED_KEYS);
  return (
    <Page title={m("other")} lead={m("otherLead")}>
      <Section>{keys.length ? <ConfigRows paths={keys} /> : <p className="quiet">{m("otherNone")}</p>}</Section>
    </Page>
  );
}

export const pageTitle = {
  general: () => m("general"),
  models: () => m("models"),
  voice: () => m("voice"),
  appearance: () => m("appearance"),
  other: () => m("other"),
};
