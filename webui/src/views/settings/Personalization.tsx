// Output style, terminal theme and status line: the three choices the
// terminal's /output-style, /theme and /statusline commands store in the
// user's settings.json.

import { http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import {
  attempt,
  Badge,
  Button,
  Empty,
  NumberInput,
  Page,
  Row,
  Section,
  Segmented,
  TextInput,
  useResource,
} from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Personalization",
    lead: "How Koder writes and what its terminal shows. These choices are stored in `~/.koder/settings.json` and shared with the terminal.",
    loading: "Reading the settings…",
    retry: "Try again",
    saved: "Saved",
    damaged: "{path} cannot be read, so nothing here can be saved: {error} Repair it under Files.",
    style: "Output style",
    styleNote: "A persona added to the system prompt. A change applies to new sessions.",
    noStyles: "No output styles yet. Put a Markdown file with a `name` and a `description` in `~/.koder/output-styles/`, or in `.koder/output-styles/` of a project, and it is listed here.",
    none: "No style",
    noneDetail: "Koder answers in its own voice; nothing is added to the prompt.",
    use: "Use",
    inUse: "in use",
    user: "user",
    project: "project",
    missing: "file missing",
    missingDetail: "This style's file is gone, so nothing is added to the prompt. Choose another style, or none.",
    theme: "Terminal theme",
    themeNote: "Colours of the terminal interface. How this client looks is set under Appearance.",
    themeLabel: "Theme",
    themeHint: "Adaptive follows the terminal's background. A change applies when a terminal session starts.",
    adaptive: "Adaptive",
    dark: "Dark",
    light: "Light",
    statusLine: "Status line",
    statusNote: "The command's output is shown in the terminal's status line. It is a terminal feature: this client does not run it.",
    command: "Command",
    commandHint: "It receives the session's state as JSON on standard input and prints one line. Leave it empty for the built-in status line.",
    padding: "Padding",
    paddingHint: "Spaces before the command's output.",
    overridden: "In this project the status line comes from {path}, which wins over this one.",
  },
  {
    title: "个性化",
    lead: "Koder 的表达方式，以及终端里显示的内容。这些选择保存在 `~/.koder/settings.json` 中，与终端共用。",
    loading: "正在读取设置…",
    retry: "重试",
    saved: "已保存",
    damaged: "无法读取 {path}，因此这里的内容都无法保存：{error} 请在“文件”中修复。",
    style: "输出风格",
    styleNote: "附加到系统提示词中的人设。更改对新会话生效。",
    noStyles: "还没有输出风格。在 `~/.koder/output-styles/` 或项目的 `.koder/output-styles/` 中放入带有 `name` 和 `description` 的 Markdown 文件，它就会列在这里。",
    none: "不使用风格",
    noneDetail: "Koder 用自己的语气回答，不向提示词添加任何内容。",
    use: "使用",
    inUse: "使用中",
    user: "用户",
    project: "项目",
    missing: "文件缺失",
    missingDetail: "该风格的文件已不存在，因此不会向提示词添加任何内容。请选择其他风格，或不使用风格。",
    theme: "终端主题",
    themeNote: "终端界面的配色。此客户端的外观在“外观”中设置。",
    themeLabel: "主题",
    themeHint: "“自适应”跟随终端的背景色。更改在终端会话启动时生效。",
    adaptive: "自适应",
    dark: "深色",
    light: "浅色",
    statusLine: "状态栏",
    statusNote: "该命令的输出显示在终端的状态栏中。这是终端的功能：此客户端不会运行它。",
    command: "命令",
    commandHint: "它从标准输入收到 JSON 格式的会话状态，并输出一行文字。留空则使用内置状态栏。",
    padding: "缩进",
    paddingHint: "命令输出前的空格数。",
    overridden: "在此项目中，状态栏来自 {path}，它优先于这里的设置。",
  },
);

const THEMES = ["adaptive", "dark", "light"] as const;
type Theme = (typeof THEMES)[number];
const MAX_PADDING = 200;

interface Style {
  name: string;
  description: string;
  source: "user" | "project";
  path: string;
}

interface StatusLine {
  command: string;
  padding: number;
}

interface PersonalizationData {
  settings: { path: string; exists: boolean; error: string | null };
  styles: Style[];
  /** The saved style name, or null when none is chosen. */
  style: string | null;
  /** A style is saved but its file no longer exists. */
  style_missing: boolean;
  theme: Theme;
  statusLine: {
    user: StatusLine | null;
    effective: (StatusLine & { scope: "user" | "project" | "local"; path: string }) | null;
  };
}

/** `path` with the home directory written as `~`. */
const tilde = (path: string, home?: string) =>
  home && path.startsWith(`${home}/`) ? `~${path.slice(home.length)}` : path;

export function Personalization({ cwd, home }: { cwd?: string; home?: string }) {
  useLang();
  const resource = useResource(
    () => http.get<PersonalizationData>("/api/personalization", { cwd }),
    `personalization:${cwd ?? ""}`,
  );
  const lead = inlineCode(m("lead"));

  if (!resource.data) {
    return (
      <Page title={m("title")} lead={lead}>
        {resource.error ? (
          <Empty action={<Button onClick={resource.reload}>{m("retry")}</Button>}>
            <span className="inline-error">{resource.error}</span>
          </Empty>
        ) : (
          <p className="quiet">{m("loading")}</p>
        )}
      </Page>
    );
  }

  const data = resource.data;
  const blocked = Boolean(data.settings.error);
  // Without a project only what the user owns is offered.
  const styles = data.styles.filter((style) => cwd || style.source === "user");
  const stored = data.statusLine.user;
  const effective = cwd ? data.statusLine.effective : null;

  const change = async (body: Record<string, unknown>) => {
    const done = await attempt(
      async () => resource.set(await http.patch<PersonalizationData>("/api/personalization", { cwd, ...body })),
      m("saved"),
    );
    if (!done) await resource.reload();
  };
  const saveStatusLine = (command: string, padding: number) =>
    change({ statusLine: command ? { command, padding } : null });

  return (
    <Page title={m("title")} lead={lead}>
      {data.settings.error && (
        <p className="inline-error">
          {m("damaged", { path: tilde(data.settings.path, home), error: data.settings.error })}
        </p>
      )}

      <Section title={m("style")} note={m("styleNote")}>
        {styles.length === 0 && !data.style ? (
          <Empty>{inlineCode(m("noStyles"))}</Empty>
        ) : (
          <div className="items">
            <div className="item">
              <div className="item-main">
                <div className="item-title">
                  <span>{m("none")}</span>
                </div>
                <div className="item-detail">{m("noneDetail")}</div>
              </div>
              <div className="item-actions">
                {data.style === null ? (
                  <Badge tone="live">{m("inUse")}</Badge>
                ) : (
                  <Button disabled={blocked} onClick={() => change({ style: null })}>
                    {m("use")}
                  </Button>
                )}
              </div>
            </div>
            {data.style_missing && data.style && (
              <div className="item">
                <div className="item-main">
                  <div className="item-title">
                    <span title={data.style}>{data.style}</span>
                    <Badge tone="warn">{m("missing")}</Badge>
                  </div>
                  <div className="item-detail">{m("missingDetail")}</div>
                </div>
              </div>
            )}
            {styles.map((style) => (
              <div className="item" key={`${style.source}:${style.name}`}>
                <div className="item-main">
                  <div className="item-title">
                    <span title={style.name}>{style.name}</span>
                    <Badge>{m(style.source === "project" ? "project" : "user")}</Badge>
                  </div>
                  {style.description && (
                    <div className="item-detail" title={style.description}>
                      {style.description}
                    </div>
                  )}
                  <div className="item-meta" title={style.path}>
                    {tilde(style.path, home)}
                  </div>
                </div>
                <div className="item-actions">
                  {!data.style_missing && data.style === style.name ? (
                    <Badge tone="live">{m("inUse")}</Badge>
                  ) : (
                    <Button disabled={blocked} onClick={() => change({ style: style.name })}>
                      {m("use")}
                    </Button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </Section>

      <Section title={m("theme")} note={m("themeNote")}>
        <Row label={m("themeLabel")} hint={m("themeHint")} code="outputStyle.theme">
          <Segmented<Theme>
            value={data.theme}
            label={m("themeLabel")}
            disabled={blocked}
            options={THEMES.map((value) => ({ value, label: m(value) }))}
            onChange={(theme) => change({ theme })}
          />
        </Row>
      </Section>

      <Section title={m("statusLine")} note={m("statusNote")}>
        <Row
          label={m("command")}
          hint={m("commandHint")}
          code="statusLine.command"
          note={
            effective && effective.scope !== "user"
              ? m("overridden", { path: tilde(effective.path, home) })
              : undefined
          }
          stack
        >
          <TextInput
            value={stored?.command ?? ""}
            label={m("command")}
            placeholder="~/.koder/statusline.sh"
            disabled={blocked}
            mono
            onCommit={(text) => saveStatusLine(text.trim(), stored?.padding ?? 0)}
          />
        </Row>
        <Row label={m("padding")} hint={m("paddingHint")} code="statusLine.padding">
          <NumberInput
            value={stored ? stored.padding : null}
            label={m("padding")}
            placeholder="0"
            min={0}
            max={MAX_PADDING}
            disabled={blocked || !stored}
            onCommit={(padding) => stored && saveStatusLine(stored.command, Math.round(padding ?? 0))}
          />
        </Row>
      </Section>
    </Page>
  );
}
