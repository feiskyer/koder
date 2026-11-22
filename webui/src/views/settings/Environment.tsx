// The environment variables Koder reads, and which of them the gateway has.
// Read-only: a variable is set in the shell that starts `koder web`.

import { useState } from "react";
import { http } from "../../core/http";
import { defineMessages, useLang } from "../../i18n";
import { Badge, Button, Empty, Page, Row, Section, Segmented, useResource } from "../../ui/form";
import { inlineCode } from "../../ui/Inline";

const m = defineMessages(
  {
    title: "Environment",
    lead: "Variables Koder reads from the shell that started `koder web`. Every session started here inherits them, and some win over config.yaml. To change one, set it in that shell and start `koder web` again.",
    loading: "Reading the environment…",
    retry: "Try again",
    all: "All",
    onlySet: "Set ({count})",
    filter: "Variables shown",
    set: "set",
    notSet: "not set",
    overriding: "overrides config",
    overrides: "Overrides `{key}` in config.yaml.",
    hidden: "value hidden",
    empty: "empty value",
    count: "{set} of {total} set",
    noneSet: "None of these variables is set in the gateway's environment.",
    model: "Models",
    auth: "Accounts and providers",
    behaviour: "Behaviour",
    paths: "Paths",
    web: "Web client",
    debugging: "Debugging",
  },
  {
    title: "环境变量",
    lead: "Koder 从启动 `koder web` 的 shell 中读取的变量。在这里启动的每个会话都会继承它们，其中一些优先于 config.yaml。要更改某个变量，请在该 shell 中设置后重新启动 `koder web`。",
    loading: "正在读取环境变量…",
    retry: "重试",
    all: "全部",
    onlySet: "已设置（{count}）",
    filter: "显示的变量",
    set: "已设置",
    notSet: "未设置",
    overriding: "覆盖配置",
    overrides: "覆盖 config.yaml 中的 `{key}`。",
    hidden: "值已隐藏",
    empty: "空值",
    count: "已设置 {set} / {total}",
    noneSet: "网关的环境中没有设置这些变量。",
    model: "模型",
    auth: "账号与供应商",
    behaviour: "行为",
    paths: "路径",
    web: "网页客户端",
    debugging: "调试",
  },
);

// The server describes each variable in English; these are the same lines in Chinese.
const ZH: Record<string, string> = {
  KODER_MODEL: "所有会话使用的模型，可写成 provider/model。",
  KODER_SMALL_MODEL: "用于标题、压缩等辅助调用的较便宜模型。",
  KODER_SUBAGENT_MODEL: "所有子代理使用的模型。",
  KODER_CONTEXT_WINDOW: "主模型的上下文窗口，以 token 计。",
  KODER_SMALL_MODEL_CONTEXT_WINDOW: "小模型的上下文窗口，以 token 计。",
  KODER_REASONING_EFFORT: "显示为当前生效的推理强度；由 /effort 设置和清除。",
  KODER_REASONING_DISPLAY: "转录中显示的推理内容：off、summary 或 full。",
  KODER_PROMPT_CACHE_MODE: "提示缓存策略：auto、passthrough 或 prefix_only。",
  KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL: "为所配置的接口地址声明的缓存协议。",
  KODER_API_KEY: "当前所用供应商的 API 密钥，优先于其他所有密钥。",
  KODER_BASE_URL: "当前所用供应商的接口地址。",
  KODER_AUTH_TOKEN: "无法打开浏览器时，供 `koder auth login <provider>` 使用的令牌。",
  OPENAI_API_KEY: "OpenAI API 密钥，custom 供应商也使用它。",
  OPENAI_BASE_URL: "OpenAI 接口地址，custom 供应商也使用它。",
  OPENAI_API_BASE: "语音听写读取的 OpenAI 接口地址。",
  ANTHROPIC_API_KEY: "Anthropic API 密钥。",
  ANTHROPIC_BASE_URL: "Anthropic 接口地址。",
  GOOGLE_API_KEY: "Google API 密钥。",
  GEMINI_API_KEY: "Gemini API 密钥。",
  AZURE_API_KEY: "Azure OpenAI API 密钥。",
  AZURE_API_BASE: "Azure OpenAI 接口地址。",
  AZURE_API_VERSION: "Azure OpenAI API 版本。",
  GOOGLE_APPLICATION_CREDENTIALS: "Vertex AI 凭据文件的路径。",
  VERTEXAI_LOCATION: "Vertex AI 区域。",
  AWS_ACCESS_KEY_ID: "Amazon Bedrock 访问密钥。",
  COHERE_API_KEY: "Cohere API 密钥。",
  REPLICATE_API_TOKEN: "Replicate API 令牌。",
  HUGGINGFACE_API_KEY: "Hugging Face API 密钥。",
  TOGETHERAI_API_KEY: "Together AI API 密钥。",
  OPENROUTER_API_KEY: "OpenRouter API 密钥。",
  DEEPINFRA_API_KEY: "DeepInfra API 密钥。",
  GROQ_API_KEY: "Groq API 密钥。",
  MISTRAL_API_KEY: "Mistral API 密钥。",
  PERPLEXITYAI_API_KEY: "Perplexity API 密钥。",
  FIREWORKS_AI_API_KEY: "Fireworks AI API 密钥。",
  CLOUDFLARE_API_KEY: "Cloudflare Workers AI API 密钥。",
  OLLAMA_BASE_URL: "Ollama 接口地址。",
  GITHUB_COPILOT_TOKEN_DIR: "GitHub Copilot 凭据缓存目录（默认 ~/.config/litellm/github_copilot）。",
  GITHUB_COPILOT_ACCESS_TOKEN_FILE: "该目录中保存 GitHub 访问令牌的文件。",
  GITHUB_COPILOT_API_KEY_FILE: "该目录中保存 Copilot API 密钥的文件。",
  GITHUB_COPILOT_API_KEY_URL: "用 GitHub 令牌换取 Copilot API 密钥的接口。",
  GITHUB_COPILOT_CLIENT_ID: "GitHub 设备登录使用的 OAuth 客户端 ID。",
  GITHUB_COPILOT_DEVICE_CODE_URL: "GitHub 设备码接口。",
  GITHUB_COPILOT_ACCESS_TOKEN_URL: "GitHub 访问令牌接口。",
  MCP_CLIENT_SECRET: "MCP 服务器默认使用的 OAuth 客户端密钥。",
  MCP_OAUTH_CALLBACK_PORT: "MCP OAuth 回调默认使用的本地端口。",
  E2B_API_KEY: "E2B 沙箱 API 密钥。",
  CLOUDFLARE_SANDBOX_WORKER_URL: "Cloudflare 沙箱 Worker 地址。",
  CLOUDFLARE_SANDBOX_API_KEY: "Cloudflare 沙箱 API 密钥。",
  VERCEL_TOKEN: "Vercel 沙箱令牌。",
  VERCEL_OIDC_TOKEN: "Vercel 沙箱 OIDC 令牌。",
  VERCEL_PROJECT_ID: "沙箱使用的 Vercel 项目。",
  VERCEL_TEAM_ID: "沙箱使用的 Vercel 团队。",
  BL_API_KEY: "Blaxel 沙箱 API 密钥。",
  BL_WORKSPACE: "沙箱使用的 Blaxel 工作区。",
  DAYTONA_API_KEY: "Daytona 沙箱 API 密钥。",
  DAYTONA_API_URL: "Daytona 接口地址。",
  KODER_PERMISSION_MODE: "会话启动时的权限模式。",
  KODER_ENFORCE_TOOL_APPROVAL: "无人可询问时：1 拒绝、0 放行需要批准的工具调用。",
  KODER_SIMPLE: "1 表示以精简模式运行会话：不列出技能和代理，不加载 AGENTS.md。",
  KODER_BRIEF: "1 或 true 强制简短回答。",
  KODER_MAX_TURNS: "单次运行的轮数上限（默认 5000）。",
  KODER_TURN_TIMEOUT: "单次运行允许的秒数；0 表示不限（默认 600）。",
  KODER_MAX_SESSION_COST: "会话花费超过该美元数额后停止；0 表示关闭。",
  KODER_GOAL_MAX_CONTINUATIONS: "/goal 可自行继续的次数（默认 25）。",
  KODER_GOAL_MAX_CONTINUATION_TOKENS: "/goal 自动继续的 token 预算（默认 400000）。",
  KODER_COMPACT_KEEP_RECENT: "压缩对话时保留的最近消息数（默认 6）。",
  KODER_MICRO_COMPACT: "设为 0、false、no 或 off 时，不再缩短已保存的工具输出。",
  KODER_MICRO_COMPACT_MAX_CHARS: "历史中每条工具输出保留的字符数（默认 20000）。",
  KODER_MAX_TOOL_OUTPUT_CHARS: "单次工具调用可返回的字符数（默认 30000）。",
  KODER_BG_SHELL_MAX_LINES: "每个后台 shell 保留的行数（默认 10000）。",
  KODER_ENABLE_TOOL_SEARCH: "设为 false 时工具搜索索引为空。",
  ENABLE_TOOL_SEARCH: "未设置 KODER_ENABLE_TOOL_SEARCH 时读取。",
  KODER_ENABLE_PROMPT_SUGGESTION: "设为假值时关闭下一条提示建议。",
  KODER_DISABLE_BACKGROUND_TASKS: "1、true 或 yes 禁止后台代理。",
  KODER_FILE_CHECKPOINTS: "设为假值时关闭供 /rewind 恢复的文件快照。",
  KODER_SKILL_INLINE_COMMANDS: "设为假值时，技能不再运行其内联命令。",
  KODER_SKILL_INLINE_TRUST_ALL: "设为真值时，任何来源的技能都可运行内联命令，而不仅限内置技能。",
  KODER_TEAMMATE_MODE: "队友的显示方式：auto、tmux 或 in-process。",
  KODER_TASK_DELEGATE_MAX_BATCH_SIZE: "一次委派可包含的任务数，1 到 32。",
  KODER_TASK_DELEGATE_MAX_CONCURRENCY: "同时运行的委派任务数，1 到 32。",
  KODER_TOKEN_WARN_LIMIT: "终端状态栏发出警告的 token 数（默认 200000）。",
  KODER_NO_UPDATE_CHECK: "设为任意值即跳过新版本检查。",
  CI: "设为任意值即跳过新版本检查。",
  KODER_CHANNEL_MAX_PENDING_MESSAGES: "频道收件箱可容纳的消息数（默认 4096）。",
  KODER_CHANNEL_MAX_PENDING_BYTES: "频道收件箱可容纳的字节数（默认 64 MiB）。",
  KODER_CHANNEL_MAX_MESSAGE_BYTES: "单条频道消息的最大字节数（默认 1 MiB）。",
  MCP_TIMEOUT: "一次 MCP 调用允许的毫秒数（默认 300000）。",
  MAX_MCP_OUTPUT_TOKENS: "单次 MCP 工具调用可返回的 token 数（默认 25000）。",
  SLASH_COMMAND_TOOL_CHAR_BUDGET: "提示中技能列表的 token 预算（默认为上下文窗口的 1%）。",
  KODER_SANDBOX_DOCKER_IMAGE: "Docker 沙箱使用的镜像（默认 python:3.13-slim）。",
  KODER_SANDBOX_APPLE_CONTAINER_IMAGE: "Apple 容器沙箱使用的镜像（默认 python:3.13-slim）。",
  KODER_SANDBOX_E2B_TYPE: "E2B 沙箱类型。",
  KODER_SANDBOX_MODAL_APP_NAME: "承载沙箱的 Modal 应用（默认 koder-sandbox）。",
  KODER_SANDBOX_VERCEL_PROJECT_ID: "沙箱使用的 Vercel 项目，优先于 VERCEL_PROJECT_ID。",
  KODER_SANDBOX_VERCEL_TEAM_ID: "沙箱使用的 Vercel 团队，优先于 VERCEL_TEAM_ID。",
  EDITOR: "`koder config edit` 打开的编辑器。",
  KODER_UI_THEME: "终端配色：light、dark、ansi 或 none，优先于已保存的主题。",
  NO_COLOR: "设为任意值即去掉终端界面的颜色。",
  TERM: "终端类型；为 dumb 时使用纯文本输出。",
  COLORTERM: "告知终端界面可以使用真彩色。",
  COLORFGBG: "终端颜色，用于选择浅色或深色配色。",
  ITERM_PROFILE: "iTerm 配置名称，用于选择浅色或深色配色。",
  KODER_CHECKPOINT_DIR: "/rewind 文件快照的目录（默认 ~/.koder/checkpoints）。",
  KODER_ADDITIONAL_DIRS: "额外的工作目录，分隔方式与 PATH 相同；由 /add-dir 设置。",
  KODER_TASK_LIST_ID: "~/.koder/tasks 下的任务列表目录（默认 default）。",
  KODER_WEB_TOKEN: "`koder web` 的固定登录令牌，不再每次启动时重新生成。",
  KODER_WEB_NO_OPEN: "设为任意值即不让 `koder web` 打开浏览器。",
  SSH_CONNECTION: "处于 SSH 会话中时存在；此时 `koder web` 不打开浏览器。",
  KODER_UI_DEBUG: "设为真值时在终端显示内部细节。",
  KODER_TUI_RESIZE_REFLOW: "覆盖“终端在调整大小时是否重新折行”的判断。",
  KODER_TUI_PROBE_PATH: "终端界面记录首帧的绝对路径。",
  KODER_TUI_RUN_ID: "写入该记录的运行 ID。",
  KODER_BUILD_TIME: "/version 显示的构建时间。",
};

const GROUP_IDS = ["model", "auth", "behaviour", "paths", "web", "debugging"] as const;
type GroupId = (typeof GROUP_IDS)[number];

interface Variable {
  name: string;
  meaning: string;
  /** The config.yaml key this variable wins over, when it has one. */
  shadows: string | null;
  set: boolean;
  /** The value is withheld because the name or the value looks like a credential. */
  secret: boolean;
  value: string | null;
}

interface EnvironmentData {
  groups: { id: string; variables: Variable[] }[];
}

const groupTitle = (id: string) => ((GROUP_IDS as readonly string[]).includes(id) ? m(id as GroupId) : id);

function VariableItem({ variable, chinese }: { variable: Variable; chinese: boolean }) {
  const meaning = (chinese && ZH[variable.name]) || variable.meaning;
  return (
    <div className="item">
      <div className="item-main">
        <div className="item-title" data-mono>
          <span title={variable.name}>{variable.name}</span>
        </div>
        <div className="item-detail" title={meaning.replace(/`/g, "")}>
          {inlineCode(meaning)}
        </div>
        {variable.shadows && (
          <div className="item-detail">{inlineCode(m("overrides", { key: variable.shadows }))}</div>
        )}
        {variable.set && (
          <div className="item-meta" title={variable.value ?? undefined}>
            {variable.secret ? m("hidden") : variable.value === "" ? m("empty") : variable.value}
          </div>
        )}
      </div>
      <div className="item-actions">
        {variable.set && variable.shadows && <Badge tone="live">{m("overriding")}</Badge>}
        <Badge tone={variable.set ? "plain" : "off"}>{variable.set ? m("set") : m("notSet")}</Badge>
      </div>
    </div>
  );
}

export function Environment() {
  const chinese = useLang() === "zh";
  const resource = useResource(() => http.get<EnvironmentData>("/api/environment"), "environment");
  const [shown, setShown] = useState<"all" | "set">("all");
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

  const groups = resource.data.groups;
  const setCount = groups.reduce((sum, group) => sum + group.variables.filter((item) => item.set).length, 0);
  const visible = groups
    .map((group) => ({ ...group, rows: group.variables.filter((item) => shown === "all" || item.set) }))
    .filter((group) => group.rows.length > 0);

  return (
    <Page title={m("title")} lead={lead}>
      <Section>
        <Row label={m("filter")}>
          <Segmented
            value={shown}
            label={m("filter")}
            options={[
              { value: "all", label: m("all") },
              { value: "set", label: m("onlySet", { count: setCount }) },
            ]}
            onChange={setShown}
          />
        </Row>
        {visible.length === 0 && <Empty>{m("noneSet")}</Empty>}
      </Section>
      {visible.map((group) => (
        <Section
          key={group.id}
          title={groupTitle(group.id)}
          note={m("count", {
            set: group.variables.filter((item) => item.set).length,
            total: group.variables.length,
          })}
        >
          <div className="items">
            {group.rows.map((variable) => (
              <VariableItem key={variable.name} variable={variable} chinese={chinese} />
            ))}
          </div>
        </Section>
      ))}
    </Page>
  );
}
