// What each `config.yaml` key is called and what it does, in both languages.
// A key missing here still gets a row: its name and the schema's description.

export interface KeyMeta {
  en: [label: string, hint?: string];
  zh: [label: string, hint?: string];
  /** When a change reaches work already in progress. */
  effect?: "new" | "terminal";
  /** Known values offered for a free-text key. */
  suggest?: string[];
  /** Labels for enum values. */
  options?: Record<string, { en: string; zh: string }>;
  mono?: boolean;
  placeholder?: string;
  /** Bookkeeping the application writes for itself. */
  hidden?: boolean;
}

const EFFORT = {
  none: { en: "None", zh: "关闭" },
  minimal: { en: "Minimal", zh: "极低" },
  low: { en: "Low", zh: "低" },
  medium: { en: "Medium", zh: "中" },
  high: { en: "High", zh: "高" },
  xhigh: { en: "Extra high", zh: "很高" },
  max: { en: "Max", zh: "最高" },
};

export const PROVIDERS = [
  "openai",
  "anthropic",
  "google",
  "gemini",
  "azure",
  "vertex_ai",
  "bedrock",
  "openrouter",
  "deepseek",
  "groq",
  "mistral",
  "xai",
  "ollama",
  "github_copilot",
  "chatgpt",
  "claude",
  "antigravity",
  "custom",
];

export const CONFIG_META: Record<string, KeyMeta> = {
  "model.name": {
    en: ["Model", "The model new sessions talk to."],
    zh: ["模型", "新会话使用的模型。"],
    effect: "new",
    mono: true,
    placeholder: "gpt-4.1",
  },
  "model.provider": {
    en: ["Provider", "Any provider LiteLLM supports, or a signed-in account such as chatgpt or claude."],
    zh: ["供应商", "LiteLLM 支持的任意供应商，或已登录的账号（如 chatgpt、claude）。"],
    effect: "new",
    suggest: PROVIDERS,
    mono: true,
  },
  "model.api_key": {
    en: ["API key", "Used only for the provider above. Stored in config.yaml as plain text."],
    zh: ["API 密钥", "只用于上面的供应商。以明文保存在 config.yaml 中。"],
    effect: "new",
  },
  "model.base_url": {
    en: ["Base URL", "Set it for a gateway or a self-hosted endpoint; leave empty for the provider's own."],
    zh: ["接口地址", "使用网关或自建服务时填写；留空则用供应商默认地址。"],
    effect: "new",
    mono: true,
    placeholder: "https://…/v1",
  },
  "model.reasoning_effort": {
    en: ["Reasoning effort", "How long a reasoning model thinks before it answers."],
    zh: ["推理强度", "推理模型在回答前思考的深度。"],
    effect: "new",
    options: EFFORT,
  },
  "model.context_window": {
    en: ["Context window", "Tokens the model accepts. Set it only for models Koder does not know."],
    zh: ["上下文窗口", "模型可接收的 token 数。只有 Koder 不认识的模型才需要填写。"],
    effect: "new",
    placeholder: "auto",
  },
  "model.small_model": {
    en: ["Small model", "A cheaper model for titles, summaries and other side calls."],
    zh: ["辅助模型", "用于生成标题、压缩摘要等辅助调用的便宜模型。"],
    mono: true,
    placeholder: "same as model",
  },
  "model.small_model_context_window": {
    en: ["Small model context window", "Tokens the small model accepts."],
    zh: ["辅助模型上下文窗口", "辅助模型可接收的 token 数。"],
    placeholder: "auto",
  },
  "model.azure_api_version": {
    en: ["Azure API version", "For Azure OpenAI deployments."],
    zh: ["Azure API 版本", "用于 Azure OpenAI 部署。"],
    effect: "new",
    mono: true,
    placeholder: "2025-04-01-preview",
  },
  "model.vertex_ai_location": {
    en: ["Vertex AI region"],
    zh: ["Vertex AI 区域"],
    effect: "new",
    mono: true,
    placeholder: "us-central1",
  },
  "model.vertex_ai_credentials_path": {
    en: ["Vertex AI credentials file", "Path to a service account JSON file."],
    zh: ["Vertex AI 凭据文件", "服务账号 JSON 文件的路径。"],
    effect: "new",
    mono: true,
  },
  "model.prompt_cache.mode": {
    en: ["Prompt cache", "Auto uses the strategy confirmed for the provider and leaves other endpoints alone."],
    zh: ["提示缓存", "自动模式对已确认的供应商启用缓存策略，其他接口不做改动。"],
    options: {
      auto: { en: "Auto", zh: "自动" },
      passthrough: { en: "Pass through", zh: "不干预" },
      prefix_only: { en: "Stable prefix only", zh: "仅稳定前缀" },
    },
  },
  "model.prompt_cache.endpoint_protocol": {
    en: ["Cache protocol of the base URL", "Declare it when a custom endpoint speaks a known caching protocol."],
    zh: ["接口地址的缓存协议", "自定义接口支持某种已知缓存协议时在此声明。"],
    options: {
      unknown: { en: "Unknown", zh: "未知" },
      anthropic_blocks: { en: "Anthropic blocks", zh: "Anthropic 块" },
      openai_key_only: { en: "OpenAI key", zh: "OpenAI 缓存键" },
      openai_breakpoints: { en: "OpenAI breakpoints", zh: "OpenAI 断点" },
      implicit_prefix: { en: "Implicit prefix", zh: "隐式前缀" },
    },
  },
  "harness.advisor_model": {
    en: ["Advisor model", "The second opinion /advisor consults."],
    zh: ["顾问模型", "/advisor 征求第二意见时使用的模型。"],
    mono: true,
    placeholder: "provider default",
  },
  "cli.session": {
    en: ["Default session name", "The session the terminal opens when none is named."],
    zh: ["默认会话名", "终端未指定会话时打开的会话。"],
    effect: "terminal",
    mono: true,
  },
  "cli.stream": {
    en: ["Stream replies", "Show the answer as it is written."],
    zh: ["流式输出", "边生成边显示回答。"],
    effect: "new",
  },
  "harness.permission_mode": {
    en: ["Permission mode", "What a new session may do without asking."],
    zh: ["权限模式", "新会话无需询问即可执行的范围。"],
    effect: "new",
    options: {
      default: { en: "Ask before changes", zh: "修改前询问" },
      acceptEdits: { en: "Accept edits", zh: "自动接受编辑" },
      plan: { en: "Plan only", zh: "仅计划" },
      strict: { en: "Strict", zh: "严格" },
      dontAsk: { en: "Don't ask", zh: "不询问" },
      bypass: { en: "Bypass", zh: "跳过检查" },
    },
  },
  "harness.reasoning_display": {
    en: ["Show reasoning", "Whether the model's reasoning appears in the transcript."],
    zh: ["显示推理过程", "转录中是否显示模型的推理。"],
    options: {
      off: { en: "Off", zh: "关闭" },
      summary: { en: "Summary", zh: "摘要" },
      full: { en: "Full", zh: "完整" },
    },
  },
  "harness.brief_mode_enabled": {
    en: ["Brief answers", "Ask the model to keep its answers short."],
    zh: ["简短回答", "要求模型尽量简短作答。"],
    effect: "new",
  },
  "harness.teammate_mode": {
    en: ["Teammate display", "Where teammates of an agent team run in the terminal."],
    zh: ["队友显示方式", "终端中代理团队的队友在哪里运行。"],
    effect: "terminal",
    options: {
      auto: { en: "Auto", zh: "自动" },
      tmux: { en: "tmux panes", zh: "tmux 面板" },
      "in-process": { en: "In process", zh: "进程内" },
    },
  },
  "harness.auto_dream_write_mode": {
    en: ["Memory consolidation", "What happens to memories Koder distils when a session ends."],
    zh: ["记忆整理", "会话结束时 Koder 提炼出的记忆如何处理。"],
    options: {
      off: { en: "Off", zh: "关闭" },
      review: { en: "Ask me first", zh: "先让我审阅" },
      automatic: { en: "Write automatically", zh: "自动写入" },
    },
  },
  "harness.task_delegate_max_batch_size": {
    en: ["Tasks per delegation", "The most tasks one delegation may hand out (1–32)."],
    zh: ["单次委派任务数", "一次委派最多分发的任务数（1–32）。"],
  },
  "harness.task_delegate_max_concurrency": {
    en: ["Delegated tasks at once", "How many delegated tasks run together; at most the number above."],
    zh: ["并行委派任务数", "同时运行的委派任务数，不超过上一项。"],
  },
  "harness.last_release_notes_seen": { en: ["Release notes seen"], zh: ["已读更新说明"], hidden: true },
  "skills.enabled": {
    en: ["Skills", "Offer skills to the model and as slash commands."],
    zh: ["技能", "向模型提供技能，并可作为斜杠命令调用。"],
    effect: "new",
  },
  "skills.project_skills_dir": {
    en: ["Project skills folder", "Relative to the project."],
    zh: ["项目技能目录", "相对于项目目录。"],
    mono: true,
  },
  "skills.user_skills_dir": {
    en: ["Personal skills folder"],
    zh: ["个人技能目录"],
    mono: true,
  },
  "voice.enabled": {
    en: ["Dictation", "Speak a message instead of typing it."],
    zh: ["语音听写", "用说话代替打字输入消息。"],
  },
  "voice.provider": {
    en: ["Transcription provider", "Empty follows the model's provider."],
    zh: ["转写供应商", "留空则沿用模型的供应商。"],
    suggest: ["openai", "chatgpt", "google", "gemini", "azure"],
    mono: true,
    placeholder: "same as model",
  },
  "voice.model": {
    en: ["Transcription model"],
    zh: ["转写模型"],
    mono: true,
    placeholder: "gpt-4o-mini-transcribe",
  },
  "voice.api_key": {
    en: ["Transcription API key", "Empty uses the model's key."],
    zh: ["转写 API 密钥", "留空则使用模型的密钥。"],
  },
  "voice.base_url": {
    en: ["Transcription base URL"],
    zh: ["转写接口地址"],
    mono: true,
    placeholder: "https://…/v1",
  },
  "voice.api_version": {
    en: ["Transcription API version", "For Azure."],
    zh: ["转写 API 版本", "用于 Azure。"],
    mono: true,
  },
};
