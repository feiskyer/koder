"""The environment variables that change what Koder does, and which the gateway has.

Every session started here inherits the environment of the process that runs
``koder web``, so a variable set in that shell applies to all of them and, where
noted, wins over ``config.yaml``. The catalogue is read-only: a variable is
changed in the shell, before the gateway starts. A value is returned only when
neither its name nor its form suggests a credential.
"""

from __future__ import annotations

import os
import re
from typing import Any

from aiohttp import web

from ..http import json_response

MAX_VALUE_CHARS = 400
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
_URL_USERINFO = re.compile(r"://[^/?#@\s]+@")

# Group id, then (name, meaning, config.yaml key the variable overrides or None).
CATALOGUE: tuple[tuple[str, tuple[tuple[str, str, str | None], ...]], ...] = (
    (
        "model",
        (
            (
                "KODER_MODEL",
                "Model for every session, optionally written as provider/model.",
                "model.name",
            ),
            (
                "KODER_SMALL_MODEL",
                "Cheaper model for titles, compaction and other auxiliary calls.",
                "model.small_model",
            ),
            ("KODER_SUBAGENT_MODEL", "Model for every sub-agent.", None),
            (
                "KODER_CONTEXT_WINDOW",
                "Context window of the main model, in tokens.",
                "model.context_window",
            ),
            (
                "KODER_SMALL_MODEL_CONTEXT_WINDOW",
                "Context window of the small model, in tokens.",
                "model.small_model_context_window",
            ),
            (
                "KODER_REASONING_EFFORT",
                "Reasoning effort reported as the effective one; /effort sets and clears it.",
                "model.reasoning_effort",
            ),
            (
                "KODER_REASONING_DISPLAY",
                "Reasoning shown in the transcript: off, summary or full.",
                "harness.reasoning_display",
            ),
            (
                "KODER_PROMPT_CACHE_MODE",
                "Prompt cache policy: auto, passthrough or prefix_only.",
                "model.prompt_cache.mode",
            ),
            (
                "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
                "Cache protocol declared for the configured base URL.",
                "model.prompt_cache.endpoint_protocol",
            ),
        ),
    ),
    (
        "auth",
        (
            (
                "KODER_API_KEY",
                "API key for whichever provider is in use; it wins over every other key.",
                "model.api_key",
            ),
            ("KODER_BASE_URL", "Endpoint for whichever provider is in use.", "model.base_url"),
            (
                "KODER_AUTH_TOKEN",
                "Token for `koder auth login <provider>` when no browser is available.",
                None,
            ),
            ("OPENAI_API_KEY", "OpenAI API key; also used by the custom provider.", None),
            ("OPENAI_BASE_URL", "OpenAI endpoint; also used by the custom provider.", None),
            ("OPENAI_API_BASE", "OpenAI endpoint read by voice dictation.", None),
            ("ANTHROPIC_API_KEY", "Anthropic API key.", None),
            ("ANTHROPIC_BASE_URL", "Anthropic endpoint.", None),
            ("GOOGLE_API_KEY", "Google API key.", None),
            ("GEMINI_API_KEY", "Gemini API key.", None),
            ("AZURE_API_KEY", "Azure OpenAI API key.", None),
            ("AZURE_API_BASE", "Azure OpenAI endpoint.", None),
            ("AZURE_API_VERSION", "Azure OpenAI API version.", "model.azure_api_version"),
            (
                "GOOGLE_APPLICATION_CREDENTIALS",
                "Path of the Vertex AI credentials file.",
                "model.vertex_ai_credentials_path",
            ),
            ("VERTEXAI_LOCATION", "Vertex AI region.", "model.vertex_ai_location"),
            ("AWS_ACCESS_KEY_ID", "Amazon Bedrock access key.", None),
            ("COHERE_API_KEY", "Cohere API key.", None),
            ("REPLICATE_API_TOKEN", "Replicate API token.", None),
            ("HUGGINGFACE_API_KEY", "Hugging Face API key.", None),
            ("TOGETHERAI_API_KEY", "Together AI API key.", None),
            ("OPENROUTER_API_KEY", "OpenRouter API key.", None),
            ("DEEPINFRA_API_KEY", "DeepInfra API key.", None),
            ("GROQ_API_KEY", "Groq API key.", None),
            ("MISTRAL_API_KEY", "Mistral API key.", None),
            ("PERPLEXITYAI_API_KEY", "Perplexity API key.", None),
            ("FIREWORKS_AI_API_KEY", "Fireworks AI API key.", None),
            ("CLOUDFLARE_API_KEY", "Cloudflare Workers AI API key.", None),
            ("OLLAMA_BASE_URL", "Ollama endpoint.", None),
            (
                "GITHUB_COPILOT_TOKEN_DIR",
                "Directory of the GitHub Copilot credential cache "
                "(default ~/.config/litellm/github_copilot).",
                None,
            ),
            (
                "GITHUB_COPILOT_ACCESS_TOKEN_FILE",
                "File in that directory that holds the GitHub access token.",
                None,
            ),
            (
                "GITHUB_COPILOT_API_KEY_FILE",
                "File in that directory that holds the Copilot API key.",
                None,
            ),
            (
                "GITHUB_COPILOT_API_KEY_URL",
                "Endpoint that exchanges the GitHub token for a Copilot API key.",
                None,
            ),
            ("GITHUB_COPILOT_CLIENT_ID", "OAuth client id for the GitHub device login.", None),
            ("GITHUB_COPILOT_DEVICE_CODE_URL", "GitHub device code endpoint.", None),
            ("GITHUB_COPILOT_ACCESS_TOKEN_URL", "GitHub access token endpoint.", None),
            ("MCP_CLIENT_SECRET", "Default OAuth client secret for MCP servers.", None),
            ("MCP_OAUTH_CALLBACK_PORT", "Default local port for the MCP OAuth callback.", None),
            ("E2B_API_KEY", "E2B sandbox API key.", None),
            ("CLOUDFLARE_SANDBOX_WORKER_URL", "Cloudflare sandbox worker address.", None),
            ("CLOUDFLARE_SANDBOX_API_KEY", "Cloudflare sandbox API key.", None),
            ("VERCEL_TOKEN", "Vercel sandbox token.", None),
            ("VERCEL_OIDC_TOKEN", "Vercel sandbox OIDC token.", None),
            ("VERCEL_PROJECT_ID", "Vercel project for sandboxes.", None),
            ("VERCEL_TEAM_ID", "Vercel team for sandboxes.", None),
            ("BL_API_KEY", "Blaxel sandbox API key.", None),
            ("BL_WORKSPACE", "Blaxel workspace for sandboxes.", None),
            ("DAYTONA_API_KEY", "Daytona sandbox API key.", None),
            ("DAYTONA_API_URL", "Daytona endpoint.", None),
        ),
    ),
    (
        "behaviour",
        (
            (
                "KODER_PERMISSION_MODE",
                "Permission mode a session starts in.",
                "harness.permission_mode",
            ),
            (
                "KODER_ENFORCE_TOOL_APPROVAL",
                "When nobody can be asked: 1 denies and 0 allows a tool call that needs approval.",
                None,
            ),
            (
                "KODER_SIMPLE",
                "1 runs bare sessions: no skills or agents listed, no AGENTS.md loaded.",
                None,
            ),
            ("KODER_BRIEF", "1 or true forces brief answers.", "harness.brief_mode_enabled"),
            ("KODER_MAX_TURNS", "Turn limit of one run (default 5000).", None),
            (
                "KODER_TURN_TIMEOUT",
                "Seconds one run may take; 0 removes the limit (default 600).",
                None,
            ),
            (
                "KODER_MAX_SESSION_COST",
                "Stops a session once its cost passes this many US dollars; 0 is off.",
                None,
            ),
            (
                "KODER_GOAL_MAX_CONTINUATIONS",
                "Times /goal may continue on its own (default 25).",
                None,
            ),
            (
                "KODER_GOAL_MAX_CONTINUATION_TOKENS",
                "Token budget for /goal continuations (default 400000).",
                None,
            ),
            (
                "KODER_COMPACT_KEEP_RECENT",
                "Recent messages kept when a conversation is compacted (default 6).",
                None,
            ),
            (
                "KODER_MICRO_COMPACT",
                "0, false, no or off stops the shortening of stored tool output.",
                None,
            ),
            (
                "KODER_MICRO_COMPACT_MAX_CHARS",
                "Characters of one tool output kept in history (default 20000).",
                None,
            ),
            (
                "KODER_MAX_TOOL_OUTPUT_CHARS",
                "Characters one tool call may return (default 30000).",
                None,
            ),
            (
                "KODER_BG_SHELL_MAX_LINES",
                "Lines kept for each background shell (default 10000).",
                None,
            ),
            ("KODER_ENABLE_TOOL_SEARCH", "false leaves the tool search index empty.", None),
            ("ENABLE_TOOL_SEARCH", "Read when KODER_ENABLE_TOOL_SEARCH is not set.", None),
            (
                "KODER_ENABLE_PROMPT_SUGGESTION",
                "A false value turns off the suggested next prompt.",
                None,
            ),
            (
                "KODER_DISABLE_BACKGROUND_TASKS",
                "1, true or yes forbids background agents.",
                None,
            ),
            (
                "KODER_FILE_CHECKPOINTS",
                "A false value turns off the file snapshots /rewind restores.",
                None,
            ),
            (
                "KODER_SKILL_INLINE_COMMANDS",
                "A false value stops skills from running their inline commands.",
                None,
            ),
            (
                "KODER_SKILL_INLINE_TRUST_ALL",
                "A true value lets skills from any source run inline commands, "
                "not only bundled ones.",
                None,
            ),
            (
                "KODER_TEAMMATE_MODE",
                "How teammates are shown: auto, tmux or in-process.",
                "harness.teammate_mode",
            ),
            (
                "KODER_TASK_DELEGATE_MAX_BATCH_SIZE",
                "Tasks one delegation may hold, 1 to 32.",
                "harness.task_delegate_max_batch_size",
            ),
            (
                "KODER_TASK_DELEGATE_MAX_CONCURRENCY",
                "Delegated tasks that run at once, 1 to 32.",
                "harness.task_delegate_max_concurrency",
            ),
            (
                "KODER_TOKEN_WARN_LIMIT",
                "Token count at which the terminal status line warns (default 200000).",
                None,
            ),
            ("KODER_NO_UPDATE_CHECK", "Any value skips the check for a newer release.", None),
            ("CI", "Any value skips the check for a newer release.", None),
            (
                "KODER_CHANNEL_MAX_PENDING_MESSAGES",
                "Messages a channel inbox holds (default 4096).",
                None,
            ),
            (
                "KODER_CHANNEL_MAX_PENDING_BYTES",
                "Bytes a channel inbox holds (default 64 MiB).",
                None,
            ),
            (
                "KODER_CHANNEL_MAX_MESSAGE_BYTES",
                "Largest channel message, in bytes (default 1 MiB).",
                None,
            ),
            ("MCP_TIMEOUT", "Milliseconds an MCP call may take (default 300000).", None),
            (
                "MAX_MCP_OUTPUT_TOKENS",
                "Tokens one MCP tool call may return (default 25000).",
                None,
            ),
            (
                "SLASH_COMMAND_TOOL_CHAR_BUDGET",
                "Token budget for the skill list in the prompt (default 1% of the context window).",
                None,
            ),
            (
                "KODER_SANDBOX_DOCKER_IMAGE",
                "Image for the Docker sandbox (default python:3.13-slim).",
                None,
            ),
            (
                "KODER_SANDBOX_APPLE_CONTAINER_IMAGE",
                "Image for the Apple container sandbox (default python:3.13-slim).",
                None,
            ),
            ("KODER_SANDBOX_E2B_TYPE", "E2B sandbox type.", None),
            (
                "KODER_SANDBOX_MODAL_APP_NAME",
                "Modal app that hosts sandboxes (default koder-sandbox).",
                None,
            ),
            (
                "KODER_SANDBOX_VERCEL_PROJECT_ID",
                "Vercel project for sandboxes; read before VERCEL_PROJECT_ID.",
                None,
            ),
            (
                "KODER_SANDBOX_VERCEL_TEAM_ID",
                "Vercel team for sandboxes; read before VERCEL_TEAM_ID.",
                None,
            ),
            ("EDITOR", "Editor opened by `koder config edit`.", None),
            (
                "KODER_UI_THEME",
                "Terminal palette: light, dark, ansi or none. It wins over the saved theme.",
                None,
            ),
            ("NO_COLOR", "Any value removes colour from the terminal interface.", None),
            ("TERM", "Terminal type; dumb selects plain output.", None),
            ("COLORTERM", "Tells the terminal interface that true colour is available.", None),
            (
                "COLORFGBG",
                "Terminal colours, read to choose a light or dark palette.",
                None,
            ),
            (
                "ITERM_PROFILE",
                "iTerm profile name, read to choose a light or dark palette.",
                None,
            ),
        ),
    ),
    (
        "paths",
        (
            (
                "KODER_CHECKPOINT_DIR",
                "Directory for /rewind file snapshots (default ~/.koder/checkpoints).",
                None,
            ),
            (
                "KODER_ADDITIONAL_DIRS",
                "Extra working directories, separated like PATH; /add-dir sets it.",
                None,
            ),
            (
                "KODER_TASK_LIST_ID",
                "Task list directory under ~/.koder/tasks (default default).",
                None,
            ),
        ),
    ),
    (
        "web",
        (
            (
                "KODER_WEB_TOKEN",
                "Fixed sign-in token for `koder web` instead of a new one at each start.",
                None,
            ),
            ("KODER_WEB_NO_OPEN", "Any value keeps `koder web` from opening a browser.", None),
            (
                "SSH_CONNECTION",
                "Set inside an SSH session; `koder web` then does not open a browser.",
                None,
            ),
        ),
    ),
    (
        "debugging",
        (
            ("KODER_UI_DEBUG", "A true value shows internal details in the terminal.", None),
            (
                "KODER_TUI_RESIZE_REFLOW",
                "Overrides whether the terminal is taken to rewrap lines when resized.",
                None,
            ),
            (
                "KODER_TUI_PROBE_PATH",
                "Absolute path where the terminal interface records its first frame.",
                None,
            ),
            ("KODER_TUI_RUN_ID", "Run id written into that record.", None),
            ("KODER_BUILD_TIME", "Build time reported in runtime version metadata.", None),
        ),
    ),
)


def is_secret_name(name: str) -> bool:
    """Whether a variable of this name may hold a credential."""
    upper = name.upper()
    return any(marker in upper for marker in _SECRET_MARKERS)


def _carries_credentials(value: str) -> bool:
    """Whether a value embeds a credential: ``scheme://user:pass@host`` or a secret query field."""
    if _URL_USERINFO.search(value):
        return True
    query = value.partition("?")[2]
    return bool(query) and is_secret_name(query)


def _variable(name: str, meaning: str, shadows: str | None) -> dict[str, Any]:
    value = os.environ.get(name)
    secret = is_secret_name(name) or (value is not None and _carries_credentials(value))
    shown = None
    if value is not None and not secret:
        shown = value if len(value) <= MAX_VALUE_CHARS else value[:MAX_VALUE_CHARS] + "…"
    return {
        "name": name,
        "meaning": meaning,
        "shadows": shadows,
        "set": value is not None,
        "secret": secret,
        "value": shown,
    }


def _describe() -> dict[str, Any]:
    return {
        "groups": [
            {"id": group, "variables": [_variable(*entry) for entry in entries]}
            for group, entries in CATALOGUE
        ]
    }


async def get_environment(_request: web.Request) -> web.Response:
    return json_response(_describe())


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/environment", get_environment)
