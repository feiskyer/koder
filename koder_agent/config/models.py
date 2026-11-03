"""Pydantic models for Koder configuration."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationInfo, field_validator

PromptCacheMode = Literal["auto", "passthrough", "prefix_only"]
PromptCacheEndpointProtocol = Literal[
    "unknown",
    "anthropic_blocks",
    "openai_key_only",
    "openai_breakpoints",
    "implicit_prefix",
]


class PromptCacheConfig(BaseModel):
    """Prompt cache policy; decisions live in koder_agent.agentic.prompt_cache."""

    mode: PromptCacheMode = Field(
        default="auto",
        description=(
            "auto applies confirmed provider cache strategies and passes other endpoints "
            "through; passthrough adds no Koder cache fields (provider caching may still "
            "apply); prefix_only caches only the stable prefix and requires explicit cache "
            "support. Env: KODER_PROMPT_CACHE_MODE"
        ),
    )
    endpoint_protocol: PromptCacheEndpointProtocol = Field(
        default="unknown",
        description=(
            "User-declared cache protocol of the configured base_url (unknown, "
            "anthropic_blocks, openai_key_only, openai_breakpoints, implicit_prefix). "
            "Env: KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL"
        ),
    )

    @field_validator("mode", "endpoint_protocol", mode="before")
    @classmethod
    def _default_when_null(cls, value, info: ValidationInfo):
        """Treat an explicit null the same as an omitted setting."""
        return cls.model_fields[info.field_name].default if value is None else value


class ModelConfig(BaseModel):
    """Model configuration settings.

    The provider field accepts any LiteLLM-supported provider name.
    See https://docs.litellm.ai/docs/providers for the full list.

    Common providers: openai, anthropic, google, azure, vertex_ai,
    bedrock, cohere, replicate, ollama, huggingface, etc.
    """

    # Core settings
    name: str = Field(default="gpt-4.1", description="Model name")
    provider: str = Field(
        default="openai",
        description="Model provider (any LiteLLM-supported provider)",
    )
    api_key: Optional[str] = Field(default=None, description="API key for the provider")
    base_url: Optional[str] = Field(default=None, description="Custom base URL")
    context_window: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Authoritative context window override for custom/unknown main models. "
            "Env: KODER_CONTEXT_WINDOW"
        ),
    )

    # Small model for auxiliary calls (title generation, compaction, etc.)
    small_model: Optional[str] = Field(
        default=None,
        description="Small/cheap model for auxiliary LLM calls (title gen, compaction). Env: KODER_SMALL_MODEL",
    )
    small_model_context_window: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Authoritative context window override for the auxiliary small model. "
            "Env: KODER_SMALL_MODEL_CONTEXT_WINDOW"
        ),
    )

    # Azure-specific settings
    azure_api_version: Optional[str] = Field(
        default=None, description="Azure API version (e.g., 2025-04-01-preview)"
    )

    # Vertex AI-specific settings
    vertex_ai_location: Optional[str] = Field(
        default=None, description="Vertex AI region (e.g., us-central1)"
    )
    vertex_ai_credentials_path: Optional[str] = Field(
        default=None, description="Path to Vertex AI service account credentials JSON"
    )

    # Reasoning effort setting
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] = Field(
        default="medium",
        description=(
            "Reasoning effort for reasoning models "
            "(none, minimal, low, medium, high, xhigh, or max)"
        ),
    )

    prompt_cache: PromptCacheConfig = Field(
        default_factory=PromptCacheConfig,
        description="Prompt cache policy (mode, endpoint_protocol)",
    )

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _default_reasoning_effort(cls, value):
        """Treat an explicit null the same as an omitted effort setting."""
        return "medium" if value is None else value

    @field_validator("prompt_cache", mode="before")
    @classmethod
    def _default_prompt_cache(cls, value):
        """Treat an explicit null section the same as an omitted one."""
        return {} if value is None else value


class CLIConfig(BaseModel):
    """CLI default settings."""

    session: Optional[str] = Field(default=None, description="Default session name")
    stream: bool = Field(default=True, description="Enable streaming by default")


class MCPServerConfigYaml(BaseModel):
    """MCP server configuration for YAML storage."""

    name: str = Field(..., description="Unique name for the server")
    transport_type: str = Field(default="stdio", description="Transport type (stdio, sse, http)")
    execution: Optional[Dict[str, object]] = Field(
        default=None, description="MCP execution location and workspace launch"
    )
    command: Optional[str] = Field(default=None, description="Command for stdio servers")
    args: Optional[List[str]] = Field(default_factory=list, description="Arguments for command")
    env_vars: Optional[Dict[str, str]] = Field(
        default_factory=dict, description="Environment variables"
    )
    url: Optional[str] = Field(default=None, description="URL for SSE/HTTP servers")
    headers: Optional[Dict[str, str]] = Field(default_factory=dict, description="HTTP headers")
    oauth: Optional[Dict[str, object]] = Field(default=None, description="MCP OAuth configuration")
    cache_tools_list: bool = Field(default=False, description="Cache tools list")
    allowed_tools: Optional[List[str]] = Field(default=None, description="Allowed tools whitelist")
    blocked_tools: Optional[List[str]] = Field(default=None, description="Blocked tools blacklist")


class MCPLocalProjectConfigYaml(BaseModel):
    """Per-project private MCP servers stored in the user config."""

    project_root: str = Field(..., description="Absolute project root for local-scope MCP servers")
    servers: List[MCPServerConfigYaml] = Field(default_factory=list)


class SkillsConfig(BaseModel):
    """Skills configuration settings for progressive disclosure."""

    enabled: bool = Field(default=True, description="Enable skills feature")
    project_skills_dir: str = Field(
        default=".koder/skills", description="Project-level skills directory"
    )
    user_skills_dir: str = Field(
        default="~/.koder/skills", description="User-level skills directory"
    )


class VoiceConfig(BaseModel):
    """Voice dictation configuration."""

    enabled: bool = Field(default=False, description="Enable interactive voice dictation")
    provider: Optional[str] = Field(
        default=None,
        description="Voice provider override (openai, chatgpt, google, gemini)",
    )
    model: Optional[str] = Field(default=None, description="Voice transcription model override")
    api_key: Optional[str] = Field(default=None, description="Voice provider API key override")
    base_url: Optional[str] = Field(default=None, description="Voice provider base URL override")
    api_version: Optional[str] = Field(
        default=None, description="Voice provider API version override"
    )


class KoderConfig(BaseModel):
    """Root configuration model for Koder CLI."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    cli: CLIConfig = Field(default_factory=CLIConfig)
    mcp_servers: List[MCPServerConfigYaml] = Field(default_factory=list)
    mcp_local_projects: List[MCPLocalProjectConfigYaml] = Field(default_factory=list)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
