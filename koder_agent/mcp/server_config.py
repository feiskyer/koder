"""Configuration models for MCP servers."""

import json
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .file_adapters import validate_adapter_id


class MCPServerType(str, Enum):
    """Types of MCP servers supported."""

    STDIO = "stdio"
    SSE = "sse"
    HTTP = "http"


class MCPServerScope(str, Enum):
    """Configuration scopes for MCP servers."""

    LOCAL = "local"
    PROJECT = "project"
    USER = "user"


class MCPWorkspaceLaunch(BaseModel):
    """Target-environment launch declaration; no host environment interpolation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    command: str = Field(min_length=1, max_length=4096)
    args: List[str] = Field(default_factory=list, max_length=256)
    cwd: str | None = Field(default=None, min_length=1, max_length=4096)
    env: Dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_values(self):
        values = [self.command, *(self.args or []), *(self.env.keys()), *(self.env.values())]
        if self.cwd is not None:
            values.append(self.cwd)
        if any("\0" in value or len(value) > 16384 for value in values) or len(self.env) > 256:
            raise ValueError("workspace MCP launch values exceed their bounds or contain NUL")
        if any(not key or "=" in key for key in self.env):
            raise ValueError("workspace MCP environment contains an invalid name")
        return self


class MCPExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    location: Literal["host", "workspace"]
    package: str | None = Field(default=None, min_length=1, max_length=256)
    required: StrictBool = False
    launch: MCPWorkspaceLaunch | None = None
    file_adapters: tuple[str, ...] = Field(
        default=(), max_length=16, exclude_if=lambda value: not value
    )

    @field_validator("file_adapters")
    @classmethod
    def validate_file_adapters(cls, values):
        for value in values:
            validate_adapter_id(value)
        if len(set(values)) != len(values):
            raise ValueError("MCP file adapter IDs must be unique")
        return values

    @model_validator(mode="after")
    def validate_location(self):
        if self.location == "workspace":
            if self.file_adapters:
                raise ValueError("MCP file adapters require host execution")
            if self.package is None or self.launch is None:
                raise ValueError("workspace MCP requires its package and launch declaration")
        elif self.package is not None or self.launch is not None:
            raise ValueError("host MCP cannot declare a workspace package or launch")
        return self


class MCPServerConfig(BaseModel):
    """Configuration for an MCP server."""

    name: str = Field(..., description="Unique name for the server")
    transport_type: MCPServerType = Field(..., description="Transport type (stdio, sse, http)")
    execution: MCPExecution | None = Field(
        default=None, description="Explicit MCP execution location"
    )

    # For stdio servers
    command: Optional[str] = Field(None, description="Command to run for stdio servers")
    args: Optional[List[str]] = Field(
        default_factory=list, description="Arguments for stdio command"
    )
    env_vars: Optional[Dict[str, str]] = Field(
        default_factory=dict, description="Environment variables"
    )

    # For SSE and HTTP servers
    url: Optional[str] = Field(None, description="URL for SSE/HTTP servers")
    headers: Optional[Dict[str, str]] = Field(default_factory=dict, description="HTTP headers")

    # Authentication
    headers_helper: Optional[str] = Field(
        default=None,
        description="Shell command that outputs JSON headers for custom auth. "
        "Runs at connection time with a 10-second timeout. "
        "Dynamic headers override any static headers with the same name.",
    )
    oauth: Optional[Dict[str, Any]] = Field(
        default=None,
        description="OAuth configuration (clientId, callbackPort, authServerMetadataUrl).",
    )

    # Optional configurations
    cache_tools_list: bool = Field(default=False, description="Whether to cache the tools list")
    allowed_tools: Optional[List[str]] = Field(
        None, description="List of allowed tools (allowlist)"
    )
    blocked_tools: Optional[List[str]] = Field(
        None, description="List of blocked tools (blocklist)"
    )
    scope: Optional[MCPServerScope] = Field(
        default=None, description="Resolved configuration scope for the server"
    )
    source_path: Optional[str] = Field(
        default=None, description="Source file that defined the server"
    )
    source_digest: Optional[str] = Field(
        default=None,
        description="Digest of the expanded executable project MCP configuration",
    )
    project_root: Optional[str] = Field(
        default=None,
        description="Canonical project/workspace root that owns this project MCP source",
    )
    execution_cwd: Optional[str] = Field(
        default=None,
        description="Fixed reviewed working directory used for project MCP subprocesses",
    )
    execution_descriptor: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Reviewed executable identity, PATH, argv, cwd, and file fingerprint",
    )
    headers_helper_argv: Optional[List[str]] = Field(
        default=None,
        description="Shell-free reviewed argv used for project-scoped headersHelper execution",
    )
    source_content_digest: Optional[str] = Field(
        default=None,
        description="Digest of the source file bytes used to detect runtime source changes",
    )
    source_template: Optional[Dict[str, Any]] = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Unexpanded in-memory source mapping used only for reconnect revalidation",
    )

    @field_validator("command")
    @classmethod
    def validate_stdio_command(cls, v: Optional[str], info) -> Optional[str]:
        """Validate that stdio servers have a command."""
        if (
            hasattr(info, "data")
            and info.data.get("transport_type") == MCPServerType.STDIO
            and getattr(info.data.get("execution"), "location", None) != "workspace"
            and not v
        ):
            raise ValueError("stdio servers must have a command")
        return v

    @model_validator(mode="after")
    def validate_execution(self):
        if self.execution is not None and self.execution.location == "workspace":
            if self.transport_type != MCPServerType.STDIO:
                raise ValueError("workspace execution currently requires stdio transport")
            if any(
                (
                    self.command,
                    self.args,
                    self.env_vars,
                    self.url,
                    self.headers,
                    self.headers_helper,
                    self.oauth,
                )
            ):
                raise ValueError(
                    "workspace MCP launch cannot be mixed with host command, environment, or HTTP fields"
                )
        return self

    @field_validator("url")
    @classmethod
    def validate_remote_url(cls, v: Optional[str], info) -> Optional[str]:
        """Validate that SSE/HTTP servers have a URL."""
        if hasattr(info, "data"):
            transport_type = info.data.get("transport_type")
            if transport_type in [MCPServerType.SSE, MCPServerType.HTTP] and not v:
                raise ValueError(f"{transport_type} servers must have a URL")
        return v

    def to_db_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for database storage."""
        return {
            "name": self.name,
            "transport_type": self.transport_type,
            "command": self.command,
            "args": json.dumps(self.args) if self.args else None,
            "env_vars": json.dumps(self.env_vars) if self.env_vars else None,
            "url": self.url,
            "headers": json.dumps(self.headers) if self.headers else None,
            "headers_helper": self.headers_helper,
            "oauth": json.dumps(self.oauth) if self.oauth else None,
            "cache_tools_list": int(self.cache_tools_list),
            "allowed_tools": json.dumps(self.allowed_tools) if self.allowed_tools else None,
            "blocked_tools": json.dumps(self.blocked_tools) if self.blocked_tools else None,
            "execution": self.execution.model_dump_json(exclude_none=True)
            if self.execution
            else None,
        }

    @classmethod
    def from_db_dict(cls, data: Dict) -> "MCPServerConfig":
        """Create from database dictionary."""
        # Parse JSON fields
        args = json.loads(data["args"]) if data["args"] else []
        env_vars = json.loads(data["env_vars"]) if data["env_vars"] else {}
        headers = json.loads(data["headers"]) if data["headers"] else {}
        allowed_tools = json.loads(data["allowed_tools"]) if data["allowed_tools"] else None
        blocked_tools = json.loads(data["blocked_tools"]) if data["blocked_tools"] else None

        oauth_raw = data.get("oauth")
        oauth = json.loads(oauth_raw) if oauth_raw else None

        return cls(
            name=data["name"],
            transport_type=MCPServerType(data["transport_type"]),
            execution=json.loads(data["execution"]) if data.get("execution") else None,
            command=data["command"],
            args=args,
            env_vars=env_vars,
            url=data["url"],
            headers=headers,
            headers_helper=data.get("headers_helper"),
            oauth=oauth,
            cache_tools_list=bool(data["cache_tools_list"]),
            allowed_tools=allowed_tools,
            blocked_tools=blocked_tools,
        )


class MCPAddRequest(BaseModel):
    """Request model for adding MCP servers via CLI."""

    name: str
    transport_type: MCPServerType = MCPServerType.STDIO
    execution: MCPExecution | None = None
    command: Optional[str] = None
    args: List[str] = Field(default_factory=list)
    env_vars: Dict[str, str] = Field(default_factory=dict)
    url: Optional[str] = None
    headers: Dict[str, str] = Field(default_factory=dict)
    headers_helper: Optional[str] = None
    oauth: Optional[Dict[str, Any]] = None
    cache_tools_list: bool = False
    allowed_tools: Optional[List[str]] = None
    blocked_tools: Optional[List[str]] = None

    def to_server_config(self) -> MCPServerConfig:
        """Convert to MCPServerConfig."""
        return MCPServerConfig(
            name=self.name,
            transport_type=self.transport_type,
            execution=self.execution,
            command=self.command,
            args=self.args,
            env_vars=self.env_vars,
            url=self.url,
            headers=self.headers,
            headers_helper=self.headers_helper,
            oauth=self.oauth,
            cache_tools_list=self.cache_tools_list,
            allowed_tools=self.allowed_tools,
            blocked_tools=self.blocked_tools,
        )
