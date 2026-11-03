"""Read one operator-selected MCP OAuth declaration without runtime discovery."""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

from koder_agent.auth.vault import VaultError
from koder_agent.harness.agents.definitions import _parse_frontmatter, _project_agent_dirs
from koder_agent.harness.execution_context import execution_path, get_execution_cwd
from koder_agent.harness.paths import user_agents_dir
from koder_agent.harness.plugins.context import get_plugin_root
from koder_agent.harness.plugins.manifest import parse_manifest
from koder_agent.harness.plugins.path_safety import PluginRootGuard, open_plugin_component
from koder_agent.mcp.oauth import MCPOAuthConfig, MCPOAuthFlow
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerScope, MCPServerType
from koder_agent.mcp.server_manager import MCPServerManager


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VaultError("Duplicate MCP configuration key; select a unique declaration")
        result[key] = value
    return result


def _plugin_declaration(server: str, plugin: str):
    with closing(PluginRootGuard(get_plugin_root(), create=False)) as root:
        directory = root.target(plugin)
        manifest, errors, _warnings = parse_manifest(directory)
        if manifest is None or errors or manifest.name != directory.name:
            raise VaultError("Selected plugin manifest is invalid or unavailable")
        relative = manifest.mcp_servers or ".mcp.json"
        with open_plugin_component(
            directory,
            relative,
            default=".mcp.json",
            field_name="mcpServers",
            expect="file",
        ) as source:
            if source is None:
                raise VaultError("Selected plugin has no MCP configuration file")
            raw = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_unique_json)
        if not isinstance(raw, dict) or not isinstance(raw.get("mcpServers"), dict):
            raise VaultError("Selected plugin MCP configuration is invalid")
        if server not in raw["mcpServers"]:
            raise VaultError("Selected plugin has no MCP server with that exact name")
        return raw["mcpServers"][server], directory / relative


def _agent_declaration(server: str, agent_file: str):
    source = Path(os.path.abspath(execution_path(agent_file)))
    cwd = get_execution_cwd().resolve()
    project_root = MCPServerManager.project_boundary(cwd)
    roots = [(user_agents_dir(), MCPServerScope.USER, Path.home())]
    roots.extend(
        (
            directory,
            MCPServerScope.PROJECT,
            project_root if (project_root / ".git").exists() else directory.parent.parent,
        )
        for directory in _project_agent_dirs(cwd)
    )
    selected = next(
        (
            (directory, scope, root)
            for directory, scope, root in roots
            if source.is_relative_to(directory)
        ),
        None,
    )
    if selected is None or source.suffix != ".md":
        raise VaultError(
            "Select a Markdown agent file from the user or current project agents directory"
        )
    directory, scope, root = selected
    MCPServerManager.validate_project_source_path(source, root)
    relative = source.relative_to(directory).as_posix()
    with open_plugin_component(
        directory, relative, default=relative, field_name="agent", expect="file"
    ) as opened:
        if opened is None:
            raise VaultError("Selected agent file is unavailable")
        frontmatter, _body = _parse_frontmatter(opened.read_text(encoding="utf-8"))
    if any(
        not isinstance(frontmatter.get(key), str) or not frontmatter[key].strip()
        for key in ("name", "description")
    ):
        raise VaultError("Selected agent file is invalid")
    declarations = frontmatter.get("mcpServers")
    if not isinstance(declarations, list):
        raise VaultError("Selected agent has no inline MCP configuration")
    matches = [item[server] for item in declarations if isinstance(item, dict) and server in item]
    if server in declarations:
        raise VaultError(
            "Selected agent uses a named MCP reference; use migrate-mcp without --agent-file"
        )
    if len(matches) != 1:
        raise VaultError("Select one unique inline MCP server name from the selected agent file")
    return matches[0], source, scope


def load_mcp_migration_config(
    server: str, *, plugin: str | None = None, agent_file: str | None = None
) -> MCPServerConfig:
    """Resolve only OAuth identity fields; this does not approve or connect MCP."""
    if (plugin is None) == (agent_file is None):
        raise VaultError("Select exactly one MCP configuration source")
    try:
        if plugin is not None:
            mapping, source = _plugin_declaration(server, plugin)
            scope = None
        else:
            mapping, source, scope = _agent_declaration(server, agent_file)
        if not isinstance(mapping, dict):
            raise VaultError("Selected MCP declaration is invalid")
        if scope == MCPServerScope.PROJECT:
            raw = MCPServerManager._expand_env_data(
                {key: mapping.get(key) for key in ("type", "command", "url", "oauth")}
            )
            transport = raw["type"]
            if transport is None:
                transport = "stdio" if raw["command"] else "http" if raw["url"] else None
        else:
            raw = mapping
            transport = (
                raw.get("type", "stdio")
                if plugin is not None
                else raw.get("transport_type") or raw.get("type") or "stdio"
            )
        if transport not in {"http", "sse"}:
            raise VaultError("MCP OAuth migration requires a configured HTTP or SSE server")
        config = MCPServerConfig(
            name=server,
            transport_type=MCPServerType(transport),
            url=raw.get("url"),
            oauth=raw.get("oauth"),
            scope=scope,
            source_path=str(source),
        )
        oauth = MCPOAuthConfig.from_dict(config.oauth)
        if oauth is None:
            raise VaultError("Selected MCP server has no OAuth configuration")
        MCPOAuthFlow(config.name, config.url, oauth)
        return config
    except VaultError:
        raise
    except Exception:
        raise VaultError(
            "Selected MCP source is invalid or unavailable; migration was not started"
        ) from None
