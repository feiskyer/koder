"""Ordered instruction files for the first request's project context."""

from __future__ import annotations

from pathlib import Path

from koder_agent.harness.hooks.runtime import dispatch_command_hooks, update_watch_paths
from koder_agent.harness.paths import harness_home_dir, harness_project_dir


def instruction_paths(cwd: str | Path) -> tuple[Path, ...]:
    """Retain the root guide, then append global and project configuration guides."""
    return (
        Path(cwd).resolve() / "AGENTS.md",
        harness_home_dir() / "AGENTS.md",
        Path.home() / ".agents" / "AGENTS.md",
        harness_project_dir(cwd) / "AGENTS.md",
        Path(cwd).resolve() / ".agents" / "AGENTS.md",
    )


def load_instruction_context(
    cwd: str | Path, *, expand_includes: bool = False, instruction_hooks: bool = True
) -> str:
    """Read existing guides once per real file, retaining source labels and hooks."""
    cwd = Path(cwd).resolve()
    chunks = [f"Working directory: {cwd}"]
    seen: set[Path] = set()
    for path in instruction_paths(cwd):
        label = str(path.relative_to(cwd)) if path.is_relative_to(cwd) else str(path)
        try:
            resolved = path.resolve()
            if resolved in seen:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            seen.add(resolved)
            if expand_includes:
                from koder_agent.utils.prompts import resolve_includes

                content = resolve_includes(content, base_dir=resolved.parent)
            if instruction_hooks:
                result = dispatch_command_hooks(
                    cwd=cwd,
                    event_name="InstructionsLoaded",
                    match_value="session_start",
                    payload={
                        "event": "InstructionsLoaded",
                        "reason": "session_start",
                        "file_path": str(resolved),
                    },
                )
                update_watch_paths(result.watch_paths)
                if result.blocked:
                    continue
            chunks.append(f"{label} content:\n{content}")
        except FileNotFoundError:
            continue
        except Exception as exc:
            # A broken/cyclic link or unreadable guide must not hide other
            # sources, and its failure must not look like successfully loaded text.
            chunks.append(f"Error reading {label}: {exc}")
    return "\n\n".join(chunks)
