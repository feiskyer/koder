"""Ordered instruction files for the first request's project context."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from koder_agent.harness.hooks.runtime import dispatch_command_hooks, update_watch_paths
from koder_agent.harness.paths import harness_home_dir, harness_project_dir


@dataclass(frozen=True)
class InstructionSource:
    """One loaded guide: its label, real file and a digest of the text sent, not the text."""

    label: str
    path: str
    digest: str


@dataclass(frozen=True)
class LoadedInstructions:
    """The context text and the guides it contains, in load order."""

    text: str
    sources: tuple[InstructionSource, ...]


def instruction_paths(cwd: str | Path) -> tuple[Path, ...]:
    """Retain the root guide, then append global and project configuration guides."""
    return (
        Path(cwd).resolve() / "AGENTS.md",
        harness_home_dir() / "AGENTS.md",
        Path.home() / ".agents" / "AGENTS.md",
        harness_project_dir(cwd) / "AGENTS.md",
        Path(cwd).resolve() / ".agents" / "AGENTS.md",
    )


def load_instruction_sources(
    cwd: str | Path, *, expand_includes: bool = False, instruction_hooks: bool = True
) -> LoadedInstructions:
    """Read existing guides once per real file, retaining source labels and hooks."""
    cwd = Path(cwd).resolve()
    chunks = [f"Working directory: {cwd}"]
    sources: list[InstructionSource] = []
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
            digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
            chunks.append(f"{label} content:\n{content}")
            sources.append(InstructionSource(label, str(resolved), f"sha256:{digest}"))
        except FileNotFoundError:
            continue
        except Exception as exc:
            # A broken/cyclic link or unreadable guide must not hide other
            # sources, and its failure must not look like successfully loaded text.
            chunks.append(f"Error reading {label}: {exc}")
    return LoadedInstructions("\n\n".join(chunks), tuple(sources))


def load_instruction_context(
    cwd: str | Path, *, expand_includes: bool = False, instruction_hooks: bool = True
) -> str:
    """Return the context text of :func:`load_instruction_sources`."""
    return load_instruction_sources(
        cwd, expand_includes=expand_includes, instruction_hooks=instruction_hooks
    ).text
