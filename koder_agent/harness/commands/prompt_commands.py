"""Compatibility discovery for explicit-only ``.koder/commands/*.md`` skills.

Legacy files stay in place. Parsing, arguments, references, and runtime policy
use the skill implementation; native skills retain precedence on collisions.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from koder_agent.harness.paths import project_commands_dir, user_commands_dir

if TYPE_CHECKING:
    from koder_agent.tools.skill import Skill


def discover_prompt_commands(cwd: str | Path | None = None) -> dict[str, Skill]:
    """Load user/project command files as manual skills; project wins."""
    from koder_agent.tools.skill import SkillLoader

    current_cwd = Path(cwd or Path.cwd())
    commands: dict[str, Skill] = {}
    for directory, source in (
        (user_commands_dir(), "user"),
        (project_commands_dir(current_cwd), "project"),
    ):
        if not directory.is_dir():
            continue
        loader = SkillLoader(directory)
        for path in sorted(directory.glob("*.md")):
            if not path.is_file():
                continue
            skill = loader.load_skill(path, source=source)
            if skill is not None:
                # A legacy slash-only template must not become automatically
                # model-invocable simply because it shares the skill loader.
                commands[skill.name] = replace(skill, disable_model_invocation=True)
    return commands
