import re
import shutil
from pathlib import Path

from koder_agent.harness.skills.bundled import get_bundled_skills
from koder_agent.tools.skill import SkillLoader, discover_merged_skills


def test_optional_stuck_installs_with_its_reference_and_original_policy(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[3] / "examples" / "skills" / "stuck"
    monkeypatch.chdir(tmp_path)
    assert "stuck" not in get_bundled_skills()
    assert "stuck" not in discover_merged_skills(cwd=tmp_path)
    destination = tmp_path / ".koder" / "skills" / "stuck"
    shutil.copytree(source, destination)
    skill = SkillLoader(destination).load_skill(destination / "SKILL.md")
    assert skill is not None
    assert skill.user_invocable
    assert not skill.disable_model_invocation
    assert discover_merged_skills(cwd=tmp_path)["stuck"].source == "project"
    rendered = skill.render_prompt([])
    references = re.findall(r"`([^`]+/references/rationalizations.md)`", rendered)
    assert len(references) == 1
    assert Path(references[0]).is_file()
    assert Path(references[0]).is_relative_to(destination)
    assert (
        Path(references[0]).read_bytes() == (source / "references/rationalizations.md").read_bytes()
    )


def test_config_workflows_have_resolvable_packaged_references():
    skills = get_bundled_skills()
    assert "fewer-permission-prompts" not in skills
    config = skills["update-config"]
    assert config.user_invocable and not config.disable_model_invocation
    references = re.findall(r"`([^`]+/update-config/[^`]+\.md)`", config.render_prompt([]))
    assert {Path(path).name for path in references} == {
        "settings-reference.md",
        "statusline.md",
        "permission-prompts.md",
    }
    assert all(Path(path).is_file() for path in references)
    permissions_path = next(
        Path(path) for path in references if path.endswith("permission-prompts.md")
    )
    history = permissions_path.with_name("history-query.md")
    assert "[history-query.md](history-query.md)" in permissions_path.read_text()
    assert history.is_file()
    assert "mode=ro" in history.read_text()
