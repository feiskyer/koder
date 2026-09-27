from pathlib import Path

from koder_agent.harness.commands.registry import CommandRegistry
from koder_agent.harness.skills.bundled import get_bundled_skills
from koder_agent.tools.skill import SkillLoader, discover_merged_skills


def test_verifier_scaffold_is_optional_and_loads_as_a_manual_skill(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[3] / "examples/skills/init-verifiers/SKILL.md"
    skill = SkillLoader(source.parent).load_skill(source)
    assert skill is not None
    assert skill.name == "init-verifiers"
    assert skill.disable_model_invocation
    assert skill.allowed_tools is None
    assert "init-verifiers" not in get_bundled_skills()
    assert CommandRegistry.with_all_commands().get("init-verifiers") is None

    monkeypatch.chdir(tmp_path)
    target = tmp_path / ".koder" / "skills" / "init-verifiers" / "SKILL.md"
    target.parent.mkdir(parents=True)
    target.write_text(source.read_text(), encoding="utf-8")
    existing = target.parent.parent / "verifier-cli" / "SKILL.md"
    existing.parent.mkdir()
    existing.write_text(
        "---\nname: verifier-cli\ndescription: Human-owned verifier\n---\nKeep this recipe.",
        encoding="utf-8",
    )
    before = existing.read_bytes()
    loaded = discover_merged_skills(cwd=tmp_path)
    assert loaded["init-verifiers"].disable_model_invocation
    assert loaded["verifier-cli"].content == "Keep this recipe."
    assert existing.read_bytes() == before
