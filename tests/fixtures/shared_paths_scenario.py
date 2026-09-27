"""Owned-workspace setup and wire assertions for shared definition paths."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.assert_builtin_cleanup import tool_receipts

GUIDES = [
    "ROOT_GUIDE_MARKER",
    "GLOBAL_KODER_MARKER",
    "GLOBAL_AGENTS_MARKER",
    "PROJECT_KODER_MARKER",
    "PROJECT_AGENTS_MARKER",
]


def workspace():
    repo, home = Path.cwd().resolve(), Path.home().resolve()
    root = repo.parent
    if repo.name != "repo" or not root.name.startswith("koder-scenario-") or home != root / "home":
        raise RuntimeError("This fixture only operates inside an owned tmux scenario.")
    return root, repo, home


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def skill(path, name, body):
    return write(path, f"---\nname: {name}\ndescription: Shared path fixture\n---\n{body}\n")


def setup():
    root, repo, home = workspace()
    source = root / "shared-definitions"
    # Preserve the seed guide while turning it into a file-link fixture.
    original = repo / "AGENTS.md"
    target = write(source / "root.md", original.read_text() + "\n" + GUIDES[0])
    original.unlink()
    original.symlink_to(target)
    target = write(source / "global-koder.md", GUIDES[1])
    (home / ".koder/AGENTS.md").symlink_to(target)
    shared_home = source / "global"
    write(shared_home / "AGENTS.md", GUIDES[2])
    (home / ".agents").symlink_to(shared_home, target_is_directory=True)
    target = write(source / "project-koder.md", GUIDES[3])
    (repo / ".koder/AGENTS.md").symlink_to(target)
    (repo / ".agents").mkdir()
    target = write(source / "project-agents.md", GUIDES[4])
    (repo / ".agents/AGENTS.md").symlink_to(target)

    skill(shared_home / "skills/shared-global/SKILL.md", "shared-global", "GLOBAL_SKILL_BODY")
    skill(shared_home / "skills/path-priority/SKILL.md", "path-priority", "GLOBAL_LOSER_BODY")
    skill(
        repo / ".koder/skills/path-priority/SKILL.md",
        "path-priority",
        "KODER_WINNER_BODY $ARGUMENTS",
    )
    project_skills = source / "project-skills"
    collection = source / "collection"
    first = skill(source / "v1/SKILL.md", "shared-project", "SHARED_BODY_ONE $ARGUMENTS")
    skill(source / "v2/SKILL.md", "shared-project", "SHARED_BODY_TWO $ARGUMENTS")
    (collection / "shared-project").mkdir(parents=True)
    (collection / "shared-project/SKILL.md").symlink_to(first)
    project_skills.mkdir()
    (project_skills / "group").symlink_to(collection, target_is_directory=True)
    (collection / "back").symlink_to(project_skills, target_is_directory=True)
    (project_skills / "dangling").symlink_to(source / "missing", target_is_directory=True)
    (repo / ".agents/skills").symlink_to(project_skills, target_is_directory=True)
    skill(project_skills / "path-priority/SKILL.md", "path-priority", "PROJECT_LOSER_BODY")

    agent_dir = source / "agent-collection"
    write(
        agent_dir / "linked.md",
        "---\nname: shared-linked\ndescription: Linked agent fixture\ntools: [Read]\n"
        "model: inherit\n---\nLINKED_AGENT_PROMPT",
    )
    (repo / ".koder/agents/shared-library").symlink_to(agent_dir, target_is_directory=True)
    (agent_dir / "back").symlink_to(repo / ".koder/agents", target_is_directory=True)
    print("shared-paths-setup-ok")


def retarget():
    root, repo, _ = workspace()
    link = repo / ".agents/skills/group/shared-project/SKILL.md"
    assert link.is_symlink() and link.parent.resolve().is_relative_to(root)
    link.unlink()
    link.symlink_to(root / "shared-definitions/v2/SKILL.md")
    print("shared-paths-retarget-ok")


def text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(block.get("text", "")) for block in value if isinstance(block, dict))
    return ""


def model_requests(log):
    return [
        record["body"]
        for line in log.read_text().splitlines()
        if line.strip()
        if (record := json.loads(line)).get("body", {}).get("tools")
    ]


def latest_user(body):
    items = body.get("input", body.get("messages", []))
    return next(
        (text(i.get("content", "")) for i in reversed(items) if i.get("role") == "user"), ""
    )


def system_text(body):
    items = body.get("messages", body.get("input", []))
    return text(body.get("instructions", "")) + "\n".join(
        text(item.get("content", ""))
        for item in items
        if item.get("role") in {"system", "developer"}
    )


def selected(requests, marker):
    matches = [body for body in requests if marker in latest_user(body)]
    assert matches, f"no model request for {marker}"
    return matches


def assert_guides(user):
    assert "Context:\nWorking directory:" in user
    offsets = [user.index(marker) for marker in GUIDES]
    assert offsets == sorted(offsets), "incorrect instruction append order"
    assert all(user.count(marker) == 1 for marker in GUIDES)


def check(log, bare=False):
    _, repo, _ = workspace()
    requests = model_requests(log)
    assert requests
    for body in requests:
        assert not any(marker in system_text(body) for marker in GUIDES), (
            "guides leaked into system"
        )
    if bare:
        for body in selected(requests, "BARE_SHARED_REQUEST"):
            assert not any(marker in latest_user(body) for marker in GUIDES)
            assert "GLOBAL_SKILL_BODY" not in system_text(body)
        print("shared-paths-bare-ok")
        return
    for body in selected(requests, "SHARED_FIRST_REQUEST"):
        assert_guides(latest_user(body))
        assert "shared-global" in system_text(body) and "shared-project" in system_text(body)
        names = {tool.get("name") or tool.get("function", {}).get("name") for tool in body["tools"]}
        assert {"read_file", "get_skill"} <= names
        assert "GLOBAL_SKILL_BODY" not in system_text(body), "skill bodies must load on demand"
    for body in selected(requests, "SHARED_SECOND_REQUEST"):
        assert not any(marker in latest_user(body) for marker in GUIDES)
    for body in selected(requests, "KODER_WINNER_BODY"):
        assert "GLOBAL_LOSER_BODY" not in latest_user(
            body
        ) and "PROJECT_LOSER_BODY" not in latest_user(body)
    selected(requests, "SHARED_BODY_ONE")
    selected(requests, "SHARED_BODY_TWO")
    for body in selected(requests, "HEADLESS_SHARED_REQUEST"):
        assert_guides(latest_user(body))
        assert system_text(body).strip() == "SYS_OVERRIDE\n\nSYS_APPEND"
    for body in selected(requests, "RESUMED_SHARED_REQUEST"):
        assert not any(marker in latest_user(body) for marker in GUIDES)
    receipts = tool_receipts([{"body": body} for body in requests])
    assert any(
        name == "read_file" and "initial" in result for name, _args, result in receipts.values()
    )
    assert (repo / ".agents/skills").is_symlink()
    print("shared-paths-wire-ok")


def check_agent(log):
    _, _, home = workspace()
    deadline = time.monotonic() + 20
    while True:
        records = [
            json.loads(path.read_text()) for path in (home / ".koder/agents").glob("agent-*.json")
        ]
        matching = [r for r in records if r["profile"] == "shared-linked"]
        if matching and all(r["state"] in {"completed", "failed", "cancelled"} for r in matching):
            assert len(matching) == 1 and matching[0]["state"] == "completed"
            break
        if time.monotonic() >= deadline:
            raise AssertionError("linked agent did not complete")
        time.sleep(0.05)
    requests = selected(model_requests(log), "LINKED_AGENT_REQUEST")
    assert all("LINKED_AGENT_PROMPT" in system_text(body) for body in requests)
    for body in requests:
        names = {t.get("name") or t.get("function", {}).get("name") for t in body["tools"]}
        assert names == {"read_file"}
        assert not any(marker in latest_user(body) for marker in GUIDES)
    print("shared-paths-agent-ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["setup", "retarget", "check", "check-bare", "check-agent"]
    )
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.action == "setup":
        setup()
    elif args.action == "retarget":
        retarget()
    elif args.action == "check-agent":
        check_agent(args.log)
    else:
        check(args.log, bare=args.action == "check-bare")


if __name__ == "__main__":
    main()
