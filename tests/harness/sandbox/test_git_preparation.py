"""Git preparation with real Unix SDK files/commands and the existing control test adapter."""

from copy import deepcopy

import pytest

from koder_agent.harness.commands.sandbox_control import input_refresh_command, maintenance_command
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from tests.harness.sandbox.test_git_apply import freeze
from tests.harness.sandbox.test_git_refresh import (
    binding as binding,
)
from tests.harness.sandbox.test_git_refresh import (
    git_runtime as git_runtime,
)
from tests.harness.sandbox.test_git_refresh import (
    maintenance as maintenance,
)
from tests.harness.sandbox.test_git_refresh import (
    setup as setup,
)


def declaration(code):
    return {
        "capabilities": {
            "tools": {
                "manifestTarget": "source",
                "setup": [
                    {
                        "kind": "command",
                        "network": "none",
                        "argv": ["python3", "-c", code],
                        "timeoutSeconds": 5,
                    }
                ],
            }
        }
    }


BUILD = (
    "from pathlib import Path; Path('deps').mkdir(exist_ok=True); "
    "Path('deps/installed').write_bytes(Path('script.sh').read_bytes()); "
    "Path('deps/obsolete').unlink(missing_ok=True)"
)


def environment(env, monkeypatch):
    async def current(_workspace):
        return {"test_adapter": "same-account-unix-sdk", "root": str(env.root)}

    monkeypatch.setattr(
        env.runtime.backend_control, "preparation_environment", current, raising=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("git_runtime", [declaration(BUILD)], indirect=True)
async def test_git_preparation_rebuilds_frozen_source_and_preserves_all_views(
    git_runtime, monkeypatch
):
    env, packages, calls = git_runtime
    environment(env, monkeypatch)
    package = packages.packages["tools"]
    root = env.root / package.root
    (root / "deps").mkdir()
    (root / "deps/installed").write_text("old dependency")
    (root / "deps/obsolete").write_text("old output")
    await packages.seal_preparation()
    batch = await freeze(env)
    old = deepcopy(package.record)
    usage = packages.budget.summary()
    (root / "note.txt").write_text("existing work")
    target = env.root / packages.packages["git:source"].workspace_target
    (target / "note.txt").write_text("target work")
    result = await maintenance_command(env.runtime, ["--package", "tools", "--batch", batch["id"]])
    assert "preparation: complete" in result and batch["git_apply"]["status"] == "complete", result
    assert (root / "deps/installed").read_bytes() == b"#!/bin/sh\necho candidate\n"
    assert not (root / "deps/obsolete").exists()
    assert (root / "note.txt").read_text() == "existing work"
    assert (target / "note.txt").read_text() == "target work"
    for view in packages.packages.values():
        record = view.record
        assert record["git_commit"] == "2" * 40
        assert record["preparation_context"]["source_revision"] == record["revision"]
        assert not record.get("pending_preparation")
        await packages._verify(view)
    assert package.record["preparation_revision"] != old["preparation_revision"]
    assert "note.txt" in package.record["preparation_context"]["input_files"]
    assert "note.txt" not in package.record["prepared_files"]
    assert packages.budget.summary() == usage and len(calls) == 2
    assert env.owner.phase == Phase.RUN and env.owner.model_allowed
    receipt = env.runtime.files.content.package_preparations[-1]
    assert receipt["status"] == "complete" and receipt["skill_index"]["status"] == "complete"
    approval = next(
        details for name, details, _ in reversed(env.approvals) if name == "sandbox_setup"
    )
    assert "nested" in repr(approval) and "git:source" in repr(approval)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "git_runtime",
    [
        declaration(
            "from pathlib import Path; Path('attempt').write_text('once'); raise SystemExit(4)"
        )
    ],
    indirect=True,
)
async def test_failed_git_setup_stays_locked_and_cannot_become_plain_apply(
    git_runtime, monkeypatch
):
    env, packages, calls = git_runtime
    environment(env, monkeypatch)
    batch = await freeze(env)
    with pytest.raises(ControlDeniedError, match="status 4"):
        await env.runtime.prepare_packages(batch["id"], ["tools"])
    assert not env.owner.model_allowed
    assert batch["git_apply"]["status"] == "preparing"
    assert all(package.record["git_commit"] == "2" * 40 for package in packages.packages.values())
    assert packages.packages["tools"].record["pending_preparation"]
    before = deepcopy(env.runtime.files.content.package_preparations)
    output = await input_refresh_command(env.runtime, ["--package", "--continue", batch["id"]])
    assert "failed" in output.lower() or "locked" in output.lower(), output
    assert env.runtime.files.content.package_preparations == before and len(calls) == 2
