from unittest.mock import AsyncMock

import pytest
from agents.sandbox.entries import Dir, GitRepo

from koder_agent.harness.sandbox import runtime_inputs
from tests.harness.sandbox.test_mount_credentials import mount


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["rclone", "gcs", "box"])
async def test_external_mount_grants_are_exact_and_do_not_bind_host_files(source):
    checked = []

    async def authorize(path):
        checked.append(path)

    selected = mount(config_file="/etc/selected.conf")
    if source == "gcs":
        selected = {
            "type": "gcs_mount",
            "bucket": "fixture",
            "service_account_file": "/etc/selected.conf",
            "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}},
        }
    elif source == "box":
        selected = {
            "type": "box_mount",
            "box_config_file": "/etc/selected.conf",
            "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}},
        }
    manifest = {
        "entries": {
            "selected": selected,
            "other": mount(config_file="/etc/other.conf"),
        }
    }
    assert await runtime_inputs.runtime_path_grants("docker", authorize, manifest) == ()
    grants = await runtime_inputs.runtime_path_grants(
        "docker", authorize, manifest, mount_credential_exposure={"broad": ["selected"]}
    )
    assert checked == []
    assert [(item.path, item.read_only, item.host_path) for item in grants] == [
        ("/etc/selected.conf", True, None)
    ]


@pytest.mark.asyncio
async def test_local_external_mount_file_requires_host_read_authorization():
    async def reject(path):
        assert str(path) == "/etc/selected.conf"
        raise PermissionError("host read denied")

    with pytest.raises(PermissionError, match="host read denied"):
        await runtime_inputs.runtime_path_grants(
            "unix-local",
            reject,
            {"entries": {"data": mount(config_file="/etc/selected.conf")}},
            mount_credential_exposure={"broad": ["data"]},
        )


@pytest.mark.asyncio
async def test_git_platform_input_is_narrow_read_only_and_reauthorized(tmp_path, monkeypatch):
    config = tmp_path / "openssl.cnf"
    config.write_text("synthetic system config")
    monkeypatch.setattr(runtime_inputs, "UNIX_RUNTIME_INPUTS", {str(config)})
    authorize = AsyncMock()
    manifest = {
        "entries": {"library": Dir(children={"source": GitRepo(repo="owner/skills", ref="main")})}
    }
    assert await runtime_inputs.runtime_path_grants("unix-local", authorize, {}) == ()
    assert await runtime_inputs.runtime_path_grants("docker", authorize, manifest) == ()
    authorize.assert_not_called()
    grants = await runtime_inputs.runtime_path_grants("unix-local", authorize, manifest)
    assert len(grants) == 1
    assert str(grants[0].path) == str(config)
    assert grants[0].read_only and grants[0].host_path is None
    authorize.assert_awaited_once_with(config)
    authorize.side_effect = PermissionError("current host policy denies this file")
    assert await runtime_inputs.runtime_path_grants("unix-local", authorize, manifest) == ()
