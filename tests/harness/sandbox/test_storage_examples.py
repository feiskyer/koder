"""Exercise the published mount recipes through Koder and the installed SDK."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.sandbox.sandboxes.docker import (
    DockerSandboxClient,
    DockerSandboxClientOptions,
    DockerSandboxSessionState,
)
from agents.sandbox.snapshot import NoopSnapshot

from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.recovery import restore_inputs
from tests.harness.sandbox.test_mount_credentials import allows_create


def documented_mounts():
    source = Path(__file__).resolve().parents[3] / "docs/sandbox-storage.md"
    examples = []
    for block in re.findall(r"```json\n(.*?)\n```", source.read_text(), re.DOTALL):
        value = json.loads(block)
        if "manifest" in value.get("sandbox", {}):
            value = value["sandbox"]["manifest"]["entries"]["data"]
        if value.get("type", "").endswith("_mount"):
            examples.append(value)
    assert {item["type"] for item in examples} == {
        "s3_mount",
        "gcs_mount",
        "r2_mount",
        "azure_blob_mount",
        "box_mount",
        "s3_files_mount",
    }
    return examples


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", documented_mounts(), ids=lambda entry: entry["type"])
async def test_documented_mount_preparation_and_recovery(tmp_path, monkeypatch, entry):
    names = re.findall(r'"\$env": "([^"]+)"', json.dumps(entry))
    for name in names:
        monkeypatch.setenv(name, "synthetic-first-credential")
    exposure = {"broad" if entry["type"] == "s3_files_mount" else "mountScoped": ["data"]}
    raw = {"entries": {"data": entry}}

    async def authorize(_path):
        pytest.fail("cloud mount recipes must not read host files")

    prepared = await prepare_manifest(
        origin=tmp_path,
        staging_parent=tmp_path / "inputs",
        authorize_read=authorize,
        manifest_data=raw,
        import_project=False,
        mount_credential_exposure=exposure,
    )
    try:
        assert await allows_create(prepared.manifest)
        client = DockerSandboxClient(SimpleNamespace())
        state = DockerSandboxSessionState(
            manifest=prepared.manifest,
            image="unused",
            container_id="unused",
            snapshot=NoopSnapshot(id="fixture"),
        )
        mount = prepared.manifest.entries["data"]
        config = await mount.build_in_container_mount_config(
            SimpleNamespace(state=state), mount.mount_strategy.pattern, include_config_text=True
        )
        assert config.read_only and mount.ephemeral
        if names:
            assert "synthetic-first-credential" in config.config_text
        serialized = client.serialize_session_state(state)
        assert "synthetic-first-credential" not in json.dumps(serialized)
        for name in names:
            monkeypatch.setenv(name, "synthetic-current-credential")
        fresh, restored = await restore_inputs(
            record={"sandbox_state": serialized},
            client=client,
            options=DockerSandboxClientOptions(image="unused"),
            origin=tmp_path,
            data_root=tmp_path / "restored",
            policy=SandboxPolicy.from_config(
                {"importProject": False, "manifest": raw, "mountCredentialExposure": exposure}
            ),
            authorize_read=authorize,
        )
        try:
            assert await allows_create(restored.manifest)
            if names:
                restored_values = json.dumps(
                    restored.manifest.entries["data"].model_dump(mode="json")
                )
                assert "synthetic-current-credential" in restored_values
                assert "synthetic-first-credential" not in restored_values
        finally:
            fresh.cleanup()
    finally:
        prepared.cleanup()
