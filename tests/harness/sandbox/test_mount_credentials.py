from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from agents.sandbox import Manifest
from agents.sandbox.sandboxes.docker import (
    DockerSandboxClient,
    DockerSandboxClientOptions,
    DockerSandboxSessionState,
)
from agents.sandbox.snapshot import NoopSnapshot

from koder_agent.harness.sandbox.manifest import acknowledge_mount_credentials, prepare_manifest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.recovery import restore_inputs
from koder_agent.harness.sandbox.runtime_inputs import runtime_path_grants
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy


def mount(*, config_file=None):
    pattern = {"type": "rclone"}
    if config_file:
        pattern["config_file_path"] = config_file
    return {
        "type": "s3_mount",
        "bucket": "fixture-bucket",
        "access_key_id": "fixture-access",
        "secret_access_key": "fixture-secret",
        "mount_strategy": {"type": "in_container", "pattern": pattern},
    }


async def allows_create(manifest):
    class ValidationProbe(DockerSandboxClient):
        reached_compute = False

        async def _create_container(self, *args, **kwargs):
            self.reached_compute = True
            raise RuntimeError("stop before any Docker resource is created")

    client = ValidationProbe(SimpleNamespace())
    with pytest.raises(Exception):
        await client.create(manifest=manifest, options=DockerSandboxClientOptions(image="unused"))
    return client.reached_compute


@pytest.mark.asyncio
async def test_sdk_requires_exact_opt_in_and_does_not_serialize_it():
    manifest = Manifest.model_validate({"entries": {"data": mount()}})
    assert not await allows_create(manifest)
    permitted = acknowledge_mount_credentials(manifest, {"mountScoped": ["data"]})
    assert await allows_create(permitted)
    assert not await allows_create(manifest), "acknowledgement must not mutate other owners"
    assert not await allows_create(Manifest.model_validate(permitted.model_dump(mode="json")))
    # An acknowledgement for one mount cannot authorize another mount's credentials.
    permitted.entries["other"] = Manifest.model_validate({"entries": {"other": mount()}}).entries[
        "other"
    ]
    assert not await allows_create(permitted)


@pytest.mark.asyncio
async def test_external_credential_file_requires_separate_broad_opt_in():
    manifest = Manifest.model_validate({"entries": {"data": mount(config_file="helper.conf")}})
    scoped = acknowledge_mount_credentials(manifest, {"mountScoped": ["data"]})
    assert not await allows_create(scoped)
    both = acknowledge_mount_credentials(scoped, {"broad": ["data"]})
    assert await allows_create(both)


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral", [False, True])
async def test_broad_opt_in_does_not_allow_credential_files_embedded_in_manifest(ephemeral):
    manifest = Manifest.model_validate(
        {
            "entries": {
                "helper.conf": {
                    "type": "file",
                    "content": "fixture credentials",
                    "ephemeral": ephemeral,
                },
                "data": mount(config_file="helper.conf"),
            }
        }
    )
    permitted = acknowledge_mount_credentials(
        manifest, {"mountScoped": ["data"], "broad": ["data"]}
    )
    assert not await allows_create(permitted)


@pytest.mark.parametrize(
    "configuration",
    [
        True,
        {"enabled": True},
        {"mountScoped": "data"},
        {"mountScoped": [True]},
        {"mountScoped": ["."]},
        {"mountScoped": ["../data"]},
        {"mountScoped": ["/workspace/data"]},
        {"mountScoped": ["data/*"]},
        {"mountScoped": ["unknown"]},
    ],
)
def test_invalid_or_unbound_exposure_paths_are_rejected(configuration):
    manifest = Manifest.model_validate({"entries": {"data": mount()}})
    with pytest.raises((TypeError, ValueError)):
        acknowledge_mount_credentials(manifest, configuration)


@pytest.mark.asyncio
async def test_preparation_and_restore_rebind_current_authority_at_custom_root(
    tmp_path, monkeypatch
):
    origin = tmp_path / "origin"
    origin.mkdir()
    raw = {"root": "/custom-workspace", "entries": {"data": mount()}}
    raw["entries"]["data"]["secret_access_key"] = {"$env": "FIXTURE_MOUNT_KEY"}
    monkeypatch.setenv("FIXTURE_MOUNT_KEY", "first-secret")
    configuration = {"mountScoped": ["data"]}

    async def allow(_path):
        return None

    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "initial",
        authorize_read=allow,
        manifest_data=raw,
        import_project=False,
        mount_credential_exposure=configuration,
    )
    try:
        assert await allows_create(prepared.manifest)
        state = DockerSandboxSessionState(
            manifest=prepared.manifest,
            image="unused",
            container_id="unused",
            snapshot=NoopSnapshot(id="fixture"),
        )
        client = DockerSandboxClient(SimpleNamespace())
        serialized = client.serialize_session_state(state)
        assert "first-secret" not in json.dumps(serialized)
        assert "fixture-access" not in json.dumps(serialized)
        monkeypatch.setenv("FIXTURE_MOUNT_KEY", "new-secret")
        policy = SandboxPolicy.from_config(
            {"manifest": raw, "mountCredentialExposure": configuration}
        )
        fresh, restored = await restore_inputs(
            record={"sandbox_state": serialized},
            client=client,
            options=DockerSandboxClientOptions(image="unused"),
            origin=origin,
            data_root=tmp_path / "restored",
            policy=policy,
            authorize_read=allow,
        )
        try:
            assert restored.manifest.root == "/custom-workspace"
            assert restored.manifest.entries["data"].secret_access_key == "new-secret"
            assert await allows_create(restored.manifest)
        finally:
            fresh.cleanup()
        without_ack = SandboxPolicy.from_config({"manifest": raw})
        with pytest.raises(Exception, match="acknowledge|exposure"):
            await restore_inputs(
                record={"sandbox_state": serialized},
                client=client,
                options=DockerSandboxClientOptions(image="unused"),
                origin=origin,
                data_root=tmp_path / "denied",
                policy=without_ack,
                authorize_read=allow,
            )
    finally:
        prepared.cleanup()


def test_project_and_agent_configuration_accept_explicit_mount_authority(tmp_path):
    configuration = {"mountScoped": ["data"]}
    settings = tmp_path / ".koder"
    settings.mkdir()
    (settings / "settings.json").write_text(
        json.dumps({"sandbox": {"mountCredentialExposure": configuration}})
    )
    assert resolve_sandbox_policy(tmp_path).raw["mountCredentialExposure"] == configuration
    assert resolve_sandbox_policy(
        tmp_path, overrides={"mountCredentialExposure": {"broad": ["data"]}}
    ).raw["mountCredentialExposure"] == {"broad": ["data"]}


@pytest.mark.asyncio
async def test_restored_external_path_grant_requires_current_authority(tmp_path):
    raw = {"entries": {"data": mount(config_file="/etc/selected.conf")}}
    exposure = {"mountScoped": ["data"], "broad": ["data"]}

    async def authorize(_path):
        pytest.fail("Docker compute-only file access must not read the host")

    grants = await runtime_path_grants("docker", authorize, raw, mount_credential_exposure=exposure)
    manifest = acknowledge_mount_credentials(Manifest.model_validate(raw), exposure)
    manifest.extra_path_grants = grants
    state = DockerSandboxSessionState(
        manifest=manifest,
        image="unused",
        container_id="unused",
        snapshot=NoopSnapshot(id="fixture"),
    )
    client = DockerSandboxClient(SimpleNamespace())
    record = {"sandbox_state": client.serialize_session_state(state)}
    policy = SandboxPolicy.from_config({"manifest": raw, "mountCredentialExposure": exposure})
    kwargs = dict(
        record=record,
        client=client,
        options=DockerSandboxClientOptions(image="unused"),
        origin=tmp_path,
        policy=policy,
        authorize_read=authorize,
    )
    fresh, restored = await restore_inputs(
        **kwargs, data_root=tmp_path / "allowed", runtime_grants=grants
    )
    try:
        assert restored.manifest.extra_path_grants == grants
        assert await allows_create(restored.manifest)
    finally:
        fresh.cleanup()
    with pytest.raises(Exception, match="unrecognized host path grant"):
        await restore_inputs(**kwargs, data_root=tmp_path / "denied")
