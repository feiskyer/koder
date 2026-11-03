import pytest
from agents.extensions.sandbox.blaxel import BlaxelSandboxClientOptions
from agents.extensions.sandbox.daytona import DaytonaSandboxClientOptions
from agents.extensions.sandbox.e2b import E2BSandboxClientOptions
from agents.extensions.sandbox.vercel import VercelSandboxClientOptions
from agents.sandbox.sandboxes.docker import DockerSandboxClientOptions

from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.provider_options import build_options, redact_provider_environment


def options(cls, backend, data, **defaults):
    policy = SandboxPolicy.from_config({"enabled": True, "backend": backend, **data})
    return build_options(cls, defaults=defaults, policy=policy, backend=backend)


def test_daytona_nested_resources_and_preview_ports():
    value = options(
        DaytonaSandboxClientOptions,
        "daytona",
        {
            "clientOptions": {"resources": {"cpu": 2, "memory": 4}, "pause_on_exit": True},
            "exposedPorts": [8080],
        },
    )
    assert value.resources.cpu == 2
    assert value.resources.memory == 4
    assert value.pause_on_exit
    assert value.exposed_ports == (8080,)


def test_blaxel_dataclass_configuration():
    value = options(
        BlaxelSandboxClientOptions,
        "blaxel",
        {"clientOptions": {"region": "us-pdx-1", "memory": 4096}},
    )
    assert value.memory == 4096
    assert value.region == "us-pdx-1"


def test_docker_network_policy_cannot_be_overridden():
    with pytest.raises(ValueError, match="conflicts"):
        options(
            DockerSandboxClientOptions,
            "docker",
            {"clientOptions": {"network_mode": "host"}},
            image="python:3.13-slim",
        )


def test_e2b_network_policy_cannot_be_overridden():
    with pytest.raises(ValueError, match="conflicts"):
        options(
            E2BSandboxClientOptions,
            "e2b",
            {"clientOptions": {"allow_internet_access": True}},
            sandbox_type="e2b_code_interpreter",
        )


def test_vercel_allowlist_reaches_real_sdk_type():
    value = options(
        VercelSandboxClientOptions,
        "vercel",
        {
            "networkAccess": True,
            "allowedDomains": ["pypi.org"],
        },
    )
    assert value.network_policy.allow == ["pypi.org"]


def test_explicit_environment_reference_is_private(monkeypatch):
    monkeypatch.setenv("KODER_OPTIONS_TEST_SECRET", "synthetic-private-value")
    value = options(
        DaytonaSandboxClientOptions,
        "daytona",
        {"clientOptions": {"env_vars": {"REGISTRY_TOKEN": {"$env": "KODER_OPTIONS_TEST_SECRET"}}}},
    )
    assert value.env_vars == {"REGISTRY_TOKEN": "synthetic-private-value"}
    with pytest.raises(ValueError, match="unknown") as error:
        options(
            DaytonaSandboxClientOptions,
            "daytona",
            {"clientOptions": {"wrong_field": {"$env": "KODER_OPTIONS_TEST_SECRET"}}},
        )
    assert "synthetic-private-value" not in str(error.value)


@pytest.mark.parametrize(
    "option_field,state_field",
    [("env", "env"), ("envs", "base_envs"), ("env_vars", "base_env_vars")],
)
def test_provider_environment_references_are_not_saved(option_field, state_field):
    raw = {option_field: {"OPAQUE": {"$env": "SYNTHETIC_PROVIDER_VALUE"}}}
    state = {
        state_field: {
            "OPAQUE": "synthetic-private",
            "API_TOKEN": "synthetic-token",
            "PUBLIC": "yes",
        }
    }
    redact_provider_environment(state, raw)
    assert state[state_field] == {"PUBLIC": "yes"}
