"""Old companion data is inert and survives unrelated config updates."""

import pytest
import yaml

from koder_agent.harness.config.schema import HarnessRuntimeConfig
from koder_agent.harness.config.service import RuntimeConfigService


@pytest.mark.parametrize(
    "old_value",
    [
        {"name": "Legacy", "personality": "curious", "hatched_at": 123},
        {"old": "unrecognized format"},
        None,
    ],
)
def test_old_fields_are_ignored_and_preserved_on_unrelated_save(tmp_path, old_value):
    path = tmp_path / "config.yaml"
    old = {"companion": old_value, "companion_muted": True}
    path.write_text(yaml.safe_dump({"harness": {**old, "brief_mode_enabled": False}}))
    before = path.read_bytes()
    service = RuntimeConfigService(path)
    config = service.load()
    assert path.read_bytes() == before
    assert not hasattr(config.harness, "companion")
    assert not {"companion", "companion_muted"} & HarnessRuntimeConfig.model_fields.keys()
    config.harness.brief_mode_enabled = True
    service.save(config)
    saved = yaml.safe_load(path.read_text())["harness"]
    assert saved["brief_mode_enabled"] is True
    assert {key: saved[key] for key in old} == old


def test_fresh_config_does_not_create_retired_fields(tmp_path):
    path = tmp_path / "config.yaml"
    service = RuntimeConfigService(path)
    service.save(service.load())
    assert not {"companion", "companion_muted"} & yaml.safe_load(path.read_text())["harness"].keys()
