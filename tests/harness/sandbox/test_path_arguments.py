import pytest

from koder_agent.harness.sandbox.path_arguments import resolve_bound_argument


@pytest.mark.parametrize(
    "value,expected",
    [
        ("${PACKAGE}/tool.py", "/workspace/packages/a/tool.py"),
        ("--config=${PACKAGE}/config.json", "--config=/workspace/packages/a/config.json"),
        ("-o=${WORKSPACE}/outputs/result.txt", "-o=/workspace/outputs/result.txt"),
        ("print('literal\\n')", "print('literal\\n')"),
    ],
)
def test_only_declared_path_arguments_expand(value, expected):
    assert resolve_bound_argument(value, "/workspace/packages/a", "/workspace") == expected


@pytest.mark.parametrize(
    "value",
    [
        "${PACKAGE}/../other",
        "${WORKSPACE}/../../host",
        "prefix${PACKAGE}/x",
        "${HOME}/secret",
        "${PACKAGE}/x/${WORKSPACE}/x",
        "--config=${PACKAGE}/../other",
    ],
)
def test_ambiguous_or_escaping_arguments_are_rejected(value):
    with pytest.raises(ValueError):
        resolve_bound_argument(value, "/workspace/packages/a", "/workspace")
