"""Files attached to a message are kept where the model's file tools can read them."""

import base64
from pathlib import Path

import pytest

from koder_agent.web.server import MAX_ATTACHED_FILE_BYTES, _save_files


def _encoded(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_attached_files_are_saved_under_safe_names(_isolated_user_home):
    paths = _save_files(
        "2026-11-22T10:00:00.000",
        [
            {"name": "report final.pdf", "data": _encoded(b"%PDF-1.7")},
            {"name": "../../etc/passwd", "data": _encoded(b"x")},
            {"name": "数据.csv", "data": _encoded(b"a,b")},
        ],
    )

    uploads = _isolated_user_home / ".koder" / "web" / "uploads"
    assert [Path(path).name for path in paths] == ["report final.pdf", "passwd", "数据.csv"]
    assert all(uploads in Path(path).parents for path in paths)
    assert Path(paths[0]).read_bytes() == b"%PDF-1.7"
    assert len({Path(path).parent for path in paths}) == 3  # Same names never collide.


def test_attached_files_refuse_bad_data_and_oversized_files(_isolated_user_home):
    with pytest.raises(ValueError, match="base64"):
        _save_files("s", [{"name": "a.txt", "data": "not base64!"}])
    with pytest.raises(ValueError, match="20 MB"):
        _save_files(
            "s", [{"name": "big.bin", "data": _encoded(b"0" * (MAX_ATTACHED_FILE_BYTES + 1))}]
        )
    with pytest.raises(ValueError, match="name and base64"):
        _save_files("s", ["nope"])
    assert _save_files("s", []) == []
