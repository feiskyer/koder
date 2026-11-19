"""Prepared Quicksand images: index parsing, dependency closure and tamper checks."""

from __future__ import annotations

import dataclasses
import gzip
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from koder_agent.harness.sandbox.quicksand_images import (
    MANIFEST,
    ImagePreparationError,
    _digest_tree,
    parse_apkindex,
    resolve,
    verify_prepared_image,
)
from koder_agent.harness.sandbox.quicksand_sdk import localize_saved_layers

INDEX = """P:python3
V:3.12.16-r0
S:30000
D:so:libc.musl-aarch64.so.1 libpython3.12=3.12.16-r0
p:cmd:python3=3.12.16-r0

P:python3-libs
V:3.12.16-r0
p:libpython3.12=3.12.16-r0

P:python3-pycache-pyc0
V:3.12.16-r0
i:python3=3.12.16-r0 pyc

P:pyc
V:3.12.16-r0

P:musl
V:1.2.5-r0
p:so:libc.musl-aarch64.so.1=1
"""


def archive(text: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as bundle:
        data = text.encode()
        info = tarfile.TarInfo("APKINDEX")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue())


def test_index_parsing_and_dependency_closure_follow_apk():
    records = parse_apkindex(archive(INDEX), "main")
    assert {record["name"] for record in records} == {
        "python3",
        "python3-libs",
        "python3-pycache-pyc0",
        "pyc",
        "musl",
    }
    plan = resolve(records, {"musl"}, ["python3"])
    assert [record["name"] for record in plan] == ["python3", "python3-libs"]
    plan = resolve(records, {"musl"}, ["python3", "pyc"])
    names = [record["name"] for record in plan]
    assert "python3-pycache-pyc0" in names, "install_if companions must be fetched"
    with pytest.raises(ImagePreparationError, match="no Alpine package provides"):
        resolve(records, set(), ["missing-package"])


def test_prepared_images_fail_closed_on_any_change(tmp_path):
    image = tmp_path / "image"
    (image / "overlays").mkdir(parents=True)
    (image / "overlays" / "0.qcow2").write_bytes(b"layer")
    (image / "manifest.json").write_text("{}")
    manifest = {"format": 1, "files": _digest_tree(image)}
    (image / MANIFEST).write_text(json.dumps(manifest))
    for path in (image, image / "overlays", *image.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    assert verify_prepared_image(image)["format"] == 1
    (image / "overlays" / "0.qcow2").write_bytes(b"tampered")
    with pytest.raises(ImagePreparationError, match="SHA-256"):
        verify_prepared_image(image)
    (image / "overlays" / "0.qcow2").write_bytes(b"layer")
    (image / "overlays" / "0.qcow2").chmod(0o666)
    with pytest.raises(ImagePreparationError, match="writable"):
        verify_prepared_image(image)
    (image / "overlays" / "0.qcow2").chmod(0o644)
    os.symlink("/etc/passwd", image / "overlays" / "link")
    with pytest.raises(ImagePreparationError, match="symbolic links"):
        verify_prepared_image(image)


@dataclasses.dataclass(frozen=True)
class Image:
    name: str
    chain: tuple


def test_saved_layers_move_into_the_vm_directory(tmp_path):
    base, saved = tmp_path / "base.qcow2", tmp_path / "save" / "0.qcow2"
    saved.parent.mkdir()
    base.write_bytes(b"base")
    saved.write_bytes(b"prepared")
    directory = tmp_path / "vm"
    directory.mkdir()
    localized = localize_saved_layers(Image("alpine", (base, saved)), directory, object())
    assert localized.chain[0] == base and Path(localized.chain[1]).parent == directory
    assert Path(localized.chain[1]).read_bytes() == b"prepared"
    untouched = Image("alpine", (base,))
    assert localize_saved_layers(untouched, directory, object()) is untouched
