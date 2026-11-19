"""Prepared Quicksand images: stock Alpine plus python3 and bash, pinned by digest.

The VM keeps ``NetworkMode.NONE`` while it is prepared. The host fetches only
``GET`` requests below one Alpine release on ``dl-cdn.alpinelinux.org`` with
bounded sizes and no redirects; ``apk`` then installs from a local copy of the
signed index, so the guest's ``/etc/apk/keys`` verify every index signature and
package checksum. The saved image carries a manifest of SHA-256 digests that is
checked, together with ownership and permissions, before every boot.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import stat
import tarfile
from pathlib import Path

ALPINE_ORIGIN = "https://dl-cdn.alpinelinux.org"
REPOSITORIES = ("main", "community")
DEFAULT_PACKAGES = ("bash", "python3", "ca-certificates")
MANIFEST = "koder-quicksand-image.json"
_INDEX_LIMIT, _PACKAGE_LIMIT, _TOTAL_LIMIT = 16 << 20, 64 << 20, 384 << 20
_TOKEN = re.compile(r"^[!]?([^<>=~]+)")


class ImagePreparationError(RuntimeError):
    """The prepared image could not be built or no longer matches its manifest."""


def parse_apkindex(archive: bytes, repository: str) -> list[dict]:
    """Records of an ``APKINDEX.tar.gz`` (signature members are left to ``apk``)."""
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive))) as bundle:
        member = bundle.extractfile("APKINDEX")
        if member is None:
            raise ImagePreparationError("APKINDEX is missing from the index archive")
        text = member.read(_INDEX_LIMIT).decode("utf-8", "replace")
    records = []
    for block in text.split("\n\n"):
        fields: dict[str, list[str]] = {}
        for line in block.splitlines():
            key, separator, value = line.partition(":")
            if separator and len(key) == 1:
                fields.setdefault(key, []).append(value)
        if "P" in fields and "V" in fields:
            records.append(
                {
                    "name": fields["P"][0],
                    "version": fields["V"][0],
                    "size": int((fields.get("S") or ["0"])[0] or 0),
                    "depends": " ".join(fields.get("D", [])).split(),
                    "install_if": " ".join(fields.get("i", [])).split(),
                    "provides": [
                        _TOKEN.match(item).group(1)
                        for item in " ".join(fields.get("p", [])).split()
                        if _TOKEN.match(item)
                    ],
                    "repository": repository,
                }
            )
    return records


def resolve(records: list[dict], installed: set[str], requested) -> list[dict]:
    """Packages to fetch: the requested names and every unmet dependency."""
    by_name = {}
    providers: dict[str, list[dict]] = {}
    for record in records:
        by_name.setdefault(record["name"], record)
        for name in (record["name"], *record["provides"]):
            providers.setdefault(name, []).append(record)
    satisfied = set(installed)
    for name in installed:
        record = by_name.get(name)
        if record is not None:
            satisfied.update(record["provides"])
    chosen: dict[str, dict] = {}

    def require(tokens) -> None:
        pending = list(tokens)
        while pending:
            token = pending.pop()
            if token.startswith("!"):
                continue
            match = _TOKEN.match(token)
            name = match.group(1) if match else token
            if name in satisfied:
                continue
            candidates = providers.get(name)
            if not candidates:
                raise ImagePreparationError(f"no Alpine package provides {name}")
            record = candidates[0]
            satisfied.update((record["name"], *record["provides"]))
            chosen[record["name"]] = record
            pending.extend(record["depends"])

    require(requested)
    # apk also installs every package whose install_if conditions are all present.
    while True:
        added = [
            record
            for record in records
            if record["install_if"]
            and record["name"] not in satisfied
            and all(
                (_TOKEN.match(token).group(1) if _TOKEN.match(token) else token) in satisfied
                for token in record["install_if"]
            )
        ]
        if not added:
            return sorted(chosen.values(), key=lambda item: item["name"])
        for record in added:
            if record["name"] not in satisfied:
                require([record["name"]])


async def _fetch(client, path: str, limit: int) -> bytes:
    if not re.fullmatch(r"/alpine/v\d+\.\d+/(main|community)/[a-z0-9_]+/[A-Za-z0-9._+-]+", path):
        raise ImagePreparationError("refused an Alpine path outside the release repositories")
    async with client.stream("GET", ALPINE_ORIGIN + path) as response:
        if response.status_code != 200:
            raise ImagePreparationError(f"Alpine CDN returned HTTP {response.status_code}")
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data += chunk
            if len(data) > limit:
                raise ImagePreparationError("an Alpine download exceeded its size limit")
    return bytes(data)


def _digest_tree(root: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ImagePreparationError("prepared images must not contain symbolic links")
        if path.is_file() and path.name != MANIFEST:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            digests[path.relative_to(root).as_posix()] = digest.hexdigest()
    return digests


def verify_prepared_image(root: Path | str) -> dict:
    """Refuse a prepared image whose files, owner or permissions changed."""
    root = Path(root)
    manifest_path = root / MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ImagePreparationError("the prepared image has no readable manifest") from None
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ImagePreparationError("prepared images must not contain symbolic links")
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ImagePreparationError(
                "prepared image files must be owned by you and not group or world writable"
            )
    if manifest.get("format") != 1 or _digest_tree(root) != manifest.get("files"):
        raise ImagePreparationError("the prepared image no longer matches its SHA-256 manifest")
    return manifest


async def prepare_alpine_image(
    output: Path, *, packages=DEFAULT_PACKAGES, cpus: int = 2, memory_mib: int = 1024
) -> dict:
    """Build ``output`` (a new directory) from the stock Alpine Quicksand image."""
    import shlex
    import tempfile

    import httpx

    from .quicksand_sdk import (
        QuicksandSandboxClientOptions,
        new_vm,
        stop_vm,
        unwrap_output,
        wrap_command,
    )

    output = Path(output).resolve()
    if output.exists():
        raise ImagePreparationError(f"{output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    vm = new_vm(QuicksandSandboxClientOptions(image="alpine", cpus=cpus, memory_mib=memory_mib))

    async def run(argv, *, stdin=None, timeout=300):
        result = await vm.execute(
            wrap_command(argv), timeout=timeout, **({"stdin": stdin} if stdin is not None else {})
        )
        stdout, stderr = unwrap_output(result.stdout)
        if result.exit_code != 0:
            raise ImagePreparationError(
                f"guest step failed: {shlex.join(map(str, argv))[:120]}: "
                + stderr.decode("utf-8", "replace")[-300:]
            )
        return stdout.decode("utf-8", "replace")

    await vm.start()
    try:
        release = (await run(["cat", "/etc/alpine-release"])).strip()
        arch = (await run(["apk", "--print-arch"])).strip()
        installed = set((await run(["apk", "info"])).split())
        if not re.fullmatch(r"\d+\.\d+(\.\d+)?", release) or not re.fullmatch(r"[a-z0-9_]+", arch):
            raise ImagePreparationError("the base image is not a recognizable Alpine release")
        branch = "v" + ".".join(release.split(".")[:2])
        indexes, files, total = {}, {}, 0
        async with httpx.AsyncClient(
            timeout=60, follow_redirects=False, trust_env=False, http2=False
        ) as client:
            records = []
            for repository in REPOSITORIES:
                path = f"/alpine/{branch}/{repository}/{arch}/APKINDEX.tar.gz"
                indexes[repository] = await _fetch(client, path, _INDEX_LIMIT)
                records.extend(parse_apkindex(indexes[repository], repository))
            plan = resolve(records, installed, packages)
            for record in plan:
                name = f"{record['name']}-{record['version']}.apk"
                path = f"/alpine/{branch}/{record['repository']}/{arch}/{name}"
                data = await _fetch(client, path, _PACKAGE_LIMIT)
                total += len(data)
                if total > _TOTAL_LIMIT:
                    raise ImagePreparationError("the package set exceeds its total size limit")
                files[(record["repository"], name)] = data
        for repository, index in indexes.items():
            directory = f"/tmp/koder-repo/{repository}/{arch}"
            await run(["mkdir", "-p", directory])
            await run(
                ["sh", "-c", 'cat > "$1"', "put", f"{directory}/APKINDEX.tar.gz"], stdin=index
            )
        for (repository, name), data in files.items():
            target = f"/tmp/koder-repo/{repository}/{arch}/{name}"
            await run(["sh", "-c", 'cat > "$1"', "put", target], stdin=data)
        repositories = [
            argument
            for repository in REPOSITORIES
            for argument in ("--repository", f"/tmp/koder-repo/{repository}")
        ]
        await run(
            [
                "apk",
                "add",
                "--no-network",
                "--repositories-file",
                "/dev/null",
                *repositories,
                *packages,
            ],
            timeout=600,
        )
        await run(
            ["sh", "-c", "python3 -I -c 'import ssl, json' && bash -c true && command -v tar"]
        )
        await run(["rm", "-rf", "/tmp/koder-repo"])
        staging = Path(tempfile.mkdtemp(prefix="kq-prepare-", dir=output.parent))
        await vm.save("image", workspace=str(staging))
        saved = staging / "image"
    finally:
        await stop_vm(vm)
    saved.rename(output)
    staging.rmdir()
    for path in (output, *output.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    manifest = {
        "format": 1,
        "base": "alpine",
        "alpineRelease": release,
        "arch": arch,
        "packages": [f"{item['name']}-{item['version']}" for item in plan],
        "requested": list(packages),
        "files": _digest_tree(output),
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / MANIFEST).chmod(0o644)
    return manifest
