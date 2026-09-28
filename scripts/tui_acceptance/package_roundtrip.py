#!/usr/bin/env python3
"""Bounded installed-wheel/Session roundtrip, NOT complete P5 acceptance.

Invoke this source helper with uv run and an already-provisioned pyte controller:
  uv run --no-project --no-env-file --no-config --offline --python CONTROLLER \
    python -I -B /SOURCE/scripts/tui_acceptance/package_roundtrip.py \
    --source-root /SOURCE --runtime-python /INSTALLED/bin/python \
    --current-wheel /current/koder-0.6.4-py3-none-any.whl \
    --rollback-wheel /older/koder-0.6.4-py3-none-any.whl --output-dir /OUTPUT

Optional --current-sha256/--rollback-sha256 pin externally reviewed builds.
Both builds must have the same static version, different SHA256s, and the current
build must match SOURCE. No builds, published-version rollback, existing install
targets, personal profiles, or default changes. Each installer lane owns a fresh
HOME/repo/SQLite, retained across current -> older (rollback) -> restored current.
Every phase is a real PTY, not print-mode emulation.

Dependency seeding may download binary distributions from public PyPI, constrained
to a fresh metadata-only snapshot of runtime-python. All caches/tool directories
are private; Python downloads, builds, credentials and user pip/uv config are off.
Metadata/provider children use -I -B -S. uv discovers a fresh empty bootstrap,
not the user's runtime; the explicit target interpreter then executes the child.
pip installs the selected wheel with --no-index --no-deps. The uv lane uses
uv tool install, never the user's UV_TOOL_DIR/BIN. No network/model sandbox is
claimed. Model requests use only the owned authenticated loopback fixture.

This module imports only stdlib at load time, including in its -I -S installed
launcher. Source helpers are loaded explicitly; the child CLI has no source path,
site startup hooks, user site, or PYTHONPATH. Full package hashes and import origin
are checked BEFORE importing any koder_agent module. Live acceptance requires
explicit scheduling by the caller; pure tests never install or launch the CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import dis
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import re
import select
import shutil
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import venv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MAX_COMMAND_BYTES = 1024 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_SESSION_BYTES = 2 * 1024 * 1024
MAX_VT_BYTES = 16 * 1024 * 1024
MAX_EXPORT_BYTES = 64 * 1024 * 1024
MAX_REQUESTS = 32
MAX_ITEMS = 64
COMMAND_SECONDS = 120
PHASE_SECONDS = 60
RUN_SECONDS = 1200
HELPERS = (
    "scripts/tui_acceptance/package_roundtrip.py",
    "scripts/tui_acceptance/measure.py",
    "scripts/tui_acceptance/reference_provider.py",
    "scripts/tmux_feature_scenarios.py",
    "scripts/verify_wheel.py",
)
PHASES = (
    ("current", "current"),
    ("older", "rollback"),
    ("restored", "current"),
)
# Builds from before the legacy renderer's removal still default to it and read
# KODER_UI; the current build ignores the variable. Only the rollback phase sets
# it, so every phase attests and observes the same next renderer.
ROLLBACK_ENVIRONMENT = {"KODER_UI": "next"}


class RoundtripError(RuntimeError):
    """Failed or unavailable evidence, never a partial acceptance."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RoundtripError("duplicate JSON key")
        result[key] = value
    return result


def loads(data):
    def invalid(_value):
        raise RoundtripError("non-finite JSON value")

    return json.loads(data, object_pairs_hook=_pairs, parse_constant=invalid)


def beneath(path: Path, root: Path, *, missing=False) -> None:
    """Lexical containment AND no substituted symlink component below the root."""
    if not path.is_absolute() or path == root or not path.is_relative_to(root):
        raise RoundtripError("path is not a strict child of the owned root")
    if ".." in path.parts or "." in path.parts or root.is_symlink():
        raise RoundtripError("unsafe owned path")
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise RoundtripError("symlink in owned path")
    if not missing and not path.exists():
        raise RoundtripError("owned path is missing")
    if not path.resolve().is_relative_to(root.resolve()):
        raise RoundtripError("resolved path escaped owned root")


def read_bytes(path: Path, limit: int, *, root: Path | None = None) -> bytes:
    if root is not None:
        beneath(path, root)
    if path.is_symlink():
        raise RoundtripError("regular file required, not a symlink")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise RoundtripError("regular-file size bound exceeded")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise RoundtripError("file grew beyond read bound")
        return data
    finally:
        os.close(fd)


def write_new(path: Path, data: bytes) -> None:
    """Exclusive, private files; no overwrite of earlier evidence."""
    with path.open("xb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(data)


def write_json(path: Path, value: Any) -> None:
    write_new(path, encoded(value))


def fallback_diagnostic(message: str) -> None:
    """Best effort only: a broken diagnostic sink must not replace the failure."""
    try:
        sys.stderr.write(message[:2047] + "\n")
        sys.stderr.flush()
    except BaseException:
        pass


def write_final_report(path: Path, result: dict, primary: BaseException | None) -> None:
    try:
        write_json(path, result)
    except BaseException as report_error:
        detail = f"report write failed: {type(report_error).__name__}: {str(report_error)[:400]}"
        if primary is not None:
            primary.add_note(detail)
        failure = primary if primary is not None else report_error
        fallback_diagnostic(
            f"Package roundtrip primary: {type(failure).__name__}: {str(failure)[:700]}\n"
            f"{detail}\nEvidence directory: {str(path.parent)[:700]}"
        )
        # Same exception instance, with its original traceback; never substitute
        # an ENOSPC/BrokenPipe for an earlier application error or cancellation.
        raise failure from None


class OwnedLab:
    """Only a newly created root, not a marker-based license to delete any path."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="koder-package-roundtrip-")).resolve()
        self.token = uuid.uuid4().hex
        info = self.root.stat()
        self.identity = (info.st_dev, info.st_ino)
        self.marker = self.root / ".package-roundtrip-owner"
        self.environments: set[Path] = set()
        self.removed = False
        try:
            write_new(self.marker, self.token.encode())
        except BaseException as original:
            try:
                shutil.rmtree(self.root)  # The just-created, never-published root.
            except BaseException as cleanup_error:
                original.add_note(f"new lab retained after marker failure: {cleanup_error}")
            raise

    def check(self) -> None:
        if self.removed or self.root.is_symlink():
            raise RoundtripError("owned lab was removed or replaced")
        info = self.root.stat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or (info.st_dev, info.st_ino) != self.identity
            or read_bytes(self.marker, 128, root=self.root) != self.token.encode()
        ):
            raise RoundtripError("owned lab identity changed")

    def path(self, relative: str, *, mkdir=False) -> Path:
        self.check()
        path = self.root / relative
        beneath(path, self.root, missing=True)
        if mkdir:
            path.mkdir(parents=True, exist_ok=False, mode=0o700)
        return path

    def register_environment(self, path: Path) -> None:
        self.check()
        beneath(path, self.root, missing=True)
        if path in self.environments or path.exists():
            raise RoundtripError("install target must be new, never an existing environment")
        self.environments.add(path)

    def install_target(self, path: Path, *, existing: bool) -> None:
        self.check()
        beneath(path, self.root, missing=not existing)
        if path not in self.environments:
            raise RoundtripError("unregistered install target")
        if existing:
            config = read_bytes(path / "pyvenv.cfg", 16384, root=self.root).decode()
            if not re.search(r"(?im)^include-system-site-packages\s*=\s*false\s*$", config):
                raise RoundtripError("install target must be an isolated owned virtualenv")
        elif path.exists():
            raise RoundtripError("fresh install target already exists")

    def remove(self) -> None:
        self.check()
        # self.root is the exact mkdtemp identity, never a caller-supplied target.
        shutil.rmtree(self.root)
        self.removed = True

    def authority(self) -> dict:
        self.check()
        return {"root": str(self.root), "token": self.token, "identity": list(self.identity)}


def manifest_authority(manifest: dict, manifest_path: Path) -> Path:
    """Child roles only accept the parent's fresh private lab; never delete here."""
    authority = manifest["authority"]
    root = Path(authority["root"])
    if (
        not root.is_absolute()
        or root.is_symlink()
        or not root.name.startswith("koder-package-roundtrip-")
    ):
        raise RoundtripError("child manifest lacks a private lab root")
    info = root.stat()
    token = authority["token"]
    if (
        not stat.S_ISDIR(info.st_mode)
        or [info.st_dev, info.st_ino] != authority["identity"]
        or not isinstance(token, str)
        or not re.fullmatch(r"[0-9a-f]{32}", token)
        or read_bytes(root / ".package-roundtrip-owner", 128, root=root) != token.encode()
    ):
        raise RoundtripError("child manifest lab identity differs")
    beneath(manifest_path, root)
    beneath(Path(os.environ.get("HOME", "")), root)
    beneath(Path.cwd().resolve(), root)
    if Path(manifest["source_root"]) != Path(__file__).resolve().parents[2]:
        raise RoundtripError("child helper source identity differs")
    return root


@dataclass(frozen=True)
class Options:
    source_root: Path
    runtime_python: Path
    current_wheel: Path
    rollback_wheel: Path
    output_dir: Path
    current_sha256: str | None = None
    rollback_sha256: str | None = None


def source_module(source: Path, relative: str, name: str):
    path = source / relative
    read_bytes(path, MAX_COMMAND_BYTES, root=source)
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    try:
        specification.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def validate_options(options: Options) -> None:
    if options.source_root != Path(__file__).resolve().parents[2]:
        raise RoundtripError("invoke the helper belonging to the requested source-root")
    for relative in (*HELPERS, "pyproject.toml", "koder_agent/cli.py"):
        read_bytes(options.source_root / relative, MAX_COMMAND_BYTES, root=options.source_root)
    if not options.runtime_python.is_file() or not os.access(options.runtime_python, os.X_OK):
        raise RoundtripError("runtime-python must be an existing executable")
    if options.output_dir.exists() and not options.output_dir.is_dir():
        raise RoundtripError("output-dir must be a directory")
    for value in (options.current_sha256, options.rollback_sha256):
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise RoundtripError("wheel SHA256 pins must be 64 lowercase hexadecimal digits")


def inspect_wheel(verifier, source: Path, path: Path, pin=None, *, current=False) -> dict:
    """Static validation before output creation, runtime inspection or installation."""
    project, packages, _floor = verifier.load_contract(source)
    if packages != ["koder_agent"] or project["scripts"] != {"koder": "koder_agent.cli:run"}:
        raise RoundtripError("unsupported package/entrypoint layout")
    if path.name != f"koder-{project['version']}-py3-none-any.whl":
        raise RoundtripError("wheel filename/version does not match the source contract")
    members, sha256 = verifier.read_archive(path)
    if pin is not None and sha256 != pin:
        raise RoundtripError("wheel SHA256 differs from the selected build")
    report = {"errors": []}
    verifier.check_metadata(members, source, project, report)
    if any(
        not name.startswith(("koder_agent/", f"koder-{project['version']}.dist-info/"))
        for name in members
    ):
        raise RoundtripError("unexpected top-level wheel payload")
    if current:
        checked = verifier.validate(path, source)
        report["errors"].extend(checked["errors"])
        if checked.get("sha256") != sha256:
            raise RoundtripError("wheel changed during static source validation")
    if report["errors"]:
        raise RoundtripError("invalid/stale wheel: " + "; ".join(report["errors"][:6]))
    files = {
        name: {"sha256": digest(data), "bytes": len(data)}
        for name, data in members.items()
        if name.startswith("koder_agent/")
    }
    if not {"koder_agent/__init__.py", "koder_agent/cli.py"} <= files.keys():
        raise RoundtripError("wheel lacks the application package")
    return {
        "path": str(path),
        "sha256": sha256,
        "version": project["version"],
        "requires_python": project["requires-python"],
        "package_files": files,
        "metadata_sha256": digest(members[f"koder-{project['version']}.dist-info/METADATA"]),
        "entrypoints_sha256": digest(
            members[f"koder-{project['version']}.dist-info/entry_points.txt"]
        ),
        "source_matched": current,
    }


def inspect_builds(options: Options) -> dict:
    validate_options(options)
    verifier = source_module(options.source_root, "scripts/verify_wheel.py", "_roundtrip_wheel")
    builds = {
        "current": inspect_wheel(
            verifier,
            options.source_root,
            options.current_wheel,
            options.current_sha256,
            current=True,
        ),
        "rollback": inspect_wheel(
            verifier, options.source_root, options.rollback_wheel, options.rollback_sha256
        ),
    }
    if builds["current"]["sha256"] == builds["rollback"]["sha256"]:
        raise RoundtripError("rollback must select a distinct SHA256, not the same version/build")
    return builds


def verify_package(site: Path, prefix: Path, build: dict, source: Path) -> dict:
    """No application imports. Match complete package inventory in both directions."""
    beneath(site, prefix)
    if site.name != "site-packages" or site.resolve().is_relative_to(source):
        raise RoundtripError("installed site-packages origin overlaps source")
    package = site / "koder_agent"
    beneath(package, prefix)
    actual = {}
    total = 0
    for directory, dirs, files in os.walk(package, followlinks=False):
        if any((Path(directory) / name).is_symlink() for name in dirs):
            raise RoundtripError("symlinked installed package directory")
        for name in files:
            path = Path(directory) / name
            data = read_bytes(path, 32 * 1024 * 1024, root=prefix)
            total += len(data)
            if len(actual) >= 10000 or total > 128 * 1024 * 1024:
                raise RoundtripError("installed package inventory bound exceeded")
            # --no-compile / -B keep this proof independent of stale bytecode.
            actual[path.relative_to(site).as_posix()] = {
                "bytes": len(data),
                "sha256": digest(data),
            }
    if not actual or actual != build["package_files"]:
        raise RoundtripError("installed package files differ from selected wheel")
    dist = site / f"koder-{build['version']}.dist-info"
    for name, key in (
        ("METADATA", "metadata_sha256"),
        ("entry_points.txt", "entrypoints_sha256"),
    ):
        if digest(read_bytes(dist / name, MAX_COMMAND_BYTES, root=prefix)) != build[key]:
            raise RoundtripError("installed distribution metadata differs from wheel")
    specifications = [
        importlib.machinery.PathFinder.find_spec("koder_agent", [str(site)]),
        importlib.machinery.PathFinder.find_spec("koder_agent.cli", [str(package)]),
    ]
    expected = [package / "__init__.py", package / "cli.py"]
    if any(
        spec is None
        or spec.origin is None
        or Path(spec.origin) != path
        or not isinstance(spec.loader, importlib.machinery.SourceFileLoader)
        for spec, path in zip(specifications, expected, strict=True)
    ):
        raise RoundtripError("application import origin is not the verified wheel")
    return {
        "wheel_sha256": build["sha256"],
        "matched_package_files": len(actual),
        "package_bytes": total,
        "origin": str(expected[1]),
        "site_packages": str(site),
        "verification_before_application_import": True,
    }


def runtime_snapshot(*, site: Path | None = None, prefix: Path | None = None) -> dict:
    packages = {}
    distributions = (
        importlib.metadata.distributions(path=[str(site)])
        if site is not None
        else importlib.metadata.distributions()
    )
    for dist in distributions:
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower()
        version = dist.version
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9.+!_-]*", version or ""
        ):
            raise RoundtripError("invalid runtime dependency metadata")
        if name in packages:
            raise RoundtripError("duplicate runtime distribution")
        packages[name] = version
    if any(name == "koder_agent" or name.startswith("koder_agent.") for name in sys.modules):
        raise RoundtripError("application imported before metadata/hash preflight")
    return {
        "executable": sys.executable,
        "prefix": str(prefix) if prefix is not None else sys.prefix,
        "base_prefix": sys.base_prefix,
        "python": list(sys.version_info[:3]),
        "implementation": sys.implementation.name,
        "packages": dict(sorted(packages.items())),
    }


def metadata_snapshot() -> dict:
    """Read this virtualenv's dist-info, without executing site or .pth hooks.

    On Python <=3.13, -S leaves sys.prefix at the base interpreter. Keep the
    selected bin/python spelling, validate pyvenv.cfg, and pass its site directory
    only to importlib.metadata; do not add it to the executable import path.
    """
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise RoundtripError("metadata child requires -I -B -S")
    executable = Path(sys.executable)
    if not executable.is_absolute() or executable.parent.name != "bin":
        raise RoundtripError("metadata child requires an explicit POSIX virtualenv interpreter")
    prefix = executable.parent.parent
    config = read_bytes(prefix / "pyvenv.cfg", 16384, root=prefix).decode()
    if not re.search(r"(?im)^include-system-site-packages\s*=\s*false\s*$", config):
        raise RoundtripError("metadata child refuses shared system-site-packages")
    site = (
        prefix
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    beneath(site, prefix)
    result = runtime_snapshot(site=site, prefix=prefix)
    result["metadata_probe"] = {
        "isolated": True,
        "site_startup_hooks": False,
        "dont_write_bytecode": True,
        "site_packages": str(site),
        "scope": "static selected-virtualenv distribution metadata",
    }
    return result


def dependency_pins(snapshot: dict) -> str:
    if not snapshot["packages"].get("koder"):
        raise RoundtripError("selected runtime contains no installed Koder")
    return "".join(
        f"{name}=={version}\n"
        for name, version in sorted(snapshot["packages"].items())
        if name != "koder"
    )


def check_dependencies(expected: dict, actual: dict, *, pip_bootstrap=False) -> None:
    if any(expected[key] != actual[key] for key in ("python", "implementation")):
        raise RoundtripError("installed interpreter differs from invocation snapshot")
    wanted = {k: v for k, v in expected["packages"].items() if k != "koder"}
    seen = {k: v for k, v in actual["packages"].items() if k != "koder"}
    if pip_bootstrap and "pip" not in wanted:
        seen.pop("pip", None)
    if wanted != seen:
        differences = []
        for label, names in (
            ("missing", wanted.keys() - seen.keys()),
            ("extra", seen.keys() - wanted.keys()),
            (
                "version_mismatch",
                {name for name in wanted.keys() & seen.keys() if wanted[name] != seen[name]},
            ),
        ):
            if names:
                # Names only, bounded and literal: no environment, locations,
                # credentials, whole metadata objects or arbitrary version text.
                shown = [re.sub(r"[^a-zA-Z0-9_.-]", "?", name)[:80] for name in sorted(names)[:8]]
                differences.append(f"{label}={','.join(shown)}" + ("..." if len(names) > 8 else ""))
        raise RoundtripError(
            "installed dependency versions differ from fresh runtime snapshot: "
            + "; ".join(differences)
        )


TURN_CHECKS = (
    "dispatch_returned",
    "scheduler_unerrored",
    "scheduler_uncancelled",
    "response_complete_returned",
    "next_input_wait",
    "working_indicator_idle",
    "renderer_idle",
)
UNFINISHED_VIEW = re.compile(
    r"esc to (?:interrupt|stop)|\bworking\b|\bcancelling\b|execution error:"
    r"|operation cancelled|initialization failed|execution unavailable"
    r"|please provide new instructions",
    re.IGNORECASE,
)


class SuccessfulTurnProbe:
    """Read-only main-thread call observation; no product function replacements.

    CPython's profile 'return' includes coroutine suspension. Only RETURN_VALUE /
    RETURN_CONST attest dispatch/completion return; YIELD_VALUE at the subsequent
    get_input attests waiting for input. Never infer either from persisted output.
    The relevant code filenames are the hash-verified installed wheel's files.
    Completion and input must share the actual Prompt and Host/UI-owner lifetime.
    """

    def __init__(self, package: Path, identity: dict, prompt: str, destination: Path):
        self.identity, self.prompt, self.destination = identity, prompt, destination
        self.dispatch_file = str(package / "harness/session_flow.py")
        self.input_file = str(package / "core/interactive.py")
        self.scheduler = self.dispatch_frame = None
        self.dispatch_returned = self.marked = self.done = False
        self.marked_owner = None
        self.response_sha256 = None  # Audit only; content proof remains Session/HTTP.
        self.yields = {}

    def _ui_binding(self, prompt):
        host = getattr(prompt, "_terminal_host", None)
        ui_owner = getattr(getattr(host, "state", None), "owner", None)
        identity = (
            getattr(ui_owner, "session_id", None),
            getattr(ui_owner, "epoch", None),
        )
        if (
            host is None
            or ui_owner is None
            or identity[0] != self.identity["session_id"]
            or not isinstance(identity[1], str)
            or not identity[1]
        ):
            raise RoundtripError("completion/input has no valid next UI owner")
        return prompt, host, ui_owner, identity

    def _same_marked_owner(self, binding):
        # Preserve references, not ids or equality: same-SID objects can compare
        # equal, and reading a retained mutable owner alone can hide epoch drift.
        return (
            self.marked_owner is not None
            and all(
                current is marked for current, marked in zip(binding[:3], self.marked_owner[:3])
            )
            and binding[3] == self.marked_owner[3]
        )

    def __call__(self, frame, event, value):
        if self.done or event != "return":
            return
        code = frame.f_code
        name = code.co_qualname
        if (name, code.co_filename) not in (
            ("_SchedulerState.dispatch_handle", self.dispatch_file),
            ("InteractivePrompt.mark_response_complete", self.input_file),
            ("InteractivePrompt.get_input", self.input_file),
        ):
            return
        try:
            instruction = dis.opname[code.co_code[frame.f_lasti]]
            normal_return = instruction in {"RETURN_VALUE", "RETURN_CONST"}
            owner = frame.f_locals.get("self")
            if name == "_SchedulerState.dispatch_handle":
                if frame.f_locals.get("prompt") != self.prompt:
                    return
                scheduler = getattr(owner, "_scheduler", None)
                if (
                    getattr(getattr(scheduler, "session", None), "session_id", None)
                    != self.identity["session_id"]
                ):
                    return
                if self.dispatch_frame is not None and self.dispatch_frame is not frame:
                    self.publish({}, error="duplicate matching dispatch")
                    return
                self.dispatch_frame, self.scheduler = frame, scheduler
                if normal_return and isinstance(value, str):
                    self.dispatch_returned = True
                    self.response_sha256 = digest(value.encode())
                return
            if (
                not self.dispatch_returned
                or getattr(owner, "session_id", None) != self.identity["session_id"]
            ):
                return
            if name == "InteractivePrompt.mark_response_complete":
                if not normal_return:
                    self.marked = False
                    return
                binding = self._ui_binding(owner)
                if self.marked_owner is not None and not self._same_marked_owner(binding):
                    self.publish({}, error="completion Prompt/Host/UI owner changed")
                    return
                self.marked_owner = binding
                self.marked = True
                return
            if code not in self.yields:
                instructions = list(dis.get_instructions(code))
                self.yields[code] = {
                    location.offset
                    for index, location in enumerate(instructions)
                    if location.opname == "YIELD_VALUE"
                    or (
                        location.opname == "RESUME"
                        and index
                        and instructions[index - 1].opname == "YIELD_VALUE"
                    )
                }
            # CPython 3.13 reports suspension at the following RESUME offset;
            # earlier runtimes report YIELD_VALUE itself. Neither is a return.
            if not self.marked or frame.f_lasti not in self.yields[code]:
                return
            if not self._same_marked_owner(self._ui_binding(owner)):
                self.publish(
                    {}, error="input wait does not belong to the completed Prompt/Host/UI owner"
                )
                return
            if not isinstance(value, asyncio.Future) or value.done():
                return
            indicator = getattr(
                sys.modules.get("koder_agent.core.working_indicator"), "working_indicator", None
            )
            host = getattr(owner, "_terminal_host", None)
            if host is None or value is not getattr(host, "_input_waiter", None) or value is None:
                return  # A history-flush/setup suspension is not the input wait.
            renderer_idle = (
                getattr(host, "active_stream", True) is None
                and getattr(host, "_operation_task", True) is None
                and getattr(host, "closed", True) is False
                and getattr(getattr(host, "state", None), "mode", None) == "idle"
                and getattr(host, "_input_waiter", None) is not None
                and not host._input_waiter.done()
            )
            self.publish(
                {
                    "dispatch_returned": True,
                    "scheduler_unerrored": getattr(self.scheduler, "_last_turn_errored", None)
                    is False,
                    "scheduler_uncancelled": getattr(self.scheduler, "_last_turn_cancelled", None)
                    is False,
                    "response_complete_returned": True,
                    "next_input_wait": getattr(owner, "_last_response_start_time", True) is None,
                    "working_indicator_idle": getattr(indicator, "is_active", None) is False,
                    "renderer_idle": bool(renderer_idle),
                }
            )
        except Exception as error:
            # Observation failure fails acceptance, without changing the product's
            # execution outcome or allowing an observer exception to replace it.
            self.publish({}, error=f"{type(error).__name__}: {str(error)[:256]}")

    def publish(self, checks: dict, *, error: str | None = None):
        self.done = True
        self.dispatch_frame = self.scheduler = self.marked_owner = None
        try:
            write_json(
                self.destination,
                {
                    **self.identity,
                    "stage": "successful_turn_idle",
                    "success": checks == dict.fromkeys(TURN_CHECKS, True) and error is None,
                    "checks": checks,
                    "response_sha256": self.response_sha256,
                    "error": error,
                    "observer": "CPython return/yield events; installed code, no function replacement",
                },
            )
        except Exception:
            # No receipt is a failure, not permission to manufacture success.
            pass


def checked_turn_receipt(path: Path, identity: dict) -> dict | None:
    if not path.exists():
        return None
    data = read_bytes(path, 16384, root=path.parent)
    if not data.endswith(b"\n"):
        return None  # Writer acquisition/partial publication is not a receipt.
    receipt = loads(data)
    if (
        not isinstance(receipt, dict)
        or any(receipt.get(key) != value for key, value in identity.items())
        or receipt.get("stage") != "successful_turn_idle"
        or receipt.get("success") is not True
        or receipt.get("checks") != dict.fromkeys(TURN_CHECKS, True)
        or not re.fullmatch(r"[0-9a-f]{64}", receipt.get("response_sha256", ""))
        or receipt.get("error") is not None
    ):
        raise RoundtripError(
            "successful-turn/idle receipt is missing, failed or belongs to another turn"
        )
    return receipt


def installed_launch(manifest_path: Path) -> None:
    """Executed by the selected environment's Python with -I -S, via uv run."""
    manifest = loads(read_bytes(manifest_path, 8 * MAX_COMMAND_BYTES))
    prefix = Path(manifest["prefix"])
    source = Path(manifest["source_root"])
    build = manifest["build"]
    if not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise RoundtripError("installed launcher requires -I -S -B")
    if "PYTHONPATH" in os.environ or any(
        name == "koder_agent" or name.startswith("koder_agent.") for name in sys.modules
    ):
        raise RoundtripError("source-origin leak or application imported before verification")
    root = manifest_authority(manifest, manifest_path)
    for path in (prefix, Path(build["path"]), Path(manifest["origin_path"])):
        beneath(path, root, missing=path == Path(manifest["origin_path"]))
    if Path(sys.executable).parent != prefix / "bin":
        raise RoundtripError("installed launcher interpreter is outside selected environment")
    config = read_bytes(prefix / "pyvenv.cfg", 16384, root=prefix).decode()
    if not re.search(r"(?im)^include-system-site-packages\s*=\s*false\s*$", config):
        raise RoundtripError("installed launcher refuses shared site-packages")
    for value in sys.path:
        if not value or Path(value).resolve().is_relative_to(source):
            raise RoundtripError("source-origin leak in startup sys.path")
    wheel_data = read_bytes(Path(build["path"]), 128 * 1024 * 1024)
    if digest(wheel_data) != build["sha256"]:
        raise RoundtripError("selected wheel changed before application launch")
    site = (
        prefix
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    origin = verify_package(site, prefix, build, source)
    # -S on Python <=3.13 has not applied pyvenv.cfg. Do not run .pth code while
    # enabling this one attested site-packages; no source/editable hooks allowed.
    sys.prefix = sys.exec_prefix = str(prefix)
    sys.path.insert(0, str(site))
    snapshot = runtime_snapshot()
    check_dependencies(manifest["runtime"], snapshot, pip_bootstrap=manifest["installer"] == "pip")
    if snapshot["packages"].get("koder") != build["version"]:
        raise RoundtripError("installed distribution version differs from selected wheel")
    origin.update(
        runtime=snapshot,
        pid=os.getpid(),
        run_id=manifest["run_id"],
        site_startup_hooks=False,
        sys_path=list(sys.path),
    )
    write_json(Path(manifest["origin_path"]), origin)
    # The only application import in the helper follows all verification gates.
    from koder_agent import cli

    if Path(cli.__file__) != Path(origin["origin"]):
        raise RoundtripError("application origin changed after preflight")
    sys.argv = ["koder", *manifest["cli_arguments"]]
    if sys.getprofile() is not None:
        raise RoundtripError("successful-turn observer refuses to replace an existing profiler")
    turn_path = Path(manifest["turn_path"])
    beneath(turn_path, root, missing=True)
    probe = SuccessfulTurnProbe(
        site / "koder_agent",
        {
            "run_id": manifest["run_id"],
            "session_id": manifest["session_id"],
            "runtime_python": sys.executable,
            "pid": os.getpid(),
            "wheel_sha256": build["sha256"],
            "prompt_sha256": digest(manifest["prompt"].encode()),
        },
        manifest["prompt"],
        turn_path,
    )
    sys.setprofile(probe)
    try:
        cli.run()
    finally:
        sys.setprofile(None)
        probe.dispatch_frame = probe.scheduler = probe.marked_owner = None


def content_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(part, dict)
        and part.get("type") in ("text", "input_text", "output_text")
        and isinstance(part.get("text"), str)
        for part in value
    ):
        return "".join(part["text"] for part in value)
    raise RoundtripError("unsupported text content in Session/request")


def history_events(items: list[dict], *, instructions=False) -> list[dict]:
    """Public Chat/Responses Session shapes, exact bodies and causal order.

    Only representation changes (text blocks, Chat's attached calls) are projected.
    Tool argument strings/result text are not substring-matched or reformatted.
    Raw rows and actual decoded HTTP bodies are exported alongside this projection.
    """
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        raise RoundtripError("history item bound/shape violated")
    if len(encoded(items)) > MAX_SESSION_BYTES:
        raise RoundtripError("history byte bound exceeded")
    events = []
    for item in items:
        if not isinstance(item, dict):
            raise RoundtripError("history item is not an object")
        role, kind = item.get("role"), item.get("type")
        if role in ("system", "developer") and instructions and not events:
            content_text(item.get("content"))
            continue
        if item.get("status") not in (None, "completed") or item.get("error") is not None:
            raise RoundtripError("incomplete/failed history item")
        if kind == "function_call" and role is None:
            calls = [{"id": item.get("call_id"), "type": "function", "function": item}]
        elif kind == "function_call_output" and role is None or role == "tool" and kind is None:
            call_id = item.get("call_id") if role is None else item.get("tool_call_id")
            output = item.get("output") if role is None else item.get("content")
            if (
                not isinstance(call_id, str)
                or not call_id
                or item.get("is_error", False) is not False
            ):
                raise RoundtripError("invalid tool result identity/status")
            events.append({"kind": "result", "call_id": call_id, "text": content_text(output)})
            continue
        elif role in ("user", "assistant") and kind in (None, "message"):
            calls = item.get("tool_calls", [])
            if not isinstance(calls, list):
                raise RoundtripError("invalid tool call list")
            call_container = role == "assistant" and kind is None and bool(calls)
            text = (
                ""
                if call_container and item.get("content") is None
                else content_text(item.get("content"))
            )
            if not call_container or text:
                # Empty standalone messages are still messages. Only Chat's
                # legitimate nonempty tool-call container can omit text.
                events.append({"kind": role, "text": text})
            if calls and role != "assistant":
                raise RoundtripError("tool call in non-assistant message")
        else:
            raise RoundtripError("unsupported history role/type")
        if not isinstance(calls, list):
            raise RoundtripError("invalid tool call list")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise RoundtripError("invalid function call")
            function, call_id = call.get("function"), call.get("id")
            if not isinstance(function, dict) or not isinstance(call_id, str) or not call_id:
                raise RoundtripError("invalid function call identity")
            arguments, name = function.get("arguments"), function.get("name")
            if not isinstance(arguments, str) or not isinstance(loads(arguments), dict):
                raise RoundtripError("function arguments must be an exact JSON object string")
            if not isinstance(name, str) or not name:
                raise RoundtripError("function name missing")
            events.append(
                {"kind": "call", "call_id": call_id, "name": name, "arguments": arguments}
            )
    return events


def request_events(body: dict) -> list[dict]:
    if not isinstance(body, dict) or "input" in body or body.get("previous_response_id"):
        raise RoundtripError("this bounded Koder journey requires full-history Chat requests")
    return history_events(body.get("messages"), instructions=True)


def reference_history(events: list[dict], reference, repo: Path, issued: dict) -> None:
    if [event["kind"] for event in events] != ["user", "assistant", "call", "result", "assistant"]:
        raise RoundtripError("missing, duplicate or reordered Session read pair")
    if events[0]["text"] not in (
        reference.MAIN_PROMPT,
        f"Context:\nWorking directory: {repo}\n\nUser request: {reference.MAIN_PROMPT}",
        # A structured first turn joins its Context block and task blocks.
        f"Context:\nWorking directory: {repo}\n\n{reference.MAIN_PROMPT}",
    ):
        raise RoundtripError("initial user body differs from the exact submitted prompt")
    if events[1]["text"] != "".join(reference.FIRST_CHUNKS) or events[4]["text"] != "".join(
        reference.FINAL_CHUNKS
    ):
        raise RoundtripError("assistant body differs; a marker is not body evidence")
    call, result = events[2:4]
    if (
        call["name"] != "read_file"
        or call["call_id"] != issued["call_id"]
        or loads(call["arguments"]) != issued["arguments"]
        or result["call_id"] != call["call_id"]
        or not reference._sample_proof("chat", result["text"])
    ):
        raise RoundtripError("Session read call/result differs from provider/sample proof")
    path = Path(issued["arguments"]["path"])
    beneath(path, repo, missing=True)  # Provider may already have removed its owned sample.


def exact_replay(body: dict, previous: list[dict], prompt: str) -> list[dict]:
    events = request_events(body)
    if events != [*previous, {"kind": "user", "text": prompt}]:
        raise RoundtripError("HTTP request lost, duplicated, changed or reordered Session history")
    if (
        sum(event["kind"] == "call" for event in events) != 1
        or sum(event["kind"] == "result" for event in events) != 1
    ):
        raise RoundtripError("HTTP request does not contain exactly one historical read pair")
    return events


def read_session(database: Path, root: Path, session_id: str) -> dict | None:
    if not database.exists():
        return None
    beneath(database, root)
    descriptor = os.open(database, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_EXPORT_BYTES:
            raise RoundtripError("Session database regular-file/size bound exceeded")
    finally:
        os.close(descriptor)
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.1)
    try:
        deadline = time.monotonic() + 1
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        # Refuse a substituted Session, not just a body marker in a different row.
        if (
            connection.execute("SELECT COUNT(DISTINCT session_id) FROM agent_messages").fetchone()[
                0
            ]
            > 1
        ):
            raise RoundtripError("unexpected additional Session in isolated database")
        count, size = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(message_data AS BLOB))),0) "
            "FROM agent_messages WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if count > MAX_ITEMS or size > MAX_SESSION_BYTES:
            raise RoundtripError("Session row/byte bound exceeded")
        rows = [
            {"id": row_id, "item": loads(data)}
            for row_id, data in connection.execute(
                "SELECT id,message_data FROM agent_messages WHERE session_id=? ORDER BY id",
                (session_id,),
            )
        ]
        return {
            "session_id": session_id,
            "rows": rows,
            "events": history_events([row["item"] for row in rows]),
            "json_bytes": size,
        }
    finally:
        connection.close()


def echo_answer(prompt: str) -> str:
    return f"echo: {prompt}"


def provider_type(reference):
    """Reuse reference_provider's bounded HTTP, SSE and cancellation ownership."""

    class RoundtripProvider(reference.ReferenceProvider):
        def __init__(self, spec):
            self.spec = spec
            self.directory = Path(spec["directory"])
            self.request_count = 0
            self.resumed = False
            super().__init__(
                sample_parent=Path(spec["repo"]),
                log_path=self.directory / "events.jsonl",
                delay=0.01,
                max_connections=MAX_REQUESTS,
                max_clients=4,
            )

        def _plan(self, protocol, body):
            self.request_count += 1
            if protocol != "chat" or self.request_count > MAX_REQUESTS:
                raise reference.ProtocolError(400, "bounded_chat_only")
            identity = f"{self.request_count:03d}"
            # This is the decoded body at the actual HTTP handler, never a
            # fabricated expected request. Headers/credentials are not exported.
            write_json(self.directory / f"{identity}.request.json", body)
            if self.spec["mode"] == "read":
                reply = super()._plan(protocol, body)
            else:
                events = request_events(body)
                users = [event["text"] for event in events if event["kind"] == "user"]
                if users and users[-1] == self.spec["prompt"]:
                    if self.resumed or body.get("stream") is not True:
                        raise reference.ProtocolError(409, "duplicate_or_nonstream_resume")
                    if reference._tool_choice(body) == "required":
                        raise reference.ProtocolError(400, "echo_never_issues_tools")
                    exact_replay(body, self.spec["previous"], self.spec["prompt"])
                    self.resumed = True
                    reply = reference.Reply(
                        "chat",
                        f"chatcmpl_roundtrip_{self.spec['nonce']}",
                        "resume",
                        (echo_answer(self.spec["prompt"]),),
                    )
                else:
                    _events, instructions = reference._history(protocol, body)
                    if not reference._AUXILIARY.search(instructions) and not (
                        users and reference._AUXILIARY.search(users[-1])
                    ):
                        raise reference.ProtocolError(400, "unexpected_resume_request")
                    reply = super()._plan(protocol, body)
            write_json(
                self.directory / f"{identity}.reply.json",
                {
                    "classification": reply.classification,
                    "text": "".join(reply.chunks),
                    "tool_issued": reply.call is not None,
                    "request_sha256": digest(encoded(body)),
                },
            )
            return reply

    return RoundtripProvider


async def serve_provider(spec_path: Path) -> None:
    spec = loads(read_bytes(spec_path, 4 * MAX_COMMAND_BYTES))
    root = manifest_authority(spec, spec_path)
    for key in ("directory", "repo", "ready"):
        beneath(Path(spec[key]), root, missing=key == "ready")
    reference = source_module(
        Path(spec["source_root"]), "scripts/tui_acceptance/reference_provider.py", "_roundtrip_ref"
    )
    fixture = provider_type(reference)(spec)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    originals = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            originals[signum] = signal.getsignal(signum)
            loop.add_signal_handler(signum, stopped.set)
        async with fixture:
            write_json(
                Path(spec["ready"]),
                {"base_url": fixture.base_url + "/v1", "sample_path": str(fixture.sample_path)},
            )
            await stopped.wait()
    finally:
        for signum, handler in originals.items():
            loop.remove_signal_handler(signum)
            signal.signal(signum, handler)


def provider_proof(directory: Path, previous: list[dict] | None, prompt: str) -> dict:
    """Verify actual captured requests AND completed provider deliveries after stop."""
    raw = read_bytes(directory / "events.jsonl", 128 * 1024, root=directory.parent)
    if not raw.endswith(b"\n"):
        raise RoundtripError("incomplete provider log")
    records = [loads(line) for line in raw.splitlines()]
    if (
        not records
        or len(records) > 256
        or records[0]["event"] != "started"
        or records[-1]["event"] != "closed"
        or sum(record["event"] == "started" for record in records) != 1
        or sum(record["event"] == "closed" for record in records) != 1
    ):
        raise RoundtripError("provider log lacks its complete owned lifetime")
    if any(
        record["event"]
        in (
            "rejected",
            "internal_error",
            "connection_aborted",
            "connection_cancelled",
            "log_write_failed",
            "log_records_dropped",
            "overload_rejected",
        )
        for record in records
    ):
        raise RoundtripError("provider rejected/aborted a request or lost evidence")
    requests = sorted(directory.glob("*.request.json"))
    replies = sorted(directory.glob("*.reply.json"))
    if not 1 <= len(requests) <= MAX_REQUESTS or [p.stem.split(".")[0] for p in requests] != [
        p.stem.split(".")[0] for p in replies
    ]:
        raise RoundtripError("provider has missing/orphan/unbounded request evidence")
    main, classifications = [], []
    for request, reply_path in zip(requests, replies, strict=True):
        data = read_bytes(request, MAX_REQUEST_BYTES, root=directory)
        body = loads(data)
        reply = loads(read_bytes(reply_path, MAX_COMMAND_BYTES, root=directory))
        if reply["request_sha256"] != digest(data):
            raise RoundtripError("provider request changed after capture")
        classifications.append(reply["classification"])
        if reply["classification"] != "auxiliary":
            main.append({"request": body, "reply": reply, "file": request.name})
    requests_logged = [record for record in records if record["event"] == "request"]
    if [record["classification"] for record in requests_logged] != classifications or any(
        record["protocol"] != "chat" for record in requests_logged
    ):
        raise RoundtripError("HTTP handler log and request files differ")
    sent = [record for record in records if record["event"] == "trace_sent"]
    issued = [record for record in records if record["event"] == "call_issued"]
    verified = [record for record in records if record["event"] == "result_verified"]
    finals = [record for record in records if record["event"] == "final_completed"]
    phases = ["start", "final"] if previous is None else ["resume"]
    if [item["reply"]["classification"] for item in main] != phases or [
        record["phase"] for record in sent
    ] != phases:
        raise RoundtripError("provider journey is missing, repeated or reordered")
    for item, record in zip(main, sent, strict=True):
        if record["text_sha256"] != digest(item["reply"]["text"].encode()) or record[
            "tool_steps"
        ] != int(item["reply"]["tool_issued"]):
            raise RoundtripError("completed provider body differs from reply evidence")
    if len(finals) != 1 or finals[0]["tool_used"] is not (previous is None):
        raise RoundtripError("provider did not complete the expected tool/echo journey")
    if previous is None:
        if len(issued) != 1 or len(verified) != 1:
            raise RoundtripError("one actual read call/result was not verified")
    else:
        if issued or verified or any(item["reply"]["tool_issued"] for item in main):
            raise RoundtripError("resume provider issued the original tool again")
        exact_replay(main[0]["request"], previous, prompt)
        if main[0]["reply"]["text"] != echo_answer(prompt):
            raise RoundtripError("resume response is not the exact simple echo")
    return {"main": main, "issued": issued, "verified": verified, "records": records}


class Cancellation:
    """Signal handlers only record; acquisition/cleanup never lose an owned handle."""

    def __init__(self):
        self.signum = None
        self.originals = {}

    def handle(self, signum, _frame):
        self.signum = self.signum or signum

    def check(self):
        if self.signum is not None:
            raise KeyboardInterrupt(f"received {signal.Signals(self.signum).name}")

    def __enter__(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            self.originals[signum] = signal.signal(signum, self.handle)
        return self

    def __exit__(self, *_exc):
        for signum, handler in self.originals.items():
            signal.signal(signum, handler)


class CappedWriter:
    def __init__(self, handle, limit):
        self.handle, self.limit, self.bytes = handle, limit, 0

    def write(self, data):
        if self.bytes + len(data) > self.limit:
            raise RoundtripError("capture byte bound exceeded; no partial pass")
        count = self.handle.write(data)
        if count != len(data):
            raise RoundtripError("incomplete capture write")
        self.bytes += count
        return count


def clean_environment(measure, options, root: Path, prefix: Path, uv: str):
    measurement = measure.Options(options.source_root, prefix / "bin/python", options.output_dir)
    env = measure.child_environment(measurement, root, str(prefix), uv)
    env.pop("PYTHONPATH", None)
    env.update(
        UV_CACHE_DIR=str(root / "cache/uv"),
        UV_TOOL_DIR=str(root / "tools"),
        UV_TOOL_BIN_DIR=str(root / "tool-bin"),
        UV_PYTHON_INSTALL_DIR=str(root / "python-downloads"),
        UV_LINK_MODE="copy",
        KODER_NO_UPDATE_CHECK="1",
        KODER_API_KEY="tui-reference-synthetic-only",
        KODER_MODEL="openai/tui-reference",
        KODER_SMALL_MODEL="openai/tui-reference",
        KODER_SMALL_MODEL_CONTEXT_WINDOW="128000",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
    )
    return measurement, env


def owned_install_command(
    lab: OwnedLab,
    uv: str,
    installer: str,
    prefix: Path,
    wheel: Path,
    constraints: Path,
    runtime_python: Path,
    environment: dict,
    python_command,
) -> list[str]:
    lab.check()
    lab.install_target(prefix, existing=installer == "pip" or prefix.exists())
    for path in (wheel, constraints):
        beneath(path, lab.root)
    if installer == "pip":
        return python_command(
            "-I",
            "-B",
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--force-reinstall",
            str(wheel),
        )
    if installer != "uv":
        raise RoundtripError("unknown installer")
    for key in ("UV_TOOL_DIR", "UV_TOOL_BIN_DIR", "UV_CACHE_DIR"):
        path = Path(environment[key])
        beneath(path, lab.root, missing=True)
    if prefix != Path(environment["UV_TOOL_DIR"]) / "koder":
        raise RoundtripError("uv tool target differs from registered owned prefix")
    return [
        uv,
        "tool",
        "install",
        "--no-config",
        "--no-build",
        "--no-sources",
        "--keyring-provider",
        "disabled",
        "--default-index",
        "https://pypi.org/simple",
        "--link-mode",
        "copy",
        "--python",
        str(runtime_python),
        "--with-requirements",
        str(constraints),
        "--constraints",
        str(constraints),
        "--reinstall-package",
        "koder",
        "--force",
        str(wheel),
    ]


def bootstrap_pip_lane(runner, options, uv: str, environment: dict, runtime: dict) -> dict:
    """Normalize ensurepip's setuptools ONLY in our fresh, otherwise empty pip lane.

    Python 3.11's ensurepip can seed setuptools in addition to pip. This is not
    an allowed parity extra: remove that one bootstrap package before dependency
    seeding only when the invocation's actual runtime did not request it.
    """
    prefix = runner.lab.root / "pip/install"
    lane = prefix.parent

    def guard():
        runner.lab.install_target(prefix, existing=True)
        if options.runtime_python != prefix / "bin/python":
            raise RoundtripError("pip bootstrap interpreter must be the fresh owned pip target")

    def snapshot():
        guard()
        value = loads(
            runner.capture(
                runner.python_command(
                    options,
                    uv,
                    "-I",
                    "-B",
                    "-S",
                    str(Path(__file__).resolve()),
                    "--_runtime-snapshot",
                ),
                lane / "repo",
                environment,
                timeout=10,
            )
        )
        if (
            value.get("prefix") != str(prefix)
            or value.get("executable") != str(options.runtime_python)
            or any(value.get(key) != runtime[key] for key in ("python", "implementation"))
            or value.get("metadata_probe", {}).get("site_packages")
            != str(
                prefix
                / "lib"
                / f"python{runtime['python'][0]}.{runtime['python'][1]}"
                / "site-packages"
            )
        ):
            raise RoundtripError("pip bootstrap metadata is not from the owned selected target")
        return value

    before = snapshot()
    if before["packages"]:
        raise RoundtripError("pip bootstrap requires a new empty target, not an existing install")
    guard()
    runner.capture(
        runner.python_command(options, uv, "-I", "-B", "-m", "ensurepip", "--default-pip"),
        lane / "repo",
        environment,
    )
    seeded = snapshot()
    if "pip" not in seeded["packages"] or set(seeded["packages"]) - {"pip", "setuptools"}:
        raise RoundtripError("unexpected package inventory after owned ensurepip bootstrap")
    normalized, removed = seeded, []
    if "setuptools" in seeded["packages"] and "setuptools" not in runtime["packages"]:
        guard()  # Recheck ownership immediately before the only permitted uninstall.
        runner.capture(
            runner.python_command(
                options, uv, "-I", "-B", "-m", "pip", "uninstall", "--yes", "setuptools"
            ),
            lane / "repo",
            environment,
        )
        normalized = snapshot()
        expected = {
            name: version for name, version in seeded["packages"].items() if name != "setuptools"
        }
        if normalized["packages"] != expected:
            raise RoundtripError(
                "owned setuptools normalization did not preserve the pip bootstrap"
            )
        removed = ["setuptools"]
    proof = {
        "prefix": str(prefix),
        "requested_setuptools": runtime["packages"].get("setuptools"),
        "removed": removed,
        "before": before,
        "ensurepip": seeded,
        "normalized": normalized,
    }
    write_json(runner.artifacts / "pip-bootstrap.json", proof)
    return proof


class Runner:
    def __init__(self, measure, lab, cancellation, artifacts, deadline):
        self.measure, self.lab, self.cancellation = measure, lab, cancellation
        self.artifacts, self.deadline = artifacts, deadline
        self.children = []
        self.commands = []
        self.cleanup_errors = []
        self.bootstrap_python = None

    def python_command(self, options, uv, *arguments):
        """uv selects only an owned empty interpreter, then execs the explicit one.

        uv's interpreter-discovery subprocess can execute site .pth hooks before
        the requested Python flags apply. Never use an unowned runtime as that
        discovery target. Creating this dependency-free bootstrap uses stdlib
        venv in this controller, without ensurepip or a Python subprocess.
        """
        if self.bootstrap_python is None:
            prefix = self.lab.path("uv-bootstrap")
            self.lab.register_environment(prefix)
            self.lab.install_target(prefix, existing=False)
            venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix)
            self.lab.install_target(prefix, existing=True)
            self.bootstrap_python = prefix / "bin/python"
        base = self.measure.python_command(
            replace(options, runtime_python=self.bootstrap_python), uv
        )
        if base[-1] != "python":
            raise RoundtripError("unexpected shared Python command layout")
        return [*base[:-1], str(options.runtime_python), *arguments]

    def remaining(self, maximum):
        self.cancellation.check()
        remaining = min(maximum, self.deadline - time.monotonic())
        if remaining <= 0:
            raise RoundtripError("roundtrip total deadline expired")
        return remaining

    def spawn(self, command, cwd, env, **kwargs):
        self.remaining(1)
        self.lab.check()
        beneath(cwd, self.lab.root)
        record = {
            "argv": list(command),
            "cwd": str(cwd),
            "environment": dict(env),
            "started_monotonic": time.monotonic(),
        }
        self.commands.append(record)
        # Signals record only, so append ownership before the next check raises.
        process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True, **kwargs)
        self.children.append(process)
        record["pid"] = process.pid
        return process, record

    def stop(self, process):
        self.measure.stop_owned(process)
        for record in self.commands:
            if record.get("pid") == process.pid:
                record["returncode"] = process.returncode
                record["owned_group_joined"] = True
        if process in self.children:
            self.children.remove(process)

    def capture(self, command, cwd, env, *, timeout=COMMAND_SECONDS) -> bytes:
        process = None
        original = None
        output = bytearray()
        try:
            process, record = self.spawn(
                command,
                cwd,
                env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            until = time.monotonic() + self.remaining(timeout)
            os.set_blocking(process.stdout.fileno(), False)
            while True:
                self.remaining(1)
                if time.monotonic() >= until:
                    raise RoundtripError("command deadline expired")
                readable, _, _ = select.select([process.stdout], [], [], 0.02)
                if not readable:
                    continue
                data = os.read(process.stdout.fileno(), 65536)
                if not data:
                    break
                if len(output) + len(data) > MAX_COMMAND_BYTES:
                    raise RoundtripError("command output bound exceeded")
                output.extend(data)
            process.wait(timeout=max(0.01, until - time.monotonic()))
            record["returncode"] = process.returncode
            if process.returncode:
                raise RoundtripError(f"owned command exited with status {process.returncode}")
            return bytes(output)
        except BaseException as error:
            original = error
            raise
        finally:
            if process is not None:
                record["output_sha256"] = digest(bytes(output))
                record["output_bytes"] = len(output)
                cleanup_error = None
                try:
                    self.stop(process)
                except BaseException as error:
                    self.cleanup_errors.append(f"{type(error).__name__}: {error}")
                    cleanup_error = error
                try:
                    write_new(
                        self.artifacts / f"command-{len(self.commands):03d}.txt", bytes(output)
                    )
                except BaseException as error:
                    self.cleanup_errors.append(f"capture: {type(error).__name__}: {error}")
                    cleanup_error = cleanup_error or error
                if cleanup_error is not None:
                    if original is not None:
                        original.add_note("owned command cleanup failed; lab retained")
                    else:
                        raise cleanup_error


def phase_lifetime_cleanup(
    runner: Runner, children: list, fds: list[int], handles: list
) -> list[str]:
    errors = []
    for process in reversed(children):
        try:
            runner.stop(process)
        except BaseException as error:
            errors.append(f"process: {type(error).__name__}: {error}")
    for fd in fds:
        try:
            os.close(fd)
        except OSError as error:
            errors.append(f"fd: {error}")
    for handle in handles:
        try:
            handle.close()
        except OSError as error:
            errors.append(f"capture: {error}")
    runner.cleanup_errors.extend(errors)
    return errors


def immutable_export(root: Path, target: Path) -> dict:
    """Known synthetic evidence only, after every writer/group has stopped."""
    inventory, total = {}, 0
    for relative in ("pip", "uv"):
        lane = root / relative
        if not lane.exists():
            continue
        for subtree in ("home", "phases"):
            directory = lane / subtree
            if not directory.exists():
                continue
            beneath(directory, root)
            for location, dirs, files in os.walk(directory, followlinks=False):
                if any((Path(location) / name).is_symlink() for name in dirs):
                    raise RoundtripError("symlinked export subtree")
                for name in sorted(files):
                    source = Path(location) / name
                    data = read_bytes(source, MAX_EXPORT_BYTES, root=root)
                    total += len(data)
                    if total > MAX_EXPORT_BYTES or len(inventory) >= 1024:
                        raise RoundtripError("export bound exceeded; retain lab")
                    key = source.relative_to(root).as_posix()
                    destination = target / key
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    write_new(destination, data)
                    inventory[key] = {"bytes": len(data), "sha256": digest(data)}
    write_json(target.parent / "export-manifest.json", inventory)
    return {"files": len(inventory), "bytes": total, "sha256": digest(encoded(inventory))}


def cleanup(runner: Runner, *, export=True) -> dict:
    phase_lifetime_cleanup(runner, list(runner.children), [], [])
    errors = list(runner.cleanup_errors)
    result = {"status": "retained", "root": str(runner.lab.root), "errors": errors}
    if not errors and export:
        try:
            runner.lab.check()
            result["export"] = immutable_export(runner.lab.root, runner.artifacts / "export")
        except BaseException as error:
            errors.append(f"export: {type(error).__name__}: {error}")
    if not errors:
        try:
            runner.lab.remove()
            result["status"] = "removed"
        except BaseException as error:
            errors.append(f"remove: {type(error).__name__}: {error}")
    return result


def provider_ready(path: Path) -> dict | None:
    if not path.exists():
        return None
    ready = loads(read_bytes(path, 16384))
    parsed = urlsplit(ready["base_url"])
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or not parsed.port
        or parsed.path != "/v1"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise RoundtripError("provider ready evidence is not an owned loopback URL")
    return ready


PAGER_FOOTER = "↑↓ scroll · g/G top/bottom · / search · {/} prev/next prompt · q close"


def pager_open(observer) -> bool:
    """Next's §11.3 details pager: a ``Transcript · N%`` title row and its key footer."""
    lines = observer.screen.display
    return (
        any(re.fullmatch(r"Transcript · \d+%", line.strip()) for line in lines)
        and PAGER_FOOTER in observer.text()
    )


def observe_transcript(observer, phase: Path, draft: str) -> dict:
    observer.write(draft.encode())
    observer.wait_for(
        lambda: observer.composer(draft, at_end=True), 5, "exact CJK draft before Transcript"
    )
    observer.write(b"\x0f")
    observer.wait_for(
        lambda: pager_open(observer) and "Stored conversation" in observer.text(),
        5,
        "restored Session Transcript",
    )
    # The pager opens at the newest block; the stored initial user is at the top.
    observer.write(b"g")
    observer.wait_for(
        lambda: (
            pager_open(observer)
            and any("TUI_REFERENCE_TRACE_V1" in line for line in observer.screen.display)
        ),
        5,
        "stored initial user at the top of the Transcript",
    )
    view = observer.screen.display.copy()
    # Record the actual bounded viewport, not a claim that every historical row
    # is visible or that Screen repaint is pixels. HTTP/SQLite prove full history.
    if not any("TUI_REFERENCE_TRACE_V1" in line for line in view):
        raise RoundtripError("Transcript did not show the stored initial user")
    write_json(phase / "transcript.json", {"rows": view, "draft": draft, "pixels": False})
    observer.write(b"\x1b")
    observer.wait_for(
        lambda: observer.composer(draft, at_end=True) and not pager_open(observer),
        5,
        "exact draft/caret restored from Transcript",
    )
    observer.write(b"\x01\x0b")
    observer.wait_for(lambda: observer.composer("", at_end=True), 5, "unsent draft cleared")
    return {
        "stored_user_visible": True,
        "draft_preserved": True,
        "pixel_or_full_history_claim": False,
    }


class TurnCompletion:
    """Successful finalized turn + stable persisted content + idle ready editor.

    Stability is judged on persisted content, not terminal byte silence: live
    chrome may repaint while the turn is already complete.
    """

    def __init__(self, answer: str):
        self.answer = answer
        self.previous_digest = None
        self.since = None
        self.last = {}

    def observe(self, snapshot, observer, now: float) -> bool:
        exact = (
            snapshot is not None
            and bool(snapshot["events"])
            and snapshot["events"][-1] == {"kind": "assistant", "text": self.answer}
        )
        ready = observer.operational_ready()
        empty = observer.composer("", at_end=True)
        receipt = getattr(observer, "successful_turn_receipt", None)
        success = (
            isinstance(receipt, dict)
            and receipt.get("stage") == "successful_turn_idle"
            and receipt.get("success") is True
            and receipt.get("checks") == dict.fromkeys(TURN_CHECKS, True)
        )
        idle_view = UNFINISHED_VIEW.search(observer.text()) is None
        self.last = {
            "exact_final": bool(exact),
            "operational_editor": ready,
            "empty_draft": empty,
            "successful_turn_idle": success,
            "no_busy_or_failure_view": idle_view,
        }
        if not (exact and ready and empty and success and idle_view):
            self.previous_digest = self.since = None
            return False
        current = digest(encoded(snapshot))
        if current != self.previous_digest:
            self.previous_digest, self.since = current, now
            return False
        return now - self.since >= 0.25


def run_phase(
    options,
    measure,
    reference,
    runner,
    uv,
    pyte,
    lane,
    prefix,
    installer,
    build,
    runtime,
    session_id,
    label,
    previous,
) -> dict:
    phase = lane / "phases" / label
    phase.mkdir(mode=0o700)
    provider_dir = phase / "provider"
    provider_dir.mkdir(mode=0o700)
    nonce = uuid.uuid4().hex
    prompt = reference.MAIN_PROMPT if previous is None else f"PACKAGE_ROUNDTRIP_RESUME {nonce}"
    spec = {
        "authority": runner.lab.authority(),
        "source_root": str(options.source_root),
        "repo": str(lane / "repo"),
        "directory": str(provider_dir),
        "ready": str(phase / "provider-ready.json"),
        "mode": "read" if previous is None else "echo",
        "nonce": nonce,
        "prompt": prompt,
        "previous": previous,
    }
    spec_path = phase / "provider-spec.json"
    write_json(spec_path, spec)
    app_options, env = clean_environment(measure, options, lane, prefix, uv)
    if label == "older":
        env.update(ROLLBACK_ENVIRONMENT)
    helper_options = replace(app_options, runtime_python=options.runtime_python)

    def helper_command(*args):
        return runner.python_command(helper_options, uv, *args)

    children, fds, handles = [], [], []
    result = {"label": label, "build_sha256": build["sha256"], "nonce": nonce}
    original = observer = snapshot = completion = None
    try:
        stderr = (phase / "provider.stderr").open("xb", buffering=0)
        handles.append(stderr)
        fixture, _record = runner.spawn(
            helper_command(
                "-I", "-B", "-S", str(Path(__file__).resolve()), "--_provider", str(spec_path)
            ),
            lane / "repo",
            env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
        children.append(fixture)
        until = time.monotonic() + runner.remaining(10)
        ready = None
        while time.monotonic() < until:
            runner.remaining(1)
            if fixture.poll() is not None:
                raise RoundtripError("provider exited before readiness")
            ready = provider_ready(Path(spec["ready"]))
            if ready is not None:
                break
            if (phase / "provider.stderr").stat().st_size > MAX_COMMAND_BYTES:
                raise RoundtripError("provider diagnostic bound exceeded")
            time.sleep(0.01)
        if ready is None:
            raise RoundtripError("provider readiness deadline expired")
        receipt_path = lane / "home" / f"first-frame-{nonce}.json"
        probe = measure.RendererProbe(
            lane / "home", receipt_path, nonce, measure.RENDERER, str(prefix / "bin/python")
        )
        env.update(
            KODER_BASE_URL=ready["base_url"],
            KODER_TUI_PROBE_PATH=str(receipt_path),
            KODER_TUI_RUN_ID=nonce,
        )
        manifest_path = phase / "launch.json"
        turn_path = phase / "successful-turn.json"
        write_json(
            manifest_path,
            {
                "authority": runner.lab.authority(),
                "source_root": str(options.source_root),
                "prefix": str(prefix),
                "build": build,
                "runtime": runtime,
                "installer": installer,
                "run_id": nonce,
                "origin_path": str(phase / "origin.json"),
                "turn_path": str(turn_path),
                "session_id": session_id,
                "prompt": prompt,
                "cli_arguments": [
                    "--teammate-mode",
                    "in-process",
                    "--session" if previous is None else "--resume",
                    session_id,
                ],
            },
        )
        master, slave = measure.pty.openpty()
        fds.extend((master, slave))
        measure.fcntl.ioctl(
            slave,
            measure.termios.TIOCSWINSZ,
            struct.pack("HHHH", measure.ROWS, measure.COLUMNS, 0, 0),
        )
        os.set_blocking(master, False)
        raw = (phase / "terminal.vt").open("xb", buffering=0)
        handles.append(raw)
        command = runner.python_command(
            app_options,
            uv,
            "-I",
            "-S",
            "-B",
            str(Path(__file__).resolve()),
            "--_installed-launch",
            str(manifest_path),
        )
        process, _record = runner.spawn(
            command, lane / "repo", env, stdin=slave, stdout=slave, stderr=slave
        )
        children.append(process)
        os.close(slave)
        fds.remove(slave)
        observer = measure.TerminalObserver(
            master, process, fixture, CappedWriter(raw, MAX_VT_BYTES), pyte
        )

        def wait(predicate, description, seconds=PHASE_SECONDS):
            def checked():
                runner.remaining(1)
                if (phase / "provider.stderr").stat().st_size > MAX_COMMAND_BYTES:
                    raise RoundtripError("provider diagnostic bound exceeded")
                return predicate()

            return observer.wait_for(checked, runner.remaining(seconds), description)

        def attested():
            receipt = measure.checked_receipt(probe, process)
            if receipt:
                observer.receipt = receipt
            return receipt is not None

        wait(attested, "actual installed-renderer first frame")
        measure.retain_receipt(probe, observer.receipt, phase / "first-frame.json")
        result["first_frame"] = observer.receipt
        origin = loads(read_bytes(phase / "origin.json", MAX_COMMAND_BYTES))
        if (
            origin["run_id"] != nonce
            or origin["wheel_sha256"] != build["sha256"]
            or origin["pid"] != observer.receipt["pid"]
        ):
            raise RoundtripError("installed-origin receipt differs from actual renderer process")
        result["origin"] = origin
        turn_identity = {
            "run_id": nonce,
            "session_id": session_id,
            "runtime_python": origin["runtime"]["executable"],
            "pid": origin["pid"],
            "wheel_sha256": build["sha256"],
            "prompt_sha256": digest(prompt.encode()),
        }
        wait(
            lambda: observer.operational_ready() and observer.composer("", at_end=True),
            "operational installed editor",
        )
        observer.write(prompt.encode())
        wait(lambda: observer.composer(prompt, at_end=True), "entire submitted prompt/caret", 5)
        observer.write(b"\r")
        last_read = 0.0
        expected_answer = (
            "".join(reference.FINAL_CHUNKS) if previous is None else echo_answer(prompt)
        )
        completion = TurnCompletion(expected_answer)

        def persisted():
            nonlocal snapshot, last_read
            if time.monotonic() - last_read < 0.1:
                return False
            last_read = time.monotonic()
            try:
                snapshot = read_session(lane / "home/.koder/koder.db", lane, session_id)
            except sqlite3.OperationalError:
                return False  # Startup/schema acquisition is bounded by this phase.
            observer.successful_turn_receipt = checked_turn_receipt(turn_path, turn_identity)
            return completion.observe(snapshot, observer, time.monotonic())

        wait(persisted, "exact Session final and operational empty editor")
        write_json(phase / "session.json", snapshot)
        result["session"] = snapshot
        result["successful_turn"] = observer.successful_turn_receipt
        if previous is not None and snapshot["events"] != [
            *previous,
            {"kind": "user", "text": prompt},
            {"kind": "assistant", "text": expected_answer},
        ]:
            raise RoundtripError("resumed Session changed, duplicated or reordered prior items")
        if label == "restored":
            result["transcript"] = observe_transcript(observer, phase, "保留 roundtrip draft")
        write_json(phase / "viewport.json", {"rows": observer.screen.display, "pixels": False})
        result["observer"] = observer.overhead
        result["raw_vt_bytes"] = observer.raw.bytes
    except BaseException as error:
        original = error
        raise
    finally:
        if original is not None and observer is not None:
            try:
                write_json(
                    phase / "failure-observation.json",
                    {
                        "last_completion_check": completion.last if completion else None,
                        "session": snapshot,
                        "rows": observer.screen.display,
                        "last_vt_output_age_seconds": time.monotonic() - observer.last_output,
                        "observer": observer.overhead,
                    },
                )
            except BaseException as error:
                original.add_note(f"failure observation could not be saved: {error}")
        errors = phase_lifetime_cleanup(runner, children, fds, handles)
        if errors:
            if original is not None:
                original.add_note("phase cleanup failed; lab retained: " + "; ".join(errors))
            else:
                raise RoundtripError("phase cleanup failed; lab retained")
    # All writers are stopped; do not trust a pre-stop partial provider log.
    proof = provider_proof(provider_dir, previous, prompt)
    if previous is None:
        reference_history(snapshot["events"], reference, lane / "repo", proof["issued"][0])
        if (
            request_events(proof["main"][0]["request"]) != snapshot["events"][:1]
            or request_events(proof["main"][1]["request"]) != snapshot["events"][:-1]
        ):
            raise RoundtripError("initial actual HTTP history differs from persisted Session")
    stopped = read_session(lane / "home/.koder/koder.db", lane, session_id)
    if stopped != snapshot:
        raise RoundtripError("Session changed after acknowledged turn and owned process stop")
    if checked_turn_receipt(turn_path, turn_identity) != result["successful_turn"]:
        raise RoundtripError("successful-turn receipt changed after process stop")
    result["provider"] = proof
    write_json(phase / "proof.json", result)
    return result


def make_lane(lab: OwnedLab, name: str) -> Path:
    lane = lab.path(name, mkdir=True)
    for directory in (
        "home",
        "config",
        "cache",
        "data",
        "tmp",
        "repo",
        "phases",
        "tools",
        "tool-bin",
    ):
        lab.path(f"{name}/{directory}", mkdir=True)
    # Deliberately no AGENTS.md: reference_provider only permits exact cwd context.
    return lane


def run_roundtrip(options: Options) -> tuple[int, Path]:
    builds = inspect_builds(options)  # No subprocess/install/root allocation before this.
    measure = source_module(
        options.source_root, "scripts/tui_acceptance/measure.py", "_roundtrip_measure"
    )
    reference = source_module(
        options.source_root, "scripts/tui_acceptance/reference_provider.py", "_roundtrip_reference"
    )
    if os.name != "posix" or sys.platform != "darwin":
        raise RoundtripError("only the existing macOS POSIX PTY observer is supported")
    uv = shutil.which("uv")
    if not uv:
        raise RoundtripError("uv is required")
    pyte = measure.load_pyte()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = options.output_dir / f"package-roundtrip-{uuid.uuid4().hex}"
    artifacts.mkdir(mode=0o700)
    result = {
        "status": "incomplete",
        "acceptance": False,
        "p5_acceptance": False,
        "source_root": str(options.source_root),
        "controller": {
            "python": sys.executable,
            "pyte": importlib.metadata.version("pyte"),
            "wcwidth": importlib.metadata.version("wcwidth"),
            "argv": list(sys.orig_argv),
        },
        "builds": builds,
        "lanes": [],
        "limits": {
            "total_seconds": RUN_SECONDS,
            "command_seconds": COMMAND_SECONDS,
            "phase_wait_seconds": PHASE_SECONDS,
            "command_bytes": MAX_COMMAND_BYTES,
            "phase_vt_bytes": MAX_VT_BYTES,
            "export_bytes": MAX_EXPORT_BYTES,
        },
        "capability_limits": [
            "Not complete P5, release, timing, minimum-Python, pixel, native GUI or IME acceptance.",
            "Two same-version local builds identified by SHA256, not published-version rollback.",
            "Metadata-constrained binary dependency seeding may use public PyPI; no builds or Python downloads.",
            "Fresh allowlisted profiles and loopback model fixture, not an OS/network sandbox.",
            "No .pth/site-startup hooks; CLI imports only the verified installed site-packages.",
            "HTTP proof is actual decoded request JSON, not headers/raw socket bytes or reconstructed input.",
            "Session projection preserves exact text/arguments/call IDs and ordering; raw SQLite rows are also exported.",
            "Completion additionally requires observed installed dispatch/completion returns and next-input suspension with successful scheduler/idle renderer state; main-thread profiling is not performance evidence.",
            "Transcript proof covers a bounded VT viewport and draft/caret, not every painted historical row.",
            "Only owned process groups are joined; arbitrary daemonized descendants are outside this bounded workload.",
            "Exclusive exports plus SHA256 manifest, not tamper-proof storage or signed build provenance.",
        ],
    }
    lab = OwnedLab()
    code = 1
    primary_error = None
    with Cancellation() as cancellation:
        runner = Runner(measure, lab, cancellation, artifacts, time.monotonic() + RUN_SECONDS)
        try:
            helpers_before = {
                name: digest(read_bytes(options.source_root / name, MAX_COMMAND_BYTES))
                for name in HELPERS
            }
            result["source_helpers_before"] = helpers_before
            lane_probe = make_lane(lab, "probe")
            probe_options, probe_env = clean_environment(
                measure, options, lane_probe, options.runtime_python.parent.parent, uv
            )
            probe_options = replace(probe_options, runtime_python=options.runtime_python)
            snapshot_command = runner.python_command(
                probe_options,
                uv,
                "-I",
                "-B",
                "-S",
                str(Path(__file__).resolve()),
                "--_runtime-snapshot",
            )
            runtime = loads(
                runner.capture(snapshot_command, lane_probe / "repo", probe_env, timeout=10)
            )
            if not measure._same_runtime_python(runtime["executable"], str(options.runtime_python)):
                raise RoundtripError("metadata came from a different selected runtime")
            constraints = lab.path("runtime-constraints.txt")
            write_new(constraints, dependency_pins(runtime).encode())
            write_json(artifacts / "runtime-before.json", runtime)
            write_new(
                artifacts / "runtime-constraints.txt", read_bytes(constraints, MAX_COMMAND_BYTES)
            )
            result["runtime"] = runtime
            # Give uv's installers an owned, same-interpreter seed to inspect.
            # Its creation executes the real runtime only with -I -B -S, via
            # the safe bootstrap route; the user's site hooks are never run.
            seed_prefix = lab.path("install-python")
            lab.register_environment(seed_prefix)
            lab.install_target(seed_prefix, existing=False)
            runner.capture(
                runner.python_command(
                    probe_options,
                    uv,
                    "-I",
                    "-B",
                    "-S",
                    "-m",
                    "venv",
                    "--without-pip",
                    "--symlinks",
                    str(seed_prefix),
                ),
                lane_probe / "repo",
                probe_env,
            )
            lab.install_target(seed_prefix, existing=True)
            install_python = seed_prefix / "bin/python"
            owned_builds = {}
            for name, build in builds.items():
                directory = lab.path(f"wheels/{name}", mkdir=True)
                path = directory / Path(build["path"]).name
                data = read_bytes(Path(build["path"]), 128 * 1024 * 1024)
                if digest(data) != build["sha256"]:
                    raise RoundtripError("selected wheel changed after preflight")
                write_new(path, data)
                owned_builds[name] = {**build, "path": str(path)}
            for installer in ("pip", "uv"):
                lane = make_lane(lab, installer)
                prefix = lane / ("install" if installer == "pip" else "tools/koder")
                lab.register_environment(prefix)
                _opts, install_env = clean_environment(measure, options, lane, seed_prefix, uv)
                install_env.pop(
                    "UV_OFFLINE", None
                )  # Only binary, exact-pin public dependency seeding.
                if installer == "pip":
                    lab.install_target(prefix, existing=False)
                    runner.capture(
                        [
                            uv,
                            "venv",
                            "--no-config",
                            "--no-project",
                            "--offline",
                            "--no-python-downloads",
                            "--python",
                            str(install_python),
                            str(prefix),
                        ],
                        lane / "repo",
                        install_env,
                    )
                    lab.install_target(prefix, existing=True)
                    env_options, seeded_env = clean_environment(measure, options, lane, prefix, uv)
                    result["pip_bootstrap"] = bootstrap_pip_lane(
                        runner, env_options, uv, seeded_env, runtime
                    )
                    runner.capture(
                        [
                            uv,
                            "pip",
                            "install",
                            "--no-config",
                            "--no-build",
                            "--keyring-provider",
                            "disabled",
                            "--default-index",
                            "https://pypi.org/simple",
                            "--link-mode",
                            "copy",
                            "--python",
                            str(prefix / "bin/python"),
                            "--requirements",
                            str(constraints),
                            "--constraints",
                            str(constraints),
                        ],
                        lane / "repo",
                        install_env,
                    )
                previous, selected = None, None
                lane_result = {
                    "installer": installer,
                    "session_id": f"roundtrip-{uuid.uuid4().hex}",
                    "phases": [],
                }
                result["lanes"].append(lane_result)
                for label, selected_build in PHASES:
                    result["active_phase"] = {"installer": installer, "label": label}
                    build = owned_builds[selected_build]
                    app_options, app_env = clean_environment(measure, options, lane, prefix, uv)
                    if selected != selected_build:
                        command = owned_install_command(
                            lab,
                            uv,
                            installer,
                            prefix,
                            Path(build["path"]),
                            constraints,
                            install_python,
                            install_env,
                            lambda *args, current_options=app_options: runner.python_command(
                                current_options, uv, *args
                            ),
                        )
                        runner.capture(
                            command, lane / "repo", app_env if installer == "pip" else install_env
                        )
                        selected = selected_build
                    phase = run_phase(
                        options,
                        measure,
                        reference,
                        runner,
                        uv,
                        pyte,
                        lane,
                        prefix,
                        installer,
                        build,
                        runtime,
                        lane_result["session_id"],
                        label,
                        previous,
                    )
                    lane_result["phases"].append(phase)
                    previous = phase["session"]["events"]
                nonces = [phase["first_frame"]["run_id"] for phase in lane_result["phases"]]
                if len(set(nonces)) != len(PHASES):
                    raise RoundtripError("first-frame nonce was reused across app lifetimes")
            after = loads(
                runner.capture(snapshot_command, lane_probe / "repo", probe_env, timeout=10)
            )
            write_json(artifacts / "runtime-after.json", after)
            if after != runtime:
                raise RoundtripError("user runtime metadata changed during the roundtrip")
            if builds != inspect_builds(options):
                raise RoundtripError("source/wheel build identity changed during the roundtrip")
            helpers_after = {
                name: digest(read_bytes(options.source_root / name, MAX_COMMAND_BYTES))
                for name in HELPERS
            }
            if helpers_before != helpers_after:
                raise RoundtripError("source helper changed during the roundtrip")
            result["source_helpers"] = helpers_before
            result["runtime_unchanged"] = True
            code = 0
        except BaseException as error:
            primary_error = error
            result["failure"] = {
                "type": type(error).__name__,
                "reason": str(error),
                "notes": getattr(error, "__notes__", []),
            }
            code = 130 if isinstance(error, KeyboardInterrupt) else 1
        finally:
            try:
                result["source_helpers_after"] = {
                    name: digest(read_bytes(options.source_root / name, MAX_COMMAND_BYTES))
                    for name in HELPERS
                }
                result["source_helpers_unchanged"] = (
                    result.get("source_helpers_before") == result["source_helpers_after"]
                )
                if not result["source_helpers_unchanged"]:
                    code = code or 1
            except BaseException as error:
                result["source_helpers_after_error"] = str(error)
                code = code or 1
            result["cleanup"] = cleanup(runner)
            result["commands"] = runner.commands
            if result["cleanup"]["status"] != "removed":
                code = code or 1
            if cancellation.signum is not None:
                result["signal"] = signal.Signals(cancellation.signum).name
                code = 128 + cancellation.signum
            result["status"] = "bounded_roundtrip_pass" if code == 0 else "failed"
            result["bounded_roundtrip_pass"] = code == 0
            write_final_report(artifacts / "report.json", result, primary_error)
    return code, artifacts


def parse_args(argv=None) -> Options:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("source-root", "runtime-python", "current-wheel", "rollback-wheel", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("current-sha256", "rollback-sha256"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args(argv)
    return Options(
        args.source_root.expanduser().resolve(),
        args.runtime_python.expanduser().absolute(),
        args.current_wheel.expanduser().absolute(),
        args.rollback_wheel.expanduser().absolute(),
        args.output_dir.expanduser().absolute(),
        args.current_sha256,
        args.rollback_sha256,
    )


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--_runtime-snapshot"]:
        print(json.dumps(metadata_snapshot()))
        return 0
    if len(argv) == 2 and argv[0] == "--_installed-launch":
        installed_launch(Path(argv[1]))
        return 0
    if len(argv) == 2 and argv[0] == "--_provider":
        asyncio.run(serve_provider(Path(argv[1])))
        return 0
    try:
        code, artifacts = run_roundtrip(parse_args(argv))
    except (OSError, ValueError, RoundtripError) as error:
        fallback_diagnostic(
            f"Package roundtrip failed: {type(error).__name__}: {str(error)[:1000]}"
        )
        return 1
    print(f"Bounded package/Session report (not P5): {artifacts / 'report.json'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
