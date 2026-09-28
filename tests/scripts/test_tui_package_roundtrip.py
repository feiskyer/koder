"""Focused synthetic contracts; no CLI, SDK, package install or live listener.

Can also run outside pytest's repository conftest:
  uv run --no-project --no-env-file --no-config --offline --python RUNTIME \
    python -I -B -m unittest discover -s tests/scripts -p test_tui_package_roundtrip.py
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import sqlite3
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import ExitStack, closing, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_roundtrip_under_test", ROOT / "scripts/tui_acceptance/package_roundtrip.py"
)
helper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = helper
SPEC.loader.exec_module(helper)
verifier = helper.source_module(ROOT, "scripts/verify_wheel.py", "_roundtrip_test_verifier")
reference = helper.source_module(
    ROOT, "scripts/tui_acceptance/reference_provider.py", "_roundtrip_test_reference"
)


def successful_turn():
    return {
        "stage": "successful_turn_idle",
        "success": True,
        "checks": dict.fromkeys(helper.TURN_CHECKS, True),
    }


def wheel_fixture(root: Path, *, code=b"def run(): pass\n") -> tuple[Path, Path, dict]:
    source = root / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname="koder"\nversion="0.6.4"\nrequires-python=">=3.11"\n'
        '[project.scripts]\nkoder="koder_agent.cli:run"\n'
        '[build-system]\nbuild-backend="hatchling.build"\n'
        '[tool.hatch.build.targets.wheel]\npackages=["koder_agent"]\n'
    )
    members = {
        "koder_agent/__init__.py": b"raise AssertionError('must not import this fixture')\n",
        "koder_agent/cli.py": code,
        "koder_agent/data/model_prices_and_context_window.json": b"{}\n",
        "koder_agent/harness/skills/bundled_skills/test.md": b"# Controlled fixture\n",
        "koder-0.6.4.dist-info/METADATA": (
            b"Metadata-Version: 2.4\nName: koder\nVersion: 0.6.4\nRequires-Python: >=3.11\n\n"
        ),
        "koder-0.6.4.dist-info/WHEEL": (
            b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n\n"
        ),
        "koder-0.6.4.dist-info/entry_points.txt": b"[console_scripts]\nkoder = koder_agent.cli:run\n",
    }
    for name, data in members.items():
        if name.startswith("koder_agent/"):
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    wheel = root / "koder-0.6.4-py3-none-any.whl"
    write_wheel(wheel, members)
    return source, wheel, members


def write_wheel(path: Path, members: dict) -> None:
    members = dict(members)
    record_name = "koder-0.6.4.dist-info/RECORD"
    members.pop(record_name, None)
    record = ""
    for name, data in members.items():
        sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        record += f"{name},sha256={sha},{len(data)}\n"
    members[record_name] = (record + f"{record_name},,\n").encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def stored_items(repo: Path) -> list[dict]:
    arguments = json.dumps(
        {
            "path": str(repo / "tui-reference-test/reference-sample.txt"),
            "offset": None,
            "limit": None,
        }
    )
    return [
        {"role": "user", "content": reference.MAIN_PROMPT},
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "".join(reference.FIRST_CHUNKS)}],
        },
        {
            "type": "function_call",
            "call_id": "call_reference_chat",
            "name": "read_file",
            "arguments": arguments,
        },
        {
            "type": "function_call_output",
            "call_id": "call_reference_chat",
            "output": "\n".join(
                f"{i}|{line}" for i, line in enumerate(reference.SAMPLE_TEXT.splitlines(), 1)
            ),
        },
        {
            "role": "assistant",
            "content": [{"type": "output_text", "text": "".join(reference.FINAL_CHUNKS)}],
        },
    ]


def chat_items(items: list[dict]) -> list[dict]:
    result = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            result[-1]["tool_calls"] = [
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
            ]
        elif kind == "function_call_output":
            result.append(
                {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]}
            )
        else:
            result.append({"role": item["role"], "content": helper.content_text(item["content"])})
    return result


def http_body(items, prompt="resume"):
    return {
        "model": "tui-reference",
        "stream": True,
        "tool_choice": "auto",
        "messages": [
            {"role": "system", "content": "Synthetic application instructions."},
            *chat_items(items),
            {"role": "user", "content": prompt},
        ],
    }


class TempCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="roundtrip-unit-")
        self.root = Path(self.temporary.name).resolve()
        self.addCleanup(self.temporary.cleanup)

    def lab(self):
        lab = helper.OwnedLab()
        self.addCleanup(lambda: None if lab.removed else lab.remove())
        return lab

    def build(self):
        source, wheel, members = wheel_fixture(self.root)
        build = helper.inspect_wheel(verifier, source, wheel, current=True)
        return source, wheel, members, build


class WheelTests(TempCase):
    def test_valid_static_wheel_checks_all_assets_without_importing_application(self):
        source, wheel, members, build = self.build()
        self.assertEqual(build["sha256"], helper.digest(wheel.read_bytes()))
        self.assertEqual(len(build["package_files"]), 4)
        self.assertIn(
            "koder_agent/data/model_prices_and_context_window.json", build["package_files"]
        )
        self.assertTrue(build["source_matched"])

    def test_same_version_older_build_is_distinguished_by_hash_not_version(self):
        source, wheel, members, current = self.build()
        members["koder_agent/cli.py"] = b"def run(): return 'older'\n"
        write_wheel(wheel, members)
        older = helper.inspect_wheel(verifier, source, wheel)
        self.assertEqual(current["version"], older["version"])
        self.assertNotEqual(current["sha256"], older["sha256"])
        with self.assertRaisesRegex(helper.RoundtripError, "stale"):
            helper.inspect_wheel(verifier, source, wheel, current=True)

    def test_mismatched_pinned_hash_fails(self):
        source, wheel, _members, _build = self.build()
        with self.assertRaisesRegex(helper.RoundtripError, "SHA256"):
            helper.inspect_wheel(verifier, source, wheel, "0" * 64)

    def test_stale_current_source_is_rejected(self):
        source, wheel, _members, _build = self.build()
        (source / "koder_agent/cli.py").write_text("def run(): return 'new'\n")
        with self.assertRaisesRegex(helper.RoundtripError, "stale"):
            helper.inspect_wheel(verifier, source, wheel, current=True)

    def test_filename_and_metadata_must_match(self):
        source, wheel, members, _build = self.build()
        members["koder-0.6.4.dist-info/METADATA"] = members[
            "koder-0.6.4.dist-info/METADATA"
        ].replace(b"Version: 0.6.4", b"Version: 0.6.3")
        write_wheel(wheel, members)
        with self.assertRaisesRegex(helper.RoundtripError, "metadata|METADATA"):
            helper.inspect_wheel(verifier, source, wheel)
        wrong = wheel.with_name("other-0.6.4-py3-none-any.whl")
        wrong.write_bytes(wheel.read_bytes())
        with self.assertRaisesRegex(helper.RoundtripError, "filename"):
            helper.inspect_wheel(verifier, source, wrong)

    def test_symlink_wheel_and_traversal_archive_fail_before_install(self):
        source, wheel, members, _build = self.build()
        alias = self.root / "alias"
        alias.mkdir()
        linked = alias / wheel.name
        linked.symlink_to(wheel)
        with self.assertRaises(verifier.ValidationError):
            helper.inspect_wheel(verifier, source, linked)
        members["../outside.py"] = b"bad"
        write_wheel(wheel, members)
        with self.assertRaises(verifier.ValidationError):
            helper.inspect_wheel(verifier, source, wheel)

    def test_root_pth_or_unknown_payload_is_never_an_accepted_wheel(self):
        source, wheel, members, _build = self.build()
        members["injection.pth"] = b"import koder_agent\n"
        write_wheel(wheel, members)
        with self.assertRaisesRegex(helper.RoundtripError, "top-level"):
            helper.inspect_wheel(verifier, source, wheel)

    def test_corrupt_record_and_duplicate_archive_entries_are_rejected(self):
        source, wheel, _members, _build = self.build()
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("unrecorded.txt", b"changed")
        with self.assertRaises(helper.RoundtripError):
            helper.inspect_wheel(verifier, source, wheel)

    def test_static_preflight_precedes_any_runtime_or_install_side_effect(self):
        options = helper.Options(
            ROOT,
            Path(sys.executable),
            self.root / "missing.whl",
            self.root / "other.whl",
            self.root / "output",
        )
        with (
            patch.object(helper, "OwnedLab") as lab,
            patch.object(helper.subprocess, "Popen") as process,
        ):
            with self.assertRaises(Exception):
                helper.run_roundtrip(options)
        lab.assert_not_called()
        process.assert_not_called()
        self.assertFalse(options.output_dir.exists())

    def test_identical_builds_cannot_masquerade_as_rollback(self):
        options = helper.Options(
            ROOT, Path(sys.executable), self.root / "one", self.root / "two", self.root / "output"
        )
        with (
            patch.object(helper, "validate_options"),
            patch.object(helper, "source_module"),
            patch.object(helper, "inspect_wheel", return_value={"sha256": "same"}),
        ):
            with self.assertRaisesRegex(helper.RoundtripError, "distinct"):
                helper.inspect_builds(options)

    def test_all_five_identity_flags_are_required_and_interpreter_alias_is_kept(self):
        options = [
            "--source-root",
            str(ROOT),
            "--runtime-python",
            str(self.root / "env/bin/python"),
            "--current-wheel",
            str(self.root / "current.whl"),
            "--rollback-wheel",
            str(self.root / "old.whl"),
            "--output-dir",
            str(self.root / "out"),
        ]
        self.assertEqual(helper.parse_args(options).runtime_python, self.root / "env/bin/python")
        for index in range(0, len(options), 2):
            with (
                self.subTest(flag=options[index]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                helper.parse_args(options[:index] + options[index + 2 :])


class OwnershipTests(TempCase):
    def test_child_manifest_requires_same_owned_root_home_cwd_and_source(self):
        lab = self.lab()
        lane = helper.make_lane(lab, "pip")
        path = lane / "phases/manifest.json"
        path.write_text("{}")
        manifest = {"authority": lab.authority(), "source_root": str(ROOT)}
        with (
            patch.dict(os.environ, {"HOME": str(lane / "home")}),
            patch.object(helper.Path, "cwd", return_value=lane / "repo"),
        ):
            self.assertEqual(helper.manifest_authority(manifest, path), lab.root)
            with self.assertRaises(helper.RoundtripError):
                helper.manifest_authority(manifest, self.root / "external.json")
            with patch.dict(os.environ, {"HOME": str(self.root)}):
                with self.assertRaises(helper.RoundtripError):
                    helper.manifest_authority(manifest, path)

    def test_only_created_lab_and_registered_fresh_environment_are_allowed(self):
        lab = self.lab()
        own = lab.path("pip/install")
        lab.register_environment(own)
        lab.install_target(own, existing=False)
        for external in (self.root, Path("/"), Path.home(), ROOT, lab.root):
            with self.subTest(external=external), self.assertRaises(helper.RoundtripError):
                lab.register_environment(external)
        with self.assertRaisesRegex(helper.RoundtripError, "unregistered"):
            lab.install_target(lab.path("other"), existing=False)

    def test_arbitrary_existing_venv_cannot_be_registered(self):
        lab = self.lab()
        env = lab.path("external", mkdir=True)
        (env / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        with self.assertRaisesRegex(helper.RoundtripError, "new"):
            lab.register_environment(env)

    def test_shared_site_packages_and_symlink_target_fail(self):
        lab = self.lab()
        env = lab.path("env")
        lab.register_environment(env)
        env.mkdir()
        (env / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
        with self.assertRaisesRegex(helper.RoundtripError, "isolated"):
            lab.install_target(env, existing=True)
        alias = lab.path("escape")
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(helper.RoundtripError, "symlink"):
            lab.register_environment(alias / "new")

    def test_parent_traversal_does_not_gain_ownership(self):
        lab = self.lab()
        with self.assertRaises(helper.RoundtripError):
            lab.path("../not-owned")

    def test_wrong_marker_prevents_recursive_cleanup(self):
        lab = self.lab()
        lab.marker.write_text("forged")
        try:
            with patch.object(helper.shutil, "rmtree") as removal:
                with self.assertRaisesRegex(helper.RoundtripError, "identity"):
                    lab.remove()
            removal.assert_not_called()
        finally:
            lab.marker.write_text(lab.token)

    def test_replaced_root_inode_prevents_cleanup_even_with_copied_marker(self):
        lab = self.lab()
        root = lab.root
        saved = root.with_name(root.name + "-saved")
        root.rename(saved)
        root.mkdir()
        (root / lab.marker.name).write_text(lab.token)
        try:
            with patch.object(helper.shutil, "rmtree") as removal:
                with self.assertRaisesRegex(helper.RoundtripError, "identity"):
                    lab.remove()
            removal.assert_not_called()
        finally:
            (root / lab.marker.name).unlink()
            root.rmdir()
            saved.rename(root)

    def setup_install(self, installer):
        lab = self.lab()
        lane = helper.make_lane(lab, installer)
        prefix = lane / ("install" if installer == "pip" else "tools/koder")
        lab.register_environment(prefix)
        if installer == "pip":
            prefix.mkdir()
            (prefix / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        wheel = lab.path("wheel.whl")
        constraints = lab.path("constraints.txt")
        wheel.write_text("command generation fixture, never installed")
        constraints.write_text("example==1.2.3\n")
        environment = {
            "UV_TOOL_DIR": str(lane / "tools"),
            "UV_TOOL_BIN_DIR": str(lane / "tool-bin"),
            "UV_CACHE_DIR": str(lane / "cache/uv"),
        }
        return lab, prefix, wheel, constraints, environment

    def test_pip_installs_only_owned_environment_with_no_index_no_deps(self):
        lab, prefix, wheel, pins, env = self.setup_install("pip")
        command = helper.owned_install_command(
            lab,
            "/uv",
            "pip",
            prefix,
            wheel,
            pins,
            Path("/runtime/bin/python"),
            env,
            lambda *args: ["/uv", "run", "--python", str(prefix / "bin/python"), "python", *args],
        )
        self.assertIn("--no-index", command)
        self.assertIn("--no-deps", command)
        self.assertIn("--no-compile", command)
        self.assertEqual(command[-1], str(wheel))
        self.assertEqual(command[command.index("-m") + 1], "pip")

    def test_uv_tool_force_can_only_target_owned_uv_directories(self):
        lab, prefix, wheel, pins, env = self.setup_install("uv")
        arguments = (lab, "/uv", "uv", prefix, wheel, pins, Path("/runtime/bin/python"))
        command = helper.owned_install_command(*arguments, env, Mock())
        self.assertEqual(command[:3], ["/uv", "tool", "install"])
        self.assertIn("--constraints", command)
        self.assertIn("--with-requirements", command)
        self.assertIn("--reinstall-package", command)
        for key in env:
            with self.subTest(key=key), self.assertRaises(helper.RoundtripError):
                helper.owned_install_command(*arguments, {**env, key: str(self.root)}, Mock())

    def test_unknown_installer_and_unowned_wheel_are_rejected(self):
        lab, prefix, wheel, pins, env = self.setup_install("pip")
        with self.assertRaises(helper.RoundtripError):
            helper.owned_install_command(
                lab, "/uv", "pip", self.root, wheel, pins, Path("/runtime"), env, Mock()
            )
        with self.assertRaises(helper.RoundtripError):
            helper.owned_install_command(
                lab,
                "/uv",
                "pip",
                prefix,
                self.root / "external",
                pins,
                Path("/runtime"),
                env,
                Mock(),
            )


class InstalledOriginTests(TempCase):
    def installation(self):
        source, wheel, members, build = self.build()
        prefix = self.root / "installed"
        site = prefix / "lib/python3.13/site-packages"
        site.mkdir(parents=True)
        for name, data in members.items():
            target = site / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return source, wheel, build, prefix, site

    def test_package_and_assets_verified_before_any_app_import(self):
        source, _wheel, build, prefix, site = self.installation()
        before = {name for name in sys.modules if name.startswith("koder_agent")}
        result = helper.verify_package(site, prefix, build, source)
        self.assertEqual(result["matched_package_files"], 4)
        self.assertTrue(result["verification_before_application_import"])
        self.assertEqual(before, {name for name in sys.modules if name.startswith("koder_agent")})

    def test_changed_asset_is_not_hidden_by_matching_cli_hash(self):
        source, _wheel, build, prefix, site = self.installation()
        (site / "koder_agent/data/model_prices_and_context_window.json").write_text(
            '{"wrong":true}'
        )
        with self.assertRaisesRegex(helper.RoundtripError, "files differ"):
            helper.verify_package(site, prefix, build, source)

    def test_stale_extra_files_and_bytecode_are_rejected_bidirectionally(self):
        source, _wheel, build, prefix, site = self.installation()
        for relative in ("old.py", "__pycache__/cli.cpython-313.pyc"):
            target = site / "koder_agent" / relative
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(b"stale")
            try:
                with (
                    self.subTest(relative=relative),
                    self.assertRaisesRegex(helper.RoundtripError, "files differ"),
                ):
                    helper.verify_package(site, prefix, build, source)
            finally:
                target.unlink()

    def test_missing_file_and_metadata_mismatch_fail(self):
        source, _wheel, build, prefix, site = self.installation()
        metadata = site / "koder-0.6.4.dist-info/METADATA"
        metadata.write_bytes(metadata.read_bytes() + b"changed")
        with self.assertRaisesRegex(helper.RoundtripError, "metadata"):
            helper.verify_package(site, prefix, build, source)
        (site / "koder_agent/cli.py").unlink()
        with self.assertRaisesRegex(helper.RoundtripError, "files differ"):
            helper.verify_package(site, prefix, build, source)

    def test_external_or_source_site_and_symlinked_package_are_rejected(self):
        source, _wheel, build, prefix, site = self.installation()
        with self.assertRaises(helper.RoundtripError):
            helper.verify_package(site, source, build, source)
        with self.assertRaisesRegex(helper.RoundtripError, "overlaps source"):
            helper.verify_package(site, prefix, build, prefix)
        alias = site / "koder_agent/alias"
        alias.symlink_to(source, target_is_directory=True)
        with self.assertRaisesRegex(helper.RoundtripError, "symlink"):
            helper.verify_package(site, prefix, build, source)

    def test_forged_import_origin_fails_without_importing_it(self):
        source, _wheel, build, prefix, site = self.installation()
        with patch.object(
            helper.importlib.machinery.PathFinder,
            "find_spec",
            return_value=SimpleNamespace(
                origin=str(source / "koder_agent/cli.py"),
                loader=None,
            ),
        ):
            with self.assertRaisesRegex(helper.RoundtripError, "import origin"):
                helper.verify_package(site, prefix, build, source)

    def test_installed_launcher_rejects_pythonpath_before_wheel_or_app_access(self):
        manifest = self.root / "launch.json"
        manifest.write_text(
            json.dumps({"prefix": "/owned/install", "source_root": str(ROOT), "build": {}})
        )
        with (
            patch.object(helper.sys, "flags", SimpleNamespace(isolated=True, no_site=True)),
            patch.object(helper.sys, "dont_write_bytecode", True),
            patch.dict(os.environ, {"PYTHONPATH": str(ROOT)}),
        ):
            with self.assertRaisesRegex(helper.RoundtripError, "source-origin leak"):
                helper.installed_launch(manifest)

    def test_installed_launcher_requires_isolated_no_site_startup(self):
        manifest = self.root / "launch.json"
        manifest.write_text(
            json.dumps({"prefix": "/owned/install", "source_root": str(ROOT), "build": {}})
        )
        with patch.object(helper.sys, "flags", SimpleNamespace(isolated=True, no_site=False)):
            with self.assertRaisesRegex(helper.RoundtripError, "-I -S"):
                helper.installed_launch(manifest)


class HistoryTests(TempCase):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.items = stored_items(self.repo)
        self.events = helper.history_events(self.items)
        self.issued = {
            "call_id": "call_reference_chat",
            "arguments": json.loads(self.items[2]["arguments"]),
        }

    def test_exact_session_chat_projection_and_reference_body(self):
        helper.reference_history(self.events, reference, self.repo, self.issued)
        self.assertEqual(
            helper.request_events(http_body(self.items)),
            self.events + [{"kind": "user", "text": "resume"}],
        )

    def test_read_pair_missing_duplicated_or_reordered_always_fails(self):
        variants = (
            self.events[:2] + self.events[3:],
            self.events[:3] + self.events[4:],
            self.events[:3] + [self.events[2]] + self.events[3:],
            self.events[:2] + [self.events[3], self.events[2]] + self.events[4:],
            self.events[1:] + self.events[:1],
            self.events + self.events,
        )
        for events in variants:
            with (
                self.subTest(events=events),
                self.assertRaisesRegex(helper.RoundtripError, "missing|duplicate|reordered"),
            ):
                helper.reference_history(events, reference, self.repo, self.issued)

    def test_false_assistant_or_tool_marker_cannot_donate_body_evidence(self):
        for index, text in (
            (4, "# Reference result\nwrong body"),
            (4, "".join(reference.FINAL_CHUNKS) + " extra"),
            (3, "a marker: REFERENCE_SAMPLE_V1"),
            (3, reference.SAMPLE_TEXT + "extra"),
            (1, "I will inspect a different file."),
        ):
            events = copy.deepcopy(self.events)
            events[index]["text"] = text
            with self.subTest(index=index, text=text), self.assertRaises(helper.RoundtripError):
                helper.reference_history(events, reference, self.repo, self.issued)

    def test_call_identity_arguments_and_tool_result_must_match(self):
        for index, key, value in (
            (2, "call_id", "other"),
            (2, "name", "write_file"),
            (2, "arguments", '{"path":"/external"}'),
            (3, "call_id", "other"),
        ):
            events = copy.deepcopy(self.events)
            events[index][key] = value
            with self.subTest(key=key), self.assertRaises(helper.RoundtripError):
                helper.reference_history(events, reference, self.repo, self.issued)

    def test_only_exact_cwd_context_wrapper_is_supported(self):
        events = copy.deepcopy(self.events)
        events[0]["text"] = (
            f"Context:\nWorking directory: {self.repo}\n\nUser request: {reference.MAIN_PROMPT}"
        )
        helper.reference_history(events, reference, self.repo, self.issued)
        structured = f"Context:\nWorking directory: {self.repo}\n\n{reference.MAIN_PROMPT}"
        events[0]["text"] = structured
        helper.reference_history(events, reference, self.repo, self.issued)
        for wrong in (
            structured.replace(str(self.repo), "/other"),
            structured.replace("\n\n", "\nextra instructions\n\n", 1),
        ):
            events[0]["text"] = wrong
            with self.subTest(text=wrong), self.assertRaises(helper.RoundtripError):
                helper.reference_history(events, reference, self.repo, self.issued)
        events[0]["text"] = (
            f"Context:\nWorking directory: {self.repo}\n\nUser request: {reference.MAIN_PROMPT}"
        ).replace("\n\nUser request:", "\nextra instructions\n\nUser request:")
        with self.assertRaises(helper.RoundtripError):
            helper.reference_history(events, reference, self.repo, self.issued)

    def test_echo_http_must_contain_exact_prior_history_not_anywhere_in_body(self):
        body = http_body(self.items)
        helper.exact_replay(body, self.events, "resume")
        for bad in (
            {
                **body,
                "messages": [{"role": "user", "content": json.dumps(self.events) + "\nresume"}],
            },
            {**body, "messages": body["messages"][:1] + body["messages"][2:]},
            {**body, "messages": body["messages"] + [body["messages"][-1]]},
            {**body, "messages": list(reversed(body["messages"]))},
            {**body, "messages": body["messages"][:-1], "marker": "resume"},
        ):
            with self.subTest(body=bad), self.assertRaises(helper.RoundtripError):
                helper.exact_replay(bad, self.events, "resume")

    def test_all_previous_echo_turns_are_checked_not_just_initial_pair(self):
        previous = [
            *self.events,
            {"kind": "user", "text": "one"},
            {"kind": "assistant", "text": "echo: one"},
        ]
        body = http_body(
            [
                *self.items,
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "echo: one"},
            ],
            "two",
        )
        helper.exact_replay(body, previous, "two")
        body["messages"][-2]["content"] = "echo: mutated"
        with self.assertRaises(helper.RoundtripError):
            helper.exact_replay(body, previous, "two")

    def test_unsupported_blocks_roles_incomplete_results_and_duplicate_json_fail(self):
        for item in (
            {"role": "user", "content": [{"type": "image_url", "image_url": "x"}]},
            {"type": "function_call_output", "call_id": "x", "output": "x", "is_error": True},
            {
                "type": "function_call_output",
                "call_id": "x",
                "output": "x",
                "status": "in_progress",
            },
            {"role": "user", "content": "x", "tool_calls": [{}]},
            {"type": "reasoning", "summary": []},
            {
                "type": "function_call",
                "call_id": "x",
                "name": "read_file",
                "arguments": '{"path":"a","path":"b"}',
            },
        ):
            with self.subTest(item=item), self.assertRaises(helper.RoundtripError):
                helper.history_events([item])
        with self.assertRaises(helper.RoundtripError):
            helper.request_events({"input": self.items})
        with self.assertRaises(helper.RoundtripError):
            helper.history_events(self.items * helper.MAX_ITEMS)

    def database(self):
        database = self.root / "session.db"
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "CREATE TABLE agent_messages (id INTEGER PRIMARY KEY, session_id TEXT, message_data TEXT)"
            )
            connection.executemany(
                "INSERT INTO agent_messages(session_id,message_data) VALUES (?,?)",
                [("shared", json.dumps(item)) for item in self.items],
            )
        return database

    def test_durable_sqlite_snapshot_is_read_only_and_keeps_actual_ordered_rows(self):
        database = self.database()
        before = database.read_bytes()
        snapshot = helper.read_session(database, self.root, "shared")
        self.assertEqual(snapshot["events"], self.events)
        self.assertEqual([row["id"] for row in snapshot["rows"]], [1, 2, 3, 4, 5])
        self.assertEqual(database.read_bytes(), before)
        self.assertEqual(helper.read_session(database, self.root, "absent")["events"], [])

    def test_sqlite_duplicate_pair_or_foreign_session_cannot_pass(self):
        database = self.database()
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "INSERT INTO agent_messages(session_id,message_data) VALUES (?,?)",
                ("shared", json.dumps(self.items[2])),
            )
        snapshot = helper.read_session(database, self.root, "shared")
        with self.assertRaises(helper.RoundtripError):
            helper.reference_history(snapshot["events"], reference, self.repo, self.issued)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "INSERT INTO agent_messages(session_id,message_data) VALUES (?,?)", ("other", "{}")
            )
        with self.assertRaisesRegex(helper.RoundtripError, "additional"):
            helper.read_session(database, self.root, "shared")


class ProviderTests(TempCase):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.items = stored_items(self.repo)
        self.events = helper.history_events(self.items)

    def fixture(self):
        directory = self.root / "provider"
        directory.mkdir()
        fixture = helper.provider_type(reference)(
            {
                "directory": str(directory),
                "repo": str(self.repo),
                "mode": "echo",
                "prompt": "resume",
                "previous": self.events,
                "nonce": "a" * 32,
            }
        )
        return fixture, directory

    def test_echo_plan_captures_actual_body_and_never_returns_a_tool(self):
        fixture, directory = self.fixture()
        body = http_body(self.items)
        reply = fixture._plan("chat", body)
        self.assertEqual(reply.chunks, ("echo: resume",))
        self.assertIsNone(reply.call)
        self.assertEqual(helper.loads((directory / "001.request.json").read_bytes()), body)
        with self.assertRaises(reference.ProtocolError):
            fixture._plan("chat", body)

    def test_echo_rejects_missing_history_and_required_tools(self):
        fixture, _directory = self.fixture()
        body = http_body(self.items)
        with self.assertRaises(reference.ProtocolError):
            fixture._plan("chat", {**body, "tool_choice": "required"})
        body["messages"].pop(2)
        with self.assertRaises(helper.RoundtripError):
            fixture._plan("chat", body)

    def ledger(self):
        fixture, directory = self.fixture()
        reply = fixture._plan("chat", http_body(self.items))
        records = [
            {"event": "started"},
            {"event": "request", "protocol": "chat", "classification": "resume"},
            {
                "event": "trace_sent",
                "phase": "resume",
                "tool_steps": 0,
                "text_sha256": helper.digest("".join(reply.chunks).encode()),
            },
            {"event": "final_completed", "tool_used": False},
            {"event": "closed"},
        ]
        self.write_ledger(directory, records)
        return directory, records

    @staticmethod
    def write_ledger(directory, records):
        (directory / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    def test_stopped_provider_proof_requires_request_and_delivery_evidence(self):
        directory, _records = self.ledger()
        proof = helper.provider_proof(directory, self.events, "resume")
        self.assertEqual(len(proof["main"]), 1)
        self.assertEqual(proof["issued"], [])

    def test_post_capture_request_tamper_fails(self):
        directory, _records = self.ledger()
        path = directory / "001.request.json"
        value = helper.loads(path.read_bytes())
        value["messages"][-1]["content"] = "wrong"
        path.write_bytes(helper.encoded(value))
        with self.assertRaisesRegex(helper.RoundtripError, "changed"):
            helper.provider_proof(directory, self.events, "resume")

    def test_missing_or_duplicate_delivery_or_tool_reissue_fails(self):
        directory, records = self.ledger()
        for changed in (
            records[:-1],
            records[:2] + records[3:],
            records[:3] + [records[2]] + records[3:],
            records[:-1] + [{"event": "call_issued", "call_id": "again"}] + records[-1:],
            records[:-1] + [{"event": "connection_cancelled"}] + records[-1:],
        ):
            self.write_ledger(directory, changed)
            with self.subTest(records=changed), self.assertRaises(helper.RoundtripError):
                helper.provider_proof(directory, self.events, "resume")


class RuntimeAndCleanupTests(TempCase):
    def test_periodic_redraw_does_not_require_silent_pty_bytes(self):
        observation = helper.TurnCompletion("exact echo")
        snapshot = {"events": [{"kind": "assistant", "text": "exact echo"}]}
        observer = SimpleNamespace(
            operational_ready=lambda: True,
            composer=lambda *_args, **_kwargs: True,
            last_output=100,
            text=lambda: "exact echo",
            successful_turn_receipt=successful_turn(),
        )
        self.assertFalse(observation.observe(snapshot, observer, 100))
        observer.last_output = 100.1
        self.assertFalse(observation.observe(snapshot, observer, 100.1))
        observer.last_output = 100.3
        self.assertTrue(observation.observe(snapshot, observer, 100.3))
        self.assertEqual(
            observation.last,
            {
                "exact_final": True,
                "operational_editor": True,
                "empty_draft": True,
                "successful_turn_idle": True,
                "no_busy_or_failure_view": True,
            },
        )

    def test_completion_requires_exact_body_ready_empty_composer_and_stability(self):
        observation = helper.TurnCompletion("exact echo")
        snapshot = {"events": [{"kind": "assistant", "text": "exact echo"}]}
        observer = SimpleNamespace(
            operational_ready=Mock(return_value=True),
            composer=Mock(return_value=True),
            text=lambda: "exact echo",
            successful_turn_receipt=successful_turn(),
        )
        wrong = {"events": [{"kind": "assistant", "text": "marker exact echo wrong"}]}
        self.assertFalse(observation.observe(wrong, observer, 1))
        self.assertFalse(observation.observe(snapshot, observer, 2))
        observer.composer.return_value = False
        self.assertFalse(observation.observe(snapshot, observer, 3))
        observer.composer.return_value = True
        self.assertFalse(observation.observe(snapshot, observer, 4))
        observer.operational_ready.return_value = False
        self.assertFalse(observation.observe(snapshot, observer, 5))
        observer.operational_ready.return_value = True
        self.assertFalse(observation.observe(snapshot, observer, 6))
        self.assertTrue(observation.observe(snapshot, observer, 6.3))

    def snapshot(self):
        return {
            "python": [3, 13, 1],
            "implementation": "cpython",
            "packages": {"koder": "0.6.4", "openai-agents": "0.20.0", "mcp": "2.2.0"},
        }

    def test_fresh_constraints_are_not_a_lockfile_or_application_requirement(self):
        snapshot = self.snapshot()
        self.assertEqual(helper.dependency_pins(snapshot), "mcp==2.2.0\nopenai-agents==0.20.0\n")
        snapshot["packages"]["mcp"] = "2.3.0"
        self.assertIn("mcp==2.3.0", helper.dependency_pins(snapshot))

    def test_dependency_check_detects_missing_extra_and_mismatched_packages(self):
        snapshot = self.snapshot()
        helper.check_dependencies(snapshot, copy.deepcopy(snapshot))
        for changes in ({"mcp": "2.1"}, {"surprise": "1"}, {"openai-agents": None}):
            actual = copy.deepcopy(snapshot)
            for key, value in changes.items():
                if value is None:
                    actual["packages"].pop(key)
                else:
                    actual["packages"][key] = value
            with self.subTest(changes=changes), self.assertRaises(helper.RoundtripError):
                helper.check_dependencies(snapshot, actual)
        actual = copy.deepcopy(snapshot)
        actual["packages"]["pip"] = "1.0"
        helper.check_dependencies(snapshot, actual, pip_bootstrap=True)
        with self.assertRaises(helper.RoundtripError):
            helper.check_dependencies(snapshot, actual)

    def test_metadata_snapshot_changes_each_invocation_and_imports_no_sdk(self):
        def metadata(version):
            return SimpleNamespace(metadata={"Name": "koder"}, version=version)

        # Model the fresh metadata child, even when a full test-suite controller
        # legitimately imported Koder while collecting unrelated tests.
        child_modules = {
            name: value
            for name, value in sys.modules.items()
            if name != "koder_agent" and not name.startswith("koder_agent.")
        }
        with patch.object(helper.sys, "modules", child_modules):
            with patch.object(
                helper.importlib.metadata, "distributions", return_value=[metadata("0.6.4")]
            ):
                self.assertEqual(helper.runtime_snapshot()["packages"], {"koder": "0.6.4"})
            with patch.object(
                helper.importlib.metadata, "distributions", return_value=[metadata("0.6.5")]
            ):
                self.assertEqual(helper.runtime_snapshot()["packages"], {"koder": "0.6.5"})

    def test_duplicate_distribution_or_preimported_application_is_rejected(self):
        dist = SimpleNamespace(metadata={"Name": "koder"}, version="0.6.4")
        with patch.object(helper.importlib.metadata, "distributions", return_value=[dist, dist]):
            with self.assertRaisesRegex(helper.RoundtripError, "duplicate"):
                helper.runtime_snapshot()
        with (
            patch.object(helper.importlib.metadata, "distributions", return_value=[dist]),
            patch.dict(sys.modules, {"koder_agent": SimpleNamespace()}),
        ):
            with self.assertRaisesRegex(helper.RoundtripError, "before"):
                helper.runtime_snapshot()

    def runner(self):
        lab = self.lab()
        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        measure = SimpleNamespace(stop_owned=Mock())
        return helper.Runner(measure, lab, helper.Cancellation(), artifacts, time.monotonic() + 30)

    def test_cleanup_stops_every_child_before_export_and_removal(self):
        runner = self.runner()
        first, second = Mock(pid=101), Mock(pid=102)
        runner.children.extend([first, second])
        order = []
        runner.measure.stop_owned.side_effect = lambda process: order.append(process.pid)
        with patch.object(
            helper, "immutable_export", side_effect=lambda *_args: order.append("export") or {}
        ) as exported:
            result = helper.cleanup(runner)
        self.assertEqual(order, [102, 101, "export"])
        self.assertEqual(result["status"], "removed")
        self.assertTrue(runner.lab.removed)
        exported.assert_called_once()

    def test_failed_stop_retains_root_and_does_not_export_live_sqlite(self):
        runner = self.runner()
        runner.children.extend([Mock(pid=1), Mock(pid=2)])
        runner.measure.stop_owned.side_effect = [OSError("cannot join"), None]
        with patch.object(helper, "immutable_export") as exported:
            result = helper.cleanup(runner)
        self.assertEqual(runner.measure.stop_owned.call_count, 2)
        self.assertEqual(result["status"], "retained")
        self.assertTrue(runner.lab.root.exists())
        exported.assert_not_called()

    def test_failed_export_retains_recoverable_owned_lab(self):
        runner = self.runner()
        with patch.object(helper, "immutable_export", side_effect=OSError("disk full")):
            result = helper.cleanup(runner)
        self.assertEqual(result["status"], "retained")
        self.assertIn("disk full", result["errors"][0])
        self.assertTrue(runner.lab.root.exists())

    def test_phase_cleanup_closes_all_fds_even_if_a_process_stop_fails(self):
        runner = self.runner()
        reader, writer = os.pipe()
        runner.measure.stop_owned.side_effect = OSError("stop failure")
        capture = Mock()
        errors = helper.phase_lifetime_cleanup(runner, [Mock()], [reader, writer], [capture])
        self.assertTrue(errors)
        capture.close.assert_called_once()
        for fd in (reader, writer):
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_original_command_error_survives_cleanup_and_evidence_write_failures(self):
        runner = self.runner()
        process = Mock()
        process.stdout.fileno.return_value = 123
        original = KeyboardInterrupt("original interruption")
        record = {}
        with (
            patch.object(runner, "spawn", return_value=(process, record)),
            patch.object(helper.os, "set_blocking", side_effect=original),
            patch.object(runner, "stop", side_effect=OSError("cleanup failure")) as stopped,
            patch.object(helper, "write_new", side_effect=OSError("capture failure")),
        ):
            with self.assertRaises(KeyboardInterrupt) as raised:
                runner.capture(["never-executed"], runner.lab.root / "repo", {})
        self.assertIs(raised.exception, original)
        stopped.assert_called_once_with(process)
        self.assertTrue(runner.cleanup_errors)

    def test_cancellation_records_acquisition_signal_and_cleanup_can_continue(self):
        cancellation = helper.Cancellation()
        cancellation.handle(signal.SIGINT, None)
        cancellation.handle(signal.SIGTERM, None)
        self.assertEqual(cancellation.signum, signal.SIGINT)
        with self.assertRaises(KeyboardInterrupt):
            cancellation.check()

    def test_nonfinite_or_expired_deadlines_do_not_start_work(self):
        runner = self.runner()
        runner.deadline = time.monotonic() - 1
        with self.assertRaisesRegex(helper.RoundtripError, "deadline"):
            runner.remaining(10)

    def test_output_cap_never_credits_a_truncated_capture(self):
        raw = io.BytesIO()
        cap = helper.CappedWriter(raw, 4)
        cap.write(b"four")
        with self.assertRaisesRegex(helper.RoundtripError, "bound"):
            cap.write(b"five")
        self.assertEqual(raw.getvalue(), b"four")

    def test_exclusive_export_preserves_previous_evidence_and_rejects_symlinks(self):
        lab = self.lab()
        lane = helper.make_lane(lab, "pip")
        (lane / "home/synthetic.txt").write_text("owned synthetic data")
        target = self.root / "export"
        result = helper.immutable_export(lab.root, target)
        self.assertEqual(result["files"], 1)
        with self.assertRaises(FileExistsError):
            helper.immutable_export(lab.root, target)
        self.assertEqual((target / "pip/home/synthetic.txt").read_text(), "owned synthetic data")
        (lane / "home/escape").symlink_to(self.root / "private")
        with self.assertRaises(helper.RoundtripError):
            helper.immutable_export(lab.root, self.root / "second-export")

    def test_provider_ready_rejects_remote_or_credential_urls(self):
        path = self.root / "ready.json"
        for url in (
            "https://example.com/v1",
            "http://user@127.0.0.1:22/v1",
            "http://127.0.0.1:22/v1?x=1",
        ):
            path.write_text(json.dumps({"base_url": url}))
            with self.subTest(url=url), self.assertRaises(helper.RoundtripError):
                helper.provider_ready(path)
        path.write_text(
            json.dumps({"base_url": "http://127.0.0.1:12345/v1", "sample_path": "/synthetic"})
        )
        self.assertEqual(helper.provider_ready(path)["base_url"], "http://127.0.0.1:12345/v1")

    def test_source_only_environment_override_is_removed_for_installed_child(self):
        fake_measure = SimpleNamespace(
            Options=lambda *args: SimpleNamespace(source_root=args[0], runtime_python=args[1]),
            child_environment=lambda *_args: {"PYTHONPATH": str(ROOT), "HOME": "/owned/home"},
        )
        options = helper.Options(
            ROOT, Path("/runtime/bin/python"), Path("/a"), Path("/b"), self.root
        )
        measurement, env = helper.clean_environment(
            fake_measure, options, self.root, self.root / "install", "/uv"
        )
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(measurement.runtime_python, self.root / "install/bin/python")
        self.assertEqual(env["UV_TOOL_DIR"], str(self.root / "tools"))
        self.assertEqual(env["KODER_API_KEY"], reference.SYNTHETIC_TOKEN)


class ReviewRoundOneTests(TempCase):
    def measure(self):
        return helper.source_module(
            ROOT, "scripts/tui_acceptance/measure.py", "_roundtrip_review_measure"
        )

    def options(self):
        return helper.Options(
            ROOT,
            Path(sys.executable),
            self.root / "current.whl",
            self.root / "older.whl",
            self.root / "output",
        )

    def failed_run(self, stack, primary, *, report_error=None):
        measure = self.measure()
        stack.enter_context(patch.object(measure, "load_pyte", return_value=Mock()))
        stack.enter_context(patch.object(helper, "inspect_builds", return_value={}))
        stack.enter_context(patch.object(helper, "source_module", side_effect=[measure, reference]))
        stack.enter_context(
            patch.object(helper.importlib.metadata, "version", return_value="fixture")
        )
        captured = stack.enter_context(patch.object(helper.Runner, "capture", side_effect=primary))
        if report_error is not None:
            original_write = helper.write_json

            def write(path, data):
                if path.name == "report.json":
                    raise report_error
                return original_write(path, data)

            stack.enter_context(patch.object(helper, "write_json", side_effect=write))
        return captured

    def test_review_round1_metadata_command_has_explicit_bytecode_and_no_site_flags(self):
        with ExitStack() as stack:
            capture = self.failed_run(stack, helper.RoundtripError("stop before any process"))
            code, _artifacts = helper.run_roundtrip(self.options())
        self.assertEqual(code, 1)
        command = capture.call_args.args[0]
        script = command.index(str(Path(helper.__file__).resolve()))
        self.assertIn("-B", command[:script])
        self.assertIn("-S", command[:script])

    def test_review_round1_provider_command_cannot_write_bytecode_or_run_site_hooks(self):
        measure = self.measure()
        lab = self.lab()
        lane = helper.make_lane(lab, "pip")
        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        runner = helper.Runner(
            measure, lab, helper.Cancellation(), artifacts, time.monotonic() + 30
        )
        primary = helper.RoundtripError("stop before any process")
        with patch.object(runner, "spawn", side_effect=primary) as spawn:
            with self.assertRaises(helper.RoundtripError):
                helper.run_phase(
                    self.options(),
                    measure,
                    reference,
                    runner,
                    "/uv",
                    None,
                    lane,
                    lane / "install",
                    "pip",
                    {"sha256": "a" * 64},
                    {},
                    "shared",
                    "current",
                    None,
                )
        command = spawn.call_args.args[0]
        script = command.index(str(Path(helper.__file__).resolve()))
        self.assertIn("-B", command[:script])
        self.assertIn("-S", command[:script])

    def test_review_round1_inserted_empty_assistant_is_not_discarded_from_actual_replay(self):
        repo = self.root / "repo"
        items = stored_items(repo)
        previous = helper.history_events(items)
        for extra in (
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": []},
            {"role": "assistant", "content": None},
            {"role": "assistant"},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        ):
            body = http_body(items)
            body["messages"].insert(2, extra)
            with self.subTest(extra=extra), self.assertRaises(helper.RoundtripError):
                helper.exact_replay(body, previous, "resume")

    def test_review_round1_standalone_empty_assistant_is_preserved(self):
        self.assertEqual(
            helper.history_events([{"role": "assistant", "content": ""}]),
            [{"kind": "assistant", "text": ""}],
        )

    def test_review_round1_stable_session_without_positive_turn_proof_is_insufficient(self):
        observer = SimpleNamespace(
            operational_ready=lambda: True,
            composer=lambda *_args, **_kwargs: True,
            text=lambda: "exact echo\n›\n fixture · ~",
            successful_turn_receipt=None,
        )
        completion = helper.TurnCompletion("exact echo")
        snapshot = {"events": [{"kind": "assistant", "text": "exact echo"}]}
        self.assertFalse(completion.observe(snapshot, observer, 1))
        self.assertFalse(completion.observe(snapshot, observer, 2))

    def test_review_round1_real_composer_readiness_cannot_hide_busy_or_failed_finalization(self):
        measure = self.measure()
        # The retained next viewport has a real empty composer at (2, 21) and
        # footer at row 22. Exercise the actual observer's readiness calculation.
        lines = [" " * 160 for _ in range(48)]
        lines[19] = "  total       5".ljust(160)
        lines[21] = "› ".ljust(160)
        lines[22] = " tui-reference · /synthetic · default mode".ljust(160)
        observer = object.__new__(measure.TerminalObserver)
        observer.master = 123
        observer.screen = SimpleNamespace(
            columns=160, display=lines, cursor=SimpleNamespace(x=2, y=21, hidden=False)
        )
        observer.successful_turn_receipt = successful_turn()
        snapshot = {"events": [{"kind": "assistant", "text": "exact echo"}]}
        with patch.object(measure.termios, "tcgetattr", return_value=[0] * 7):
            for notice in (
                "Working · Esc to interrupt",
                "Execution error: injected finalizer failure",
            ):
                lines[20] = notice.ljust(160)
                self.assertTrue(observer.operational_ready())
                self.assertTrue(observer.composer("", at_end=True))
                completion = helper.TurnCompletion("exact echo")
                completion.observe(snapshot, observer, 1)
                with self.subTest(notice=notice):
                    self.assertFalse(completion.observe(snapshot, observer, 2))

    def test_review_round1_outer_report_failure_preserves_primary_and_bounded_diagnostic(self):
        for primary in (
            RuntimeError("first-primary " + "x" * 5000),
            KeyboardInterrupt("first-primary interruption"),
        ):
            with self.subTest(kind=type(primary).__name__), ExitStack() as stack:
                self.failed_run(stack, primary, report_error=OSError("report disk full"))
                diagnostics = stack.enter_context(redirect_stderr(io.StringIO()))
                with self.assertRaises(type(primary)) as caught:
                    helper.run_roundtrip(self.options())
                self.assertIs(caught.exception, primary)
                self.assertIn("first-primary", diagnostics.getvalue())
                self.assertIn("report", diagnostics.getvalue())
                self.assertLessEqual(len(diagnostics.getvalue()), 2048)

    def test_review_round1_outer_error_survives_report_and_fallback_stream_failure(self):
        primary = RuntimeError("first-primary")
        with ExitStack() as stack:
            self.failed_run(stack, primary, report_error=OSError("report disk full"))
            stack.enter_context(
                patch.object(helper.sys, "stderr", Mock(write=Mock(side_effect=BrokenPipeError())))
            )
            with self.assertRaises(RuntimeError) as caught:
                helper.run_roundtrip(self.options())
            self.assertIs(caught.exception, primary)

    def test_legitimate_chat_tool_call_containers_still_normalize_without_empty_text(self):
        item = stored_items(self.root / "repo")[2]
        call = {
            "id": item["call_id"],
            "type": "function",
            "function": {"name": item["name"], "arguments": item["arguments"]},
        }
        for content in ({}, {"content": None}, {"content": ""}, {"content": []}):
            with self.subTest(content=content):
                self.assertEqual(
                    helper.history_events([{"role": "assistant", "tool_calls": [call], **content}]),
                    helper.history_events([item]),
                )
        for malformed in (
            {"role": "assistant"},
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": None, "tool_calls": []},
        ):
            with self.subTest(malformed=malformed), self.assertRaises(helper.RoundtripError):
                helper.history_events([malformed])

    def test_metadata_subprocess_reads_dist_info_without_running_owned_pth_or_app(self):
        """An owned synthetic venv tripwire; not the CLI or an SDK integration."""
        lab = self.lab()
        prefix = lab.path("metadata-env", mkdir=True)
        (prefix / "bin").mkdir()
        executable = prefix / "bin/python"
        executable.symlink_to(sys._base_executable)
        (prefix / "pyvenv.cfg").write_text(
            f"home = {Path(sys._base_executable).parent}\ninclude-system-site-packages = false\n"
        )
        site = (
            prefix
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        metadata = site / "koder-0.6.4.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text("Metadata-Version: 2.4\nName: koder\nVersion: 0.6.4\n")
        tripwire = lab.path("site-hook-ran")
        (site / "poison.pth").write_text(
            f"import pathlib; pathlib.Path({str(tripwire)!r}).write_text('unexpected')\n"
        )
        (site / "sitecustomize.py").write_text("raise AssertionError('site hook executed')\n")
        package = site / "koder_agent"
        package.mkdir()
        (package / "__init__.py").write_text("raise AssertionError('app imported')\n")
        measure = self.measure()
        uv = shutil.which("uv")
        lane = helper.make_lane(lab, "probe")
        options, env = helper.clean_environment(measure, self.options(), lane, prefix, uv)
        artifacts = self.root / "metadata-artifacts"
        artifacts.mkdir()
        runner = helper.Runner(
            measure, lab, helper.Cancellation(), artifacts, time.monotonic() + 20
        )
        try:
            output = runner.capture(
                runner.python_command(
                    options,
                    uv,
                    "-I",
                    "-B",
                    "-S",
                    str(Path(helper.__file__).resolve()),
                    "--_runtime-snapshot",
                ),
                lane / "repo",
                env,
                timeout=10,
            )
            self.assertFalse(tripwire.exists(), output.decode(errors="replace")[:2000])
            # The primary test guard can add a uv --no-sync warning on stderr.
            # The actual metadata child emits one final JSON line.
            snapshot = helper.loads(output.splitlines()[-1])
            self.assertEqual(snapshot["packages"], {"koder": "0.6.4"})
            self.assertEqual(snapshot["prefix"], str(prefix))
            self.assertTrue(snapshot["metadata_probe"]["dont_write_bytecode"])
            self.assertFalse(snapshot["metadata_probe"]["site_startup_hooks"])
            self.assertFalse(tripwire.exists())
            self.assertEqual(list(prefix.rglob("*.pyc")), [])
        finally:
            result = helper.cleanup(runner, export=False)
            self.assertEqual(result["status"], "removed")

    def test_report_only_failure_and_broken_main_stderr_are_not_success(self):
        failure = OSError("report-only failure")
        with (
            patch.object(helper, "write_json", side_effect=failure),
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(OSError) as caught:
                helper.write_final_report(self.root / "report.json", {}, None)
            self.assertIs(caught.exception, failure)
        with (
            patch.object(helper, "parse_args", return_value=self.options()),
            patch.object(helper, "run_roundtrip", side_effect=helper.RoundtripError("primary")),
            patch.object(helper.sys, "stderr", Mock(write=Mock(side_effect=BrokenPipeError()))),
        ):
            self.assertEqual(helper.main([]), 1)

    def test_profile_observer_requires_normal_return_completion_and_actual_input_wait(self):
        package = self.root / "observed-package"
        namespace = {"asyncio": asyncio}
        exec(
            compile(
                "class _SchedulerState:\n"
                " async def dispatch_handle(self, prompt):\n"
                "  try:\n"
                "   await asyncio.sleep(0)\n"
                "   return 'exact echo'\n"
                "  finally:\n"
                "   if self.fail == 'dispatch': raise RuntimeError('late finalizer')\n"
                "   if self.fail == 'cancel': raise asyncio.CancelledError()\n",
                str(package / "harness/session_flow.py"),
                "exec",
            ),
            namespace,
        )
        exec(
            compile(
                "class InteractivePrompt:\n"
                " def mark_response_complete(self):\n"
                "  if self.fail == 'complete': raise RuntimeError('completion failed')\n"
                "  self._last_response_start_time = None\n"
                " async def get_input(self):\n"
                "  await asyncio.sleep(0)\n"
                "  future = asyncio.get_running_loop().create_future()\n"
                "  if self._terminal_host is not None: self._terminal_host._input_waiter = future\n"
                "  asyncio.get_running_loop().call_soon(future.set_result, 'next input')\n"
                "  return await future\n",
                str(package / "core/interactive.py"),
                "exec",
            ),
            namespace,
        )
        for hostless in (False, True):
            for failure in ("", "dispatch", "cancel", "complete", "errored", "busy"):
                with self.subTest(hostless=hostless, failure=failure):
                    path = self.root / f"turn-{hostless}-{failure or 'ok'}.json"
                    identity = {"session_id": "shared", "run_id": "synthetic"}
                    state = namespace["_SchedulerState"]()
                    state.fail = failure
                    state._scheduler = SimpleNamespace(
                        session=SimpleNamespace(session_id="shared"),
                        _last_turn_errored=failure == "errored",
                        _last_turn_cancelled=False,
                    )
                    prompt = namespace["InteractivePrompt"]()
                    prompt.fail, prompt.session_id = failure, "shared"
                    prompt._last_response_start_time = 1
                    prompt._terminal_host = (
                        None
                        if hostless
                        else SimpleNamespace(
                            state=SimpleNamespace(
                                mode="idle",
                                owner=SimpleNamespace(session_id="shared", epoch="synthetic-epoch"),
                            ),
                            closed=False,
                            active_stream=None,
                            _operation_task=None,
                            _input_waiter=None,
                        )
                    )
                    probe = helper.SuccessfulTurnProbe(package, identity, "controlled", path)

                    async def journey():
                        try:
                            await state.dispatch_handle("controlled")
                            prompt.mark_response_complete()
                        except (RuntimeError, asyncio.CancelledError):
                            pass
                        await prompt.get_input()

                    before = sys.getprofile()
                    with patch.dict(
                        sys.modules,
                        {
                            "koder_agent.core.working_indicator": SimpleNamespace(
                                working_indicator=SimpleNamespace(is_active=failure == "busy")
                            )
                        },
                    ):
                        try:
                            sys.setprofile(probe)
                            asyncio.run(journey())
                        finally:
                            sys.setprofile(before)
                    if failure in ("dispatch", "cancel", "complete"):
                        self.assertFalse(path.exists())
                    elif failure or hostless:
                        # A completion without a mounted next Host is not a
                        # successful interactive turn.
                        with self.assertRaises(helper.RoundtripError):
                            helper.checked_turn_receipt(path, identity)
                    else:
                        result = helper.checked_turn_receipt(path, identity)
                        self.assertTrue(result["success"])
                        self.assertEqual(result["checks"], dict.fromkeys(helper.TURN_CHECKS, True))
                        with self.assertRaises(helper.RoundtripError):
                            helper.checked_turn_receipt(path, {**identity, "run_id": "stale"})


class ReviewRoundTwoTests(TempCase):
    def owner_journey(self, change, *, hostless=False):
        """Real CPython profile events from distinct same-SID Prompt objects."""
        package = self.root / "owner-probe"
        namespace = {"asyncio": asyncio}
        exec(
            compile(
                "class _SchedulerState:\n"
                " async def dispatch_handle(self, prompt):\n"
                "  await asyncio.sleep(0)\n"
                "  return 'exact echo'\n",
                str(package / "harness/session_flow.py"),
                "exec",
            ),
            namespace,
        )
        exec(
            compile(
                "class InteractivePrompt:\n"
                " def __eq__(self, other):\n"
                "  return self.session_id == getattr(other, 'session_id', None)\n"
                " def mark_response_complete(self):\n"
                "  self._last_response_start_time = None\n"
                " async def get_input(self):\n"
                "  future = asyncio.get_running_loop().create_future()\n"
                "  if self._terminal_host is not None: self._terminal_host._input_waiter = future\n"
                "  asyncio.get_running_loop().call_soon(future.set_result, 'next input')\n"
                "  return await future\n",
                str(package / "core/interactive.py"),
                "exec",
            ),
            namespace,
        )

        def host(owner=None, *, mode="idle"):
            return SimpleNamespace(
                state=SimpleNamespace(
                    mode=mode,
                    owner=owner or SimpleNamespace(session_id="shared", epoch="epoch-a"),
                ),
                closed=False,
                active_stream=object() if mode == "running" else None,
                _operation_task=None,
                _input_waiter=None,
            )

        def prompt(terminal):
            value = namespace["InteractivePrompt"]()
            value.session_id, value._terminal_host = "shared", terminal
            value._last_response_start_time = None
            return value

        first_host = (
            None
            if hostless
            else host(mode="running" if change.startswith("cross_prompt") else "idle")
        )
        first = prompt(first_host)
        second = prompt(None if hostless else host())
        self.assertIsNot(first, second)
        self.assertEqual(first, second)  # Value/SID equality must not establish ownership.
        state = namespace["_SchedulerState"]()
        state._scheduler = SimpleNamespace(
            session=SimpleNamespace(session_id="shared"),
            _last_turn_errored=False,
            _last_turn_cancelled=False,
        )
        identity = {"session_id": "shared", "run_id": "owner-probe"}
        path = self.root / f"{hostless}-{change}.json"
        probe = helper.SuccessfulTurnProbe(package, identity, "controlled", path)

        async def journey():
            await state.dispatch_handle("controlled")
            first.mark_response_complete()
            if change == "rotated_host":
                # Even reusing the same owner object/epoch does not make a new
                # Host the one whose completion was observed.
                first._terminal_host = host(first_host.state.owner)
            elif change == "rotated_owner":
                first_host.state.owner = SimpleNamespace(session_id="shared", epoch="epoch-a")
            elif change == "mutated_epoch":
                first_host.state.owner.epoch = "epoch-b"
            elif change == "mutated_owner_session":
                first_host.state.owner.session_id = "foreign"
            if change == "cross_prompt_recompletion":
                second.mark_response_complete()
            await (second if change.startswith("cross_prompt") else first).get_input()

        before = sys.getprofile()
        with patch.dict(
            sys.modules,
            {
                "koder_agent.core.working_indicator": SimpleNamespace(
                    working_indicator=SimpleNamespace(is_active=False)
                )
            },
        ):
            try:
                sys.setprofile(probe)
                asyncio.run(journey())
            finally:
                sys.setprofile(before)
        raw = helper.loads(path.read_bytes()) if path.exists() else None
        observer = SimpleNamespace(
            operational_ready=lambda: True,
            composer=lambda *_args, **_kwargs: True,
            text=lambda: "exact echo\n›\n fixture · ~",
            successful_turn_receipt=raw,
        )
        completion = helper.TurnCompletion("exact echo")
        snapshot = {"events": [{"kind": "assistant", "text": "exact echo"}]}
        completion.observe(snapshot, observer, 1)
        return path, identity, completion.observe(snapshot, observer, 2)

    def test_review_round2_cross_prompt_same_session_cannot_borrow_completion(self):
        for change in ("cross_prompt", "cross_prompt_recompletion"):
            with self.subTest(change=change):
                _path, _identity, accepted = self.owner_journey(change)
                self.assertFalse(accepted)

    def test_review_round2_rotated_host_or_owner_cannot_borrow_completion(self):
        for change in ("rotated_host", "rotated_owner", "mutated_epoch", "mutated_owner_session"):
            with self.subTest(change=change):
                _path, _identity, accepted = self.owner_journey(change)
                self.assertFalse(accepted)

    def test_review_round2_same_prompt_and_host_remain_valid(self):
        path, identity, accepted = self.owner_journey("unchanged")
        self.assertTrue(accepted)
        self.assertTrue(helper.checked_turn_receipt(path, identity)["success"])

    def test_review_round2_completion_without_a_host_is_not_accepted(self):
        _path, _identity, accepted = self.owner_journey("unchanged", hostless=True)
        self.assertFalse(accepted)


class PipBootstrapTests(TempCase):
    def fixture(self, *, requested_setuptools=None, seeded=None):
        lab = self.lab()
        helper.make_lane(lab, "pip")
        prefix = lab.root / "pip/install"
        lab.register_environment(prefix)
        prefix.mkdir()
        (prefix / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        options = SimpleNamespace(runtime_python=prefix / "bin/python")
        runtime = {
            "python": [3, 11, 11],
            "implementation": "cpython",
            "packages": {"koder": "0.6.4", "openai-agents": "0.20.0"},
        }
        if requested_setuptools is not None:
            runtime["packages"]["setuptools"] = requested_setuptools

        def snapshot(packages):
            return {
                "executable": str(options.runtime_python),
                "prefix": str(prefix),
                "python": runtime["python"],
                "implementation": runtime["implementation"],
                "metadata_probe": {"site_packages": str(prefix / "lib/python3.11/site-packages")},
                "packages": packages,
            }

        seeded = {"pip": "24.0", "setuptools": "65.5.0"} if seeded is None else seeded
        before, after = snapshot({}), snapshot(seeded)
        normalized = snapshot(
            {name: version for name, version in seeded.items() if name != "setuptools"}
        )
        outputs = [helper.encoded(before), b"owned ensurepip", helper.encoded(after)]
        if requested_setuptools is None and "setuptools" in seeded:
            outputs += [b"owned uninstall", helper.encoded(normalized)]
        runner = SimpleNamespace(
            lab=lab,
            artifacts=lab.path("artifacts", mkdir=True),
            python_command=Mock(
                side_effect=lambda opts, uv, *args: [
                    uv,
                    "run",
                    str(opts.runtime_python),
                    *args,
                ]
            ),
            capture=Mock(side_effect=outputs),
        )
        return runner, options, runtime, before, after, normalized

    def test_removes_only_unrequested_setuptools_from_fresh_ensurepip_target(self):
        runner, options, runtime, _before, after, _normalized = self.fixture()
        proof = helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(proof["before"]["packages"], {})
        self.assertEqual(proof["ensurepip"]["packages"], after["packages"])
        self.assertEqual(proof["normalized"]["packages"], {"pip": "24.0"})
        self.assertEqual(proof["removed"], ["setuptools"])
        commands = [call.args[0] for call in runner.capture.call_args_list]
        self.assertEqual(commands[3][-5:], ["-m", "pip", "uninstall", "--yes", "setuptools"])
        self.assertIn(str(options.runtime_python), commands[3])
        self.assertIn("-I", commands[3])
        self.assertIn("-B", commands[3])
        stored = helper.loads((runner.artifacts / "pip-bootstrap.json").read_bytes())
        self.assertEqual(stored, proof)
        # Parity remains strict. The bootstrap package is removed, not ignored.
        actual = copy.deepcopy(runtime)
        actual["packages"]["setuptools"] = "65.5.0"
        with self.assertRaisesRegex(helper.RoundtripError, "extra=setuptools"):
            helper.check_dependencies(runtime, actual, pip_bootstrap=True)

    def test_requested_setuptools_is_retained_and_exact_version_is_still_required(self):
        runner, options, runtime, _before, _after, _normalized = self.fixture(
            requested_setuptools="75.1.0"
        )
        proof = helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(proof["removed"], [])
        self.assertEqual(proof["normalized"]["packages"]["setuptools"], "65.5.0")
        self.assertEqual(runner.capture.call_count, 3)
        self.assertFalse(any("uninstall" in call.args[0] for call in runner.capture.call_args_list))
        # The existing subsequent dependency-seeding command consumes these exact pins.
        self.assertIn("setuptools==75.1.0\n", helper.dependency_pins(runtime))
        actual = copy.deepcopy(runtime)
        actual["packages"].update(proof["normalized"]["packages"])
        with self.assertRaisesRegex(helper.RoundtripError, "version_mismatch=setuptools"):
            helper.check_dependencies(runtime, actual, pip_bootstrap=True)
        actual["packages"]["setuptools"] = "75.1.0"
        helper.check_dependencies(runtime, actual, pip_bootstrap=True)

    def test_pip_only_bootstrap_does_not_schedule_any_uninstall(self):
        runner, options, runtime, *_rest = self.fixture(seeded={"pip": "24.3.1"})
        proof = helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(proof["removed"], [])
        self.assertEqual(runner.capture.call_count, 3)
        self.assertEqual(proof["normalized"]["packages"], {"pip": "24.3.1"})

    def test_external_interpreter_is_rejected_before_any_child_or_mutation(self):
        runner, _options, runtime, *_rest = self.fixture()
        external = SimpleNamespace(runtime_python=self.root / "user-install/bin/python")
        with self.assertRaisesRegex(helper.RoundtripError, "owned pip target"):
            helper.bootstrap_pip_lane(runner, external, "/uv", {}, runtime)
        runner.capture.assert_not_called()
        runner.python_command.assert_not_called()

    def test_unregistered_target_is_rejected_before_any_child_or_mutation(self):
        runner, options, runtime, *_rest = self.fixture()
        runner.lab.environments.clear()
        with self.assertRaisesRegex(helper.RoundtripError, "unregistered"):
            helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        runner.capture.assert_not_called()
        runner.python_command.assert_not_called()

    def test_preexisting_packages_are_not_normalized_or_uninstalled(self):
        runner, options, runtime, before, *_rest = self.fixture()
        before["packages"] = {"setuptools": "65.5.0"}
        runner.capture.side_effect = [helper.encoded(before)]
        with self.assertRaisesRegex(helper.RoundtripError, "new empty target"):
            helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(runner.capture.call_count, 1)
        self.assertIn("--_runtime-snapshot", runner.capture.call_args.args[0])

    def test_foreign_post_bootstrap_metadata_cannot_authorize_uninstall(self):
        runner, options, runtime, before, after, *_rest = self.fixture()
        after["prefix"] = str(self.root / "foreign-install")
        runner.capture.side_effect = [helper.encoded(before), b"ensurepip", helper.encoded(after)]
        with self.assertRaisesRegex(helper.RoundtripError, "owned selected target"):
            helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(runner.capture.call_count, 3)
        self.assertFalse(any("uninstall" in call.args[0] for call in runner.capture.call_args_list))

    def test_unknown_bootstrap_extras_are_rejected_not_added_to_uninstall_allowlist(self):
        runner, options, runtime, *_rest = self.fixture(
            seeded={"pip": "24.0", "setuptools": "65.5.0", "unexpected": "1.0"}
        )
        with self.assertRaisesRegex(helper.RoundtripError, "unexpected package inventory"):
            helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)
        self.assertEqual(runner.capture.call_count, 3)
        self.assertFalse(any("uninstall" in call.args[0] for call in runner.capture.call_args_list))

    def test_normalization_must_preserve_pip_and_remove_setuptools(self):
        for packages in ({"pip": "24.0", "setuptools": "65.5.0"}, {}, {"pip": "wrong-version"}):
            with self.subTest(packages=packages):
                runner, options, runtime, before, after, normalized = self.fixture()
                normalized["packages"] = packages
                runner.capture.side_effect = [
                    helper.encoded(before),
                    b"ensurepip",
                    helper.encoded(after),
                    b"uninstall",
                    helper.encoded(normalized),
                ]
                with self.assertRaisesRegex(helper.RoundtripError, "did not preserve"):
                    helper.bootstrap_pip_lane(runner, options, "/uv", {}, runtime)

    def test_parity_diagnostic_is_bounded_and_does_not_dump_version_or_environment(self):
        expected = {
            "python": [3, 11, 11],
            "implementation": "cpython",
            "packages": {"koder": "0.6.4"},
        }
        actual = copy.deepcopy(expected)
        actual["packages"].update(
            {f"extra-{index:02d}": "sensitive-version-value" for index in range(30)}
        )
        actual["credentials"] = "sensitive-environment-value"
        with self.assertRaises(helper.RoundtripError) as error:
            helper.check_dependencies(expected, actual, pip_bootstrap=True)
        message = str(error.exception)
        self.assertIn("extra=extra-00", message)
        self.assertIn("...", message)
        self.assertNotIn("sensitive", message)
        self.assertLess(len(message), 1000)


class PagerObserver:
    """Next's §11.3 details pager: opens at the newest block, g jumps to the top."""

    FOOTER = "↑↓ scroll · g/G top/bottom · / search · {/} prev/next prompt · q close"

    def __init__(self, draft):
        self.draft, self.state, self.typed = draft, "closed", ""
        self.screen = SimpleNamespace(display=[])

    def write(self, data):
        if data == b"\x0f":
            self.state = "bottom"
        elif data == b"g" and self.state != "closed":
            self.state = "top"
        elif data == b"\x1b":
            self.state = "closed"
        elif data == b"\x01\x0b":
            self.typed = ""
        else:
            self.typed += data.decode()
        body = {
            "closed": [f"› {self.typed}", " tui-reference · .../repo · default mode"],
            "bottom": ["Transcript · 100%", "echo: PACKAGE_ROUNDTRIP_RESUME x", self.FOOTER],
            "top": ["Transcript · 0%", "› TUI_REFERENCE_TRACE_V1: Read", self.FOOTER],
        }[self.state]
        self.screen.display = [*body, "Stored conversation available · Ctrl+O details"]

    def text(self):
        return "\n".join(self.screen.display)

    def composer(self, expected, at_end=False):
        return self.state == "closed" and self.typed == expected

    def wait_for(self, predicate, timeout, description):
        if not predicate():
            raise helper.RoundtripError(f"timed out waiting for {description}")


class TranscriptPagerTests(unittest.TestCase):
    def test_restored_transcript_is_read_from_the_top_of_the_pager(self):
        draft = "保留 roundtrip draft"
        observer = PagerObserver(draft)
        with tempfile.TemporaryDirectory() as directory:
            result = helper.observe_transcript(observer, Path(directory), draft)
            rows = json.loads((Path(directory) / "transcript.json").read_text())["rows"]
        self.assertTrue(result["stored_user_visible"] and result["draft_preserved"])
        self.assertTrue(any("TUI_REFERENCE_TRACE_V1" in row for row in rows))
        self.assertEqual(observer.typed, "")

    def test_transcript_without_the_stored_initial_user_fails(self):
        observer = PagerObserver("draft")
        original = PagerObserver.write

        def never_top(data):
            original(observer, b"" if data == b"g" else data)

        observer.write = never_top
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(helper.RoundtripError):
            helper.observe_transcript(observer, Path(directory), "draft")


if __name__ == "__main__":
    unittest.main()
