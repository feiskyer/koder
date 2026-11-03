"""Validate the offline installer fixture; this is not Docker isolation evidence."""

import json
import subprocess
import sys

from scripts.docker_maintenance_checks import INSTALL_DRIVER, PACKAGE, build_wheel


def test_fixture_installs_wheel_offline_and_runs_installed_package(
    tmp_path, python_child_environment
):
    wheel = build_wheel(tmp_path / "wheels")
    driver = tmp_path / "maintenance_install.py"
    driver.write_text(INSTALL_DRIVER)
    environment = python_child_environment
    created = subprocess.run(
        [sys.executable, "-m", "venv", str(tmp_path / "venv")],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert created.returncode == 0, created.stderr
    python = tmp_path / "venv" / "bin" / "python"
    installed = subprocess.run(
        [str(python), str(driver), str(wheel)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert installed.returncode == 0, installed.stderr
    result = json.loads((tmp_path / "maintenance-install-result.json").read_text())
    assert result["exit_code"] == 0 and "--no-index" in result["argv"], result
    imported = subprocess.run(
        [
            str(python),
            "-c",
            f"import sys; sys.path.insert(0, 'installed'); import {PACKAGE}; print({PACKAGE}.value())",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout.strip() == "installed-offline"
    assert (tmp_path / "maintenance-install-count.txt").read_text() == "install\n"
