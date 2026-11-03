"""One owned Seatbelt file/network probe; no ES client or personal paths."""

import json
import re
import socket
import subprocess
import sys

import pytest

from koder_agent.harness.sandbox.macos_control import (
    _glob_regex,
    _glob_tokens,
    _regex_filter,
    macos_profile,
    runtime_read_roots,
)


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt profile requires macOS")
def test_profile_enforces_owned_files_and_exact_loopback_route(tmp_path):
    workspace = tmp_path / "workspace"
    readonly = workspace / "nested" / "package"
    readonly.mkdir(parents=True)
    (readonly / "fixed.txt").write_text("immutable")
    (workspace / "secret.txt").write_text("synthetic-denied")
    outside = tmp_path / "outside.txt"
    outside.write_text("synthetic-host-sibling")
    with socket.socket() as allowed, socket.socket() as denied:
        allowed.bind(("127.0.0.1", 0))
        denied.bind(("127.0.0.1", 0))
        allowed.listen(1)
        denied.listen(1)
        profile = macos_profile(
            workspace,
            read_roots=runtime_read_roots(),
            read_only_roots=(readonly,),
            deny_reads=(
                _regex_filter(
                    "^"
                    + re.escape(str(workspace) + "/")
                    + _glob_regex(_glob_tokens("secret.*"))
                    + "$"
                ),
            ),
            proxy=allowed.getsockname(),
        )
        code = """
import errno,json,os,socket,sys
from pathlib import Path
workspace,readonly,outside=map(Path,sys.argv[1:4])
def denied(action):
    try: action()
    except OSError as error: return error.errno in (errno.EPERM,errno.EACCES)
    return False
workspace.joinpath('new.txt').write_text('owned-write')
def connect(port):
    with socket.socket() as client:
        client.settimeout(2)
        client.connect(('127.0.0.1',int(port)))
connect(sys.argv[4])
print(json.dumps({
    'readonly':denied(lambda: readonly.joinpath('fixed.txt').write_text('changed')),
    'chmod':denied(lambda: os.chmod(readonly,0o777)),
    'outside':denied(lambda: outside.read_text()),
    'pattern':denied(lambda: workspace.joinpath('secret.txt').read_text()),
    'route':denied(lambda: connect(sys.argv[5])),
    'rename':denied(lambda: os.rename(readonly.parent,workspace/'moved')),
}))
"""
        result = subprocess.run(
            [
                "/usr/bin/sandbox-exec",
                "-p",
                profile,
                sys.executable,
                "-I",
                "-B",
                "-c",
                code,
                str(workspace),
                str(readonly),
                str(outside),
                str(allowed.getsockname()[1]),
                str(denied.getsockname()[1]),
            ],
            env={"PATH": "/usr/bin:/bin", "LANG": "C", "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict.fromkeys(
        ("readonly", "chmod", "outside", "pattern", "route", "rename"), True
    )
    assert (workspace / "new.txt").read_text() == "owned-write"
    assert (readonly / "fixed.txt").read_text() == "immutable"
