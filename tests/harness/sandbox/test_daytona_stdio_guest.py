"""Exercise the actual per-command guest without an optional provider SDK."""

import base64
import select
import subprocess
import sys

from koder_agent.harness.sandbox import daytona_stdio_guest


def test_exit_waits_for_final_frames_and_eof_under_pipe_backpressure():
    expected = bytes(range(250)) * 320
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            daytona_stdio_guest.__file__,
            "5",
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.stdout.buffer.write(bytes(range(250))*320)",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        process.stdin.write(b"E\n")
        process.stdin.flush()
        assert select.select([process.stdout], [], [], 3)[0]
        # Let the child finish while the host deliberately leaves output unread.
        # The guest must remain alive if closing the writer still needs to flush.
        try:
            process.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            pass
        stdout, stderr = process.communicate(timeout=3)
        assert process.returncode == 0
        assert stdout.endswith(b"E\n") and stderr == b"E\n"
        frames = stdout.splitlines()
        assert (
            b"".join(base64.b64decode(line[2:], validate=True) for line in frames[:-1]) == expected
        )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
