"""POSIX command deadline helper, executed inside compute using Python 3."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from contextlib import suppress


def main() -> int:
    timeout = float(sys.argv[1])
    command = sys.argv[2]
    # Keep the supervisor and descendants in the SDK-owned process group so
    # both timeout and workspace shutdown terminate the complete command.
    signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    if os.getpgrp() != os.getpid():
        os.setpgrp()
    if os.isatty(0):
        with suppress(OSError):
            os.tcsetpgrp(0, os.getpgrp())
    signal.signal(signal.SIGTTOU, signal.SIG_DFL)
    # Terminal signals reach the child directly. Keep waiting to reap it.
    signal.signal(signal.SIGINT, lambda *_: None)
    process = subprocess.Popen(["sh", "-c", command])
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"Command timed out after {timeout:g} seconds", file=sys.stderr, flush=True)
        os.killpg(os.getpgrp(), signal.SIGKILL)
        raise AssertionError("SIGKILL returned")
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
