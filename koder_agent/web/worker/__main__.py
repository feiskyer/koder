"""``python -m koder_agent.web.worker --session <id> [koder options]``.

Runs one session through the ordinary harness runtime with the web frontend
bound, speaking the worker protocol on its stdio. Started by the gateway; not
a user-facing command.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from .channel import StdioChannel


async def _run(channel: StdioChannel, argv: list[str]) -> int:
    from koder_agent.harness.cli.entrypoint import build_runtime_request
    from koder_agent.harness.runtime import HarnessRuntime
    from koder_agent.ui.frontend import bind_frontend, claim_process, reset_frontend

    from .prompt import WebFrontend

    request = build_runtime_request(argv)
    if request.mode != "prompt" or request.first_arg is not None or "--session" not in argv:
        raise SystemExit("The session worker runs exactly one session: pass --session <id>.")
    claim_process()
    token = bind_frontend(WebFrontend(channel))
    try:
        return await HarnessRuntime(request=request).run()
    finally:
        reset_frontend(token)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    entrypoint = os.environ.pop("KODER_WEB_ENTRYPOINT", "")
    if entrypoint:
        sys.argv[0] = entrypoint
    channel = StdioChannel.claim()
    logging.basicConfig(level=logging.FATAL)
    code: int = 1
    error = ""
    try:
        from koder_agent.auth.copilot_native import install_native_executor
        from koder_agent.harness.termination import install_termination_handlers

        install_termination_handlers()
        with asyncio.Runner() as runner:
            install_native_executor(runner.get_loop())
            code = int(runner.run(_run(channel, arguments)) or 0)
    except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
        code = 0
    except SystemExit as exit_request:
        if isinstance(exit_request.code, int):
            code = exit_request.code
        else:
            code, error = 1, str(exit_request.code or "")
    except Exception as failure:
        from koder_agent.cli import _format_fatal_error

        code, error = 1, _format_fatal_error(failure)
    finally:
        channel.send({"type": "exit", "code": code, "error": error})
        channel.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
