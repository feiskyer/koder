"""SDK 0.24 compatibility for E2B's unprivileged default command user."""

from agents.sandbox.errors import ExecNonZeroError


def account_aware_client(client_type):
    """Retain the SDK client lifecycle while fixing trusted account materialization."""

    class AccountAwareE2BClient(client_type):
        def _wrap_session(self, inner, *, instrumentation=None):
            checked = inner._exec_checked_nonzero

            async def checked_setup(*command):
                if command and str(command[0]) in {"groupadd", "useradd", "usermod", "chgrp"}:
                    if str(command[0]) in {"groupadd", "useradd"}:
                        database = "group" if str(command[0]) == "groupadd" else "passwd"
                        existing = await inner.exec(
                            "getent", database, "--", command[-1], shell=False, user="root"
                        )
                        if existing.ok():
                            return existing
                        if existing.exit_code != 2:
                            raise ExecNonZeroError(
                                existing, command=("getent", database, "--", command[-1])
                            )
                    result = await inner.exec(
                        "sh",
                        "-c",
                        'PATH="$PATH:/usr/sbin:/sbin"; export PATH; exec "$@"',
                        "koder-account-setup",
                        *command,
                        shell=False,
                        user="root",
                    )
                    if not result.ok():
                        raise ExecNonZeroError(result, command=command)
                    return result
                return await checked(*command)

            # This SDK helper is used for declarative manifest setup, not model
            # shell tools. Keep the version-specific seam confined to this client.
            inner._exec_checked_nonzero = checked_setup
            return super()._wrap_session(inner, instrumentation=instrumentation)

    return AccountAwareE2BClient
