"""resources profile: C-RES-01..02 quota readback and confirmed teardown."""

from __future__ import annotations

import json

import pytest

from tests.harness.sandbox.conformance.targets import Layout, guest_python

pytestmark = pytest.mark.asyncio

RESOURCES = {"cpu": 0.5, "memoryMiB": 256, "pids": 64}
CGROUP = (
    "import json,os\n"
    "path=open('/proc/self/cgroup').read().strip().splitlines()[-1].split(':',2)[2]\n"
    "values={'memory':[],'pids':[],'cpu':[]}\n"
    "while True:\n"
    " base='/sys/fs/cgroup'+('' if path=='/' else path)\n"
    " for name,file in (('memory','memory.max'),('pids','pids.max'),('cpu','cpu.max')):\n"
    "  try:values[name].append(open(os.path.join(base,file)).read().strip())\n"
    "  except OSError:pass\n"
    " if path in ('/',''):break\n"
    " path=os.path.dirname(path)\n"
    "print(json.dumps(values))\n"
)


def effective(values: dict) -> dict:
    """The tightest limit on the process's cgroup ancestry ('max' is unlimited)."""
    memory = [int(value) for value in values["memory"] if value != "max"]
    pids = [int(value) for value in values["pids"] if value != "max"]
    cpu = [
        int(quota) / int(period)
        for quota, period in (value.split() for value in values["cpu"])
        if quota != "max"
    ]
    return {
        "memory": min(memory, default=None),
        "pids": min(pids, default=None),
        "cpu": min(cpu, default=None),
    }


@pytest.mark.sandbox_contract("C-RES-01")
async def test_quotas_read_back_inside_the_workspace(sandbox_target):
    async with sandbox_target(Layout(resources=RESOURCES)) as target:
        result = await target.run(guest_python(CGROUP))
        assert result.exit_code == 0, result
        limits = effective(json.loads(result.stdout))
        assert limits["memory"] == RESOURCES["memoryMiB"] * 1024 * 1024, limits
        assert limits["pids"] == RESOURCES["pids"], limits
        assert limits["cpu"] == pytest.approx(RESOURCES["cpu"]), limits


@pytest.mark.sandbox_contract("C-RES-02")
async def test_stop_confirms_deletion_of_the_process_domain(sandbox_target):
    async with sandbox_target(Layout(resources=RESOURCES)) as target:
        spawned = await target.run(
            "(setsid sleep 300 >/dev/null 2>&1 &); (sleep 300 >/dev/null 2>&1 &);"
            " nohup sleep 300 >/dev/null 2>&1 & echo started"
        )
        assert spawned.exit_code == 0 and b"started" in spawned.stdout, spawned
        stopped = await target.stop()
        assert stopped.status == "confirmed-deleted", stopped
        again = await target.verify_absent()
        assert again.status == "confirmed-deleted", again
