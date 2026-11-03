"""One-command byte/EOF supervisor, copied into the owned Daytona control directory.

The root launcher loads this source before dropping to the workload UID. All
three child pipes use bounded base64 records because Daytona's native input is
text and its output channel markers are not escaped. This is adapter EOF, not a
native Daytona stdin-close operation.
"""

import asyncio
import base64
import sys

CHUNK_BYTES = 65536
FRAME_BYTES = 4 * ((CHUNK_BYTES + 2) // 3) + 3


class OutputProtocol(asyncio.streams.FlowControlMixin):
    def __init__(self):
        super().__init__()
        self.closed = asyncio.get_running_loop().create_future()

    def connection_lost(self, error):
        super().connection_lost(error)
        if not self.closed.done():
            if error is None:
                self.closed.set_result(None)
            else:
                self.closed.set_exception(error)


async def supervise(argv, timeout):
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=FRAME_BYTES)
    input_transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
    )
    output_transports = []
    tasks = []
    child = None

    async def output(stream, pipe):
        transport, protocol = await loop.connect_write_pipe(OutputProtocol, pipe)
        output_transports.append(transport)
        writer = asyncio.StreamWriter(transport, protocol, None, loop)
        while data := await stream.read(CHUNK_BYTES):
            writer.write(b"D:" + base64.b64encode(data) + b"\n")
            await writer.drain()
        writer.write(b"E\n")
        await writer.drain()
        writer.close()
        # drain() only observes the high-water threshold. connection_lost runs
        # after close has flushed the remaining bytes, including the EOF frame.
        await protocol.closed

    async def input_data():
        while True:
            frame = await reader.readline()
            if frame == b"E\n":
                child.stdin.close()
                await child.stdin.wait_closed()
                return
            if not frame.startswith(b"D:") or not frame.endswith(b"\n") or len(frame) > FRAME_BYTES:
                raise ValueError("invalid Daytona stdin frame or missing explicit EOF")
            data = base64.b64decode(frame[2:-1], validate=True)
            if len(data) > CHUNK_BYTES:
                raise ValueError("Daytona stdin frame exceeds its limit")
            child.stdin.write(data)
            await child.stdin.drain()

    async def run():
        nonlocal child
        child = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        input_task = asyncio.create_task(input_data())
        exit_task = asyncio.create_task(child.wait())
        tasks.extend(
            (
                input_task,
                exit_task,
                asyncio.create_task(output(child.stdout, sys.stdout.buffer)),
                asyncio.create_task(output(child.stderr, sys.stderr.buffer)),
            )
        )
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if exit_task in done:
                input_task.cancel()
                pending.discard(input_task)
        return child.returncode

    try:
        return await asyncio.wait_for(run(), timeout)
    finally:
        for task in tasks:
            task.cancel()
        if child is not None and child.returncode is None:
            child.kill()
            await child.wait()
        await asyncio.gather(*tasks, return_exceptions=True)
        input_transport.close()
        for transport in output_transports:
            transport.close()


if __name__ == "__main__":
    try:
        status = asyncio.run(supervise(sys.argv[2:], float(sys.argv[1])))
    except TimeoutError:
        status = 124
    except Exception:
        # Failed framing must not become child output or a clean output EOF.
        status = 125
    sys.exit(status if status >= 0 else 128 - status)
