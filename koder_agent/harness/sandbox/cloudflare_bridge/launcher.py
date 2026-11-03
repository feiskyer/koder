"""Owned Cloudflare workload launcher; uploaded by the bridge before user inputs."""

import ctypes
import errno
import importlib.util
import json
import os
import platform
import resource
import socket
import stat

WORKLOAD_UID = 10001
WORKLOAD_GID = 10001
MAX_CONFIGURATION_BYTES = 262144


def read_configuration(descriptor=0):
    """Read exactly the private prefix, leaving application stdin in the pipe."""
    data = bytearray()
    for _ in range(MAX_CONFIGURATION_BYTES):
        value = os.read(descriptor, 1)
        if value == b"\n":
            return json.loads(data)
        if not value:
            raise RuntimeError("incomplete Cloudflare launcher configuration")
        data.extend(value)
    raise RuntimeError("Cloudflare launcher configuration exceeds its limit")


def filter_program(machine):
    """Reject other ABIs, sockets and io_uring; permit only local socket pairs."""
    architectures = {
        "x86_64": (0xC000003E, 41, 53),
        "aarch64": (0xC00000B7, 198, 199),
    }
    if machine not in architectures:
        raise RuntimeError("unsupported seccomp architecture")
    architecture, socket_call, socketpair_call = architectures[machine]
    denied = 0x00050000 | errno.EPERM
    # BPF instructions are (code, jt, jf, k). Architecture mismatch kills,
    # including i386 compat; x32 has the x86_64 audit arch but a separate nr bit.
    return [
        (0x20, 0, 0, 4),
        (0x15, 1, 0, architecture),
        (0x06, 0, 0, 0x80000000),
        (0x20, 0, 0, 0),
        (0x45, 0, 1, 0x40000000),
        (0x06, 0, 0, denied),
        (0x15, 3, 0, 425),
        (0x15, 2, 0, 426),
        (0x15, 1, 0, 427),
        (0x05, 0, 0, 1),
        (0x06, 0, 0, denied),
        (0x15, 4, 0, socket_call),
        (0x15, 1, 0, socketpair_call),
        (0x06, 0, 0, 0x7FFF0000),
        (0x20, 0, 0, 16),
        (0x15, 1, 0, socket.AF_UNIX),
        (0x06, 0, 0, denied),
        (0x06, 0, 0, 0x7FFF0000),
    ]


def install_filter(prctl, machine):
    class Instruction(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        ]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    instructions = filter_program(machine)
    array = (Instruction * len(instructions))(*(Instruction(*item) for item in instructions))
    program = Program(len(array), array)
    if prctl(38, 1, 0, 0, 0) != 0 or prctl(22, 2, ctypes.byref(program), 0, 0) != 0:
        raise RuntimeError("Cloudflare workload seccomp installation failed")


def launch(payload):
    argv = payload["argv"]
    if not argv or os.geteuid() != 0 or platform.system() != "Linux":
        raise RuntimeError("Cloudflare workload launcher requires its root Linux control path")
    spec = importlib.util.spec_from_file_location(
        "koder_process_domain", "/root/koder-control/process_domain.py"
    )
    domain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(domain)
    domain.join(payload["cgroup"])
    # Native exec must provide pipe/Unix stdio, never a retained Internet socket.
    for descriptor in range(3):
        if stat.S_ISSOCK(os.fstat(descriptor).st_mode):
            with socket.socket(fileno=os.dup(descriptor)) as stream:
                if stream.family != socket.AF_UNIX:
                    raise RuntimeError("unexpected Internet stdio descriptor")
    maximum = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if maximum == resource.RLIM_INFINITY:
        maximum = 1_048_576
    os.closerange(3, maximum)
    os.setgroups([])
    os.setgid(WORKLOAD_GID)
    os.setuid(WORKLOAD_UID)
    libc = ctypes.CDLL(None, use_errno=True)
    install_filter(libc.prctl, platform.machine())
    os.chdir(payload["cwd"])
    os.execvpe(argv[0], argv, payload["env"])


if __name__ == "__main__":
    launch(read_configuration())
