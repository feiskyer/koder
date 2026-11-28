"""Owned Cloudflare workload launcher; uploaded by the bridge before user inputs."""

import ctypes
import errno
import fcntl
import importlib.util
import json
import os
import platform
import resource
import select
import socket
import stat
import struct

WORKLOAD_UID = 10001
WORKLOAD_GID = 10001
RELAY_UID = 10002
RELAY_GID = 10002
MAX_CONFIGURATION_BYTES = 262144

# Linux seccomp user notification constants (Linux 5.9+)
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_NEW_LISTENER = 1 << 3
SECCOMP_RET_USER_NOTIF = 0x7FC00000
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_ADDFD_FLAG_SETFD = 1 << 0
SECCOMP_IOCTL_NOTIF_RECV = 0xC0502100
SECCOMP_IOCTL_NOTIF_SEND = 0xC0182101
SECCOMP_IOCTL_NOTIF_ID_VALID = 0x40082102
SECCOMP_IOCTL_NOTIF_ADDFD = 0x40182103
CLONE_NEWNET = 0x40000000

_ARCH_TABLE = {
    # (audit_arch, sys_seccomp, socket, socketpair, connect, bind, sendto)
    "x86_64": (0xC000003E, 317, 41, 53, 42, 49, 44),
    "aarch64": (0xC00000B7, 277, 198, 199, 203, 200, 206),
}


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


def relay_filter_program(machine, *, private_netns: bool = False):
    """Seccomp BPF for RelayedForcedProxy.

    - Always kills arch mismatch and denies x32, io_uring, AF_INET6, SOCK_DGRAM
      (blocks UDP 53 platform DNS), and SOCK_RAW.
    - When ``private_netns=True`` (unshare(CLONE_NEWNET) with loopback only),
      permits AF_INET SOCK_STREAM directly since no eth0/DNS exists.
    - Otherwise (zero-privilege default), returns SECCOMP_RET_USER_NOTIF on
      SYS_connect / SYS_bind / SYS_sendto so the root supervisor inspects the
      destination sockaddr_in and injects a relay FD via SECCOMP_IOCTL_NOTIF_ADDFD
      without ever letting the kernel execute an untrusted connect().
    """
    if machine not in _ARCH_TABLE:
        raise RuntimeError("unsupported seccomp architecture")
    arch, _nr_seccomp, nr_socket, nr_socketpair, nr_connect, nr_bind, nr_sendto = _ARCH_TABLE[
        machine
    ]
    denied = 0x00050000 | errno.EPERM
    notif = SECCOMP_RET_ALLOW if private_netns else SECCOMP_RET_USER_NOTIF
    # Mask SOCK_TYPE bits (0xF) to reject SOCK_DGRAM(2) / SOCK_RAW(3) even with O_NONBLOCK/O_CLOEXEC.
    return [
        # 0: check audit arch
        (0x20, 0, 0, 4),
        (0x15, 1, 0, arch),
        (0x06, 0, 0, 0x80000000),
        # 3: reject x32 bit
        (0x20, 0, 0, 0),
        (0x45, 0, 1, 0x40000000),
        (0x06, 0, 0, denied),
        # 6: reject io_uring 425..427
        (0x15, 3, 0, 425),
        (0x15, 2, 0, 426),
        (0x15, 1, 0, 427),
        (0x05, 0, 0, 1),
        (0x06, 0, 0, denied),
        # 11: socketpair -> only AF_UNIX
        (0x15, 0, 4, nr_socketpair),
        (0x20, 0, 0, 16),
        (0x15, 1, 0, socket.AF_UNIX),
        (0x06, 0, 0, denied),
        (0x06, 0, 0, SECCOMP_RET_ALLOW),
        # 16: socket -> only (AF_INET, SOCK_STREAM) or (AF_UNIX, *)
        (0x15, 0, 8, nr_socket),
        (0x20, 0, 0, 16),
        (0x15, 4, 0, socket.AF_UNIX),
        (0x15, 0, 4, socket.AF_INET),
        (0x20, 0, 0, 24),
        (0x54, 0, 0, 0xF),  # BPF_ALU | BPF_AND | BPF_K
        (0x15, 0, 1, socket.SOCK_STREAM),
        (0x06, 0, 0, SECCOMP_RET_ALLOW),
        (0x06, 0, 0, denied),
        # 25: connect / bind / sendto -> USER_NOTIF (or ALLOW in private netns)
        (0x15, 3, 0, nr_connect),
        (0x15, 2, 0, nr_bind),
        (0x15, 1, 0, nr_sendto),
        (0x06, 0, 0, SECCOMP_RET_ALLOW),
        (0x06, 0, 0, notif),
    ]


def is_allowed_relay_sockaddr(raw_sockaddr: bytes, relay_port: int) -> bool:
    """Verify a Linux ``struct sockaddr_in`` targets exactly ``127.0.0.1:<relay_port>``."""
    if len(raw_sockaddr) < 8:
        return False
    family, port, addr = struct.unpack("=HH4s", raw_sockaddr[:8])
    return (
        family == socket.AF_INET
        and socket.ntohs(port) == int(relay_port)
        and addr == b"\x7f\x00\x00\x01"
    )


def try_private_loopback_netns(libc) -> bool:
    """Strategy B: isolate into a private empty netns with only ``lo`` if CAP_SYS_ADMIN permits."""
    try:
        if libc.unshare(CLONE_NEWNET) != 0:
            return False
        # Bring up lo via SIOCSIFFLAGS (IFF_UP | IFF_RUNNING = 0x41)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            ifreq = struct.pack("16sH14s", b"lo", 0x41, b"")
            fcntl.ioctl(sock.fileno(), 0x8914, ifreq)
        return True
    except OSError:
        return False


class _SeccompData(ctypes.Structure):
    _fields_ = [
        ("nr", ctypes.c_int),
        ("arch", ctypes.c_uint32),
        ("instruction_pointer", ctypes.c_uint64),
        ("args", ctypes.c_uint64 * 6),
    ]


class _SeccompNotif(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("pid", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("data", _SeccompData),
    ]


class _SeccompNotifResp(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("val", ctypes.c_int64),
        ("error", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class _SeccompNotifAddFd(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("srcfd", ctypes.c_uint32),
        ("newfd", ctypes.c_uint32),
        ("newfd_flags", ctypes.c_uint32),
    ]


def install_notif_filter(libc, machine):
    """Install ``relay_filter_program`` with NEW_LISTENER and return the notification fd."""
    if machine not in _ARCH_TABLE:
        raise RuntimeError("unsupported seccomp architecture")
    nr_seccomp = _ARCH_TABLE[machine][1]

    class Instruction(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        ]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    instructions = relay_filter_program(machine, private_netns=False)
    array = (Instruction * len(instructions))(*(Instruction(*item) for item in instructions))
    program = Program(len(array), array)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise RuntimeError("Cloudflare relay PR_SET_NO_NEW_PRIVS failed")
    notif_fd = libc.syscall(
        nr_seccomp,
        SECCOMP_SET_MODE_FILTER,
        SECCOMP_FILTER_FLAG_NEW_LISTENER,
        ctypes.byref(program),
    )
    if notif_fd < 0:
        raise RuntimeError(f"Cloudflare seccomp user_notif failed: errno={ctypes.get_errno()}")
    return int(notif_fd)


def _read_tracee_bytes(pid: int, addr: int, length: int) -> bytes:
    if length <= 0 or length > 128:
        return b""
    with open(f"/proc/{int(pid)}/mem", "rb", buffering=0) as mem:
        mem.seek(addr)
        return mem.read(length)


def supervise_relay_notif(notif_fd: int, child_pid: int, relay_port: int, machine: str) -> int:
    """Supervise ``SECCOMP_RET_USER_NOTIF`` connect/bind/sendto and inject relay FDs via ADDFD."""
    nr_connect = _ARCH_TABLE[machine][4]
    exit_status = 0
    try:
        while True:
            pid, status = os.waitpid(child_pid, os.WNOHANG)
            if pid == child_pid:
                exit_status = status
                break
            readable, _, _ = select.select([notif_fd], [], [], 0.05)
            if not readable:
                continue
            req = _SeccompNotif()
            try:
                fcntl.ioctl(notif_fd, SECCOMP_IOCTL_NOTIF_RECV, req)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.EINTR):
                    continue
                break
            resp = _SeccompNotifResp(id=req.id, val=0, error=-errno.EPERM, flags=0)
            if req.data.nr == nr_connect:
                target_fd = int(req.data.args[0])
                sockaddr_ptr = int(req.data.args[1])
                sockaddr_len = int(req.data.args[2])
                try:
                    raw = _read_tracee_bytes(req.pid, sockaddr_ptr, sockaddr_len)
                    # Confirm notification is still valid after reading tracee memory.
                    notif_id = ctypes.c_uint64(req.id)
                    fcntl.ioctl(notif_fd, SECCOMP_IOCTL_NOTIF_ID_VALID, notif_id)
                    if is_allowed_relay_sockaddr(raw, relay_port):
                        relay_sock = socket.create_connection(("127.0.0.1", int(relay_port)), 10)
                        try:
                            addfd = _SeccompNotifAddFd(
                                id=req.id,
                                flags=SECCOMP_ADDFD_FLAG_SETFD,
                                srcfd=relay_sock.fileno(),
                                newfd=target_fd,
                                newfd_flags=os.O_CLOEXEC,
                            )
                            fcntl.ioctl(notif_fd, SECCOMP_IOCTL_NOTIF_ADDFD, addfd)
                            resp.val = 0
                            resp.error = 0
                        finally:
                            relay_sock.close()
                except OSError as exc:
                    resp.error = -(exc.errno or errno.EPERM)
            try:
                fcntl.ioctl(notif_fd, SECCOMP_IOCTL_NOTIF_SEND, resp)
            except OSError:
                pass
    finally:
        os.close(notif_fd)
    if os.WIFEXITED(exit_status):
        return os.WEXITSTATUS(exit_status)
    if os.WIFSIGNALED(exit_status):
        return 128 + os.WTERMSIG(exit_status)
    return 1


def _send_fd(sock: socket.socket, fd: int) -> None:
    sock.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", fd))])


def _recv_fd(sock: socket.socket) -> int:
    _msg, ancdata, _flags, _addr = sock.recvmsg(1, socket.CMSG_SPACE(struct.calcsize("i")))
    for level, kind, data in ancdata:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            return struct.unpack("i", data[: struct.calcsize("i")])[0]
    raise RuntimeError("did not receive seccomp notification fd from workload child")


def install_filter(prctl, machine, *, instructions=None):
    class Instruction(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        ]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    instructions = filter_program(machine) if instructions is None else instructions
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
    libc = ctypes.CDLL(None, use_errno=True)
    machine = platform.machine()
    relay_port = payload.get("relay_port")
    if isinstance(relay_port, int) and 0 < relay_port < 65536:
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        child_pid = os.fork()
        if child_pid == 0:
            parent_sock.close()
            os.setgroups([])
            os.setgid(WORKLOAD_GID)
            os.setuid(WORKLOAD_UID)
            notif_fd = install_notif_filter(libc, machine)
            _send_fd(child_sock, notif_fd)
            os.close(notif_fd)
            child_sock.close()
            os.chdir(payload["cwd"])
            os.execvpe(argv[0], argv, payload["env"])
        child_sock.close()
        notif_fd = _recv_fd(parent_sock)
        parent_sock.close()
        code = supervise_relay_notif(notif_fd, child_pid, relay_port, machine)
        os._exit(code)
    os.setgroups([])
    os.setgid(WORKLOAD_GID)
    os.setuid(WORKLOAD_UID)
    install_filter(libc.prctl, machine)
    os.chdir(payload["cwd"])
    os.execvpe(argv[0], argv, payload["env"])


if __name__ == "__main__":
    launch(read_configuration())
