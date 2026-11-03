# Existing Cloudflare bridge upgrade

These files extend the **same Worker and Sandbox Durable Object binding**. They
do not create another relay, service or warm pool. The legacy `/v1` routes remain
available; controlled owner IDs are reserved from those routes.

`upstream.patch` targets cloudflare/sandbox-sdk commit
`b9231019e76896571cd35bd6a7982fdc73d6d6e7` (`@cloudflare/sandbox` 0.12.14,
`@cloudflare/containers` 0.3.7 for type checking). In that checkout, copy `control.ts`, `launcher.py`
and `assets.d.ts` into `bridge/worker/src/koder-control/`, then apply the patch
with `git apply`. Copy the shared `../process_domain.py` into
`bridge/worker/src/process_domain.py` as well. Keep the existing Sandbox/WarmPool bindings and migration tags.
Do not change scheduling policy to `durable_object`.

The patch's resource declarations match its pinned `standard-1` example
(4 vCPU/8192 MiB). Set them to the existing deployment's fixed instance limits
when that deployment differs. The initializer measures cgroup limits before
accepting inputs and rejects a looser or unavailable limit. `VERSION` is the
Worker version metadata binding. `SANDBOX_API_KEY` must be configured: the new
control prefix never allows anonymous requests. No secret is bundled here.

The image needs Linux x86_64 or aarch64, Python 3, `useradd`, a writable owned
cgroup-v2 domain with kill/events/freezer and thread-pidfd support, resource files
and seccomp.
The controlled launcher joins the protected workload domain before dropping to UID/GID 10001 and
installs inherited no-new-privileges/socket filtering, including
compat-ABI and io_uring rejection. Initialization probes the filter before any
workspace file is applied. Native Internet-off remains an outer boundary; its
platform DNS exception is not presented as complete network isolation.
Only `socketpair(AF_UNIX)` is permitted: new Unix socket connections are also
blocked so a guest DNS broker cannot bypass the Internet socket restriction.
Programs needing Unix socket listeners must use another backend/path.
Launcher configuration travels in a bounded private stdin prefix, not argv or
the privileged process environment. The launcher reads exactly that prefix and
leaves subsequent application/MCP stdin bytes untouched.

The protocol binds each generation to one named DO and boot label. Create intent
and closed tombstones are durable; inspect never starts compute. Deletion waits
for native destruction and checks `inspect()==null`. Separate native process byte
streams use framed HTTP responses and independent stdin/EOF requests. An unknown
process is not restarted. Sealing kills the protected cgroup and requires recursive empty readback; uncertain cleanup
destroys the container.

Expiry uses the existing Container `schedule()` API and DO alarm storage. It is
independent of Koder but is **not a hard native absolute TTL**; Python rejects
`requireNativeExpiry`. The initial version supports HostToolsOnly and fixed
resources, without exposed ports, mounts, configurable PID limits or transparent
online CLI networking.

This task ships and checks the upgrade code. Deployment and real-account
validation are separate operator actions and were not performed.
