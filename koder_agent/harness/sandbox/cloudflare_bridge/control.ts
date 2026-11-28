import { Sandbox } from "@cloudflare/sandbox";
import launcher from "./launcher.py";
import processDomain from "../process_domain.py";

export const PROTOCOL = "koder-control-v1";
const PREFIX = "/koder-control/v1";
const KEY = "koder.control.v1";
const LAUNCHER = "/root/koder-control/launch.py";
const PROCESS_DOMAIN = "/root/koder-control/process_domain.py";
const CONTROL_ENV = {
  PATH: "/usr/local/bin:/usr/bin:/bin",
  HOME: "/root",
  LANG: "C.UTF-8",
};
const MAX_BODY = 262144;

interface NativeProcess {
  pid: number;
  stdin?: WritableStream<Uint8Array> | null;
  stdout?: ReadableStream<Uint8Array> | null;
  stderr?: ReadableStream<Uint8Array> | null;
  exitCode: Promise<number>;
  kill(signal?: number): void;
  output(): Promise<{
    stdout: ArrayBuffer;
    stderr: ArrayBuffer;
    exitCode: number;
  }>;
}
interface NativeContainer {
  start(options: {
    enableInternet: boolean;
    labels: Record<string, string>;
  }): void;
  inspect(): Promise<{ image: string; labels: Record<string, string> } | null>;
  exec(
    argv: string[],
    options: {
      stdin?: "pipe" | ReadableStream<Uint8Array>;
      stdout?: "pipe";
      stderr?: "pipe";
      user: string;
      env: Record<string, string>;
      cwd?: string;
      signal?: AbortSignal;
    },
  ): Promise<NativeProcess>;
  destroy(reason?: string): Promise<void>;
}
export interface ControlEnv {
  Sandbox: DurableObjectNamespace<KoderSandbox>;
  SANDBOX_API_KEY: string;
  KODER_RESOURCE_CPU: string;
  KODER_RESOURCE_MEMORY_MIB: string;
  VERSION: { id: string };
}
type OwnerRecord = {
  owner: string;
  boot: string;
  phase: "starting" | "running" | "closing" | "closed";
  expires_at: number;
  absolute_expires_at: number | null;
  deployment: string;
  resources: { cpu: number; memory_mib: number };
  runtime?: Record<string, string>;
  control: { sequence: number; epoch: number; phase: string };
};
type ProcessRecord = {
  process: NativeProcess;
  writer?: WritableStreamDefaultWriter<Uint8Array>;
  exit_code: number | null;
  stream_closed: boolean;
  sequence: number;
  timer?: ReturnType<typeof setTimeout>;
};

function fail(message: string, status = 409): never {
  throw Object.assign(new Error(message), { status });
}
function limits(env: ControlEnv) {
  const cpu = Number(env.KODER_RESOURCE_CPU),
    memory_mib = Number(env.KODER_RESOURCE_MEMORY_MIB);
  if (
    !Number.isFinite(cpu) ||
    cpu <= 0 ||
    !Number.isSafeInteger(memory_mib) ||
    memory_mib <= 0 ||
    !env.VERSION?.id
  )
    fail("controlled deployment metadata is unavailable", 503);
  return { cpu, memory_mib };
}
function owner(value: unknown): string {
  if (typeof value !== "string" || !/^[0-9a-f]{32}$/.test(value))
    fail("invalid generation owner", 400);
  return value;
}
async function nameFor(value: string): Promise<string> {
  const bytes = new Uint8Array(
    await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value)),
  );
  return (
    "koder-" +
    Array.from(bytes)
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("")
      .slice(0, 32)
  );
}
async function body(request: Request): Promise<Uint8Array> {
  const reader = request.body?.getReader();
  if (!reader) return new Uint8Array();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const result = await reader.read();
      if (result.done) break;
      size += result.value.byteLength;
      if (size > MAX_BODY) fail("control request exceeds its limit", 413);
      chunks.push(result.value);
    }
  } finally {
    reader.releaseLock();
  }
  const joined = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return joined;
}
async function json(request: Request): Promise<Record<string, unknown>> {
  const value = JSON.parse(new TextDecoder().decode(await body(request)));
  if (!value || typeof value !== "object" || Array.isArray(value))
    fail("invalid control request", 400);
  return value;
}
function frame(channel: number, bytes: Uint8Array): Uint8Array {
  const value = new Uint8Array(bytes.byteLength + 5);
  value[0] = channel;
  new DataView(value.buffer).setUint32(1, bytes.byteLength);
  value.set(bytes, 5);
  return value;
}
function environment(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value))
    fail("invalid process environment", 400);
  for (const [key, item] of Object.entries(value)) {
    if (
      !key ||
      /[=\0]/.test(key) ||
      typeof item !== "string" ||
      item.includes("\0")
    )
      fail("invalid process environment", 400);
  }
  return value as Record<string, string>;
}

function launcherConfiguration(
  argv: string[],
  cwd: string,
  env: Record<string, string>,
  cgroup: string,
  relayPort?: number,
): Uint8Array {
  const body: Record<string, unknown> = { argv, cwd, env, cgroup };
  if (relayPort !== undefined) body.relay_port = relayPort;
  const prefix = new TextEncoder().encode(JSON.stringify(body) + "\n");
  if (prefix.byteLength > MAX_BODY)
    fail("launcher configuration exceeds its limit", 413);
  return prefix;
}
function controlStamp(value: unknown): OwnerRecord["control"] {
  const item = value as OwnerRecord["control"];
  if (
    !item ||
    !Number.isSafeInteger(item.sequence) ||
    item.sequence < 1 ||
    !Number.isSafeInteger(item.epoch) ||
    item.epoch < 0 ||
    ![
      "NEW",
      "STARTING",
      "SETUP",
      "SEALING",
      "RUN",
      "LOCKED",
      "CLOSING",
      "CLOSED",
    ].includes(item.phase)
  )
    fail("invalid control epoch", 400);
  return item;
}
function sameStamp(
  left: OwnerRecord["control"],
  right: OwnerRecord["control"],
): boolean {
  return (
    left.sequence === right.sequence &&
    left.epoch === right.epoch &&
    left.phase === right.phase
  );
}
async function authorized(request: Request, key: string): Promise<boolean> {
  if (!key) return false;
  const hashes = await Promise.all(
    [request.headers.get("Authorization") ?? "", `Bearer ${key}`].map((value) =>
      crypto.subtle.digest("SHA-256", new TextEncoder().encode(value)),
    ),
  );
  const left = new Uint8Array(hashes[0]),
    right = new Uint8Array(hashes[1]);
  let difference = 0;
  for (let index = 0; index < left.length; index++)
    difference |= left[index] ^ right[index];
  return difference === 0;
}

/** Export this class as the existing Wrangler Sandbox class, not a new binding. */
export class KoderSandbox extends Sandbox<ControlEnv> {
  private serial: Promise<unknown> = Promise.resolve();
  private processes = new Map<string, ProcessRecord>();

  private native(): NativeContainer {
    const container = this.ctx.container;
    if (
      !container ||
      typeof container.exec !== "function" ||
      typeof container.inspect !== "function"
    )
      fail("native container control API is unavailable", 503);
    return container;
  }
  private locked<T>(action: () => Promise<T>): Promise<T> {
    const result = this.serial.then(action, action);
    this.serial = result.catch(() => undefined);
    return result;
  }
  private async record(expected: string, running = true): Promise<OwnerRecord> {
    const value = await this.ctx.storage.get<OwnerRecord>(KEY);
    if (!value || value.owner !== expected)
      fail("generation owner mismatch", 403);
    if (
      running &&
      (value.phase !== "running" ||
        value.expires_at <= Date.now() ||
        value.deployment !== this.env.VERSION.id)
    )
      fail("generation is not admitted");
    return value;
  }
  private async inspect(value: OwnerRecord) {
    const actual = await this.native().inspect();
    if (
      actual &&
      (actual.labels.koder_owner !== value.owner ||
        actual.labels.koder_boot !== value.boot)
    )
      fail("native instance ownership changed");
    return actual;
  }
  private async scheduleExpiry(value: OwnerRecord) {
    this.deleteSchedules("koderExpiry");
    if (value.phase !== "closed")
      await this.schedule(
        new Date(value.expires_at),
        "koderExpiry",
        value.owner,
      );
  }
  async koderExpiry(expected: string): Promise<void> {
    await this.locked(async () => {
      const value = await this.record(owner(expected), false);
      if (value.phase === "closed") return;
      if (value.expires_at > Date.now()) return this.scheduleExpiry(value);
      await this.close(value, "Koder lease expired");
    });
  }
  private async close(value: OwnerRecord, reason: string) {
    value.phase = "closing";
    await this.ctx.storage.put(KEY, value);
    await this.inspect(value);
    await this.native().destroy(reason);
    if (await this.native().inspect())
      fail("native container deletion is unconfirmed");
    for (const handle of this.processes.values())
      if (handle.timer !== undefined) clearTimeout(handle.timer);
    this.processes.clear();
    value.phase = "closed";
    await this.ctx.storage.put(KEY, value);
    this.deleteSchedules("koderExpiry");
  }
  private async root(argv: string[], stdin?: Uint8Array, timeout = 10000) {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const expired = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        controller.abort();
        reject(new Error("controlled native command timed out"));
      }, timeout);
    });
    try {
      const work = (async () => {
        const process = await this.native().exec(argv, {
          user: "0:0",
          env: CONTROL_ENV,
          cwd: "/",
          signal: controller.signal,
          stdin: stdin ? new Blob([new Uint8Array(stdin)]).stream() : undefined,
        });
        const result = await process.output();
        if (result.exitCode !== 0) fail("controlled native command failed");
        return new Uint8Array(result.stdout);
      })();
      return await Promise.race([work, expired]);
    } finally {
      clearTimeout(timer!);
    }
  }
  private async domain(action: "create" | "verify" | "seal", value: OwnerRecord) {
    const path = "/sys/fs/cgroup/" + (await nameFor(value.owner));
    const report = JSON.parse(new TextDecoder().decode(await this.root([
      "python3", "-I", PROCESS_DOMAIN, action, path,
    ])));
    if (typeof report.error === "string") fail("workload process domain: " + report.error);
    if (report.path !== path || report.populated !== false) fail("workload process domain is unconfirmed");
    return path;
  }
  private async provision(value: OwnerRecord) {
    await this.root(
      [
        "python3",
        "-I",
        "-c",
        `import os,pwd,subprocess,sys
try: account=pwd.getpwnam('koder-workload')
except KeyError:
 subprocess.run(['useradd','-u','10001','-U','-m','-s','/bin/sh','koder-workload'],check=True)
 account=pwd.getpwnam('koder-workload')
if (account.pw_uid,account.pw_gid)!=(10001,10001):raise RuntimeError('workload identity mismatch')
os.makedirs('/root/koder-control',mode=0o700,exist_ok=True)
os.chmod('/root/koder-control',0o700)
with open('${LAUNCHER}','wb') as target:target.write(sys.stdin.buffer.read())
os.chmod('${LAUNCHER}',0o500)
`,
      ],
      new TextEncoder().encode(launcher),
    );
    await this.root([
      "python3", "-I", "-c",
      `import os,sys
with open('${PROCESS_DOMAIN}','wb') as target:target.write(sys.stdin.buffer.read())
os.chmod('${PROCESS_DOMAIN}',0o500)`,
    ], new TextEncoder().encode(processDomain));
    const group = await this.domain("create", value);
    const script = `import ctypes,hashlib,json,os,platform,socket
from pathlib import Path
for family in (socket.AF_INET,socket.AF_INET6,socket.AF_UNIX):
 try: socket.socket(family,socket.SOCK_DGRAM)
 except PermissionError: pass
 else: raise RuntimeError('Internet socket admitted')
pair=socket.socketpair();pair[0].close();pair[1].close()
libc=ctypes.CDLL(None)
if os.getuid()!=10001 or libc.prctl(21,0,0,0,0)!=2 or libc.prctl(39,0,0,0,0)!=1:raise RuntimeError('launcher boundary missing')
status=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
if any(int(status[key].strip(),16) for key in ('CapEff','CapPrm','CapAmb')):raise RuntimeError('workload retained capabilities')
def digest(path):
 with open(path,'rb') as source:data=source.read(33554433)
 if len(data)>33554432:raise RuntimeError('runtime identity exceeds limit')
 return hashlib.sha256(data).hexdigest()
print(json.dumps({'os':platform.system(),'architecture':platform.machine(),'python_sha256':digest('/usr/bin/python3'),'shell_sha256':digest('/bin/sh'),'seccomp':'2','no_new_privs':'1','capabilities':'0','network':'socketpair-only','process_domain':'cgroup-v2'}))`;
    const runtime = JSON.parse(
      new TextDecoder().decode(
        await this.root(
          ["python3", "-I", LAUNCHER],
          launcherConfiguration(
            ["python3", "-I", "-c", script],
            "/",
            CONTROL_ENV,
            group,
          ),
        ),
      ),
    );
    const cgroup = JSON.parse(
      new TextDecoder().decode(
        await this.root([
          "python3",
          "-I",
          "-c",
          `import json
from pathlib import Path
cpu=Path('/sys/fs/cgroup/cpu.max').read_text().split()
memory=Path('/sys/fs/cgroup/memory.max').read_text().strip()
if cpu[0]=='max' or memory=='max':raise RuntimeError('fixed resource limits unavailable')
print(json.dumps({'cpu':int(cpu[0])/int(cpu[1]),'memory_mib':int(memory)/1048576}))`,
        ]),
      ),
    );
    const requested = limits(this.env);
    if (cgroup.cpu > requested.cpu || cgroup.memory_mib > requested.memory_mib)
      fail("native resources exceed deployment declaration");
    return { runtime, resources: cgroup };
  }
  private async seal(value: OwnerRecord) {
    if (!(await this.inspect(value))) return;
    try {
      await this.domain("seal", value);
    } catch (error) {
      await this.close(value, "Unconfirmed workload cleanup");
      throw error;
    }
  }
  private async sealCurrent(value: OwnerRecord) {
    const current = await this.record(value.owner, false);
    if (
      current.phase === "running" &&
      current.boot === value.boot &&
      sameStamp(current.control, value.control)
    )
      await this.seal(current);
  }

  private async openProcess(
    request: Request,
    command: string[],
    cwd: string,
    value: OwnerRecord,
  ): Promise<NativeProcess> {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let aborted: () => void;
    const interrupted = new Promise<never>((_, reject) => {
      const stop = (reason: string) => {
        controller.abort();
        reject(new Error(reason));
      };
      timer = setTimeout(() => stop("native process opening timed out"), 20000);
      aborted = () => stop("native process opening cancelled");
      request.signal.addEventListener("abort", aborted, { once: true });
      if (request.signal.aborted) aborted();
    });
    const pending = Promise.resolve().then(() =>
      this.native().exec(command, {
        stdin: "pipe",
        stdout: "pipe",
        stderr: "pipe",
        user: "0:0",
        env: CONTROL_ENV,
        cwd,
        signal: controller.signal,
      }),
    );
    try {
      return await Promise.race([pending, interrupted]);
    } catch (error) {
      controller.abort();
      // Release the serialized request so owner DELETE/alarm can destroy the
      // container even if native exec never returns. Retire a late handle too.
      void pending.then(
        (process) => {
          try { process.kill(9); } catch {}
        },
        () => {},
      );
      value.phase = "closing";
      await this.ctx.storage.put(KEY, value);
      throw error;
    } finally {
      clearTimeout(timer!);
      request.signal.removeEventListener("abort", aborted!);
    }
  }

  private stream(
    request: Request,
    id: string,
    handle: ProcessRecord,
    value: OwnerRecord,
  ): Response {
    let ended = false;
    const demand = new Set<() => void>();
    const wake = () => {
      for (const next of demand) next();
      demand.clear();
    };
    const cleanup = async () => {
      if (ended) return;
      ended = true;
      wake();
      await this.locked(() => this.sealCurrent(value));
    };
    const stream = new ReadableStream<Uint8Array>({
      start: (controller) => {
        const emit = async (channel: number, data: Uint8Array) => {
          for (let offset = 0; offset < data.byteLength; offset += 65536) {
            while (!ended && (controller.desiredSize ?? 0) <= 0)
              await new Promise<void>((resolve) => demand.add(resolve));
            if (ended) return;
            controller.enqueue(
              frame(channel, data.subarray(offset, offset + 65536)),
            );
          }
        };
        const pump = async (
          channel: number,
          readable?: ReadableStream<Uint8Array> | null,
        ) => {
          if (!readable)
            fail("native process did not supply separate output streams");
          const reader = readable.getReader();
          try {
            while (!ended) {
              const chunk = await reader.read();
              if (chunk.done) break;
              await emit(channel, chunk.value);
            }
          } finally {
            reader.releaseLock();
          }
        };
        void (async () => {
          try {
            await Promise.all([
              pump(1, handle.process.stdout),
              pump(2, handle.process.stderr),
            ]);
            const code = await handle.process.exitCode;
            const bytes = new Uint8Array(4);
            new DataView(bytes.buffer).setInt32(0, code);
            await emit(3, bytes);
            if (!ended) {
              ended = true;
              handle.stream_closed = true;
              if (handle.timer !== undefined) clearTimeout(handle.timer);
              controller.close();
            }
          } catch (error) {
            if (!ended) controller.error(error);
            await cleanup();
          }
        })();
      },
      pull: wake,
      cancel: cleanup,
    });
    request.signal.addEventListener(
      "abort",
      () => {
        void cleanup();
      },
      { once: true },
    );
    return new Response(stream, {
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Koder-Process": id,
        "X-Koder-Protocol": PROTOCOL,
      },
    });
  }

  override async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith(PREFIX + "/")) return super.fetch(request);
    try {
      const result = await this.control(request, url);
      result.headers.set(
        "X-Koder-Namespace",
        this.env.Sandbox.idFromName(PROTOCOL).toString(),
      );
      return result;
    } catch (error) {
      return Response.json(
        { error: error instanceof Error ? error.message : "control failure" },
        {
          status: (error as { status?: number }).status ?? 500,
          headers: {
            "X-Koder-Namespace":
              this.env.Sandbox.idFromName(PROTOCOL).toString(),
          },
        },
      );
    }
  }
  private async control(request: Request, url: URL): Promise<Response> {
    const parts = url.pathname.slice(PREFIX.length + 1).split("/");
    const expected = owner(request.headers.get("X-Koder-Owner"));
    if (parts[0] !== "sandboxes" || parts[1] !== (await nameFor(expected)))
      fail("owner route mismatch", 403);
    const operation = parts.slice(2).join("/");
    if (request.method === "POST" && operation === "create")
      return this.locked(async () => {
        const input = await json(request);
        const fixed = limits(this.env),
          requested = input.resources as Record<string, unknown>;
        const expires = input.expires_at as number,
          absolute = input.absolute_expires_at as number | null;
        if (
          !Number.isSafeInteger(expires) ||
          expires <= Date.now() ||
          expires > Date.now() + 60000 ||
          (absolute !== null &&
            (!Number.isSafeInteger(absolute) || expires > absolute))
        )
          fail("invalid native lease", 400);
        if (
          !requested ||
          Object.entries(requested).some(
            ([key, val]) =>
              val !== null &&
              (key === "pids" || val !== fixed[key as keyof typeof fixed]),
          )
        )
          fail("requested resource limit differs from fixed deployment", 400);
        const old = await this.ctx.storage.get<OwnerRecord>(KEY);
        if (old) {
          if (
            old.owner !== expected ||
            old.phase !== "running" ||
            old.deployment !== this.env.VERSION.id
          )
            fail("allocation cannot be replayed");
          if (!(await this.inspect(old)))
            fail("owned allocation disappeared; recreation is forbidden");
          return Response.json({ protocol: PROTOCOL, ...old, running: true });
        }
        if (await this.native().inspect())
          fail("unowned container already exists");
        const value: OwnerRecord = {
          owner: expected,
          boot: crypto.randomUUID(),
          phase: "starting",
          expires_at: expires,
          absolute_expires_at: absolute,
          deployment: this.env.VERSION.id,
          resources: fixed,
          control: controlStamp(input.control),
        };
        await this.ctx.storage.put(KEY, value);
        await this.scheduleExpiry(value);
        try {
          this.native().start({
            enableInternet: false,
            labels: { koder_owner: expected, koder_boot: value.boot },
          });
          const measured = await this.provision(value);
          await this.seal(value);
          if (!(await this.inspect(value)))
            fail("controlled container did not become ready");
          value.runtime = measured.runtime;
          value.resources = measured.resources;
          value.phase = "running";
          await this.ctx.storage.put(KEY, value);
          return Response.json({ protocol: PROTOCOL, ...value, running: true });
        } catch (error) {
          await this.close(value, "Controlled initialization failed");
          throw error;
        }
      });
    if (request.method === "GET" && !operation) {
      const value = await this.ctx.storage.get<OwnerRecord>(KEY);
      if (!value)
        return Response.json({
          protocol: PROTOCOL,
          owner: expected,
          phase: "absent",
          running: false,
        });
      if (value.owner !== expected) fail("owner mismatch", 403);
      return Response.json({
        protocol: PROTOCOL,
        ...value,
        running: !!(await this.inspect(value)),
      });
    }
    if (request.method === "DELETE" && !operation)
      return this.locked(async () => {
        let value = await this.ctx.storage.get<OwnerRecord>(KEY);
        if (!value) {
          if (await this.native().inspect()) fail("unowned container exists");
          value = {
            owner: expected,
            boot: crypto.randomUUID(),
            phase: "closed",
            expires_at: Date.now(),
            absolute_expires_at: null,
            deployment: this.env.VERSION.id,
            resources: limits(this.env),
            control: { sequence: 1, epoch: 0, phase: "CLOSED" },
          };
          await this.ctx.storage.put(KEY, value); // Stops a late create from resurrecting this ID.
        } else {
          if (value.owner !== expected) fail("owner mismatch", 403);
          await this.close(value, "Koder stopped generation");
        }
        return Response.json({ protocol: PROTOCOL, ...value, running: false });
      });
    const value = await this.record(expected);
    if (!(await this.inspect(value)))
      fail("owned container stopped; recreation is forbidden");
    this.renewActivityTimeout();
    if (request.method === "POST" && operation === "lease")
      return this.locked(async () => {
        const value = await this.record(expected);
        if (!(await this.inspect(value))) fail("owned instance disappeared");
        const input = await json(request),
          expires = input.expires_at as number;
        const stamp = controlStamp(input.control);
        if (stamp.sequence < value.control.sequence)
          return Response.json({ protocol: PROTOCOL, ...value, running: true });
        if (
          stamp.sequence === value.control.sequence &&
          !sameStamp(stamp, value.control)
        )
          fail("control epoch changed");
        if (
          !Number.isSafeInteger(expires) ||
          expires <= Date.now() ||
          expires > Date.now() + 60000 ||
          (value.absolute_expires_at !== null &&
            expires > value.absolute_expires_at)
        )
          fail("invalid lease update", 400);
        value.expires_at = expires;
        value.control = stamp;
        await this.ctx.storage.put(KEY, value);
        await this.scheduleExpiry(value);
        return Response.json({ protocol: PROTOCOL, ...value, running: true });
      });
    if (request.method === "POST" && operation === "seal")
      return this.locked(async () => {
        const current = await this.record(expected),
          input = await json(request),
          stamp = controlStamp(input.control);
        if (stamp.sequence < current.control.sequence)
          return Response.json({ stopped: false, stale: true });
        if (
          stamp.sequence === current.control.sequence &&
          !sameStamp(stamp, current.control)
        )
          fail("control epoch changed");
        current.control = stamp;
        await this.ctx.storage.put(KEY, current);
        await this.seal(current);
        return Response.json({ stopped: true });
      });
    if (request.method === "POST" && operation === "processes")
      return this.locked(async () => {
        const value = await this.record(expected);
        if (!(await this.inspect(value))) fail("owned instance disappeared");
        const input = await json(request),
          argv = input.argv as string[],
          timeout = input.timeout as number | null;
        if (!sameStamp(controlStamp(input.control), value.control))
          fail("process admission epoch changed");
        if (
          !Array.isArray(argv) ||
          !argv.length ||
          argv.some((v) => typeof v !== "string" || v.includes("\0")) ||
          (timeout !== null &&
            (!Number.isFinite(timeout) || timeout <= 0 || timeout > 86400))
        )
          fail("invalid process request", 400);
        if (this.processes.size >= 128)
          fail("process receipt capacity reached", 429);
        const cwd = input.cwd as string;
        if (
          typeof cwd !== "string" ||
          !cwd.startsWith("/") ||
          cwd.includes("\0")
        )
          fail("invalid process directory", 400);
        const user = input.user;
        if (user !== "root" && user !== "workload" && user !== "relay")
          fail("invalid process identity", 400);
        const env = environment(input.env);
        const rawRelayPort = input.relay_port;
        let relayPort: number | undefined;
        if (rawRelayPort !== undefined && rawRelayPort !== null) {
          if (
            typeof rawRelayPort !== "number" ||
            !Number.isInteger(rawRelayPort) ||
            rawRelayPort <= 0 ||
            rawRelayPort > 65535
          )
            fail("invalid relay_port", 400);
          relayPort = rawRelayPort;
        }
        const configuration =
          user === "workload"
            ? launcherConfiguration(
                argv,
                cwd,
                env,
                "/sys/fs/cgroup/" + (await nameFor(value.owner)),
                relayPort,
              )
            : undefined;
        const command =
          user === "root"
            ? argv
            : user === "relay"
              ? ["python3", "-I", "-c", "import ctypes,os,sys; assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0; os.setgroups([]); os.setgid(10002); os.setuid(10002); os.execvp(sys.argv[1],sys.argv[1:])", ...argv]
              : ["python3", "-I", LAUNCHER];
        const process = await this.openProcess(
          request, command, user === "root" ? cwd : "/", value,
        );
        if (!process.stdin || !process.stdout || !process.stderr) {
          await this.seal(value);
          fail("native process lacks separate streams");
        }
        const id = crypto.randomUUID();
        const handle: ProcessRecord = {
          process,
          writer: process.stdin.getWriter(),
          exit_code: null,
          stream_closed: false,
          sequence: value.control.sequence,
          timer:
            timeout === null
              ? undefined
              : setTimeout(() => {
                  void this.locked(() => this.sealCurrent(value));
                }, timeout * 1000),
        };
        this.processes.set(id, handle);
        void process.exitCode.then(
          (code) => {
            handle.exit_code = code;
          },
          () => {
            void this.locked(() => this.sealCurrent(value));
          },
        );
        if (configuration) {
          let timer: ReturnType<typeof setTimeout>;
          let abortHandoff: () => void;
          try {
            await Promise.race([
              handle.writer!.write(configuration),
              new Promise<never>((_, reject) => {
                timer = setTimeout(
                  () => reject(new Error("launcher handoff timed out")),
                  timeout === null ? 10000 : Math.min(10000, timeout * 1000),
                );
                abortHandoff = () =>
                  reject(new Error("launcher handoff cancelled"));
                request.signal.addEventListener("abort", abortHandoff, {
                  once: true,
                });
                if (request.signal.aborted) abortHandoff();
              }),
            ]);
          } catch (error) {
            try {
              process.kill(9);
            } finally {
              await this.close(value, "Launcher handoff failed");
            }
            throw error;
          } finally {
            clearTimeout(timer!);
            request.signal.removeEventListener("abort", abortHandoff!);
          }
        }
        return this.stream(request, id, handle, value);
      });
    const match = /^processes\/([0-9a-f-]+)(\/stdin)?$/.exec(operation);
    if (!match) fail("unknown controlled route", 404);
    const handle = this.processes.get(match[1]);
    if (!handle) fail("process handle unavailable; do not replay", 410);
    if (match[2]) {
      if (!handle.writer) fail("stdin is closed");
      if (request.method === "POST") {
        if (handle.sequence !== value.control.sequence)
          fail("stdin admission epoch changed");
        await handle.writer.write(await body(request));
      } else if (request.method === "DELETE") {
        await handle.writer.close();
        handle.writer.releaseLock();
        handle.writer = undefined;
      } else fail("unsupported process method", 405);
      return new Response(null, { status: 204 });
    }
    if (request.method === "GET")
      return Response.json({ exit_code: handle.exit_code });
    if (request.method === "DELETE") {
      return this.locked(async () => {
        const current = await this.record(expected, false);
        if (current.phase === "closed") return new Response(null, { status: 204 });
        if (this.processes.get(match[1]) !== handle)
          fail("process handle changed", 410);
        if (
          handle.exit_code === null &&
          handle.sequence !== current.control.sequence
        )
          fail("old process exit is unconfirmed; current phase was not stopped");
        if (
          (handle.exit_code === null || !handle.stream_closed) &&
          handle.sequence === current.control.sequence
        )
          await this.sealCurrent(current);
        if (handle.timer !== undefined) clearTimeout(handle.timer);
        this.processes.delete(match[1]);
        return new Response(null, { status: 204 });
      });
    }
    fail("unsupported process method", 405);
  }
}

/** Wrap the existing bridge handler. This does not create another Worker/service. */
export function withKoderControl<T>(
  legacy: ExportedHandler<T>,
): ExportedHandler<T & ControlEnv> {
  return {
    ...legacy,
    async fetch(request, env, ctx) {
      const url = new URL(request.url);
      if (/\/v1\/sandbox\/koder-[0-9a-f]+(?:\/|$)/.test(url.pathname))
        return new Response("Reserved controlled owner", { status: 403 });
      if (!url.pathname.startsWith(PREFIX + "/"))
        return legacy.fetch!.call(legacy, request, env, ctx);
      if (!(await authorized(request, env.SANDBOX_API_KEY)))
        return new Response("Unauthorized", { status: 401 });
      if (url.pathname === PREFIX + "/capabilities" && request.method === "GET")
        return Response.json({
          protocol: PROTOCOL,
          scheduling: "default",
          network: "host_tools",
          relay: true,
          expiry: "durable-object-alarm",
          stdio: true,
          deployment: env.VERSION.id,
          namespace: env.Sandbox.idFromName(PROTOCOL).toString(),
          resources: limits(env),
        });
      const match = new RegExp(
        `^${PREFIX}/sandboxes/(koder-[0-9a-f]{32})(?:/|$)`,
      ).exec(url.pathname);
      if (!match) return new Response("Not Found", { status: 404 });
      return env.Sandbox.get(env.Sandbox.idFromName(match[1])).fetch(request);
    },
  };
}
