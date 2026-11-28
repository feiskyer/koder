# Sandbox Guide

Koder can give an agent an isolated workspace that stays alive across its conversation turns. Model file and command tools use the same workspace. The host checkout changes only when you explicitly export files.

Start with the steps below, then use these references for your task:

- [Choose a backend](#backends) and [configure cloud credentials](sandbox-cloud-acceptance.md).
- [Files, snapshots, and remote storage](sandbox-storage.md).
- [Skills](#skills-in-the-workspace), [memory](#memory-in-the-workspace), and [compaction](#sdk-compaction).
- [Tool approvals](#pause-and-continue-tool-approvals) and [troubleshooting](#troubleshooting).
- [Backend validation](sandbox-validation.md), including resource cleanup.

## Quick Start

Open Koder in your project directory. The following `/sandbox` commands go in
Koder's interactive prompt, not in your terminal shell. Check the current state:

```bash
/sandbox status
```

Enable sandboxing:

```bash
/sandbox enable
```

Koder prints the available backend choices. For local containers, start Docker,
then select it and save the choice to the project-local settings file:

```bash
/sandbox enable docker
```

Use `e2b` after configuring its API key. The ordinary macOS `unix-local` path has
[network and filesystem limitations](#network-policy). Its version 1 controls
require the [optional signed runtime](../koder_agent/harness/sandbox/macos_native/README.md).

Ask Koder to make a small change, such as "Create output/report.md with a summary
of this project's README." The first workspace task imports the project. Later
turns keep the same workspace, and the host file stays unchanged until export.

After checking the result, export the files you want to keep:

```bash
/sandbox workspace
/sandbox export output/report.md
```

Save a checkpoint or finish the session:

```bash
/sandbox snapshot
/sandbox snapshots
/sandbox close
```

`/sandbox disable` turns off sandbox execution for subsequent tasks.

Export paths are relative to the sandbox working directory. Export asks for host
write authorization separately and refuses to overwrite a host file changed
since import or the previous export. Closing saves a snapshot and recovery
metadata before releasing compute. Resuming the same conversation restores its
saved workspace on the next sandbox task, with the original import/export
baselines. Current temporary environment values are rebuilt; host files are not
copied over saved edits.

`/sandbox snapshots` lists saved IDs. `/sandbox recover <id>` closes the current
workspace and restores the selected snapshot. If a prior run did not close
normally, automatic recovery is refused; `/sandbox recover` explicitly selects
its last saved snapshot. `/sandbox fresh` starts a new workspace on the next
task and retains previous snapshot files. Changed sandbox configuration also
requires a fresh workspace or restoring the previous configuration.
File recovery and a fresh workspace discard any pending agent workflow; they do
not replay its interrupted tools.

## Version 1 controls and Vault

Set `sandbox.version` to `1` to select the enhanced workspace contract. Version 1
keeps separate SETUP and RUN network policies, records preparation and sealing
receipts, and applies workspace deadlines. Legacy configurations retain their
existing behavior.

After editing network settings or supported existing manifest sources,
`/sandbox setup --reload` shows the old and new
scope for approval and applies it at a stopped workspace boundary. Add
`--step N` or `--timeout 30 -- command args...` to run an explicit setup command.
When bootstrap definitions change, `--step N` selects from the new list; plain
`--reload` updates the list without running it. Changed recipes on existing package
IDs prepare the current workspace bytes. Credential binding changes retain their
separate scope approval before any Vault read or mutation.
Current work, cumulative input usage and workspace lifetime are preserved. Changed
top-level GitRepo host/repo/ref/subpath or LocalDir src values use frozen B/H/W
comparison; local source updates require an existing full-root capability with a
matching import baseline. A simultaneous capability change projects its selected
resources from the full source; the writable manifest and export binding retain
the full source view. Other packages prepare current workspace bytes.
Vault-backed consumers need a fresh bind; legacy MCP clients retain their cache
behavior. Active descendants stop first. Those with unchanged settings regain the
parent's limits; those whose own settings changed stay locked for a node-specific
reload. Their declarations remain unchanged. A transport or proxy-route change
rebuilds the same backend under the new constraints before fetch or setup starts.
New or changed capability declarations use frozen inputs; removing a declaration
retires its consumers and retains its workspace files.
Restore a removed ID with its retained declaration before rebinding it.
Incomplete source updates retain their candidates
and preimages and never replay an unknown fetch or setup.

`sandbox.limits.inputs` bounds project inputs, capability packages and returned
MCP content copied into one workspace generation:
`maxBytes` and `stagingBytes` default to 1 GiB, `maxFileBytes` to 50 MiB,
`maxEntries` to 20,000 visited entries, and `timeoutSeconds` to 120 seconds for
preparation and initial transfer. Directory scans count excluded names without
descending into excluded directories. Local packages, Git packages, and manifest
files share the byte and entry budget; host copies consume the staging budget.
Package views reuse frozen bytes without charging the source twice. The initial
deadline includes eager packages, project preparation and initial transfer. A
later lazy package has its own bounded transfer deadline and consumes the
remaining generation budget. Exceeding a limit removes incomplete staging and
prevents publication. Input counts and bytes are retained in workspace records
and import audit events. Child and handoff limits cannot exceed inherited bounds.

The first release imports one project manifest per workspace generation.
Capability packages and MCP artifacts keep their smaller per-channel hard caps
in addition to the shared limits. These limits do not represent cumulative
network billing across generations. Restoring saved bytes does not charge them
again. Recovery upgrades older budgets when the saved counters, package and MCP
records, and sealed snapshot prove the full input usage. The upgrade adds legacy
MCP usage once and records its source format, algorithm version, and a digest of
the original record. It does not read the current host project to reconstruct
old usage.

Records with missing staging counts, local package traversal, or incomplete
history display `input_budget: unknown` in `/sandbox workspace`. They can restore,
read, and export existing files, but require a fresh generation before adding
inputs. Recovery never treats missing usage as zero or extends the workspace deadline.

Static outbound credentials are stored in a local encrypted Vault. Initialize it
with the system Keychain, then import one credential through a masked prompt:

```bash
koder vault init
koder vault import vault://github/work
koder vault list
koder vault remove vault://github/work --expected-revision 1
```

Use `--passphrase` on each Vault command to use a passphrase instead of Keychain.
Initialization asks for it twice. For non-interactive use, `--unlock-fd N` reads
the passphrase and `--secret-fd M` reads the imported UTF-8 value from separate
protected descriptors. Descriptors must refer to private, user-owned read-only
files or pipes; values are consumed exactly, including trailing newlines. Secret
values are not accepted as command arguments. Importing over an existing record
requires its `--expected-revision`.

Inside a running session, `/vault unlock`, `/vault unlock --passphrase` or
`/vault unlock --fd N` unlocks that Koder process's store. `/vault lock` revokes
the workspaces using its credentials. `--vault-unlock-fd N` provides the same
protected input when starting a non-interactive agent. Existing OAuth records are
migrated only by an explicit `vault migrate-provider <provider>` or
`vault migrate-mcp <server>` command.

For MCP, add `--plugin NAME` or `--agent-file PATH` to select one installed
plugin or user/project agent declaration. These options read only the selected
source; they do not enable plugins, approve MCP execution or connect a server.
An agent file must contain an inline declaration; named references use the
ordinary migration command. The result reports the configuration, source cache
and destination Vault. Inside a prepared workspace, `/vault migrate-mcp` uses
that workspace's frozen configuration, including `/vault node KEY migrate-mcp`
for a native child. Migration still requires a separate explicit bind.

In a prepared workspace, migration closes the selected server's old connections
and stops unfinished connection setup before switching storage. It stays pending
until `/vault bind-mcp SERVER`; other servers keep their connections. If migration
is cancelled or cleanup fails, the selected server remains paused and cleanup
can be retried. A stopped request with an unknown result is not replayed.

An independent CLI migration also waits for participating workspace sessions
using the same credential. The old cache remains until their connections and
unfinished connection setup have stopped. A timeout leaves a pending migration
that can be retried; it does not enable plaintext fallback or bind a workspace.

If a migrated MCP credential has expired without a usable refresh token, was
removed, or its issuer changed, `/vault rebind-mcp SERVER` can request a new
browser authorization. Review the issuer and endpoints in the additional
approval. New credentials go directly to the Vault; concurrent deletion or
replacement cannot be overwritten by a late authorization result. Ordinary
`bind-mcp` does not start a new login.

For Copilot, `koder vault migrate-provider github_copilot` encrypts the selected
GitHub/Copilot cache pair and reports its two source paths. It waits for Koder's
native cache work before switching the persistent route. Inside an enabled
workspace, `/vault bind-provider github_copilot` separately approves that
credential and its API origin; migration itself does not grant model access.

After migration, `koder auth login github_copilot` and `auth revoke` use the
routed Vault. Add `--passphrase` or `--unlock-fd N` to unlock it. Login publishes
only if its one-shot attempt and credential revision are still current; a
replacement needs a new workspace bind. `auth status --json` reports route
metadata without decrypting tokens. Copilot revocation removes local Vault
credentials; GitHub OAuth app authorization is managed separately in GitHub
settings. Native cache files recreated by external programs are not used by the
migrated route.

Running workspaces pin credential revisions. Removing or replacing a record
through another CLI invocation revokes the old access instead of switching it
to the new value. New requests check the stored revisions before sending their
business bytes. An in-process check also closes idle connections after detecting
a change; it runs every second, with additional local storage and lock latency.
Revocation cannot recall bytes already sent or undo completed remote operations,
and interrupted requests are not automatically replayed.

Use `/sandbox network` to inspect the current phase, requested policy, verified
backend controls and lock reasons. `/sandbox network events [--denied]
[--limit N]` lists the workspace's recent egress decisions (at most 500, kept in
memory only): phase, decision, method, destination, path, status or a precise
denial reason such as `host_not_allowed`, `method_not_allowed`,
`path_not_allowed` or `upstream_tls_failed`, duration, and whether a credential
was injected or its echo masked. Hosts and paths are normalized and bounded;
query values, fragments, headers, bodies, secrets and placeholders are never
kept. `/sandbox network allow <https://host[:port]> [--methods GET,HEAD]
[--path-prefix /path] [--phase run|setup] [--save-project]` adds one public
HTTP(S) rule to the running workspace without restarting compute. It is narrowed
by every ancestor agent's authority and refused unless the rule survives intact;
explicitly denied hosts, credentials in the origin and any credential binding
change are refused. Adoption advances the workspace epoch, so existing proxied
connections close before new requests use the rule. The rule lasts for the
session unless `--save-project` writes it to `.koder/settings.local.json`; the
save is re-resolved and undone if it would change any other effective network
policy. With `network.onDenied: "ask"` (default `"deny"`), an interactive
session asks before failing a request denied as `host_not_allowed`,
`rule_mismatch` or `rule_required`; the prompt shows the exact
`scheme://host:port`, methods and path prefix. "Once" admits that request;
"session" admits matching requests until the next phase or epoch change. A
grant widens only this workspace's own layer: ancestor policies and deny lists
are checked before anyone is asked, nothing is written to settings, and each
grant is audited as `network_policy_live_update`. Without an interactive
approver the request is denied.
`/sandbox inspector start` opens a page of the same decisions on a
random `127.0.0.1` port, with a form that adds public, session-only rules
through the same checks as `/sandbox network allow` (no credentials, no
`--save-project`); nothing listens until it is started, and
`/sandbox inspector stop` or closing the workspace ends it. Requests need a
loopback `Host` with that exact port; API calls also need the page's per-instance
256-bit token in `X-Koder-Inspector-Token`, and a cross-origin `Origin` or
non-same-origin `Sec-Fetch-Site` is refused; rule edits also need a same-origin
`Origin` and JSON with only the form's fields. Responses carry a restrictive
Content-Security-Policy, `X-Frame-Options: DENY`, `nosniff` and `no-store`; the
page loads no external resources and exposes no secret.
`/sandbox audit` shows this workspace's metadata-only audit events. `/sandbox lock` revokes workspace network admission;
`/sandbox stop` stops the current workspace, and `/sandbox stop --all-owned`
targets this process's registered workspaces. Stop results distinguish confirmed
deletion from an unconfirmed outcome. `/sandbox changes [paths]` compares file
contents against the host export baseline and shows recent export receipts;
host writes still require an explicit `/sandbox export`.

After confirmed deletion and a durable close record, the session keeps a small
value summary instead of the live workspace control and its resource references.
Unconfirmed deletion, consumer shutdown, or persistence retains cleanup
responsibility. A later confirmed allocation cleanup completes retirement without
replaying the original workload. History summaries remain until the Koder session
ends.

Version 1 selects either a verified forced-proxy path or compute deny-all with
managed host HTTP tools. An unsupported requested guarantee fails before
untrusted initialization. A proxy environment variable alone is not a network
barrier. Docker forced-proxy operation uses a read-only control image and private
workspace/runtime volumes. Build the image explicitly:

```bash
docker build -t koder-sandbox-control:local scripts/sandbox-control-image
```

Select that image in `sandbox.clientOptions.image`. Install task dependencies
inside the workspace, such as a project virtual environment; the control image's
system directories are read-only. The tested OrbStack route reaches a TLS proxy
bound to host loopback. Other routes require their own reachability and bypass
validation. Runtime status reports the selected path and its enforcement rather
than treating all backends as equivalent.

For example, after importing `vault://github/work`, this project-local
`.koder/settings.json` gives the CLI a `GITHUB_TOKEN` placeholder and permits
read requests under GitHub's repository API:

```json
{
  "sandbox": {
    "enabled": true,
    "version": 1,
    "backend": "docker",
    "executionMode": "workspace",
    "clientOptions": {"image": "koder-sandbox-control:local"},
    "network": {
      "mode": "restricted",
      "transport": "proxy",
      "allowedHosts": ["api.github.com"],
      "rules": [{"id": "github-read", "host": "api.github.com", "methods": ["GET"], "pathPrefixes": ["/repos/"]}]
    },
    "credentials": {
      "bindings": [{
        "id": "github",
        "kind": "sandbox_env",
        "source": {"secretRef": "vault://github/work"},
        "env": "GITHUB_TOKEN",
        "allowedHosts": ["api.github.com"],
        "phases": ["run"]
      }]
    }
  }
}
```

The real value is substituted only at the authorized host/phase and header or
body position. SETUP networking is independently disabled unless configured;
RUN does not inherit package-install hosts. Direct `$env`/literal environment
configuration retains its existing meaning and can expose a real value to
compute. A credential binding using the same environment name rejects that
conflict.

For host-side AWS header signing, use `host_auth` with
`"auth": {"type": "sigv4", "service": "s3", "region": "us-east-1"}`.
The Vault value is a JSON object containing `access_key_id`, `secret_access_key`
and an optional `session_token`. The service and region are part of the approved
credential scope. Koder signs the final buffered HTTPS request; compute receives
no AWS key. Authorization, signing dates, payload hashes and session-token headers
are managed fields and cannot be supplied by the caller. Presigned query auth and
request trailers require a different protocol and are rejected by this adapter.
This provides a managed HTTP entrypoint; it does not make local SDK signers
understand opaque credential placeholders.

For clients that accept a base URL but do not use a standard proxy, add
`"gatewayRules": ["github-read"]` to the `network` object. This currently requires
`transport: "proxy"` and its verified network barrier. Each selected rule gets an
HTTPS route on the same controlled endpoint; the ordinary proxy remains available.

Commands receive `KODER_GATEWAY_ROUTES`, a JSON object keyed by rule ID with
`base_url` and `headers`. Use both, trust `SSL_CERT_FILE`, and disable environment
proxy discovery in that client (`trust_env=False` for HTTPX). Send curl headers
through stdin configuration, not command arguments. Existing credential bindings
still control business authentication; the gateway header only identifies the
workspace phase. `/sandbox network` shows the selected and effective routes without
their credentials. A phase change revokes old routes and headers.

`network.tlsInspection: "selective"` with explicit `transport: "proxy"` permits
end-to-end TLS through CONNECT for hosts without credential injection or HTTP
method/path/query restrictions. Requirements from ancestor agents still apply;
restricted hosts keep full inspection. The default remains `"all"`.

Selective tunnels check the CONNECT host, visible TLS SNI and approved destination
IP. Missing SNI/ALPN, ECH and unknown ALPN protocols are rejected. Audit scope is
`host-tunnel`: byte limits count TLS wire bytes, concurrency counts tunnels, and
timeouts bound the connection. Encrypted HTTP contents and domain fronting remain
unobservable. Revocation closes both sides and never reconnects automatically.

The client must verify the upstream certificate independently. For curl, keep the
managed proxy CA configuration and use `--cacert` for the upstream trust bundle;
for HTTPX, give the proxy and destination separate SSL contexts. Koder's temporary
CA alone does not trust an opaque destination. Recognizing an `h2` offer in a
tunnel does not provide inspected HTTP/2 support.

Managed HTTPS requests negotiate HTTP/2 with compatible upstreams, preserving
fixed destination IPs and independent certificate verification. Each request
owns one upstream connection; flow control, byte limits, deadlines and revocation
remain active. Audit scopes ending in `-upstream-h2` identify this upstream
protocol.

Inspected CONNECT supports HTTP/2 streams bound to the connection's workspace
identity and destination. Each stream retains its own limits and cancellation;
phase revocation closes the connection. Active streams are also bounded across
all CONNECT connections. `/sandbox network` shows protocols and current phase
availability. Gateway routes support HTTP/1.1 and HTTP/2. An HTTP/2 gateway
connection retains its first authenticated workspace and epoch; use separate
connections for different workspace identities. CONNECT is available over
HTTP/1.1 and HTTP/2. Each HTTP/2 tunnel owns its TLS state and cancellation;
closing one tunnel leaves other streams available.

With curl 8.14.1, `--proxy-http2` needs an explicit proxy setting: pass the
`HTTPS_PROXY` value through stdin configuration, keeping credentials out of argv
and files. That version reports `http_connect=0` on its HTTP/2 proxy path, even
after success; use the transfer result and negotiated protocol as evidence.

Ordinary HTTP/2 forward requests support both HTTP and HTTPS destinations.
HTTP/1.1 chunked and HTTP/2 messages preserve trailers separately from their
initial headers. Senders must use fields whose definitions permit trailers;
Koder rejects authentication, routing, framing and content-format overrides.
Credential placeholders cannot acquire a new injection position through trailers.

WebSocket supports HTTP/1.1 Upgrade and HTTP/2 extended CONNECT through gateway
routes and inside inspected CONNECT, using an HTTP/1.1 upstream handshake.
Handshake destinations, paths, query fields and credentials use the same rules
as HTTPS. Frames and fragmented messages are validated; wire limits, idle and
total deadlines, and phase revocation remain active throughout the connection.
Handshake authorization does not grant or inspect application actions inside
messages. Ping/pong and close are handled by each managed WebSocket endpoint.
HTTP/2 clients wait for `SETTINGS_ENABLE_CONNECT_PROTOCOL=1`. Extended CONNECT
uses the `CONNECT` method for policy and audit; a GET-only rule doesn't grant it.
The Guard checks the actual upstream GET handshake. Forward proxies still use
ordinary outer CONNECT, with extended CONNECT inside the inspected TLS tunnel.
Compression remains unnegotiated.

Plain `ws://` targets require an explicit `http` origin rule. HTTPS proxy CONNECT
can carry the inspected Upgrade without adding origin TLS; TLS-protected
absolute-form Upgrade and gateway routes can also reach HTTP origins. When both
schemes are permitted for one destination, the client preface selects one and
the selected scheme is checked again; a failed TLS handshake never falls back
to HTTP. HTTP origins cannot receive HTTPS-only host authentication.

For clients such as npm that send a scoped name as `/@scope%2fpackage`, declare
that wire path with `exactPaths` in the network rule. It matches the whole path,
including escape spelling, and cannot share a rule with `pathPrefixes`. Every
authority layer must grant the encoded path explicitly; existing unrestricted
or prefix rules keep rejecting encoded separators. Backslashes, encoded dots,
double encoding and traversal remain invalid. Use a separate prefix rule for
the package tarball directory. The path sent upstream and its audit digest retain
the declared encoding.

Every forced-proxy backend receives one managed client environment:
`HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` (with lower-case forms), an empty
`NO_PROXY`/`no_proxy`, `NODE_USE_ENV_PROXY=1`, and the runtime CA in
`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `PIP_CERT` and
`NODE_EXTRA_CA_CERTS` (plus `CURL_HOME` where the backend installs a curl
configuration). Node 24.0+ and 22.21+ `fetch()` ignore the proxy variables
unless `NODE_USE_ENV_PROXY=1` is present. Node reads these values at process startup.
An explicit client `ca` setting can replace Node's default/extra trust and must
be configured consistently by that client; Koder does not disable certificate
verification. Credential bindings cannot target any of these names.

When a request actually receives an injected secret (a `sandbox_env`
replacement, a `host_auth` value or SigV4 key material), Koder masks literal
echoes of that secret in the response headers, body, trailers and upstream
WebSocket messages and close reasons. Values of at least 8 bytes are indexed,
with their URL-encoded and Base64 forms from 12 bytes. Each match becomes a mask
of exactly the same length (`<REDACTED:koder***>`, or `*` below 16 bytes), so
`Content-Length`, HTTP/2 frames and binary offsets do not change; matches split
across chunks are still found. The request's audit event records
`credential_redacted: true`. Such requests also send `Accept-Encoding: identity`
so echoes are not hidden inside compressed bytes; set
`network.redactCompressedEchoes: false` to keep the client's encoding. A child
cannot disable this when an ancestor keeps it enabled. This is defense in depth:
grant credentials only to trusted hosts, because a deliberately transformed echo
is not recognized.

`network.transport: "proxy_relay"` selects a forced proxy without any compute
network interface. The workspace keeps Docker `network_mode=none`; a pinned,
standard-library Python relay started over the workspace stdio channel listens
on guest loopback and carries each connection as a framed stream to one fixed
host loopback forward proxy. Relay frames carry no destination, every request
still authenticates with the phase's proxy credentials, and each stream has a
bounded 64 KiB credit window per direction (at most 32 streams). A malformed or
out-of-order frame stops the relay and locks the workspace; there is no
fallback to direct networking. Each phase gets its own relay: sealing SETUP,
locking, or a Vault revocation cuts its streams. Guests need `python3`; Python
`urllib`, curl, pip and Node `fetch` work through the plain `http://127.0.0.1`
proxy URL. Without `proxyRoute`, `transport: "proxy"` or `"auto"` on Docker
also uses the relay unless OrbStack runs an image with the Koder control-image
label, which keeps the direct TLS route. Gateway routes still require the direct
route. Cloud compute cannot reach this machine, so E2B, Modal, Daytona and
Blaxel relay automatically whenever a forced proxy is requested or implied
(`proxy_relay`, `proxy` without `proxyRoute`, `sandbox_env` credentials,
proxied SETUP steps or Git sources); their native egress stays closed, and only
the public CA is installed (validated with the provider stand-ins, not live
accounts). E2B still uses a direct route when `proxyRoute` is set. Cloudflare's
compute is Internet-off (`enableInternet: false`), defaulting to `HostToolsOnly`
with a socketpair-only seccomp filter and also supporting `ForcedProxy` over
`proxy_relay` via an isolated `koder-relay` (UID 10002) and seccomp user
notification (`SECCOMP_RET_USER_NOTIF` / `SECCOMP_IOCTL_NOTIF_ADDFD`).
`/sandbox network` reports `ForcedProxy (stdio-relay)` or
`ForcedProxy (direct-tls)`.

Docker can use an existing host route through `sandbox.network.proxyRoute`, with
`transport: "proxy"`. `bindAddress` is the literal IPv4 interface on the Koder host;
`advertisedAddress` is the literal IPv4 address reachable from the guest. Both
must be configured together. The listener uses TLS, and the guest must verify its
certificate and authentication challenge before workspace initialization. Without
this option, Docker retains the OrbStack loopback route. Koder does not configure
routers or create a relay; an unreachable route fails explicitly.

The managed MCP HTTP client accepts request trailers through the public
`koder_trailers` extension and publishes response trailers under the same key
after the body completes. Values are separate tuples of field pairs; they do
not change initial headers, cookies or OAuth authorization.

When project settings or an agent override supply credential/network scope,
Koder requests approval of the exact references, destinations and effective
constraints before opening the Vault. That consent lasts for this Koder process;
an unchanged approved parent scope can cover a narrower child. A known Vault
reference is not itself permission to use a credential.

Host-connected MCP output needs separate permission before copying it to a
sandbox recipient. The prompt shows the destination backend and file sizes and
hashes. Declining keeps the original MCP result subject to its normal output
limit and reports that the content was not copied; it does not repeat the MCP
call. Output already produced by a workspace MCP in that same workspace needs
no additional recipient grant.

macOS version 1 requires macOS 27+ and the optional runtime provisioned with
Apple's managed Endpoint Security entitlement. Koder and its descendant observer
run in the same process. It also requires the optional entry's explicit
`--allow-process-setid-restriction` startup opt-in: Apple's non-root ES client
blocks setuid/setgid execution in that Koder process and all descendants,
including host MCP and unsandboxed helpers. Each workspace gets a separate owned directory and
inherits Seatbelt file, process and network restrictions. Read-only/protected
trees also prevent renaming their containing directories to bypass those rules.
PTY and byte-stream MCP use the same owned process domain.

HostToolsOnly denies guest networking. ForcedProxy uses canonical loopback TLS;
Koder reserves both `127.0.0.1` and `::1` on the same port before enabling the
profile's `localhost` rule. Both authentication challenges must pass before
workspace materialization. It does not grant system DNS or general Unix/IPC access.
CPU/memory/PID quotas and native expiry are unavailable and are rejected when
requested. Normal close can restore its saved workspace; an unconfirmed prior
controller cannot be reclaimed from a saved PID alone.

The runtime, SDK paths, pipes and Seatbelt rules have focused checks. ES lifecycle
uses source review and synthetic events; a provisioned identity has not been used
for live ES validation. The ordinary entry remains unchanged; the opted-in
runtime has the process-wide restriction described above.

E2B version 1 defaults to HostToolsOnly and the verified `e2b` base template,
`rki5dems9wqfm4r03t7g`. An explicit template ID must match native readback and pass
the same network, lifecycle and dedicated process-domain checks before inputs.
It runs commands, bootstrap and Memory as the unprivileged
`koder-workload` user in an owned cgroup. Sealing terminates that process domain;
snapshots freeze it while copying workspace files. SETUP completion and recovery
create a fresh VM from the original template and restore only the workspace tar.
Native kill leases bound VM lifetime if Koder exits, with no automatic resume.
ForcedProxy requires an existing route configured through `network.proxyRoute`.
The native IP allowlist and guest UID filter permit only the Koder proxy TCP
endpoint; IPv6, DNS and other workload routes remain blocked. The template must
provide the required netfilter and HTTPS-proxy tools, and the TLS challenge must
pass before inputs are initialized. Missing capability fails and cleans compute.

Workspace stdio uses raw envd byte streams, native stdin EOF and an observed exit,
without a PTY or host fallback. It requires an envd version supporting stdin close;
its code and SDK contracts were checked against E2B 2.62.0 without a live account.
CPU, memory and PID limits use the owned workload cgroup, with controller and
readback checks before workload execution. Memory limits also disable workload
swap; updates at a stopped boundary can only tighten limits. Provider allocation
remains template-defined: the verified base reports 2 CPUs and 512 MiB.
Code Interpreter, root runAs and exposed ports remain unavailable.
Legacy E2B configurations retain their previous template and type behavior.

Vercel version 1 supports HostToolsOnly or native hostname/subnet policies, integer
vCPU/memory settings, bounded native leases and workspace tar recovery. It uses
an owned workload user and checks execution ownership before policy changes or
deletion. Workspace MCP uses a bounded native UTF-8 log stream with stdin EOF;
it preserves valid provider text rather than arbitrary binary process output.
ForcedProxy, PID limits and fine-grained HTTP rules remain unavailable.
With `network.transport: "native"`, each phase can declare `subnets.allow` and
`subnets.deny` CIDRs. Subnet and hostname allows are alternatives; denies take
precedence. Raw subnet traffic bypasses HTTP transforms. Static `host_auth`
credentials can opt into `delivery: "provider_native"`; consent names the
project/team, phase, exact host and header before sending values to Vercel's
control plane. It covers HTTPS on any port, with no per-request Koder audit.
Native policy changes are session-scoped; recovery starts with deny-all and
checks current authorization before restoring the policy.
This adapter has SDK contract tests and code review; it has
not been validated against a live Vercel account.

Modal version 1 supports HostToolsOnly, native domain/IP allowlists and native
byte-stream workspace MCP with stdin EOF, under an explicit finite
`workspaceTtlSeconds` (up to 86400). Blaxel version 1 supports
HostToolsOnly, native domain policies through its Mark 3 proxy firewall, and
byte-stream workspace MCP with stdin EOF. It has renewable absolute expiry and
provider-coupled CPU/memory sizing. Both use owned
workload accounts, tar recovery and confirmed teardown. PID overrides, forced
Koder proxy routing, fine-grained HTTP rules and phase credential injection remain
unavailable. The adapters were reviewed against Modal
1.6.3 and Blaxel 0.4.24 with focused SDK contract tests, without live accounts.
Modal uses its `vm` runtime to support the protected workload cgroup.

Daytona version 1 uses an explicit immutable `image@sha256` and a finite workspace
TTL long enough for creation plus one native minute. It supports native network
and resource readback, controlled workload users, tar recovery and confirmed
deletion. CPU settings are integers and memory settings are whole GiB. Native
session input lacks EOF; workspace stdio supplies byte framing and EOF through
an owned per-command supervisor. The MCP service follows the workspace lease,
separately from call deadlines. SDK 0.231.1 contracts, actual local byte/MCP
processes and cleanup paths were tested without a live cloud account.

Cloudflare version 1 requires the [existing Worker upgrade](../koder_agent/harness/sandbox/cloudflare_bridge/README.md).
It provides HostToolsOnly, fixed deployment resources, native byte-stream MCP,
owned file/tar operations and confirmed deletion. Its guest filter also blocks
the platform DNS exception; only Unix socket pairs remain available. Expiry uses
the same Durable Object's alarm and does not satisfy `requireNativeExpiry`.
The upgrade and adapter have local protocol/type checks; they were not deployed
or validated against a live account.

These Linux cloud adapters require a protected writable cgroup v2 workload
domain, freezer and thread pidfds before accepting inputs. Launchers join before
dropping privilege; maintenance requires the entire domain to become empty.
Kernel capability failures stop initialization. Open native network phases also
retain same-provider native ancestor restrictions; broker or unknown ancestry
cannot grant native network access.

## Output artifacts

In a prepared version 1 workspace, capture a file version and save it outside the
compute snapshot:

```text
/sandbox artifacts capture output/report.md --save
/sandbox artifacts list
/sandbox artifacts show <artifact id>
```

Capture checks the source file permission and asks for consent to retain that
exact version. Save has a separate consent step. The record includes its producer,
workspace generation, SHA256, byte size, MIME type, and expiry. Changing the
workspace file creates a new version. Saved bytes remain in Koder's private
`output-artifacts/saved` directory after compute deletion.

After the workspace closes, `artifacts list` and `artifacts show <id>` read the
saved catalog without starting compute. They recheck source permission, expiry,
size, and SHA256, and display the host save location. A missing source binding or
damaged saved file is reported instead of being reconstructed from the host project.
With a version 1 workspace still enabled, `artifacts save <id>` can preserve a
retained capture after compute closes. `artifacts reconcile <id>` checks an
interrupted save without repeating it. Both require current source permission and
explicit storage consent; neither restarts compute or changes the saved snapshot.
Permission rules such as `sandbox_artifact_save(*)` can deny storage operations;
use an artifact ID for an exact rule, or a transfer ID for transfer/receive rules.
Configured deny rules remain effective while a consent prompt is open.

To authorize a save for normal close, use `capture <path> --save-on-close` or
`save-on-close <artifact id>`. Koder checks the current permissions and remaining
deadline after consumers and the process domain stop. Another phase change makes
an old queued authorization stale. Emergency stop does not start queued saves.

`/sandbox workspace` reports snapshot, independent artifact save, and host export
receipts separately. A snapshot does not establish an independent artifact save.
`/sandbox artifacts reconcile <id>` checks retained bytes after an interrupted
save; it does not rerun the producer. Use `--generation <id>` before an artifact
action to select a historical version from this workspace's loaded ledger. Current
permissions and the original expiry still apply. Native graphs also accept
`/sandbox node <node> artifacts ...`.

To copy a saved version into a prepared workspace, use
`/sandbox artifacts transfer <id> --to main`; for a native node, use its exact key
from `/sandbox nodes` instead of `main`. Source and receiver consent are separate,
and each node keeps its own permissions. The copy goes to
`inputs/artifacts/<transfer-id>/payload` and counts against the receiving generation's
input budget. Reusing `--transfer-id <id>` verifies a completed copy without charging
again; an unsettled transfer is not replayed. This command does not start compute
or resume a paused native SDK run.
A saved source node can stay unopened after a session is restored. Koder checks
its current read and send permissions and copies the retained bytes; only the
receiving workspace needs to be running. Source permissions are checked again
before writing and publishing the received file.

Capture uses a backend reader that preserves an explicit `runAs` identity.
Unsupported user or backend combinations are rejected. The reader bounds the
returned file prefix; backend transport buffering is not a network byte quota.

## Refresh workspace inputs

After active commands and paused approvals finish, refresh selected files from
their existing host input bindings:

```text
/sandbox import src/main.py README.md
/sandbox import --package tools
/sandbox import --status
```

Refresh suspends tool admission, stops the workspace process domain, and reconnects
its MCP consumers after the update. Background processes in that domain also stop.
The workspace files and original absolute deadline remain in place. A changed
credential revision or an unrelated lock prevents the operation from reopening
access.

Koder compares the imported baseline, the current host version, and the current
workspace version. A host-only change can replace the unchanged workspace file.
Workspace-only changes remain intact. Different changes on both sides produce a
conflict with both versions retained. The receipt records each applied, pending,
conflicting, or uninspected path. Input usage continues to accumulate within the
generation.

An interrupted operation can be inspected with `import --status <batch id>`.
`import --continue <batch id>` continues only work that was not sent.
`import --reconcile <batch id>` checks actual bytes without replaying an unknown
write. All unknown refresh writes must be resolved before model admission returns.
Use `--package` to select declared capability IDs and inspect their refresh batches.
Packages requiring installation retain a frozen candidate for explicit preparation.
Missing package roots are recorded as versions. Unchanged workspace roots can be
removed; workspace edits remain conflicts. A missing or non-directory root pauses
its MCP consumers, and a required consumer keeps models blocked. Explicit refresh
can restore the package and reconnect it without replaying an uncertain write.

## Maintain an active workspace

Run an explicitly approved command in an existing Docker workspace:

```text
/sandbox setup --timeout 60 -- python3 -m pip install --no-index --target installed wheels/example.whl
/sandbox setup --status
/sandbox setup --list
/sandbox setup --step 1
/sandbox setup --package tools --batch <refresh-batch-id>
```

Maintenance stops the old process domain, uses the current plan's SETUP rules,
then reseals RUN and reconnects consumers. Existing workspace edits are preserved;
input usage and the absolute expiry do not reset. The approval does not grant new network
destinations; Provider/MCP OAuth grants must explicitly allow this continuation.

Failure or interruption keeps the workspace locked. Status reports the observed
exit code and process cleanup separately; unknown work is never replayed.
Use `--reload` to approve changed network scope or transport on the same backend.
E2B rebuilds from the current workspace after confirmed setup or package preparation,
including configuration reloads. Child workspaces keep their files and deadlines
while their parent control is replaced. Old Vault OAuth grants retire; status names
the consumers needing an explicit bind. Legacy caches retain their existing routing.
Queued output saves must be completed first. Snapshot, artifact save, and host export
retain separate receipts; stop or cancellation prevents a late replacement.

`--step` selects a numbered entry from the current `sandbox.bootstrap` plan.
A `fetch_artifact` entry binds a SETUP `ruleId`, relative URL `path` and `query`,
workspace-relative `destination`, `sha256`, and `maxBytes`. Downloads use managed
host HTTP and consume the remaining input budget. An existing matching file is
reused; a different workspace file is kept and reported as a conflict. Download
receipts remain separate from command exit codes, snapshots, and host exports.

For a local package that reports preparation required, select its frozen refresh
batch with `--package ... --batch ...`. Koder retains the package's current
workspace bytes before applying the candidate, runs its declared SETUP steps,
then verifies the inputs, generated outputs and execution image before restarting
Skill/MCP consumers. A newer host edit does not replace the selected candidate.
Conflicts and unfinished preparation stay locked and are never rerun automatically.
In a package's `fetch_artifact` step, `${PACKAGE}/file` selects a path inside that
package; ordinary destinations remain workspace-relative. Approval shows the resolved
target. A timeout override cannot exceed a selected step's declared timeout or its
command/SETUP limit.

## Send files to a host MCP tool

Select trusted adapters in a host server's `execution.file_adapters`. Built-ins are
`filesystem.write_file.utf8`, `filesystem.edit_file` and `filesystem.move_file`.
Use the standalone stdio argument `@koder:bridge-root` to bind the server to this
workspace's private copy root, or configure that exact root explicitly. The marker
only works with selected adapters in an enabled workspace; it does not expand
other server roots or use the original project as a fallback.

```text
/sandbox bridge list
/sandbox bridge call mcp__files__edit_file filesystem.edit_file '{"file":{"path":"report.csv"}}' '{"edits":[{"oldText":"draft","newText":"final"}]}'
/sandbox bridge status
/sandbox bridge receive <call-id>
```

Sources are workspace paths or captured output IDs (`{"artifact_id":"..."}`).
Returned files include their full workspace paths; use those paths when chaining
calls. The operator approves the exact source version and receiving tool. The
target's current permissions and hooks see the final parameters. Copies become
visible to the server only after transfer approval; path arguments may still be
planned destinations while guards run.
Private host copies are cooperative, not an OS sandbox for the host MCP server.

`receive` transfers a retained, completed result without calling the server again.
An unknown call or transfer is not replayed. Status separates the MCP call, return
transfer and copy cleanup; independent artifact saves, snapshots and host exports
retain their own receipts. This is a new CLI operation, not a continuation of a
paused SDK tool call.

## Backends

`apple-container` runs each workspace in its own lightweight VM through Apple's
`container` CLI on Apple silicon with macOS 26 or later; start its service with
`container system start`. Compute always starts with `--network none` and
`--cap-drop ALL`, so a forced proxy uses the stdio relay (the image needs
`python3`). The workspace is a copy hydrated through `container exec`; the host
project is never bind-mounted. `clientOptions.readOnlyMounts` maps host paths
to guest paths for read-only references; credential directories (`~/.ssh`,
`~/.aws`, `~/.koder`, Keychains), overlapping sources or targets and hard-link
aliases are rejected before creation. Owned containers carry an owner label, so
cleanup lists, removes and confirms their absence. The VM is sized by
`clientOptions.cpus` and `memoryMib`. `limits.resources` sets exact quotas: the VM
gets whole CPUs and memory headroom, and a guest cgroup v2 `koder-workload`
enforces the CPU, memory (no swap) and PID limits; every workload command joins
it, the cgroup is rebuilt after each VM restart, and verification reads the
values back. Native expiry, `proxyRoute` and published ports are rejected rather
than ignored.

`quicksand` runs each workspace in a Microsoft Quicksand QEMU VM. The proxy relay uses
a dedicated virtio-serial port, `io.koder.ctrl.0`, separate from Quicksand's
guest agent channel; `/sandbox network` reports it as `virtio-serial-relay`. Install it
with a native-architecture Python (`uv tool install 'koder[quicksand]'`) plus
the `quicksand-ubuntu` image wheel from
`https://microsoft.github.io/quicksand/simple/` (the PyPI package is an
image-less stub); the default `ubuntu` image provides the `python3` and `tar`
that the relay and command deadlines need. Prepare an image with `/sandbox prepare quicksand [--image alpine|ubuntu]
[--packages a,b] [--output DIR]` (or `koder sandbox prepare-quicksand --output
DIR [--image ...]`). For `alpine` it boots the stock image with no network,
fetches only GET requests below one Alpine release on `dl-cdn.alpinelinux.org`
(bounded, no redirects), lets `apk` verify every signed index and package
checksum offline in the VM, and installs `bash`, `python3`, `git`, `ripgrep`,
`ca-certificates` and `tar` by default. `ubuntu` installs nothing and refuses
packages it lacks. Both create the `koder-workload` and `koder-relay` accounts,
check every requested package, and save the image with a SHA-256 manifest that
records the Quicksand versions, release and account UIDs. Point
`clientOptions.preparedImage` (or an absolute `image`) at it; every boot rechecks
the digests, ownership and permissions and refuses a changed image. Availability requires
the interpreter to match the hardware architecture (a Rosetta or Windows on Arm
x64 Python is refused) and HVF, KVM or WHPX acceleration; set
`clientOptions.allowSoftwareEmulation` to accept TCG explicitly. VMs boot with
`NetworkMode.NONE`, so a forced proxy uses the stdio relay. Sealing SETUP kills
the `koder-workload` cgroup v2 process domain in place when supported by the
guest kernel (falling back to saving the disk and booting that save on older
kernels), replacing every SETUP process while keeping installed files. VM directories live in private `/tmp/kq-*` directories so
QEMU's Unix socket paths stay within the platform limit. Each VM's QEMU command line and directory carry its workspace generation, so
recovering a crashed generation finds, stops and removes exactly its VMs (Quicksand
also stops QEMU when its Python parent dies); sizing uses `clientOptions.cpus` and `memoryMib`
together with `limits.resources` (enforced via guest cgroup v2 under `koder-workload`), while
`proxyRoute` and published ports are rejected.

Koder exposes ten backend choices:

| Backend | Use it when | Common requirement |
|---|---|---|
| `unix-local` | You want the local backend on macOS. | Requires `/usr/bin/sandbox-exec`; version 1 also requires macOS 27+ and the [optional signed runtime](../koder_agent/harness/sandbox/macos_native/README.md). Unavailable on other hosts where this SDK provides no kernel confinement. |
| `docker` | You want container-backed local execution. | Python `docker` package and a reachable Docker daemon. |
| `apple-container` | You want lightweight Linux micro-VMs per container on Apple silicon. | macOS 26+ on Apple silicon and Apple's `container` CLI (`--network none --cap-drop ALL`). |
| `quicksand` | You want cross-platform QEMU micro-VMs with `NetworkMode.NONE` and virtio-serial control/relay. | Optional `koder[quicksand]` extra (`quicksand_core`) with HVF, KVM, or WHPX (or `allowSoftwareEmulation: true`). |
| `cloudflare` | You want a Cloudflare-hosted sandbox. | `CLOUDFLARE_SANDBOX_WORKER_URL`, optional `CLOUDFLARE_SANDBOX_API_KEY`. |
| `e2b` | You want an E2B-hosted sandbox. | `E2B_API_KEY`, optional `KODER_SANDBOX_E2B_TYPE`. |
| `modal` | You want a Modal-hosted sandbox. | `python -m modal setup` or `modal token new`; optional `KODER_SANDBOX_MODAL_APP_NAME`. |
| `vercel` | You want a Vercel-hosted sandbox. | `VERCEL_OIDC_TOKEN`, or `VERCEL_TOKEN` with project and team IDs. See [configuration](sandbox-cloud-acceptance.md#vercel). |
| `blaxel` | You want a Blaxel-hosted sandbox. | Install Koder's `blaxel` extra; set `BL_API_KEY` and `BL_WORKSPACE`. |
| `daytona` | You want a Daytona-hosted sandbox. | Install Koder's `daytona` extra; set `DAYTONA_API_KEY`, optionally `DAYTONA_API_URL`. |

List backend availability at any time:

```bash
/sandbox backends
```

Koder shows environment variable names and dependency hints, not secret values.
Docker, E2B, Modal, Vercel, and Cloudflare dependencies are part of the standard
installation. Blaxel and Daytona use the optional environments below.

### Provider compatibility environments

The default `uv sync` environment uses MCP 2 and the current OpenTelemetry API.
Blaxel's SDK still imports MCP 1's `FastMCP`. Daytona's instrumentation packages
require an older, matching OpenTelemetry SDK and API family. The lockfile records
both compatible dependency sets.

For Blaxel, Daytona, or both, create a separate environment from the repository root:

```bash
koder_provider_env="$HOME/.local/share/koder/provider-runtime"
UV_PROJECT_ENVIRONMENT="$koder_provider_env" uv sync --no-group default-runtime --extra blaxel --extra daytona
"$koder_provider_env/bin/koder"
```

Omit an `--extra` option if you do not need that provider. This environment is
outside the project, so project imports do not copy its installed packages into
a sandbox. Launch its `koder` executable directly, or retain the same group and
extra options when using `uv run` with that environment.

The `default-runtime` group conflicts with these extras. Other dependencies
remain stable releases. Only four OpenTelemetry instrumentation packages allow
their required beta distributions when no stable release is available. These
are package-specific exceptions, not a global prerelease policy.

Dependency checks and SDK initialization do not validate an account's access.
Use the backend verification procedure after configuring credentials and the
required service resources.

## Serve a workspace over the External Sandbox protocol

`koder sandbox serve` exposes one version 1 workspace to clients of External
Sandbox protocol revision 1 (core profile: discovery, buffered and streaming
shell execution, and the Codex process and filesystem RPC):

```bash
koder sandbox serve --backend docker --image python:3.13-slim --port 127.0.0.1:8688
```

The current project is copied into the workspace and reported as the
`workspace` mount with `"copy": true`; clients never write the host tree. The
project's sandbox policy applies, including network rules and `vault://`
bindings (`--vault-unlock-fd` unlocks the Vault), and guest commands receive
the managed proxy and CA environment for the current phase. Compute needs
`/bin/bash` and `python3`. `--preserve-source-path` also makes the copy reachable
at the host project's absolute path inside the guest; backends with an immutable
root filesystem, such as Docker version 1, refuse it at startup.

The server listens only on loopback and accepts exactly one loopback `Host`.
Browser requests (any `Origin` or Fetch Metadata) are refused, since the browser,
mounts and proxy profiles are not served. Every request needs the bearer token
in `Authorization: Bearer ...`: it is printed, or written to a new `0600` file
with `--token-file` or to an inherited descriptor with `--token-fd`.
`--allow-unauthenticated-loopback` accepts tokenless loopback clients for
compatibility with original protocol clients. Disconnecting cancels the
command's process group, and `activeCommands` returns to zero. `Ctrl-C` stops
the server and deletes the workspace.

Review and export are explicit:

```bash
koder sandbox changes --url http://127.0.0.1:8688 --token-file token
koder sandbox export --url http://127.0.0.1:8688 --token-file token src/app.py
```

Export is available only on a server started with a token. `koder sandbox
status` lists each backend's availability and validation tier, and `koder
sandbox conformance -- --backend ID ...` runs the backend conformance suite from
a source checkout.

## Status Fields

`/sandbox status` prints the fields most users need:

| Field | Meaning |
|---|---|
| `sandbox_enabled` | Whether sandbox policy is turned on. |
| `backend` | The configured backend Koder will use when sandboxing is enabled. |
| `backend_available` | Whether local dependencies and required configuration are present. It does not prove cloud account access or successful sandbox creation. |
| `backend_reason` | Why the backend is available or unavailable. |
| `mode` | The high-level filesystem mode. The default enabled mode is `workspace-write`. |
| `network_policy_enforcement` | Whether the selected backend enforces network policy. `unsupported` means network settings are metadata only. |
| `allowed_domains` / `denied_domains` | Domain lists from policy. Vercel translates an allowlist without a denylist. Unsupported lists remain marked `(policy metadata, not enforced)`. |
| `protected_paths` | Metadata paths Koder blocks before sandbox execution. |
| `settings_path` | The project-local settings file Koder writes when you run `/sandbox enable` or `/sandbox disable`. |
| `backend_options` | The supported backend names. |

When sandbox is enabled, Koder uses the configured backend. Availability alone
does not prove that the backend enforces every requested policy. Missing
guarantees require a separate, explicit degradation approval; a generic command
approval does not accept those losses. If the backend is unavailable, host
fallback is denied unless an exact, state-bound fallback approval is given.
There is no silent fallback.

## What Is Sandboxed

In the default `workspace` execution mode, the main agent and managed child
agents use `SandboxAgent` with a task-owned SDK session. Each child owns a
separate workspace. The input project is copied under `repo`; `.env`, control
directories and dependency caches are excluded by default.

The model sees one workspace tool set:

| Tool | Behavior |
|---|---|
| `exec_command` | Execute inside the workspace; a running process can return a `session_id`. |
| `write_stdin` | Poll or interact with a process owned by this workspace. Ctrl-C requires `tty=true`. |
| `read_file` | Read remote text with line numbers and optional offset/limit. Partial reads cannot authorize a later edit. |
| `apply_patch` | Check all target permissions and current read evidence, save remote pre-edit checkpoints, then apply the patch. |
| `view_image` | Return an image from the workspace to the model. |
| `list_directory` | List workspace entries. |
| `preview_url` | Resolve a declared preview port to its HTTP or WebSocket endpoint. Available when ports are configured. |
| `get_skill` | Load a configured skill and its package into the workspace; activate its invocation and tool restrictions. |

In version 1, `exec_command.timeout` must be positive and at most the effective
`sandbox.limits.maxCommandTimeoutSeconds`, including inherited limits. Omitting
it uses `commandTimeoutSeconds`. These default to 600 and 120 seconds respectively,
and both are configurable. The deadline continues between `write_stdin` polls.
Expiry may stop the entire workspace, including other command sessions. Omitting
the timeout does not create a persistent service; managed MCP servers use their
separate service leases. The compute deadline helper requires `python3`.

Legacy workspaces accept an explicit timeout of 1–600 seconds. Their compute
helper kills the command's process group on expiry, with a backend exit status
such as `-9` or `137`. On a backend with PTY support, omitting the timeout keeps
the legacy persistent-service behavior. Legacy backends without PTY support use
synchronous execution with a default 120-second limit.

Workspace commands use a non-login POSIX shell so image login scripts cannot
add unrelated output or override the configured command environment. Invoke
`bash -lc '...'` explicitly when a task needs a login shell. E2B's interactive
PTY replaces its initial shell with the requested command, so the reported exit
status belongs to that command.

`exec_command.workdir` is relative to the configured sandbox cwd; `.` and an
omitted value both select that cwd. Absolute directories must stay inside the
workspace. If changing directory fails, the entire command stops with a nonzero
exit status. Protected-write preflight resolves visible targets from that directory.

Agent `disallowedTools` also applies to generated workspace names such as
`exec_command`, `apply_patch`, and `view_image`. `LS` can deny `list_directory`
while keeping `Read`. Memory phase agents retain these same tool restrictions.

`/env NAME=value` applies the session's current overrides to each new workspace
command. Updates, `unset` and `clear` affect subsequent commands; an already
running process keeps its startup environment. Removing an override restores the
manifest or provider's base value. Resuming a conversation loads its current
session variables. Explicit values, including secret-looking names, are available
to sandbox commands; keep model-provider credentials in host/provider configuration
when they should stay in the harness.

Session variables remain in the private local session environment file (mode
`0600`). Koder passes them through private temporary compute files, excludes the
temporary directory from workspace snapshots, and removes each file when its
command starts. Values are not added to command text or serialized sandbox state.
Approval prompts offer session/always choices only when the permission engine
can reuse that rule. Dynamic shell expressions and other non-reusable forms
retain one-time approval.

`/rewind ... code` restores the active workspace's tracked file edits. It does
not restore arbitrary shell side effects. Model permission and skill restrictions
still apply, and remote approval rules are stored separately from host rules.
PreToolUse hooks receive the SDK tool name plus the canonical operation alias;
their targets are workspace-relative and the payload identifies sandbox execution.

MCP, authentication, configuration and orchestration remain in the trusted
harness. Skills and Memory use the workspace integrations below. Optional SDK
compaction controls the model's active context while retaining the source
conversation in local storage.

Explicit TUI `!` commands retain the foreground command adapter. Set
`sandbox.executionMode` to `shell` to retain that adapter for model commands too.
In that mode file tools remain host-side, background sandbox shell is denied,
and PowerShell needs the existing exact host-fallback approval. A configured
`/sandbox exclude` rule selects host execution with normal host authorization;
the workspace tool result labels that boundary.

Explicit TUI `!` commands use the same shell executor, but the manual path does
not supply a sandbox-degradation approver. If the selected backend needs
degradation or host fallback, that command is blocked instead of silently
accepting the missing guarantees. Inspect `/sandbox status` before changing the
policy; a direct user command is not implicit consent to weaker confinement.

## Agent-Specific Sandboxes

A project or user agent definition can supply its own `sandbox` block. The
same field is accepted in JSON agent definitions. An object enables that
agent's sandbox even when the project default is disabled:

```yaml
---
name: packet-reviewer
description: Review a private packet in an independent workspace
isolation: worktree
sandbox:
  backend: docker
  networkAccess: false
  importProject: false
  cwd: ""
  manifest:
    entries:
      packet.md:
        type: file
        content: "Review this packet."
---
Read the packet before answering.
```

The block accepts the same fields as project sandbox settings, including
`clientOptions`, `manifest`, `runAs`, `skills`, `memory`, `compaction`, snapshots
and preview ports. A supplied Manifest or provider-options object replaces
that whole value. Choosing a different backend does not inherit options for
the old provider.

Configuration priority is managed settings, the agent's sandbox block, the
current worktree's project settings, the originating project's settings, then
user defaults. `sandbox: true` enables the inherited configuration.
An unspecified child uses project defaults; another agent's private override
is not copied into it. The current agent's policy also applies to permission
checks, legacy Shell execution and configured command exclusions.
`sandbox: false` selects normal host execution for that agent unless managed
settings require sandboxing. A managed prohibition on sandboxing rejects an
agent's request to enable it. Plugin agent definitions cannot grant sandbox
configuration authority.

Each managed child owns its compute workspace. With `isolation: worktree`, its
repository input comes from its actual worktree. Untracked settings and agent
definitions remain in the originating project and are read from there as
fallbacks; Koder does not copy or overwrite them. Worktree-local settings keep
their priority, and local agent or skill definitions shadow the originating
project's definitions. Inherited agent denials remain active. Koder skills and their trusted hooks are discovered from the
configuration source and materialized through normal input authorization.
Worktrees with saved sandbox state are retained after completion, even when
Git reports no host changes: the sandbox can contain results that still need
to be resumed or exported into that worktree.

Saved workspace records retain the configuration source and effective policy
digest, without serializing the raw agent override object. Resuming a paused
worktree session reloads its original definition and verifies the same effective
sandbox configuration. CLI-defined agents still require their definitions to be
available when starting a new process. A paused child is reported as
`awaiting_approval`, with its session ID, rather than as a completed result.

`/sandbox` configuration commands update project defaults. An explicit agent
sandbox block has higher priority, so change that definition to alter an
agent-specific value. These settings apply to managed agent workflows and
[native SDK agent graphs](native-agents.md).

## Skills In The Workspace

By default, workspace agents inherit the enabled Koder skill catalog. The model
sees skill names and descriptions first. `get_skill` copies a selected skill's
definition, scripts, references and assets into compute, then returns its body
and workspace directory. Local input authorization and the usual secret/cache
exclusions apply. Files retain executable modes and binary contents. Concurrent
loads share one publication; an interrupted transfer is not exposed as a loaded
package.

Set `sandbox.skills` to `false` to disable this integration, or supply an SDK
Skills configuration. An object configuration does not inherit Koder skills
unless `inherit` is `true`:

```json
{
  "sandbox": {
    "skills": {
      "inherit": true,
      "skills_path": ".agents",
      "lazy_from": {
        "source": {"type": "local_dir", "src": "./skill-library"}
      }
    }
  }
}
```

Choose one SDK source form:

| Field | Source |
|---|---|
| `skills` | Explicit SDK skill objects with `name`, `description`, `content`, and optional `scripts`, `references` and `assets`. |
| `from_` | An eagerly materialized directory entry: `local_dir`, `dir`, or `git_repo`. |
| `lazy_from` | A local directory of skill folders, loaded one at a time through `get_skill`. Version 1 also accepts a Git source, fetched during SETUP before individual skills are loaded. |

Each library folder contains `SKILL.md`. Inherited Koder flat Markdown skills
also work. For example, a Git source can use
`{"type":"git_repo","repo":"owner/library","ref":"main","subpath":"skills"}`.
Git requires the backend image to include Git and permit the remote connection.
For version 1, declarative Git sources need a plan that resolves to a verified
ForcedProxy SETUP, direct or stdio-relayed (for example `docker`,
`apple-container`, `quicksand`, `unix-local` or a relayed cloud backend), and an
explicitly enabled SETUP network policy. The repository's HTTPS host must allow
the Git GET/POST requests. The image needs `/usr/bin/git`: rebuild the control
image from `scripts/sandbox-control-image`, or use any image that includes it
with the relay. Private repositories use a managed
`host_auth` credential binding for that host and the SETUP phase; do not put a
token in the Git hostname or repository URL.

The importer freezes the resolved commit and file contents before Skill or MCP
consumers start. Recovery uses those recorded bytes without fetching the branch
again or replaying its preparation. A new workspace is needed to adopt a changed
remote source. SSH, submodules, symlink entries and online Git in HostToolsOnly
are unsupported. The importer does not run checkout hooks or load inherited Git
configuration. Input and package budgets still
apply, and ordinary commands retain their existing environment settings.

On macOS Unix-local, Git manifests request read-only authorization for the system
OpenSSL configuration file when present. That grant is rechecked on restore;
other workspace tasks do not receive it. This Unix-local behavior belongs to the
legacy path, not the version 1 backend guarantee. Git scratch files stay in
compute and are removed after materialization.

Use `/sandbox skill <name> [arguments]` to invoke a configured skill explicitly.
Existing `/skill-name` commands also relocate inherited skills when workspace
mode is enabled. Model-only and user-only flags retain their meaning. Skill
tool restrictions and the activation-batch barrier survive paused-run recovery.
Workspace edits to `SKILL.md` can change instructions, but cannot widen the
saved invocation policy.

Built-in inline commands run inside the workspace and use normal command
authorization. Inline commands from other sources retain Koder's existing
trust restrictions. Inherited command hooks keep their original trusted host
directory; downloaded or workspace-edited skill definitions cannot introduce
host hooks. Scripts and resource links returned to the model point into compute.
Workspace file tools accept absolute paths within that root as well as paths
relative to the run directory.

Forked skill requests are localized in the child's own workspace. A worktree
child inherits the originating project's sandbox settings and skill sources,
with its own configuration overrides. A missing or disabled child sandbox
still fails a sandbox skill invocation instead of executing it on the host.

## Memory In The Workspace

Set `sandbox.memory` to `true` to enable SDK memory reads and generation. It is
disabled by default in Koder. An object accepts the SDK's `read`, `generate` and
`layout` configuration, plus an optional `conversationId` for grouping run
segments:

```json
{
  "sandbox": {
    "memory": {
      "read": {"live_update": true},
      "generate": {
        "phase_one_model": "gpt-5.4-mini",
        "phase_two_model": "gpt-5.5",
        "phase_two_max_turns": 100,
        "max_raw_memories_for_consolidation": 256,
        "extra_prompt": "Preserve verified test commands and their limitations."
      },
      "layout": {
        "memories_dir": "memories",
        "sessions_dir": "sessions"
      }
    }
  }
}
```

The phase models use Koder's configured provider routing. Override their model
names when using a provider with different identifiers. Both phases accept
their corresponding `phase_one_model_settings` or `phase_two_model_settings`
objects. Their requests are charged to the originating session's memory
extraction usage.

| Configuration | Behavior |
|---|---|
| `true` or `{}` | Read summaries, allow live updates, and generate memory on close. |
| `{"generate": null}` | Read existing memory and disable close-time generation. |
| `{"read": null}` | Generate memory without injecting existing memory into the main agent. |
| `{"read": {"live_update": false}}` | Use the SDK's read guidance without asking the agent to update memory during the run. Normal tool permissions still apply. |
| `false` | Disable sandbox memory reads and generation. |

At run preparation, only `memory_summary.md` is injected. The agent can then
read `MEMORY.md` and individual rollout summaries through guarded file tools.
Configured read denials also apply to the injected summary. Memory and rollout
directories must be relative, disjoint paths outside the automatically imported
`repo` directory.

During a conversation, Koder appends run segments to one JSONL rollout file.
The explicit `conversationId` takes priority over the Koder session ID. If no
session ID is available, `groupId` is used, then a generated per-run ID. Storage
filenames use a hash of that identity. Completed, interrupted, failed and
cancelled runs retain their terminal state; implicit project instructions and
recalled context are removed from structured first-turn user input.

Closing the workspace runs two phases before saving its snapshot. The first
extracts raw memories and a rollout summary. The second consolidates them into
the main memory files:

```text
sessions/<rollout-id>.jsonl
memories/memory_summary.md
memories/MEMORY.md
memories/raw_memories.md
memories/raw_memories/<rollout-id>.md
memories/rollout_summaries/<rollout-id>_<slug>.md
memories/phase_two_selection.json
memories/skills/
```

Generation uses the existing workspace permissions and execution identity.
Model commands may require ordinary approval, including during `/sandbox close`.
The generation agents do not connect to MCP servers or change the main agent's
tool-search registry. Restoring a conversation or snapshot restores its memory
files; provider storage mounts can also preserve the configured directories.

Inspect memory or request generation explicitly:

```text
/sandbox memory
/sandbox memory generate
```

A generation failure preserves the workspace snapshot and pending rollout
records, reports `memory_status: failed`, and does not automatically rerun
possibly completed tool effects. `/sandbox memory generate` explicitly retries
the pending work and saves a snapshot. An all-empty extraction is a valid
no-memory outcome and does not run consolidation.

If a memory phase reaches a deferred SDK tool, generation pauses and saves its
own RunState and history. Closing the workspace reports the pending approval.
After reopening the conversation, use:

```text
/sandbox memory approvals
/sandbox memory approve <id>
/sandbox memory reject <id>
/sandbox memory continue
```

Listing approvals and saving decisions do not start compute. Continue resumes
the same phase after all pending calls have decisions. Completed extraction and
earlier tool calls are retained; the main conversation and its own approvals
remain separate. A decision alone does not execute the tool on a later close.

If a continuation fails after claiming its tools, it cannot be replayed. Inspect
the saved files, then use `/sandbox memory discard-run` to abandon that phase
before explicitly requesting a new attempt. Completed stages and files remain.
File recovery through `/sandbox recover` discards both main and memory pending
workflows so an old snapshot cannot resume a newer tool state. New conversation
segments added while memory is paused remain queued for a later generation.

## SDK Compaction

Enable SDK compaction for a Responses API model:

```json
{
  "sandbox": {
    "compaction": true
  }
}
```

It is disabled by default, preserving Koder's existing automatic summarizer.
When enabled, SDK compaction owns automatic context trimming. Koder sends the
Responses `context_management` setting and keeps input from the latest
compaction item, including new items generated within the same agent run.
Fixed project instructions and the active plan are pinned alongside that input.
Those pins remain stable until the next compaction; later tool updates remain
in the conversation tail.

The automatic threshold is 90% of the configured model window after reserving
its maximum output tokens. To choose an explicit SDK policy, use either form:

```json
{"sandbox":{"compaction":{"policy":{"type":"static","threshold":64000}}}}
```

```json
{"sandbox":{"compaction":{"policy":{"type":"dynamic","model_info":{"context_window":80000},"threshold":0.8}}}}
```

The endpoint must support Responses compaction. Known Chat Completions
transports are rejected before compute starts; Koder does not silently switch
to another provider. Native OpenAI Responses and the existing LiteLLM Responses
route pass the setting through their normal request and budget checks.

Local storage retains the original transcript and the opaque compaction items.
The context preflight and status estimate use the trimmed model view, so an
older archived prefix does not falsely exhaust the active window. New compaction
invalidates previous file-read evidence before the next tools execute. Reads
made after that point remain usable, including across deferred approval and
workspace recovery.

`/compact` remains an explicit summary of the retained source conversation. It
does not treat encrypted compaction data as text evidence. If existing history
cannot fit a first SDK-compacted request, use `/compact` before continuing; the
provider budget gate still applies. Manual compaction is blocked while the main
sandbox run is paused, including immediately after reopening its conversation,
so it cannot invalidate the saved workflow history.
Before disabling SDK compaction or switching a compacted conversation to a
Chat Completions model, use `/compact` to replace the opaque Responses items
with a summary of the retained source conversation.

## Request Cleanup And Outcomes

In `shell` execution mode, each foreground request owns its session from creation through context
exit and provider deletion. SDK context exit can persist workspace state and
close dependencies; provider deletion is a separate operation. Cancellation
stops further command startup and waits for owned cleanup. Repeated cancellation
does not detach deletion or interrupt an already-started context exit.

Once a command has run, cleanup failure does not erase its output or actual
command exit code. The overall shell result is still an error. In print mode,
a successful command followed by failed cleanup exits Koder with code 1 and
marks JSON/stream-JSON output as an error. An existing nonzero command exit code
is retained. A completed sandbox command is not replayed on the host to recover
from cleanup failure.

Read the execution flags as lifecycle observations: `created` records that a
session handle was returned, and `executed` records that command execution was
attempted. They are not an exactly-once guarantee or evidence that cancellation
undid completed effects. A provider that allocates a resource but fails before
returning its handle may leave state Koder cannot confirm or delete.

Provider deletion has one five-second timeout. The adapter cancels a timed-out
delete and waits for it to settle; a noncooperating SDK operation can therefore
outlast that timeout. Context exit also depends on the SDK completing its own
cleanup. Koder does not promise forced cleanup after process death or for a
provider that never returns. A reported cleanup failure means provider resources
may remain; inspect that provider before retrying work with external effects.

In `workspace` mode the session lasts until the owning conversation or child
task closes. Cancellation during setup joins its cleanup. A failed close retains
recovery metadata, and a failed snapshot/context exit retains the provider
resource. Print-mode finalization happens before the final success status is
written; cleanup failure yields an error result. Saved state omits secret-looking
and ephemeral environment values and ephemeral manifest entries.

The conversation-to-workspace reference is stored under Koder's sandbox data
directory. A saved record binds the conversation, origin directory, provider
and policy. Snapshot restoration uses a new copy so later edits cannot overwrite
the selected source snapshot. Imports retain their old host hashes, preserving
export conflicts after a restart. A missing snapshot produces an error instead
of silently rebuilding an empty workspace. Successful close removes staged input
copies; failed persistence retains the inputs needed for recovery.

Snapshots preserve files, not the previous client's PTY handles. Long-running
processes remain available between turns of a live workspace and while creating
a local checkpoint. After restoring files, start or inspect services with new
commands. Paused agent workflows additionally save SDK RunState, approvals and
file-read evidence alongside their compute checkpoint.

## Pause And Continue Tool Approvals

Set `deferredTools` to pause selected workspace tools before execution:

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "docker",
    "deferredTools": ["exec_command", "apply_patch"]
  }
}
```

The setting accepts workspace tool names. Each requested call receives an
approval ID bound to its saved run and arguments. Inspect and decide the calls:

```text
/sandbox approvals
/sandbox approve <approval-id>
/sandbox reject <approval-id>
/sandbox continue
```

Decisions are saved before continuation. All pending calls need a decision;
approving one does not authorize future requests. A paused conversation can be
closed, reopened with `/resume`, and continued. The SDK restores its current
agent, completed sibling calls and pending tool calls. Pending edits retain
their previous read hashes and still reject changed files. Current permission
denials, plan restrictions and tool hooks remain effective. Host exports and
configured host exclusions retain their separate permission checks.

New conversation input is held out of the model while a run awaits decisions.
Changed conversation history or MCP connection configuration invalidates that
checkpoint. Use `/sandbox discard-run` to abandon the pending workflow while
retaining current files. If a continuation stops without settling, Koder does
not repeat its potentially executed tools; inspect the files and explicitly
recover or discard the workflow.

JSON results report `status: "paused"` and an `approvals` list. Stream-JSON also
emits approval and pause events. A paused turn is not acknowledged as a completed
scheduled job. Managed children retain their own paused state and report the
session ID to resume; background agent records use `awaiting_approval`.

Resuming a background agent's session takes its existing execution lease for
the foreground session. The original definition, execution directory,
configuration source and plan restriction remain bound to that task. Use the
foreground session's cancellation control while it owns the task. Other
runtimes can resume background execution after you switch away or exit and
workspace cleanup releases the lease.

Each foreground turn updates the original agent record and output file.
`/agents status` shows completion, a new approval pause, cancellation or failure
from either the child or parent conversation. Undelivered mailbox messages
remain queued for later background execution; a completed foreground turn with
queued work leaves the record `delayed`. Selecting the same managed session
again keeps its current controller and workspace.

## Configuration

`/sandbox enable <backend>` writes `.koder/settings.local.json` in the current project. A typical enabled config looks like this:

```json
{
  "sandbox": {
    "enabled": true,
    "mode": "workspace-write",
    "backend": "unix-local"
  }
}
```

You can also set sandbox policy in these files:

| File | Typical use |
|---|---|
| `~/.koder/settings.json` | User default policy. |
| `.koder/settings.json` | Shared project policy. |
| `.koder/settings.local.json` | Local project override, usually not committed. |
| `~/.koder/managed-settings.json` | High-priority local managed policy file. |

Additional workspace settings are `executionMode` (`workspace`, the default, or
`shell`), `cwd` (defaults to `repo` when importing the project), `importProject`
(boolean), `exclude` (an array of input path patterns), and `manifest` (SDK
Manifest fields). Set `importProject: false` when supplying your own `repo`
manifest entry. Local source entries are authorized and staged before provider
creation; they are not unrestricted host mounts.

`clientOptions` accepts the selected provider's SDK option fields, using their
Python names. Unknown fields and invalid values are rejected. For example:

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "docker",
    "networkAccess": true,
    "exposedPorts": [8080],
    "clientOptions": {"image": "python:3.13-slim"},
    "runAs": "worker",
    "manifest": {
      "users": [{"name": "worker"}],
      "environment": {
        "value": {"PACKAGE_REGISTRY_PASSWORD": {"$env": "MY_REGISTRY_PASSWORD"}}
      }
    }
  }
}
```

`runAs` applies to shell, file reads, patches, image reads and listings. The SDK
provisions manifest users and groups on providers that support them. Unix-local
rejects account provisioning because it would affect host accounts.

For Agents SDK 0.24 on E2B, Koder uses a small compatibility adapter for trusted
manifest account setup: `groupadd`, `useradd`, `usermod` and `chgrp` run through
the provider's root execution API with the system administration paths available.
Existing image accounts are reused instead of recreated. Model commands retain
their configured execution identity. A session that fails
before entering its running context is explicitly killed; successful
`pause_on_exit` sessions remain available for reconnection.

Declare preview ports before workspace creation. Start the service on that port
inside the workspace, then use `/sandbox preview 8080`. The model can call
`preview_url` after its normal permission check. Provider options determine
whether an endpoint is public, signed or local. Docker binds previews to host
loopback; its `network_mode="none"` cannot be combined with exposed ports. Blaxel
creates preview endpoints on demand, with Koder still requiring a declared port.

Use `{"$env": "VARIABLE_NAME"}` in manifest values or client options to inject an
explicit runtime value without committing the credential. Referenced manifest
environment values are marked ephemeral. Provider environment references and
secret-looking environment names are omitted from saved Koder state. A missing
reference fails before compute creation; it does not read unrelated host variables.

### Storage mounts and credential authority

Remote storage is optional. It can provide task files through a workspace directory
or hold snapshots for later recovery. Snapshots use local storage by default.
See [files, snapshots, and storage mounts](sandbox-storage.md) for examples,
credentials, and provider requirements.

### Snapshot sources

Set `snapshot` to `{"path": "~/backups/workspace.tar"}` or `{"id": "a-snapshot-id"}`
in the configured store, then use `/sandbox fresh`. See
[snapshot storage and recovery](sandbox-storage.md#save-and-reuse-snapshots).

## Excluded Commands

Excluded commands bypass sandbox execution and return to the normal permission flow. Use this only for commands that cannot run inside the sandbox and that you still want Koder to evaluate explicitly.

```bash
/sandbox exclude "touch *"
```

An excluded mutating command should still require approval unless your permission rules allow it. Exclusions are not a blanket allowlist.

## Filesystem Policy

The default protected metadata paths are:

```text
.git
.koder
.agents
.codex
```

Koder checks directly visible write targets under those paths before starting
a sandboxed command. This preflight is best effort: scripts, indirect paths and
filesystem changes after checking are not a race-free enforcement boundary.
The selected backend must supply any required process/filesystem confinement.
The unversioned macOS `unix-local` path uses `/usr/bin/sandbox-exec` for its write boundary, but
Koder does not treat availability as proof of complete host, repository-sync,
protected-subpath or network isolation.

## Network Policy

The following describes unversioned configuration. Version 1 uses the network
and credential controls described above, including managed WebFetch and MCP
HTTP paths.

Sandboxed shell network access defaults to disabled in policy. Unix-local does
not enforce `networkAccess` or domain lists. Koder reports those missing
guarantees in the degradation decision and does not provide a domain proxy for
local shell commands.

Inline scripts in workspace mode use normal command permission checks after the
workspace degradation decision. The legacy shell mode keeps its conservative
interpreter preflight. Backend confinement remains necessary for indirect writes.

Shell network policy is separate from model-provider access and Koder's own web search or web fetch tools.

Docker maps `networkAccess: false` to the SDK's `network_mode="none"`, which
disables the container's external network. E2B maps it to
`allow_internet_access=False`. Enabling network access restores the provider's
default networking; neither mapping implements domain allowlists or denylists.

Vercel maps disabled network access to `network_policy="deny-all"`. With network
enabled, `allowedDomains` maps to its custom allowlist when `deniedDomains` is
empty. The released SDK has no general hostname denylist, so that case remains
explicitly unsupported. `clientOptions` cannot override Koder's network-off or
translated allowlist policy.

## Credentials

Cloud backend account setup and permission choices are described in
[云沙箱验收：账号、权限与本地配置](sandbox-cloud-acceptance.md).

Sandbox commands receive a filtered environment. The Unix-local client also
disables the SDK's default full host-environment inheritance, so credentials
removed by Koder are not reintroduced when the SDK starts a subprocess.
Use the project's required Agents SDK version; older clients without this
control cannot execute through this adapter.

Docker and hosted backends retain their own `PATH`, `HOME`, temporary-directory
and OS identity defaults. Host values for those variables describe a different
machine and can break tools in the sandbox. Locale, terminal and timezone values
may still be forwarded. Explicit manifest environment values and command-mode
session overrides can supply paths intentionally; restoration uses current
environment authority with the same backend-specific filtering.

## Verify A Backend

See [backend validation](sandbox-validation.md) for isolated smoke tests, persistent
E2B and Docker checks, storage fixtures, and cleanup instructions. Account setup
is documented in [cloud sandbox configuration](sandbox-cloud-acceptance.md).

## Troubleshooting

If sandbox commands are denied unexpectedly, run:

```bash
/sandbox status
/sandbox backends
/permissions
```

Common states:

| Symptom | Meaning | What to do |
|---|---|---|
| `backend_available: false` | The configured backend cannot run right now. | Install or configure that backend, or select another one with `/sandbox enable <backend>`. |
| `backend_reason: unknown backend` | Settings request a backend id Koder does not know. | Change `sandbox.backend` to one listed by `/sandbox backends`. |
| A mutating command is auto-allowed | It may be allowed by ordinary permission rules. Sandbox-based auto-approval additionally requires proven host/workspace isolation, repository synchronization and every active policy guarantee. | Inspect the permission decision; neither `backend_available` nor `autoAllowBashIfSandboxed` alone grants approval. |
| Hosted backend says dependencies or credentials are missing | The optional provider is not configured. | Install the named provider package, set the named environment variable, or use `unix-local`. |
| Network domain lists do not block a local command | Domain filtering is policy-only for the selected backend. | Treat domain lists as status metadata until an enforcing backend or proxy is available. |

Choose a backend for the guarantees the task needs. Confirm availability and
the reported enforcement limits, and read any degradation/fallback approval
before accepting it. The current backend registry does not claim all guarantees
required for sandbox-based auto-approval.
