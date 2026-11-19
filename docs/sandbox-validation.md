# Validate a sandbox backend

Run no-model smoke checks from the repository root with the Python interpreter
from your installed Koder environment:

```bash
koder_python=/path/to/installed/koder/bin/python
uv run --no-project --no-env-file --python "$koder_python" python scripts/sandbox_backend_smoke.py --backend unix-local
uv run --no-project --no-env-file --python "$koder_python" python scripts/sandbox_backend_smoke.py --backend unix-local --case protected-paths
uv run --no-project --no-env-file --python "$koder_python" python scripts/sandbox_backend_smoke.py --all --skip-unconfigured
```

Inspect the result of each selected case: the suite includes `pwd`, workspace
writes, escape attempts and timeout checks. A passing single case does not prove
the others, and skipped or unconfigured cases are not passing runtime evidence.

## Backend conformance suite

`scripts/sandbox_conformance.py` runs contract tests against real version 1
workspaces without any model call. Run it with a plain Python 3.11+ interpreter
(not under `uv run`, which can put the checkout's `.venv` first on `PATH`); it
re-executes through the installed Koder runtime, its dependency parity check,
a temporary HOME/XDG tree and the isolated runner's guards:

```bash
python3 scripts/sandbox_conformance.py --koder "$(command -v koder)" \
  --backend docker --image python:3.13-slim \
  --profile stdio --profile filesystem --profile resources \
  --report /tmp/docker-conformance.json
```

`core` (`C-EXEC-01..05`) always runs. Other profiles are `stdio`
(`C-STDIO-01..04`), `filesystem` (`C-FS-01..05`), `proxy` (`C-NET-01..03`),
`proxy-tls` (`C-TLS-01..04`, implies `proxy`) and `resources` (`C-RES-01..02`).
Proxy profiles use a disposable local HTTPS upstream (HTTP/1.1, HTTP/2 and a
WebSocket echo) with a fresh 24-hour EC P-256 root that only the workspace's
egress gate trusts; nothing is added to a system keychain. Its routes echo the
received credential, redirect to a forbidden path and stream until revoked.
`--tls-client` selects the guest clients for `C-TLS-01` (default: Python
`urllib`, curl and Node `fetch`); the selection is recorded in the report.

The JSON report lists each contract's status. `conforms` is true only when
every contract of every selected profile has a passing test and the run was
complete: `-k`/`-m` filters, skips, expected failures or a missing contract set
`partial_run: true` and `conforms: false`. Hosted backends are refused because
the isolated runner blocks their remote services. The suite's own self-tests
run in ordinary test runs and prove that injected defects (ignored timeouts,
truncated streams, lenient redirects, missing echo masking) fail the matching
contracts.

Version 1 `unix-local` requires the optional signed macOS runtime. Docker's
direct forced-proxy route needs an image with its control layout; build the
conformance image, which also provides curl and Node 24:

```bash
docker build -t koder-sandbox-conformance:local scripts/sandbox-conformance-image
```

`--network-transport proxy_relay` checks the stdio relay route even with that
labeled image; a plain image such as `python:3.13-slim` selects the relay
automatically. The direct Docker route listens with TLS, which Python `urllib`
cannot use as a proxy, so run its proxy profiles with `--tls-client curl` (and
`node`).

For persistent E2B acceptance with the configured test account:

```bash
uv run --no-project --no-env-file --python /path/to/installed/koder/bin/python \
  python scripts/e2b_workspace_acceptance.py \
  --env-file "$HOME/.config/koder/sandbox-acceptance/e2b.env" \
  --output /tmp/koder-e2b-workspace.json
```

The driver uses a temporary HOME/project, synthetic data and a scripted model.
It creates short-lived, uniquely tagged E2B sandboxes and checks actual tools,
identity, process control, network policy, previews, persistence, pause/reconnect
and deletion. It never prints the API key. Cleanup checks running and paused
resources through E2B's API and only kills resources with the exact test tag.
Unexpected leftovers fail the run and preserve the local recovery directory.

For a real persistent Docker workspace check, start your local Docker daemon,
pull a Python image, and use the installed Koder interpreter:

```bash
docker pull python:3.13-slim
uv run --no-project --no-env-file --python /path/to/installed/koder/bin/python \
  python scripts/docker_workspace_acceptance.py --output /tmp/koder-docker-workspace.json
```

The driver uses synthetic project data, an isolated host environment, and the
current local Docker Unix socket. It checks remote edits and export, image
reading, host credential isolation, interactive input, execution deadlines,
snapshots, network denial against a reachable local control, and preview ports.
It creates and deletes its own labeled containers and reports any cleanup
failure. It does not call a model API or validate hosted providers.

Select `--case manifest` to check users, groups, non-root execution, explicit
environment values, package installation, executable local inputs, and ephemeral
snapshot exclusion/restoration. The package check installs a synthetic local
wheel with networking disabled.

The Git case needs `git` and CA certificates. The storage case also needs
rclone and FUSE, plus a local Garage S3 service. Build the supplied test images
with empty build contexts, then run all cases:

```bash
docker build -t koder-sandbox-acceptance:local - < scripts/docker_workspace_acceptance.Dockerfile
docker build -t koder-storage-acceptance:local - < scripts/docker_storage_acceptance.Dockerfile
docker pull dxflrs/garage:v2.5.0
uv run --no-project --no-env-file --python /path/to/installed/koder/bin/python \
  python scripts/docker_workspace_acceptance.py --image koder-storage-acceptance:local \
  --case all --output /tmp/koder-docker-all.json
```

`--case git` fetches the public `octocat/Hello-World` repository at a pinned
commit, edits and exports a file, and checks clone scratch cleanup. This case
requires outbound HTTPS. The image build downloads Git from Debian package
repositories. Test containers are deleted automatically; the reusable test image
can be removed with `docker image rm koder-sandbox-acceptance:local`.

`--case storage` creates a disposable Garage service with generated test
credentials. It verifies real S3-compatible FUSE read/write and read-only
behavior, remote snapshot storage, credential exclusion and mount recovery.
The harness endpoint binds to loopback. Test data stays in the service container,
which is deleted after the check. This verifies S3 compatibility; it does not
verify AWS IAM, cloud networking or the other five storage providers.

Add `--storage-credential-file` to test the external-file authority path. That
case uses fixed synthetic credentials provisioned in the test image, usable
only with the disposable local fixture service. It verifies that compute-only
read access creates no host bind mount. Rebuild the storage test image when
changing between revisions of the driver.

If the service image cannot be downloaded, build it from the matching
[official Garage binary](https://garagehq.deuxfleurs.fr/download/). This example
uses Linux ARM64; select the matching architecture for your Docker daemon:

```bash
garage_build_dir="$(mktemp -d)"
curl -fL https://garagehq.deuxfleurs.fr/_releases/v2.5.0/aarch64-unknown-linux-musl/garage \
  -o "$garage_build_dir/garage"
touch "$garage_build_dir/garage.toml"
docker build -t koder-garage-acceptance:2.5.0 -f - "$garage_build_dir" <<'DOCKERFILE'
FROM scratch
COPY --chmod=755 garage /garage
COPY garage.toml /etc/garage.toml
DOCKERFILE
rm -rf "$garage_build_dir"
```

Pass `--storage-image koder-garage-acceptance:2.5.0` to use this image. The driver
fills in a private configuration before starting the service. Image setup follows
[Garage's single-node quick start](https://garagehq.deuxfleurs.fr/documentation/quick-start/).
The reusable storage images remain local and can be removed after testing.

