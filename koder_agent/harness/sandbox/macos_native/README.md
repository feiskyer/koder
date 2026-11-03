# Optional macOS runtime

This entry runs Koder and its Endpoint Security observer in one process on macOS
27 or newer. Workloads stay in separate inherited Seatbelt sandboxes. It adds no
daemon or system extension, and does not change the ordinary Koder entry point.

Build against an existing Python environment containing Koder:

```sh
uv run --no-project --no-env-file python scripts/build_macos_runtime.py \
  --runtime-python /path/to/koder/bin/python \
  --output /path/to/KoderSandbox.app \
  --bundle-id your.registered.bundle.identifier
```

The bundle uses that environment in place; it does not copy or install Python
dependencies. `Contents/MacOS/koder` starts Koder; `python` and `python3` retain the
Python command interface. Rebuild after changing the native control ABI.

Building grants no Endpoint Security permission. The operator must provision and
sign the bundle for its registered identifier with Apple's managed
`com.apple.developer.endpoint-security.client` entitlement. The supplied
entitlements also permit loading the selected external Python runtime. The
builder does not inspect identities, access profiles, or perform identity signing.
The descendants API needs neither root nor Full Disk Access.

The non-root ES client also prevents **this Koder process and all its
descendants** from executing setuid/setgid programs, including host MCP and
unsandboxed helpers. This OS restriction lasts while the observer is active.
It is not confined to the selected workspace. To accept that process-wide scope,
start the optional entry with this explicit first argument:

```sh
/path/to/KoderSandbox.app/Contents/MacOS/koder --allow-process-setid-restriction
```

Without that startup opt-in, Koder refuses to create the ES observer. Project
settings and environment variables cannot supply this approval. The ordinary
Koder entry remains unchanged.

Startup checks the ABI and ES capability before workspace execution. An event
gap or unconfirmed descendant exit retains cleanup responsibility. Controller
death is not a kernel-enforced workspace deadline; uncertain prior allocations
cannot be reclaimed from a saved PID alone.
