"""Build an unsigned optional Koder runtime; never read signing identities or profiles."""

from __future__ import annotations

import argparse
import json
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "koder_agent/harness/sandbox/macos_native"
RUNTIME_QUERY = """
import importlib.util, json, sys, sysconfig
application = importlib.util.find_spec('koder_agent')
print(json.dumps({
    'home': sys.base_prefix, 'prefix': sys.prefix,
    'paths': sysconfig.get_paths(),
    'libdir': sysconfig.get_config_var('LIBDIR'),
    'library': sysconfig.get_config_var('LDLIBRARY'),
    'koder_origin': application.origin if application else None,
}))
"""


def build(runtime_python: Path, output: Path, bundle_id: str) -> None:
    if sys.platform != "darwin":
        raise RuntimeError("the optional macOS runtime requires macOS and its SDK")
    if output.suffix != ".app" or output.exists():
        raise ValueError("output must be a new .app path")
    runtime = json.loads(
        subprocess.check_output([str(runtime_python), "-I", "-c", RUNTIME_QUERY], text=True)
    )
    paths = runtime["paths"]
    if runtime["koder_origin"] is None:
        raise ValueError("the selected isolated Python environment must contain Koder")
    library = Path(runtime["libdir"]) / runtime["library"]
    if not library.is_file():
        raise ValueError("the selected Python runtime needs its shared libpython library")
    module_paths = list(
        dict.fromkeys(
            [
                paths["stdlib"],
                str(Path(paths["stdlib"]) / "lib-dynload"),
                paths["purelib"],
                paths["platlib"],
            ]
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="koder-macos-build-", dir=output.parent) as temporary:
        root = Path(temporary)
        bundle = root / output.name
        binaries, resources = bundle / "Contents/MacOS", bundle / "Contents/Resources"
        binaries.mkdir(parents=True)
        resources.mkdir()
        header = root / "runtime_config.h"
        header.write_text(
            f"#define KODER_PYTHON_HOME {json.dumps(runtime['home'])}\n"
            f"#define KODER_PYTHON_PREFIX {json.dumps(runtime['prefix'])}\n"
            f"#define KODER_PYTHON_LIBRARY {json.dumps(str(library))}\n"
            "static const char *koder_module_paths[] = {\n"
            + "".join(f"    {json.dumps(path)},\n" for path in module_paths)
            + "    NULL\n};\n"
        )
        subprocess.run(
            [
                "xcrun",
                "clang",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                "-I",
                paths["include"],
                "-I",
                str(root),
                "-c",
                str(SOURCE / "runner.c"),
                "-o",
                str(root / "runner.o"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "xcrun",
                "clang++",
                "-std=c++20",
                "-fblocks",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                "-mmacosx-version-min=27.0",
                str(SOURCE / "domain.mm"),
                str(root / "runner.o"),
                "-lEndpointSecurity",
                "-lproc",
                "-lbsm",
                "-framework",
                "Foundation",
                "-Wl,-export_dynamic",
                "-Wl,-undefined,dynamic_lookup",
                "-o",
                str(binaries / "python"),
            ],
            check=True,
        )
        entry = binaries / "koder"
        entry.write_text(
            "#!/bin/sh\n"
            'runtime_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 1\n'
            'if [ "${1-}" = "--allow-process-setid-restriction" ]; then\n'
            "  shift\n"
            '  exec "$runtime_dir/python" --koder-allow-process-setid-restriction -I -c '
            '\'import sys; sys.argv[0]="koder"; from koder_agent.cli import run; run()\' "$@"\n'
            "fi\n"
            'exec "$runtime_dir/python" -I -c '
            '\'import sys; sys.argv[0]="koder"; from koder_agent.cli import run; run()\' "$@"\n'
        )
        entry.chmod(0o755)
        (binaries / "python3").symlink_to("python")
        (bundle / "Contents/Info.plist").write_bytes(
            plistlib.dumps(
                {
                    "CFBundleIdentifier": bundle_id,
                    "CFBundleName": "Koder Sandbox Runtime",
                    "CFBundleExecutable": "python",
                    "CFBundlePackageType": "APPL",
                    "LSMinimumSystemVersion": "27.0",
                }
            )
        )
        (resources / "entitlements.plist").write_bytes(
            plistlib.dumps(
                {
                    "com.apple.developer.endpoint-security.client": True,
                    "com.apple.security.cs.disable-library-validation": True,
                }
            )
        )
        (resources / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
        # Publish only after compilation; an existing operator bundle is never replaced.
        if output.exists():
            raise FileExistsError(output)
        shutil.move(str(bundle), str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bundle-id", required=True)
    args = parser.parse_args()
    build(args.runtime_python.absolute(), args.output.absolute(), args.bundle_id)
    print(f"Built {args.output}; signing and provisioning were not performed.")


if __name__ == "__main__":
    main()
