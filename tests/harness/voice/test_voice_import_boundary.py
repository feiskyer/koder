"""Voice controls must not initialize providers before an actual operation."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

# Do not use -I/-S: these children must retain the installed-runtime runner's
# sitecustomize access guards and synthetic profile, without pytest's imports.
_GUARDS = """
import asyncio
import importlib
import os
import pathlib
import sys
from collections.abc import MutableMapping
from types import SimpleNamespace

blocked_modules = (
    "openai", "agents", "mcp", "litellm", "google", "vertexai",
    "anthropic", "sounddevice", "httpx",
    "koder_agent.auth", "koder_agent.config", "koder_agent.utils.client",
    "koder_agent.providers", "koder_agent.agentic", "koder_agent.mcp",
    "koder_agent.harness.voice.keyterms",
)
attempts = []

def forbidden_module(name):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in blocked_modules)

# Installed distribution .pth files can create these empty namespaces before
# sitecustomize. They are not provider implementations; allow only their
# original namespace objects, never any new Google implementation modules.
startup_namespaces = {
    name: sys.modules[name]
    for name in ("google", "google.cloud")
    if name in sys.modules
    and getattr(sys.modules[name], "__file__", None) is None
    and getattr(getattr(sys.modules[name], "__spec__", None), "origin", None) is None
    and hasattr(sys.modules[name], "__path__")
}
preloaded = [
    name for name in sys.modules
    if forbidden_module(name) and name not in startup_namespaces
]
assert not preloaded, ("provider dependencies present before the voice import", preloaded)
assert hasattr(sys, "_koder_isolated_test_state"), "child lost isolated-runner guards"

class ForbiddenAccess(RuntimeError):
    pass

def forbid(kind):
    attempts.append(kind)
    raise ForbiddenAccess("Forbidden cold voice access: " + kind)

class ImportGuard:
    def find_spec(self, fullname, path=None, target=None):
        if forbidden_module(fullname):
            forbid("import:" + fullname)

sys.meta_path.insert(0, ImportGuard())

class EnvironmentGuard(MutableMapping):
    def __init__(self, original):
        self.original = original

    def check(self, key):
        if (
            key.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_CREDENTIALS"))
            or key in {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}
        ):
            forbid("credential-environment:" + key)

    def __getitem__(self, key):
        self.check(key)
        return self.original[key]

    def __setitem__(self, key, value):
        self.check(key)
        self.original[key] = value

    def __delitem__(self, key):
        self.check(key)
        del self.original[key]

    def __iter__(self):
        return iter(self.original)

    def __len__(self):
        return len(self.original)

    def copy(self):
        return dict(self)

os.environ = EnvironmentGuard(os.environ)

def audit(event, arguments):
    if event in {
        "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
        "subprocess.Popen", "ctypes.dlopen",
    }:
        forbid(event)
    if event in {"open", "os.listdir", "os.scandir", "os.mkdir"} and arguments:
        raw = arguments[0]
        if isinstance(raw, (str, bytes, os.PathLike)):
            path = pathlib.Path(os.fsdecode(raw))
            if (
                ".koder" in path.parts or "tokens" in path.parts
                or path.name in {
                    "config.yaml", "credentials.json", "application_default_credentials.json",
                    ".netrc", ".git-credentials",
                }
                or path.name == ".env" or path.name.startswith(".env.")
            ):
                forbid("profile:" + path.name)

sys.addaudithook(audit)
"""


def run_guarded(source, tmp_path):
    script = (
        _GUARDS
        + "\n"
        + textwrap.dedent(source)
        + """
assert attempts == [], attempts
assert not [
    name for name in sys.modules
    if forbidden_module(name) and name not in startup_namespaces
]
assert all(sys.modules.get(name) is module for name, module in startup_namespaces.items())
print("VOICE_IMPORT_BOUNDARY_OK")
"""
    )
    result = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(Path(__file__).resolve().parents[3]),
            "--no-sync",
            "--no-config",
            "--no-env-file",
            "--python",
            sys.executable,
            "python",
            "-c",
            script,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "VOICE_IMPORT_BOUNDARY_OK"
    assert result.stderr == ""


@pytest.mark.parametrize(
    "module", ["koder_agent.harness.voice", "koder_agent.harness.voice.service"]
)
def test_fresh_import_does_not_initialize_sdks_or_access_credentials(module, tmp_path):
    run_guarded(f"importlib.import_module({module!r})", tmp_path)


def test_package_exports_are_lazy_and_preserve_service_identities(tmp_path):
    run_guarded(
        """
        voice = importlib.import_module("koder_agent.harness.voice")
        assert "koder_agent.harness.voice.service" not in sys.modules
        expected = [
            "SUPPORTED_VOICE_PROVIDERS", "VoiceDictationController", "VoiceDictationError",
            "resolve_voice_credentials", "resolve_voice_provider", "should_start_voice_shortcut",
        ]
        assert voice.__all__ == expected
        assert set(expected) <= set(dir(voice))
        namespace = {}
        exec("from koder_agent.harness.voice import *", namespace)
        service = importlib.import_module("koder_agent.harness.voice.service")
        for name in expected:
            assert namespace[name] is getattr(voice, name) is getattr(service, name)
        assert {"AsyncOpenAI", "get_config", "httpx"} <= set(dir(service))
        try:
            voice.not_a_voice_export
        except AttributeError:
            pass
        else:
            raise AssertionError("unknown package attributes must fail normally")
        """,
        tmp_path,
    )


@pytest.mark.parametrize(
    "module", ["koder_agent.harness.voice", "koder_agent.harness.voice.service"]
)
def test_idle_construction_and_control_state_are_sdk_free(module, tmp_path):
    run_guarded(
        f"""
        voice = importlib.import_module({module!r})
        config = SimpleNamespace(voice=SimpleNamespace(enabled=False, provider=None, model=None))
        calls = []
        def config_getter():
            calls.append("config")
            return config
        def model_provider_getter():
            raise AssertionError("idle construction must not resolve the model provider")
        controller = voice.VoiceDictationController(config_getter, model_provider_getter)
        assert calls == []
        assert not controller.is_busy and not controller.is_recording
        assert calls == []
        assert controller.is_enabled() is False
        config.voice.enabled = True
        assert controller.is_enabled() is True
        assert calls == ["config", "config"]
        controller.cancel()
        assert not controller.is_busy and not controller.is_recording
        service = importlib.import_module("koder_agent.harness.voice.service")
        assert isinstance(controller.transcriber, service.ProviderVoiceTranscriber)
        recorder = controller.recorder_factory()
        assert isinstance(recorder, service.SoundDeviceRecorder)
        assert recorder._stream is None
        assert voice.resolve_voice_provider(config, "OPENAI") == "openai"
        assert service.resolve_voice_model(config, "openai") == "gpt-4o-mini-transcribe"
        assert service.resolve_voice_model(config, "gemini") == "gemini-2.5-flash"
        assert not voice.should_start_voice_shortcut(
            buffer_text="words ", cursor_position=6, last_space_at=1,
            now=1.1, enabled=True, busy=False,
        )
        """,
        tmp_path,
    )


def test_unsupported_transcription_does_not_resolve_provider_dependencies(tmp_path):
    run_guarded(
        """
        from koder_agent.harness.voice import service
        try:
            asyncio.run(service.ProviderVoiceTranscriber().transcribe(
                audio_bytes=b"synthetic", provider="unsupported",
            ))
        except service.VoiceDictationError:
            pass
        else:
            raise AssertionError("unsupported providers must still fail")
        """,
        tmp_path,
    )


@pytest.mark.parametrize("provider", ["openai", "chatgpt", "azure"])
def test_operation_uses_patched_lazy_dependencies_without_resolving_unneeded_sdk(
    provider, tmp_path
):
    run_guarded(
        f"""
        from koder_agent.harness.voice import service
        provider = {provider!r}
        config = SimpleNamespace(
            voice=SimpleNamespace(
                api_key=None, base_url="https://voice.example.invalid/v1",
                model="synthetic-voice-model", api_version="synthetic-version",
            ),
            model=SimpleNamespace(provider=provider, api_key=None, base_url=None),
        )
        events = []
        headers = {{"Authorization": "Bearer synthetic-token"}}
        def auth(name):
            events.append(("auth", name))
            return "synthetic-key", headers, None
        class Client:
            def __init__(self, **kwargs):
                events.append(("client", kwargs))
                self.audio = SimpleNamespace(
                    transcriptions=SimpleNamespace(create=self.create),
                )
            async def create(self, **kwargs):
                assert kwargs["model"] == "synthetic-voice-model"
                assert kwargs["file"].read() == b"synthetic"
                assert kwargs["prompt"] == "Koder"
                events.append(("request", kwargs["response_format"]))
                return " synthetic transcript "
            async def close(self):
                events.append(("close",))
        service.__dict__.update(
            get_provider_auth_info=auth,
            get_config=lambda: config,
            get_all_keyterms=lambda cwd: ["Koder"],
        )
        client_name = "AsyncAzureOpenAI" if provider == "azure" else "AsyncOpenAI"
        service.__dict__[client_name] = Client
        result = asyncio.run(service.ProviderVoiceTranscriber().transcribe(
            audio_bytes=b"synthetic", provider=provider,
        ))
        assert result == "synthetic transcript"
        assert events[0] == ("auth", provider)
        assert [event[0] for event in events] == ["auth", "client", "request", "close"]
        options = events[1][1]
        assert options["api_key"] == "synthetic-key"
        assert options["default_headers"] == headers
        if provider == "azure":
            assert options["azure_endpoint"] == "https://voice.example.invalid/v1"
            assert options["api_version"] == "synthetic-version"
        else:
            assert options["base_url"] == "https://voice.example.invalid/v1"
        """,
        tmp_path,
    )


@pytest.mark.parametrize("provider", ["google", "gemini"])
def test_gemini_operation_can_use_patched_httpx_without_openai_initialization(provider, tmp_path):
    run_guarded(
        f"""
        from koder_agent.harness.voice import service
        events = []
        config = SimpleNamespace(voice=SimpleNamespace(model="synthetic-gemini-model"))
        class Client:
            def __init__(self, **kwargs):
                assert kwargs == {{"timeout": 60.0}}
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                events.append("close")
            async def post(self, url, **kwargs):
                assert url == (
                    "https://voice.example.invalid/custom/models/"
                    "synthetic-gemini-model:generateContent"
                )
                assert kwargs["params"] == {{"key": "synthetic-key"}}
                events.append("request")
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {{"candidates": [{{"content": {{
                        "parts": [{{"text": "synthetic transcript"}}],
                    }}}}]}},
                )
        service.__dict__.update(
            get_config=lambda: config,
            resolve_voice_credentials=lambda name: (
                "synthetic-key", {{}}, "https://voice.example.invalid/custom",
            ),
            httpx=SimpleNamespace(AsyncClient=Client),
        )
        result = asyncio.run(service.ProviderVoiceTranscriber().transcribe(
            audio_bytes=b"synthetic", provider={provider!r},
        ))
        assert result == "synthetic transcript"
        assert events == ["request", "close"]
        """,
        tmp_path,
    )


@pytest.mark.parametrize("operation", ["credentials", "transcription"])
def test_first_operation_resolves_uncached_dependencies_not_just_module_getattr(
    operation, tmp_path
):
    run_guarded(
        f"""
        from koder_agent.harness.voice import service
        imports, closed = [], []
        config = SimpleNamespace(
            voice=SimpleNamespace(
                api_key=None, base_url="https://voice.example.invalid/v1",
                model="synthetic-model",
            ),
            model=SimpleNamespace(provider="openai", api_key=None, base_url=None),
        )
        # This intentionally synthetic environment name is allowed by the
        # guard. No real credential names or provider implementations are used.
        os.environ["VOICE_TEST_FIXTURE"] = "synthetic-key"
        class Client:
            def __init__(self, **kwargs):
                assert kwargs["api_key"] == "synthetic-key"
                self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))
            async def create(self, **kwargs):
                assert kwargs["model"] == "synthetic-model"
                assert kwargs["file"].read() == b"synthetic"
                return "synthetic transcript"
            async def close(self):
                closed.append(True)
        modules = {{
            "koder_agent.auth.client_integration": SimpleNamespace(
                get_provider_auth_info=lambda provider: (None, {{}}, None),
            ),
            "koder_agent.config": SimpleNamespace(get_config=lambda: config),
            "koder_agent.utils.client": SimpleNamespace(
                get_provider_api_env_var=lambda provider: "VOICE_TEST_FIXTURE",
            ),
            "openai": SimpleNamespace(AsyncOpenAI=Client),
            "koder_agent.harness.voice.keyterms": SimpleNamespace(
                get_all_keyterms=lambda cwd: [],
            ),
        }}
        def import_dependency(name):
            imports.append(name)
            return modules[name]
        service._import_module = import_dependency
        assert "get_config" not in vars(service)
        assert "get_provider_auth_info" not in vars(service)
        assert "AsyncOpenAI" not in vars(service)
        if {operation!r} == "credentials":
            assert service.resolve_voice_credentials("openai") == (
                "synthetic-key", {{}}, "https://voice.example.invalid/v1",
            )
            assert imports == list(modules)[:3]
        else:
            result = asyncio.run(service.ProviderVoiceTranscriber().transcribe(
                audio_bytes=b"synthetic", provider="openai",
            ))
            assert result == "synthetic transcript"
            assert imports == list(modules)
            assert closed == [True]
            assert service.AsyncOpenAI is Client
        assert service.get_config is modules["koder_agent.config"].get_config
        """,
        tmp_path,
    )


@pytest.mark.parametrize(
    "name,module,attribute",
    [
        ("AsyncOpenAI", "openai", "AsyncOpenAI"),
        ("AsyncAzureOpenAI", "openai", "AsyncAzureOpenAI"),
        ("get_provider_auth_info", "koder_agent.auth.client_integration", "get_provider_auth_info"),
        ("get_config", "koder_agent.config", "get_config"),
        ("get_provider_api_env_var", "koder_agent.utils.client", "get_provider_api_env_var"),
        ("get_all_keyterms", "koder_agent.harness.voice.keyterms", "get_all_keyterms"),
        ("httpx", "httpx", None),
    ],
)
def test_explicit_dependency_access_preserves_original_public_symbol_identity(
    name, module, attribute
):
    from koder_agent.harness.voice import service

    dependency_module = importlib.import_module(module)
    expected = getattr(dependency_module, attribute) if attribute else dependency_module
    assert getattr(service, name) is expected
    assert getattr(service, name) is expected


def test_explicit_service_wildcard_keeps_existing_public_symbols():
    from koder_agent.harness.voice import service

    namespace = {}
    exec("from koder_agent.harness.voice.service import *", namespace)
    for name in (
        "VoiceDictationController",
        "VoiceDictationError",
        "ProviderVoiceTranscriber",
        "SoundDeviceRecorder",
        "SUPPORTED_VOICE_PROVIDERS",
        "resolve_voice_credentials",
        "resolve_voice_provider",
        "resolve_voice_model",
        "should_start_voice_shortcut",
        "AsyncOpenAI",
        "AsyncAzureOpenAI",
        "httpx",
        "get_config",
        "get_provider_auth_info",
        "get_provider_api_env_var",
        "get_all_keyterms",
    ):
        assert namespace[name] is getattr(service, name)


def test_cold_guards_detect_forbidden_work_even_when_caller_swallows_it(tmp_path):
    run_guarded(
        """
        import socket
        import subprocess
        checks = [
            ("import:openai", lambda: importlib.import_module("openai")),
            ("credential-environment:OPENAI_API_KEY", lambda: os.getenv("OPENAI_API_KEY")),
            ("profile:config.yaml", lambda: open("config.yaml")),
            ("socket.getaddrinfo", lambda: socket.getaddrinfo("127.0.0.1", 443)),
            ("subprocess.Popen", lambda: subprocess.run(["must-not-start"])),
        ]
        for expected, operation in checks:
            try:
                operation()
            except ForbiddenAccess:
                pass
            else:
                raise AssertionError("guard did not reject " + expected)
            assert attempts == [expected], attempts
            attempts.clear()
        """,
        tmp_path,
    )
