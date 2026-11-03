"""Keep the explicitly selected synthetic OAuth TUI journey off native Keychain."""

import os

if os.environ.get("KODER_SYNTHETIC_OAUTH") == "1":
    from koder_agent.auth.secure_storage import SecureStorage

    SecureStorage.is_available = lambda self: False

    if os.environ.get("KODER_SYNTHETIC_PROVIDER_LEGACY_ORIGIN"):
        from urllib.parse import urlsplit

        from koder_agent.auth import constants
        from koder_agent.auth.providers import claude
        from koder_agent.harness.sandbox import provider_auth

        base = os.environ["KODER_SYNTHETIC_PROVIDER_LEGACY_ORIGIN"]
        parsed = urlsplit(base)
        assert parsed.scheme == "https" and parsed.hostname == "127.0.0.1" and parsed.port
        assert parsed.path == "/v1" and not parsed.query and not parsed.fragment
        constants.ANTHROPIC_API_BASE = claude.ANTHROPIC_API_BASE = base
        original_origins = provider_auth.provider_origins
        provider_auth.provider_origins = lambda provider: (
            (f"https://127.0.0.1:{parsed.port}",)
            if provider == "claude"
            else original_origins(provider)
        )
