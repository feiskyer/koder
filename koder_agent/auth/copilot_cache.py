"""Read one selected native Copilot cache without starting SDK authentication."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .base import OAuthTokens


class CopilotCacheError(ValueError):
    """Invalid selected cache; messages never include credential contents."""


@dataclass(frozen=True)
class CopilotCachePaths:
    token_dir: Path
    access_token_file: Path
    api_key_file: Path

    @property
    def lock_path(self) -> Path:
        return self.token_dir / ".koder-login.lock"


@dataclass(frozen=True)
class CopilotCacheSource:
    token_dir: str
    access_token_file: str
    access_token_sha256: str
    api_key_file: str
    api_key_sha256: str

    def __post_init__(self):
        for value in (self.token_dir, self.access_token_file, self.api_key_file):
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise CopilotCacheError("Copilot cache paths must be absolute")
        for value in (self.access_token_sha256, self.api_key_sha256):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise CopilotCacheError("Copilot cache source digest is invalid")
        _distinct_paths(self.paths)

    @property
    def paths(self) -> CopilotCachePaths:
        return CopilotCachePaths(
            Path(self.token_dir), Path(self.access_token_file), Path(self.api_key_file)
        )


def _distinct_paths(paths: CopilotCachePaths) -> None:
    if len({paths.access_token_file, paths.api_key_file, paths.lock_path}) != 3:
        raise CopilotCacheError("Copilot cache files and publication lock must be distinct")


def resolve_cache_paths() -> CopilotCachePaths:
    """Match LiteLLM's native path rules, including absolute filename overrides."""
    # These defaults are inline in LiteLLM's Authenticator, not exported constants.
    directory = os.getenv(
        "GITHUB_COPILOT_TOKEN_DIR", os.path.expanduser("~/.config/litellm/github_copilot")
    )

    def filename(name, default):
        path = Path(os.path.abspath(os.path.join(directory, os.getenv(name, default))))
        # Freeze parent-directory aliases without following a leaf symlink.
        return path.parent.resolve() / path.name

    paths = CopilotCachePaths(
        Path(directory).resolve(),
        filename("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token"),
        filename("GITHUB_COPILOT_API_KEY_FILE", "api-key.json"),
    )
    _distinct_paths(paths)
    return paths


def resolve_exchange_url() -> str:
    return os.getenv(
        "GITHUB_COPILOT_API_KEY_URL", "https://api.github.com/copilot_internal/v2/token"
    )


def validate_exchange_url(exchange_url: str) -> None:
    """Validate a credential-bearing endpoint before any authentication request."""
    try:
        if not isinstance(exchange_url, str) or any(
            ord(c) <= 32 or ord(c) == 127 for c in exchange_url
        ):
            raise ValueError
        endpoint = urlsplit(exchange_url)
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or "#" in exchange_url
            or (endpoint.port is not None and not 0 < endpoint.port < 65536)
        ):
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise CopilotCacheError(
            "Copilot exchange requires an HTTPS URL without user info or fragment"
        ) from None


def tokens_from_cache(github_token: str, api_key_info: dict, *, exchange_url: str) -> OAuthTokens:
    """Retain both native credentials; GitHub's token is not an OAuth refresh token."""
    if not isinstance(github_token, str) or not github_token.strip():
        raise CopilotCacheError("Copilot cache has no valid GitHub access token")
    if not isinstance(api_key_info, dict):
        raise CopilotCacheError("Copilot API cache must be an object")
    validate_exchange_url(exchange_url)
    token, expiry = api_key_info.get("token"), api_key_info.get("expires_at")
    if not isinstance(token, str) or not token.strip():
        raise CopilotCacheError("Copilot API cache has no valid API token")
    try:
        if isinstance(expiry, bool) or not isinstance(expiry, (int, float)):
            raise ValueError
        if expiry <= 0 or not math.isfinite(expiry) or not math.isfinite(expiry * 1000):
            raise ValueError
        # Also reject non-JSON values in otherwise unknown native fields.
        encoded = json.dumps(api_key_info, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        raise CopilotCacheError("Copilot API cache has invalid expiry or JSON values") from None
    endpoints = api_key_info.get("endpoints", {})
    if not isinstance(endpoints, dict) or (
        "api" in endpoints
        and (not isinstance(endpoints["api"], str) or not endpoints["api"].strip())
    ):
        raise CopilotCacheError("Copilot API cache has invalid endpoints")
    return OAuthTokens(
        provider="github_copilot",
        access_token=token,
        refresh_token="",
        expires_at=int(expiry * 1000),
        extra={
            "copilot_github_token": github_token,
            "copilot_api_key_info": json.loads(encoded),
            "copilot_exchange_url": exchange_url,
        },
    )


def validate_tokens(tokens: OAuthTokens) -> None:
    expected = tokens_from_cache(
        tokens.extra.get("copilot_github_token"),
        tokens.extra.get("copilot_api_key_info"),
        exchange_url=tokens.extra.get("copilot_exchange_url"),
    )
    if (
        tokens.provider != expected.provider
        or tokens.access_token != expected.access_token
        or tokens.expires_at != expected.expires_at
        or tokens.refresh_token
    ):
        raise CopilotCacheError("Copilot credential fields disagree with their native cache")


def _read_file(path: Path) -> bytes:
    if path.is_symlink():
        raise CopilotCacheError("Refusing a symbolic-link Copilot cache file")
    with path.open("rb") as stream:
        value = stream.read(65537)
    if len(value) > 65536:
        raise CopilotCacheError("Copilot cache exceeds the Vault credential limit")
    return value


def read_cache(paths: CopilotCachePaths) -> tuple[OAuthTokens, CopilotCacheSource]:
    """Read the pair while the caller holds the native publication lock."""
    access, api = _read_file(paths.access_token_file), _read_file(paths.api_key_file)
    try:
        tokens = tokens_from_cache(
            access.decode().strip(), json.loads(api), exchange_url=resolve_exchange_url()
        )
    except (UnicodeError, ValueError):
        raise CopilotCacheError("Copilot cache contains invalid credentials") from None
    return tokens, CopilotCacheSource(
        str(paths.token_dir),
        str(paths.access_token_file),
        hashlib.sha256(access).hexdigest(),
        str(paths.api_key_file),
        hashlib.sha256(api).hexdigest(),
    )


def cleanup_cache(source: CopilotCacheSource) -> tuple[str, ...]:
    """Remove each frozen source independently; changed records remain untouched."""
    retained = []
    for name, path, digest in (
        ("access-token", Path(source.access_token_file), source.access_token_sha256),
        ("api-key.json", Path(source.api_key_file), source.api_key_sha256),
    ):
        if path.is_symlink():
            retained.append(name)
            continue
        try:
            value = _read_file(path)
        except FileNotFoundError:
            continue
        except CopilotCacheError:
            retained.append(name)
            continue
        if hashlib.sha256(value).hexdigest() == digest:
            path.unlink()
        else:
            retained.append(name)
    return tuple(retained)
