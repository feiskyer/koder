"""Provider sign-in and the credential Vault, as ``koder auth`` and ``koder vault`` do them.

Status comes from the builders behind ``koder auth status --json``, a sign-in
runs the same callback listener or device polling the command line runs, and
signing out is ``koder auth revoke``. Nothing here returns a token or a Vault
value: a credential is reported as present, with its account and expiry.

A flow that needs a terminal is not imitated. Its provider is listed with
``terminal_only`` and the command to run there instead.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import parse_qs, unquote, urlparse

from aiohttp import web

from ..http import ApiError, blocking, json_response, read_json, text_field

logger = logging.getLogger(__name__)

# How long a provider waits for the person, as `koder auth login --timeout` defaults.
LOGIN_TIMEOUT = 300.0
# How long starting a device sign-in waits for the provider to issue its code.
DEVICE_CODE_WAIT = 20.0
# A finished sign-in stays readable this long, so a slow poll still learns how it ended.
FINISHED_LOGIN_TTL = 600.0
MAX_FINISHED_LOGINS = 32
REVOKE_TIMEOUT = 60.0
ERROR_LIMIT = 400
MAX_MODELS = 200
SECRET_LIMIT = 64 * 1024

_NAMES = {
    "google": "Google",
    "claude": "Claude",
    "chatgpt": "ChatGPT",
    "antigravity": "Antigravity",
    "github_copilot": "GitHub Copilot",
}
_COPILOT_DESCRIPTION = "GitHub Copilot subscription"
# The command line reads the authorization code for these from its prompt
# (`_acquire_login_tokens`), so their flow cannot finish without a terminal.
_CODE_PASTE_PROVIDERS = frozenset({"claude"})
_VAULT_STORED = "vault_managed"


class TerminalOnlyError(web.HTTPException):
    """A refusal of what only a terminal can do, naming the command to run there."""

    status_code = 409

    def __init__(self, message: str, command: str) -> None:
        body = {"error": message, "terminal_only": True, "command": command}
        super().__init__(text=json.dumps(body, ensure_ascii=False), content_type="application/json")


# -- the service layer --------------------------------------------------------------


def _load_auth() -> Any:
    """The module behind ``koder auth``. Importing it loads LiteLLM: call off the loop."""
    from koder_agent.harness.auth import commands

    return commands


def _load_vault() -> tuple[Any, Any]:
    """The Vault and the module behind ``koder vault``."""
    from koder_agent.auth import vault
    from koder_agent.harness.auth import vault_commands

    return vault, vault_commands


def _sign_in_providers(commands: Any) -> list[str]:
    return [*commands.SUPPORTED_PROVIDERS, commands.GITHUB_COPILOT_PROVIDER_ID]


def _brief(text: object) -> str:
    """One bounded line of a provider's or the command line's message."""
    line = " ".join(str(text).split())
    return line if len(line) <= ERROR_LIMIT else line[: ERROR_LIMIT - 1] + "…"


def _timestamp(seconds: float | None) -> str | None:
    """Seconds since the epoch as an ISO 8601 UTC time."""
    if not seconds:
        return None
    try:
        return datetime.fromtimestamp(float(seconds), timezone.utc).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None


# -- providers ----------------------------------------------------------------------


def _credential_status(commands: Any, storage: Any, provider_id: str) -> dict[str, Any]:
    """One provider's entry of ``koder auth status --json``; it holds no secret."""
    route = commands._provider_route_status(storage, provider_id)
    if route is not None:
        return route
    if provider_id == commands.GITHUB_COPILOT_PROVIDER_ID:
        return commands._github_copilot_status_dict(storage)
    tokens = storage.load(provider_id)
    if tokens is None:
        return {"provider": provider_id, "status": "not_configured"}
    return commands._build_token_status_dict(provider_id, tokens)


def _stored_credential(commands: Any, status: dict[str, Any]) -> dict[str, Any]:
    """What a status entry says about the stored credential, in this API's fields."""
    if status.get("storage") == "vault":
        # The Vault is not opened to list accounts, so only its record's presence is known.
        return {
            "stored": status["status"] == _VAULT_STORED,
            "vault": True,
            "can_sign_out": True,
            "error": status.get("error"),
        }
    if status["provider"] == commands.GITHUB_COPILOT_PROVIDER_ID:
        stored = bool(status.get("has_access_token"))
        return {
            "stored": stored,
            "expires_at": _timestamp(status.get("expires_at")),
            # The GitHub token mints each short-lived API key.
            "renewable": stored,
            "error": status.get("error"),
        }
    if status["status"] == "not_configured":
        return {}
    return {
        "stored": True,
        "account": status.get("account"),
        "expires_at": _timestamp((status.get("expires_at") or 0) / 1000),
        "renewable": bool(status.get("has_refresh_token")),
        "models": list(status.get("models") or [])[:MAX_MODELS],
        "can_sign_out": True,
    }


def _entry(provider_id: str, name: str, flow: str, **known: Any) -> dict[str, Any]:
    """Every field of a provider entry, so a client never meets a missing one."""
    return {
        "id": provider_id,
        "name": name,
        "description": None,
        "flow": flow,
        "terminal_only": False,
        "command": None,
        "callback_local": False,
        "callback_url": None,
        "stored": False,
        "status": "not_configured",
        "account": None,
        "expires_at": None,
        "renewable": False,
        "vault": False,
        "models": [],
        "in_use": False,
        "can_sign_out": False,
        "key_env": None,
        "error": None,
        "login": None,
        **known,
    }


def _provider_entry(commands: Any, storage: Any, provider_id: str) -> dict[str, Any]:
    """A provider Koder signs in to, with the state of its stored credential."""
    copilot = provider_id == commands.GITHUB_COPILOT_PROVIDER_ID
    entry = _entry(
        provider_id,
        _NAMES.get(provider_id, provider_id),
        "device" if copilot else "browser",
        description=commands.PROVIDER_DESCRIPTIONS.get(provider_id)
        or (_COPILOT_DESCRIPTION if copilot else None),
        terminal_only=provider_id in _CODE_PASTE_PROVIDERS,
        command=f"koder auth login {provider_id}",
    )
    try:
        status = _credential_status(commands, storage, provider_id)
    except (OSError, ValueError, RuntimeError) as error:
        # A store that cannot be read is reported, never guessed at.
        entry.update(status="unavailable", error=_brief(error))
        return entry
    entry["status"] = status["status"]
    entry.update(_stored_credential(commands, status))
    if entry["vault"]:
        # Signing in to a Vault record unlocks the Vault, which may ask for a passphrase.
        entry["terminal_only"] = True
    elif entry["flow"] == "browser" and not entry["terminal_only"]:
        entry["callback_local"] = True
        entry["callback_url"] = commands.get_provider(provider_id).redirect_uri
    return entry


def _key_entry(provider_id: str) -> dict[str, Any]:
    """The configured model's provider when it takes an API key rather than a sign-in."""
    from koder_agent.utils import client

    resolved = client.resolve_auth_status()
    if resolved.credential_mode == "provider_managed":
        return _entry(provider_id, provider_id, "key", stored=True, status="provider_managed")
    return _entry(
        provider_id,
        provider_id,
        "key",
        stored=bool(resolved.configured),
        status="configured" if resolved.configured else "not_configured",
        key_env=client.get_provider_api_env_var(provider_id),
    )


def _configured_model(commands: Any) -> dict[str, Any]:
    """The provider and model new sessions use, or why they cannot be resolved."""
    from koder_agent.config import get_config
    from koder_agent.utils import client

    try:
        provider, name, _from_env = client._configured_model(get_config())
    except Exception as error:  # noqa: BLE001 - any invalid config.yaml is reported, not raised
        return {"provider": None, "name": None, "error": _brief(error)}
    return {"provider": commands._normalize_provider_id(provider), "name": name, "error": None}


def _describe_accounts(commands: Any) -> dict[str, Any]:
    storage = commands.get_token_storage()
    model = _configured_model(commands)
    entries = [
        _provider_entry(commands, storage, provider_id)
        for provider_id in _sign_in_providers(commands)
    ]
    used = next((entry for entry in entries if entry["id"] == model["provider"]), None)
    if used is not None:
        used["in_use"] = True
    elif model["provider"]:
        entries.append({**_key_entry(model["provider"]), "in_use": True})
    return {"providers": entries, "model": model}


async def _provider(request: web.Request) -> tuple[Any, str]:
    """The auth module and the sign-in provider a request names, aliases resolved."""
    commands = await blocking(_load_auth)
    provider_id = commands._normalize_provider_id(request.match_info["provider"])
    if provider_id in _sign_in_providers(commands):
        return commands, provider_id
    from koder_agent.utils.client import PROVIDER_ENV_VARS, get_provider_api_env_var

    if provider_id in PROVIDER_ENV_VARS:
        raise ApiError(
            400,
            f"`{provider_id}` takes an API key, not a sign-in. Set it under Models, or as "
            f"${get_provider_api_env_var(provider_id)} in the gateway's environment.",
        )
    supported = ", ".join(_sign_in_providers(commands))
    raise ApiError(404, f"Koder cannot sign in to `{provider_id}`. Providers: {supported}.")


# -- sign-in ------------------------------------------------------------------------


class _ExpiredError(Exception):
    """The provider stopped waiting for the person."""


@dataclass
class Login:
    """One sign-in this gateway started, and how it ended."""

    id: str
    provider: str
    flow: str
    deadline: float
    state: str = "pending"
    error: str | None = None
    authorize_url: str | None = None
    callback_url: str | None = None
    user_code: str | None = None
    verification_url: str | None = None
    finished: float | None = None
    task: asyncio.Task | None = field(default=None, repr=False)
    verifier: str | None = field(default=None, repr=False)

    def payload(self) -> dict[str, Any]:
        """The sign-in for a client; what completes it is shown only while it is pending."""
        pending = self.state == "pending"
        if pending and self.flow == "code" and time.monotonic() > self.deadline:
            self.state = "expired"
            self.error = "The sign-in was not finished in time."
            self.verifier = None
            self.finished = time.monotonic()
            pending = False
        data: dict[str, Any] = {
            "login_id": self.id,
            "provider": self.provider,
            "flow": self.flow,
            "state": self.state,
            "error": self.error,
            "expires_in": max(0, round(self.deadline - time.monotonic())) if pending else 0,
        }
        if self.flow == "browser":
            data.update(
                authorize_url=self.authorize_url if pending else None,
                callback_local=True,
                callback_url=self.callback_url,
            )
        elif self.flow == "code":
            data.update(
                authorize_url=self.authorize_url if pending else None,
                manual_code=True,
            )
        else:
            data.update(
                user_code=self.user_code if pending else None,
                verification_url=self.verification_url,
            )
        return data

    async def run(self, work: Callable[[], Awaitable[None]]) -> None:
        """Wait for the flow and record its end. A cancelled sign-in is dropped by its canceller."""
        try:
            await work()
            self.state = "done"
        except _ExpiredError as error:
            self.state, self.error = "expired", str(error)
        except TimeoutError:
            self.state, self.error = "expired", "The sign-in was not finished in time."
        except Exception as error:  # noqa: BLE001 - every provider failure ends the sign-in
            logger.debug("Sign-in to %s failed (%s)", self.provider, type(error).__name__)
            self.state, self.error = "failed", _brief(error) or type(error).__name__
        finally:
            self.finished = time.monotonic()


class Logins:
    """The sign-ins of one gateway: at most one pending per provider."""

    def __init__(self) -> None:
        self._items: dict[str, Login] = {}
        self._starting: dict[str, asyncio.Lock] = {}

    def starting(self, provider: str) -> asyncio.Lock:
        """Held while a provider's sign-in starts, so its callback port is taken once."""
        return self._starting.setdefault(provider, asyncio.Lock())

    def _prune(self) -> None:
        now = time.monotonic()
        finished = sorted(
            (item for item in self._items.values() if item.finished is not None),
            key=lambda item: item.finished or 0.0,
        )
        stale = [item for item in finished if now - (item.finished or now) > FINISHED_LOGIN_TTL]
        surplus = finished[: max(0, len(finished) - MAX_FINISHED_LOGINS)]
        for item in (*stale, *surplus):
            self._items.pop(item.id, None)

    def get(self, login_id: str) -> Login | None:
        self._prune()
        return self._items.get(login_id)

    def pending(self, provider: str) -> Login | None:
        for item in self._items.values():
            if item.provider == provider and item.state == "pending":
                return item
        return None

    def begin(self, login: Login, work: Callable[[], Awaitable[None]]) -> Login:
        self._prune()
        self._items[login.id] = login
        login.task = asyncio.create_task(login.run(work), name=f"koder-web-login-{login.provider}")
        return login

    async def cancel(self, login: Login) -> None:
        """Forget a sign-in after its listener or polling has stopped."""
        self._items.pop(login.id, None)
        task = login.task
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def aclose(self, _app: web.Application | None = None) -> None:
        for login in list(self._items.values()):
            await self.cancel(login)


LOGINS: web.AppKey[Logins] = web.AppKey("account_logins", Logins)
REVOKING: web.AppKey[asyncio.Lock] = web.AppKey("account_revoking", asyncio.Lock)
VAULT_IDLE_TTL = 15 * 60.0


class VaultSession:
    """In-memory, idle-expiring passphrase holder for Web-unlocked passphrase Vaults.

    Never written to disk, never logged, and wiped on lock or gateway shutdown.
    """

    def __init__(self) -> None:
        self._path: str | None = None
        self._material: bytearray | None = None
        self._expires_at: float = 0.0

    def set(self, path: str, passphrase: bytes) -> None:
        self.clear()
        self._path = path
        self._material = bytearray(passphrase)
        self._expires_at = time.monotonic() + VAULT_IDLE_TTL

    def get(self, path: str) -> bytes | None:
        if self._material is None or self._path != path:
            return None
        if time.monotonic() > self._expires_at:
            self.clear()
            return None
        self._expires_at = time.monotonic() + VAULT_IDLE_TTL
        return bytes(self._material)

    def clear(self) -> None:
        if self._material is not None:
            for i in range(len(self._material)):
                self._material[i] = 0
        self._material = None
        self._path = None
        self._expires_at = 0.0

    async def aclose(self, _app: web.Application | None = None) -> None:
        self.clear()


VAULT_SESSION: web.AppKey[VaultSession] = web.AppKey("vault_session", VaultSession)


def _new_login(provider_id: str, flow: str) -> Login:
    return Login(
        id=secrets.token_urlsafe(12),
        provider=provider_id,
        flow=flow,
        deadline=time.monotonic() + LOGIN_TIMEOUT,
    )


async def _finish_browser(provider: Any, server: Any, verifier: str, storage: Any) -> None:
    """Wait for the redirect, exchange its code and save the tokens, as the CLI does."""
    from koder_agent.utils.async_tasks import run_sync_owned

    try:
        result = await server.wait_for_callback(timeout=LOGIN_TIMEOUT)
    finally:
        await server.stop()
    if not result.success:
        if result.error == "timeout":
            raise _ExpiredError("The sign-in page was not completed in time.")
        raise RuntimeError(f"{result.error}: {result.error_description or 'sign-in refused'}")
    exchanged = await provider.exchange_code(result.code, verifier)
    if not exchanged.success:
        raise RuntimeError(f"Token exchange failed: {exchanged.error}")
    tokens = exchanged.tokens
    models, _source = await provider.list_models(tokens.access_token)
    tokens.models = models
    tokens.models_fetched_at = int(time.time() * 1000)
    await run_sync_owned(storage.save, tokens)


async def _start_browser(logins: Logins, commands: Any, provider_id: str) -> Login:
    """Listen on the provider's loopback callback and hand back the page to open."""
    from koder_agent.auth.callback_server import OAuthCallbackServer

    storage = await blocking(commands.get_token_storage)
    provider = commands.get_provider(provider_id)
    authorize_url, verifier = provider.get_authorization_url()
    states = parse_qs(urlparse(authorize_url).query).get("state", [])
    if len(states) != 1 or not states[0]:
        raise ApiError(502, "The provider's authorization URL carries no OAuth state.")
    server = OAuthCallbackServer(
        provider.callback_port, provider.callback_path, expected_state=states[0]
    )
    try:
        await server.start()
    except OSError as error:
        raise ApiError(
            409,
            f"Cannot listen on localhost:{provider.callback_port} for the sign-in redirect "
            f"({error.strerror or error}). Another sign-in or program is using that port.",
        ) from error
    login = _new_login(provider_id, "browser")
    login.authorize_url = authorize_url
    login.callback_url = provider.redirect_uri
    return logins.begin(login, lambda: _finish_browser(provider, server, verifier, storage))


async def _start_device(logins: Logins, provider_id: str) -> Login:
    """Start GitHub's device flow and return once its code is known."""
    from koder_agent.auth.github_copilot import login as device_login

    login = _new_login(provider_id, "device")
    shown = asyncio.Event()

    def show(verification_url: str, user_code: str) -> None:
        login.verification_url, login.user_code = verification_url, user_code
        shown.set()

    logins.begin(login, lambda: device_login(LOGIN_TIMEOUT, on_device_code=show))
    waiter = asyncio.ensure_future(shown.wait())
    try:
        await asyncio.wait(
            {waiter, login.task}, timeout=DEVICE_CODE_WAIT, return_when=asyncio.FIRST_COMPLETED
        )
    except asyncio.CancelledError:
        # The request went away before the code could be shown to anyone.
        await logins.cancel(login)
        raise
    finally:
        waiter.cancel()
    if not shown.is_set():
        await logins.cancel(login)
        raise ApiError(502, login.error or "The provider did not issue a device code in time.")
    return login


def _refuse_terminal_only(entry: dict[str, Any]) -> None:
    reason = (
        "its credential is kept in the Vault, which this page cannot unlock"
        if entry["vault"]
        else "it asks for a code in the terminal"
    )
    raise TerminalOnlyError(
        f"Signing in to {entry['name']} needs a terminal: {reason}. "
        f"Run `{entry['command']}` on the machine running Koder.",
        entry["command"],
    )


async def list_accounts(request: web.Request) -> web.Response:
    commands = await blocking(_load_auth)
    payload = await blocking(_describe_accounts, commands)
    logins = request.app[LOGINS]
    for entry in payload["providers"]:
        pending = logins.pending(entry["id"])
        entry["login"] = pending.payload() if pending else None
    return json_response(payload)


async def start_login(request: web.Request) -> web.Response:
    commands, provider_id = await _provider(request)
    logins = request.app[LOGINS]
    async with logins.starting(provider_id):
        pending = logins.pending(provider_id)
        if pending is not None:
            return json_response(pending.payload())
        storage = await blocking(commands.get_token_storage)
        entry = await blocking(_provider_entry, commands, storage, provider_id)
        if entry["terminal_only"]:
            _refuse_terminal_only(entry)
        if entry["flow"] == "device":
            login = await _start_device(logins, provider_id)
        else:
            login = await _start_browser(logins, commands, provider_id)
        return json_response(login.payload())


def _login(request: web.Request) -> Login:
    login = request.app[LOGINS].get(request.match_info["login_id"])
    if login is None:
        raise ApiError(404, "No such sign-in. It was cancelled, or it finished some time ago.")
    return login


async def get_login(request: web.Request) -> web.Response:
    return json_response(_login(request).payload())


async def cancel_login(request: web.Request) -> web.Response:
    login = _login(request)
    login.verifier = None
    await request.app[LOGINS].cancel(login)
    return json_response({"cancelled": True, "login_id": login.id})


def _extract_pasted_code(raw: str) -> str:
    text = raw.strip()
    if text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        codes = parse_qs(parsed.query).get("code", [])
        if codes and codes[0].strip():
            states = parse_qs(parsed.query).get("state", [])
            return (
                f"{codes[0].strip()}#{states[0].strip()}"
                if states and states[0].strip()
                else codes[0].strip()
            )
    return text


async def start_code_login(request: web.Request) -> web.Response:
    """Start a manual authorization-code PKCE sign-in (e.g. Claude) in the browser."""
    commands, provider_id = await _provider(request)
    logins = request.app[LOGINS]
    async with logins.starting(provider_id):
        pending = logins.pending(provider_id)
        if pending is not None and pending.flow == "code":
            return json_response(pending.payload())
        storage = await blocking(commands.get_token_storage)
        entry = await blocking(_provider_entry, commands, storage, provider_id)
        if entry["vault"]:
            _refuse_terminal_only(entry)
        if entry["flow"] != "browser":
            raise ApiError(409, f"{entry['name']} does not use an authorization code flow.")
        provider = commands.get_provider(provider_id)
        authorize_url, verifier = provider.get_authorization_url()
        login = _new_login(provider_id, "code")
        login.authorize_url = authorize_url
        login.verifier = verifier
        logins._prune()
        logins._items[login.id] = login
        return json_response(login.payload())


async def complete_code_login(request: web.Request) -> web.Response:
    """Exchange a manually pasted authorization code for tokens and save them."""
    from koder_agent.utils.async_tasks import run_sync_owned

    login = _login(request)
    if login.flow != "code":
        raise ApiError(400, "This sign-in does not accept a pasted authorization code.")
    body = await read_json(request)
    code = _extract_pasted_code(text_field(body, "code", limit=4096))
    if not code:
        raise ApiError(400, "Paste the authorization code from the sign-in page.")
    if login.state != "pending" or not login.verifier or time.monotonic() > login.deadline:
        login.state = "expired"
        login.verifier = None
        login.finished = time.monotonic()
        raise ApiError(409, "This sign-in has expired. Start sign-in again.")

    commands = await blocking(_load_auth)
    storage = await blocking(commands.get_token_storage)
    provider = commands.get_provider(login.provider)
    verifier = login.verifier
    try:
        exchanged = await provider.exchange_code(code, verifier)
        if not exchanged.success:
            raise RuntimeError(f"Token exchange failed: {exchanged.error}")
        tokens = exchanged.tokens
        models, _source = await provider.list_models(tokens.access_token)
        tokens.models = models
        tokens.models_fetched_at = int(time.time() * 1000)
        await run_sync_owned(storage.save, tokens)
    except Exception as error:  # noqa: BLE001
        login.error = _brief(error) or type(error).__name__
        raise ApiError(409, login.error) from error
    login.state = "done"
    login.error = None
    login.verifier = None
    login.finished = time.monotonic()
    return json_response(login.payload())


# -- sign-out -----------------------------------------------------------------------


async def _revoke(commands: Any, storage: Any, provider_id: str) -> tuple[bool, str]:
    """Run ``koder auth revoke``; return its result and what it printed."""
    from rich.text import Text

    with commands.console.capture() as printed:
        revoked = await asyncio.wait_for(
            commands.handle_revoke(provider_id, source=storage), REVOKE_TIMEOUT
        )
    return revoked, _brief(Text.from_ansi(printed.get()).plain)


async def sign_out(request: web.Request) -> web.Response:
    commands, provider_id = await _provider(request)
    storage = await blocking(commands.get_token_storage)
    entry = await blocking(_provider_entry, commands, storage, provider_id)
    if entry["error"] and not entry["vault"]:
        raise ApiError(409, entry["error"])
    if not entry["stored"] and not entry["vault"]:
        raise ApiError(404, f"Not signed in to {entry['name']}.")
    if not entry["can_sign_out"]:
        raise ApiError(
            409,
            f"{entry['name']} keeps its tokens in LiteLLM's cache, which Koder does not remove. "
            f"Run `{entry['command']}` to replace the login.",
        )
    # The command prints to one shared console: one revocation at a time keeps
    # each request's message its own.
    async with request.app[REVOKING]:
        try:
            revoked, message = await _revoke(commands, storage, provider_id)
        except TimeoutError:
            raise ApiError(
                504, "Signing out took too long. The credential may still be stored."
            ) from None
    if not revoked:
        hint = f" Run `koder auth revoke {provider_id}` in a terminal." if entry["vault"] else ""
        raise ApiError(409, (message or f"Could not sign out of {entry['name']}.") + hint)
    pending = request.app[LOGINS].pending(provider_id)
    if pending is not None:
        await request.app[LOGINS].cancel(pending)
    return json_response({"provider": provider_id, "stored": False})


# -- vault --------------------------------------------------------------------------


def _vault_command(action: str, *, passphrase: bool, name: str | None = None) -> str:
    parts = ["koder", "vault", action]
    if name:
        parts.append(f"vault://{name}")
    if passphrase:
        parts.append("--passphrase")
    return " ".join(parts)


def _inspect_vault(vault: Any) -> dict[str, Any]:
    """What can be told about the Vault file without unlocking it."""
    store = vault.SecretStore()
    status: dict[str, Any] = {
        "path": str(store.path),
        "configured": False,
        "backend": None,
        "state": "missing",
        "entries": [],
        "terminal_only": True,
        "command": _vault_command("init", passphrase=False),
        "error": None,
    }
    try:
        envelope = store._read_envelope()
    except (vault.VaultError, OSError) as error:
        status.update(
            configured=True,
            state="locked",
            entries=None,
            command=_vault_command("list", passphrase=False),
            error=_brief(error),
        )
        return status
    if envelope is None:
        return status
    passphrase = envelope["header"]["kdf"]["name"] != "keychain"
    status.update(
        configured=True,
        backend="passphrase" if passphrase else "keychain",
        state="locked",
        entries=None,
        # A passphrase is typed into a terminal prompt; the Keychain needs no input.
        terminal_only=passphrase,
        command=_vault_command("list", passphrase=passphrase),
    )
    return status


@asynccontextmanager
async def _unlocked(
    vault: Any, vault_commands: Any, passphrase: bytes | None = None
) -> AsyncIterator[Any]:
    """The Vault opened with Keychain or a Web-unlocked passphrase, then locked again."""
    store = vault.SecretStore()
    try:
        if passphrase is not None:
            await store.unlock(vault.UnlockSource.passphrase(passphrase))
        else:
            await vault_commands.unlock_vault(store)
        yield store
    finally:
        await store.lock()


async def _vault_status(session: VaultSession | None = None) -> dict[str, Any]:
    vault, vault_commands = await blocking(_load_vault)
    status = await blocking(_inspect_vault, vault)
    if not status["configured"] or status["error"]:
        return status
    passphrase = (
        session.get(status["path"]) if (session is not None and status["terminal_only"]) else None
    )
    if status["terminal_only"] and passphrase is None:
        return status
    try:
        async with _unlocked(vault, vault_commands, passphrase=passphrase) as store:
            listed = await store.list()
    except (vault.VaultError, OSError) as error:
        if passphrase is not None and session is not None:
            session.clear()
        status.update(terminal_only=True, error=_brief(error))
        return status
    status.update(
        state="unlocked",
        terminal_only=False,
        entries=[
            {"name": item.ref.id, "uri": item.ref.uri, "revision": item.revision} for item in listed
        ],
    )
    if passphrase is not None:
        status["web_unlocked"] = True
    return status


def _secret_ref(vault: Any, name: str) -> Any:
    """A credential name (``github/work`` or ``vault://github/work``) as a reference."""
    identity = name.strip().removeprefix("vault://")
    try:
        return vault.SecretRef(identity)
    except ValueError:
        raise ApiError(
            400,
            "A credential name is made of letters, digits, `.`, `_` and `-`, "
            "in segments separated by `/` (for example `github/work`).",
        ) from None


def _revision(value: Any, name: str) -> int | None:
    """An optional revision from a body or a query; revisions start at 1."""
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ApiError(400, f"`{name}` must be a positive whole number.")
    return value


async def _writable_vault(
    action: str, name: str, session: VaultSession | None = None
) -> tuple[Any, Any, bytes | None]:
    """The Vault modules and optional Web passphrase, once writable is verified."""
    vault, vault_commands = await blocking(_load_vault)
    status = await blocking(_inspect_vault, vault)
    if not status["configured"]:
        raise TerminalOnlyError(
            "The Vault is not set up. Run `koder vault init` on the machine running Koder first.",
            status["command"],
        )
    if status["error"]:
        raise ApiError(409, status["error"])
    if status["terminal_only"]:
        passphrase = session.get(status["path"]) if session is not None else None
        if passphrase is not None:
            return vault, vault_commands, passphrase
        command = _vault_command(action, passphrase=True, name=name)
        raise TerminalOnlyError(
            "This Vault is unlocked with a passphrase, which needs a terminal. "
            f"Run `{command}` on the machine running Koder.",
            command,
        )
    return vault, vault_commands, None


async def get_vault(request: web.Request) -> web.Response:
    return json_response(await _vault_status(request.app[VAULT_SESSION]))


async def unlock_vault_web(request: web.Request) -> web.Response:
    """Unlock a passphrase-protected Vault in memory for this gateway session."""
    body = await read_json(request)
    raw = text_field(body, "passphrase", limit=4096)
    if not raw:
        raise ApiError(400, "Enter the Vault passphrase.")
    vault, _vault_commands = await blocking(_load_vault)
    status = await blocking(_inspect_vault, vault)
    if not status["configured"]:
        raise ApiError(409, "The Vault is not set up yet.")
    if status["backend"] != "passphrase":
        raise ApiError(400, "This Vault uses the system keychain and does not take a passphrase.")
    secret_bytes = raw.encode("utf-8")
    store = vault.SecretStore()
    try:
        await store.unlock(vault.UnlockSource.passphrase(secret_bytes))
        listed = await store.list()
    except (vault.VaultError, OSError):
        raise ApiError(401, "Incorrect Vault passphrase.") from None
    finally:
        await store.lock()
    request.app[VAULT_SESSION].set(status["path"], secret_bytes)
    status.update(
        state="unlocked",
        terminal_only=False,
        web_unlocked=True,
        entries=[
            {"name": item.ref.id, "uri": item.ref.uri, "revision": item.revision} for item in listed
        ],
    )
    return json_response(status)


async def lock_vault_web(request: web.Request) -> web.Response:
    """Immediately lock and wipe any Web-unlocked Vault passphrase from memory."""
    request.app[VAULT_SESSION].clear()
    return json_response(await _vault_status(request.app[VAULT_SESSION]))


async def put_vault_entry(request: web.Request) -> web.Response:
    body = await read_json(request)
    vault, _commands = await blocking(_load_vault)
    ref = _secret_ref(vault, text_field(body, "name", limit=300))
    value = text_field(body, "value", limit=SECRET_LIMIT)
    expected = _revision(body.get("expected_revision"), "expected_revision")
    try:
        record = vault.CredentialRecord(ref, value)
    except ValueError:
        raise ApiError(400, "The value is too large for the Vault (64 KiB at most).") from None
    vault_mod, vault_cmds, passphrase = await _writable_vault(
        "import", ref.id, request.app[VAULT_SESSION]
    )
    try:
        async with _unlocked(vault_mod, vault_cmds, passphrase=passphrase) as store:
            stored = await store.put_record(record, expected)
    except vault.VaultRevisionError:
        reason = (
            f"A credential named `{ref.id}` already exists. Replace it from its row."
            if expected is None
            else f"`{ref.id}` changed since it was listed. Reload and try again."
        )
        raise ApiError(409, reason) from None
    except (vault.VaultError, OSError) as error:
        raise ApiError(409, _brief(error)) from None
    return json_response({"name": ref.id, "uri": ref.uri, "revision": stored.revision})


async def delete_vault_entry(request: web.Request) -> web.Response:
    vault, _commands = await blocking(_load_vault)
    ref = _secret_ref(vault, unquote(request.match_info["name"]))
    expected = _revision(request.query.get("revision"), "revision")
    vault_mod, vault_cmds, passphrase = await _writable_vault(
        "remove", ref.id, request.app[VAULT_SESSION]
    )
    try:
        async with _unlocked(vault_mod, vault_cmds, passphrase=passphrase) as store:
            current = {item.ref: item.revision for item in await store.list()}
            if ref not in current:
                raise ApiError(404, f"The Vault holds no credential named `{ref.id}`.")
            await store.remove(ref, expected_revision=expected or current[ref])
    except vault.VaultRevisionError:
        raise ApiError(
            409, f"`{ref.id}` changed since it was listed. Reload and try again."
        ) from None
    except (vault.VaultError, OSError) as error:
        raise ApiError(409, _brief(error)) from None
    return json_response({"removed": ref.id})


# -- wiring -------------------------------------------------------------------------


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/accounts", list_accounts)
    routes.add_get("/api/accounts/vault", get_vault)
    routes.add_post("/api/accounts/vault", put_vault_entry)
    routes.add_post("/api/accounts/vault/unlock", unlock_vault_web)
    routes.add_post("/api/accounts/vault/lock", lock_vault_web)
    routes.add_delete("/api/accounts/vault/{name:.+}", delete_vault_entry)
    routes.add_get("/api/accounts/login/{login_id}", get_login)
    routes.add_post("/api/accounts/login/{login_id}/code", complete_code_login)
    routes.add_delete("/api/accounts/login/{login_id}", cancel_login)
    routes.add_post("/api/accounts/{provider}/login", start_login)
    routes.add_post("/api/accounts/{provider}/code-login", start_code_login)
    routes.add_delete("/api/accounts/{provider}", sign_out)


def setup(app: web.Application) -> None:
    logins = Logins()
    vault_session = VaultSession()
    app[LOGINS] = logins
    app[REVOKING] = asyncio.Lock()
    app[VAULT_SESSION] = vault_session
    app.on_cleanup.append(logins.aclose)
    app.on_cleanup.append(vault_session.aclose)
