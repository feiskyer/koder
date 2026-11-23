"""Native Copilot leases follow real workers, SDK fallback and process ownership."""

from __future__ import annotations

import asyncio
import gc
import importlib
import inspect
import json
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from koder_agent.auth import client_integration, token_storage
from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault, _lease
from koder_agent.auth.token_storage import OAuthVaultRequiredError, TokenStorage
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.litellm_cost_map import get_litellm
from tests.auth.test_oauth_vault import Keychain

MODEL = "github_copilot/gpt-4.1"
PROVIDER = "github_copilot"


@pytest.fixture
def native_environment(tmp_path, monkeypatch):
    sdk = get_litellm()
    secure = Keychain()
    monkeypatch.setattr(token_storage, "SecureStorage", lambda: secure)
    source = TokenStorage(tmp_path / "tokens")
    source._use_keychain = False
    monkeypatch.setattr(token_storage, "get_token_storage", lambda: source)
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    cache = tmp_path / "native-cache"
    cache.mkdir()
    (cache / "access-token").write_text("synthetic-github-native-token")
    info = {
        "token": "synthetic-copilot-native-token",
        "expires_at": int(time.time()) + 3600,
        "endpoints": {"api": "https://model.invalid/v1"},
    }
    (cache / "api-key.json").write_text(json.dumps(info))
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", "api-key.json")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "https://issuer.invalid/copilot-token")
    monkeypatch.setattr(sdk, "callbacks", [])
    monkeypatch.setattr(sdk, "success_callback", [])
    monkeypatch.setattr(sdk, "failure_callback", [])
    monkeypatch.setattr(sdk, "input_callback", [])
    monkeypatch.setattr(sdk, "model_fallbacks", None)
    return SimpleNamespace(sdk=sdk, source=source, secure=secure, cache=cache, info=info)


def run_owned(coroutine):
    from koder_agent.auth.copilot_native import install_native_executor

    with asyncio.Runner() as runner:
        install_native_executor(runner.get_loop())
        return runner.run(coroutine)


async def assert_busy(source):
    from koder_agent.auth.copilot_native import wait_native_idle

    # Taking this short lock also proves the native request did not keep the
    # admission lock across its network/model work.
    async with _lease(source.refresh_lock(PROVIDER), 1):
        with pytest.raises(OAuthMigrationError):
            await wait_native_idle(source, timeout=0.05)


async def wait_for_thread(event, task):
    async with asyncio.timeout(5):
        while not event.is_set():
            if task.done():
                await task
                raise AssertionError("native call ended before its worker entered")
            await asyncio.sleep(0.01)


def test_cancelled_actual_sdk_refresh_keeps_lease_until_worker_and_abandoned_coroutine_end(
    native_environment, monkeypatch, tmp_path
):
    from koder_agent.auth.copilot_native import native_call, wait_native_idle

    state = native_environment
    authenticator = importlib.import_module("litellm.llms.github_copilot.authenticator")
    uses_legacy_api_key_file = hasattr(authenticator, "DEFAULT_GITHUB_API_KEY_URL")
    if uses_legacy_api_key_file:
        (state.cache / "api-key.json").write_text(json.dumps({**state.info, "expires_at": 1}))
        expected_auth_url = "https://issuer.invalid/copilot-token"
    else:
        cache_obj = getattr(authenticator, "_COPILOT_API_BASE_CACHE", None)
        if cache_obj is not None and hasattr(cache_obj, "cache_dict"):
            monkeypatch.setattr(cache_obj, "cache_dict", {})
        expected_auth_url = authenticator.DEFAULT_GITHUB_COPILOT_USER_URL
    started, release = threading.Event(), threading.Event()
    auth_requests, model_requests, returned_coroutines = [], [], []

    class TokenClient:
        def get(self, url, *, headers):
            assert url == expected_auth_url
            auth_requests.append(url)
            started.set()
            assert release.wait(5), "test did not release its owned token worker"
            return httpx.Response(200, json=state.info, request=httpx.Request("GET", url))

    monkeypatch.setattr(authenticator, "get_httpx_client", lambda: TokenClient())
    main = importlib.import_module("litellm.main")
    original = main.openai_chat_completions.acompletion

    def capture_coroutine(*args, **kwargs):
        result = original(*args, **kwargs)
        assert inspect.iscoroutine(result)
        returned_coroutines.append(result)
        return result

    monkeypatch.setattr(main.openai_chat_completions, "acompletion", capture_coroutine)

    async def no_model_send(_client, request, **kwargs):
        model_requests.append(request.method)
        raise AssertionError("cancelled preparation sent a model request")

    monkeypatch.setattr(httpx.AsyncClient, "send", no_model_send)

    async def scenario():
        task = asyncio.create_task(
            native_call(
                MODEL,
                lambda: state.sdk.acompletion(
                    model="gpt-4.1",
                    custom_llm_provider=PROVIDER,
                    messages=[{"role": "user", "content": "synthetic prompt"}],
                    num_retries=0,
                ),
                request_kwargs={"custom_llm_provider": PROVIDER},
            )
        )
        try:
            await wait_for_thread(started, task)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            await assert_busy(state.source)
            if uses_legacy_api_key_file:
                assert json.loads((state.cache / "api-key.json").read_text())["expires_at"] == 1
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        async with _lease(state.source.refresh_lock(PROVIDER), 1):
            await wait_native_idle(state.source, timeout=5)
        assert len(auth_requests) == 1 and model_requests == []
        assert returned_coroutines and all(
            inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED for coro in returned_coroutines
        )
        assert json.loads((state.cache / "api-key.json").read_text()) == state.info
        vault = SecretStore(tmp_path / "vault.enc", secure_storage=state.secure)
        await vault.unlock(UnlockSource.passphrase(b"synthetic native migration passphrase"))
        try:
            receipt = await ProviderOAuthVault(state.source, vault).migrate(PROVIDER)
            assert receipt.cleanup_complete
            assert not (state.cache / "api-key.json").exists()
        finally:
            await vault.lock()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        run_owned(scenario())
        gc.collect()
    assert not [warning for warning in caught if "was never awaited" in str(warning.message)]


def test_two_native_calls_stay_parallel_while_migration_blocks_new_admission(native_environment):
    from koder_agent.auth.copilot_native import native_call, wait_native_idle

    source = native_environment.source

    async def scenario():
        entered = [asyncio.Event(), asyncio.Event(), asyncio.Event()]
        release, gate_held = asyncio.Event(), asyncio.Event()

        async def operation(index):
            entered[index].set()
            await release.wait()
            return index

        first = [asyncio.create_task(native_call(MODEL, lambda i=i: operation(i))) for i in (0, 1)]
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered[:2])), 2)

        async def migrate():
            async with _lease(source.refresh_lock(PROVIDER), 1):
                gate_held.set()
                await wait_native_idle(source, timeout=3)
                source.vault_route_path(PROVIDER).write_text('{"phase":"pending"}')

        migration = asyncio.create_task(migrate())
        await asyncio.wait_for(gate_held.wait(), 1)
        third = asyncio.create_task(native_call(MODEL, lambda: operation(2)))
        try:
            done, _ = await asyncio.wait((third,), timeout=0.05)
            assert not done and not entered[2].is_set()
            release.set()
            assert await asyncio.gather(*first) == [0, 1]
            await asyncio.wait_for(migration, 2)
            with pytest.raises(OAuthVaultRequiredError):
                await third
            assert not entered[2].is_set()
        finally:
            release.set()
            for task in (*first, migration, third):
                if not task.done():
                    task.cancel()
            await asyncio.gather(*first, migration, third, return_exceptions=True)

    run_owned(scenario())


def test_actual_sdk_fallback_and_stream_keep_the_native_lease(native_environment):
    from openai import AsyncOpenAI

    from koder_agent.auth.copilot_native import native_call, wait_native_idle

    state = native_environment

    async def scenario():
        attempted = []
        closed = asyncio.Event()
        close_started, close_release = asyncio.Event(), asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                event = {
                    "id": "chat_native",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-4.1-mini",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "fallback reply"},
                            "finish_reason": None,
                        }
                    ],
                }
                yield ("data: " + json.dumps(event) + "\n\n").encode()
                await asyncio.Event().wait()

            async def aclose(self):
                close_started.set()
                await close_release.wait()
                closed.set()

        async def respond(request):
            model = json.loads(request.content)["model"]
            attempted.append(model)
            if model == "gpt-4.1":
                return httpx.Response(503, json={"error": {"message": "synthetic unavailable"}})
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Stream()
            )

        client = AsyncOpenAI(
            api_key="synthetic-client-key",
            base_url="https://model.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        stream = None
        try:
            stream = await native_call(
                MODEL,
                lambda: state.sdk.acompletion(
                    model="gpt-4.1",
                    custom_llm_provider=PROVIDER,
                    messages=[{"role": "user", "content": "synthetic prompt"}],
                    fallbacks=["gpt-4.1-mini"],
                    stream=True,
                    num_retries=0,
                    client=client,
                ),
            )
            assert attempted == ["gpt-4.1", "gpt-4.1-mini"]
            await assert_busy(state.source)
            chunk = await anext(stream)
            assert chunk.choices[0].delta.content == "fallback reply"
            closing = asyncio.create_task(stream.aclose())
            await asyncio.wait_for(close_started.wait(), 1)
            closing.cancel()
            await assert_busy(state.source)
            close_release.set()
            with pytest.raises(asyncio.CancelledError):
                await closing
        finally:
            close_release.set()
            if stream is not None:
                await stream.aclose()
            await client.close()
        assert closed.is_set()
        async with _lease(state.source.refresh_lock(PROVIDER), 1):
            await wait_native_idle(state.source, timeout=1)

    run_owned(scenario())


def test_partial_executor_submission_retains_unconfirmed_cache_responsibility(
    native_environment, monkeypatch
):
    from koder_agent.auth import copilot_native

    started, release = threading.Event(), threading.Event()
    submitted = []
    existing = set(copilot_native._unconfirmed)
    original_submit = ThreadPoolExecutor.submit

    def partial_submit(executor, function, *args, **kwargs):
        future = original_submit(executor, function, *args, **kwargs)
        if copilot_native._native_use.get() is not None:
            submitted.append(future)
            raise RuntimeError("synthetic failure after queueing native work")
        return future

    def work():
        started.set()
        assert release.wait(5)
        return 42

    async def scenario():
        async def operation():
            return await asyncio.get_running_loop().run_in_executor(None, work)

        try:
            with pytest.raises(RuntimeError, match="after queueing"):
                await copilot_native.native_call(MODEL, operation)
            assert submitted and started.wait(1)
            await assert_busy(native_environment.source)
            release.set()
            assert submitted[0].result(timeout=2) == 42
            await assert_busy(native_environment.source)
        finally:
            release.set()
            for future in submitted:
                future.result(timeout=2)
            # This test has the original Future that production never received.
            for owner in set(copilot_native._unconfirmed) - existing:
                copilot_native._release_lease(owner.path, owner.lease)
                copilot_native._unconfirmed.discard(owner)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", partial_submit)
    run_owned(scenario())


def test_concurrent_stream_close_keeps_pending_read_and_later_worker_owned(native_environment):
    from koder_agent.auth.copilot_native import native_call, wait_native_idle

    worker_entered, worker_release = threading.Event(), threading.Event()

    async def scenario():
        reading, continue_read = asyncio.Event(), asyncio.Event()

        def work():
            worker_entered.set()
            assert worker_release.wait(5)

        class Stream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                reading.set()
                await continue_read.wait()
                await asyncio.get_running_loop().run_in_executor(None, work)
                return "late chunk"

            async def aclose(self):
                pass

        async def operation():
            return Stream()

        stream = await native_call(MODEL, operation)
        read = asyncio.create_task(anext(stream))
        try:
            await reading.wait()
            await stream.aclose()
            await assert_busy(native_environment.source)
            continue_read.set()
            await wait_for_thread(worker_entered, read)
            await assert_busy(native_environment.source)
            worker_release.set()
            with pytest.raises(StopAsyncIteration):
                await read
            async with _lease(native_environment.source.refresh_lock(PROVIDER), 1):
                await wait_native_idle(native_environment.source, timeout=1)
        finally:
            continue_read.set()
            worker_release.set()
            await asyncio.gather(read, return_exceptions=True)
            await stream.aclose()

    run_owned(scenario())


def test_other_provider_fallback_to_copilot_is_inside_native_lease(native_environment):
    from openai import AsyncOpenAI

    from koder_agent.auth.copilot_native import native_call, wait_native_idle

    async def scenario():
        models = []

        async def respond(request):
            model = json.loads(request.content)["model"]
            models.append(model)
            if model == "gpt-4.1":
                return httpx.Response(503, json={"error": {"message": "synthetic unavailable"}})
            await assert_busy(native_environment.source)
            return httpx.Response(
                200,
                json={
                    "id": "mixed",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "copilot fallback"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                },
            )

        client = AsyncOpenAI(
            api_key="synthetic-primary",
            base_url="https://model.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        kwargs = {
            "model": "openai/gpt-4.1",
            "messages": [{"role": "user", "content": "hello"}],
            "fallbacks": ["github_copilot/gpt-4.1-mini"],
            "num_retries": 0,
            "client": client,
        }
        try:
            result = await native_call(
                kwargs["model"],
                lambda: native_environment.sdk.acompletion(**kwargs),
                request_kwargs=kwargs,
            )
            assert result.choices[0].message.content == "copilot fallback"
            assert models == ["gpt-4.1", "gpt-4.1-mini"]
            async with _lease(native_environment.source.refresh_lock(PROVIDER), 1):
                await wait_native_idle(native_environment.source, timeout=1)
        finally:
            await client.close()

    run_owned(scenario())


def test_owned_process_exit_releases_native_lease(
    native_environment, tmp_path, python_child_environment
):
    from koder_agent.auth.copilot_native import wait_native_idle

    source = native_environment.source
    ready = tmp_path / "child-ready"
    script = r"""
import asyncio
import sys
from pathlib import Path
from koder_agent.auth import client_integration, token_storage
from koder_agent.auth.copilot_native import install_native_executor, native_call
class Secure:
    def is_available(self): return False
token_storage.SecureStorage = Secure
source = token_storage.TokenStorage(Path(sys.argv[1]))
token_storage.get_token_storage = lambda: source
client_integration.get_token_storage = lambda: source
async def operation():
    Path(sys.argv[2]).write_text('ready')
    await asyncio.Event().wait()
async def main():
    await native_call('github_copilot/gpt-4.1', operation)
with asyncio.Runner() as runner:
    install_native_executor(runner.get_loop())
    runner.run(main())
"""
    child_home = tmp_path / "child-home"
    child_home.mkdir()
    env = dict(python_child_environment)
    env.update(HOME=str(child_home), XDG_CONFIG_HOME=str(child_home / ".config"))
    errors = tmp_path / "child.stderr"
    with errors.open("wb") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(source.base_dir), str(ready)],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )

        async def scenario():
            async with asyncio.timeout(10):
                while not ready.exists():
                    assert process.poll() is None, errors.read_text()
                    await asyncio.sleep(0.02)
            await assert_busy(source)

        try:
            run_owned(scenario())
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    assert process.returncode is not None

    async def after_exit():
        async with _lease(source.refresh_lock(PROVIDER), 1):
            await wait_native_idle(source, timeout=1)

    run_owned(after_exit())
