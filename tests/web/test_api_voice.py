"""``/api/voice``: dictation availability and audio transcription without leaking secrets."""

from __future__ import annotations

import base64

import pytest
import yaml


def _write_config(client, data: dict) -> None:
    path = client.home / ".koder" / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.mark.asyncio
async def test_voice_reports_disabled_by_default(api):
    response = await api.get("/api/voice")
    assert response.status == 200
    payload = await response.json()
    assert payload["enabled"] is False
    assert payload["available"] is False
    assert payload["reason"]


@pytest.mark.asyncio
async def test_voice_reports_available_without_leaking_api_key(api):
    secret = "sk-voice-super-secret-value"
    _write_config(
        api,
        {
            "model": {"provider": "openai", "name": "gpt-4o"},
            "voice": {
                "enabled": True,
                "provider": "openai",
                "model": "gpt-4o-transcribe",
                "api_key": secret,
            },
        },
    )
    response = await api.get("/api/voice")
    assert response.status == 200
    text = await response.text()
    assert secret not in text
    payload = await response.json()
    assert payload == {
        "enabled": True,
        "provider": "openai",
        "model": "gpt-4o-transcribe",
        "available": True,
        "reason": None,
    }


@pytest.mark.asyncio
async def test_voice_reports_unsupported_provider(api):
    _write_config(
        api,
        {
            "model": {"provider": "anthropic", "name": "claude-sonnet-4-5"},
            "voice": {"enabled": True},
        },
    )
    response = await api.get("/api/voice")
    assert response.status == 200
    payload = await response.json()
    assert payload["enabled"] is True
    assert payload["available"] is False
    assert "anthropic" in payload["reason"]


@pytest.mark.asyncio
async def test_voice_transcribe_refuses_when_disabled_or_invalid_payload(api):
    disabled = await api.post(
        "/api/voice/transcribe", json={"audio": base64.b64encode(b"RIFF").decode()}
    )
    assert disabled.status == 400

    _write_config(
        api,
        {
            "model": {"provider": "openai", "name": "gpt-4o"},
            "voice": {"enabled": True, "provider": "openai", "api_key": "sk-test-voice"},
        },
    )
    bad = await api.post("/api/voice/transcribe", json={"audio": "!!!not-base64!!!"})
    assert bad.status == 400
    empty = await api.post("/api/voice/transcribe", json={"audio": ""})
    assert empty.status == 400


@pytest.mark.asyncio
async def test_voice_transcribe_dispatches_to_provider_transcriber(api, monkeypatch):
    from koder_agent.harness.voice import service as voice_service

    _write_config(
        api,
        {
            "model": {"provider": "openai", "name": "gpt-4o"},
            "voice": {
                "enabled": True,
                "provider": "openai",
                "model": "gpt-4o-transcribe",
                "api_key": "sk-test-voice",
            },
        },
    )
    seen: dict = {}

    async def fake_transcribe(self, *, audio_bytes: bytes, provider: str, on_partial=None) -> str:
        seen["audio"] = audio_bytes
        seen["provider"] = provider
        return "  run pytest on tests/web  "

    monkeypatch.setattr(voice_service.ProviderVoiceTranscriber, "transcribe", fake_transcribe)

    clip = b"RIFF\x24\x00\x00\x00WAVEfmt "
    response = await api.post(
        "/api/voice/transcribe",
        json={"audio": base64.b64encode(clip).decode(), "cwd": str(api.project)},
    )
    assert response.status == 200
    payload = await response.json()
    assert payload == {
        "text": "run pytest on tests/web",
        "provider": "openai",
        "model": "gpt-4o-transcribe",
    }
    assert seen == {"audio": clip, "provider": "openai"}


@pytest.mark.asyncio
async def test_voice_transcribe_maps_provider_error_to_502(api, monkeypatch):
    from koder_agent.harness.voice import service as voice_service

    _write_config(
        api,
        {
            "model": {"provider": "openai", "name": "gpt-4o"},
            "voice": {"enabled": True, "provider": "openai", "api_key": "sk-test-voice"},
        },
    )

    async def boom(self, *, audio_bytes: bytes, provider: str, on_partial=None) -> str:
        raise voice_service.VoiceDictationError("upstream unavailable")

    monkeypatch.setattr(voice_service.ProviderVoiceTranscriber, "transcribe", boom)
    response = await api.post(
        "/api/voice/transcribe",
        json={"audio": base64.b64encode(b"RIFFWAVE").decode()},
    )
    assert response.status == 502
    assert "upstream unavailable" in (await response.json())["error"]


def test_voice_coerce_text_unwraps_json_text_envelope():
    from koder_agent.harness.voice.service import _coerce_text

    assert _coerce_text('{"text":"Hello koder\\n","usage":null}').strip() == "Hello koder"
    assert _coerce_text("plain transcript") == "plain transcript"
    assert _coerce_text('{"other": 1}') == '{"other": 1}'
