"""Voice dictation over HTTP using Koder's configured speech-to-text provider.

The browser captures microphone audio and posts WAV bytes (base64 or raw body)
to ``POST /api/voice/transcribe``; transcription uses the same provider,
credentials, model and keyterms resolution as the terminal's double-space voice
dictation in ``koder_agent.harness.voice.service``.
"""

from __future__ import annotations

import base64
import binascii
import os
from contextlib import contextmanager
from typing import Any

from aiohttp import web

from ..http import ApiError, blocking, json_response, project_directory, read_json

# 15 MB decoded audio cap (~8 minutes of 16 kHz mono 16-bit PCM WAV).
MAX_AUDIO_BYTES = 15 * 1024 * 1024


@contextmanager
def _in_directory(cwd: str | None):
    """Run ``ProviderVoiceTranscriber`` keyterm discovery against ``cwd`` when given."""
    if not cwd:
        yield
        return
    previous = os.getcwd()
    try:
        os.chdir(cwd)
        yield
    finally:
        try:
            os.chdir(previous)
        except OSError:
            pass


def _voice_status() -> dict[str, Any]:
    """Current voice configuration and whether transcription can run."""
    from koder_agent.config import get_config
    from koder_agent.harness.voice.service import (
        SUPPORTED_VOICE_PROVIDERS,
        VoiceDictationError,
        resolve_voice_credentials,
        resolve_voice_model,
        resolve_voice_provider,
    )

    config = get_config()
    enabled = bool(getattr(config.voice, "enabled", False))
    provider = resolve_voice_provider(config, config.model.provider)
    model = resolve_voice_model(config, provider) if provider else None

    if not enabled:
        return {
            "enabled": False,
            "provider": provider,
            "model": model,
            "available": False,
            "reason": "Voice dictation is turned off in Settings › Voice.",
        }
    if not provider or provider not in SUPPORTED_VOICE_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_VOICE_PROVIDERS))
        return {
            "enabled": True,
            "provider": provider,
            "model": model,
            "available": False,
            "reason": (
                f"Voice dictation does not support provider '{provider or 'none'}'. "
                f"Choose one of: {supported}."
            ),
        }
    try:
        resolve_voice_credentials(provider)
    except VoiceDictationError as exc:
        return {
            "enabled": True,
            "provider": provider,
            "model": model,
            "available": False,
            "reason": str(exc),
        }
    return {
        "enabled": True,
        "provider": provider,
        "model": model,
        "available": True,
        "reason": None,
    }


async def get_voice(request: web.Request) -> web.Response:
    """Report voice configuration and credential readiness (no secrets)."""
    return json_response(await blocking(_voice_status))


async def transcribe(request: web.Request) -> web.Response:
    """Transcribe browser-captured audio with the configured voice provider."""
    from koder_agent.harness.voice.service import ProviderVoiceTranscriber, VoiceDictationError

    status = await blocking(_voice_status)
    if not status["enabled"]:
        raise ApiError(400, status["reason"] or "Voice dictation is disabled.")
    if not status["available"]:
        raise ApiError(400, status["reason"] or "Voice dictation is not configured.")

    content_type = (request.content_type or "").lower()
    cwd: str | None = None
    if content_type == "application/json" or not content_type:
        body = await read_json(request)
        raw_audio = body.get("audio")
        if not isinstance(raw_audio, str) or not raw_audio.strip():
            raise ApiError(400, "`audio` must be a non-empty base64 string.")
        if raw_audio.startswith("data:") and "," in raw_audio:
            raw_audio = raw_audio.split(",", 1)[1]
        if len(raw_audio) > MAX_AUDIO_BYTES * 2:
            raise ApiError(413, "Audio clip is too large (15 MB limit).")
        try:
            audio_bytes = base64.b64decode(raw_audio, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ApiError(400, "Invalid base64 audio payload.") from exc
        if body.get("cwd"):
            cwd = project_directory(request, body.get("cwd"))
    else:
        audio_bytes = await request.read()
        if request.query.get("cwd"):
            cwd = project_directory(request)

    if not audio_bytes:
        raise ApiError(400, "No audio data was received.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ApiError(413, "Audio clip is too large (15 MB limit).")

    provider = str(status["provider"])
    transcriber = ProviderVoiceTranscriber()
    try:
        with _in_directory(cwd):
            text = await transcriber.transcribe(audio_bytes=audio_bytes, provider=provider)
    except VoiceDictationError as exc:
        raise ApiError(502, str(exc)) from exc
    except Exception as exc:
        raise ApiError(502, f"Voice transcription failed: {exc}") from exc

    return json_response(
        {"text": (text or "").strip(), "provider": provider, "model": status["model"]}
    )


def register(routes: web.UrlDispatcher) -> None:
    routes.add_get("/api/voice", get_voice)
    routes.add_post("/api/voice/transcribe", transcribe)
