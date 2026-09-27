"""Surface truncated provider streams instead of ending them silently.

LiteLLM's aiohttp transport treats an HTTP body that stops short of its
``Content-Length`` (or a chunked body without its terminator) as a graceful
end of stream. The SSE parser then sees a normal EOF and LiteLLM synthesizes
``finish_reason="stop"``, so a connection dropped mid-response looks like a
completed turn: no error line and no hint to send again (D9).

httpx raises ``RemoteProtocolError`` for the same truncation. Restore that
behavior for the aiohttp transport so the failure reaches the turn's error
path. EOF on an unframed body (no length, not chunked) is still a normal end,
and the "Connection closed" ``RuntimeError`` LiteLLM tolerates is untouched.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

TRUNCATED_STREAM_MESSAGE = "Provider stream ended before the response completed"
_PATCHED_ATTR = "_koder_truncated_stream_guard"


class TruncatedStreamError(httpx.RemoteProtocolError):
    """The provider's HTTP response body was cut off mid-stream."""


def is_truncated_stream_error(error: BaseException | None) -> bool:
    """True when ``error`` (or anything it wraps) is a mid-stream truncation."""
    seen: set[int] = set()
    pending: list[Any] = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, TruncatedStreamError):
            return True
        if isinstance(current, BaseException) and TRUNCATED_STREAM_MESSAGE in str(current):
            return True
        pending.extend(
            (
                getattr(current, "__cause__", None),
                getattr(current, "__context__", None),
                getattr(current, "original_exception", None),
            )
        )
    return False


def install_truncated_stream_guard() -> bool:
    """Patch LiteLLM's aiohttp response stream once. Returns True when active."""
    try:
        import aiohttp
        import aiohttp.http_exceptions
        from litellm.llms.custom_httpx import aiohttp_transport
    except Exception:  # pragma: no cover - optional transport unavailable
        logger.debug("LiteLLM aiohttp transport unavailable; stream guard skipped")
        return False

    stream_cls = getattr(aiohttp_transport, "AiohttpResponseStream", None)
    if stream_cls is None:
        return False
    if getattr(stream_cls, _PATCHED_ATTR, False):
        return True

    truncations = (aiohttp.ClientPayloadError, aiohttp.http_exceptions.TransferEncodingError)
    chunk_size = getattr(stream_cls, "CHUNK_SIZE", 1024 * 16)

    async def __aiter__(self):  # noqa: N807 - replaces the dunder on the class
        response = self._aiohttp_response
        try:
            async for chunk in response.content.iter_chunked(chunk_size):
                yield chunk
        except truncations as exc:
            raise TruncatedStreamError(f"{TRUNCATED_STREAM_MESSAGE}: {exc}") from exc
        except RuntimeError as exc:
            # LiteLLM's existing tolerance for SSE servers that close the
            # socket after the last event.
            if "Connection closed" in str(exc):
                return
            raise
        except Exception:
            with aiohttp_transport.map_aiohttp_exceptions():
                raise
        finally:
            response.close()

    stream_cls.__aiter__ = __aiter__
    setattr(stream_cls, _PATCHED_ATTR, True)
    return True
