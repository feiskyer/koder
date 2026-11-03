"""Host-side SigV4 header signing for an already authorized, buffered request."""

from __future__ import annotations

import json
import logging
import re
from contextvars import ContextVar
from urllib.parse import urlsplit, urlunsplit

from botocore.auth import S3SigV4Auth, SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

_signing = ContextVar("koder_sigv4_signing", default=False)


def _allow_sdk_log(_record):
    return not _signing.get()


# botocore logs canonical headers, including session tokens. Suppress only our
# synchronous signing scope; other callers and threads keep their logger policy.
logging.getLogger("botocore.auth").addFilter(_allow_sdk_log)

AUTH_HEADERS = frozenset(
    {
        "authorization",
        "date",
        "x-amz-date",
        "x-amz-security-token",
        "x-amz-content-sha256",
        "x-amz-region-set",
    }
)
AUTH_QUERY = frozenset(
    {
        "x-amz-algorithm",
        "x-amz-credential",
        "x-amz-date",
        "x-amz-expires",
        "x-amz-signedheaders",
        "x-amz-signature",
        "x-amz-security-token",
    }
)


class SigV4Error(ValueError):
    pass


def sign_request(method, wire_url, query, headers, body, *, value, service, region):
    """Sign once; credentials and generated headers stay in the host request scope."""
    if any(name.lower() in AUTH_HEADERS for name, _ in headers):
        raise SigV4Error("sigv4_auth_override")
    if any(name.lower() in AUTH_QUERY for name, _ in query):
        raise SigV4Error("sigv4_presigned_query_unsupported")
    try:
        record = json.loads(value)
        if not isinstance(record, dict) or set(record) - {
            "access_key_id",
            "secret_access_key",
            "session_token",
        }:
            raise ValueError
        access, secret = record["access_key_id"], record["secret_access_key"]
        token = record.get("session_token")
        if not isinstance(access, str) or not re.fullmatch(r"[A-Za-z0-9]{1,128}", access):
            raise ValueError
        for item, maximum, optional in ((secret, 4096, False), (token, 16384, True)):
            if item is None and optional:
                continue
            if not isinstance(item, str) or not item or len(item) > maximum:
                raise ValueError
            if any(not 33 <= ord(character) <= 126 for character in item):
                raise ValueError
    except (ValueError, KeyError, TypeError):
        raise SigV4Error("invalid_sigv4_credential") from None
    parts = urlsplit(wire_url)
    request = AWSRequest(
        method=method,
        url=urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")),
        params=query,
        data=body,
    )
    for name, header in headers:
        request.headers[name] = header
    signer = S3SigV4Auth if service == "s3" else SigV4Auth
    context = _signing.set(True)
    try:
        signer(Credentials(access, secret, token), service, region).add_auth(request)
    finally:
        _signing.reset(context)
    if request.prepare().url != wire_url:
        raise SigV4Error("sigv4_wire_url_changed")
    return tuple(request.headers.items())
