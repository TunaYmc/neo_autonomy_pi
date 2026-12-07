"""Security helpers: session token, HttpOnly cookies, Origin/Host checks, CSP, rate limit."""

from __future__ import annotations

from collections import deque
import secrets
import time
from typing import Deque, Dict, Optional

SESSION_COOKIE_NAME = "neo_session"


def generate_session_token() -> str:
    """Generate a high-entropy URL-safe token (never log this value)."""
    return secrets.token_urlsafe(32)


def verify_token(candidate: Optional[str], expected: str) -> bool:
    if not candidate or not expected:
        return False
    return secrets.compare_digest(str(candidate), str(expected))


from urllib.parse import urlparse


def is_allowed_origin(origin: Optional[str], port: int, *, allow_lan: bool = False) -> bool:
    if not origin:
        return False
    if origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
        return True
    if not allow_lan:
        return False
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.port == port and bool(parsed.hostname)


def is_allowed_host(host: Optional[str], port: int, *, allow_lan: bool = False) -> bool:
    if not host:
        return False
    if host in (f"127.0.0.1:{port}", f"localhost:{port}"):
        return True
    if not allow_lan:
        return False
    if any(c.isspace() for c in host) or "/" in host:
        return False
    return host.endswith(f":{port}") and len(host) > len(f":{port}")


def build_security_headers(port: int, *, allow_lan: bool = False) -> Dict[str, str]:
    connect_src = (
        "'self' ws: wss:"
        if allow_lan
        else f"'self' ws://127.0.0.1:{port} ws://localhost:{port}"
    )
    csp = (
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        f"connect-src {connect_src}; "
        "style-src 'self'; "
        "script-src 'self'"
    )
    return {
        "Content-Security-Policy": csp,
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }


class SlidingWindowRateLimiter:
    """Per-second sliding window rate limiter for WebSocket commands."""

    def __init__(self, max_per_sec: int = 50) -> None:
        self._max = max(1, int(max_per_sec))
        self._timestamps: Deque[float] = deque()

    def allow(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        cutoff = t - 1.0
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._max:
            return False
        self._timestamps.append(t)
        return True
