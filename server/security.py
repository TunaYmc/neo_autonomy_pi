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
    if port == 80 and origin in ("http://127.0.0.1", "http://localhost"):
        return True
    if port == 443 and origin in ("https://127.0.0.1", "https://localhost"):
        return True
    if not allow_lan:
        return False
    try:
        parsed = urlparse(origin)
        raw_port = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    eff_port = raw_port if raw_port is not None else (443 if parsed.scheme == "https" else 80)
    return eff_port == port


def is_allowed_host(host: Optional[str], port: int, *, allow_lan: bool = False) -> bool:
    if not host:
        return False
    if host in (f"127.0.0.1:{port}", f"localhost:{port}"):
        return True
    if port in (80, 443) and host in ("127.0.0.1", "localhost"):
        return True
    if not allow_lan:
        return False
    if any(c.isspace() for c in host) or "/" in host:
        return False
    try:
        parsed = urlparse(f"http://{host}")
        raw_port = parsed.port
    except ValueError:
        return False
    if not parsed.hostname:
        return False
    eff_port = raw_port if raw_port is not None else 80
    return eff_port == port or (port == 443 and raw_port is None)


def is_same_origin_request(
    origin: Optional[str], host: Optional[str], port: int, *, allow_lan: bool = False
) -> bool:
    """Validate Host and optional Origin headers for state-changing POST endpoints."""
    if not is_allowed_host(host, port, allow_lan=allow_lan):
        return False
    if not origin:
        return True
    if not is_allowed_origin(origin, port, allow_lan=allow_lan):
        return False
    try:
        parsed_origin = urlparse(origin)
        return bool(parsed_origin.netloc) and parsed_origin.netloc == host
    except ValueError:
        return False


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
