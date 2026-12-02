"""Thread-local requests.Session pool for HTTP Keep-Alive / TLS reuse.

Using bare ``requests.post(...)`` opens a brand-new TCP + TLS connection on
every call, which adds 150-400ms of handshake overhead per TTS line on remote
APIs. A thread-local Session gives each worker thread its own connection pool
with zero lock contention while remaining 100% compatible with tests that patch
``requests.sessions.Session.request``.
"""
from __future__ import annotations

import threading
import requests
from requests.adapters import HTTPAdapter

_THREAD_LOCAL = threading.local()


def get_http_session() -> requests.Session:
    """Return a reusable ``requests.Session`` bound to the current thread."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _THREAD_LOCAL.session = session
    return session
