"""Fail loudly if Python code tries to use the network.

Patches outbound socket calls + DNS lookups. Violations are recorded AND raised as
NetworkAccessAttempted, which derives from BaseException so library code that does
`except Exception:` cannot swallow it (the recorded list is the second line of defence).

Limit: this only sees Python-level sockets. Native code (ffmpeg child process, onnxruntime,
CTranslate2) is not covered -- for hard proof use an OS-level block (see `video2srt selftest`).
"""
from __future__ import annotations

import functools
import json
import socket
import time
from pathlib import Path


class NetworkAccessAttempted(BaseException):
    pass


_state: dict = {"installed": False, "attempts": [], "originals": []}


def _record(what: str):
    _state["attempts"].append({"t": time.time(), "what": what})
    raise NetworkAccessAttempted(f"BLOCKED network access: {what}")


def _is_unix(sock) -> bool:
    return hasattr(socket, "AF_UNIX") and sock.family == socket.AF_UNIX


def install() -> list[str]:
    """Install the guard (idempotent). Returns the names of patched functions."""
    if _state["installed"]:
        return [f"{getattr(o, '__name__', o)}.{n}" for o, n, _ in _state["originals"]]
    patched = []
    for meth in ("connect", "connect_ex", "sendto"):
        orig = getattr(socket.socket, meth)

        def make(orig=orig, meth=meth):
            @functools.wraps(orig)
            def wrapper(self, *a, **k):
                if _is_unix(self):
                    return orig(self, *a, **k)
                _record(f"socket.{meth}{a[-1:]!r}")
            return wrapper

        setattr(socket.socket, meth, make())
        _state["originals"].append((socket.socket, meth, orig))
        patched.append(f"socket.socket.{meth}")
    for fn in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        orig = getattr(socket, fn)

        def make2(orig=orig, fn=fn):
            @functools.wraps(orig)
            def wrapper(*a, **k):
                _record(f"socket.{fn}{a[:1]!r}")
            return wrapper

        setattr(socket, fn, make2())
        _state["originals"].append((socket, fn, orig))
        patched.append(f"socket.{fn}")
    _state["installed"] = True
    return patched


def uninstall() -> None:
    for owner, name, orig in reversed(_state["originals"]):
        setattr(owner, name, orig)
    _state["originals"].clear()
    _state["installed"] = False


def attempts() -> list[dict]:
    return list(_state["attempts"])


def clear_attempts() -> None:
    _state["attempts"].clear()


def write_proof(path: str | Path, **extra) -> Path:
    p = Path(path)
    p.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "attempts": attempts(), **extra}, indent=2))
    return p
