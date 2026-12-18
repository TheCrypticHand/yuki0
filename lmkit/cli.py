"""Small CLI helpers that behave the same on Windows, macOS, and Linux."""

from __future__ import annotations

import sys


def configure_stdio() -> None:
    """Prefer UTF-8 stdout so token text prints on non-UTF-8 Windows consoles.

    Failures are ignored: a stream that cannot be reconfigured still works for
    ASCII, and generation falls back to the existing encoding with replacement.
    """

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
