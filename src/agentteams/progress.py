"""A tiny stdlib-only progress spinner (no deps — the harness stays lightweight).

Presentation only. The core (`run_trial`) reports phase transitions through a
callback; this decides how to show them. On a TTY it animates one line in place
(glyph + label + elapsed); off a TTY (piped output, CI) it prints one line per
phase so logs stay readable.
"""

from __future__ import annotations

import itertools
import sys
import threading
import time

_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"  # braille spinner


class Spinner:
    """`with Spinner("starting") as sp: ...; sp.set_label("running agent")`."""

    def __init__(self, label: str = "", *, stream=None, interval: float = 0.1) -> None:
        self._stream = stream or sys.stdout
        self._interval = interval
        self._label = label
        self._tty = getattr(self._stream, "isatty", lambda: False)()
        self._started = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def set_label(self, label: str) -> None:
        with self._lock:
            self._label = label
        if not self._tty and label:  # no animation off-TTY: one line per phase
            self._stream.write(f"  {label}…\n")
            self._stream.flush()

    def _draw(self, glyph: str) -> None:
        with self._lock:
            label = self._label
        elapsed = int(time.monotonic() - self._started)
        self._stream.write(f"\r  {glyph} {label} ({elapsed}s)\033[K")  # \033[K: clear to EOL
        self._stream.flush()

    def _run(self) -> None:
        for glyph in itertools.cycle(_FRAMES):
            if self._stop.is_set():
                break
            self._draw(glyph)
            self._stop.wait(self._interval)

    def __enter__(self) -> "Spinner":
        if self._tty:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            self.set_label(self._label)
        return self

    def __exit__(self, *exc: object) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._stream.write("\r\033[K")  # wipe the spinner line for the caller's result line
            self._stream.flush()
        return False
