# SPDX-License-Identifier: AGPL-3.0-or-later

"""Live stdout/stderr/logging capture and batched shipping.

Captures console output without breaking the local terminal or notebook
stream: every write goes straight to the original stream first, and complete
lines (with `\r` progress-bar coalescing) are queued for background upload
every `flush_seconds` (default 1.5s) or `batch` lines.
"""
from __future__ import annotations

import io
import logging
import sys
import threading
import time
from typing import Callable

from . import wire

MAX_BUFFERED_LINES = 5000
MAX_LINE_CHARS = 8192
DEFAULT_LOG_FLUSH_SECONDS = 1.5
DEFAULT_LOG_BATCH = 100


class LogBuffer:
    """Thread-safe line buffer with monotonic sequence numbers."""

    def __init__(self, max_lines: int = MAX_BUFFERED_LINES):
        self.max_lines = max(100, int(max_lines))
        self._lock = threading.Lock()
        self._seq = 0
        self._queue: list[dict] = []
        self._partials: dict[str, str] = {"stdout": "", "stderr": ""}

    def append_line(self, msg: str, *, stream: str = "log",
                    level: str = "INFO", ts: float | None = None) -> None:
        text = str(msg).rstrip("\r\n")
        if len(text) > MAX_LINE_CHARS:
            text = text[:MAX_LINE_CHARS] + " …[truncated]"
        now = time.time() if ts is None else float(ts)
        with self._lock:
            self._seq += 1
            self._queue.append({
                "seq": self._seq,
                "ts": now,
                "stream": stream,
                "level": level,
                "msg": text,
            })
            if len(self._queue) > self.max_lines:
                drop = len(self._queue) - self.max_lines
                del self._queue[:drop]

    def feed_text(self, text: str, *, stream: str = "stdout") -> None:
        if not text:
            return
        level = "ERROR" if stream == "stderr" else "INFO"
        with self._lock:
            buf = self._partials.get(stream, "") + text
            lines: list[str] = []
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if "\r" in line:
                    line = line.rsplit("\r", 1)[-1]
                lines.append(line)
            if "\r" in buf:
                # Keep only the latest carriage-return frame for progress bars.
                buf = buf.rsplit("\r", 1)[-1]
            self._partials[stream] = buf
        for line in lines:
            self.append_line(line, stream=stream, level=level)

    def flush_partials(self) -> None:
        with self._lock:
            items = [(stream, text) for stream, text in self._partials.items()
                     if text]
            for stream in self._partials:
                self._partials[stream] = ""
        for stream, text in items:
            level = "ERROR" if stream == "stderr" else "INFO"
            self.append_line(text, stream=stream, level=level)

    def take(self, limit: int = DEFAULT_LOG_BATCH) -> list[dict]:
        with self._lock:
            return list(self._queue[:limit])

    def ack(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            del self._queue[:count]

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._queue)


class _TeeStream(io.TextIOBase):
    """Forwards writes to the original stream and feeds `LogBuffer`."""

    def __init__(self, wrapped, buf: LogBuffer, stream_name: str,
                 guard: threading.local):
        self._wrapped = wrapped
        self._buf = buf
        self._stream_name = stream_name
        self._guard = guard

    def write(self, s: str) -> int:
        written = 0
        try:
            written = self._wrapped.write(s)
        except Exception:  # noqa: BLE001
            written = len(s)
        if s and not getattr(self._guard, "active", False):
            self._guard.active = True
            try:
                self._buf.feed_text(s, stream=self._stream_name)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._guard.active = False
        return written

    def flush(self) -> None:
        try:
            self._wrapped.flush()
        except Exception:  # noqa: BLE001
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._wrapped.isatty())
        except Exception:  # noqa: BLE001
            return False

    def fileno(self) -> int:
        return self._wrapped.fileno()

    @property
    def encoding(self):
        return getattr(self._wrapped, "encoding", "utf-8")

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


class LogCapture:
    """Installs and removes `sys.stdout` / `sys.stderr` tee wrappers."""

    def __init__(self, buf: LogBuffer):
        self.buf = buf
        self._guard = threading.local()
        self._orig_out = None
        self._orig_err = None
        self._active = False

    def start(self) -> None:
        if self._active:
            return
        self._orig_out = sys.stdout
        self._orig_err = sys.stderr
        if self._orig_out is not None and not isinstance(self._orig_out, _TeeStream):
            sys.stdout = _TeeStream(self._orig_out, self.buf, "stdout", self._guard)
        if self._orig_err is not None and not isinstance(self._orig_err, _TeeStream):
            sys.stderr = _TeeStream(self._orig_err, self.buf, "stderr", self._guard)
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        self.buf.flush_partials()
        if self._orig_out is not None and isinstance(sys.stdout, _TeeStream):
            sys.stdout = self._orig_out
        if self._orig_err is not None and isinstance(sys.stderr, _TeeStream):
            sys.stderr = self._orig_err
        self._active = False


class LogShipper:
    """Background thread that ships `LogBuffer` batches to `/ingest/logs`."""

    def __init__(self, sender, project: str, run: str, buf: LogBuffer,
                 flush_seconds: float = DEFAULT_LOG_FLUSH_SECONDS,
                 batch: int = DEFAULT_LOG_BATCH,
                 on_stop: Callable[[], None] | None = None):
        self.sender = sender
        self.run = run
        self.buf = buf
        self.flush_seconds = max(0.2, float(flush_seconds))
        self.batch = max(1, int(batch))
        self.path = f"/api/v1/projects/{project}/ingest/logs"
        self._on_stop = on_stop
        self._stop = threading.Event()
        self._flushing = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.wait(self.flush_seconds):
                try:
                    self.flush()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.flush()
            except Exception:  # noqa: BLE001
                pass

        self._thread = threading.Thread(
            target=loop, daemon=True, name=f"tm-logs-{self.run}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def flush(self) -> bool:
        if self.sender is None:
            return False
        with self._flushing:
            while True:
                batch = self.buf.take(self.batch)
                if not batch:
                    return True
                reply = self.sender.post_json(
                    self.path, wire.logs_body(self.run, batch))
                if not reply.ok:
                    return False
                self.buf.ack(len(batch))
                data = reply.json()
                if (data.get("action") == "stop" or data.get("stop") is True) \
                        and self._on_stop is not None:
                    self._on_stop()


class RunLogHandler(logging.Handler):
    """Optional `logging.Handler` that forwards records into `LogBuffer`."""

    def __init__(self, buf: LogBuffer):
        super().__init__()
        self.buf = buf

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.buf.append_line(
                msg, stream="log", level=record.levelname, ts=record.created)
        except Exception:  # noqa: BLE001
            pass
