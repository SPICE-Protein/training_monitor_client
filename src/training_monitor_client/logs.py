# SPDX-License-Identifier: AGPL-3.0-or-later

"""Live stdout/stderr/logging capture and batched shipping.

Captures console output without breaking the local terminal or notebook
stream: every write goes straight to the original stream first, and complete
lines (with `\r` progress-bar coalescing) are queued for background upload
every `flush_seconds` (default 1.5s) or `batch` lines.
"""
from __future__ import annotations

import codecs
import contextlib
import contextvars
import io
import logging
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable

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
        self._dedup: dict[str, float] = {}

    def mark_dedup(self, *keys: str) -> None:
        """Register recently emitted log strings to suppress fd-level duplicates."""
        now_m = time.monotonic()
        with self._lock:
            if len(self._dedup) > 128:
                self._dedup = {k: v for k, v in self._dedup.items() if now_m - v < 0.5}
            for key in keys:
                clean = str(key).rstrip("\r\n")
                if clean:
                    self._dedup[clean] = now_m

    def _is_deduped(self, text: str) -> bool:
        now_m = time.monotonic()
        if text in self._dedup:
            ts = self._dedup.pop(text)
            if now_m - ts < 0.5:
                return True
        for k in list(self._dedup.keys()):
            if now_m - self._dedup[k] >= 0.5:
                del self._dedup[k]
                continue
            if len(k) >= 6 and text.endswith(k):
                del self._dedup[k]
                return True
        return False

    def append_line(self, msg: str, *, stream: str = "log",
                    level: str = "INFO", ts: float | None = None,
                    dedup_stderr: bool = False) -> None:
        text = str(msg).rstrip("\r\n")
        if len(text) > MAX_LINE_CHARS:
            text = text[:MAX_LINE_CHARS] + " …[truncated]"
        now = time.time() if ts is None else float(ts)
        with self._lock:
            if stream in ("stderr", "stdout") and self._dedup:
                if self._is_deduped(text):
                    return
            if dedup_stderr and text:
                now_m = time.monotonic()
                if len(self._dedup) > 128:
                    self._dedup = {k: v for k, v in self._dedup.items() if now_m - v < 0.5}
                self._dedup[text] = now_m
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


class _FdTee:
    """OS-level file-descriptor tee for native extensions (e.g. Rust/C++)."""

    def __init__(self, target_fd: int, buf: LogBuffer, stream_name: str):
        self.target_fd = int(target_fd)
        self.buf = buf
        self.stream_name = stream_name
        self._orig_fd: int | None = None
        self._read_fd: int | None = None
        self._thread: threading.Thread | None = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def start(self) -> bool:
        try:
            orig_fd = os.dup(self.target_fd)
            r_fd, w_fd = os.pipe()
            os.dup2(w_fd, self.target_fd)
            os.close(w_fd)
        except OSError:
            return False
        self._orig_fd = orig_fd
        self._read_fd = r_fd
        self._thread = threading.Thread(
            target=self._pump,
            daemon=True,
            name=f"tm-fd-tee-{self.stream_name}",
        )
        self._thread.start()
        return True

    def _pump(self) -> None:
        assert self._read_fd is not None and self._orig_fd is not None
        try:
            while True:
                try:
                    chunk = os.read(self._read_fd, 8192)
                except OSError:
                    break
                if not chunk:
                    break
                view = memoryview(chunk)
                while view:
                    try:
                        n = os.write(self._orig_fd, view)
                        if n <= 0:
                            break
                        view = view[n:]
                    except OSError:
                        break
                try:
                    text = self._decoder.decode(chunk, final=False)
                    if text:
                        self.buf.feed_text(text, stream=self.stream_name)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            try:
                tail = self._decoder.decode(b"", final=True)
                if tail:
                    self.buf.feed_text(tail, stream=self.stream_name)
            except Exception:  # noqa: BLE001
                pass
            try:
                os.close(self._read_fd)
            except OSError:
                pass
            self._read_fd = None

    def stop(self) -> None:
        if self._orig_fd is None:
            return
        try:
            os.dup2(self._orig_fd, self.target_fd)
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._thread is None or not self._thread.is_alive():
            try:
                os.close(self._orig_fd)
            except OSError:
                pass
            self._orig_fd = None
        self._thread = None


def _stream_matches_fd(stream, target_fd: int) -> bool:
    if stream is None:
        return False
    try:
        return stream.fileno() == target_fd
    except Exception:  # noqa: BLE001
        return False


class LogCapture:
    """Installs OS-level fd tees (with Python `sys.stdout/stderr` fallback)."""

    def __init__(self, buf: LogBuffer):
        self.buf = buf
        self._guard = threading.local()
        self._orig_out = None
        self._orig_err = None
        self._fd_tees: list[_FdTee] = []
        self._active = False

    def start(self) -> None:
        if self._active:
            return
        self._orig_out = sys.stdout
        self._orig_err = sys.stderr
        out_fd_ok = False
        err_fd_ok = False
        for stream_name, fd in (("stdout", 1), ("stderr", 2)):
            tee = _FdTee(fd, self.buf, stream_name)
            if tee.start():
                self._fd_tees.append(tee)
                if fd == 1:
                    out_fd_ok = True
                else:
                    err_fd_ok = True
        if self._orig_out is not None and not isinstance(self._orig_out, _TeeStream):
            if not (out_fd_ok and _stream_matches_fd(self._orig_out, 1)):
                sys.stdout = _TeeStream(self._orig_out, self.buf, "stdout", self._guard)
        if self._orig_err is not None and not isinstance(self._orig_err, _TeeStream):
            if not (err_fd_ok and _stream_matches_fd(self._orig_err, 2)):
                sys.stderr = _TeeStream(self._orig_err, self.buf, "stderr", self._guard)
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        for stream in (sys.stdout, sys.stderr):
            try:
                if stream is not None:
                    stream.flush()
            except Exception:  # noqa: BLE001
                pass
        for tee in self._fd_tees:
            tee.stop()
        self._fd_tees.clear()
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
    """`logging.Handler` that forwards records into `LogBuffer` without stderr dupes."""

    def __init__(self, buf: LogBuffer):
        super().__init__()
        self.buf = buf

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            raw = record.getMessage()
            if raw and raw != msg:
                self.buf.mark_dedup(raw)
            self.buf.append_line(
                msg, stream="log", level=record.levelname,
                ts=record.created, dedup_stderr=True,
            )
        except Exception:  # noqa: BLE001
            pass


_LOG_CONTEXT: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "tm_log_context", default={},
)


def bind_context(**fields: Any) -> dict[str, Any]:
    """Bind key-value fields to the current thread/asyncio task log context."""
    merged = dict(_LOG_CONTEXT.get())
    merged.update(fields)
    _LOG_CONTEXT.set(merged)
    return merged


def clear_context() -> None:
    """Clear all contextvars fields bound in the current execution context."""
    _LOG_CONTEXT.set({})


@contextlib.contextmanager
def log_context(**fields: Any):
    """Temporarily bind structured fields to `RunLogger` in this block."""
    prev = _LOG_CONTEXT.get()
    merged = dict(prev)
    merged.update(fields)
    token = _LOG_CONTEXT.set(merged)
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


def _fmt_val(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, str):
        if any(c.isspace() for c in value) or not value:
            return repr(value)
        return value
    return repr(value) if isinstance(value, (dict, list, tuple, set)) else str(value)


def format_structured_msg(event: str, fields: dict[str, Any] | None = None) -> str:
    """Render `event` + structured `fields` into a compact, readable log line."""
    base = str(event).rstrip("\r\n")
    if not fields:
        return base
    pairs = " ".join(f"{k}={_fmt_val(v)}" for k, v in fields.items() if v is not None)
    if not pairs:
        return base
    return f"{base} | {pairs}" if base else pairs


class RunLogger:
    """Structlog-inspired immutable bound logger backed by STM `LogBuffer`."""

    def __init__(self, buf: LogBuffer | None, *, bound: dict[str, Any] | None = None,
                 local_echo: bool = True, name: str = ""):
        self._buf = buf
        self._bound = dict(bound or {})
        self._local_echo = bool(local_echo)
        self._name = str(name)

    def bind(self, **fields: Any) -> "RunLogger":
        merged = dict(self._bound)
        merged.update(fields)
        return RunLogger(self._buf, bound=merged,
                         local_echo=self._local_echo, name=self._name)

    def unbind(self, *keys: str) -> "RunLogger":
        merged = {k: v for k, v in self._bound.items() if k not in keys}
        return RunLogger(self._buf, bound=merged,
                         local_echo=self._local_echo, name=self._name)

    def new(self, **fields: Any) -> "RunLogger":
        return RunLogger(self._buf, bound=dict(fields),
                         local_echo=self._local_echo, name=self._name)

    def _emit(self, level: str, event: str, *, exc_info: bool = False,
              **fields: Any) -> None:
        merged = dict(_LOG_CONTEXT.get())
        merged.update(self._bound)
        merged.update(fields)
        msg = format_structured_msg(event, merged)
        if self._name:
            msg = f"[{self._name}] {msg}"
        if exc_info:
            tb = traceback.format_exc()
            if tb and tb.strip() != "NoneType: None":
                msg = f"{msg}\n{tb.rstrip()}"
        if self._buf is not None:
            self._buf.append_line(
                msg, stream="log", level=level.upper(),
                dedup_stderr=self._local_echo,
            )
        if self._local_echo:
            target = sys.stderr if level.upper() in ("WARNING", "ERROR", "CRITICAL") else sys.stdout
            if target is not None:
                try:
                    target.write(f"[{level.upper()}] {msg}\n" if not self._name else f"{msg}\n")
                    target.flush()
                except Exception:  # noqa: BLE001
                    pass

    def debug(self, event: str, **fields: Any) -> None:
        self._emit("DEBUG", event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self._emit("INFO", event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit("WARNING", event, **fields)

    warn = warning

    def error(self, event: str, **fields: Any) -> None:
        self._emit("ERROR", event, **fields)

    def critical(self, event: str, **fields: Any) -> None:
        self._emit("CRITICAL", event, **fields)

    def exception(self, event: str, **fields: Any) -> None:
        self._emit("ERROR", event, exc_info=True, **fields)


def make_loguru_sink(buf: LogBuffer, *, level: str = "INFO") -> Callable[[Any], None]:
    """Return a sink callable for `loguru.logger.add(run.loguru_sink())`."""
    min_no = getattr(logging, str(level).upper(), logging.INFO)

    def _sink(message: Any) -> None:
        try:
            rec = getattr(message, "record", None)
            if isinstance(rec, dict):
                lvl_obj = rec.get("level")
                lvl_name = str(getattr(lvl_obj, "name", "INFO")).upper()
                lvl_no = int(getattr(lvl_obj, "no", 20))
                if lvl_no < min_no:
                    return
                t_obj = rec.get("time")
                ts = t_obj.timestamp() if hasattr(t_obj, "timestamp") else time.time()
                extra = rec.get("extra") or {}
                text = format_structured_msg(str(rec.get("message", "")), extra)
                exc = rec.get("exception")
                if exc is not None:
                    tb = "".join(traceback.format_exception(*exc)) if isinstance(exc, tuple) else str(exc)
                    if tb:
                        text = f"{text}\n{tb.rstrip()}"
                buf.append_line(text, stream="loguru", level=lvl_name, ts=ts, dedup_stderr=True)
            else:
                buf.append_line(str(message), stream="loguru", level="INFO", dedup_stderr=True)
        except Exception:  # noqa: BLE001
            pass

    return _sink


def make_structlog_processor(buf: LogBuffer, *, stream: str = "structlog") -> Callable[..., Any]:
    """Return a processor for `structlog.configure(processors=[..., run.structlog_processor()])`."""
    def _processor(_logger: Any, method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            event = str(event_dict.get("event", ""))
            lvl = str(event_dict.get("level") or method_name or "INFO").upper()
            extra = {k: v for k, v in event_dict.items() if k not in ("event", "level", "timestamp")}
            msg = format_structured_msg(event, extra)
            buf.append_line(msg, stream=stream, level=lvl, dedup_stderr=True)
        except Exception:  # noqa: BLE001
            pass
        return event_dict

    return _processor
