# SPDX-License-Identifier: AGPL-3.0-or-later

"""The synchronous run handle.

Everything a training script calls lives here. Metrics go through the
background writer; the rarer calls (config, summary, media, artifacts) post
on the calling thread with the transport's retries, because their callers
are already at a checkpoint boundary and losing one silently is worse than
waiting a couple of seconds.
"""
from __future__ import annotations

import atexit
import hashlib
import logging
import os
import warnings

from . import wire
from .logs import (
    LogBuffer, LogCapture, LogShipper, RunLogHandler, RunLogger,
    make_loguru_sink, make_structlog_processor,
)
from .media import mime_for
from .settings import Settings
from .spool import Spool
from .telemetry import TelemetrySampler
from .transport import SyncTransport
from .writer import Writer


class Run:
    def __init__(self, settings: Settings, sender: SyncTransport | None = None):
        self.settings = settings
        self._closed = False
        self._base = f"/api/v1/projects/{settings.project}"
        self.transport = None if settings.disabled else (sender or (
            SyncTransport(settings.server, settings.token,
                          timeout=settings.timeout,
                          retries=settings.retries)
            if settings.online else None))
        self._config = dict(settings.config)
        if settings.group and "group" not in self._config:
            self._config["group"] = settings.group
        if settings.rank is not None and "rank" not in self._config:
            self._config["rank"] = settings.rank
        if settings.world_size is not None and "world_size" not in self._config:
            self._config["world_size"] = settings.world_size
        if settings.seed is not None and "seed" not in self._config:
            self._config["seed"] = settings.seed
        self._last_step = 0.0
        self._stop_requested = False
        self.writer: Writer | None = None
        if not settings.disabled:
            self.writer = Writer(
                self.transport, settings.project, settings.run,
                Spool(settings.spool_path, settings.spool_bytes),
                settings.flush_seconds)
        self._log_buffer: LogBuffer | None = None
        self._log_capture: LogCapture | None = None
        self._log_shipper: LogShipper | None = None
        self._logger: RunLogger | None = None
        self._attached_handlers: list[tuple[logging.Logger, logging.Handler]] = []
        if not settings.disabled and settings.capture_logs:
            self._log_buffer = LogBuffer()
            self._log_capture = LogCapture(self._log_buffer)
            self._log_shipper = LogShipper(
                self.transport, settings.project, settings.run,
                self._log_buffer,
                flush_seconds=settings.log_flush_seconds,
                on_stop=self._mark_stop)
        self._telemetry: TelemetrySampler | None = None
        if self.writer is not None and settings.telemetry_interval > 0:
            self._telemetry = TelemetrySampler(
                self.writer, settings.telemetry_interval,
                step_fn=lambda: self._last_step)
        self._open()
        if self.writer is not None:
            self.writer.start()
        if self._log_capture is not None:
            self._log_capture.start()
        if self._log_shipper is not None:
            self._log_shipper.start()
        if self._telemetry is not None:
            self._telemetry.start()
        atexit.register(self._at_exit)

    # ---------------------------------------------------------------- write
    def log(self, step: float, metrics: dict | None = None,
            **values) -> None:
        """Record metric values at one step. Never blocks, never raises.

        `log(step=12, metrics={"loss": 0.3}, lr=3e-4)` and
        `log(12, loss=0.3, lr=3e-4)` mean the same thing. Values that are
        not finite numbers are dropped here rather than at the server.
        """
        if self._closed or self.writer is None:
            return
        self._last_step = float(step)
        payload = dict(metrics or {})
        payload.update(values)
        self.writer.submit(wire.points(step, payload))

    def log_config(self, config: dict, merge: bool = True) -> bool:
        """Send or merge hyperparameters after the run exists.

        Framework callbacks learn settings at `fit` time, after `init`
        already created the row, so they merge them here.
        """
        if not isinstance(config, dict) or self.transport is None:
            return False
        updated = dict(self._config) if merge else {}
        updated.update(config)
        ok = self._post(self._base + "/runs", wire.run_body(
            self.settings.run, self.settings.display_name, updated,
            tags=self.settings.tags or None))
        if ok:
            self._config = updated
        return ok

    def log_line(self, msg: str, *, level: str = "INFO",
                 stream: str = "log") -> None:
        """Record a single structured log line for the run console."""
        if self._closed or self._log_buffer is None:
            return
        self._log_buffer.append_line(msg, stream=stream, level=level)

    @property
    def logger(self) -> RunLogger:
        """Structured bound logger (Structlog-style) backed by this run."""
        if self._logger is None:
            self._logger = RunLogger(self._log_buffer, local_echo=True)
        return self._logger

    def attach_logging(self, logger_name: str = "",
                       level: int | str = "INFO") -> bool:
        """Bridge a stdlib `logging.Logger` into STM with exact levels & dedup."""
        if self._closed or self._log_buffer is None:
            return False
        target = logging.getLogger(logger_name)
        for existing_logger, _h in self._attached_handlers:
            if existing_logger is target:
                return True
        handler = RunLogHandler(self._log_buffer)
        lvl = getattr(logging, str(level).upper(), logging.INFO) if isinstance(level, str) else int(level)
        handler.setLevel(lvl)
        for h in target.handlers:
            if isinstance(h, logging.StreamHandler) and h.formatter is not None:
                handler.setFormatter(h.formatter)
                break
        target.addHandler(handler)
        self._attached_handlers.append((target, handler))
        return True

    def loguru_sink(self, level: str = "INFO"):
        """Return a sink callable for `loguru.logger.add(run.loguru_sink())`."""
        if self._log_buffer is None:
            return lambda _msg: None
        return make_loguru_sink(self._log_buffer, level=level)

    def structlog_processor(self, stream: str = "structlog"):
        """Return a processor for `structlog.configure(processors=[..., run.structlog_processor()])`."""
        if self._log_buffer is None:
            return lambda _l, _m, event_dict: event_dict
        return make_structlog_processor(self._log_buffer, stream=stream)

    def set_phase(self, phase: str) -> bool:
        """Update the run's execution phase (e.g. 'compiling', 'training')."""
        return self.summary(phase=str(phase))

    @property
    def stop_requested(self) -> bool:
        """True once the monitor has asked this run to stop gracefully."""
        return self._stop_requested

    def should_stop(self) -> bool:
        """Alias for `stop_requested`."""
        return self._stop_requested

    def summary(self, **values) -> bool:
        """Merge fields into the run summary the dashboard shows."""
        if self.transport is None:
            return False
        reply = self.transport.post_json(
            self._base + "/ingest/heartbeat",
            wire.heartbeat_body(self.settings.run, values))
        if reply.ok:
            self._check_stop(reply)
        return reply.ok

    def progress(self, name: str, current: float,
                 total: float | None = None, *, label: str = "",
                 unit: str = "", status: str = "running",
                 detail: str = "") -> bool:
        """Update a named custom progress bar for this run."""
        if self.transport is None:
            return False
        import time as _time
        payload = {
            "run": self.settings.run,
            "name": str(name),
            "current": float(current),
            "total": float(total) if total is not None else None,
            "label": str(label or name),
            "unit": str(unit),
            "status": str(status or "running"),
            "detail": str(detail),
            "ts": _time.time(),
        }
        reply = self.transport.post_json(
            self._base + "/ingest/progress", payload)
        if reply.status == 404:
            item = dict(payload)
            item.pop("run", None)
            item["updated_at"] = item.pop("ts")
            return self.summary(progress={payload["name"]: item})
        if reply.ok:
            self._check_stop(reply)
        return reply.ok

    def get_progress(self) -> dict:
        """Fetch the run's current progress bars from the server."""
        if self.transport is None:
            return {}
        reply = self.transport.get_json(
            f"{self._base}/runs/{self.settings.run}/progress")
        return reply.json() if reply.ok else {}

    def tqdm(self, iterable=None, *, name: str | None = None,
             desc: str = "", total: float | None = None,
             unit: str = "it", initial: float = 0,
             mininterval: float = 1.0, local_tqdm: bool = True,
             **tqdm_kwargs):
        """Return a `tqdm`-compatible progress bar mirrored to STM."""
        from .progress import ProgressBar
        return ProgressBar(
            iterable,
            run=self,
            name=name,
            desc=desc,
            total=total,
            unit=unit,
            initial=initial,
            mininterval=mininterval,
            local_tqdm=local_tqdm,
            **tqdm_kwargs,
        )

    def sync(self) -> bool:
        """Flush queued metrics and logs now. True if the queue emptied."""
        ok = True
        if self._log_buffer is not None:
            self._log_buffer.flush_partials()
        if self._log_shipper is not None:
            ok = self._log_shipper.flush() and ok
        if self.writer is None:
            return False if self._log_shipper is None else ok
        return self.writer.flush() and ok

    @property
    def pending(self) -> int:
        """Points still waiting to be accepted by the server."""
        return self.writer.pending if self.writer is not None else 0

    def finish(self, state: str = "finished") -> bool:
        """Send what is queued, record the final state, and stop.

        The state goes in the heartbeat's own field, not in `data`, which is
        what moves the run row out of `running`. Returns True when no points
        are left for a later replay; `False` means they are on the spool and
        the next run with the same key will send them.
        """
        if not self._closed:
            for target, handler in self._attached_handlers:
                try:
                    target.removeHandler(handler)
                except Exception:  # noqa: BLE001
                    pass
            self._attached_handlers.clear()
            if self._telemetry is not None:
                self._telemetry.stop()
            if self._log_capture is not None:
                self._log_capture.stop()
            self.sync()
            if self.transport is not None:
                reply = self.transport.post_json(
                    self._base + "/ingest/heartbeat",
                    wire.heartbeat_body(self.settings.run, {}, state))
                if reply.ok:
                    self._check_stop(reply)
            self._closed = True
            if self._log_shipper is not None:
                self._log_shipper.stop()
            if self.writer is not None:
                self.writer.stop()
            if self.transport is not None:
                self.transport.close()
        return self.writer is None or self.writer.pending == 0

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # A training step that raised ends the run as failed, which is what
        # the operator needs to see on the run page.
        self.finish("failed" if exc_type else "finished")

    # ---------------------------------------------------------------- media
    def log_image(self, key: str, path: str, step: float = 0) -> bool:
        return self._upload(key, path, step)

    def log_structure(self, path: str, key: str = "structure",
                      step: float = 0) -> bool:
        """Upload a PDB or mmCIF; the run page renders it in Mol*."""
        return self._upload(key, path, step)

    def log_model(self, path: str, key: str = "model",
                  step: float = 0) -> bool:
        """Upload a mesh (glTF/GLB, OBJ, STL, PLY) for the model panel."""
        return self._upload(key, path, step)

    # -------------------------------------------------------------- linkage
    def log_artifact(self, name: str, path: str | None = None, *,
                     uri: str = "", kind: str = "file",
                     role: str = "output") -> bool:
        """Register an input or output of this run in the project registry."""
        if self.transport is None:
            return False
        query = {"name": name, "kind": kind, "run": self.settings.run,
                 "role": role}
        if path is None:
            return self._post(self._base + "/artifacts",
                              {**query, "uri": uri})
        info = self.transport.get_json(self._base + "/artifacts/storage")
        direct = bool(info.json().get("direct")) if info.ok else False
        if direct and self._upload_direct(path, query):
            return True
        if self._upload_chunked(path, query):
            return True
        reply = self.transport.post_file(self._base + "/artifacts/upload",
                                         path, mime_for(path), query)
        return reply.ok

    def _upload_direct(self, path: str, query: dict) -> bool:
        try:
            size = os.path.getsize(path)
        except OSError:
            return False
        mime = mime_for(path)
        signed = self.transport.post_json(
            self._base + "/artifacts/presign",
            {"filename": os.path.basename(path), "mime": mime})
        data = signed.json() if signed.ok else {}
        upload = data.get("upload") or {}
        if not upload.get("url"):
            return False
        sent = self.transport.put_file_url(
            str(upload["url"]), path, mime, upload.get("headers") or {})
        if not sent.ok:
            return False
        return self._post(self._base + "/artifacts", {
            **query, "uri": data.get("uri", ""), "size": size,
            "meta": {"mime": mime}})

    def _upload_chunked(self, path: str, query: dict) -> bool:
        try:
            size = os.path.getsize(path)
        except OSError:
            return False
        mime = mime_for(path)
        start = self.transport.post_json(
            self._base + "/artifacts/uploads",
            {"filename": os.path.basename(path), "mime": mime, "size": size})
        data = start.json() if start.ok else {}
        upload_id = str(data.get("id") or "")
        if not upload_id:
            return False
        chunk = max(1, int(data.get("chunk_size") or (16 << 20)))
        base = f"{self._base}/artifacts/uploads/{upload_id}"
        offset = 0
        rewind = 0
        done = False
        try:
            with open(path, "rb") as handle:
                while True:
                    block = handle.read(chunk)
                    if not block:
                        break
                    reply = self.transport.put_bytes(
                        base, block, {"offset": offset})
                    if reply.status == 409:
                        body = reply.json()
                        received = body.get("received")
                        if received is None \
                                and isinstance(body.get("detail"), dict):
                            received = body["detail"].get("received")
                        if isinstance(received, int) and rewind < 3 \
                                and offset <= received <= offset + len(block):
                            rewind += 1
                            handle.seek(received)
                            offset = received
                            continue
                    if not reply.ok:
                        return False
                    offset += len(block)
            finish = self.transport.post_json(
                base + "/finish", {**query, "meta": {"mime": mime}})
            done = finish.ok
            return done
        finally:
            if not done:
                self.transport.delete(base)

    def upload_files(self, files: dict[str, str],
                     overwrite: bool = True) -> bool:
        """Copy local files into the project workspace.

        Keys are destinations relative to the workspace root (for example
        `runs/2026-01-02/events.log`), values are local paths. This is how a
        remote trainer leaves its logdir where the project's source watcher
        and the importers can read it.
        """
        if self.transport is None or not files:
            return False
        reply = self.transport.post_files(self._base + "/files/upload",
                                          files, overwrite)
        return reply.ok

    def import_path(self, importer: str, path: str,
                    run: str | None = None) -> bool:
        """Run a workspace importer (`tensorboard`, `visualdl`, ...).

        `path` is workspace-relative; `run` names the run the importer
        creates or appends to.
        """
        if self.transport is None:
            return False
        body = {"importer": importer, "path": path}
        if run:
            body["run"] = run
        return self._post(self._base + "/files/import", body)

    def log_dataset(self, name: str, path: str = "", *, note: str = "",
                    description: str = "", stats: dict | None = None,
                    external_uri: str = "") -> bool:
        """Register a directory or external URI as a dataset version.

        The manifest records each file's relative path, sha256 and size.
        Registering identical contents twice returns the existing version,
        so a retried job does not grow the list. Nothing is uploaded.
        """
        if self.transport is None:
            return False
        manifest = _manifest(path) if path else []
        if not manifest and not external_uri:
            return False
        made = self._send_json(self._base + "/datasets",
                               {"name": name, "description": description})
        if not made or not made.get("id"):
            return False
        body: dict = {"manifest": manifest, "note": note}
        if stats:
            body["stats"] = stats
        if external_uri:
            body["external_uri"] = external_uri
        out = self._send_json(
            f"{self._base}/datasets/{made['id']}/versions", body)
        return out is not None

    # -------------------------------------------------------------- private
    def _open(self) -> None:
        # Register the run (and its tags, if any) up front so it is visible
        # before the first flushed batch. An empty config is omitted rather
        # than sent as `{}`, which would erase what a previous session or the
        # harvest recorded.
        if self.transport is None:
            return
        self._post(self._base + "/runs", wire.run_body(
            self.settings.run, self.settings.display_name,
            self._config or None, tags=self.settings.tags or None))

    def _upload(self, key: str, path: str, step: float) -> bool:
        if self.transport is None:
            return False
        reply = self.transport.post_file(
            self._base + "/ingest/media", path, mime_for(path),
            {"run": self.settings.run, "key": key, "step": float(step)})
        return reply.ok

    def _post(self, path: str, body: dict) -> bool:
        return self.transport.post_json(path, body).ok

    def _send_json(self, path: str, body: dict) -> dict | None:
        reply = self.transport.post_json(path, body)
        return reply.json() if reply.ok else None

    def _mark_stop(self) -> None:
        self._stop_requested = True

    def _check_stop(self, reply) -> None:
        data = reply.json()
        if data.get("action") == "stop" or data.get("stop") is True:
            self._stop_requested = True

    def _at_exit(self) -> None:
        if self._closed:
            return
        try:
            if self._log_capture is not None:
                self._log_capture.stop()
            self.sync()
        except Exception:  # noqa: BLE001 - an exit hook must not raise
            pass


def _manifest(root: str, cap: int = 50000) -> list[dict]:
    out: list[dict] = []
    for parent, dirs, files in os.walk(root):
        dirs.sort()
        for filename in sorted(files):
            full = os.path.join(parent, filename)
            try:
                digest = hashlib.sha256()
                with open(full, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                size = os.path.getsize(full)
            except OSError:
                continue
            relative = os.path.relpath(full, root).replace(os.sep, "/")
            out.append({"path": relative, "sha256": digest.hexdigest(),
                        "size": size})
            if len(out) >= cap:
                # The server refuses a larger manifest, so a version built
                # from a capped list looks complete but is not. Say so rather
                # than register a partial dataset silently.
                warnings.warn(
                    f"dataset manifest capped at {cap} files; this version "
                    "does not cover the whole directory",
                    RuntimeWarning, stacklevel=2)
                return out
    return out
