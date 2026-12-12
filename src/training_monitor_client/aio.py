# SPDX-License-Identifier: AGPL-3.0-or-later

"""The asyncio run handle.

Same wire format and the same spool as the sync client, but the work runs on
one task instead of a thread: `log` puts points on the in-memory queue, a
worker drains them every `flush_seconds`, and file reads in the media calls
go through `asyncio.to_thread` so a slow disk does not stall other tasks.

Use this inside an async training loop. A Keras `fit` callback is synchronous
and should keep using the sync client.
"""
from __future__ import annotations

import asyncio

from . import wire
from .logs import LogBuffer, LogCapture
from .media import mime_for
from .run import _manifest
from .settings import Settings
from .spool import Spool
from .transport import AsyncTransport


class _AsyncWriter:
    def __init__(self, sender, project: str, run: str, spool: Spool,
                 flush_seconds: float):
        self.sender = sender
        self.run = run
        self.spool = spool
        self.flush_seconds = max(0.2, float(flush_seconds))
        self.path = f"/api/v1/projects/{project}/ingest/metrics"
        self._pending: list[dict] = []
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._stopping = False
        # `finish` flushes while the background task may be in its own flush.
        # Without this, both read the same batch and each deletes it, so the
        # batch after it vanishes.
        self._flushing = asyncio.Lock()
        # Spool reads and writes go to a worker thread; this keeps a submit
        # from appending underneath a save that is already running.
        self._spool_lock = asyncio.Lock()

    async def start(self) -> None:
        pending = await asyncio.to_thread(self.spool.load)
        kept = self.spool.trim(pending)
        if len(kept) != len(pending):
            await asyncio.to_thread(self.spool.save, kept)
        self._pending = kept
        self._task = asyncio.create_task(self._loop(),
                                         name=f"spice-monitor-{self.run}")

    async def submit(self, points: list[dict]) -> None:
        if not points:
            return
        self._pending.extend(points)
        overflow = len(self._pending) > 4096
        if overflow:
            self._pending = self.spool.trim(self._pending)
        async with self._spool_lock:
            if overflow:
                await asyncio.to_thread(self.spool.save,
                                        list(self._pending))
            else:
                await asyncio.to_thread(self.spool.append, points)
        self._wake.set()

    @property
    def pending(self) -> int:
        return len(self._pending)

    async def flush(self) -> bool:
        if self.sender is None:
            return False
        async with self._flushing:
            while self._pending:
                batch = self._pending[:500]
                reply = await self.sender.post_json(
                    self.path, wire.metrics_body(self.run, batch))
                if not reply.ok:
                    return False
                async with self._spool_lock:
                    del self._pending[:len(batch)]
                    snapshot = list(self._pending)
                    await asyncio.to_thread(self.spool.save, snapshot)
        return True

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._task is not None:
            await self._task
            self._task = None

    async def _loop(self) -> None:
        # A payload bug must not kill the only task that uploads; the points
        # stay on the spool and the next tick tries again.
        while not self._stopping:
            try:
                await asyncio.wait_for(self._wake.wait(),
                                       timeout=self.flush_seconds)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            try:
                await self.flush()
            except Exception:  # noqa: BLE001 - retried on the next tick
                pass
        try:
            await self.flush()
        except Exception:  # noqa: BLE001 - the spool keeps the points
            pass


class AsyncRun:
    def __init__(self, settings: Settings, transport: AsyncTransport | None,
                 writer: _AsyncWriter | None):
        self.settings = settings
        self._base = f"/api/v1/projects/{settings.project}"
        self.transport = transport
        self.writer = writer
        self._config = dict(settings.config)
        self._closed = False
        self._stop_requested = False
        self._log_buffer: LogBuffer | None = None
        self._log_capture: LogCapture | None = None
        if not settings.disabled and settings.capture_logs:
            self._log_buffer = LogBuffer()
            self._log_capture = LogCapture(self._log_buffer)

    @classmethod
    async def create(cls, settings: Settings,
                     sender: AsyncTransport | None = None) -> "AsyncRun":
        transport = None if settings.disabled else sender
        writer = None
        if transport is None and settings.online and not settings.disabled:
            transport = AsyncTransport(
                settings.server, settings.token, timeout=settings.timeout,
                retries=settings.retries)
        if not settings.disabled:
            writer = _AsyncWriter(
                transport, settings.project, settings.run,
                Spool(settings.spool_path, settings.spool_bytes),
                settings.flush_seconds)
        run = cls(settings, transport, writer)
        await run._open()
        if writer is not None:
            await writer.start()
        if run._log_capture is not None:
            run._log_capture.start()
        return run

    # ---------------------------------------------------------------- write
    async def log(self, step: float, metrics: dict | None = None,
                  **values) -> None:
        if self._closed or self.writer is None:
            return
        payload = dict(metrics or {})
        payload.update(values)
        await self.writer.submit(wire.points(step, payload))

    async def log_config(self, config: dict, merge: bool = True) -> bool:
        if not isinstance(config, dict) or self.transport is None:
            return False
        updated = dict(self._config) if merge else {}
        updated.update(config)
        reply = await self.transport.post_json(
            self._base + "/runs",
            wire.run_body(self.settings.run, self.settings.display_name, updated,
                          tags=self.settings.tags or None))
        if reply.ok:
            self._config = updated
        return reply.ok

    async def log_line(self, msg: str, *, level: str = "INFO",
                       stream: str = "log") -> None:
        if self._closed or self._log_buffer is None:
            return
        self._log_buffer.append_line(msg, stream=stream, level=level)

    async def set_phase(self, phase: str) -> bool:
        return await self.summary(phase=str(phase))

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    def should_stop(self) -> bool:
        return self._stop_requested

    async def summary(self, **values) -> bool:
        if self.transport is None:
            return False
        reply = await self.transport.post_json(
            self._base + "/ingest/heartbeat",
            wire.heartbeat_body(self.settings.run, values))
        if reply.ok:
            data = reply.json()
            if data.get("action") == "stop" or data.get("stop") is True:
                self._stop_requested = True
        return reply.ok

    async def sync(self) -> bool:
        if self._log_buffer is not None and self.transport is not None:
            self._log_buffer.flush_partials()
            while True:
                batch = self._log_buffer.take(100)
                if not batch:
                    break
                reply = await self.transport.post_json(
                    self._base + "/ingest/logs",
                    wire.logs_body(self.settings.run, batch))
                if not reply.ok:
                    break
                self._log_buffer.ack(len(batch))
                data = reply.json()
                if data.get("action") == "stop" or data.get("stop") is True:
                    self._stop_requested = True
        if self.writer is None:
            return False
        return await self.writer.flush()

    @property
    def pending(self) -> int:
        """Points still waiting to be accepted by the server."""
        return self.writer.pending if self.writer is not None else 0

    async def finish(self, state: str = "finished") -> bool:
        """Send the final state and stop. True when nothing is left to replay."""
        if not self._closed:
            self._closed = True
            if self._log_capture is not None:
                self._log_capture.stop()
            await self.sync()
            if self.transport is not None:
                reply = await self.transport.post_json(
                    self._base + "/ingest/heartbeat",
                    wire.heartbeat_body(self.settings.run, {}, state))
                if reply.ok:
                    data = reply.json()
                    if data.get("action") == "stop" or data.get("stop") is True:
                        self._stop_requested = True
            if self.writer is not None:
                await self.writer.stop()
            if self.transport is not None:
                await self.transport.aclose()
        return self.writer is None or self.writer.pending == 0

    # ---------------------------------------------------------------- media
    async def log_image(self, key: str, path: str, step: float = 0) -> bool:
        return await self._upload(key, path, step)

    async def log_structure(self, path: str, key: str = "structure",
                            step: float = 0) -> bool:
        return await self._upload(key, path, step)

    async def log_model(self, path: str, key: str = "model",
                        step: float = 0) -> bool:
        return await self._upload(key, path, step)

    async def log_artifact(self, name: str, path: str | None = None, *,
                           uri: str = "", kind: str = "file",
                           role: str = "output") -> bool:
        if self.transport is None:
            return False
        query = {"name": name, "kind": kind, "run": self.settings.run,
                 "role": role}
        if path is None:
            reply = await self.transport.post_json(
                self._base + "/artifacts", {**query, "uri": uri})
            return reply.ok
        reply = await self.transport.post_file(
            self._base + "/artifacts/upload", path, mime_for(path), query)
        return reply.ok

    async def upload_files(self, files: dict[str, str],
                           overwrite: bool = True) -> bool:
        """Copy local files into the project workspace (see Run)."""
        if self.transport is None or not files:
            return False
        reply = await self.transport.post_files(
            self._base + "/files/upload", files, overwrite)
        return reply.ok

    async def import_path(self, importer: str, path: str,
                          run: str | None = None) -> bool:
        """Run a workspace importer against `path` (see Run)."""
        if self.transport is None:
            return False
        body = {"importer": importer, "path": path}
        if run:
            body["run"] = run
        reply = await self.transport.post_json(
            self._base + "/files/import", body)
        return reply.ok

    async def log_dataset(self, name: str, path: str, *, note: str = "",
                          description: str = "") -> bool:
        if self.transport is None:
            return False
        manifest = await asyncio.to_thread(_manifest, path)
        if not manifest:
            return False
        made = await self.transport.post_json(
            self._base + "/datasets",
            {"name": name, "description": description})
        if not made.ok:
            return False
        dataset_id = made.json().get("id")
        if not dataset_id:
            return False
        reply = await self.transport.post_json(
            f"{self._base}/datasets/{dataset_id}/versions",
            {"manifest": manifest, "note": note})
        return reply.ok

    # --------------------------------------------------------------- hooks
    async def __aenter__(self) -> "AsyncRun":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.finish("failed" if exc_type else "finished")

    # -------------------------------------------------------------- private
    async def _open(self) -> None:
        # Register up front so the run and its tags exist before the first
        # flushed batch. An empty config is omitted, not sent as `{}`; see Run.
        if self.transport is None:
            return
        await self.transport.post_json(
            self._base + "/runs",
            wire.run_body(self.settings.run, self.settings.display_name,
                          self._config or None,
                          tags=self.settings.tags or None))

    async def _upload(self, key: str, path: str, step: float) -> bool:
        if self.transport is None:
            return False
        reply = await self.transport.post_file(
            self._base + "/ingest/media", path, mime_for(path),
            {"run": self.settings.run, "key": key, "step": float(step)})
        return reply.ok
