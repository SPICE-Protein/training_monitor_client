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

    def start(self) -> None:
        pending = self.spool.load()
        kept = self.spool.trim(pending)
        if len(kept) != len(pending):
            self.spool.save(kept)
        self._pending = kept
        self._task = asyncio.create_task(self._loop(),
                                         name=f"spice-monitor-{self.run}")

    def submit(self, points: list[dict]) -> None:
        if not points:
            return
        self._pending.extend(points)
        self.spool.append(points)
        if len(self._pending) > 4096:
            self._pending = self.spool.trim(self._pending)
            self.spool.save(self._pending)
        self._wake.set()

    async def flush(self) -> bool:
        if self.sender is None:
            return False
        while self._pending:
            batch = self._pending[:500]
            reply = await self.sender.post_json(
                self.path, wire.metrics_body(self.run, batch))
            if not reply.ok:
                return False
            del self._pending[:len(batch)]
            self.spool.save(self._pending)
        return True

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._task is not None:
            await self._task
            self._task = None

    async def _loop(self) -> None:
        while not self._stopping:
            try:
                await asyncio.wait_for(self._wake.wait(),
                                       timeout=self.flush_seconds)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            await self.flush()
        await self.flush()


class AsyncRun:
    def __init__(self, settings: Settings, transport: AsyncTransport | None,
                 writer: _AsyncWriter | None):
        self.settings = settings
        self._base = f"/api/v1/projects/{settings.project}"
        self.transport = transport
        self.writer = writer
        self._config = dict(settings.config)
        self._closed = False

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
            writer.start()
        run = cls(settings, transport, writer)
        await run._open()
        return run

    # ---------------------------------------------------------------- write
    async def log(self, step: float, metrics: dict | None = None,
                  **values) -> None:
        if self._closed or self.writer is None:
            return
        payload = dict(metrics or {})
        payload.update(values)
        self.writer.submit(wire.points(step, payload))

    async def log_config(self, config: dict, merge: bool = True) -> bool:
        if not isinstance(config, dict) or self.transport is None:
            return False
        updated = dict(self._config) if merge else {}
        updated.update(config)
        reply = await self.transport.post_json(
            self._base + "/runs",
            wire.run_body(self.settings.run, self.settings.display_name, updated))
        if reply.ok:
            self._config = updated
        return reply.ok

    async def summary(self, **values) -> bool:
        if self.transport is None:
            return False
        reply = await self.transport.post_json(
            self._base + "/ingest/heartbeat",
            wire.heartbeat_body(self.settings.run, values))
        return reply.ok

    async def sync(self) -> bool:
        if self.writer is None:
            return False
        return await self.writer.flush()

    async def finish(self, state: str = "finished") -> None:
        if self._closed:
            return
        self._closed = True
        if self.writer is not None:
            await self.writer.flush()
        if self.transport is not None:
            await self.transport.post_json(
                self._base + "/ingest/heartbeat",
                wire.heartbeat_body(self.settings.run, {}, state))
        if self.writer is not None:
            await self.writer.stop()
        if self.transport is not None:
            await self.transport.aclose()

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
        data = await asyncio.to_thread(_read, path)
        if data is None:
            return False
        reply = await self.transport.post_bytes(
            self._base + "/artifacts/upload", data, mime_for(path), query)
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

    async def __aexit__(self, *exc) -> None:
        await self.finish()

    # -------------------------------------------------------------- private
    async def _open(self) -> None:
        # An empty config would replace the one the run already has; see Run.
        if self.transport is None or not self._config:
            return
        await self.transport.post_json(
            self._base + "/runs",
            wire.run_body(self.settings.run, self.settings.display_name,
                          self._config))

    async def _upload(self, key: str, path: str, step: float) -> bool:
        if self.transport is None:
            return False
        data = await asyncio.to_thread(_read, path)
        if data is None:
            return False
        reply = await self.transport.post_bytes(
            self._base + "/ingest/media", data, mime_for(path),
            {"run": self.settings.run, "key": key, "step": float(step)})
        return reply.ok


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None
