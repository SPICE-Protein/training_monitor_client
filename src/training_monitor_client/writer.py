# SPDX-License-Identifier: AGPL-3.0-or-later

"""The thread that turns logged points into posts.

`Run.log` must never block a training step, so it does two cheap things:
append to an in-memory list under a lock, and append the same records to the
spool file. The thread wakes every `flush_seconds`, sends the oldest points
in batches, and only after a 2xx rewrites the spool without them.

Failure is not retried here beyond the transport's own retries: the points
stay at the head of the queue and go out on the next tick, which is exactly
the backoff a training process wants.
"""
from __future__ import annotations

import threading

from . import wire
from .spool import Spool

BATCH_POINTS = 500


class Writer:
    def __init__(self, sender, project: str, run: str, spool: Spool,
                 flush_seconds: float = 5.0, batch: int = BATCH_POINTS):
        self.sender = sender          # SyncTransport, or None when offline
        self.run = run
        self.spool = spool
        self.batch = max(1, int(batch))
        self.flush_seconds = max(0.2, float(flush_seconds))
        self.path = f"/api/v1/projects/{project}/ingest/metrics"
        self._lock = threading.Lock()
        self._flushing = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.sent = 0
        self.failed = 0

        pending = spool.load()
        kept = spool.trim(pending)
        if len(kept) != len(pending):
            spool.save(kept)
        self._pending: list[dict] = kept
        self._bytes = self._size(kept)

    # ------------------------------------------------------------- control
    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            # The transport never raises on network errors, but a bug in the
            # payload builder must not kill the only thread that uploads.
            while not self._stop.wait(self.flush_seconds):
                try:
                    self.flush()
                except Exception:  # noqa: BLE001 - the next tick retries
                    pass
            try:
                self.flush()
            except Exception:  # noqa: BLE001 - the spool keeps the points
                pass

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name=f"spice-monitor-{self.run}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None

    # ---------------------------------------------------------------- input
    def submit(self, points: list[dict]) -> None:
        if not points:
            return
        with self._lock:
            self._pending.extend(points)
            self.spool.append(points)
            self._bytes += self._size(points)
        if self._bytes > self.spool.limit_bytes:
            self._compact()

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    # --------------------------------------------------------------- output
    def flush(self) -> bool:
        """Send what is queued. False if a batch failed and stayed queued."""
        if self.sender is None:
            return False
        with self._flushing:
            while True:
                with self._lock:
                    batch = self._pending[:self.batch]
                if not batch:
                    return True
                reply = self.sender.post_json(
                    self.path, wire.metrics_body(self.run, batch))
                if not reply.ok:
                    self.failed += 1
                    return False
                with self._lock:
                    del self._pending[:len(batch)]
                    self._bytes = self._size(self._pending)
                    self.spool.save(self._pending)
                self.sent += len(batch)

    # -------------------------------------------------------------- private
    def _compact(self) -> None:
        with self._lock:
            kept = self.spool.trim(self._pending)
            self._pending = kept
            self._bytes = self._size(kept)
            self.spool.save(kept)

    @staticmethod
    def _size(records: list[dict]) -> int:
        # Rough is fine: the budget is 100 MiB and this only gates trimming.
        return sum(len(str(record)) + 16 for record in records)
