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
import os
import warnings

from . import wire
from .media import mime_for
from .settings import Settings
from .spool import Spool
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
        self.writer: Writer | None = None
        if not settings.disabled:
            self.writer = Writer(
                self.transport, settings.project, settings.run,
                Spool(settings.spool_path, settings.spool_bytes),
                settings.flush_seconds)
        self._open()
        if self.writer is not None:
            self.writer.start()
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

    def summary(self, **values) -> bool:
        """Merge fields into the run summary the dashboard shows."""
        if self.transport is None:
            return False
        return self._post(self._base + "/ingest/heartbeat",
                          wire.heartbeat_body(self.settings.run, values))

    def sync(self) -> bool:
        """Flush queued metrics now. True if the queue emptied."""
        if self.writer is None:
            return False
        return self.writer.flush()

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
            self.sync()
            if self.transport is not None:
                self._post(self._base + "/ingest/heartbeat",
                           wire.heartbeat_body(self.settings.run, {}, state))
            self._closed = True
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
        """Register an input or output of this run in the project registry.

        With `path` the bytes go to the server's blob store; with `uri` only
        the pointer is recorded. An input registered before training and an
        output after it fills in the lineage graph.
        """
        if self.transport is None:
            return False
        query = {"name": name, "kind": kind, "run": self.settings.run,
                 "role": role}
        if path is None:
            return self._post(self._base + "/artifacts",
                              {**query, "uri": uri})
        reply = self.transport.post_file(self._base + "/artifacts/upload",
                                         path, mime_for(path), query)
        return reply.ok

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

    def log_dataset(self, name: str, path: str, *, note: str = "",
                    description: str = "") -> bool:
        """Register a directory as a dataset version.

        The manifest records each file's relative path, sha256 and size.
        Registering identical contents twice returns the existing version,
        so a retried job does not grow the list. Nothing is uploaded.
        """
        if self.transport is None:
            return False
        manifest = _manifest(path)
        if not manifest:
            return False
        made = self._send_json(self._base + "/datasets",
                               {"name": name, "description": description})
        if not made or not made.get("id"):
            return False
        out = self._send_json(
            f"{self._base}/datasets/{made['id']}/versions",
            {"manifest": manifest, "note": note})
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

    def _at_exit(self) -> None:
        if self._closed:
            return
        try:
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
