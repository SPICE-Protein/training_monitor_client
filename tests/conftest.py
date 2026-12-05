# SPDX-License-Identifier: AGPL-3.0-or-later

import json

import pytest

from training_monitor_client.settings import Settings
from training_monitor_client.transport import Reply


class Sender:
    """Stands in for the transport: records calls, plays canned statuses."""

    def __init__(self, status: int = 200, fail: dict | None = None):
        self.status = status
        self.fail = fail or {}
        self.calls: list[tuple[str, dict, dict]] = []
        self.closed = False

    def _reply(self, path: str, body: dict | None = None) -> Reply:
        for fragment, status in self.fail.items():
            if fragment in path:
                return Reply(status=status)
        if path.endswith("/datasets"):
            return Reply(status=201, body=json.dumps({"id": "d1"}).encode())
        return Reply(status=self.status,
                     body=json.dumps(body or {}).encode())

    def post_json(self, path: str, body: dict) -> Reply:
        self.calls.append((path, body, {}))
        return self._reply(path, body)

    def post_bytes(self, path: str, data: bytes, content_type: str,
                   params: dict | None = None) -> Reply:
        self.calls.append((path, {"content_type": content_type,
                                  "params": params, "size": len(data)}, {}))
        return self._reply(path)

    def post_file(self, path: str, file_path: str, content_type: str,
                  params: dict | None = None) -> Reply:
        try:
            with open(file_path, "rb") as handle:
                size = len(handle.read())
        except OSError:
            return Reply()
        self.calls.append((path, {"content_type": content_type,
                                  "params": params, "size": size,
                                  "file": file_path}, {}))
        return self._reply(path)

    def post_files(self, path: str, files: dict[str, str],
                   overwrite: bool = True) -> Reply:
        sizes = {}
        for destination, local in files.items():
            with open(local, "rb") as handle:
                sizes[destination] = len(handle.read())
        self.calls.append((path, {"files": sizes, "overwrite": overwrite}, {}))
        return self._reply(path)

    def get_json(self, path: str, params: dict | None = None) -> Reply:
        self.calls.append((path, params or {}, {}))
        return self._reply(path)

    def close(self) -> None:
        self.closed = True

    def paths(self) -> list[str]:
        return [call[0] for call in self.calls]


class AsyncSender(Sender):
    async def post_json(self, path: str, body: dict) -> Reply:
        return Sender.post_json(self, path, body)

    async def post_bytes(self, path: str, data: bytes, content_type: str,
                         params: dict | None = None) -> Reply:
        return Sender.post_bytes(self, path, data, content_type, params)

    async def post_file(self, path: str, file_path: str, content_type: str,
                        params: dict | None = None) -> Reply:
        return Sender.post_file(self, path, file_path, content_type, params)

    async def get_json(self, path: str, params: dict | None = None) -> Reply:
        return Sender.get_json(self, path, params)

    async def aclose(self) -> None:
        self.closed = True


def make_settings(tmp_path, **overrides) -> Settings:
    """A settings object that never reads the environment and never flushes
    on its own; tests drive `sync()` themselves."""
    values = dict(server="https://m.example", token="t", project="p", run="r",
                  name="r", spool_dir=str(tmp_path / "spool"),
                  flush_seconds=60.0, timeout=1.0, retries=1)
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)
