# SPDX-License-Identifier: AGPL-3.0-or-later

"""HTTP with the retry policy the monitor expects.

Everything here returns a `Reply` instead of raising. A training loop that
loses a metric is fine; a training loop that dies because the monitor
restarted is not, so the transport never raises on network errors.

The sync and async classes share `Backoff` and `Reply` and differ only in the
call and the sleep. That keeps one policy, tested once.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field

import httpx

from . import wire
from .media import mime_for
from .version import __version__

USER_AGENT = f"training-monitor-client/{__version__}"


def upload_timeout(size: int, base: float = 60.0) -> float:
    """How long to wait for the server after announcing a body of `size`.

    The server receives and hashes the whole body before answering, so a
    checkpoint takes far longer than a JSON call. One second per MiB
    tolerates a link running at 1 MiB/s; the floor keeps small uploads on a
    sane budget. Without this, a large file hits the ordinary read timeout,
    is retried, and the server receives it again.
    """
    return max(base, 60.0, size / (1 << 20))


@dataclass
class Reply:
    """The outcome of one request after retries."""

    status: int = 0
    body: bytes = b""
    headers: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> dict:
        try:
            return json.loads(self.body.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            return {}


class Backoff:
    """Exponential delays with jitter, and the decision to try again.

    The first delay is `base`; each further attempt doubles it, capped at
    `cap`. Jitter is ±25%, enough to keep several kernels that lost the same
    server from retrying in lockstep.
    """

    def __init__(self, base: float = 0.5, cap: float = 30.0):
        self.base = base
        self.cap = cap

    def delay(self, attempt: int, hint: float | None = None) -> float:
        if hint is not None:
            return hint
        wait = min(self.cap, self.base * (2 ** attempt))
        return wait * random.uniform(0.75, 1.25)

    @staticmethod
    def again(verdict: str, attempt: int, retries: int) -> bool:
        return verdict == "retry" and attempt < retries


class SyncTransport:
    """Blocking HTTP for the sync client and for the writer thread."""

    def __init__(self, server: str, token: str, *, timeout: float = 10.0,
                 retries: int = 4, backoff: Backoff | None = None,
                 client: httpx.Client | None = None):
        self.retries = max(0, int(retries))
        self.timeout = timeout
        self.backoff = backoff or Backoff()
        self._headers = {"Authorization": f"Bearer {token}",
                         "User-Agent": USER_AGENT}
        self._own = client is None
        self._client = client or httpx.Client(base_url=server,
                                              timeout=timeout)

    # ---------------------------------------------------------------- verbs
    def post_json(self, path: str, body: dict) -> Reply:
        return self._send("POST", path, content=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"})

    def post_bytes(self, path: str, data: bytes, content_type: str,
                   params: dict | None = None) -> Reply:
        return self._send("POST", path, content=data, params=params,
                          headers={"Content-Type": content_type})

    def put_bytes(self, path: str, data: bytes,
                  params: dict | None = None) -> Reply:
        return self._send("PUT", path, content=data, params=params,
                          headers={"Content-Type": "application/octet-stream"})

    def put_file_url(self, url: str, file_path: str, content_type: str = "",
                     headers: dict | None = None) -> Reply:
        try:
            size = os.path.getsize(file_path)
        except OSError:
            return Reply()
        merged = dict(headers or {})
        if content_type:
            merged.setdefault("Content-Type", content_type)
        merged["Content-Length"] = str(size)
        timeout = upload_timeout(size, self.timeout)
        try:
            with open(file_path, "rb") as handle:
                res = httpx.put(url, content=handle, headers=merged, timeout=timeout)
                return Reply(res.status_code, res.content,
                             {k.lower(): v for k, v in res.headers.items()})
        except (httpx.HTTPError, OSError):
            return Reply()

    def post_file(self, path: str, file_path: str, content_type: str,
                  params: dict | None = None) -> Reply:
        """Upload a file without reading it into memory.

        The file is reopened for every attempt: a consumed file object
        cannot be sent twice, and the body is the one thing here that can
        be arbitrarily large. Content-Length is set from the size so the
        server can refuse an oversized upload before reading it.
        """
        try:
            size = os.path.getsize(file_path)
        except OSError:
            return Reply()
        reply = Reply()
        headers = {"Content-Type": content_type,
                   "Content-Length": str(size)}
        timeout = upload_timeout(size, self.timeout)
        for attempt in range(self.retries + 1):
            try:
                with open(file_path, "rb") as handle:
                    reply = self._once("POST", path, handle, params, headers,
                                       timeout=timeout)
            except OSError:
                return Reply()
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            time.sleep(self.backoff.delay(attempt,
                                          wire.retry_after(reply.headers)))
        return reply

    def post_files(self, path: str, files: dict[str, str],
                   overwrite: bool = True) -> Reply:
        """Upload several files in one multipart request.

        Keys are workspace-relative destinations, values are local paths.
        The bodies are read up front: these are logs, not checkpoints, and a
        bytes body is the one form every retry and test transport handles.
        """
        if not files:
            return Reply()
        payload = [("overwrite", (None, "true" if overwrite else "false"))]
        payload += [("paths", (None, destination)) for destination in files]
        total = 0
        for destination, local in files.items():
            body = _read_bytes(local)
            if body is None:
                return Reply()
            total += len(body)
            payload.append(("files", (os.path.basename(local), body,
                                      mime_for(local))))
        timeout = httpx.Timeout(self.timeout,
                                read=upload_timeout(total, self.timeout))
        reply = Reply()
        for attempt in range(self.retries + 1):
            try:
                response = self._client.post(path, files=payload,
                                             headers=self._headers,
                                             timeout=timeout)
            except (httpx.HTTPError, OSError, ValueError):
                reply = Reply()
            else:
                reply = Reply(status=response.status_code,
                              body=response.content,
                              headers={key.lower(): value for key, value
                                       in response.headers.items()})
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            time.sleep(self.backoff.delay(attempt,
                                          wire.retry_after(reply.headers)))
        return reply

    def get_json(self, path: str, params: dict | None = None) -> Reply:
        return self._send("GET", path, params=params)

    # -------------------------------------------------------------- private
    def _send(self, method: str, path: str, *, content: bytes | None = None,
              params: dict | None = None,
              headers: dict | None = None) -> Reply:
        reply = Reply()
        for attempt in range(self.retries + 1):
            reply = self._once(method, path, content, params, headers)
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            time.sleep(self.backoff.delay(attempt,
                                          wire.retry_after(reply.headers)))
        return reply

    def _once(self, method: str, path: str, content: bytes | None,
              params: dict | None, headers: dict | None,
              timeout: float | None = None) -> Reply:
        options = ({}
                   if timeout is None else
                   {"timeout": httpx.Timeout(self.timeout, read=timeout)})
        try:
            resp = self._client.request(
                method, path, content=content, params=params,
                headers={**self._headers, **(headers or {})}, **options)
        except (httpx.HTTPError, OSError, ValueError):
            return Reply()
        return Reply(status=resp.status_code, body=resp.content,
                     headers={key.lower(): value
                              for key, value in resp.headers.items()})

    def close(self) -> None:
        if self._own:
            self._client.close()


class AsyncTransport:
    """The same policy over `httpx.AsyncClient`."""

    def __init__(self, server: str, token: str, *, timeout: float = 10.0,
                 retries: int = 4, backoff: Backoff | None = None,
                 client: httpx.AsyncClient | None = None):
        self.retries = max(0, int(retries))
        self.timeout = timeout
        self.backoff = backoff or Backoff()
        self._headers = {"Authorization": f"Bearer {token}",
                         "User-Agent": USER_AGENT}
        self._own = client is None
        self._client = client or httpx.AsyncClient(base_url=server,
                                                   timeout=timeout)

    async def post_files(self, path: str, files: dict[str, str],
                         overwrite: bool = True) -> Reply:
        """Upload several small files as one multipart request.

        The bodies are read off the event loop; these are logs, not models,
        so holding them in memory for the request is the simpler trade.
        """
        if not files:
            return Reply()
        payload = [("overwrite", (None, "true" if overwrite else "false"))]
        payload += [("paths", (None, destination)) for destination in files]
        total = 0
        for destination, local in files.items():
            body = await asyncio.to_thread(_read_bytes, local)
            if body is None:
                return Reply()
            total += len(body)
            payload.append(("files", (os.path.basename(local), body,
                                      mime_for(local))))
        timeout = httpx.Timeout(self.timeout,
                                read=upload_timeout(total, self.timeout))
        reply = Reply()
        for attempt in range(self.retries + 1):
            try:
                response = await self._client.post(
                    path, files=payload, headers=self._headers,
                    timeout=timeout)
            except (httpx.HTTPError, OSError, ValueError):
                reply = Reply()
            else:
                reply = Reply(status=response.status_code,
                              body=response.content,
                              headers={key.lower(): value for key, value
                                       in response.headers.items()})
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            await asyncio.sleep(
                self.backoff.delay(attempt, wire.retry_after(reply.headers)))
        return reply

    async def post_json(self, path: str, body: dict) -> Reply:
        return await self._send("POST", path,
                                content=json.dumps(body).encode("utf-8"),
                                headers={"Content-Type": "application/json"})

    async def post_bytes(self, path: str, data: bytes, content_type: str,
                         params: dict | None = None) -> Reply:
        return await self._send("POST", path, content=data, params=params,
                                headers={"Content-Type": content_type})

    async def post_file(self, path: str, file_path: str, content_type: str,
                        params: dict | None = None) -> Reply:
        """Upload a file without blocking the loop while it is read."""
        try:
            size = await asyncio.to_thread(os.path.getsize, file_path)
        except OSError:
            return Reply()

        async def body():
            with open(file_path, "rb") as handle:
                while True:
                    block = await asyncio.to_thread(handle.read, 1 << 20)
                    if not block:
                        break
                    yield block

        headers = {"Content-Type": content_type,
                   "Content-Length": str(size)}
        timeout = upload_timeout(size, self.timeout)
        reply = Reply()
        for attempt in range(self.retries + 1):
            reply = await self._once("POST", path, body(), params, headers,
                                     timeout=timeout)
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            await asyncio.sleep(
                self.backoff.delay(attempt, wire.retry_after(reply.headers)))
        return reply

    async def get_json(self, path: str, params: dict | None = None) -> Reply:
        return await self._send("GET", path, params=params)

    async def _send(self, method: str, path: str, *,
                    content: bytes | None = None,
                    params: dict | None = None,
                    headers: dict | None = None) -> Reply:
        reply = Reply()
        for attempt in range(self.retries + 1):
            reply = await self._once(method, path, content, params, headers)
            if not Backoff.again(wire.classify(reply.status), attempt,
                                 self.retries):
                return reply
            await asyncio.sleep(
                self.backoff.delay(attempt, wire.retry_after(reply.headers)))
        return reply

    async def _once(self, method: str, path: str, content: bytes | None,
                    params: dict | None, headers: dict | None,
                    timeout: float | None = None) -> Reply:
        options = ({}
                   if timeout is None else
                   {"timeout": httpx.Timeout(self.timeout, read=timeout)})
        try:
            resp = await self._client.request(
                method, path, content=content, params=params,
                headers={**self._headers, **(headers or {})}, **options)
        except (httpx.HTTPError, OSError, ValueError):
            return Reply()
        return Reply(status=resp.status_code, body=resp.content,
                     headers={key.lower(): value
                              for key, value in resp.headers.items()})

    async def aclose(self) -> None:
        if self._own:
            await self._client.aclose()


def _read_bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None
