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
import random
import time
from dataclasses import dataclass, field

import httpx

from . import wire

USER_AGENT = "training-monitor-client/0.1.0"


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
              params: dict | None, headers: dict | None) -> Reply:
        try:
            resp = self._client.request(
                method, path, content=content, params=params,
                headers={**self._headers, **(headers or {})})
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
        self.backoff = backoff or Backoff()
        self._headers = {"Authorization": f"Bearer {token}",
                         "User-Agent": USER_AGENT}
        self._own = client is None
        self._client = client or httpx.AsyncClient(base_url=server,
                                                   timeout=timeout)

    async def post_json(self, path: str, body: dict) -> Reply:
        return await self._send("POST", path,
                                content=json.dumps(body).encode("utf-8"),
                                headers={"Content-Type": "application/json"})

    async def post_bytes(self, path: str, data: bytes, content_type: str,
                         params: dict | None = None) -> Reply:
        return await self._send("POST", path, content=data, params=params,
                                headers={"Content-Type": content_type})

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
                    params: dict | None, headers: dict | None) -> Reply:
        try:
            resp = await self._client.request(
                method, path, content=content, params=params,
                headers={**self._headers, **(headers or {})})
        except (httpx.HTTPError, OSError, ValueError):
            return Reply()
        return Reply(status=resp.status_code, body=resp.content,
                     headers={key.lower(): value
                              for key, value in resp.headers.items()})

    async def aclose(self) -> None:
        if self._own:
            await self._client.aclose()
