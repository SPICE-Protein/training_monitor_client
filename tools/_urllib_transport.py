# SPDX-License-Identifier: AGPL-3.0-or-later

"""The stdlib transport used by the generated single-file client.

This file is not imported on its own: `tools/bundle.py` appends it to the
package modules, where `classify`, `retry_after` and `USER_AGENT` already
exist. It keeps the package's retry policy without adding httpx to a kernel
that can only copy one file.
"""
import json
import os
import random
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request


def _multipart(fields, files):
    """Encode form fields and file parts without a third-party library.

    `fields` holds `(name, value)` text pairs; `files` holds
    `(name, filename, body, content_type)` tuples. The server reads `paths`
    and `files` in their own order, so sending every text field first keeps
    `paths[i]` aligned with `files[i]`.
    """
    boundary = "----spice" + secrets.token_hex(8)
    parts = []
    for name, value in fields:
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{name}"\r\n'
                     f"\r\n{value}\r\n".encode("utf-8"))
    for name, filename, body, content_type in files:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
            + body + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return boundary, b"".join(parts)


def _upload_timeout(size: int, base: float = 60.0) -> float:
    """A read timeout that scales with the body the server must hash.

    Mirrors `upload_timeout` in the package transport: one second per MiB,
    with a floor for small files. Without it a checkpoint hits the ordinary
    timeout and is sent again.
    """
    return max(base, 60.0, size / (1 << 20))


class Reply:
    """The outcome of one request after retries."""

    __slots__ = ("status", "body", "headers")

    def __init__(self, status: int = 0, body: bytes = b"", headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> dict:
        try:
            return json.loads(self.body.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            return {}


class Backoff:
    """Exponential delays with jitter; the same policy as the package."""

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
    """Blocking HTTP over urllib, with the package's retry policy."""

    def __init__(self, server: str, token: str, *, timeout: float = 10.0,
                 retries: int = 4, backoff: Backoff | None = None):
        self.server = server.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.backoff = backoff or Backoff()
        self._headers = {"Authorization": f"Bearer {token}",
                         "User-Agent": USER_AGENT}

    def post_json(self, path: str, body: dict) -> Reply:
        return self._send("POST", path,
                          data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"})

    def post_bytes(self, path: str, data: bytes, content_type: str,
                   params: dict | None = None) -> Reply:
        return self._send("POST", path, data=data, params=params,
                          headers={"Content-Type": content_type})

    def put_bytes(self, path: str, data: bytes,
                  params: dict | None = None) -> Reply:
        """PUT a body with the monitor's auth headers, used by chunked upload."""
        return self._send("PUT", path, data=data, params=params,
                          headers={"Content-Type": "application/octet-stream"})

    def post_file(self, path: str, file_path: str, content_type: str,
                  params: dict | None = None) -> Reply:
        # http.client reads a file-like body in blocks, so a checkpoint is
        # not copied into memory. The size is set from the file so the
        # server can refuse an oversized upload before reading it.
        try:
            size = os.path.getsize(file_path)
        except OSError:
            return Reply()
        return self._send(
            "POST", path, opener=lambda: open(file_path, "rb"), params=params,
            headers={"Content-Type": content_type,
                     "Content-Length": str(size)},
            timeout=_upload_timeout(size, self.timeout))

    def put_file_url(self, url: str, file_path: str, content_type: str = "",
                     headers: dict | None = None) -> Reply:
        """PUT a file to a signed URL that carries its own authorization."""
        try:
            size = os.path.getsize(file_path)
        except OSError:
            return Reply()
        merged = dict(headers or {})
        if content_type:
            merged.setdefault("Content-Type", content_type)
        merged["Content-Length"] = str(size)
        reply = Reply()
        for attempt in range(2):
            try:
                with open(file_path, "rb") as handle:
                    request = urllib.request.Request(
                        url, data=handle, headers=merged, method="PUT")
                    with urllib.request.urlopen(
                            request,
                            timeout=_upload_timeout(size, self.timeout)
                    ) as response:
                        reply = Reply(response.status, response.read(),
                                      {key.lower(): value for key, value
                                       in response.headers.items()})
            except urllib.error.HTTPError as exc:
                reply = Reply(exc.code, exc.read(),
                              {key.lower(): value for key, value
                               in exc.headers.items()})
            except (urllib.error.URLError, OSError):
                reply = Reply()
            if reply.ok or (attempt == 0 and reply.status not in
                            (0, 408, 429, 500, 502, 503, 504)):
                break
            time.sleep(1.0)
        return reply

    def post_files(self, path: str, files: dict[str, str],
                   overwrite: bool = True) -> Reply:
        """Upload several files in one multipart request.

        Keys are workspace-relative destinations and values are local paths.
        The bodies are read up front, like the package transport: these are
        logs, and a bytes body works the same on every retry.
        """
        if not files:
            return Reply()
        fields = [("overwrite", "true" if overwrite else "false")]
        fields += [("paths", destination) for destination in files]
        parts, total = [], 0
        for destination, local in files.items():
            try:
                with open(local, "rb") as handle:
                    body = handle.read()
            except OSError:
                return Reply()
            total += len(body)
            parts.append(("files", os.path.basename(local), body,
                          mime_for(local)))
        boundary, payload = _multipart(fields, parts)
        return self._send(
            "POST", path, data=payload,
            headers={"Content-Type":
                     f"multipart/form-data; boundary={boundary}"},
            timeout=_upload_timeout(total, self.timeout))

    def get_json(self, path: str, params: dict | None = None) -> Reply:
        return self._send("GET", path, params=params)

    def close(self) -> None:
        pass

    def _send(self, method: str, path: str, *, data: bytes | None = None,
              opener=None, params: dict | None = None,
              headers: dict | None = None,
              timeout: float | None = None) -> Reply:
        url = self.server + path
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        merged = {**self._headers, **(headers or {})}
        reply = Reply()
        for attempt in range(self.retries + 1):
            handle = None
            try:
                payload = data
                if opener is not None:
                    handle = opener()
                    payload = handle
                request = urllib.request.Request(url, data=payload,
                                                 headers=merged, method=method)
                with urllib.request.urlopen(
                        request,
                        timeout=self.timeout if timeout is None
                        else timeout) as response:
                    reply = Reply(
                        response.status, response.read(),
                        {key.lower(): value
                         for key, value in response.headers.items()})
            except urllib.error.HTTPError as exc:
                # urllib raises on 4xx/5xx; the body and headers still matter
                # for Retry-After and the caller's error message.
                reply = Reply(
                    exc.code, exc.read() or b"",
                    {key.lower(): value
                     for key, value in (exc.headers or {}).items()})
            except (urllib.error.URLError, OSError, ValueError):
                reply = Reply()
            finally:
                if handle is not None:
                    handle.close()
            if not Backoff.again(classify(reply.status), attempt, self.retries):
                return reply
            time.sleep(self.backoff.delay(attempt,
                                          retry_after(reply.headers)))
        return reply
