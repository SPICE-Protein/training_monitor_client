# SPDX-License-Identifier: AGPL-3.0-or-later

"""The payload shapes the monitor accepts and how a status is read.

Kept separate from the transport so both the sync and the async client build
byte-identical bodies, and so a test can check the wire format without a
socket.
"""
from __future__ import annotations

import math
import secrets
import time

# Statuses worth repeating. A 409 or a 422 means the body is wrong and a
# retry would send the same wrong body; repeating it only delays the next
# real attempt.
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


def number(value):
    """A float a JSON body can carry, or None.

    `NaN` and `inf` are not JSON. A metric that produced one is dropped
    rather than sent as a value the server cannot store.
    """
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def points(step, values: dict, wall: float | None = None) -> list[dict]:
    """One metric point per finite value, all at the same step.

    Each point carries an id that is stable for the life of the record, so a
    batch the writer retries after a lost response is stored once: the server
    skips ids it already has instead of writing a second attempt at the step.
    """
    when = time.time() if wall is None else float(wall)
    batch = secrets.token_hex(8)
    out = []
    for index, (key, value) in enumerate(values.items()):
        v = number(value)
        if v is None:
            continue
        out.append({"id": f"{batch}-{index}", "key": str(key),
                    "step": float(step), "value": v, "wall": when})
    return out


def metrics_body(run: str, batch: list[dict]) -> dict:
    return {"run": run, "points": batch}


def heartbeat_body(run: str, data: dict, state: str | None = None) -> dict:
    body = {"run": run, "data": data}
    if state:
        body["state"] = state
    return body


def logs_body(run: str, lines: list[dict]) -> dict:
    return {"run": run, "lines": lines}


def run_body(key: str, name: str, config: dict | None = None,
             state: str = "running", tags: list[str] | None = None) -> dict:
    """The registration body; absent fields are left for the server to keep.

    `config=None` and `tags=None` are omitted, not sent as empty values: a
    client that registers a run before it knows its hyperparameters must not
    erase what an earlier session or the harvest recorded.
    """
    body = {"key": key, "name": name, "state": state}
    if config is not None:
        body["config"] = config
    if tags is not None:
        body["tags"] = tags
    return body


def classify(status: int) -> str:
    """`ok`, `retry` or `drop` for an HTTP status (0 means no response)."""
    if status == 0 or 200 <= status < 300:
        return "ok" if status else "retry"
    return "retry" if status in RETRY_STATUSES else "drop"


def retry_after(headers) -> float | None:
    """Seconds from a `Retry-After` header, capped so a bad value cannot stall."""
    raw = None
    try:
        raw = headers.get("retry-after")
    except AttributeError:
        return None
    if not raw:
        return None
    try:
        return max(0.0, min(float(raw), 60.0))
    except (TypeError, ValueError):
        return None
