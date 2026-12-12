# SPDX-License-Identifier: AGPL-3.0-or-later

"""Where the client points, what it calls itself, and how it retries.

Every argument also has an environment variable, so a training script can
stay free of credentials: it reads `SPICE_MONITOR_URL` and
`SPICE_MONITOR_TOKEN` from the host, and only names its project and run.
"""
from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass, field

MODES = ("online", "offline", "disabled")
DEFAULT_SERVER = "http://127.0.0.1:8080"
DEFAULT_FLUSH_SECONDS = 5.0
DEFAULT_LOG_FLUSH_SECONDS = 1.5
DEFAULT_TELEMETRY_SECONDS = 15.0
DEFAULT_TIMEOUT = 10.0
DEFAULT_RETRIES = 4
DEFAULT_SPOOL_BYTES = 100 * 1024 * 1024


class ConfigError(ValueError):
    """A required setting is missing or contradictory."""


def _cache_root() -> str:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache, "spice-monitor")


def _generated_run() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def _slug(value: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                  for ch in str(value))
    return out.strip("_") or "run"


@dataclass(frozen=True)
class Settings:
    server: str
    token: str
    project: str
    run: str
    name: str = ""
    config: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    mode: str = "online"
    spool_dir: str = ""
    flush_seconds: float = DEFAULT_FLUSH_SECONDS
    log_flush_seconds: float = DEFAULT_LOG_FLUSH_SECONDS
    capture_logs: bool = True
    telemetry_interval: float = DEFAULT_TELEMETRY_SECONDS
    timeout: float = DEFAULT_TIMEOUT
    retries: int = DEFAULT_RETRIES
    spool_bytes: int = DEFAULT_SPOOL_BYTES
    rank: int | None = None
    world_size: int | None = None
    group: str = ""
    seed: int | None = None

    @property
    def is_primary_rank(self) -> bool:
        return self.rank is None or self.rank == 0

    @property
    def display_name(self) -> str:
        return self.name or self.run

    @property
    def online(self) -> bool:
        return self.mode == "online"

    @property
    def disabled(self) -> bool:
        return self.mode == "disabled"

    @property
    def spool_path(self) -> str:
        stem = f"{_slug(self.project)}_{_slug(self.run)}"
        return os.path.join(self.spool_dir, stem + ".jsonl")


def _opt_int(value, env_name: str) -> int | None:
    if value is not None:
        return int(value)
    raw = os.environ.get(env_name)
    if raw is not None and raw.lstrip("-").isdigit():
        return int(raw)
    return None


def resolve(*, server: str | None = None, token: str | None = None,
            project: str | None = None, run: str | None = None,
            name: str | None = None, config: dict | None = None,
            tags: list[str] | None = None, mode: str | None = None,
            spool_dir: str | None = None,
            flush_seconds: float | None = None,
            log_flush_seconds: float | None = None,
            capture_logs: bool | None = None,
            telemetry_interval: float | None = None,
            timeout: float | None = None,
            retries: int | None = None,
            spool_bytes: int | None = None,
            rank: int | None = None,
            world_size: int | None = None,
            group: str | None = None,
            seed: int | None = None) -> Settings:
    """Merge arguments, environment variables and defaults."""
    mode = (mode or os.environ.get("SPICE_MONITOR_MODE") or "online").lower()
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {', '.join(MODES)}")
    server = (server or os.environ.get("SPICE_MONITOR_URL")
              or DEFAULT_SERVER).rstrip("/")
    token = token if token is not None else os.environ.get(
        "SPICE_MONITOR_TOKEN", "")
    project = project or os.environ.get("SPICE_PROJECT", "")
    if not project:
        raise ConfigError("project is required (SPICE_PROJECT)")
    run = run or os.environ.get("SPICE_RUN") or _generated_run()
    if mode == "online" and not token:
        raise ConfigError(
            "token is required for online mode (SPICE_MONITOR_TOKEN)")
    resolved_rank = _opt_int(rank, "RANK")
    resolved_world = _opt_int(world_size, "WORLD_SIZE")
    resolved_group = (group or os.environ.get("SPICE_GROUP") or "").strip()
    if not resolved_group and resolved_world and resolved_world > 1:
        addr = os.environ.get("MASTER_ADDR", "")
        port = os.environ.get("MASTER_PORT", "")
        if addr:
            resolved_group = f"{addr}:{port}" if port else addr
    if telemetry_interval is not None:
        tel_sec = float(telemetry_interval)
    else:
        raw_tel = os.environ.get("SPICE_MONITOR_TELEMETRY_INTERVAL")
        try:
            tel_sec = float(raw_tel) if raw_tel is not None else DEFAULT_TELEMETRY_SECONDS
        except ValueError:
            tel_sec = DEFAULT_TELEMETRY_SECONDS
    return Settings(
        server=server, token=token, project=project, run=run,
        name=name or run, config=dict(config or {}),
        tags=[str(tag) for tag in (tags or [])], mode=mode,
        spool_dir=spool_dir or os.environ.get("SPICE_MONITOR_SPOOL")
        or _cache_root(),
        flush_seconds=float(flush_seconds if flush_seconds is not None
                            else DEFAULT_FLUSH_SECONDS),
        log_flush_seconds=float(
            log_flush_seconds if log_flush_seconds is not None
            else (os.environ.get("SPICE_MONITOR_LOG_FLUSH_SECONDS")
                  or DEFAULT_LOG_FLUSH_SECONDS)),
        capture_logs=(
            bool(capture_logs) if capture_logs is not None
            else os.environ.get("SPICE_MONITOR_CAPTURE_LOGS", "1").lower()
            not in ("0", "false", "no")),
        telemetry_interval=tel_sec,
        timeout=float(timeout if timeout is not None else DEFAULT_TIMEOUT),
        retries=int(retries if retries is not None else DEFAULT_RETRIES),
        spool_bytes=int(spool_bytes if spool_bytes is not None
                        else DEFAULT_SPOOL_BYTES),
        rank=resolved_rank,
        world_size=resolved_world,
        group=resolved_group,
        seed=seed)
