# SPDX-License-Identifier: AGPL-3.0-or-later

"""Python client for the SPICE training monitor.

    import training_monitor_client as tm

    run = tm.init(project="posttrain", run="1hyq", config={"lr": 3e-4})
    for episode in range(40):
        run.log(step=episode, loss=..., q_mean=...)
    run.finish()

Credentials come from `SPICE_MONITOR_URL` and `SPICE_MONITOR_TOKEN` when the
arguments are omitted, and `SPICE_PROJECT` / `SPICE_RUN` name the run, so a
training script can stay free of secrets. Points are spooled to a local file
and posted from a background thread; see `settings` for the modes.
"""
from __future__ import annotations

from .aio import AsyncRun
from .framework import (hf_callback, jax_logger, keras_callback,
                        lightning_logger, paddle_callback)
from .logs import (RunLogHandler, RunLogger, bind_context, clear_context,
                   log_context)
from .progress import ProgressBar, tqdm
from .provenance import collect_provenance
from .run import Run
from .settings import (ConfigError, MODES, Settings, DEFAULT_SERVER,
                       resolve)
from .transport import SyncTransport
from .version import __version__

__all__ = ["init", "init_async", "fetch_progress", "tqdm", "ProgressBar",
           "RunLogger", "RunLogHandler", "bind_context", "clear_context",
           "log_context",
           "Run", "AsyncRun", "Settings", "ConfigError",
           "resolve", "MODES", "DEFAULT_SERVER", "lightning_logger",
           "hf_callback", "jax_logger", "keras_callback", "paddle_callback",
           "collect_provenance",
           "__version__"]


def _with_provenance(config: dict | None, capture: bool) -> dict:
    values = dict(config or {})
    if capture and "provenance" not in values:
        try:
            values["provenance"] = collect_provenance()
        except Exception:  # noqa: BLE001 - never break training start-up
            pass
    return values


def init(server: str | None = None, token: str | None = None,
         project: str | None = None, run: str | None = None,
         name: str | None = None, config: dict | None = None,
         tags: list[str] | None = None, mode: str | None = None,
         capture_provenance: bool = True, **kwargs) -> Run:
    """Start (or resume) a run and return the sync handle.

    Any argument left out is read from the environment. `mode="offline"`
    keeps spooling without posting; `mode="disabled"` makes every call a
    no-op, which is what a CI job or a benchmark host wants. Provenance is
    captured unless `capture_provenance=False` or the config already has it.
    """
    settings = resolve(server=server, token=token, project=project, run=run,
                       name=name, config=_with_provenance(config,
                                                         capture_provenance),
                       tags=tags, mode=mode, **kwargs)
    return Run(settings)


async def init_async(server: str | None = None, token: str | None = None,
                     project: str | None = None, run: str | None = None,
                     name: str | None = None, config: dict | None = None,
                     tags: list[str] | None = None, mode: str | None = None,
                     capture_provenance: bool = True,
                     **kwargs) -> AsyncRun:
    """The same as `init`, for a training loop that already awaits."""
    settings = resolve(server=server, token=token, project=project, run=run,
                       name=name, config=_with_provenance(config,
                                                         capture_provenance),
                       tags=tags, mode=mode, **kwargs)
    return await AsyncRun.create(settings)


def fetch_progress(project: str, run: str, *, server: str | None = None,
                   token: str | None = None, timeout: float = 10.0) -> dict:
    """Fetch a run's custom progress bars without opening a Run session."""
    settings = resolve(server=server, token=token, project=project, run=run,
                       timeout=timeout)
    if not settings.online:
        return {}
    transport = SyncTransport(settings.server, settings.token,
                              timeout=settings.timeout, retries=0)
    try:
        reply = transport.get_json(
            f"/api/v1/projects/{settings.project}/runs/{settings.run}/progress")
        return reply.json() if reply.ok else {}
    finally:
        transport.close()
