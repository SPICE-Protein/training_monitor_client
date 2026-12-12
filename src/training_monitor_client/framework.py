# SPDX-License-Identifier: AGPL-3.0-or-later

"""Callbacks that forward a framework's own logging to a run.

Each factory imports its framework inside the call, so none of Lightning,
Transformers, Keras or Paddle becomes a dependency. The callback only
translates: metrics go through `run.log`, hyperparameters through
`run.log_config`, and the end of training through `run.finish`.

    import training_monitor_client as tm

    run = tm.init(project="posttrain", run="1hyq")
    trainer = pl.Trainer(logger=tm.lightning_logger(run))

    trainer = transformers.Trainer(..., callbacks=[tm.hf_callback(run)])

    model.fit(..., callbacks=[tm.keras_callback(run)])

    model.fit(..., callbacks=[tm.paddle_callback(run)])
"""
from __future__ import annotations

import math
import time

__all__ = ["lightning_logger", "hf_callback", "keras_callback",
           "paddle_callback", "jax_logger"]


def _metrics(values, unwrap: bool = False) -> dict:
    """Finite numeric floats only; framework logs carry strings and NaNs.

    Paddle reports a metric as a one-element list at batch end, so `unwrap`
    takes its first element the way Paddle's own VisualDL callback does.
    """
    out = {}
    for key, value in (values or {}).items():
        if unwrap and isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            out[str(key)] = float(value)
    return out


def _params(values) -> dict:
    return {str(key): value for key, value in values.items()} \
        if hasattr(values, "items") else {}


def lightning_logger(run, name: str = "spice", version: str = ""):
    """A `lightning.pytorch.loggers.Logger` that writes to this run."""
    try:
        from lightning.pytorch.loggers import Logger as _Base
    except ImportError:  # older Lightning ships under its own name
        from pytorch_lightning.loggers import Logger as _Base

    class SpiceLogger(_Base):
        def __init__(self):
            super().__init__()
            self._name = name
            self._version = version

        @property
        def name(self):
            return self._name

        @property
        def version(self):
            return self._version

        @property
        def save_dir(self):
            return ""

        @property
        def experiment(self):
            return self

        def log_hyperparams(self, params, *args, **kwargs):
            values = _params(params)
            if values:
                run.log_config(values)

        def log_metrics(self, metrics, step=None):
            values = _metrics(metrics)
            if values:
                run.log(step=float(step or 0), metrics=values)

        def finalize(self, status=""):
            failed = str(status or "").lower() in ("failed", "failure")
            run.finish("failed" if failed else "finished")

    return SpiceLogger()


def hf_callback(run):
    """A `transformers.TrainerCallback` that writes each `on_log` batch."""
    from transformers import TrainerCallback

    class SpiceCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            values = _metrics(logs or {})
            if values:
                step = float(getattr(state, "global_step", 0) or 0)
                run.log(step=step, metrics=values)

        def on_train_end(self, args, state, control, **kwargs):
            run.finish("finished")

    return SpiceCallback()


def keras_callback(run):
    """A Keras callback that writes the metric dict at each epoch end."""
    try:
        from tensorflow.keras import callbacks as _callbacks
    except ImportError:  # standalone Keras 3
        from keras import callbacks as _callbacks

    class SpiceCallback(_callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            values = _metrics(logs or {})
            if values:
                run.log(step=float(epoch) + 1.0, metrics=values)

        def on_train_end(self, logs=None):
            run.finish("finished")

    return SpiceCallback()


def paddle_callback(run):
    """A `paddle.callbacks.Callback` for `paddle.Model.fit`.

    Tags carry the same `train/` and `eval/` prefixes that Paddle's own
    VisualDL callback writes, so a dashboard built from either source reads
    the same series. Batch steps are 1-based to match that callback.
    """
    from paddle import callbacks as _callbacks

    class SpiceCallback(_callbacks.Callback):
        epoch = 0

        def on_epoch_begin(self, epoch=None, logs=None):
            # `on_eval_end` has no step of its own; evaluation belongs to the
            # epoch it closed, which is also what Paddle's VisualDL does.
            self.epoch = int(epoch or 0)

        def on_train_batch_end(self, step=None, logs=None):
            values = _metrics(logs or {}, unwrap=True)
            if values:
                run.log(step=float(step or 0) + 1.0,
                        metrics={f"train/{key}": value
                                 for key, value in values.items()})

        def on_eval_end(self, logs=None):
            values = _metrics(logs or {}, unwrap=True)
            if values:
                run.log(step=float(self.epoch),
                        metrics={f"eval/{key}": value
                                 for key, value in values.items()})

        def on_train_end(self, logs=None):
            run.finish("finished")

    return SpiceCallback()


def jax_logger(run):
    """Lightweight logger for JAX / Equinox / Optax training loops.

    Converts 0-d `jax.Array` / `numpy.ndarray` leaves to finite floats,
    tracks first-step XLA JIT compile time, and marks the run phase as
    `compiling` before the first step finishes.
    """
    import jax

    class JaxLogger:
        def __init__(self):
            self._started_at = time.perf_counter()
            self._last_step_at: float | None = None
            self._compiled = False
            try:
                devices = [f"{d.platform}:{d.device_kind}" for d in jax.devices()]
                run.log_config({
                    "jax_version": getattr(jax, "__version__", ""),
                    "jax_devices": devices,
                })
            except Exception:  # noqa: BLE001
                pass
            run.set_phase("compiling")

        def log_step(self, step: float, metrics: dict | None = None,
                     **values) -> None:
            now = time.perf_counter()
            merged = dict(metrics or {})
            merged.update(values)
            clean: dict[str, float] = {}
            for key, val in merged.items():
                if hasattr(val, "item"):
                    try:
                        val = val.item()
                    except Exception:  # noqa: BLE001
                        continue
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                fval = float(val)
                if math.isfinite(fval):
                    clean[str(key)] = fval
            if not self._compiled:
                self._compiled = True
                clean.setdefault("sys/jit_compile_s", now - self._started_at)
                run.set_phase("training")
            elif self._last_step_at is not None:
                dt = max(1e-6, now - self._last_step_at)
                clean.setdefault("sys/steps_per_sec", 1.0 / dt)
            self._last_step_at = now
            if clean:
                run.log(step=float(step), metrics=clean)

        def finish(self, state: str = "finished") -> bool:
            return run.finish(state)

    return JaxLogger()
