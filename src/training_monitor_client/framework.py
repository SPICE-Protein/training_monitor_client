# SPDX-License-Identifier: AGPL-3.0-or-later

"""Callbacks that forward a framework's own logging to a run.

Each factory imports its framework inside the call, so neither Lightning,
Transformers nor Keras becomes a dependency of this package. The callback
only translates: metrics go through `run.log`, hyperparameters through
`run.log_config`, and the end of training through `run.finish`.

    import training_monitor_client as tm

    run = tm.init(project="posttrain", run="1hyq")
    trainer = pl.Trainer(logger=tm.lightning_logger(run))

    trainer = transformers.Trainer(..., callbacks=[tm.hf_callback(run)])

    model.fit(..., callbacks=[tm.keras_callback(run)])
"""
from __future__ import annotations

import math

__all__ = ["lightning_logger", "hf_callback", "keras_callback"]


def _metrics(values) -> dict:
    """Finite numeric floats only; framework logs carry strings and NaNs."""
    out = {}
    for key, value in (values or {}).items():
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
