# SPDX-License-Identifier: AGPL-3.0-or-later

"""Low-overhead background hardware telemetry sampler.

Reads CPU/RAM from `/proc` on Linux (falling back to `os.getloadavg`) and
GPU metrics from `pynvml` when installed, else `nvidia-smi`. Every probe is
best-effort so a CPU-only or sandboxed host never raises or blocks training.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from typing import Callable

from . import wire

__all__ = ["TelemetrySampler", "sample_system"]

_NVIDIA_QUERY = (
    "index,utilization.gpu,memory.used,memory.total,"
    "temperature.gpu,power.draw"
)


class _CpuState:
    def __init__(self) -> None:
        self.prev_total = 0
        self.prev_idle = 0

    def sample(self) -> dict[str, float]:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as fh:
                line = fh.readline()
        except OSError:
            if hasattr(os, "getloadavg"):
                try:
                    load1, _, _ = os.getloadavg()
                    cpus = os.cpu_count() or 1
                    return {"sys/cpu_pct": round(min(100.0, load1 / cpus * 100.0), 2)}
                except OSError:
                    return {}
            return {}
        parts = line.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return {}
        vals = [int(x) for x in parts[1:8] if x.isdigit()]
        if len(vals) < 4:
            return {}
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        out: dict[str, float] = {}
        if self.prev_total > 0 and total > self.prev_total:
            dt = total - self.prev_total
            di = max(0, idle - self.prev_idle)
            out["sys/cpu_pct"] = round((1.0 - di / dt) * 100.0, 2)
        self.prev_total = total
        self.prev_idle = idle
        return out


def _sample_memory() -> dict[str, float]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            info: dict[str, int] = {}
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    num = rest.strip().split()[0]
                    if num.isdigit():
                        info[key] = int(num)
                if len(info) == 2:
                    break
    except OSError:
        return {}
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", 0)
    if total_kb <= 0:
        return {}
    used_mb = (total_kb - avail_kb) / 1024.0
    pct = (total_kb - avail_kb) / total_kb * 100.0
    return {
        "sys/ram_used_mb": round(used_mb, 1),
        "sys/ram_pct": round(pct, 2),
    }


def _sample_gpus_pynvml() -> dict[str, float] | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        out: dict[str, float] = {}
        for idx in range(min(count, 16)):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            prefix = f"sys/gpu{idx}"
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                out[f"{prefix}/util"] = float(util.gpu)
            except Exception:
                pass
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                if mem.total:
                    out[f"{prefix}/mem_used_mb"] = round(mem.used / (1024 * 1024), 1)
                    out[f"{prefix}/mem_pct"] = round(mem.used / mem.total * 100.0, 2)
            except Exception:
                pass
            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU)
                out[f"{prefix}/temp_c"] = float(temp)
            except Exception:
                pass
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(handle)
                out[f"{prefix}/power_w"] = round(power / 1000.0, 1)
            except Exception:
                pass
        return out
    except Exception:
        return None


def _float_or_none(text: str) -> float | None:
    s = text.strip()
    if not s or s.lower() in ("[n/a]", "n/a", "[not supported]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _sample_gpus_smi() -> dict[str, float]:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if res.returncode != 0:
        return {}
    out: dict[str, float] = {}
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = parts[0]
        if not idx.isdigit():
            continue
        prefix = f"sys/gpu{idx}"
        util = _float_or_none(parts[1])
        mem_used = _float_or_none(parts[2])
        mem_total = _float_or_none(parts[3])
        temp = _float_or_none(parts[4])
        power = _float_or_none(parts[5])
        if util is not None:
            out[f"{prefix}/util"] = util
        if mem_used is not None:
            out[f"{prefix}/mem_used_mb"] = round(mem_used, 1)
            if mem_total and mem_total > 0:
                out[f"{prefix}/mem_pct"] = round(mem_used / mem_total * 100.0, 2)
        if temp is not None:
            out[f"{prefix}/temp_c"] = temp
        if power is not None:
            out[f"{prefix}/power_w"] = round(power, 1)
    return out


_DEFAULT_CPU = _CpuState()


def sample_system(cpu_state: _CpuState | None = None) -> dict[str, float]:
    """Return a flat dict of `sys/*` hardware metrics."""
    cpu = cpu_state or _DEFAULT_CPU
    metrics: dict[str, float] = {}
    metrics.update(cpu.sample())
    metrics.update(_sample_memory())
    gpus = _sample_gpus_pynvml()
    if gpus is None:
        gpus = _sample_gpus_smi()
    metrics.update(gpus)
    return metrics


class TelemetrySampler:
    """Periodically sample hardware metrics into a `Writer`."""

    def __init__(self, writer, interval_seconds: float = 15.0,
                 step_fn: Callable[[], float] | None = None):
        self._writer = writer
        self._interval = max(1.0, float(interval_seconds))
        self._step_fn = step_fn or (lambda: 0.0)
        self._cpu = _CpuState()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        # Prime CPU counters so the first tick has a valid delta.
        self._cpu.sample()
        self._thread = threading.Thread(
            target=self._loop, name="spice-telemetry", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                metrics = sample_system(self._cpu)
                if metrics:
                    step = float(self._step_fn())
                    self._writer.submit(wire.points(step, metrics, time.time()))
            except Exception:
                # Never crash the training process because of telemetry.
                pass
