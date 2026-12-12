# SPDX-License-Identifier: AGPL-3.0-or-later

"""What produced this run: repo state, host, packages and devices.

Captured once at `init` so a run card can answer "which commit and which GPU
made this number". Every probe is best-effort; a training script without git
or CUDA still gets the host and interpreter fields. The result is stored in
the run config under `provenance`, which is what the run page reads.
"""
from __future__ import annotations

import os
import platform
import re
import shlex
import socket
import subprocess
import sys

__all__ = ["command_line", "collect_provenance"]

_SECRET_FLAG = re.compile(
    r"(token|secret|password|passwd|api[-_]?key|access[-_]?key)", re.I)


def command_line(argv: list[str] | None = None) -> str:
    """The launch command with secret-looking flag values redacted.

    Provenance ends up in a dashboard that more than one person can read, so
    `--token abc` and `--api-key=abc` become `***`. A flag that takes the
    value as the next argument gets the same treatment.
    """
    args = list(sys.argv if argv is None else argv)
    out: list[str] = []
    redact_next = False
    for arg in args:
        if redact_next:
            out.append("***")
            redact_next = False
            continue
        name, sep, _ = arg.partition("=")
        if arg.startswith("-") and _SECRET_FLAG.search(name):
            out.append(f"{name}=***" if sep else arg)
            redact_next = not sep
        else:
            out.append(shlex.quote(arg))
    return " ".join(out)[:2000]


def _git_provenance(cwd: str, *, capture_diff: bool = True) -> dict:
    """Commit, branch, dirty flag and optional patch when inside a repo."""
    def git(*args):
        try:
            out = subprocess.run(["git", "-C", cwd, *args], capture_output=True,
                                 text=True, timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if not commit:
        return {}
    found: dict = {
        "git_commit": commit,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD") or "",
    }
    dirty = git("status", "--porcelain")
    if dirty is not None:
        found["git_dirty"] = bool(dirty)
        if dirty and capture_diff:
            patch = git("diff", "HEAD")
            if patch:
                cap = 256 * 1024
                if len(patch) > cap:
                    patch = patch[:cap] + "\n... [truncated]"
                found["git_patch"] = patch
    root = git("rev-parse", "--show-toplevel")
    if root:
        found["git_root"] = root
    return found


_ENV_PREFIXES = ("TORCH_", "NCCL_", "CUDA_", "HF_", "JAX_", "XLA_", "TF_", "SPICE_ADAPTER")
_ENV_EXACT = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "CONTAINER_IMAGE",
              "IMAGE_TAG", "PYTHONHASHSEED"}


def _env_provenance() -> dict[str, str]:
    out: dict[str, str] = {}
    for key, val in os.environ.items():
        if not (key in _ENV_EXACT or key.startswith(_ENV_PREFIXES)):
            continue
        if _SECRET_FLAG.search(key):
            out[key] = "***"
        else:
            out[key] = str(val)[:512]
    return out


def _dist_provenance() -> dict:
    dist: dict = {}
    for key, env_name in (("rank", "RANK"), ("local_rank", "LOCAL_RANK"),
                          ("world_size", "WORLD_SIZE")):
        raw = os.environ.get(env_name)
        if raw is not None and raw.lstrip("-").isdigit():
            dist[key] = int(raw)
    for key, env_name in (("master_addr", "MASTER_ADDR"),
                          ("master_port", "MASTER_PORT")):
        raw = os.environ.get(env_name)
        if raw:
            dist[key] = raw
    if not dist:
        return {}
    if dist.get("world_size", 1) <= 1 and "rank" not in dist:
        return {}
    return dist


def _lockfile_provenance(roots: list[str]) -> dict[str, str]:
    import hashlib
    for base in roots:
        if not base:
            continue
        for name in ("uv.lock", "poetry.lock", "requirements.txt"):
            path = os.path.join(base, name)
            if os.path.isfile(path):
                try:
                    h = hashlib.sha256()
                    with open(path, "rb") as fh:
                        for chunk in iter(lambda: fh.read(65536), b""):
                            h.update(chunk)
                    return {"name": name, "sha256": h.hexdigest()}
                except OSError:
                    continue
    return {}


def collect_provenance(cwd: str | None = None, *,
                       capture_diff: bool = True,
                       capture_env: bool = True) -> dict:
    """Every field a run card can show, with empty probes left out."""
    work_dir = cwd or os.getcwd()
    found: dict = {
        "command": command_line(),
        "cwd": work_dir,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    found.update(_git_provenance(work_dir, capture_diff=capture_diff))
    torch = sys.modules.get("torch")
    jax = sys.modules.get("jax")
    packages = {}
    for name in ("torch", "lightning", "pytorch_lightning", "transformers",
                 "accelerate", "deepspeed", "vllm", "peft", "trl", "datasets",
                 "safetensors", "timm", "onnx", "tensorflow", "keras", "jax",
                 "equinox", "optax", "flax",
                 "numpy", "scipy", "sklearn", "optuna", "ray"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module else None
        if version:
            packages[name] = str(version)
    if torch is not None:
        found["torch"] = str(getattr(torch, "__version__", ""))
        try:
            found["cuda"] = str(torch.version.cuda or "")
            found["cuda_available"] = bool(torch.cuda.is_available())
            names = [torch.cuda.get_device_name(index)
                     for index in range(torch.cuda.device_count())]
            if names:
                found["gpus"] = names[:8]
        except Exception:  # noqa: BLE001 - a broken CUDA install is not fatal
            pass
    if jax is not None:
        found["jax"] = str(getattr(jax, "__version__", ""))
        if "gpus" not in found:
            try:
                devices = [getattr(dev, "device_kind", None) or str(dev)
                           for dev in jax.devices()[:8]]
                if devices:
                    found["gpus"] = devices
            except Exception:  # noqa: BLE001 - device probe must not fail init
                pass
    if packages:
        found["packages"] = packages
    if capture_env:
        env = _env_provenance()
        if env:
            found["env"] = env
        lock = _lockfile_provenance([work_dir, found.get("git_root", "")])
        if lock:
            found["lockfile"] = lock
    dist = _dist_provenance()
    if dist:
        found["dist"] = dist
    return {key: value for key, value in found.items()
            if value not in ("", None, [], {})}
