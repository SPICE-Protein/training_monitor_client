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


def _git_provenance(cwd: str) -> dict:
    """Commit, branch and dirty flag when the current directory is a repo."""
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
    found = {
        "git_commit": commit,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD") or "",
    }
    dirty = git("status", "--porcelain")
    if dirty is not None:
        found["git_dirty"] = bool(dirty)
    root = git("rev-parse", "--show-toplevel")
    if root:
        found["git_root"] = root
    return found


def collect_provenance(cwd: str | None = None) -> dict:
    """Every field a run card can show, with empty probes left out."""
    found = {
        "command": command_line(),
        "cwd": cwd or os.getcwd(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    found.update(_git_provenance(found["cwd"]))
    torch = sys.modules.get("torch")
    if torch is None:
        try:
            import torch  # noqa: PLC0415 - optional, only for provenance
        except Exception:  # noqa: BLE001 - torch is not a dependency
            torch = None
    packages = {}
    for name in ("torch", "lightning", "pytorch_lightning", "transformers",
                 "tensorflow", "keras", "jax", "numpy"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module else None
        if version:
            packages[name] = str(version)
        elif name == "torch" and torch is not None:
            packages[name] = str(getattr(torch, "__version__", ""))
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
    if packages:
        found["packages"] = packages
    return {key: value for key, value in found.items()
            if value not in ("", None, [], {})}
