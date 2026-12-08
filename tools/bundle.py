# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate the stdlib single-file client from this package.

A kernel that can only copy one file cannot install the package, so the
tracker ships as one module. Concatenating the package's own modules keeps a
single implementation: the wire format, spool, retry policy and finish
semantics here are the ones the SDK tests cover.

    uv run python tools/bundle.py ../training_monitor/spice_monitor/client/spice_track.py
    uv run python tools/bundle.py --check ../training_monitor/spice_monitor/client/spice_track.py

The second form exits non-zero when the checked-in file is stale, which is
what a release check wants.
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "training_monitor_client"
TOOLS = ROOT / "tools"

MODULES = [
    "wire.py",
    "media.py",
    "spool.py",
    "settings.py",
    "provenance.py",
    "_urllib_transport.py",
    "writer.py",
    "telemetry.py",
    "run.py",
]

HEADER = '''# SPDX-License-Identifier: AGPL-3.0-or-later

"""Zero-dependency tracker for training jobs.

Generated from `training_monitor_client` {version} by `tools/bundle.py` in
that repository; edit the package, not this file.

Drop this one file next to a training script (or into a Kaggle kernel) and
call:

    import spice_track
    run = spice_track.init(server="https://monitor.example", token="spice_...",
                           project="<project id>", run="run-a",
                           config={{"lr": 3e-4}})
    run.log(step=1, loss=0.81, accuracy=0.7)
    run.log_artifact("encoder", "checkpoints/ep12.pt", kind="model")
    run.finish()

Points are spooled to a local file and posted from a background thread. If
the server is unreachable nothing blocks and nothing is lost: the spool is
retried on the next flush, and `sync()` forces one.
"""

from __future__ import annotations

__version__ = "{version}"
USER_AGENT = f"spice-track/{{__version__}}"

'''

FOOTER = '''
# ------------------------------------------------------------------ public
_runs: list[Run] = []


def init(server: str | None = None, token: str | None = None,
         project: str | None = None, run: str | None = None,
         name: str | None = None, config: dict | None = None,
         tags: list[str] | None = None, mode: str | None = None,
         capture_provenance: bool = True, **kwargs) -> Run:
    """Start (or resume) a run and return the handle.

    Credentials and names fall back to `SPICE_MONITOR_URL`,
    `SPICE_MONITOR_TOKEN`, `SPICE_PROJECT` and `SPICE_RUN`. `mode="offline"`
    spools without posting and `mode="disabled"` makes every call a no-op.
    """
    values = dict(config or {})
    if capture_provenance and "provenance" not in values:
        try:
            values["provenance"] = collect_provenance()
        except Exception:  # noqa: BLE001 - never break training start-up
            pass
    # A kernel's cache may be wiped between sessions; keep the old default
    # of a spool beside the working directory unless the caller moved it.
    if "spool_dir" not in kwargs and not os.environ.get("SPICE_MONITOR_SPOOL"):
        kwargs["spool_dir"] = ".spice_spool"
    handle = Run(resolve(server=server, token=token, project=project,
                         run=run, name=name, config=values, tags=tags,
                         mode=mode, **kwargs))
    _runs.append(handle)
    return handle


def sync_all() -> None:
    """Flush every run started from this module."""
    for handle in _runs:
        handle.sync()


__all__ = ["init", "sync_all", "Run", "collect_provenance", "mime_for",
           "__version__"]
'''


def _strip(source: str) -> str:
    source = "\n".join(line for line in source.splitlines()
                       if not line.startswith("# SPDX-License-Identifier"))
    source = source.lstrip("\n")
    if source.startswith('"""'):
        end = source.find('"""', 3)
        if end >= 0:
            source = source[end + 3:].lstrip("\n")
    kept = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("from __future__ import", "from .")):
            continue
        kept.append(line)
    source = "\n".join(kept)
    source = re.sub(r"__all__ = \[[^\]]*\]\n", "", source, flags=re.S)
    # The package modules address the wire helpers through their module; in
    # the bundle they are plain functions in the same namespace.
    source = source.replace("wire.", "")
    source = re.sub(r"\n{3,}", "\n\n", source)
    return source.strip("\n")


def render(version: str) -> str:
    parts = [HEADER.format(version=version)]
    for name in MODULES:
        path = (TOOLS if name.startswith("_") else SOURCE) / name
        body = _strip(path.read_text(encoding="utf-8"))
        parts.append(f"# ---------------------------------------------------------------- "
                     f"{name.removesuffix('.py')}\n\n{body}\n")
    parts.append(FOOTER)
    return "\n\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="fail when the output differs from the generated file")
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    rendered = render(version)
    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if current != rendered:
            print(f"{args.output} is stale; run tools/bundle.py", file=sys.stderr)
            return 1
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.output} ({len(rendered.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
