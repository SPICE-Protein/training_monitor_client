# SPDX-License-Identifier: AGPL-3.0-or-later

"""One version string for the package, its user agent and bug reports.

Installed distributions answer from their metadata; a source checkout that
was never installed falls back to the version in `pyproject.toml`.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("training-monitor-client")
except PackageNotFoundError:  # not installed, e.g. PYTHONPATH=src
    __version__ = "0.2.0"
