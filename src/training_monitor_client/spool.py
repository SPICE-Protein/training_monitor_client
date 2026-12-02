# SPDX-License-Identifier: AGPL-3.0-or-later

"""The JSONL file that keeps points across a dead network or a dead process.

One file per run. Every point is appended as it is logged, so a kernel that
is killed between flushes still has them on disk; a flush that succeeds
rewrites the file without the points it sent, oldest first. A later run with
the same key replays whatever is left.
"""
from __future__ import annotations

import json
import os


class Spool:
    def __init__(self, path: str, limit_bytes: int):
        self.path = path
        self.limit_bytes = max(1, int(limit_bytes))
        self._dir = os.path.dirname(path) or "."
        # Made once here, not on every append: `log` runs at every step.
        try:
            os.makedirs(self._dir, exist_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ io
    def load(self) -> list[dict]:
        """Every readable record, in the order it was written.

        A half-written last line is what a killed process leaves behind;
        skipping it is the only sane answer, since the alternative is a run
        that refuses to upload anything after one bad byte.
        """
        records: list[dict] = []
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict):
                        records.append(record)
        except OSError:
            return []
        return records

    def append(self, records: list[dict]) -> None:
        if not records:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError:
            # A read-only cache directory costs the replay, not the run.
            pass

    def save(self, records: list[dict]) -> None:
        """Replace the file with exactly `records`, atomically."""
        try:
            temp = self.path + ".tmp"
            with open(temp, "w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
            os.replace(temp, self.path)
        except OSError:
            pass

    def clear(self) -> None:
        try:
            os.remove(self.path)
        except OSError:
            pass

    # -------------------------------------------------------------- budget
    def trim(self, records: list[dict]) -> list[dict]:
        """Drop the oldest records until the rest fit the byte budget.

        The newest points are the ones a dashboard can still use; replaying
        an hour-old step after a fresh one would only put the chart
        backwards. When the file is over budget the write is skipped in
        `append`, so this is the second line of defence.
        """
        total = 0
        kept: list[dict] = []
        for record in reversed(records):
            size = len(json.dumps(record, separators=(",", ":"))) + 1
            if total + size > self.limit_bytes:
                break
            total += size
            kept.append(record)
        kept.reverse()
        return kept
