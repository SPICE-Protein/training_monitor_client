# SPDX-License-Identifier: AGPL-3.0-or-later

"""A `tqdm`-compatible progress bar that mirrors live progress to STM."""
from __future__ import annotations

import re
import time
from typing import Any, Iterable, Iterator


def _slug_name(desc: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (desc or "").strip()).strip("_").lower()
    return slug or "progress"


def _fmt_duration(seconds: float) -> str:
    if seconds < 0 or seconds == float("inf"):
        return "?"
    secs = int(round(seconds))
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


class ProgressBar:
    """Drop-in `tqdm`-style wrapper that reports to `Run.progress()`.

    Supports both iteration (`for x in run.tqdm(items, desc="Eval"):`) and
    manual updates (`with run.tqdm(total=100, desc="Train") as pbar:`).
    """

    def __init__(
        self,
        iterable: Iterable[Any] | None = None,
        *,
        run: Any = None,
        name: str | None = None,
        desc: str = "",
        total: float | None = None,
        unit: str = "it",
        initial: float = 0,
        mininterval: float = 1.0,
        local_tqdm: bool = True,
        **tqdm_kwargs: Any,
    ):
        self._iterable = iterable
        self._run = run
        self.desc = str(desc or "")
        self.name = str(name or _slug_name(self.desc))
        if total is None and iterable is not None:
            try:
                total = float(len(iterable))  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = float(total) if total is not None else None
        self.unit = str(unit or "it")
        self.n = float(initial or 0)
        self._initial = self.n
        self.mininterval = max(0.0, float(mininterval))
        self._start_t = time.monotonic()
        self._last_push_t = 0.0
        self._postfix = ""
        self._closed = False

        self._local = None
        if local_tqdm:
            try:
                from tqdm.auto import tqdm as _tqdm  # type: ignore

                kw = dict(tqdm_kwargs)
                if self.total is not None:
                    kw.setdefault("total", self.total)
                if self.desc:
                    kw.setdefault("desc", self.desc)
                if self._initial:
                    kw.setdefault("initial", self._initial)
                if self.unit:
                    kw.setdefault("unit", self.unit)
                self._local = _tqdm(**kw)
            except Exception:  # noqa: BLE001
                self._local = None

        self._push(status="running", force=True)

    def __iter__(self) -> Iterator[Any]:
        if self._iterable is None:
            return iter(())
        exc = False
        try:
            for item in self._iterable:
                yield item
                self.update(1)
        except BaseException:
            exc = True
            self.close(status="failed")
            raise
        finally:
            if not exc and not self._closed:
                self.close(status="done")

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(status="failed" if exc_type else "done")

    def update(self, n: float = 1) -> None:
        if self._closed:
            return
        self.n += float(n)
        if self._local is not None:
            try:
                self._local.update(n)
            except Exception:  # noqa: BLE001
                pass
        self._push(status="running", force=False)

    def set_description(self, desc: str | None = None,
                        refresh: bool = True) -> None:
        self.set_description_str(desc, refresh=refresh)

    def set_description_str(self, desc: str | None = None,
                            refresh: bool = True) -> None:
        self.desc = str(desc or "")
        if self._local is not None:
            try:
                self._local.set_description_str(self.desc, refresh=refresh)
            except Exception:  # noqa: BLE001
                pass
        if refresh:
            self._push(status="running", force=True)

    def set_postfix(self, ordered_dict: dict[str, Any] | None = None,
                    refresh: bool = True, **kwargs: Any) -> None:
        merged: dict[str, Any] = {}
        if ordered_dict:
            merged.update(ordered_dict)
        merged.update(kwargs)
        text = ", ".join(f"{k}={_fmt_value(v)}" for k, v in merged.items())
        self.set_postfix_str(text, refresh=refresh)

    def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        self._postfix = str(s or "")
        if self._local is not None:
            try:
                self._local.set_postfix_str(self._postfix, refresh=refresh)
            except Exception:  # noqa: BLE001
                pass
        if refresh:
            self._push(status="running", force=True)

    def refresh(self) -> None:
        if self._local is not None:
            try:
                self._local.refresh()
            except Exception:  # noqa: BLE001
                pass
        self._push(status="running", force=True)

    def close(self, status: str = "done") -> None:
        if self._closed:
            return
        self._closed = True
        if self._local is not None:
            try:
                self._local.close()
            except Exception:  # noqa: BLE001
                pass
        self._push(status=status, force=True)

    def _build_detail(self) -> str:
        elapsed = max(1e-6, time.monotonic() - self._start_t)
        done_delta = max(0.0, self.n - self._initial)
        parts: list[str] = [_fmt_duration(elapsed)]
        if done_delta > 0:
            rate = done_delta / elapsed
            if rate >= 1.0:
                parts.append(f"{rate:.2f} {self.unit}/s")
            else:
                parts.append(f"{1.0 / max(rate, 1e-9):.1f} s/{self.unit}")
            if self.total is not None and self.total > self.n:
                eta = (self.total - self.n) / max(rate, 1e-9)
                parts.append(f"ETA {_fmt_duration(eta)}")
        if self._postfix:
            parts.append(self._postfix)
        return " · ".join(parts)

    def _push(self, *, status: str, force: bool) -> None:
        if self._run is None:
            return
        now = time.monotonic()
        if not force and self.mininterval > 0 and (now - self._last_push_t) < self.mininterval:
            return
        self._last_push_t = now
        try:
            self._run.progress(
                self.name,
                self.n,
                total=self.total,
                label=self.desc or self.name,
                unit=self.unit,
                status=status,
                detail=self._build_detail(),
            )
        except Exception:  # noqa: BLE001
            pass


def tqdm(
    iterable: Iterable[Any] | None = None,
    *,
    run: Any = None,
    name: str | None = None,
    desc: str = "",
    total: float | None = None,
    unit: str = "it",
    initial: float = 0,
    mininterval: float = 1.0,
    local_tqdm: bool = True,
    **tqdm_kwargs: Any,
) -> ProgressBar:
    """Create a `tqdm`-style progress bar, optionally bound to an STM `Run`."""
    return ProgressBar(
        iterable,
        run=run,
        name=name,
        desc=desc,
        total=total,
        unit=unit,
        initial=initial,
        mininterval=mininterval,
        local_tqdm=local_tqdm,
        **tqdm_kwargs,
    )
