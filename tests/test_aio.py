# SPDX-License-Identifier: AGPL-3.0-or-later

import asyncio
import threading

import pytest

from conftest import AsyncSender, Sender, make_settings
from training_monitor_client.aio import AsyncRun
from training_monitor_client.spool import Spool


def _points(sender):
    body = [call for call in sender.calls
            if call[0].endswith("/ingest/metrics")][0][1]
    return {(p["key"], p["step"]): p["value"] for p in body["points"]}


async def test_init_registers_the_run_with_its_config(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(
        make_settings(tmp_path, config={"lr": 3e-4}), sender=sender)
    assert sender.calls[0][0] == "/api/v1/projects/p/runs"
    assert sender.calls[0][1]["key"] == "r"
    assert sender.calls[0][1]["config"] == {"lr": 3e-4}
    await run.finish()


async def test_an_empty_config_registers_without_a_config_field(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    calls = [c for c in sender.calls if c[0].endswith("/runs")]
    assert len(calls) == 1
    assert "config" not in calls[0][1]
    await run.finish()


async def test_tags_are_registered_with_the_run(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(
        make_settings(tmp_path, tags=["baseline"]), sender=sender)
    body = [c for c in sender.calls if c[0].endswith("/runs")][0][1]
    assert body["tags"] == ["baseline"]
    await run.finish()


async def test_log_queues_and_sync_sends_it(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    await run.log(4, metrics={"loss": 0.25}, acc=0.75)
    assert await run.sync()
    assert _points(sender) == {("loss", 4.0): 0.25, ("acc", 4.0): 0.75}
    await run.finish()


async def test_a_finished_run_does_not_accept_more_points(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    await run.finish()
    await run.log(5, loss=1.0)
    assert not [p for p in sender.paths() if p.endswith("/ingest/metrics")]


async def test_a_failed_flush_leaves_the_points_for_a_second_run(tmp_path):
    settings = make_settings(tmp_path)
    down = AsyncSender(fail={"ingest/metrics": 503})
    run = await AsyncRun.create(settings, sender=down)
    await run.log(3, loss=0.2)
    assert not await run.sync()
    await run.writer.stop()

    sender = AsyncSender()
    resumed = await AsyncRun.create(settings, sender=sender)
    assert await resumed.sync()
    assert _points(sender) == {("loss", 3.0): 0.2}
    await resumed.finish()


async def test_offline_spools_without_a_socket(tmp_path):
    settings = make_settings(tmp_path, mode="offline", token="")
    run = await AsyncRun.create(settings)
    await run.log(2, loss=0.3)
    assert [r["value"] for r in
            Spool(settings.spool_path, settings.spool_bytes).load()] == [0.3]
    await run.finish()


async def test_the_worker_flushes_on_its_own(tmp_path):
    sender = AsyncSender()
    settings = make_settings(tmp_path, flush_seconds=0.2)
    run = await AsyncRun.create(settings, sender=sender)
    await run.log(1, loss=0.5)
    for _ in range(50):
        if [p for p in sender.paths() if p.endswith("/ingest/metrics")]:
            break
        await asyncio.sleep(0.02)
    assert _points(sender) == {("loss", 1.0): 0.5}
    await run.finish()


async def test_finish_sends_the_state_and_closes(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    await run.finish("failed")
    heartbeat = [c for c in sender.calls
                 if c[0].endswith("/ingest/heartbeat")]
    assert heartbeat[0][1]["state"] == "failed"
    assert sender.closed


class _YieldingSender(AsyncSender):
    """Yields between reading a batch and recording it, like a real socket."""

    async def post_json(self, path, body):
        await asyncio.sleep(0)
        return Sender.post_json(self, path, body)


async def test_two_flushes_at_once_send_every_point_once(tmp_path):
    sender = _YieldingSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    for step in range(11):
        await run.log(step, **{f"m{index}": 0.5 for index in range(100)})
    assert await asyncio.gather(run.sync(), run.sync()) == [True, True]
    points = [p for c in sender.calls if c[0].endswith("/ingest/metrics")
              for p in c[1]["points"]]
    assert len(points) == 1100
    assert len({(p["key"], p["step"]) for p in points}) == 1100
    await run.finish()


async def test_spool_writes_run_off_the_event_loop(tmp_path, monkeypatch):
    run = await AsyncRun.create(make_settings(tmp_path), sender=AsyncSender())
    threads = []
    original = run.writer.spool.append

    def record(points):
        threads.append(threading.get_ident())
        original(points)

    monkeypatch.setattr(run.writer.spool, "append", record)
    await run.log(1, loss=0.5)
    assert threads and threads[0] != threading.get_ident()
    await run.finish()


async def test_finish_reports_whether_points_are_left(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    await run.log(1, loss=0.5)
    assert run.pending == 1
    assert await run.finish() is True
    assert run.pending == 0


async def test_finish_reports_a_failed_final_flush(tmp_path):
    settings = make_settings(tmp_path)
    run = await AsyncRun.create(
        settings, sender=AsyncSender(fail={"ingest/metrics": 503}))
    await run.log(1, loss=0.5)
    assert await run.finish() is False
    assert Spool(settings.spool_path, settings.spool_bytes).load()


async def test_an_async_context_manager_marks_a_raise_as_failed(tmp_path):
    sender = AsyncSender()
    with pytest.raises(ZeroDivisionError):
        async with await AsyncRun.create(make_settings(tmp_path),
                                         sender=sender):
            raise ZeroDivisionError
    heartbeat = [c for c in sender.calls
                 if c[0].endswith("/ingest/heartbeat")]
    assert heartbeat[-1][1]["state"] == "failed"


async def test_a_dataset_reads_files_off_the_loop(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("hello")
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    assert await run.log_dataset("corpus", str(data))
    paths = [p for p in sender.paths() if "/datasets" in p]
    assert paths == ["/api/v1/projects/p/datasets",
                     "/api/v1/projects/p/datasets/d1/versions"]
    await run.finish()
