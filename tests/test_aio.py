# SPDX-License-Identifier: AGPL-3.0-or-later

import asyncio

from conftest import AsyncSender, make_settings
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


async def test_an_empty_config_does_not_rewrite_the_run_row(tmp_path):
    sender = AsyncSender()
    run = await AsyncRun.create(make_settings(tmp_path), sender=sender)
    assert [p for p in sender.paths() if p.endswith("/runs")] == []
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
