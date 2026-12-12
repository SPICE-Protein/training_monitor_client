# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import json
import httpx
import training_monitor_client as tm
from training_monitor_client.logs import LogBuffer


def test_log_buffer_coalesces_carriage_returns():
    buf = LogBuffer()
    buf.feed_text("step 1\rstep 2\rstep 3\ndone\n", stream="stdout")
    lines = buf.take(10)
    assert [line["msg"] for line in lines] == ["step 3", "done"]
    assert [line["seq"] for line in lines] == [1, 2]


def test_run_captures_stdout_and_receives_stop_signal(tmp_path):
    posted: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted.append((request.url.path, body))
        if request.url.path.endswith("/ingest/heartbeat"):
            return httpx.Response(200, json={"ok": True, "action": "stop"})
        if request.url.path.endswith("/ingest/logs"):
            return httpx.Response(200, json={"ingested": len(body["lines"]),
                                             "action": "continue"})
        return httpx.Response(204)

    transport = tm.run.SyncTransport(
        "http://test", "tok",
        client=httpx.Client(base_url="http://test",
                            transport=httpx.MockTransport(handler)))
    settings = tm.resolve(
        server="http://test", token="tok", project="proj", run="r1",
        spool_dir=str(tmp_path), flush_seconds=60.0, log_flush_seconds=60.0,
        telemetry_interval=0)
    run = tm.Run(settings, sender=transport)
    print("hello from training")
    run.log_line("explicit structured line", level="WARN")
    assert run.stop_requested is False
    run.summary(step=5)
    assert run.stop_requested is True
    assert run.should_stop() is True
    run.finish("stopped")

    log_batches = [b for p, b in posted if p.endswith("/ingest/logs")]
    assert log_batches
    msgs = [item["msg"] for batch in log_batches for item in batch["lines"]]
    assert "hello from training" in msgs
    assert "explicit structured line" in msgs
