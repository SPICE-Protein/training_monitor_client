# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import os

import pytest

from conftest import Sender, make_settings
from training_monitor_client.run import Run, _manifest
from training_monitor_client.spool import Spool


def _metrics_calls(sender):
    return [call for call in sender.calls
            if call[0].endswith("/ingest/metrics")]


def _points(sender):
    body = _metrics_calls(sender)[0][1]
    return {(p["key"], p["step"]): p["value"] for p in body["points"]}


def test_init_registers_the_run_with_its_config(tmp_path):
    settings = make_settings(tmp_path, config={"lr": 3e-4})
    sender = Sender()
    run = Run(settings, sender=sender)
    path, body, _ = sender.calls[0]
    assert path == "/api/v1/projects/p/runs"
    assert body["key"] == "r"
    assert body["config"] == {"lr": 3e-4}
    assert body["state"] == "running"
    run.finish()


def test_an_empty_config_registers_without_a_config_field(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    calls = [c for c in sender.calls if c[0].endswith("/runs")]
    assert len(calls) == 1
    assert "config" not in calls[0][1]
    run.finish()


def test_tags_are_registered_with_the_run(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path, tags=["baseline"]), sender=sender)
    body = [c for c in sender.calls if c[0].endswith("/runs")][0][1]
    assert body["tags"] == ["baseline"]
    run.finish()


def test_a_flush_sends_every_finite_value_at_one_step(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    run.log(7, metrics={"loss": 0.5}, lr=1e-3, note="fast")
    assert run.sync()
    assert _points(sender) == {("loss", 7.0): 0.5, ("lr", 7.0): 1e-3}
    run.finish()


def test_a_nan_never_reaches_the_wire(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    run.log(1, loss=math.nan, acc=0.9)
    assert run.sync()
    assert set(_points(sender)) == {("acc", 1.0)}
    run.finish()


def test_a_successful_flush_empties_the_spool(tmp_path):
    settings = make_settings(tmp_path)
    run = Run(settings, sender=Sender())
    run.log(1, loss=0.5)
    assert Spool(settings.spool_path, settings.spool_bytes).load() != []
    assert run.sync()
    assert Spool(settings.spool_path, settings.spool_bytes).load() == []
    run.finish()


def test_a_failed_flush_keeps_the_points_for_the_next_run(tmp_path):
    settings = make_settings(tmp_path)
    down = Sender(fail={"ingest/metrics": 503})
    run = Run(settings, sender=down)
    run.log(3, loss=0.2)
    assert not run.sync()
    run.writer.stop()

    sender = Sender()
    resumed = Run(settings, sender=sender)
    assert resumed.sync()
    assert _points(sender) == {("loss", 3.0): 0.2}
    resumed.finish()


def test_offline_spools_and_posts_nothing(tmp_path):
    settings = make_settings(tmp_path, mode="offline", token="")
    run = Run(settings)
    run.log(2, loss=0.3)
    records = Spool(settings.spool_path, settings.spool_bytes).load()
    assert [r["value"] for r in records] == [0.3]
    assert not run.sync()


def test_disabled_writes_nothing_at_all(tmp_path):
    settings = make_settings(tmp_path, mode="disabled", token="")
    run = Run(settings)
    run.log(1, loss=1.0)
    assert not run.sync()
    assert not os.path.exists(settings.spool_path)
    assert run.log_config({"lr": 1}) is False
    assert run.summary(status="running") is False


def test_disabled_ignores_a_sender_it_was_given(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path, mode="disabled", token=""), sender=sender)
    run.log(1, loss=1.0)
    assert sender.calls == []
    assert not run.sync()


def test_finish_sends_the_final_state_and_closes(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    run.finish("failed")
    heartbeat = [call for call in sender.calls
                 if call[0].endswith("/ingest/heartbeat")]
    assert heartbeat[0][1] == {"run": "r", "data": {}, "state": "failed"}
    assert sender.closed


def test_finish_is_idempotent(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    run.finish()
    before = len(sender.calls)
    run.finish()
    assert len(sender.calls) == before


def test_log_config_merges_into_what_the_run_started_with(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path, config={"lr": 1.0}), sender=sender)
    assert run.log_config({"batch": 8})
    last = [call for call in sender.calls if call[0].endswith("/runs")][-1]
    assert last[1]["config"] == {"lr": 1.0, "batch": 8}
    run.finish()


def test_a_rejected_config_is_reported_as_false(tmp_path):
    sender = Sender(status=422)
    run = Run(make_settings(tmp_path), sender=sender)
    assert not run.log_config({"lr": 1.0})
    run.writer.stop()


def test_a_structure_is_uploaded_with_its_media_type(tmp_path):
    pdb = tmp_path / "1hyq.pdb"
    pdb.write_text("ATOM")
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    assert run.log_structure(str(pdb))
    _, body, _ = [c for c in sender.calls
                  if c[0].endswith("/ingest/media")][0]
    assert body["content_type"] == "chemical/x-pdb"
    assert body["params"] == {"run": "r", "key": "structure", "step": 0.0}
    assert body["size"] == 4
    run.finish()


def test_a_missing_media_file_is_a_failure_not_an_exception(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    assert not run.log_image("figure", str(tmp_path / "missing.png"))
    run.finish()


def test_a_dataset_registers_and_versions_in_two_calls(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("hello")
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    assert run.log_dataset("corpus", str(data))
    paths = [p for p in sender.paths() if "/datasets" in p]
    assert paths == ["/api/v1/projects/p/datasets",
                     "/api/v1/projects/p/datasets/d1/versions"]
    version = [c for c in sender.calls if c[0].endswith("/versions")][0][1]
    assert version["manifest"][0]["path"] == "a.txt"
    assert version["manifest"][0]["size"] == 5
    run.finish()


def test_finish_reports_whether_points_are_left(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    run.log(1, loss=0.5)
    assert run.pending == 1
    assert run.finish() is True
    assert run.pending == 0


def test_finish_reports_a_failed_final_flush(tmp_path):
    settings = make_settings(tmp_path)
    run = Run(settings, sender=Sender(fail={"ingest/metrics": 503}))
    run.log(1, loss=0.5)
    assert run.finish() is False
    assert Spool(settings.spool_path, settings.spool_bytes).load()


def test_a_context_manager_marks_a_raise_as_failed(tmp_path):
    sender = Sender()
    with pytest.raises(ZeroDivisionError):
        with Run(make_settings(tmp_path), sender=sender):
            raise ZeroDivisionError
    heartbeat = [c for c in sender.calls
                 if c[0].endswith("/ingest/heartbeat")]
    assert heartbeat[-1][1]["state"] == "failed"


def test_a_capped_manifest_warns_that_the_version_is_partial(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (data / name).write_text(name)
    with pytest.warns(RuntimeWarning, match="capped at 2"):
        manifest = _manifest(str(data), cap=2)
    assert len(manifest) == 2


def test_an_artifact_can_be_a_pointer_without_bytes(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    assert run.log_artifact("weights", uri="s3://bucket/w", kind="model")
    body = [c for c in sender.calls if c[0].endswith("/artifacts")][0][1]
    assert body["uri"] == "s3://bucket/w"
    assert body["run"] == "r"
    assert body["role"] == "output"
    run.finish()


def test_upload_files_posts_destinations_and_sizes(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metrics.csv").write_text("step,key,value\n")
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    ok = run.upload_files({"runs/r/metrics.csv": str(run_dir / "metrics.csv")})
    assert ok
    path, body, _ = [c for c in sender.calls
                     if c[0].endswith("/files/upload")][0]
    assert path == "/api/v1/projects/p/files/upload"
    assert body["files"] == {"runs/r/metrics.csv": 15}
    assert body["overwrite"] is True


def test_import_path_names_the_importer_and_run(tmp_path):
    sender = Sender()
    run = Run(make_settings(tmp_path), sender=sender)
    assert run.import_path("visualdl", "runs/r", run="r")
    path, body, _ = [c for c in sender.calls
                     if c[0].endswith("/files/import")][0]
    assert body == {"importer": "visualdl", "path": "runs/r", "run": "r"}
