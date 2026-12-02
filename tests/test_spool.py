# SPDX-License-Identifier: AGPL-3.0-or-later

import json

from training_monitor_client.spool import Spool


def _spool(tmp_path, limit=1_000_000):
    return Spool(str(tmp_path / "run.jsonl"), limit)


def test_records_come_back_in_write_order(tmp_path):
    spool = _spool(tmp_path)
    spool.append([{"step": 0}, {"step": 1}])
    spool.append([{"step": 2}])
    assert [r["step"] for r in spool.load()] == [0, 1, 2]


def test_save_replaces_the_file(tmp_path):
    spool = _spool(tmp_path)
    spool.append([{"step": 0}, {"step": 1}])
    spool.save([{"step": 1}])
    assert spool.load() == [{"step": 1}]


def test_an_empty_spool_loads_as_nothing(tmp_path):
    assert _spool(tmp_path).load() == []


def test_a_half_written_line_is_skipped(tmp_path):
    spool = _spool(tmp_path)
    spool.append([{"step": 0}])
    with open(spool.path, "a", encoding="utf-8") as f:
        f.write('{"step": 1, "val')
    assert spool.load() == [{"step": 0}]


def test_clear_removes_the_file(tmp_path):
    spool = _spool(tmp_path)
    spool.append([{"step": 0}])
    spool.clear()
    assert spool.load() == []


def test_trim_keeps_the_newest_records_that_fit(tmp_path):
    spool = _spool(tmp_path, limit=40)
    records = [{"step": i, "pad": "x" * 10} for i in range(10)]
    kept = spool.trim(records)
    assert kept
    assert kept[-1] == records[-1]
    assert kept[0] is not records[0]
    assert len(kept) < len(records)


def test_trim_on_a_small_set_keeps_everything(tmp_path):
    spool = _spool(tmp_path)
    records = [{"step": 0}, {"step": 1}]
    assert spool.trim(records) == records


def test_records_are_one_json_object_per_line(tmp_path):
    spool = _spool(tmp_path)
    spool.append([{"key": "loss", "step": 1, "value": 0.5}])
    with open(spool.path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["key"] == "loss"
