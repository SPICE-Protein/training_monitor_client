# SPDX-License-Identifier: AGPL-3.0-or-later

import training_monitor_client as tm


def _init(tmp_path, **overrides):
    values = dict(project="p", run="r", mode="disabled", token="",
                  spool_dir=str(tmp_path))
    values.update(overrides)
    return tm.init(**values)


def test_init_captures_provenance_by_default(tmp_path):
    run = _init(tmp_path)
    provenance = run.settings.config["provenance"]
    assert provenance["host"]
    assert provenance["python"]
    assert provenance["cwd"]


def test_init_can_skip_provenance(tmp_path):
    run = _init(tmp_path, capture_provenance=False)
    assert "provenance" not in run.settings.config


def test_a_caller_supplied_provenance_is_kept(tmp_path):
    run = _init(tmp_path, config={"provenance": {"host": "mine"}})
    assert run.settings.config["provenance"] == {"host": "mine"}
