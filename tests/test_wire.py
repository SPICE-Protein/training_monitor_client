# SPDX-License-Identifier: AGPL-3.0-or-later

import math

from training_monitor_client import wire


def test_points_keep_every_finite_number():
    points = wire.points(3, {"loss": 0.5, "lr": 1e-4, "note": "fast"})
    assert [(p["key"], p["step"], p["value"]) for p in points] == [
        ("loss", 3.0, 0.5), ("lr", 3.0, 1e-4)]


def test_a_nan_or_inf_is_dropped_not_serialised():
    points = wire.points(1, {"a": math.nan, "b": math.inf,
                             "c": -math.inf, "d": 1})
    assert [p["key"] for p in points] == ["d"]


def test_one_wall_time_covers_the_whole_step():
    points = wire.points(2, {"a": 1, "b": 2}, wall=99.5)
    assert {p["wall"] for p in points} == {99.5}


def test_a_missing_value_is_skipped():
    assert wire.points(1, {"a": None}) == []


def test_every_point_carries_a_unique_id():
    first = wire.points(1, {"a": 1, "b": 2})
    second = wire.points(1, {"a": 1, "b": 2})
    ids = [p["id"] for p in first + second]
    assert len(ids) == len(set(ids)) == 4
    def prefix(point):
        return point["id"].rsplit("-", 1)[0]

    assert prefix(first[0]) == prefix(first[1])
    assert prefix(first[0]) != prefix(second[0])


def test_metrics_body_names_the_run():
    assert wire.metrics_body("1hyq", [{"key": "a"}]) == {
        "run": "1hyq", "points": [{"key": "a"}]}


def test_a_run_body_can_leave_the_config_alone():
    body = wire.run_body("r", "R", None, tags=["baseline"])
    assert "config" not in body
    assert body["tags"] == ["baseline"]


def test_an_explicit_empty_config_is_sent_as_a_clear():
    assert wire.run_body("r", "R", {})["config"] == {}


def test_a_heartbeat_omits_an_empty_state():
    assert "state" not in wire.heartbeat_body("r", {"episodes": 3})
    assert wire.heartbeat_body("r", {}, "finished")["state"] == "finished"


def test_transient_statuses_retry():
    for status in (0, 408, 429, 500, 502, 503, 504):
        assert wire.classify(status) == "retry"


def test_success_is_ok_and_a_permanent_rejection_is_drop():
    assert wire.classify(204) == "ok"
    assert wire.classify(201) == "ok"
    for status in (400, 401, 403, 404, 409, 413, 422):
        assert wire.classify(status) == "drop"


def test_retry_after_is_read_and_capped():
    assert wire.retry_after({"retry-after": "3"}) == 3.0
    assert wire.retry_after({"retry-after": "9999"}) == 60.0
    assert wire.retry_after({"retry-after": "soon"}) is None
    assert wire.retry_after({}) is None
