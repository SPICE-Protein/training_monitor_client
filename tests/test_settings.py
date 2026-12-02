# SPDX-License-Identifier: AGPL-3.0-or-later

import os

import pytest

from training_monitor_client.settings import ConfigError, resolve


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ("SPICE_MONITOR_URL", "SPICE_MONITOR_TOKEN", "SPICE_PROJECT",
                 "SPICE_RUN", "SPICE_MONITOR_MODE", "SPICE_MONITOR_SPOOL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def test_the_environment_can_carry_every_credential(monkeypatch):
    monkeypatch.setenv("SPICE_MONITOR_URL", "https://m.example/")
    monkeypatch.setenv("SPICE_MONITOR_TOKEN", "spice_t")
    monkeypatch.setenv("SPICE_PROJECT", "p")
    monkeypatch.setenv("SPICE_RUN", "1hyq")
    s = resolve()
    assert s.server == "https://m.example"
    assert s.token == "spice_t"
    assert s.project == "p"
    assert s.run == "1hyq"
    assert s.name == "1hyq"
    assert s.online


def test_an_argument_beats_the_environment(monkeypatch):
    monkeypatch.setenv("SPICE_MONITOR_URL", "https://wrong.example")
    s = resolve(server="https://right.example", token="t", project="p")
    assert s.server == "https://right.example"


def test_project_is_required():
    with pytest.raises(ConfigError, match="project"):
        resolve(token="t")


def test_online_needs_a_token():
    with pytest.raises(ConfigError, match="token"):
        resolve(project="p")


def test_offline_does_not_need_a_token():
    s = resolve(project="p", mode="offline")
    assert not s.online
    assert not s.disabled


def test_disabled_is_its_own_mode():
    s = resolve(project="p", mode="disabled")
    assert s.disabled


def test_an_unknown_mode_is_rejected():
    with pytest.raises(ConfigError, match="mode"):
        resolve(project="p", token="t", mode="sometimes")


def test_a_generated_run_is_stamped_and_unique():
    a = resolve(project="p", token="t")
    b = resolve(project="p", token="t")
    assert a.run != b.run
    assert len(a.run) >= 15


def test_the_spool_path_is_derived_from_project_and_run(tmp_path):
    s = resolve(project="my proj/1", token="t", run="a:b",
                spool_dir=str(tmp_path))
    assert s.spool_path == os.path.join(
        str(tmp_path), "my_proj_1_a_b.jsonl")


def test_the_default_spool_lives_in_the_cache(tmp_path):
    s = resolve(project="p", token="t")
    assert s.spool_dir == os.path.join(str(tmp_path), "spice-monitor")
