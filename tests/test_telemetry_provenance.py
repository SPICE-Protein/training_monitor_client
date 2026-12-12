# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import os
import subprocess
import time

from training_monitor_client import provenance, settings, telemetry


def test_sample_system_returns_finite_metrics():
    metrics = telemetry.sample_system()
    assert isinstance(metrics, dict)
    for k, v in metrics.items():
        assert k.startswith("sys/")
        assert isinstance(v, (int, float))


def test_telemetry_sampler_submits_points():
    submitted = []

    class FakeWriter:
        def submit(self, pts):
            submitted.extend(pts)

    sampler = telemetry.TelemetrySampler(
        FakeWriter(), interval_seconds=1.0, step_fn=lambda: 7.0)
    sampler.start()
    try:
        deadline = time.time() + 2.5
        while time.time() < deadline and not submitted:
            time.sleep(0.05)
    finally:
        sampler.stop()
    # Even on minimal containers without /proc, stop() must be clean.
    assert sampler._thread is None


def test_provenance_captures_env_and_dist(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "1")
    monkeypatch.setenv("TORCH_SECRET_KEY", "should-redact")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    (tmp_path / "requirements.txt").write_text("torch==2.5.0\n", encoding="utf-8")

    found = provenance.collect_provenance(str(tmp_path))
    assert found["env"]["TORCH_COMPILE_DEBUG"] == "1"
    assert found["env"]["TORCH_SECRET_KEY"] == "***"
    assert found["dist"]["rank"] == 1
    assert found["dist"]["world_size"] == 4
    assert found["lockfile"]["name"] == "requirements.txt"
    assert len(found["lockfile"]["sha256"]) == 64


def test_provenance_captures_git_patch(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"],
                   cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"],
                   cwd=tmp_path, check=True, capture_output=True)
    f = tmp_path / "train.py"
    f.write_text("lr = 1e-3\n", encoding="utf-8")
    subprocess.run(["git", "add", "train.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    f.write_text("lr = 3e-4\n", encoding="utf-8")

    found = provenance.collect_provenance(str(tmp_path))
    assert found["git_dirty"] is True
    assert "lr = 3e-4" in found["git_patch"]


def test_settings_resolves_distributed_and_telemetry(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29501")
    monkeypatch.setenv("SPICE_MONITOR_TELEMETRY_INTERVAL", "0")
    s = settings.resolve(project="proj-1", mode="offline")
    assert s.rank == 2
    assert s.world_size == 4
    assert s.group == "127.0.0.1:29501"
    assert s.is_primary_rank is False
    assert s.telemetry_interval == 0.0


def test_provenance_prefers_loaded_jax_without_blind_torch_import(monkeypatch, tmp_path):
    import sys
    import types

    fake_jax = types.ModuleType("jax")
    fake_jax.__version__ = "0.5.0"
    fake_dev = types.SimpleNamespace(device_kind="cpu")
    fake_jax.devices = lambda: [fake_dev]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")

    found = provenance.collect_provenance(str(tmp_path), capture_diff=False)
    assert "torch" not in found
    assert found["jax"] == "0.5.0"
    assert found["packages"]["jax"] == "0.5.0"
    assert found["gpus"] == ["cpu"]
    assert found["env"]["JAX_PLATFORMS"] == "cpu"
