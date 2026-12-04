# SPDX-License-Identifier: AGPL-3.0-or-later

"""This client against the real monitor app, when the server is installed.

The unit tests pin the payloads the client builds. This one pins the other
half: that those payloads are the ones the API accepts, along paths that
exist, with the scopes a project ingest token really has.

The server lives in its own repository, so the test skips when `spice_monitor`
is not importable. To run it, use an environment that has both:

    cd ../training_monitor && uv sync --all-extras
    uv pip install --python .venv/bin/python -e ../training_monitor_client
    cd ../training_monitor_client && ../training_monitor/.venv/bin/python -m pytest
"""
import asyncio

import pytest

pytest.importorskip("spice_monitor",
                    reason="run with the monitor server installed")

from fastapi.testclient import TestClient  # noqa: E402

from spice_monitor.auth.passwords import hash_password  # noqa: E402
from spice_monitor.server.app import create_app  # noqa: E402
from spice_monitor.store import db, users  # noqa: E402
from spice_monitor.store.db import init_sync  # noqa: E402

from training_monitor_client.run import Run  # noqa: E402
from training_monitor_client.settings import Settings  # noqa: E402
from training_monitor_client.transport import SyncTransport  # noqa: E402

PASSWORD = "correct horse battery"


def _seed_user(db_path: str) -> None:
    async def go():
        async with db.connect(db_path) as conn:
            await users.create(conn, "u1", "a@b", "a",
                               hash_password(PASSWORD), 0.0)
            await conn.commit()

    asyncio.run(go())


@pytest.fixture()
def sdk(tmp_path):
    db_path = str(tmp_path / "m.db")
    init_sync(db_path)
    _seed_user(db_path)
    app = create_app(db_path, frontend_dir=str(tmp_path / "nofront"),
                     watch=False)
    with TestClient(app) as client:
        client.post("/api/v1/auth/login",
                    json={"email": "a@b", "password": PASSWORD})
        org = client.post("/api/v1/orgs",
                          json={"slug": "lab", "name": "Lab"}).json()
        project = client.post("/api/v1/projects", json={
            "org_id": org["id"], "slug": "posttrain", "name": "Posttrain",
            "config": {}}).json()
        made = client.post("/api/v1/auth/tokens", json={
            "name": "kernel", "scopes": ["write", "ingest"],
            "project_id": project["id"]}).json()
        yield client, project["id"], made["token"]


def _run(client, pid, key):
    runs = client.get(f"/api/v1/projects/{pid}/runs").json()["runs"]
    return [r for r in runs if r["key"] == key][0]


def test_a_metric_and_a_structure_reach_the_dashboard(sdk, tmp_path):
    client, pid, token = sdk
    sender = SyncTransport("http://testserver", token, retries=0,
                           client=client)
    settings = Settings(server="http://testserver", token=token, project=pid,
                        run="1hyq", name="1HYQ",
                        config={"lr": 3e-4}, tags=["baseline"],
                        spool_dir=str(tmp_path / "spool"),
                        flush_seconds=60.0)
    pdb = tmp_path / "1hyq.pdb"
    pdb.write_text("ATOM      1  CA  ALA A   1\n")

    run = Run(settings, sender=sender)
    run.log(3, loss=0.5, acc=0.9)
    assert run.sync()
    assert run.log_structure(str(pdb))
    run.finish("finished")

    row = _run(client, pid, "1hyq")
    assert row["state"] == "finished"
    assert row["config"]["lr"] == 3e-4
    assert row["tags"] == ["baseline"]
    detail = client.get(f"/api/v1/runs/{row['id']}").json()
    assert {"loss", "acc"} <= set(detail["keys"])
    series = client.get(f"/api/v1/runs/{row['id']}/metrics",
                        params={"keys": "loss"}).json()["series"]
    assert series["loss"] == [[3.0, 0.5]]
    media = client.get(f"/api/v1/runs/{row['id']}/media").json()["media"]
    assert [m["key"] for m in media] == ["structure"]


def test_a_summary_field_lands_in_the_run_row(sdk, tmp_path):
    client, pid, token = sdk
    sender = SyncTransport("http://testserver", token, retries=0,
                           client=client)
    settings = Settings(server="http://testserver", token=token, project=pid,
                        run="3bh0", spool_dir=str(tmp_path / "spool"),
                        flush_seconds=60.0)
    run = Run(settings, sender=sender)
    run.summary(episodes=12, best_q=0.81)
    run.finish()
    row = _run(client, pid, "3bh0")
    assert row["summary"]["episodes"] == 12
    assert row["summary"]["best_q"] == 0.81
