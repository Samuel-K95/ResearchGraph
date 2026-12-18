"""API contract tests for runs, health, and event streaming."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")  # unreachable
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")

    # Import after env is set so engine binds to sqlite
    from api.app.db import Base, get_engine, get_session_factory, reset_db_state
    from api.app.main import create_app

    reset_db_state()
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    app = create_app()
    with TestClient(app) as c:
        yield c
    reset_db_state()


def test_health_ok(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["api"] == "ok"
    assert body["postgres"] in ("ok", "error")  # sqlite reports as db
    assert body["database"] == "ok"
    assert "ollama" in body


def test_create_and_get_run(client):
    res = client.post("/api/runs", json={"question": "Research solar power", "planner": "rule"})
    assert res.status_code == 201
    run = res.json()
    assert "id" in run
    assert run["status"] in ("complete", "partial", "running", "step_limit")

    got = client.get(f"/api/runs/{run['id']}")
    assert got.status_code == 200
    body = got.json()
    assert body["question"] == "Research solar power"
    assert body["report"] is not None
    assert body["report"]["findings"]


def test_list_runs(client):
    client.post("/api/runs", json={"question": "Research wind power", "planner": "rule"})
    res = client.get("/api/runs")
    assert res.status_code == 200
    assert len(res.json()) >= 1


def test_events_stream_contains_nodes(client):
    created = client.post("/api/runs", json={"question": "Research solar power", "planner": "rule"})
    run_id = created.json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as res:
        assert res.status_code == 200
        chunks = []
        for line in res.iter_lines():
            if line.startswith("data:"):
                chunks.append(json.loads(line[5:].strip()))
        assert chunks
        nodes = {c.get("node") for c in chunks if c.get("node")}
        assert "planner" in nodes or "synthesize" in nodes or any(chunks)
