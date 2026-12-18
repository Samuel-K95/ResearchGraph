"""Ollama planner validation and rule-based fallback tests (mocked HTTP)."""

from __future__ import annotations

import json

import httpx
import pytest

from api.app.ollama_client import ollama_generate_timeout, plan_with_ollama, probe_ollama
from api.app.services.runner import _ollama_plan_state


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=None)

    def json(self):
        return self._payload


def test_plan_valid_json(monkeypatch):
    tasks = [
        {"type": "search", "topic": "solar", "query": "solar"},
        {"type": "verify", "topic": "solar", "query": "solar"},
    ]

    def fake_post(self, url, **kwargs):
        return _FakeResponse({"response": json.dumps(tasks)})

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    result = plan_with_ollama("Research solar")
    assert result is not None
    assert len(result) == 3  # search + verify + auto web_search enrich
    assert result[0]["type"] == "search"
    assert result[0]["topic"] == "solar"
    assert result[2]["type"] == "web_search"


def test_plan_normalizes_solar_power_phrase(monkeypatch):
    tasks = [
        {"type": "search", "topic": "solar power", "query": "solar power"},
        {"type": "verify", "topic": "wind energy", "query": "wind energy"},
    ]

    def fake_post(self, url, **kwargs):
        return _FakeResponse({"response": json.dumps(tasks)})

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    result = plan_with_ollama("Compare solar and wind")
    assert result is not None
    assert result[0]["topic"] == "solar"
    assert result[0]["query"] == "solar"
    assert result[1]["topic"] == "wind"
    assert result[1]["query"] == "wind"
    assert any(t["type"] == "web_search" for t in result)


def test_plan_invalid_json_returns_none(monkeypatch):
    def fake_post(self, url, **kwargs):
        return _FakeResponse({"response": "not-json"})

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    assert plan_with_ollama("Research solar") is None


def test_plan_timeout_returns_none(monkeypatch):
    def fake_post(self, url, **kwargs):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    assert plan_with_ollama("Research solar") is None


def test_fallback_to_rule_when_ollama_fails(monkeypatch):
    monkeypatch.setattr("api.app.services.runner.plan_with_ollama", lambda q: None)
    planned = _ollama_plan_state("Research solar power")
    assert planned["tasks"]
    assert any(t["topic"] == "solar" for t in planned["tasks"])
    assert any("fallback=rule" in h for h in planned.get("history", []))


def test_probe_unavailable(monkeypatch):
    def fake_get(self, url):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    info = probe_ollama()
    assert info["status"] == "unavailable"


def test_generate_timeout_defaults_to_none(monkeypatch):
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    assert ollama_generate_timeout() is None
    monkeypatch.setenv("OLLAMA_TIMEOUT", "none")
    assert ollama_generate_timeout() is None
    monkeypatch.setenv("OLLAMA_TIMEOUT", "180")
    assert ollama_generate_timeout() == 180.0
