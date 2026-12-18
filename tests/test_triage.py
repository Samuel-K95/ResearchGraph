"""Triage layer: simple answers skip the research agent loop."""

from __future__ import annotations

from research_agent.graph import run_agent
from research_agent.triage import classify_intent, triage_question


def test_greeting_is_simple():
    result = triage_question("Hello!")
    assert result["intent"] == "simple"
    assert result["answer"]
    assert "research" in result["answer"].lower() or "help" in result["answer"].lower()


def test_meta_help_is_simple():
    result = triage_question("What can you do?")
    assert result["intent"] == "simple"
    assert result["mode"] == "simple"


def test_definition_is_simple():
    result = triage_question("What is a capacity factor?")
    assert result["intent"] == "simple"
    assert "capacity factor" in result["answer"].lower()


def test_solar_comparison_is_research():
    assert classify_intent("Compare solar and wind power for a small town") == "research"
    result = triage_question("Compare solar and wind power for a small town")
    assert result["intent"] == "research"
    assert result["answer"] == ""


def test_open_domain_research():
    assert classify_intent("What are the latest battery storage costs in 2024?") == "research"


def test_vague_clarify():
    result = triage_question("Tell me about it")
    assert result["intent"] == "clarify"
    assert "?" in result["answer"]


def test_run_agent_greeting_skips_tools(monkeypatch):
    called = {"n": 0}

    def boom(query: str):
        called["n"] += 1
        raise AssertionError("tools must not run for simple triage")

    monkeypatch.setattr("research_agent.tools._ddg_text", boom)
    state = run_agent("Hi there")
    assert called["n"] == 0
    assert state["steps"] == 0
    assert state.get("mode") == "simple"
    assert state["report"]["answer"]
    assert state["report"].get("mode") == "simple"
    assert state["status"] == "complete"


def test_run_agent_research_still_runs(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    state = run_agent("Compare solar and wind power for a small town")
    assert state.get("mode") == "research"
    assert state["steps"] >= 4
    assert state["report"].get("mode") == "research"
