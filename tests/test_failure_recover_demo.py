"""Failure → retry → recover demo stays green."""

from __future__ import annotations

from research_agent.graph import run_agent
from research_agent.roles import ROLE_BY_TOOL, policies_snapshot
from research_agent.tools import default_tools, search_docs


def test_roles_map_tools():
    assert ROLE_BY_TOOL["web_search"] == "researcher"
    assert ROLE_BY_TOOL["critic"] == "critic"
    assert ROLE_BY_TOOL["corroborate"] == "verifier"
    assert ROLE_BY_TOOL["verify"] == "verifier"


def test_policies_snapshot_has_budgets():
    p = policies_snapshot()
    assert p["max_steps"] >= 1
    assert p["max_retries"] >= 1
    assert p["ok_always_advances"] is True
    assert "web_search" in p["empty_optional_tools_advance"]


def test_transient_search_error_retries_and_recovers(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [],
    )
    calls = {"n": 0}

    def flaky(query: str):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected transient failure")
        return search_docs(query)

    tools = default_tools()
    tools["search"] = flaky
    state = run_agent("Research solar power", tools=tools)
    assert any("retry" in h for h in state["history"])
    assert any("role=researcher" in h for h in state["history"])
    assert any("role=orchestrator" in h for h in state["history"])
    corpus = [e for e in state["evidence"] if e.get("kind") == "corpus"]
    assert corpus
    report = state["report"]
    assert "agents" in report
    assert "policies" in report
    assert "shared_state" in report
    assert report["shared_state"]["steps_budget"] == report["policies"]["max_steps"]
    assert report["status"] in ("complete", "partial")


def test_executor_events_tag_critic_and_verifier_roles(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [
            {
                "title": "Solar overview",
                "href": "https://example.com/solar",
                "body": "Solar capacity factor and costs for utility projects.",
            }
        ],
    )
    monkeypatch.setattr(
        "research_agent.tools._fetch_url",
        lambda url: ("Solar page", "Solar capacity factor discussion for projects."),
    )
    state = run_agent("Research solar power")
    hist = "\n".join(state["history"])
    assert "role=critic" in hist
    assert "role=verifier" in hist
    assert state["report"]["agents"]["critic"]["label"] == "Critic"
