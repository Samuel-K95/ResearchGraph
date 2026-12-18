"""Tests for web_search tool and enrichment loop."""

from __future__ import annotations

from research_agent.graph import build_graph, planner, run_agent
from research_agent.tools import default_tools, web_search


def test_web_search_ok(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [
            {
                "title": "  Solar <b>guide</b>  ",
                "href": "https://example.com/solar",
                "body": "Solar   farms   produce   power.  Extra words " + ("x " * 80),
            },
        ],
    )
    res = web_search("solar renewable energy")
    assert res["status"] == "ok"
    assert len(res["results"]) == 1
    assert res["results"][0]["url"] == "https://example.com/solar"
    assert "<b>" not in res["results"][0]["title"]
    assert "Solar guide" in res["results"][0]["title"]
    assert len(res["results"][0]["snippet"]) <= 230


def test_web_answer_formatting():
    from research_agent.summarize import build_answer

    text = build_answer(
        "Research wind",
        [
            {
                "kind": "corpus",
                "topic": "wind",
                "metric": "cost_usd_per_watt",
                "value": 1.5,
                "source": "Cost Report 2020",
                "doc": "d5",
            },
            {
                "kind": "web",
                "topic": "wind",
                "title": "Wind overview",
                "url": "https://example.com/wind",
                "snippet": "Wind turbines generate electricity for communities.",
            },
        ],
        [],
        "complete",
    )
    assert "External context (web)" in text
    assert "[Wind overview](https://example.com/wind)" in text


def test_web_search_empty(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    res = web_search("zzzz-no-hits")
    assert res["status"] == "empty"


def test_web_search_error(monkeypatch):
    def boom(query, max_results=3):
        raise RuntimeError("network down")

    monkeypatch.setattr("research_agent.tools._ddg_text", boom)
    res = web_search("solar")
    assert res["status"] == "error"


def test_planner_emits_web_search_after_verify():
    out = planner(
        {
            "question": "Compare solar and wind power",
            "tasks": [],
            "current": 0,
            "results": {},
            "evidence": [],
            "history": [],
            "unresolved": [],
            "retries": 0,
            "steps": 0,
            "last_status": "",
            "status": "running",
            "report": {},
            "next": "",
            "decide_mode": "rule",
        }
    )
    types = [t["type"] for t in out["tasks"]]
    assert types[:6] == ["search", "search", "verify", "verify", "web_search", "web_search"]
    assert types.count("critic") == 2
    assert types[-1] == "corroborate"


def test_enrichment_run_includes_web_evidence(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [
            {"title": "Wind overview", "href": "https://example.com/wind", "body": "Wind turbines generate electricity."},
        ],
    )
    tools = default_tools()
    state = run_agent("Research wind power", tools=tools)
    web_ev = [e for e in state["evidence"] if e.get("kind") == "web"]
    assert web_ev
    assert "example.com/wind" in web_ev[0]["url"]
    assert any("decide" in h for h in state["history"])
