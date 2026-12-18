"""fetch_page, critic, corroborate, and open-domain planning."""

from __future__ import annotations

from research_agent.graph import planner, run_agent
from research_agent.tools import corroborate_claims, critic_review, fetch_page


def test_fetch_page_ok(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._fetch_url",
        lambda url: ("Example", "Battery storage costs fell in recent years according to analysts."),
    )
    res = fetch_page("https://example.com/battery")
    assert res["status"] == "ok"
    assert "Battery storage" in res["text"]
    assert res["title"] == "Example"


def test_fetch_page_invalid():
    res = fetch_page("not-a-url")
    assert res["status"] == "empty"


def test_critic_flags_single_source():
    evidence = [
        {
            "kind": "web",
            "topic": "solar",
            "title": "Solar guide",
            "url": "https://a.example",
            "snippet": "Solar farms produce power for the grid.",
        }
    ]
    res = critic_review("solar", evidence=evidence)
    assert res["status"] == "ok"
    assert "single_source" in res["flags"]


def test_corroborate_marks_overlapping_web():
    evidence = [
        {
            "kind": "web",
            "topic": "battery",
            "title": "A",
            "url": "https://a.example",
            "snippet": "Lithium battery storage costs declined globally this decade.",
        },
        {
            "kind": "web",
            "topic": "battery",
            "title": "B",
            "url": "https://b.example",
            "snippet": "Global lithium battery storage costs declined for utilities.",
        },
    ]
    res = corroborate_claims("battery", evidence=evidence)
    assert res["status"] == "ok"
    assert all(e.get("corroborated") for e in res["evidence"])


def test_open_domain_planner_skips_corpus_search():
    out = planner(
        {
            "question": "What are the latest battery storage costs?",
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
            "mode": "",
            "intent": "",
        }
    )
    types = [t["type"] for t in out["tasks"]]
    assert "search" not in types
    assert "verify" not in types
    assert "web_search" in types
    assert "critic" in types
    assert "corroborate" in types


def test_open_domain_run_collects_web(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [
            {
                "title": "Battery costs",
                "href": "https://example.com/battery",
                "body": "Lithium battery storage costs declined globally for utilities.",
            },
            {
                "title": "Storage report",
                "href": "https://example.com/storage",
                "body": "Battery storage costs declined globally across markets.",
            },
        ],
    )
    monkeypatch.setattr(
        "research_agent.tools._fetch_url",
        lambda url: ("Page", "Lithium battery storage costs declined globally for utilities and markets."),
    )
    state = run_agent("What are the latest battery storage costs?")
    assert state.get("mode") == "research"
    web = [e for e in state["evidence"] if e.get("kind") in ("web", "page")]
    assert web
    assert state["steps"] >= 3
