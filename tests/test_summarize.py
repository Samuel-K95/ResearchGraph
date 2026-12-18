"""Tests for plain-language research answers."""

from research_agent.graph import run_agent
from research_agent.summarize import build_answer


def test_compare_answer_mentions_conflict_and_agreement():
    state = run_agent("Compare solar and wind power for a small town")
    answer = state["report"]["answer"]
    assert "capacity factor" in answer.lower()
    assert "wind" in answer.lower() and "solar" in answer.lower()
    assert "disagree" in answer.lower() or "conflict" in answer.lower() or "uncertain" in answer.lower()
    assert "20" in answer and "35" in answer and "24" in answer
    assert "Bottom line" in answer


def test_solar_only_complete_answer():
    state = run_agent("Research solar power")
    answer = state["report"]["answer"]
    assert state["report"]["status"] == "complete"
    assert "solar" in answer.lower()
    assert "agree" in answer.lower() or "consistent" in answer.lower()
    assert "Bottom line" in answer


def test_unknown_topic_answer_explains_gap(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    state = run_agent("Tell me about geothermal energy")
    answer = state["report"]["answer"]
    assert (
        "could not" in answer.lower()
        or "no usable" in answer.lower()
        or "nothing usable" in answer.lower()
        or "no corpus" in answer.lower()
    )


def test_build_answer_empty_evidence():
    text = build_answer("hello there", [], ["No recognisable research topic in the question"], "partial")
    assert "could not" in text.lower()
    assert "No recognisable" in text


def test_web_corroboration_labels():
    text = build_answer(
        "Battery storage costs",
        [
            {
                "kind": "web",
                "topic": "battery storage",
                "title": "A",
                "url": "https://a.example",
                "snippet": "Lithium battery storage costs declined globally.",
                "corroborated": True,
            },
            {
                "kind": "web",
                "topic": "battery storage",
                "title": "B",
                "url": "https://b.example",
                "snippet": "Only one source mentions this niche claim xyzzy.",
                "corroborated": False,
            },
        ],
        [],
        "complete",
    )
    assert "## Answer" in text
    assert "(established)" in text
    assert "(unconfirmed)" in text
    assert "### Bottom line" in text
    assert "### Sources" in text


def test_open_domain_synthesizes_harness_question():
    text = build_answer(
        "are there any harness out there for datascience projects that support the entire pipeline? "
        "I heard Scholarxiv did something similar",
        [
            {
                "kind": "web",
                "topic": "any harness",
                "title": "GitHub - neuroanalytics/data-science-harness",
                "url": "https://github.com/neuroanalytics/data-science-harness",
                "snippet": "The lifecycle is a linear scientific pipeline (stages 0–8).",
                "corroborated": True,
            },
            {
                "kind": "web",
                "topic": "harness out",
                "title": "Build Powerful Pipelines | Harness",
                "url": "https://www.harness.io/products/platform/powerful-pipelines",
                "snippet": "Build CI/CD pipelines with natural language, code, or a visual builder.",
                "corroborated": True,
            },
            {
                "kind": "web",
                "topic": "harness out",
                "title": "Duplicate Harness page",
                "url": "https://www.harness.io/products/platform/powerful-pipelines",
                "snippet": "Build CI/CD pipelines.",
                "corroborated": False,
            },
        ],
        ["Critic (there any): 3 hit(s) may be off-topic"],
        "partial",
    )
    assert "## Answer" in text
    assert "two different meanings" in text.lower() or "data-science-harness" in text.lower()
    assert "Scholarxiv" in text or "scholarxiv" in text
    assert "not found" in text.lower()
    assert "Critic" not in text
    # Deduped: one thematic bullet + one Sources entry is OK; no triplicate dump
    assert 1 <= text.count("harness.io/products/platform/powerful-pipelines") <= 2
    assert "Duplicate Harness page" not in text
