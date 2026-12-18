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


def test_unknown_topic_answer_explains_gap():
    state = run_agent("Tell me about geothermal energy")
    answer = state["report"]["answer"]
    assert "could not" in answer.lower() or "no usable" in answer.lower() or "nothing usable" in answer.lower()


def test_build_answer_empty_evidence():
    text = build_answer("hello there", [], ["No recognisable research topic in the question"], "partial")
    assert "could not" in text.lower()
    assert "No recognisable" in text
