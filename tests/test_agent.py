"""Agent behavior tests from CONTEXT section 9."""

from __future__ import annotations

import research_agent.graph as graph_mod
from langgraph.checkpoint.memory import MemorySaver

from research_agent.fixed_workflow import run_fixed
from research_agent.graph import build_graph, run_agent
from research_agent.tools import default_tools, search_docs


def flaky(fail_first: int, error: bool = True):
    """Wrap search_docs: fail for the first N calls, then behave normally."""
    calls = {"n": 0}

    def wrapped(query: str):
        calls["n"] += 1
        if calls["n"] <= fail_first:
            if error:
                raise RuntimeError("transient search failure")
            return {"status": "empty", "results": []}
        return search_docs(query)

    return wrapped


def _tools_with_search(search_fn):
    tools = default_tools()
    tools["search"] = search_fn
    return tools


def _initial(question: str) -> dict:
    return {
        "question": question,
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


def test_success_path_collects_all_evidence(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    state = run_agent("Compare solar and wind power for a small town")
    docs = {e["doc"] for e in state["evidence"] if e.get("kind") == "corpus"}
    assert docs == {"d1", "d2", "d3", "d4", "d5", "d6"}
    # search x2 + verify x2 + web_search x2 + critic x2 + corroborate x1
    assert state["steps"] == 9
    assert any("decide" in h for h in state["history"])
    assert any("triage" in h for h in state["history"])


def test_wind_contradiction_reported_solar_not(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    state = run_agent("Compare solar and wind power for a small town")
    unresolved = " ".join(state["unresolved"])
    assert "wind" in unresolved.lower() or "Conflicting" in unresolved
    assert "solar" not in unresolved.lower() or "capacity_factor" not in unresolved or "20" not in unresolved
    # solar should not appear as a conflict detail
    assert not any("solar capacity_factor" in u for u in state["unresolved"])


def test_transient_error_retried_no_evidence_lost(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    tools = _tools_with_search(flaky(1, error=True))
    state = run_agent("Compare solar and wind power for a small town", tools=tools)
    docs = {e["doc"] for e in state["evidence"] if e.get("kind") == "corpus"}
    assert docs == {"d1", "d2", "d3", "d4", "d5", "d6"}
    assert state["report"]["status"] in ("complete", "partial")


def test_persistent_error_partial_within_max_steps():
    def always_fail(query: str):
        raise RuntimeError("persistent failure")

    tools = _tools_with_search(always_fail)
    # keep verify working so run can continue after search failures
    state = run_agent("Research solar power", tools=tools)
    assert state["report"]["status"] == "partial"
    assert state["steps"] <= graph_mod.MAX_STEPS
    assert any("failed" in u for u in state["unresolved"])


def test_empty_triggers_replan_alias():
    # First search for "solar" empty once, then real search — but flaky empty on first call
    # uses empty for first call regardless of query; second call (alias) succeeds via search_docs
    tools = _tools_with_search(flaky(1, error=False))
    state = run_agent("Research solar power", tools=tools)
    docs = {e["doc"] for e in state["evidence"]}
    assert docs & {"d1", "d2", "d3"}
    assert any("replan" in h for h in state["history"])


def test_unknown_topic_geothermal_partial(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    state = run_agent("Tell me about geothermal energy")
    assert state["report"]["status"] == "partial"
    assert state["unresolved"]


def test_unclear_input_zero_steps():
    state = run_agent("hello there")
    assert state["steps"] == 0
    assert state.get("mode") == "simple"
    assert state["report"].get("mode") == "simple"
    assert state["report"]["answer"]


def test_step_limit(monkeypatch):
    monkeypatch.setattr(graph_mod, "MAX_STEPS", 2)
    state = run_agent("Compare solar and wind power for a small town")
    assert state["report"]["status"] == "step_limit"


def test_checkpoint_resume_matches_uninterrupted(monkeypatch):
    monkeypatch.setattr("research_agent.tools._ddg_text", lambda query, max_results=3: [])
    question = "Compare solar and wind power for a small town"
    uninterrupted = run_agent(question)

    checkpointer = MemorySaver()
    app = build_graph(checkpointer=checkpointer, interrupt_after=["advance"])
    config = {"configurable": {"thread_id": "ckpt-1"}, "recursion_limit": 50}
    app.invoke(_initial(question), config=config)
    # resume until done
    while True:
        state = app.invoke(None, config=config)
        snap = app.get_state(config)
        if not snap.next:
            break
    assert state["report"] == uninterrupted["report"]


def test_agent_recovers_where_fixed_loses_solar():
    calls = {"n": 0}

    def one_time_fail(query: str):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("one-time failure")
        return search_docs(query)

    tools = _tools_with_search(one_time_fail)
    fixed = run_fixed("Compare solar and wind power", tools=tools)
    assert "solar" in fixed["failed_topics"]

    # reset flaky counter for agent (new wrapper)
    calls2 = {"n": 0}

    def one_time_fail_agent(query: str):
        calls2["n"] += 1
        if calls2["n"] == 1:
            raise RuntimeError("one-time failure")
        return search_docs(query)

    agent = run_agent("Compare solar and wind power", tools=_tools_with_search(one_time_fail_agent))
    topics = {e["topic"] for e in agent["evidence"]}
    assert "solar" in topics
