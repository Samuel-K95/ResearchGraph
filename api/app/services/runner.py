"""Execute ResearchGraph runs and persist events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from api.app.models import ResearchRun, RunEvent
from api.app.ollama_client import plan_with_ollama
from research_agent.graph import build_graph, planner as rule_planner


def _initial_state(question: str, decide_mode: str = "rule") -> dict[str, Any]:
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
        "decide_mode": decide_mode,
    }


def _ollama_plan_state(question: str) -> dict[str, Any]:
    tasks = plan_with_ollama(question)
    if tasks is None:
        planned = rule_planner(_initial_state(question, decide_mode="ollama"))
        planned["history"] = ["planner=ollama fallback=rule"]
        planned["decide_mode"] = "ollama"
        return planned
    out: dict[str, Any] = {
        "tasks": tasks,
        "current": 0,
        "retries": 0,
        "steps": 0,
        "results": {},
        "status": "running",
        "report": {},
        "last_status": "",
        "history": ["planner=ollama"],
        "next": "",
        "decide_mode": "ollama",
    }
    if not tasks:
        out["unresolved"] = ["No recognisable research topic in the question"]
    return out


def execute_run(db: Session, run: ResearchRun) -> ResearchRun:
    checkpointer = MemorySaver()
    config = {"configurable": {"thread_id": run.id}, "recursion_limit": 80}
    seq = 0
    decide_mode = "ollama" if run.planner == "ollama" else "rule"
    initial = _initial_state(run.question, decide_mode=decide_mode)

    app = build_graph(checkpointer=checkpointer)

    if run.planner == "ollama":
        planned = _ollama_plan_state(run.question)
        seq += 1
        db.add(
            RunEvent(
                run_id=run.id,
                seq=seq,
                node="planner",
                payload={
                    "planner": "ollama",
                    "tasks": planned.get("tasks", []),
                    "history": planned.get("history", []),
                },
            )
        )
        db.commit()
        # Skip graph planner: seed state then start at executor via full graph
        # Simplest reliable path: invoke full graph with rule planner replaced by seeded tasks
        # by using decide_mode ollama and pre-built tasks through a one-shot custom invoke.
        from research_agent.graph import (
            advance,
            decide,
            make_executor,
            mark_unresolved,
            replan,
            retry,
            route_after_advance,
            route_after_decide,
            synthesize,
            AgentState,
        )
        from research_agent.tools import default_tools
        from langgraph.graph import END, START, StateGraph

        tools = default_tools()
        g = StateGraph(AgentState)
        g.add_node("executor", make_executor(tools))
        g.add_node("decide", decide)
        g.add_node("advance", advance)
        g.add_node("retry", retry)
        g.add_node("replan", replan)
        g.add_node("unresolved", mark_unresolved)
        g.add_node("synthesize", synthesize)
        start = "executor" if planned.get("tasks") else "synthesize"
        g.add_edge(START, start)
        g.add_edge("executor", "decide")
        g.add_conditional_edges(
            "decide",
            route_after_decide,
            {
                "advance": "advance",
                "retry": "retry",
                "replan": "replan",
                "unresolved": "unresolved",
                "synthesize": "synthesize",
            },
        )
        g.add_edge("retry", "executor")
        g.add_edge("replan", "executor")
        g.add_conditional_edges("advance", route_after_advance, {"executor": "executor", "synthesize": "synthesize"})
        g.add_conditional_edges(
            "unresolved", route_after_advance, {"executor": "executor", "synthesize": "synthesize"}
        )
        g.add_edge("synthesize", END)
        app = g.compile(checkpointer=checkpointer)
        state = {**initial, **planned, "decide_mode": "ollama"}
        for event in app.stream(state, stream_mode="updates", config=config):
            for node, update in event.items():
                seq += 1
                db.add(RunEvent(run_id=run.id, seq=seq, node=node, payload=_safe_payload(update)))
                db.commit()
        final = app.get_state(config).values
    else:
        for event in app.stream(initial, stream_mode="updates", config=config):
            for node, update in event.items():
                seq += 1
                db.add(RunEvent(run_id=run.id, seq=seq, node=node, payload=_safe_payload(update)))
                db.commit()
        final = app.get_state(config).values

    report = final.get("report") or {}
    run.status = report.get("status", final.get("status", "complete"))
    run.report = report
    run.unresolved = report.get("unresolved") or final.get("unresolved") or []
    run.steps = int(final.get("steps") or 0)
    run.finished_at = datetime.now(timezone.utc)
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def _safe_payload(update: Any) -> dict:
    if not isinstance(update, dict):
        return {"value": str(update)}
    out: dict[str, Any] = {}
    for k, v in update.items():
        if k == "results":
            continue
        try:
            out[k] = v.isoformat() if hasattr(v, "isoformat") else v
        except Exception:  # noqa: BLE001
            out[k] = str(v)
    return out
