"""Execute ResearchGraph runs and persist events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from api.app.models import ResearchRun, RunEvent
from research_agent.graph import build_graph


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
        "mode": "",
        "intent": "",
    }


def execute_run(db: Session, run: ResearchRun) -> ResearchRun:
    checkpointer = MemorySaver()
    config = {"configurable": {"thread_id": run.id}, "recursion_limit": 80}
    seq = 0
    decide_mode = "ollama" if run.planner == "ollama" else "rule"
    initial = _initial_state(run.question, decide_mode=decide_mode)

    app = build_graph(checkpointer=checkpointer)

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
