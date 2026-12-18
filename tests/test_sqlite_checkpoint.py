"""Persistent SqliteSaver interrupt/resume test."""

from __future__ import annotations

import os
import tempfile

from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.graph import build_graph, run_agent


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
    }


def test_sqlite_interrupt_rebuild_resume():
    question = "Compare solar and wind power for a small town"
    uninterrupted = run_agent(question)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "checkpoints.sqlite")
        config = {"configurable": {"thread_id": "sqlite-1"}, "recursion_limit": 50}

        with SqliteSaver.from_conn_string(db_path) as saver:
            app = build_graph(checkpointer=saver, interrupt_after=["advance"])
            app.invoke(_initial(question), config=config)

        # Rebuild app from the same sqlite file and resume
        with SqliteSaver.from_conn_string(db_path) as saver2:
            app2 = build_graph(checkpointer=saver2, interrupt_after=["advance"])
            state = None
            while True:
                state = app2.invoke(None, config=config)
                snap = app2.get_state(config)
                if not snap.next:
                    break

        assert state["report"] == uninterrupted["report"]
