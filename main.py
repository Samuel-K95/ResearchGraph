"""CLI for ResearchGraph."""

from __future__ import annotations

import argparse
import json

from langgraph.checkpoint.memory import MemorySaver

from research_agent.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchGraph autonomous research agent")
    parser.add_argument("question", help="Research question to investigate")
    parser.add_argument("--trace", action="store_true", help="Print streamed node path")
    parser.add_argument("--json", action="store_true", help="Print final report as JSON")
    args = parser.parse_args()

    app = build_graph(checkpointer=MemorySaver())
    initial = {
        "question": args.question,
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
    }
    config = {"configurable": {"thread_id": "cli"}, "recursion_limit": 50}

    if args.trace:
        for event in app.stream(initial, stream_mode="updates", config=config):
            for node in event:
                print(node)
    else:
        app.invoke(initial, config=config)

    state = app.get_state(config).values
    report = state.get("report", {})
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"status: {report.get('status')}")
        if report.get("answer"):
            print("answer:")
            print(report["answer"])
            print()
        print("findings:")
        for f in report.get("findings", []):
            print(f"  - {f}")
        print("unresolved:")
        for u in report.get("unresolved", []):
            print(f"  - {u}")


if __name__ == "__main__":
    main()
