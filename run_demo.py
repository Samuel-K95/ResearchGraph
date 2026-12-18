"""Stream node path and print the final research report."""

from research_agent.graph import build_graph


def main() -> None:
    question = "Compare solar and wind power for a small town"
    app = build_graph()
    initial = {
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
    }
    print(f"Question: {question}\n")
    print("Node path:")
    final = None
    for event in app.stream(initial, stream_mode="updates", config={"recursion_limit": 50}):
        for node, update in event.items():
            print(f"  -> {node}")
            final = update
    # Full final state via invoke for the report
    state = app.invoke(initial, config={"recursion_limit": 50})
    report = state.get("report", {})
    print("\nReport:")
    print(f"  status: {report.get('status')}")
    if report.get("answer"):
        print("\nAnswer:")
        print(report["answer"])
    print("\n  findings:")
    for f in report.get("findings", []):
        print(f"    - {f}")
    print("  unresolved:")
    for u in report.get("unresolved", []):
        print(f"    - {u}")
    _ = final


if __name__ == "__main__":
    main()
