"""Demo: tool error → orchestrator retry → recover evidence.

Run from repo root:
  PYTHONPATH=. python demos/failure_recover.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_agent.graph import MAX_RETRIES, run_agent
from research_agent.tools import default_tools, search_docs


def flaky_once(query: str):
    """Fail the first search call, then behave normally."""
    if not hasattr(flaky_once, "n"):
        flaky_once.n = 0  # type: ignore[attr-defined]
    flaky_once.n += 1  # type: ignore[attr-defined]
    if flaky_once.n == 1:  # type: ignore[attr-defined]
        raise RuntimeError("injected transient failure")
    return search_docs(query)


def main() -> int:
    tools = default_tools()
    tools["search"] = flaky_once
    # Keep web quiet for a deterministic demo
    tools["web_search"] = lambda query, topic=None: {"status": "empty", "results": [], "error": ""}
    tools["fetch_page"] = lambda url: {"status": "empty", "url": url, "title": "", "text": "", "error": ""}

    question = "Research solar power"
    state = run_agent(question, tools=tools)
    history = "\n".join(state.get("history") or [])
    report = state.get("report") or {}

    print("=== Failure -> retry -> recover demo ===")
    print(f"question: {question}")
    print(f"status:   {report.get('status')}")
    print(f"steps:    {state.get('steps')}")
    print(f"retries budget: {MAX_RETRIES}")
    print()
    print("--- orchestrator handoffs (history) ---")
    for line in state.get("history") or []:
        if "retry" in line or "role=researcher" in line or "synthesize" in line:
            print(line)
    print()
    corpus = [e for e in (state.get("evidence") or []) if e.get("kind") == "corpus"]
    print(f"corpus evidence recovered: {len(corpus)} docs")
    print(f"policies: {report.get('policies', {}).get('description', '')[:120]}...")
    print(f"agents: {list((report.get('agents') or {}).keys())}")

    assert any("retry" in h for h in (state.get("history") or [])), "expected a retry handoff"
    assert corpus, "expected corpus evidence after recovery"
    assert report.get("status") in ("complete", "partial")
    print()
    print("OK - recovered after transient tool failure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
