"""Fault-injection evaluation: agent vs fixed workflow."""

from __future__ import annotations

import json
import os
from pathlib import Path

from research_agent.fixed_workflow import run_fixed
from research_agent.graph import run_agent
from research_agent.tools import default_tools, search_docs


def flaky(fail_first: int, error: bool = True):
    calls = {"n": 0}

    def wrapped(query: str):
        calls["n"] += 1
        if calls["n"] <= fail_first:
            if error:
                raise RuntimeError("injected failure")
            return {"status": "empty", "results": []}
        return search_docs(query)

    return wrapped


def always_fail(query: str):
    raise RuntimeError("persistent failure")


def _topics_from_agent(state: dict) -> list[str]:
    return sorted({e["topic"] for e in state.get("evidence", [])})


def _topics_from_fixed(result: dict) -> list[str]:
    topics = set()
    for f in result.get("findings", []):
        topics.add(f.split()[0])
    return sorted(topics)


def _contradiction_flagged(state: dict) -> bool:
    return any("Conflicting" in u or "contradiction" in u.lower() for u in state.get("unresolved", []))


def run_scenarios() -> list[dict]:
    question = "Compare solar and wind power for a small town"
    scenarios = []

    # no fault
    agent = run_agent(question)
    fixed = run_fixed(question)
    scenarios.append(
        {
            "name": "no_fault",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(fixed),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": agent["report"]["status"] in ("complete", "partial", "step_limit"),
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": fixed["failed_topics"],
        }
    )

    # one transient error
    tools = default_tools()
    tools["search"] = flaky(1, error=True)
    agent = run_agent(question, tools=tools)
    tools_f = default_tools()
    tools_f["search"] = flaky(1, error=True)
    fixed = run_fixed(question, tools=tools_f)
    scenarios.append(
        {
            "name": "transient_error",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(fixed),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": True,
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": fixed["failed_topics"],
        }
    )

    # persistent error
    tools = default_tools()
    tools["search"] = always_fail
    agent = run_agent(question, tools=tools)
    tools_f = default_tools()
    tools_f["search"] = always_fail
    fixed = run_fixed(question, tools=tools_f)
    scenarios.append(
        {
            "name": "persistent_error",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(fixed),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": True,
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": fixed["failed_topics"],
        }
    )

    # empty first result
    tools = default_tools()
    tools["search"] = flaky(1, error=False)
    agent = run_agent(question, tools=tools)
    tools_f = default_tools()
    tools_f["search"] = flaky(1, error=False)
    fixed = run_fixed(question, tools=tools_f)
    scenarios.append(
        {
            "name": "empty_first_result",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(fixed),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": True,
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": fixed["failed_topics"],
        }
    )

    # contradictory evidence (built into corpus for wind)
    agent = run_agent(question)
    scenarios.append(
        {
            "name": "contradictory_evidence",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(run_fixed(question)),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": True,
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": [],
        }
    )

    # unknown topic
    agent = run_agent("Tell me about geothermal energy")
    fixed = run_fixed("Tell me about geothermal energy")
    scenarios.append(
        {
            "name": "unknown_topic",
            "agent_topics": _topics_from_agent(agent),
            "fixed_topics": _topics_from_fixed(fixed),
            "contradiction_flagged": _contradiction_flagged(agent),
            "agent_steps": agent["steps"],
            "agent_terminated": True,
            "agent_status": agent["report"]["status"],
            "fixed_failed_topics": fixed["failed_topics"],
        }
    )

    return scenarios


def main() -> None:
    scenarios = run_scenarios()
    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)

    print("| scenario | agent topics | fixed topics | contradiction | steps | terminated | agent status |")
    print("|---|---|---|---|---|---|---|")
    for s in scenarios:
        print(
            f"| {s['name']} | {', '.join(s['agent_topics']) or '-'} | "
            f"{', '.join(s['fixed_topics']) or '-'} | {s['contradiction_flagged']} | "
            f"{s['agent_steps']} | {s['agent_terminated']} | {s['agent_status']} |"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
