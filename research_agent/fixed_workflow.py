"""Fixed baseline workflow: no retries, replan, or verification."""

from __future__ import annotations

from typing import Callable

from research_agent.topics import KNOWN_TOPICS
from research_agent.tools import default_tools


def run_fixed(question: str, tools: dict[str, Callable] | None = None) -> dict:
    tools = tools or default_tools()
    search = tools["search"]
    lower = question.lower()
    topics = [t for t in KNOWN_TOPICS if t in lower]
    findings: list[str] = []
    failed_topics: list[str] = []

    for topic in topics:
        try:
            res = search(topic)
        except Exception:  # noqa: BLE001
            failed_topics.append(topic)
            continue
        if res.get("status") != "ok":
            failed_topics.append(topic)
            continue
        for doc in res.get("results", []):
            findings.append(
                f"{doc['topic']} {doc['metric']} = {doc['value']} ({doc['source']}, {doc['id']})"
            )

    return {"findings": findings, "failed_topics": failed_topics}
