"""Explicit sub-agent roles, shared-state keys, and hard policy constants."""

from __future__ import annotations

from typing import Any, Literal

Role = Literal["orchestrator", "researcher", "critic", "verifier"]

# Tool → owning sub-agent
ROLE_BY_TOOL: dict[str, Role] = {
    "search": "researcher",
    "retrieve": "researcher",
    "web_search": "researcher",
    "fetch_page": "researcher",
    "critic": "critic",
    "verify": "verifier",
    "corroborate": "verifier",
}

# Graph node → role (executor is specialized via tool type)
ROLE_BY_NODE: dict[str, Role] = {
    "triage": "orchestrator",
    "planner": "orchestrator",
    "decide": "orchestrator",
    "advance": "orchestrator",
    "retry": "orchestrator",
    "replan": "orchestrator",
    "unresolved": "orchestrator",
    "synthesize": "orchestrator",
    "executor": "researcher",  # default; overridden per tool
}

ROLE_LABELS: dict[Role, str] = {
    "orchestrator": "Orchestrator",
    "researcher": "Researcher",
    "critic": "Critic",
    "verifier": "Verifier",
}

ROLE_JOBS: dict[Role, str] = {
    "orchestrator": "Route simple vs research, plan tasks, decide advance/retry/replan, enforce budgets.",
    "researcher": "Gather corpus and web evidence (search, web_search, fetch_page).",
    "critic": "Flag weak, duplicate, or off-topic retrieval before claims are trusted.",
    "verifier": "Cross-check corpus metrics and corroborate multi-source web claims.",
}

# Shared LangGraph state fields the sub-agents read/write
SHARED_STATE_KEYS = (
    "question",
    "tasks",
    "current",
    "evidence",
    "unresolved",
    "results",
    "retries",
    "steps",
    "last_status",
    "next",
    "mode",
    "intent",
)

# Hard budgets (single source of truth — imported by graph.py)
MAX_RETRIES = 2
MAX_STEPS = 28
MAX_FETCH_PER_TOPIC = 2


def role_for_tool(tool_type: str) -> Role:
    return ROLE_BY_TOOL.get(tool_type, "researcher")


def role_for_node(node: str, tool_type: str | None = None) -> Role:
    if node == "executor" and tool_type:
        return role_for_tool(tool_type)
    return ROLE_BY_NODE.get(node, "orchestrator")


def policies_snapshot() -> dict[str, Any]:
    return {
        "max_steps": MAX_STEPS,
        "max_retries": MAX_RETRIES,
        "max_fetch_per_topic": MAX_FETCH_PER_TOPIC,
        "ok_always_advances": True,
        "empty_optional_tools_advance": [
            "web_search",
            "fetch_page",
            "critic",
            "corroborate",
            "verify",
        ],
        "empty_open_domain_search_advances": True,
        "llm_decide_cannot_discard_ok": True,
        "description": (
            "Budgets bound the loop. Successful tools always advance. "
            "Optional enrichment tools may be empty without failing the run. "
            "LLM decide is sanitized so it cannot drop ok results or retry non-errors."
        ),
    }


def agents_card() -> dict[str, Any]:
    return {
        role: {"label": ROLE_LABELS[role], "job": ROLE_JOBS[role]}
        for role in ("orchestrator", "researcher", "critic", "verifier")
    }


def shared_state_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    evidence = state.get("evidence") or []
    unresolved = state.get("unresolved") or []
    return {
        "keys": list(SHARED_STATE_KEYS),
        "evidence_count": len(evidence),
        "unresolved_count": len(unresolved),
        "steps_used": int(state.get("steps") or 0),
        "steps_budget": MAX_STEPS,
        "retries_used": int(state.get("retries") or 0),
        "retries_budget": MAX_RETRIES,
        "tasks_total": len(state.get("tasks") or []),
        "tasks_index": int(state.get("current") or 0),
        "mode": state.get("mode") or "",
        "intent": state.get("intent") or "",
    }
