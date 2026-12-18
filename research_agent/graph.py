"""ResearchGraph: stateful LangGraph agent with retries, replan, decide, and bounds."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from research_agent.corpus import ALIASES
from research_agent.summarize import build_answer
from research_agent.topics import KNOWN_TOPICS
from research_agent.tools import default_tools

MAX_RETRIES = 2
MAX_STEPS = 28


class Task(TypedDict):
    id: int
    type: str
    topic: str
    query: str
    tried: list[str]


class AgentState(TypedDict):
    question: str
    tasks: list[Task]
    current: int
    results: dict
    evidence: Annotated[list, operator.add]
    history: Annotated[list, operator.add]
    unresolved: Annotated[list, operator.add]
    retries: int
    steps: int
    last_status: str
    status: str
    report: dict
    next: str
    decide_mode: str


def planner(state: AgentState) -> dict:
    question = state.get("question", "")
    lower = question.lower()
    found = [t for t in KNOWN_TOPICS if t in lower]
    unresolved: list[str] = []
    tasks: list[Task] = []
    if not found:
        unresolved.append("No recognisable research topic in the question")
    else:
        tid = 0
        for topic in found:
            tasks.append(
                {"id": tid, "type": "search", "topic": topic, "query": topic, "tried": [topic]}
            )
            tid += 1
        for topic in found:
            tasks.append(
                {"id": tid, "type": "verify", "topic": topic, "query": topic, "tried": [topic]}
            )
            tid += 1
        for topic in found:
            q = f"{topic} renewable energy"
            tasks.append(
                {"id": tid, "type": "web_search", "topic": topic, "query": q, "tried": [q]}
            )
            tid += 1
    out: dict[str, Any] = {
        "tasks": tasks,
        "current": 0,
        "retries": 0,
        "steps": 0,
        "results": {},
        "status": "running",
        "report": {},
        "last_status": "",
        "next": "",
        "decide_mode": state.get("decide_mode") or "rule",
    }
    if unresolved:
        out["unresolved"] = unresolved
    return out


def make_executor(tools: dict[str, Callable]):
    def executor(state: AgentState) -> dict:
        tasks = state["tasks"]
        idx = state["current"]
        if idx >= len(tasks):
            return {"last_status": "empty", "history": ["executor: no current task"]}
        task = tasks[idx]
        tool = tools.get(task["type"])
        try:
            if tool is None:
                raise KeyError(f"unknown tool {task['type']}")
            res = tool(task["query"])
        except Exception as exc:  # noqa: BLE001
            res = {
                "status": "error",
                "error": str(exc),
                "results": [],
                "doc": None,
                "verdict": "error",
                "details": [],
            }
        status = res.get("status", "error")
        merged = {**state.get("results", {}), task["id"]: res}
        return {
            "results": merged,
            "last_status": status,
            "steps": state.get("steps", 0) + 1,
            "history": [
                f"exec task={task['id']} type={task['type']} query={task['query']} status={status}"
            ],
        }

    return executor


def rule_decide(state: AgentState) -> str:
    if state.get("steps", 0) >= MAX_STEPS:
        return "synthesize"
    status = state.get("last_status")
    if status == "ok":
        return "advance"
    if status == "error":
        if state.get("retries", 0) < MAX_RETRIES:
            return "retry"
        return "unresolved"
    if status == "empty":
        tasks = state.get("tasks") or []
        idx = state.get("current", 0)
        if idx < len(tasks):
            task = tasks[idx]
            # Empty web enrichment is optional — continue without failing the run
            if task["type"] == "web_search":
                return "advance"
            if task["type"] == "search":
                aliases = ALIASES.get(task["topic"], [])
                tried = task.get("tried") or []
                if any(a not in tried for a in aliases):
                    return "replan"
        return "unresolved"
    return "unresolved"


def decide(state: AgentState) -> dict:
    mode = state.get("decide_mode") or "rule"
    action = None
    source = "rule"
    if mode == "ollama":
        try:
            from api.app.ollama_client import decide_with_ollama

            action = decide_with_ollama(state)
            if action:
                source = "ollama"
        except Exception:  # noqa: BLE001
            action = None
    if action not in {"advance", "retry", "replan", "unresolved", "synthesize"}:
        action = rule_decide(state)
        source = "rule"
    return {
        "next": action,
        "history": [f"decide action={action} source={source}"],
    }


def route_after_decide(state: AgentState) -> str:
    return state.get("next") or "unresolved"


def advance(state: AgentState) -> dict:
    tasks = state["tasks"]
    idx = state["current"]
    task = tasks[idx]
    res = state.get("results", {}).get(task["id"], {})
    updates: dict[str, Any] = {
        "current": idx + 1,
        "retries": 0,
        "history": [f"advance task={task['id']}"],
    }
    if task["type"] == "search" and res.get("status") == "ok":
        evidence = []
        for doc in res.get("results", []):
            evidence.append(
                {
                    "kind": "corpus",
                    "doc": doc["id"],
                    "topic": doc["topic"],
                    "metric": doc["metric"],
                    "value": doc["value"],
                    "source": doc["source"],
                }
            )
        if evidence:
            updates["evidence"] = evidence
    if task["type"] == "web_search" and res.get("status") == "ok":
        evidence = []
        for hit in res.get("results", []):
            evidence.append(
                {
                    "kind": "web",
                    "doc": hit.get("id"),
                    "topic": hit.get("topic") or task["topic"],
                    "title": hit.get("title"),
                    "url": hit.get("url"),
                    "snippet": hit.get("snippet"),
                    "source": hit.get("title") or "web",
                }
            )
        if evidence:
            updates["evidence"] = evidence
    if task["type"] == "verify" and res.get("verdict") == "contradiction":
        details = res.get("details") or []
        updates["unresolved"] = [f"Conflicting evidence: {'; '.join(details)}"]
    return updates


def retry(state: AgentState) -> dict:
    return {
        "retries": state.get("retries", 0) + 1,
        "history": [f"retry task={state['tasks'][state['current']]['id']} n={state.get('retries', 0) + 1}"],
    }


def replan(state: AgentState) -> dict:
    tasks = [dict(t) for t in state["tasks"]]
    idx = state["current"]
    task = dict(tasks[idx])
    aliases = ALIASES.get(task["topic"], [])
    tried = list(task.get("tried", []))
    next_q = None
    for alias in aliases:
        if alias not in tried:
            next_q = alias
            break
    if next_q is None:
        return {"history": [f"replan skipped (no alias) task={task['id']}"]}
    tried.append(next_q)
    task["query"] = next_q
    task["tried"] = tried
    tasks[idx] = task
    return {
        "tasks": tasks,
        "retries": 0,
        "history": [f"replan task={task['id']} query={next_q}"],
    }


def mark_unresolved(state: AgentState) -> dict:
    tasks = state["tasks"]
    idx = state["current"]
    task = tasks[idx]
    status = state.get("last_status", "error")
    note = f"Task {task['id']} ({task['type']} {task['topic']}) failed: {status}"
    return {
        "unresolved": [note],
        "current": idx + 1,
        "retries": 0,
        "history": [f"unresolved task={task['id']}"],
    }


def synthesize(state: AgentState) -> dict:
    evidence = state.get("evidence") or []
    unresolved = state.get("unresolved") or []
    steps = state.get("steps", 0)
    tasks = state.get("tasks") or []
    current = state.get("current", 0)

    findings_set: set[str] = set()
    for e in evidence:
        if e.get("kind") == "web":
            title = e.get("title") or "web"
            findings_set.add(f"web {e.get('topic')}: {title} ({e.get('url')})")
        elif e.get("metric") is not None:
            findings_set.add(
                f"{e['topic']} {e['metric']} = {e['value']} ({e['source']}, {e['doc']})"
            )
    findings = sorted(findings_set)

    if steps >= MAX_STEPS and current < len(tasks):
        status: Literal["complete", "partial", "step_limit"] = "step_limit"
    elif unresolved:
        status = "partial"
    else:
        status = "complete"

    question = state.get("question", "")
    answer = build_answer(question, evidence, unresolved, status)
    report = {
        "question": question,
        "answer": answer,
        "findings": findings,
        "evidence": evidence,
        "unresolved": unresolved,
        "status": status,
    }
    return {
        "status": status,
        "report": report,
        "history": [f"synthesize status={status}"],
    }


def route_after_plan(state: AgentState) -> str:
    if state.get("tasks"):
        return "executor"
    return "synthesize"


# Back-compat alias for older imports
def route_after_exec(state: AgentState) -> str:
    return rule_decide(state)


def route_after_advance(state: AgentState) -> str:
    if state.get("current", 0) >= len(state.get("tasks") or []):
        return "synthesize"
    if state.get("steps", 0) >= MAX_STEPS:
        return "synthesize"
    return "executor"


def build_graph(
    tools: dict[str, Callable] | None = None,
    checkpointer=None,
    interrupt_after: list[str] | None = None,
):
    tools = tools or default_tools()
    g = StateGraph(AgentState)
    g.add_node("planner", planner)
    g.add_node("executor", make_executor(tools))
    g.add_node("decide", decide)
    g.add_node("advance", advance)
    g.add_node("retry", retry)
    g.add_node("replan", replan)
    g.add_node("unresolved", mark_unresolved)
    g.add_node("synthesize", synthesize)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_plan, {"executor": "executor", "synthesize": "synthesize"})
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
    g.add_conditional_edges(
        "advance",
        route_after_advance,
        {"executor": "executor", "synthesize": "synthesize"},
    )
    g.add_conditional_edges(
        "unresolved",
        route_after_advance,
        {"executor": "executor", "synthesize": "synthesize"},
    )
    g.add_edge("synthesize", END)

    compile_kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    if interrupt_after is not None:
        compile_kwargs["interrupt_after"] = interrupt_after
    return g.compile(**compile_kwargs)


def _blank_state(question: str, decide_mode: str = "rule") -> dict[str, Any]:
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


def run_agent(
    question: str,
    tools: dict[str, Callable] | None = None,
    config: dict | None = None,
    decide_mode: str = "rule",
) -> AgentState:
    app = build_graph(tools=tools)
    return app.invoke(
        _blank_state(question, decide_mode=decide_mode),
        config=config
        or {"configurable": {"thread_id": "default"}, "recursion_limit": 80},
    )
