"""ResearchGraph: triage → plan → tools → decide loop with critic/corroborate."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from research_agent.corpus import ALIASES, DOCS
from research_agent.roles import (
    MAX_FETCH_PER_TOPIC,
    MAX_RETRIES,
    MAX_STEPS,
    agents_card,
    policies_snapshot,
    role_for_tool,
    shared_state_snapshot,
)
from research_agent.summarize import build_answer
from research_agent.topics import energy_pack_topics, extract_topics, web_query_for
from research_agent.tools import default_tools
from research_agent.triage import triage_question

# Re-export budgets for older imports (tests, eval)
__all__ = ["MAX_RETRIES", "MAX_STEPS", "MAX_FETCH_PER_TOPIC", "build_graph", "run_agent"]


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
    mode: str
    intent: str


def triage(state: AgentState) -> dict:
    result = triage_question(state.get("question", ""))
    source = "rule"
    if state.get("decide_mode") == "ollama":
        try:
            from api.app.ollama_client import triage_with_ollama

            llm = triage_with_ollama(state.get("question", ""))
            if llm and llm.get("intent") in ("simple", "research", "clarify"):
                result = llm
                source = "ollama"
        except Exception:  # noqa: BLE001
            pass
    intent = result["intent"]
    mode = result["mode"]
    out: dict[str, Any] = {
        "intent": intent,
        "mode": mode,
        "role": "orchestrator",
        "history": [f"role=orchestrator triage intent={intent} mode={mode} source={source}"],
    }
    if intent in ("simple", "clarify"):
        answer = result.get("answer") or ""
        out.update(
            {
                "tasks": [],
                "current": 0,
                "retries": 0,
                "steps": 0,
                "results": {},
                "last_status": "",
                "status": "complete",
                "next": "synthesize",
                "report": {
                    "question": state.get("question", ""),
                    "answer": answer,
                    "findings": [],
                    "evidence": [],
                    "unresolved": [],
                    "status": "complete",
                    "mode": mode,
                },
            }
        )
    return out


def route_after_triage(state: AgentState) -> str:
    if state.get("intent") in ("simple", "clarify"):
        return "synthesize"
    return "planner"


def _corpus_has_topic(topic: str) -> bool:
    return any(d["topic"] == topic for d in DOCS)


def planner(state: AgentState) -> dict:
    question = state.get("question", "")
    if state.get("decide_mode") == "ollama":
        try:
            from api.app.ollama_client import plan_with_ollama

            llm_tasks = plan_with_ollama(question)
            if llm_tasks is not None:
                out: dict[str, Any] = {
                    "tasks": llm_tasks,
                    "current": 0,
                    "retries": 0,
                    "steps": 0,
                    "results": {},
                    "status": "running",
                    "report": {},
                    "last_status": "",
                    "next": "",
                    "mode": "research",
                    "intent": "research",
                    "decide_mode": "ollama",
                    "role": "orchestrator",
                    "history": ["role=orchestrator planner=ollama"],
                }
                if not llm_tasks:
                    out["unresolved"] = ["No recognisable research topic in the question"]
                return out
        except Exception:  # noqa: BLE001
            pass

    topics = extract_topics(question)
    pack = energy_pack_topics(question)
    unresolved: list[str] = []
    tasks: list[Task] = []
    tid = 0

    if not topics:
        unresolved.append("No recognisable research topic in the question")
    else:
        # Corpus grounding only for energy-pack topics that have docs
        for topic in topics:
            if topic in pack and _corpus_has_topic(topic):
                tasks.append(
                    {"id": tid, "type": "search", "topic": topic, "query": topic, "tried": [topic]}
                )
                tid += 1
        for topic in topics:
            if topic in pack and _corpus_has_topic(topic):
                tasks.append(
                    {"id": tid, "type": "verify", "topic": topic, "query": topic, "tried": [topic]}
                )
                tid += 1
        # Energy pack topic without docs: still try search once so empty→replan/unresolved stays testable
        for topic in topics:
            if topic in pack and not _corpus_has_topic(topic):
                tasks.append(
                    {"id": tid, "type": "search", "topic": topic, "query": topic, "tried": [topic]}
                )
                tid += 1

        # Web enrichment (domain-agnostic)
        for topic in topics:
            q = web_query_for(topic, question)
            tasks.append(
                {"id": tid, "type": "web_search", "topic": topic, "query": q, "tried": [q]}
            )
            tid += 1

        # Critic sub-agent tasks (per topic)
        for topic in topics:
            tasks.append(
                {"id": tid, "type": "critic", "topic": topic, "query": topic, "tried": [topic]}
            )
            tid += 1

        # Verifier / corroborate once across all evidence
        tasks.append(
            {
                "id": tid,
                "type": "corroborate",
                "topic": topics[0],
                "query": topics[0],
                "tried": [topics[0]],
            }
        )

    planned: dict[str, Any] = {
        "tasks": tasks,
        "current": 0,
        "retries": 0,
        "steps": 0,
        "results": {},
        "status": "running",
        "report": {},
        "last_status": "",
        "next": "",
        "mode": "research",
        "intent": "research",
        "decide_mode": state.get("decide_mode") or "rule",
        "role": "orchestrator",
        "history": ["role=orchestrator planner=rule"],
    }
    if unresolved:
        planned["unresolved"] = unresolved
    return planned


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
            ttype = task["type"]
            if ttype == "web_search":
                res = tool(task["query"], topic=task.get("topic"))
            elif ttype == "fetch_page":
                res = tool(task["query"])
            elif ttype == "critic":
                res = tool(task["query"], evidence=list(state.get("evidence") or []))
            elif ttype == "corroborate":
                res = tool(task.get("topic") or task["query"], evidence=list(state.get("evidence") or []))
            elif ttype == "verify":
                res = tool(task["query"])
            else:
                res = tool(task["query"])
        except TypeError:
            # Tools that only accept query
            try:
                res = tool(task["query"])
            except Exception as exc:  # noqa: BLE001
                res = {
                    "status": "error",
                    "error": str(exc),
                    "results": [],
                    "doc": None,
                    "verdict": "error",
                    "details": [],
                    "flags": [],
                    "evidence": [],
                }
        except Exception as exc:  # noqa: BLE001
            res = {
                "status": "error",
                "error": str(exc),
                "results": [],
                "doc": None,
                "verdict": "error",
                "details": [],
                "flags": [],
                "evidence": [],
            }
        status = res.get("status", "error")
        merged = {**state.get("results", {}), task["id"]: res}
        role = role_for_tool(str(task["type"]))
        return {
            "results": merged,
            "last_status": status,
            "steps": state.get("steps", 0) + 1,
            "role": role,
            "history": [
                f"role={role} exec task={task['id']} type={task['type']} "
                f"query={task['query']} status={status}"
            ],
        }

    return executor


def _current_task(state: AgentState) -> dict[str, Any] | None:
    tasks = state.get("tasks") or []
    idx = state.get("current", 0)
    if idx < len(tasks):
        return tasks[idx]
    return None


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
        task = _current_task(state)
        if task:
            # Optional paths — continue without failing the run
            if task["type"] in ("web_search", "fetch_page", "critic", "corroborate", "verify"):
                return "advance"
            if task["type"] == "search":
                aliases = ALIASES.get(task["topic"], [])
                tried = task.get("tried") or []
                if any(a not in tried for a in aliases):
                    return "replan"
                # Open-domain / no-corpus topics: skip empty search without unresolved noise
                if not aliases and not _corpus_has_topic(str(task.get("topic") or "")):
                    return "advance"
        return "unresolved"
    return "unresolved"


def _sanitize_decide_action(state: AgentState, action: str | None) -> tuple[str, str]:
    """Hard safety rails so a bad LLM decide cannot discard successful tool results."""
    status = state.get("last_status")
    task = _current_task(state)
    # Successful tools must always advance (this was discarding web_search hits)
    if status == "ok":
        return "advance", "rule"
    if status == "empty" and task and task["type"] in (
        "web_search",
        "fetch_page",
        "critic",
        "corroborate",
        "verify",
    ):
        return "advance", "rule"
    if status == "empty" and task and task["type"] == "search":
        aliases = ALIASES.get(task["topic"], [])
        if not aliases and not _corpus_has_topic(str(task.get("topic") or "")):
            return "advance", "rule"
    if action in {"advance", "retry", "replan", "unresolved", "synthesize"}:
        # Never let LLM "retry" an already-ok result or replan web enrichment forever
        if action == "retry" and status != "error":
            return rule_decide(state), "rule"
        if action == "replan" and task and task["type"] != "search":
            return rule_decide(state), "rule"
        if action == "unresolved" and status == "ok":
            return "advance", "rule"
        return action, "ollama"
    return rule_decide(state), "rule"


def decide(state: AgentState) -> dict:
    mode = state.get("decide_mode") or "rule"
    action = None
    source = "rule"
    if mode == "ollama":
        try:
            from api.app.ollama_client import decide_with_ollama

            action = decide_with_ollama(state)
        except Exception:  # noqa: BLE001
            action = None
        action, source = _sanitize_decide_action(state, action)
        if source == "rule" and action:
            # Keep explicit note when we overrode or fell back
            pass
    else:
        action = rule_decide(state)
        source = "rule"
    return {
        "next": action,
        "role": "orchestrator",
        "history": [f"role=orchestrator decide action={action} source={source}"],
    }


def route_after_decide(state: AgentState) -> str:
    return state.get("next") or "unresolved"


def _next_task_id(tasks: list[Task]) -> int:
    if not tasks:
        return 0
    return max(t["id"] for t in tasks) + 1


def advance(state: AgentState) -> dict:
    tasks = [dict(t) for t in state["tasks"]]
    idx = state["current"]
    task = dict(tasks[idx])
    res = state.get("results", {}).get(task["id"], {})
    role = role_for_tool(str(task.get("type") or ""))
    updates: dict[str, Any] = {
        "current": idx + 1,
        "retries": 0,
        "role": "orchestrator",
        "active_agent": role,
        "history": [f"role=orchestrator advance task={task['id']} agent={role}"],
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
                    "claim": f"{doc['metric']}={doc['value']}",
                    "corroborated": False,
                    "source_tier": "corpus",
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
                    "claim": hit.get("snippet") or hit.get("title"),
                    "source": hit.get("title") or "web",
                    "corroborated": False,
                    "source_tier": "web",
                }
            )
        if evidence:
            updates["evidence"] = evidence
        # Researcher: queue fetch_page for top URLs (before critic/corroborate)
        existing_fetch = {
            t["query"] for t in tasks if t.get("type") == "fetch_page"
        }
        insert_at = idx + 1
        added = 0
        new_tasks: list[Task] = []
        for hit in res.get("results", [])[:MAX_FETCH_PER_TOPIC]:
            url = (hit.get("url") or "").strip()
            if not url or url in existing_fetch:
                continue
            new_tasks.append(
                {
                    "id": _next_task_id(tasks + new_tasks),
                    "type": "fetch_page",
                    "topic": task["topic"],
                    "query": url,
                    "tried": [url],
                }
            )
            added += 1
        if new_tasks:
            tasks = tasks[:insert_at] + new_tasks + tasks[insert_at:]
            updates["tasks"] = tasks
            updates["history"] = [
                f"advance task={task['id']}",
                f"researcher queued fetch_page n={added} topic={task['topic']}",
            ]
    if task["type"] == "fetch_page" and res.get("status") == "ok":
        text = res.get("text") or ""
        updates["evidence"] = [
            {
                "kind": "page",
                "doc": f"page-{task['id']}",
                "topic": task["topic"],
                "title": res.get("title") or task["query"],
                "url": res.get("url") or task["query"],
                "snippet": text[:220],
                "text": text,
                "claim": text[:280],
                "source": res.get("title") or "page",
                "corroborated": False,
                "source_tier": "page",
            }
        ]
    if task["type"] == "critic" and res.get("status") in ("ok", "empty"):
        flags = res.get("flags") or []
        details = res.get("details") or []
        # Critic notes stay in history only — they must not flip the run to "partial"
        # or bury a readable answer under false "Needs attention" noise.
        updates["history"] = [
            f"advance task={task['id']}",
            f"critic flags={flags or ['none']} details={details}",
        ]
    if task["type"] == "corroborate" and res.get("status") == "ok":
        # Replace evidence with corroborated annotations (reset via synthesize reading results)
        # Annotated list uses operator.add — store replacement marker in results only;
        # attach a synthetic replace by setting evidence to delta of updated fields is hard.
        # Instead stash full list in results and let synthesize prefer it.
        updates["history"] = [
            f"advance task={task['id']}",
            "verifier corroborate=" + ",".join(res.get("details") or []),
        ]
        # Store under results already; synthesize will merge. Also push claim updates
        # as no-op evidence if empty — synthesize reads results for corroborate.
    if task["type"] == "verify" and res.get("verdict") == "contradiction":
        details = res.get("details") or []
        updates["unresolved"] = [f"Conflicting evidence: {'; '.join(details)}"]
        # Mark matching corpus evidence as conflict when we can
        conflict_ev = []
        for e in state.get("evidence") or []:
            if e.get("topic") == task["topic"] and e.get("kind") == "corpus":
                conflict_ev.append({**e, "conflict": True, "corroborated": False})
        if conflict_ev:
            # Cannot replace; synthesize uses verify unresolved. Skip.
            pass
    return updates


def retry(state: AgentState) -> dict:
    task = state["tasks"][state["current"]]
    role = role_for_tool(str(task.get("type") or ""))
    n = state.get("retries", 0) + 1
    return {
        "retries": n,
        "role": "orchestrator",
        "active_agent": role,
        "history": [
            f"role=orchestrator retry task={task['id']} agent={role} n={n}/{MAX_RETRIES}"
        ],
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
        return {
            "role": "orchestrator",
            "history": [f"role=orchestrator replan skipped (no alias) task={task['id']}"],
        }
    tried.append(next_q)
    task["query"] = next_q
    task["tried"] = tried
    tasks[idx] = task
    return {
        "tasks": tasks,
        "retries": 0,
        "role": "orchestrator",
        "history": [f"role=orchestrator replan task={task['id']} query={next_q}"],
    }


def mark_unresolved(state: AgentState) -> dict:
    tasks = state["tasks"]
    idx = state["current"]
    task = tasks[idx]
    status = state.get("last_status", "error")
    # Guard: never drop a successful result into "failed: ok"
    if status == "ok":
        advanced = advance(state)
        advanced["history"] = [
            f"role=orchestrator unresolved-guard advanced ok task={task['id']}"
        ]
        return advanced
    note = f"Task {task['id']} ({task['type']} {task['topic']}) failed: {status}"
    return {
        "unresolved": [note],
        "current": idx + 1,
        "retries": 0,
        "role": "orchestrator",
        "history": [f"role=orchestrator unresolved task={task['id']}"],
    }


def _apply_corroboration(state: AgentState, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """If a corroborate tool result exists, prefer its annotated evidence list."""
    results = state.get("results") or {}
    for task in state.get("tasks") or []:
        if task.get("type") != "corroborate":
            continue
        res = results.get(task["id"]) or {}
        if res.get("status") == "ok" and isinstance(res.get("evidence"), list) and res["evidence"]:
            return list(res["evidence"])
    return evidence


def synthesize(state: AgentState) -> dict:
    # Simple/clarify triage already filled report
    existing = state.get("report") or {}
    if state.get("intent") in ("simple", "clarify") and existing.get("answer"):
        report = {
            **existing,
            "agents": agents_card(),
            "policies": policies_snapshot(),
            "shared_state": shared_state_snapshot(state),
        }
        return {
            "status": "complete",
            "report": report,
            "mode": state.get("mode") or "simple",
            "role": "orchestrator",
            "history": ["role=orchestrator synthesize status=complete mode=simple"],
        }

    evidence = _apply_corroboration(state, list(state.get("evidence") or []))
    unresolved = state.get("unresolved") or []
    steps = state.get("steps", 0)
    tasks = state.get("tasks") or []
    current = state.get("current", 0)

    findings_set: set[str] = set()
    for e in evidence:
        if e.get("kind") in ("web", "page"):
            title = e.get("title") or "web"
            tag = "ok" if e.get("corroborated") else "unconfirmed"
            findings_set.add(f"{tag} {e.get('topic')}: {title} ({e.get('url')})")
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
    mode = state.get("mode") or "research"
    snap_state = {**state, "evidence": evidence, "unresolved": unresolved, "steps": steps}
    report = {
        "question": question,
        "answer": answer,
        "findings": findings,
        "evidence": evidence,
        "unresolved": unresolved,
        "status": status,
        "mode": mode,
        "agents": agents_card(),
        "policies": policies_snapshot(),
        "shared_state": shared_state_snapshot(snap_state),
    }
    return {
        "status": status,
        "report": report,
        "mode": mode,
        "role": "orchestrator",
        "history": [f"role=orchestrator synthesize status={status}"],
    }


def route_after_plan(state: AgentState) -> str:
    if state.get("tasks"):
        return "executor"
    return "synthesize"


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
    g.add_node("triage", triage)
    g.add_node("planner", planner)
    g.add_node("executor", make_executor(tools))
    g.add_node("decide", decide)
    g.add_node("advance", advance)
    g.add_node("retry", retry)
    g.add_node("replan", replan)
    g.add_node("unresolved", mark_unresolved)
    g.add_node("synthesize", synthesize)

    g.add_edge(START, "triage")
    g.add_conditional_edges(
        "triage",
        route_after_triage,
        {"planner": "planner", "synthesize": "synthesize"},
    )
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
        "mode": "",
        "intent": "",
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
