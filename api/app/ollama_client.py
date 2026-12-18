"""Ollama readiness probe, triage helper, and optional planner client."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import httpx

from research_agent.topics import KNOWN_TOPICS, normalize_topic, web_query_for

logger = logging.getLogger(__name__)


def ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


def ollama_generate_timeout() -> float | None:
    """Generate timeout in seconds. Default None = wait indefinitely (cold CPU loads)."""
    raw = os.getenv("OLLAMA_TIMEOUT", "").strip().lower()
    if raw in ("", "none", "0", "inf", "infinite"):
        return None
    return float(raw)


def probe_ollama(timeout: float = 2.0) -> dict[str, Any]:
    base = ollama_base_url()
    model = ollama_model()
    try:
        with httpx.Client(timeout=timeout) as client:
            tags = client.get(f"{base}/api/tags")
            tags.raise_for_status()
            names = [m.get("name", "") for m in tags.json().get("models", [])]
            ready = any(model in n or n.startswith(model.split(":")[0]) for n in names)
            return {
                "status": "ready" if ready else "unavailable",
                "base_url": base,
                "model": model,
                "models": names,
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unavailable",
            "base_url": base,
            "model": model,
            "error": str(exc),
        }


def triage_with_ollama(question: str) -> dict[str, Any] | None:
    """Optional LLM triage. Returns None on failure (caller uses rules)."""
    base = ollama_base_url()
    model = ollama_model()
    timeout = ollama_generate_timeout()
    prompt = (
        "Classify the user message. Return ONLY JSON: "
        '{"intent":"simple"|"research"|"clarify","answer":"<markdown if simple/clarify else empty>"}. '
        "simple = greeting, thanks, help, or a short definition needing no sources. "
        "research = needs tools, comparison, numbers, citations, or open-domain lookup. "
        "clarify = too vague to act. "
        f"Message: {question}"
    )
    try:
        with httpx.Client(timeout=timeout if timeout is not None else 60.0) as client:
            res = client.post(
                f"{base}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            )
            res.raise_for_status()
            data = json.loads(res.json().get("response", "{}"))
            intent = str(data.get("intent") or "").strip().lower()
            if intent not in ("simple", "research", "clarify"):
                return None
            answer = str(data.get("answer") or "")
            mode = "simple" if intent in ("simple", "clarify") else "research"
            return {"intent": intent, "mode": mode, "answer": answer}
    except Exception as exc:  # noqa: BLE001
        logger.warning("ollama triage failed: %s", exc)
        return None


def plan_with_ollama(question: str) -> list[dict[str, Any]] | None:
    """Ask Ollama for a task list. Returns None on any failure (caller falls back)."""
    base = ollama_base_url()
    model = ollama_model()
    timeout = ollama_generate_timeout()
    known = ", ".join(KNOWN_TOPICS)
    prompt = (
        "Return ONLY a JSON array of tasks for a research agent. "
        'Each item: {"type":"search"|"verify"|"web_search","topic":"<topic>","query":"<query>"}. '
        f"Energy-pack corpus topics ONLY: {known}. "
        "Emit search/verify ONLY for those energy-pack topics when they appear in the question. "
        "For everything else (anime, movies, science, etc.) emit web_search only — "
        "do NOT emit search or verify. "
        "web_search query must be a full useful search string from the user question "
        "(e.g. 'best anime of all time rankings critics'), not a single word. "
        "Do not invent numeric answers. "
        f"Question: {question}"
    )
    started = time.perf_counter()
    try:
        logger.info("ollama generate start model=%s timeout=%s", model, timeout)
        with httpx.Client(timeout=timeout) as client:
            res = client.post(
                f"{base}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            )
            res.raise_for_status()
            text = res.json().get("response", "")
            data = json.loads(text)
            if isinstance(data, dict) and "tasks" in data:
                data = data["tasks"]
            if not isinstance(data, list) or not data:
                elapsed = time.perf_counter() - started
                logger.warning("ollama generate invalid payload after %.2fs", elapsed)
                return None
            tasks: list[dict[str, Any]] = []
            for i, item in enumerate(data):
                if not isinstance(item, dict):
                    return None
                ttype = item.get("type")
                raw_topic = str(item.get("topic") or "")
                raw_query = str(item.get("query") or raw_topic)
                pack = normalize_topic(raw_topic) or normalize_topic(raw_query)
                topic = pack or raw_topic.strip().lower() or raw_query.strip().lower()
                if ttype not in ("search", "verify", "web_search") or not topic:
                    return None
                if ttype in ("search", "verify"):
                    # Drop corpus tasks for open-domain topics (no local docs)
                    if not pack:
                        continue
                    query = pack
                    topic = pack
                else:
                    query = raw_query.strip()
                    # Prefer a rich query derived from the question when the model
                    # returns a one-word stub like "anime"
                    if len(query.split()) < 2:
                        query = web_query_for(topic, question) or question.strip()
                tasks.append(
                    {
                        "id": i,
                        "type": ttype,
                        "topic": topic,
                        "query": query,
                        "tried": [query],
                    }
                )
            if not tasks:
                return None

            # Ensure web enrichment + critic + corroborate
            topics_ordered: list[str] = []
            for t in tasks:
                if t["topic"] not in topics_ordered:
                    topics_ordered.append(t["topic"])
            if not any(t["type"] == "web_search" for t in tasks):
                next_id = len(tasks)
                for topic in topics_ordered:
                    q = web_query_for(topic, question)
                    tasks.append(
                        {
                            "id": next_id,
                            "type": "web_search",
                            "topic": topic,
                            "query": q,
                            "tried": [q],
                        }
                    )
                    next_id += 1
            next_id = max(t["id"] for t in tasks) + 1
            for topic in topics_ordered:
                tasks.append(
                    {
                        "id": next_id,
                        "type": "critic",
                        "topic": topic,
                        "query": topic,
                        "tried": [topic],
                    }
                )
                next_id += 1
            tasks.append(
                {
                    "id": next_id,
                    "type": "corroborate",
                    "topic": topics_ordered[0],
                    "query": topics_ordered[0],
                    "tried": [topics_ordered[0]],
                }
            )
            elapsed = time.perf_counter() - started
            logger.info("ollama generate ok in %.2fs tasks=%d", elapsed, len(tasks))
            return tasks
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - started
        logger.warning("ollama generate failed after %.2fs: %s", elapsed, exc)
        return None


def decide_with_ollama(state: dict[str, Any]) -> str | None:
    """Ask Ollama for the next graph action. Returns None on failure."""
    allowed = {"advance", "retry", "replan", "unresolved", "synthesize"}
    base = ollama_base_url()
    model = ollama_model()
    timeout = ollama_generate_timeout()
    tasks = state.get("tasks") or []
    idx = state.get("current", 0)
    task = tasks[idx] if idx < len(tasks) else {}
    prompt = (
        "You are a router for a research agent. Return ONLY JSON: "
        '{"action":"advance|retry|replan|unresolved|synthesize"}. '
        f"last_status={state.get('last_status')}, retries={state.get('retries')}, "
        f"steps={state.get('steps')}, task_type={task.get('type')}, "
        f"task_topic={task.get('topic')}, tried={task.get('tried')}. "
        "Rules: ok -> advance; error with retries left -> retry; "
        "empty web_search/fetch_page/critic/corroborate -> advance; "
        "empty search with unused alias -> replan; otherwise unresolved; "
        "if steps too high -> synthesize."
    )
    try:
        with httpx.Client(timeout=timeout if timeout is not None else 120.0) as client:
            res = client.post(
                f"{base}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            )
            res.raise_for_status()
            data = json.loads(res.json().get("response", "{}"))
            action = str(data.get("action") or "").strip().lower()
            if action in allowed:
                return action
            return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("ollama decide failed: %s", exc)
        return None
