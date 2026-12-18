"""Ollama readiness probe and optional planner client."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import httpx

from research_agent.topics import KNOWN_TOPICS, normalize_topic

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


def plan_with_ollama(question: str) -> list[dict[str, Any]] | None:
    """Ask Ollama for a task list. Returns None on any failure (caller falls back)."""
    base = ollama_base_url()
    model = ollama_model()
    timeout = ollama_generate_timeout()
    known = ", ".join(KNOWN_TOPICS)
    prompt = (
        "Return ONLY a JSON array of tasks for a research agent. "
        'Each item must be {"type":"search"|"verify","topic":"<topic>","query":"<query>"}. '
        f"topic and query MUST be exactly one of: {known}. "
        "Do not use phrases like 'solar power' — use 'solar'. "
        "For each topic found in the question, emit one search task then one verify task. "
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
            tasks = []
            for i, item in enumerate(data):
                if not isinstance(item, dict):
                    return None
                ttype = item.get("type")
                raw_topic = str(item.get("topic") or "")
                raw_query = str(item.get("query") or raw_topic)
                topic = normalize_topic(raw_topic) or normalize_topic(raw_query)
                if ttype not in ("search", "verify") or not topic:
                    return None
                # Tools expect the canonical topic token as the query
                query = topic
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
            # Always enrich: append one web_search per unique topic
            seen_topics: list[str] = []
            for t in tasks:
                if t["topic"] not in seen_topics:
                    seen_topics.append(t["topic"])
            next_id = len(tasks)
            for topic in seen_topics:
                q = f"{topic} renewable energy"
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
