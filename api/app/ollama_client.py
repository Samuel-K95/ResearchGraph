"""Ollama readiness probe and optional planner client (Phase 2 fills plan())."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx


def ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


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
    prompt = (
        "Return ONLY JSON array of tasks for a research agent. "
        'Each item: {"type":"search"|"verify","topic":"<topic>","query":"<query>"}. '
        "Known topics: solar, wind, hydro, geothermal. "
        f"Question: {question}"
    )
    try:
        with httpx.Client(timeout=60.0) as client:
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
                return None
            tasks = []
            for i, item in enumerate(data):
                if not isinstance(item, dict):
                    return None
                ttype = item.get("type")
                topic = item.get("topic")
                query = item.get("query") or topic
                if ttype not in ("search", "verify") or not topic or not query:
                    return None
                tasks.append(
                    {
                        "id": i,
                        "type": ttype,
                        "topic": str(topic).lower(),
                        "query": str(query),
                        "tried": [str(query)],
                    }
                )
            return tasks
    except Exception:  # noqa: BLE001
        return None
