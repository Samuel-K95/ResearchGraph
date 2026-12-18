"""Deterministic research tools with structured status results."""

from __future__ import annotations

from typing import Any, Callable, Literal, TypedDict

from research_agent.corpus import DOCS, Doc
from research_agent.topics import normalize_topic


class SearchResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    results: list[Doc]


class RetrieveResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    doc: Doc | None


class VerifyResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    verdict: str
    details: list[str]


class WebHit(TypedDict):
    id: str
    title: str
    url: str
    snippet: str
    topic: str


class WebSearchResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    results: list[WebHit]
    error: str


def search_docs(query: str) -> SearchResult:
    q = query.lower().strip()
    topic = normalize_topic(q)
    hits = [
        d
        for d in DOCS
        if q in d["text"].lower()
        or q in d["topic"].lower()
        or d["topic"].lower() in q
        or (topic is not None and d["topic"] == topic)
    ]
    seen: set[str] = set()
    unique: list[Doc] = []
    for d in hits:
        if d["id"] in seen:
            continue
        seen.add(d["id"])
        unique.append(d)
    if not unique:
        return {"status": "empty", "results": []}
    return {"status": "ok", "results": unique}


def retrieve_doc(doc_id: str) -> RetrieveResult:
    for d in DOCS:
        if d["id"] == doc_id:
            return {"status": "ok", "doc": d}
    return {"status": "empty", "doc": None}


def verify_claims(topic: str, tolerance_pct: float = 20.0) -> VerifyResult:
    resolved = normalize_topic(topic) or topic.lower().strip()
    topic_docs = [d for d in DOCS if d["topic"] == resolved]
    by_metric: dict[str, list[Doc]] = {}
    for d in topic_docs:
        by_metric.setdefault(d["metric"], []).append(d)

    details: list[str] = []
    compared = False
    for metric, docs in by_metric.items():
        if len(docs) < 2:
            continue
        compared = True
        values = [d["value"] for d in docs]
        spread = (max(values) - min(values)) / max(values) * 100
        if spread > tolerance_pct:
            ids = [d["id"] for d in docs]
            details.append(f"{resolved} {metric}: {values} from {ids}")

    if not compared:
        return {"status": "empty", "verdict": "insufficient", "details": []}
    if details:
        return {"status": "ok", "verdict": "contradiction", "details": details}
    return {"status": "ok", "verdict": "consistent", "details": []}


def _clean_text(value: str, limit: int = 280) -> str:
    """Normalize web snippet/title text for readable answers."""
    import html
    import re

    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        cut = text[: limit - 1].rsplit(" ", 1)[0]
        text = (cut or text[: limit - 1]).rstrip(".,;:") + "…"
    return text


def _ddg_text(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Isolated for monkeypatching in tests."""
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover - older package name
        from duckduckgo_search import DDGS

    with DDGS() as client:
        return list(client.text(query, max_results=max_results))


def web_search(query: str) -> WebSearchResult:
    topic = normalize_topic(query) or "general"
    try:
        raw = _ddg_text(query, max_results=3)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "results": [], "error": str(exc)}
    hits: list[WebHit] = []
    for i, row in enumerate(raw):
        title = _clean_text(str(row.get("title") or "Untitled"), limit=120)
        snippet = _clean_text(str(row.get("body") or row.get("snippet") or ""), limit=220)
        url = str(row.get("href") or row.get("link") or "").strip()
        if not title and not snippet:
            continue
        hits.append(
            {
                "id": f"web-{topic}-{i+1}",
                "title": title or "Untitled",
                "url": url,
                "snippet": snippet,
                "topic": topic,
            }
        )
    if not hits:
        return {"status": "empty", "results": [], "error": ""}
    return {"status": "ok", "results": hits, "error": ""}


def default_tools() -> dict[str, Callable]:
    return {
        "search": search_docs,
        "retrieve": retrieve_doc,
        "verify": verify_claims,
        "web_search": web_search,
    }
