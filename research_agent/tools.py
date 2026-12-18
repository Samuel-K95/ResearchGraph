"""Deterministic research tools with structured status results."""

from typing import Callable, Literal, TypedDict

from research_agent.corpus import DOCS, Doc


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


def search_docs(query: str) -> SearchResult:
    q = query.lower()
    hits = [d for d in DOCS if q in d["text"].lower() or q in d["topic"].lower()]
    if not hits:
        return {"status": "empty", "results": []}
    return {"status": "ok", "results": hits}


def retrieve_doc(doc_id: str) -> RetrieveResult:
    for d in DOCS:
        if d["id"] == doc_id:
            return {"status": "ok", "doc": d}
    return {"status": "empty", "doc": None}


def verify_claims(topic: str, tolerance_pct: float = 20.0) -> VerifyResult:
    topic_docs = [d for d in DOCS if d["topic"] == topic]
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
            details.append(f"{topic} {metric}: {values} from {ids}")

    if not compared:
        return {"status": "empty", "verdict": "insufficient", "details": []}
    if details:
        return {"status": "ok", "verdict": "contradiction", "details": details}
    return {"status": "ok", "verdict": "consistent", "details": []}


def default_tools() -> dict[str, Callable]:
    return {
        "search": search_docs,
        "retrieve": retrieve_doc,
        "verify": verify_claims,
    }
