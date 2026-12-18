"""Deterministic research tools with structured status results."""

from __future__ import annotations

import re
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


class FetchPageResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    url: str
    title: str
    text: str
    error: str


class CriticResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    flags: list[str]
    details: list[str]


class CorroborateResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    evidence: list[dict[str, Any]]
    details: list[str]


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


def web_search(query: str, topic: str | None = None) -> WebSearchResult:
    label = (topic or normalize_topic(query) or "general").strip() or "general"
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
                "id": f"web-{label.replace(' ', '-')}-{i+1}",
                "title": title or "Untitled",
                "url": url,
                "snippet": snippet,
                "topic": label,
            }
        )
    if not hits:
        return {"status": "empty", "results": [], "error": ""}
    return {"status": "ok", "results": hits, "error": ""}


def _fetch_url(url: str) -> tuple[str, str]:
    """Isolated HTTP fetch for monkeypatching. Returns (title, text)."""
    import httpx

    with httpx.Client(timeout=8.0, follow_redirects=True) as client:
        res = client.get(url, headers={"User-Agent": "AgentiResearchBot/0.1"})
        res.raise_for_status()
        raw = res.text or ""
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
    title = _clean_text(title_m.group(1) if title_m else "", limit=120)
    # Strip scripts/styles then tags
    body = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    body = _clean_text(body, limit=1200)
    return title, body


def fetch_page(url: str) -> FetchPageResult:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return {"status": "empty", "url": url, "title": "", "text": "", "error": "invalid url"}
    try:
        title, text = _fetch_url(url)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "url": url, "title": "", "text": "", "error": str(exc)}
    if not text:
        return {"status": "empty", "url": url, "title": title, "text": "", "error": ""}
    return {"status": "ok", "url": url, "title": title or url, "text": text, "error": ""}


def critic_review(topic: str, evidence: list[dict[str, Any]] | None = None) -> CriticResult:
    """Flag weak / duplicate / thin web evidence for a topic."""
    evidence = evidence or []
    topic_l = (topic or "").lower().strip()
    related = [
        e
        for e in evidence
        if e.get("kind") in ("web", "page")
        and (not topic_l or topic_l in str(e.get("topic") or "").lower() or topic_l == "general")
    ]
    if topic_l and topic_l != "general":
        related = [
            e
            for e in evidence
            if e.get("kind") in ("web", "page")
            and topic_l in str(e.get("topic") or "").lower()
        ]
    if not related:
        return {
            "status": "empty",
            "flags": ["no_web_evidence"],
            "details": [f"No web/page evidence to critique for topic '{topic}'"],
        }

    flags: list[str] = []
    details: list[str] = []
    urls = [str(e.get("url") or "") for e in related]
    if len(urls) != len(set(urls)):
        flags.append("duplicate_urls")
        details.append("Duplicate URLs found among web hits")

    thin = [e for e in related if len(str(e.get("snippet") or e.get("claim") or "")) < 40]
    if thin:
        flags.append("thin_snippets")
        details.append(f"{len(thin)} source(s) have very short snippets")

    if len(related) < 2:
        flags.append("single_source")
        details.append("Fewer than two independent web sources for this topic")

    # Off-topic: title/snippet share no token with topic
    topic_tokens = {t for t in re.findall(r"[a-z0-9]+", topic_l) if len(t) > 2}
    if topic_tokens:
        off = 0
        for e in related:
            blob = f"{e.get('title', '')} {e.get('snippet', '')} {e.get('claim', '')}".lower()
            if not any(t in blob for t in topic_tokens):
                off += 1
        if off:
            flags.append("possible_off_topic")
            details.append(f"{off} hit(s) may be off-topic relative to '{topic}'")

    if not flags:
        return {"status": "ok", "flags": [], "details": ["No major quality issues flagged"]}
    return {"status": "ok", "flags": flags, "details": details}


def _claim_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 3}


def corroborate_claims(
    topic: str = "",
    evidence: list[dict[str, Any]] | None = None,
) -> CorroborateResult:
    """
    Mark web/page claims corroborated when ≥2 independent sources share content tokens.
    Corpus metric rows with verify-consistent peers are treated as corroborated.
    """
    evidence = [dict(e) for e in (evidence or [])]
    if not evidence:
        return {"status": "empty", "evidence": [], "details": ["No evidence to corroborate"]}

    webish = [e for e in evidence if e.get("kind") in ("web", "page")]
    corpus = [e for e in evidence if e.get("kind") == "corpus" or (e.get("metric") is not None and e.get("kind") != "web")]

    # Corpus: same topic+metric with ≥2 docs → corroborated unless already conflict-tagged
    by_tm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in corpus:
        key = (str(e.get("topic")), str(e.get("metric")))
        by_tm.setdefault(key, []).append(e)
    for items in by_tm.values():
        ok = len(items) >= 2 and not any(i.get("conflict") for i in items)
        for i in items:
            i["corroborated"] = bool(ok)
            i["source_tier"] = i.get("source_tier") or "corpus"

    # Web: pairwise token overlap
    for e in webish:
        e.setdefault("claim", e.get("snippet") or e.get("title") or "")
        e.setdefault("source_tier", "web")
        e["corroborated"] = False

    for i, a in enumerate(webish):
        tokens_a = _claim_tokens(str(a.get("claim") or a.get("snippet") or a.get("title") or ""))
        if not tokens_a:
            continue
        url_a = str(a.get("url") or "")
        partners = 0
        for j, b in enumerate(webish):
            if i == j:
                continue
            url_b = str(b.get("url") or "")
            if url_a and url_b and url_a == url_b:
                continue
            tokens_b = _claim_tokens(str(b.get("claim") or b.get("snippet") or b.get("title") or ""))
            if len(tokens_a & tokens_b) >= 2:
                partners += 1
        if partners >= 1:
            a["corroborated"] = True

    details = [
        f"corroborated_web={sum(1 for e in webish if e.get('corroborated'))}/{len(webish)}",
        f"corroborated_corpus={sum(1 for e in corpus if e.get('corroborated'))}/{len(corpus)}",
    ]
    # Return full evidence list with updates applied
    out = corpus + webish
    # Preserve any other kinds
    seen_ids = {id(e) for e in out}
    for e in evidence:
        if id(e) not in seen_ids and e.get("kind") not in ("web", "page", "corpus"):
            out.append(e)
    return {"status": "ok", "evidence": out, "details": details}


def default_tools() -> dict[str, Callable]:
    return {
        "search": search_docs,
        "retrieve": retrieve_doc,
        "verify": verify_claims,
        "web_search": web_search,
        "fetch_page": fetch_page,
        "critic": critic_review,
        "corroborate": corroborate_claims,
    }
