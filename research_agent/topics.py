"""Known energy-pack topics and free-form topic extraction."""

from __future__ import annotations

import re

# Local corpus "energy pack" — optional grounding when questions match
KNOWN_TOPICS = ["solar", "wind", "hydro", "geothermal"]

_STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "for",
    "to",
    "of",
    "in",
    "on",
    "vs",
    "versus",
    "compare",
    "comparison",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "are",
    "is",
    "was",
    "were",
    "be",
    "been",
    "being",
    "am",
    "how",
    "much",
    "many",
    "latest",
    "current",
    "about",
    "with",
    "from",
    "into",
    "onto",
    "over",
    "under",
    "small",
    "town",
    "please",
    "me",
    "my",
    "mine",
    "our",
    "your",
    "you",
    "we",
    "they",
    "them",
    "their",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "any",
    "some",
    "all",
    "every",
    "each",
    "out",
    "up",
    "down",
    "off",
    "than",
    "then",
    "too",
    "very",
    "just",
    "also",
    "not",
    "no",
    "yes",
    "do",
    "does",
    "did",
    "done",
    "can",
    "could",
    "would",
    "should",
    "will",
    "shall",
    "may",
    "might",
    "must",
    "tell",
    "find",
    "look",
    "give",
    "get",
    "make",
    "made",
    "know",
    "think",
    "want",
    "need",
    "like",
    "heard",
    "hear",
    "sure",
    "maybe",
    "perhaps",
    "similar",
    "something",
    "everything",
    "anything",
    "nothing",
    "analyze",
    "analysing",
    "analyzing",
    "detailed",
    "research",
    "study",
    "analysis",
    "question",
    "response",
    "answer",
    "solid",
    "grounded",
    "usable",
    "entire",
    "whole",
    "way",
    "time",
    "best",
    "greatest",
    "top",
    "support",
    "supports",
    "supporting",
    "have",
    "has",
    "had",
    "having",
}


def normalize_topic(text: str) -> str | None:
    """Map free-form phrases like 'solar power' to a known energy-pack topic token."""
    lower = (text or "").lower().strip()
    if not lower:
        return None
    if lower in KNOWN_TOPICS:
        return lower
    for topic in sorted(KNOWN_TOPICS, key=len, reverse=True):
        if topic in lower:
            return topic
    return None


def energy_pack_topics(question: str) -> list[str]:
    """Return known energy topics mentioned in the question (order preserved)."""
    lower = (question or "").lower()
    found: list[str] = []
    for t in KNOWN_TOPICS:
        if t in lower and t not in found:
            found.append(t)
    return found


def _named_mentions(question: str) -> list[str]:
    """Capture product/project-like names (e.g. Scholarxiv, MLflow)."""
    names: list[str] = []
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:[xivXIV0-9]*))\b", question or ""):
        token = m.group(1)
        if token.lower() in _STOP or len(token) < 3:
            continue
        if token.lower() not in {n.lower() for n in names}:
            names.append(token)
    # Explicit lowercase brands sometimes typed casually
    lower = (question or "").lower()
    for brand in ("scholarxiv", "mlflow", "kubeflow", "airflow", "prefect", "dagster", "metaflow"):
        if brand in lower and brand not in {n.lower() for n in names}:
            names.append(brand)
    return names


def _strip_filler(question: str) -> str:
    q = (question or "").strip()
    q = re.sub(
        r"^\s*(give\s+me\s+(a\s+)?|please\s+|can\s+you\s+|could\s+you\s+)",
        "",
        q,
        flags=re.I,
    )
    q = re.sub(
        r"\b(are\s+there\s+any|is\s+there\s+a|out\s+there|i\s+heard|but\s+not\s+sure|"
        r"not\s+sure|can\s+you\s+analyze\s+everything|analyze\s+everything|"
        r"solid\s+and\s+grounded\s+response|grounded\s+response|"
        r"detailed\s+research\s+on|research\s+on|research\s+about)\b",
        " ",
        q,
        flags=re.I,
    )
    q = re.sub(r"\s+", " ", q).strip(" ?!.")
    return q


def research_focus(question: str) -> str:
    """One concise subject phrase for open-domain research."""
    cleaned = _strip_filler(question)
    lower = cleaned.lower()

    # Domain heuristics for common portfolio / DS asks
    if re.search(r"\b(harness|framework|platform|toolkit)\b", lower) and re.search(
        r"\b(data\s*science|mlops|machine\s+learning|ml|datascience)\b", lower
    ):
        return "data science MLOps end-to-end pipeline harness"
    if re.search(r"\banime\b", lower):
        if re.search(r"\b(best|greatest|top|all\s+time)\b", lower):
            return "best anime of all time"
        return "anime"
    if re.search(r"\bbatter(y|ies)\b", lower) and re.search(r"\b(cost|price)\b", lower):
        return "battery storage costs"

    words = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", lower)
    content = [w for w in words if w not in _STOP and len(w) > 2]
    # Keep order, unique
    seen: set[str] = set()
    ordered: list[str] = []
    for w in content:
        if w in seen:
            continue
        seen.add(w)
        ordered.append(w)
    if not ordered:
        return cleaned[:80] or "general"
    # Prefer a short noun-ish phrase
    return " ".join(ordered[:5])


def extract_topics(question: str, max_topics: int = 3) -> list[str]:
    """
    Extract 1–3 research topic phrases.

    Prefer energy-pack tokens when present; otherwise one focused subject plus
    any named products mentioned in the question.
    """
    pack = energy_pack_topics(question)
    if pack:
        return pack[:max_topics]

    topics: list[str] = []
    focus = research_focus(question)
    if focus:
        topics.append(focus)

    for name in _named_mentions(question):
        low = name.lower()
        if any(low in t.lower() or t.lower() in low for t in topics):
            continue
        topics.append(low)
        if len(topics) >= max_topics:
            break

    return topics[:max_topics] or ["general"]


def web_query_for(topic: str, question: str) -> str:
    """Domain-agnostic web search query from topic + user question."""
    q = (question or "").strip()
    t = (topic or "").strip()
    lower = q.lower()

    # Named-product follow-ups get a dedicated query
    if t and re.fullmatch(r"[a-z0-9\-]+", t) and t in lower and len(t) >= 5:
        if t in {"scholarxiv", "mlflow", "kubeflow", "airflow", "prefect", "dagster", "metaflow"}:
            return f"{t} research harness OR platform OR pipeline"

    if "data science MLOps" in t or (
        "harness" in lower and re.search(r"\b(data|mlops|pipeline)\b", lower)
    ):
        return (
            "data science MLOps end-to-end harness OR platform "
            "data import training evaluation pipeline"
        )

    if t and len(t.split()) >= 2:
        return t

    bits = [t] if t else []
    if re.search(r"\b(best|greatest|top|of\s+all\s+time|ranking)\b", lower):
        bits.extend(["best", "of all time", "rankings"])
    if re.search(r"\b(cost|price|usd|\$)\b", lower):
        bits.append("cost")
    if re.search(r"\b(202[0-9]|latest|current|recent)\b", lower):
        bits.append("recent")
    if len(bits) <= 1 and t:
        bits.append("overview")
    return " ".join(bits).strip() or research_focus(q) or q
