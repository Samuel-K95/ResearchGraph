"""Build a plain-language research answer from evidence (deterministic)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


METRIC_WORDS = {
    "capacity_factor": "capacity factor",
    "cost_usd_per_watt": "installed cost",
}

METRIC_UNITS = {
    "capacity_factor": "%",
    "cost_usd_per_watt": " USD/W",
}

TOLERANCE_PCT = 20.0


def _fmt_value(metric: str, value: float) -> str:
    unit = METRIC_UNITS.get(metric, "")
    if metric == "capacity_factor":
        return f"{value:g}{unit}"
    if metric == "cost_usd_per_watt":
        return f"${value:g}/W"
    return f"{value:g}{unit}"


def _metric_name(metric: str) -> str:
    return METRIC_WORDS.get(metric, metric.replace("_", " "))


def _corpus_only(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in evidence if e.get("kind") != "web" and e.get("metric") is not None]


def _web_only(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in evidence if e.get("kind") == "web"]


def _group(evidence: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in evidence:
        grouped[e["topic"]][e["metric"]].append(e)
    return grouped


def _describe_metric(topic: str, metric: str, items: list[dict[str, Any]]) -> tuple[str, bool]:
    values = [float(i["value"]) for i in items]
    sources = [f"{i['source']} ({i['doc']})" for i in items]
    name = _metric_name(metric)

    if len(items) == 1:
        return (
            f"For {topic}, {_fmt_value(metric, values[0])} {name} is reported by {sources[0]}.",
            False,
        )

    lo, hi = min(values), max(values)
    spread = (hi - lo) / hi * 100 if hi else 0.0
    conflict = spread > TOLERANCE_PCT

    if conflict:
        parts = [f"{_fmt_value(metric, float(i['value']))} from {i['source']} ({i['doc']})" for i in items]
        return (
            f"For {topic}, sources disagree on {name}: "
            + "; ".join(parts)
            + f" - about {spread:.0f}% spread, above the {TOLERANCE_PCT:g}% consistency tolerance. "
            "This conflict is left open rather than picking a winner.",
            True,
        )

    joined_sources = ", ".join(sources)
    if lo == hi:
        return (
            f"For {topic}, {name} is consistently {_fmt_value(metric, lo)} across {joined_sources}.",
            False,
        )
    return (
        f"For {topic}, {name} is about {_fmt_value(metric, lo)}-{_fmt_value(metric, hi)} "
        f"({joined_sources}); sources agree within tolerance.",
        False,
    )


def _bottom_line(
    topics: list[str],
    conflict_topics: list[str],
    evidence: list[dict[str, Any]],
) -> str:
    if not evidence:
        return "Bottom line: no usable corpus evidence was recovered for this question."

    if conflict_topics:
        names = ", ".join(sorted(set(conflict_topics)))
        return (
            f"Bottom line: treat {names} estimates as uncertain until conflicting sources are reconciled. "
            "Agreements above are usable; conflicts are highlighted, not averaged away. "
            "Web snippets are supporting context only, not a substitute for corpus metrics."
        )

    if len(topics) >= 2:
        by = _group(evidence)
        hints = []
        for metric, label in (
            ("capacity_factor", "capacity factor"),
            ("cost_usd_per_watt", "installed cost"),
        ):
            present = {t: by[t][metric] for t in topics if metric in by[t]}
            if len(present) < 2:
                continue
            avgs = {t: sum(float(i["value"]) for i in items) / len(items) for t, items in present.items()}
            ordered = sorted(avgs.items(), key=lambda kv: kv[1])
            if metric == "capacity_factor":
                hints.append(
                    f"average reported {label} is higher for {ordered[-1][0]} "
                    f"({ordered[-1][1]:g}%) than {ordered[0][0]} ({ordered[0][1]:g}%)"
                )
            else:
                hints.append(
                    f"average reported {label} is lower for {ordered[0][0]} "
                    f"(${ordered[0][1]:g}/W) than {ordered[-1][0]} (${ordered[-1][1]:g}/W)"
                )
        if hints:
            return "Bottom line: " + "; ".join(hints) + ". Metric figures come from the corpus; web is context only."
        return "Bottom line: multiple topics were researched and corpus sources were consistent within tolerance."

    return "Bottom line: available corpus sources are consistent within tolerance for this topic."


def _format_web_section(web: list[dict[str, Any]]) -> str:
    """Turn raw web hits into a readable retrieval summary by topic."""
    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in web:
        by_topic[str(e.get("topic") or "general")].append(e)

    blocks: list[str] = [
        "External context from web retrieval (supporting background only; not used as numeric evidence):"
    ]
    for topic in sorted(by_topic.keys()):
        hits = by_topic[topic][:3]
        sentences: list[str] = []
        for e in hits:
            title = (e.get("title") or "Untitled").strip()
            snippet = (e.get("snippet") or "").strip()
            url = (e.get("url") or "").strip()
            if snippet:
                snippet_clean = snippet[0].lower() + snippet[1:] if len(snippet) > 1 else snippet.lower()
                sentence = f'From "{title}", {snippet_clean}'
            else:
                sentence = f'"{title}" was retrieved as related background'
            if url:
                sentence += f" [{url}]"
            if not sentence.endswith("."):
                sentence += "."
            sentences.append(sentence)
        blocks.append(f"On {topic}: " + " ".join(sentences))
    return "\n\n".join(blocks)


def build_answer(
    question: str,
    evidence: list[dict[str, Any]],
    unresolved: list[str],
    status: str,
) -> str:
    """Return a multi-paragraph research answer grounded in corpus + web context."""
    paragraphs: list[str] = []
    corpus = _corpus_only(evidence)
    web = _web_only(evidence)

    if not corpus and not web and unresolved:
        paragraphs.append(
            f'I could not produce a grounded answer to "{question}". '
            "Nothing usable was retrieved from the research corpus or the web."
        )
        paragraphs.append("Open issues: " + " ".join(unresolved))
        return "\n\n".join(paragraphs)

    if not corpus and not web:
        return (
            f'I could not produce a grounded answer to "{question}". '
            "No documents matched the planned searches."
        )

    if corpus:
        topics = sorted({e["topic"] for e in corpus})
        paragraphs.append(
            f'Here is what the corpus supports for "{question}". '
            f"Covered topics: {', '.join(topics)}. "
            "Metric figures below are taken from retrieved corpus documents only - nothing is invented."
        )
        grouped = _group(corpus)
        conflict_topics: list[str] = []
        for topic in topics:
            topic_bits: list[str] = []
            for metric in sorted(grouped[topic].keys()):
                sentence, conflict = _describe_metric(topic, metric, grouped[topic][metric])
                topic_bits.append(sentence)
                if conflict:
                    conflict_topics.append(topic)
            paragraphs.append(" ".join(topic_bits))
        paragraphs.append(_bottom_line(topics, conflict_topics, corpus))
    else:
        paragraphs.append(
            f'No corpus metrics were recovered for "{question}". '
            "External web context is shown below but cannot replace verified corpus figures."
        )

    if web:
        paragraphs.append(_format_web_section(web))

    if unresolved:
        paragraphs.append("Still unresolved: " + " ".join(unresolved))
    elif status == "complete":
        paragraphs.append("No unresolved conflicts or failed tasks remained after verification.")

    return "\n\n".join(paragraphs)
