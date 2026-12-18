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


def _group(evidence: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in evidence:
        grouped[e["topic"]][e["metric"]].append(e)
    return grouped


def _describe_metric(topic: str, metric: str, items: list[dict[str, Any]]) -> tuple[str, bool]:
    """Return (sentence, is_conflict)."""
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
        return "Bottom line: no usable evidence was recovered for this question."

    if conflict_topics:
        names = ", ".join(sorted(set(conflict_topics)))
        return (
            f"Bottom line: treat {names} estimates as uncertain until conflicting sources are reconciled. "
            "Agreements above are usable; conflicts are highlighted, not averaged away."
        )

    if len(topics) >= 2:
        # Cheap comparison hint from capacity_factor / cost if present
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
            return "Bottom line: " + "; ".join(hints) + ". All compared figures come from the corpus above."
        return "Bottom line: multiple topics were researched and sources were consistent within tolerance."

    return "Bottom line: available sources are consistent within tolerance for this topic."


def build_answer(
    question: str,
    evidence: list[dict[str, Any]],
    unresolved: list[str],
    status: str,
) -> str:
    """Return a multi-paragraph research answer grounded only in evidence."""
    paragraphs: list[str] = []

    if not evidence and unresolved:
        lead = (
            f'I could not produce a grounded answer to "{question}". '
            "Nothing usable was retrieved from the research corpus."
        )
        paragraphs.append(lead)
        paragraphs.append("Open issues: " + " ".join(unresolved))
        return "\n\n".join(paragraphs)

    if not evidence:
        return (
            f'I could not produce a grounded answer to "{question}". '
            "No documents matched the planned searches."
        )

    topics = sorted({e["topic"] for e in evidence})
    paragraphs.append(
        f'Here is what the corpus supports for "{question}". '
        f"Covered topics: {', '.join(topics)}. "
        "Figures below are taken from retrieved documents only - nothing is invented."
    )

    grouped = _group(evidence)
    conflict_topics: list[str] = []
    for topic in topics:
        topic_bits: list[str] = []
        for metric in sorted(grouped[topic].keys()):
            sentence, conflict = _describe_metric(topic, metric, grouped[topic][metric])
            topic_bits.append(sentence)
            if conflict:
                conflict_topics.append(topic)
        paragraphs.append(" ".join(topic_bits))

    paragraphs.append(_bottom_line(topics, conflict_topics, evidence))

    if unresolved:
        paragraphs.append("Still unresolved: " + " ".join(unresolved))
    elif status == "complete":
        paragraphs.append("No unresolved conflicts or failed tasks remained after verification.")

    return "\n\n".join(paragraphs)
