"""Pre-agent triage: answer simple asks without entering the research loop."""

from __future__ import annotations

import re
from typing import Any, Literal

Intent = Literal["simple", "research", "clarify"]

_GREETING = re.compile(
    r"^\s*(hi|hello|hey|howdy|good\s+(morning|afternoon|evening))"
    r"(\s+\w+){0,3}[\s!.?]*$",
    re.I,
)
_THANKS = re.compile(r"^\s*(thanks|thank\s+you|thx)[\s!.?]*$", re.I)
_META = re.compile(
    r"\b(what\s+can\s+you\s+do|how\s+do\s+you\s+work|who\s+are\s+you|help|capabilities|"
    r"what\s+is\s+this(\s+app|\s+tool)?)\b",
    re.I,
)
_DEFINITION = re.compile(
    r"^\s*(what\s+is|what'?s|define|definition\s+of)\s+(a\s+|an\s+|the\s+)?(.+?)\??\s*$",
    re.I,
)
_RESEARCH_CUES = re.compile(
    r"\b(compare|versus|vs\.?|research|sources?|cite|citation|evidence|latest|current|"
    r"202[0-9]|cost|costs|price|prices|metric|metrics|data|statistics|how\s+much|"
    r"capacity\s+factor|installed\s+cost|trade-?offs?|pros\s+and\s+cons|"
    r"find\s+out|look\s+up|verify|corroborat)\b",
    re.I,
)
_TOPICISH = re.compile(
    r"\b(solar|wind|hydro|geothermal|battery|batteries|nuclear|coal|oil|gas|"
    r"climate|ai|llm|medicine|vaccine|crypto|bitcoin|economy|inflation)\b",
    re.I,
)
_VAGUE = re.compile(
    r"^\s*(tell\s+me\s+about\s+it|more|go\s+on|and\?|what\s+about\s+that)\s*\??\s*$",
    re.I,
)

_DEFINITIONS: dict[str, str] = {
    "capacity factor": (
        "A **capacity factor** is the ratio of actual energy produced over a period "
        "to the maximum possible if the plant ran at full rated power the whole time. "
        "It is usually expressed as a percentage."
    ),
    "installed cost": (
        "**Installed cost** (often USD per watt) is the upfront capital cost to build "
        "and install a generation system, not including ongoing fuel or O&M."
    ),
    "photovoltaic": (
        "**Photovoltaic (PV)** systems convert sunlight directly into electricity using "
        "semiconductor cells — the usual meaning of “solar power” in this agent’s energy pack."
    ),
    "renewable energy": (
        "**Renewable energy** comes from sources that replenish on human timescales "
        "(solar, wind, hydro, geothermal, etc.), as opposed to finite fossil fuels."
    ),
}


def _simple_help_answer() -> str:
    return (
        "## How I can help\n\n"
        "Ask a **research question** (compare topics, look up costs, verify claims) and I will "
        "plan tools, search a local energy corpus when relevant, enrich from the web, and "
        "cross-check findings.\n\n"
        "For a quick definition or greeting, I answer directly without running the research agents."
    )


def _definition_answer(term: str) -> str | None:
    key = term.strip().lower().rstrip("?.")
    key = re.sub(r"^(a|an|the)\s+", "", key)
    if key in _DEFINITIONS:
        return f"## {key.title()}\n\n{_DEFINITIONS[key]}"
    # Fuzzy: match known keys contained in the phrase
    for known, text in _DEFINITIONS.items():
        if known in key or key in known:
            return f"## {known.title()}\n\n{text}"
    return None


def classify_intent(question: str) -> Intent:
    q = (question or "").strip()
    if not q:
        return "clarify"
    if _VAGUE.match(q):
        return "clarify"
    if _GREETING.match(q) or _THANKS.match(q) or _META.search(q):
        return "simple"
    # Definitions before research cues (e.g. "what is a capacity factor?")
    if _DEFINITION.match(q):
        return "simple"
    if _RESEARCH_CUES.search(q):
        return "research"
    if _TOPICISH.search(q) and len(q.split()) >= 4:
        return "research"
    if len(q.split()) <= 3 and not _TOPICISH.search(q):
        return "clarify"
    # Short topic-only prompts still need research if they name a domain
    if _TOPICISH.search(q):
        return "research"
    return "clarify"


def triage_question(question: str) -> dict[str, Any]:
    """Return intent, mode, and optional direct markdown answer."""
    intent = classify_intent(question)
    if intent == "research":
        return {"intent": "research", "mode": "research", "answer": ""}

    if intent == "clarify":
        return {
            "intent": "clarify",
            "mode": "simple",
            "answer": (
                "## Need a bit more detail\n\n"
                "What topic should I research, and what do you want compared or verified "
                "(for example costs, capacity factor, or recent sources)?"
            ),
        }

    # simple
    if _GREETING.match(question.strip()) or _THANKS.match(question.strip()) or _META.search(question):
        return {"intent": "simple", "mode": "simple", "answer": _simple_help_answer()}

    m = _DEFINITION.match(question.strip())
    if m:
        term = m.group(3) or ""
        defined = _definition_answer(term)
        if defined:
            return {"intent": "simple", "mode": "simple", "answer": defined}
        # Unknown definition → treat as research so we can look it up
        return {"intent": "research", "mode": "research", "answer": ""}

    return {"intent": "simple", "mode": "simple", "answer": _simple_help_answer()}
