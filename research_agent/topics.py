"""Known research topics and normalization helpers."""

from __future__ import annotations

KNOWN_TOPICS = ["solar", "wind", "hydro", "geothermal"]


def normalize_topic(text: str) -> str | None:
    """Map free-form phrases like 'solar power' to a known topic token."""
    lower = (text or "").lower().strip()
    if not lower:
        return None
    if lower in KNOWN_TOPICS:
        return lower
    # Prefer longer topic names first if we ever add multi-word topics
    for topic in sorted(KNOWN_TOPICS, key=len, reverse=True):
        if topic in lower:
            return topic
    return None
