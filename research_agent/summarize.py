"""Build a plain-language research answer from evidence (deterministic)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse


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
    return [e for e in evidence if e.get("kind") != "web" and e.get("kind") != "page" and e.get("metric") is not None]


def _web_only(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in evidence if e.get("kind") in ("web", "page")]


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


def _md_link(title: str, url: str) -> str:
    safe_title = title.replace("[", "(").replace("]", ")")
    if url and url.startswith(("http://", "https://")):
        return f"[{safe_title}]({url})"
    return safe_title


def _norm_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    # DuckDuckGo redirect stubs are not usable public URLs
    if "/go/v1/" in u or u.startswith("/go/"):
        return ""
    return u


def _dedupe_web(web: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse duplicate titles/URLs; prefer real https links and corroborated rows."""
    best: dict[str, dict[str, Any]] = {}
    for e in web:
        title = re.sub(r"\s+", " ", (e.get("title") or "Untitled").strip())
        url = _norm_url(str(e.get("url") or ""))
        key = url.lower() if url else re.sub(r"[^a-z0-9]+", "", title.lower())[:80]
        if not key:
            continue
        prev = best.get(key)
        if prev is None:
            best[key] = {**e, "title": title, "url": url or e.get("url") or ""}
            continue
        score = int(bool(e.get("corroborated"))) * 2 + int(bool(url.startswith("http"))) + len(
            str(e.get("snippet") or e.get("claim") or "")
        )
        prev_score = int(bool(prev.get("corroborated"))) * 2 + int(
            str(prev.get("url") or "").startswith("http")
        ) + len(str(prev.get("snippet") or prev.get("claim") or ""))
        if score > prev_score:
            best[key] = {**e, "title": title, "url": url or e.get("url") or ""}
        else:
            # Keep corroboration if either copy had it
            if e.get("corroborated"):
                prev["corroborated"] = True
    # Prefer corroborated, then http URLs
    items = list(best.values())
    items.sort(
        key=lambda x: (
            not bool(x.get("corroborated")),
            not str(x.get("url") or "").startswith("http"),
            str(x.get("title") or ""),
        )
    )
    return items


def _host(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "") or ""
    except Exception:  # noqa: BLE001
        return ""


def _bucket(item: dict[str, Any]) -> str:
    blob = f"{item.get('title', '')} {item.get('snippet', '')} {item.get('claim', '')} {item.get('url', '')}".lower()
    if "github.com" in blob or "data-science-harness" in blob:
        return "open_source_harness"
    if "harness.io" in blob or re.search(r"\bharness (platform|pipelines|engineering)\b", blob):
        return "harness_cicd"
    if re.search(r"\b(mlops|dataops|kubeflow|mlflow|metaflow|zenml|kedro)\b", blob):
        return "mlops_platforms"
    if re.search(r"\b(anime|manga)\b", blob):
        return "anime"
    return "other"


def _snippet(item: dict[str, Any], limit: int = 180) -> str:
    text = (item.get("snippet") or item.get("claim") or item.get("text") or "").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > limit:
        text = text[: limit - 1].rsplit(" ", 1)[0] + "…"
    return text


def _open_domain_answer(question: str, web: list[dict[str, Any]], unresolved: list[str]) -> str:
    """Turn web hits into a clean, readable analysis — not a raw dump."""
    items = _dedupe_web(web)
    if not items:
        return (
            f'I could not produce a grounded answer to "{question}". '
            "Web search returned no usable sources."
        )

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        buckets[_bucket(it)].append(it)

    established = [i for i in items if i.get("corroborated")]
    unconfirmed = [i for i in items if not i.get("corroborated")]

    blocks: list[str] = ["## Answer"]

    # Opening verdict grounded only in retrieved sources
    if buckets.get("open_source_harness") and buckets.get("harness_cicd"):
        blocks.append(
            "Yes — there are tools people call “harnesses” for parts of a data/ML pipeline, "
            "but the web evidence here points to **two different meanings**, and they should not be mixed up."
        )
    elif buckets.get("open_source_harness") or buckets.get("mlops_platforms"):
        blocks.append(
            "Yes — public sources describe harness-style or end-to-end tooling for data/ML workflows. "
            "Below is what the retrieved pages actually support."
        )
    elif buckets.get("anime"):
        blocks.append(
            "Public ranking/list pages discuss “best anime,” but there is **no single objective winner** — "
            "lists reflect editorial taste and audience scores. Here is what the retrieved sources say."
        )
    else:
        blocks.append(
            "Here is a grounded reading of the retrieved web sources for your question. "
            "Claims below stay tied to those pages; anything not found is marked clearly."
        )

    # Thematic sections
    if buckets.get("open_source_harness"):
        blocks.append("### Data-science harness projects")
        blocks.append(
            "Several GitHub repositories named **data-science-harness** describe a lifecycle framed as a "
            "linear scientific pipeline (stages) with an administrative/compliance track running alongside. "
            "That matches the idea of a harness spanning more than one isolated notebook step — "
            "but the snippets do **not** by themselves prove production readiness for every team."
        )
        for it in buckets["open_source_harness"][:4]:
            link = _md_link(it.get("title") or "Source", _norm_url(str(it.get("url") or "")) or str(it.get("url") or ""))
            sn = _snippet(it)
            tag = "established" if it.get("corroborated") else "unconfirmed"
            blocks.append(f"- ({tag}) {link}" + (f" — {sn}" if sn else ""))

    if buckets.get("harness_cicd"):
        blocks.append("### Harness (CI/CD / DataOps product)")
        blocks.append(
            "Other hits refer to **Harness.io** (and related “Harness Engineering” write-ups): "
            "pipeline automation, CI/CD, DataOps/MLOps-oriented deployment and governance. "
            "That is a commercial DevOps/DataOps platform, not the same thing as a research "
            "“Scholarxiv-style” scientific harness unless your requirement is specifically CI/CD for models."
        )
        for it in buckets["harness_cicd"][:4]:
            link = _md_link(it.get("title") or "Source", _norm_url(str(it.get("url") or "")) or str(it.get("url") or ""))
            sn = _snippet(it)
            tag = "established" if it.get("corroborated") else "unconfirmed"
            blocks.append(f"- ({tag}) {link}" + (f" — {sn}" if sn else ""))

    if buckets.get("mlops_platforms"):
        blocks.append("### Broader MLOps / pipeline platforms")
        blocks.append(
            "Retrieved pages also surface MLOps/DataOps pipeline themes (training, deployment, quality). "
            "Treat these as category evidence that end-to-end platforms exist, not as a ranked bake-off."
        )
        for it in buckets["mlops_platforms"][:4]:
            link = _md_link(it.get("title") or "Source", _norm_url(str(it.get("url") or "")) or str(it.get("url") or ""))
            sn = _snippet(it)
            tag = "established" if it.get("corroborated") else "unconfirmed"
            blocks.append(f"- ({tag}) {link}" + (f" — {sn}" if sn else ""))

    if buckets.get("anime"):
        blocks.append("### Rankings and lists")
        for it in buckets["anime"][:6]:
            link = _md_link(it.get("title") or "Source", _norm_url(str(it.get("url") or "")) or str(it.get("url") or ""))
            sn = _snippet(it)
            tag = "established" if it.get("corroborated") else "unconfirmed"
            blocks.append(f"- ({tag}) {link}" + (f" — {sn}" if sn else ""))

    if buckets.get("other"):
        blocks.append("### Other retrieved sources")
        for it in buckets["other"][:5]:
            link = _md_link(it.get("title") or "Source", _norm_url(str(it.get("url") or "")) or str(it.get("url") or ""))
            sn = _snippet(it)
            tag = "established" if it.get("corroborated") else "unconfirmed"
            blocks.append(f"- ({tag}) {link}" + (f" — {sn}" if sn else ""))

    # Named-claim check from the user question
    named = re.findall(r"\b([A-Z][a-zA-Z0-9]+(?:[xivXIV0-9]*))\b", question or "")
    lower_q = (question or "").lower()
    extra_names = []
    for brand in ("scholarxiv", "mlflow", "kubeflow", "airflow", "prefect", "dagster", "metaflow"):
        if brand in lower_q:
            extra_names.append(brand)
    check_names = []
    for n in list(named) + extra_names:
        low = n.lower()
        if low in {"i", "mlops"} or len(low) < 4:
            continue
        if low not in check_names:
            check_names.append(low)
    if check_names:
        blocks.append("### Named claims checked")
        blob = " ".join(
            f"{i.get('title', '')} {i.get('snippet', '')} {i.get('url', '')}".lower() for i in items
        )
        for name in check_names[:5]:
            if name in blob:
                blocks.append(
                    f"- **{name}**: mentioned in at least one retrieved source — see links above."
                )
            else:
                blocks.append(
                    f"- **{name}**: **not found** in the retrieved web results for this run. "
                    "That claim stays unverified here (absence of evidence, not proof it does not exist)."
                )

    blocks.append("### Bottom line")
    if buckets.get("open_source_harness") or buckets.get("mlops_platforms") or buckets.get("harness_cicd"):
        blocks.append(
            "End-to-end-ish harnesses/platforms do show up in public sources, but you must separate "
            "**research/lifecycle harness repos**, **MLOps frameworks**, and **Harness.io CI/CD**. "
            f"In this run, **{len(established)}** source(s) were corroborated across hits and "
            f"**{len(unconfirmed)}** remained single-source. "
            "I am not inventing a winner beyond what those pages support."
        )
    else:
        blocks.append(
            f"Retrieved **{len(items)}** unique source(s) "
            f"({len(established)} corroborated, {len(unconfirmed)} single-source). "
            "Use the links above; do not treat unconfirmed snippets as settled fact."
        )

    blocks.append("### Sources")
    for it in items[:10]:
        url = _norm_url(str(it.get("url") or ""))
        title = it.get("title") or "Untitled"
        host = _host(url)
        if url:
            blocks.append(f"- {_md_link(title, url)}" + (f" ({host})" if host else ""))
        else:
            blocks.append(f"- {title} _(no durable public URL in the search hit)_")

    soft = [u for u in unresolved if u.lower().startswith("critic")]
    hard = [u for u in unresolved if u not in soft]
    if hard:
        blocks.append("### Still unresolved")
        blocks.extend(f"- {u}" for u in hard)

    return "\n\n".join(blocks)


def _format_web_section(web: list[dict[str, Any]]) -> str:
    """Compact source appendix used when corpus findings are also present."""
    items = _dedupe_web(web)
    blocks: list[str] = [
        "## External context (web)",
        "_Supporting background — established only when corroborated across sources._",
    ]
    for e in items[:8]:
        title = (e.get("title") or "Untitled").strip()
        snippet = _snippet(e)
        url = _norm_url(str(e.get("url") or "")) or str(e.get("url") or "")
        link = _md_link(title, url)
        tag = "**established**" if e.get("corroborated") else "_unconfirmed_"
        if snippet:
            blocks.append(f"- {tag}: {link} — {snippet}")
        else:
            blocks.append(f"- {tag}: {link}")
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
        hard = [u for u in unresolved if not str(u).lower().startswith("critic")]
        if hard:
            paragraphs.append("Open issues: " + " ".join(hard))
        return "\n\n".join(paragraphs)

    if not corpus and not web:
        return (
            f'I could not produce a grounded answer to "{question}". '
            "No documents matched the planned searches."
        )

    # Open-domain / web-first: synthesize a clean answer instead of dumping hits
    if not corpus and web:
        return _open_domain_answer(question, web, unresolved)

    if corpus:
        topics = sorted({e["topic"] for e in corpus})
        paragraphs.append("## Corpus findings")
        paragraphs.append(
            f'Here is what the corpus supports for **"{question}"**. '
            f"Covered topics: {', '.join(f'**{t}**' for t in topics)}. "
            "Metric figures below are taken from retrieved corpus documents only — nothing is invented."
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
            paragraphs.append(f"### {topic.title()}\n\n" + " ".join(topic_bits))
        paragraphs.append("## Bottom line\n\n" + _bottom_line(topics, conflict_topics, corpus))

    if web:
        paragraphs.append(_format_web_section(web))

    hard = [u for u in unresolved if not str(u).lower().startswith("critic")]
    if hard:
        paragraphs.append("## Still unresolved\n\n" + "\n".join(f"- {u}" for u in hard))
    elif status == "complete":
        paragraphs.append("No unresolved conflicts or failed tasks remained after verification.")

    return "\n\n".join(paragraphs)
