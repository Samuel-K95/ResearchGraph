"""Fixed document corpus and search alias map for reproducible runs."""

from typing import TypedDict


class Doc(TypedDict):
    id: str
    topic: str
    title: str
    text: str
    metric: str
    value: float
    source: str


DOCS: list[Doc] = [
    {
        "id": "d1",
        "topic": "solar",
        "title": "Solar capacity factor baseline",
        "text": "Photovoltaic arrays for a small town often achieve a capacity factor near twenty percent under clear skies.",
        "metric": "capacity_factor",
        "value": 20.0,
        "source": "Energy Review 2020",
    },
    {
        "id": "d2",
        "topic": "solar",
        "title": "Solar installed cost",
        "text": "Installed photovoltaic cost for community solar is reported around one dollar ten per watt.",
        "metric": "cost_usd_per_watt",
        "value": 1.1,
        "source": "Market Brief 2022",
    },
    {
        "id": "d3",
        "topic": "solar",
        "title": "Alternate solar capacity estimate",
        "text": "A second photovoltaic survey estimates capacity factor slightly above twenty-one percent.",
        "metric": "capacity_factor",
        "value": 21.0,
        "source": "Town Survey 2021",
    },
    {
        "id": "d4",
        "topic": "wind",
        "title": "Wind capacity factor coastal",
        "text": "Coastal turbine farms report a capacity factor near thirty-five percent in this region.",
        "metric": "capacity_factor",
        "value": 35.0,
        "source": "Wind Atlas 2019",
    },
    {
        "id": "d5",
        "topic": "wind",
        "title": "Wind installed cost",
        "text": "Community-scale turbine cost is listed at about one dollar fifty per watt.",
        "metric": "cost_usd_per_watt",
        "value": 1.5,
        "source": "Cost Report 2020",
    },
    {
        "id": "d6",
        "topic": "wind",
        "title": "Alternate wind capacity estimate",
        "text": "An inland turbine survey finds a lower capacity factor around twenty-four percent.",
        "metric": "capacity_factor",
        "value": 24.0,
        "source": "Town Survey 2021",
    },
]

ALIASES: dict[str, list[str]] = {
    "solar": ["photovoltaic"],
    "wind": ["turbine"],
    "geothermal": ["ground heat"],
}
