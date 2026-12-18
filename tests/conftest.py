"""Shared fixtures — mock web search so unit tests stay offline/deterministic."""

import pytest


@pytest.fixture(autouse=True)
def _mock_web_search(monkeypatch):
    monkeypatch.setattr(
        "research_agent.tools._ddg_text",
        lambda query, max_results=3: [],
    )
