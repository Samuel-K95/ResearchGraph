"""Decide-node routing tests."""

from research_agent.graph import rule_decide


def test_rule_decide_ok_advances():
    assert rule_decide({"steps": 1, "last_status": "ok", "retries": 0, "tasks": [], "current": 0}) == "advance"


def test_rule_decide_error_retries():
    assert (
        rule_decide({"steps": 1, "last_status": "error", "retries": 0, "tasks": [{"type": "search"}], "current": 0})
        == "retry"
    )


def test_rule_decide_empty_web_advances():
    state = {
        "steps": 3,
        "last_status": "empty",
        "retries": 0,
        "current": 0,
        "tasks": [{"type": "web_search", "topic": "solar", "tried": ["solar renewable energy"]}],
    }
    assert rule_decide(state) == "advance"


def test_llm_decide_fallback_on_bad_json(monkeypatch):
    from research_agent.graph import decide

    monkeypatch.setattr("api.app.ollama_client.decide_with_ollama", lambda state: None)
    out = decide(
        {
            "decide_mode": "ollama",
            "steps": 1,
            "last_status": "ok",
            "retries": 0,
            "tasks": [{"type": "search", "topic": "solar", "tried": ["solar"]}],
            "current": 0,
        }
    )
    assert out["next"] == "advance"
    assert "source=rule" in out["history"][0]


def test_ollama_cannot_unresolve_ok_web_search(monkeypatch):
    """Regression: LLM decide marked successful web_search as unresolved and dropped evidence."""
    from research_agent.graph import decide

    monkeypatch.setattr(
        "api.app.ollama_client.decide_with_ollama",
        lambda state: "unresolved",
    )
    out = decide(
        {
            "decide_mode": "ollama",
            "steps": 2,
            "last_status": "ok",
            "retries": 1,
            "tasks": [{"type": "web_search", "topic": "anime", "query": "anime", "tried": ["anime"]}],
            "current": 0,
        }
    )
    assert out["next"] == "advance"
    assert "source=rule" in out["history"][0]


def test_empty_open_domain_search_advances():
    state = {
        "steps": 2,
        "last_status": "empty",
        "retries": 0,
        "current": 0,
        "tasks": [{"type": "search", "topic": "anime", "tried": ["anime"]}],
    }
    assert rule_decide(state) == "advance"


def test_empty_verify_advances():
    state = {
        "steps": 2,
        "last_status": "empty",
        "retries": 0,
        "current": 0,
        "tasks": [{"type": "verify", "topic": "anime", "tried": ["anime"]}],
    }
    assert rule_decide(state) == "advance"
