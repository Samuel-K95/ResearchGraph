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
