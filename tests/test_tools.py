"""Unit tests for corpus tools (ok, empty, contradiction vs consistency)."""

from research_agent.tools import search_docs, retrieve_doc, verify_claims


def test_search_docs_ok_solar():
    res = search_docs("solar")
    assert res["status"] == "ok"
    assert len(res["results"]) >= 1
    assert all(d["topic"] == "solar" or "photovoltaic" in d["text"].lower() for d in res["results"])


def test_search_docs_phrase_solar_power():
    res = search_docs("solar power")
    assert res["status"] == "ok"
    assert any(d["topic"] == "solar" for d in res["results"])


def test_verify_claims_phrase_wind_power():
    res = verify_claims("wind power", tolerance_pct=20.0)
    assert res["status"] == "ok"
    assert res["verdict"] == "contradiction"


def test_search_docs_empty():
    res = search_docs("geothermal")
    assert res["status"] == "empty"
    assert res["results"] == []


def test_search_docs_alias_photovoltaic():
    res = search_docs("photovoltaic")
    assert res["status"] == "ok"
    assert len(res["results"]) >= 1


def test_retrieve_doc_ok():
    res = retrieve_doc("d1")
    assert res["status"] == "ok"
    assert res["doc"] is not None
    assert res["doc"]["id"] == "d1"


def test_retrieve_doc_empty():
    res = retrieve_doc("missing")
    assert res["status"] == "empty"
    assert res["doc"] is None


def test_verify_wind_contradiction():
    res = verify_claims("wind", tolerance_pct=20.0)
    assert res["status"] == "ok"
    assert res["verdict"] == "contradiction"
    assert any("capacity_factor" in d for d in res["details"])


def test_verify_solar_consistent():
    res = verify_claims("solar", tolerance_pct=20.0)
    assert res["status"] == "ok"
    assert res["verdict"] == "consistent"
    assert res["details"] == []


def test_verify_insufficient():
    res = verify_claims("hydro", tolerance_pct=20.0)
    assert res["status"] == "empty"
    assert res["verdict"] == "insufficient"
