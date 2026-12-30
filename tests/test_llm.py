"""LLM layer: number validator, one-retry guard-rail, template fallback. No network calls."""
from dataclasses import replace

import pytest

from app import llm
from app import overview as ov
from app.config import get_settings

PACK = {"kpi": {"sales_yoy_pct": 3.44, "sales_eur_m": 24.3, "period": "2025 vs 2026", "window": "W1-W32"},
        "best": [{"year_week": 202614, "impact_pp": -8.7}]}


def test_extract_numbers():
    found = {f.text: (f.value, f.scale) for f in llm.extract_numbers("Sales €24.3m, +4.4 pp, 1,234.5 units in W14")}
    assert found["€24.3m"] == (24.3, 1e6)
    assert found["+4.4"] == (4.4, 1.0)
    assert found["1,234.5"] == (1234.5, 1.0)
    assert not any(v == 14 for v, _ in found.values())   # 'W14' is a label, not a claim


@pytest.mark.parametrize("text", [
    "Sales grew 3.44%.", "Sales grew 3.4%.", "Sales grew about 3%.", "Easter cost 8.7 pp.",
    "Sales were €24.3m.", "Week 14 of 2026 was best.", "Top 3 weeks", "In 2025 vs 2026 (W1-W32)",
])
def test_validator_accepts_traceable_numbers(text):
    assert llm.validate_numbers(text, PACK) == []


@pytest.mark.parametrize("text,bad", [
    ("Sales grew 3.6%.", "3.6"), ("Sales were €25m.", "€25m"), ("Across 47 stores", "47"),
    ("Week 15 was best", "15"),
])
def test_validator_rejects_invented_numbers(text, bad):
    assert bad in llm.validate_numbers(text, PACK)


def _configured():
    return replace(get_settings(), llm_provider="anthropic", llm_api_key="test-key")


def test_narrate_retries_once_then_passes(monkeypatch):
    calls = []

    def fake(system, user, **kw):
        calls.append(user)
        return "- Sales grew 9.9%." if len(calls) == 1 else "- Sales grew 3.4%."

    monkeypatch.setattr(llm, "complete", fake)
    n = llm.narrate("sys", PACK, "task", fallback=lambda p: "- x", settings=_configured())
    assert n.source == "llm" and n.attempts == 2 and n.verified
    assert "9.9" in calls[1]          # feedback names the offending number


def test_narrate_reports_unverified_after_retry(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "- Sales grew 9.9%.")
    n = llm.narrate("sys", PACK, "task", fallback=lambda p: "- x", settings=_configured())
    assert n.attempts == 2 and not n.verified and n.unverified == ["9.9"]


def test_narrate_falls_back_on_error(monkeypatch):
    def boom(*a, **k):
        raise llm.LLMError("network down")

    monkeypatch.setattr(llm, "complete", boom)
    n = llm.narrate("sys", PACK, "task", fallback=lambda p: "- Sales grew 3.4%.", settings=_configured())
    assert n.source == "template" and n.error == "network down" and n.verified


def test_unconfigured_uses_template():
    n = llm.narrate("sys", PACK, "task", fallback=lambda p: "- Sales grew 3.4%.")
    assert n.source == "template" and n.attempts == 0


@pytest.mark.parametrize("category", ["All", "Fruit & Veg", "Dairy & Eggs", "Meat & Poultry", "Bakery",
                                      "Snacks & Confectionery", "Beverages", "Cereals & Breakfast",
                                      "Frozen Foods", "Ready Meals", "Household Cleaning",
                                      "Health & Beauty", "Pet Care"])
def test_template_summary_is_fully_traceable(ads, category):
    for year in (2024, 2025, 2026):
        pack = ov.evidence_pack(ads, category, year)
        bullets = ov.template_summary(pack)
        assert 5 <= len(bullets) <= 6
        assert llm.validate_numbers("\n".join(bullets), pack) == []


def test_parse_bullets():
    assert llm.parse_bullets("Intro\n- one\n* two\n3. three") == ["one", "two", "three"]
    assert llm.parse_bullets("just text") == ["just text"]


def test_summary_endpoint_without_llm(client):
    r = client.post("/overview/summary", json={"category": "Pet Care"}).json()
    assert r["source"] == "template" and r["verified"] and len(r["bullets"]) == 6
    assert r["evidence"]["scope"]["category"] == "Pet Care"
    assert client.get("/overview/evidence", params={"category": "Pet Care"}).json() == r["evidence"]
