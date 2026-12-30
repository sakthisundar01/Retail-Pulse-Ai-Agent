"""Phase 2 - Overview maths, checked against the notes' reference table and the answer_key."""
import re

import pytest

from app import overview as ov

# weeks 1-32 vs same weeks last year (seed-42 dataset)
REFERENCE = [
    (2024, 4.65, -0.58, 5.35),
    (2025, 3.44, 0.45, 3.00),
    (2026, 2.67, -0.16, 3.00),
]


@pytest.mark.parametrize("year,sales,volume,inflation", REFERENCE)
def test_reference_kpis(ads, year, sales, volume, inflation):
    c = ov.kpi_card(ads, year, "All", last_week=32)
    assert c["sales_yoy_pct"] == pytest.approx(sales, abs=0.005)
    assert c["volume_yoy_pct"] == pytest.approx(volume, abs=0.005)
    assert c["inflation_pct"] == pytest.approx(inflation, abs=0.005)


@pytest.mark.parametrize("category", ["All", "Beverages", "Pet Care", "Dairy & Eggs"])
@pytest.mark.parametrize("window", ["full", "ytd"])
def test_decomposition_ties_out(ads, category, window):
    for c in ov.kpi_cards(ads, category, window):
        assert abs(c["decomposition_check"]) < 1e-4
        if category != "All":
            assert c["mix_effect_pct"] == pytest.approx(0, abs=1e-9)


def test_card_windows(ads):
    full = ov.kpi_cards(ads, "All", "full")
    assert [c["window"] for c in full] == ["W1-W52", "W1-W52", "W1-W32"]
    ytd = ov.kpi_cards(ads, "All", "ytd")
    assert [c["window"] for c in ytd] == ["W1-W32"] * 3


def test_mix_block(ads):
    c = ov.kpi_card(ads, 2026, "All")
    assert c["mix"]["top_category"] == "Meat & Poultry"
    assert c["mix"]["biggest_shift_category"] == "Meat & Poultry"
    d = ov.kpi_card(ads, 2026, "Pet Care")
    assert {"share_ty_pct", "share_ly_pct", "shift_pp", "rank"} <= set(d["mix"])


def test_series_shape(ads):
    s = ov.weekly_series(ads, "All", "sales")
    assert set(s["actual"]) == {"2023", "2024", "2025", "2026"}
    assert all(len(v) == 52 for v in s["actual"].values())
    a26, f26 = s["actual"]["2026"], s["forecast"]["2026"]
    assert all(v is not None for v in a26[:32]) and all(v is None for v in a26[32:])
    assert all(v is None for v in f26[:32]) and all(v is not None for v in f26[32:])
    assert any(e["iso_year"] == 2026 and e["iso_week"] == 45 and "Harvest Festival Weekend" in e["names"]
               for e in s["events"])
    v = ov.weekly_series(ads, "Bakery", "volume")
    assert v["unit"] == "units"


def _answer_weeks(answer_key, label, year):
    rows = answer_key[answer_key.type == f"{label} WEEK {year}"]
    return {int(re.match(r"(\d{6})", w).group(1)) for w in rows["where"]}


@pytest.mark.parametrize("year", [2024, 2025, 2026])
def test_best_worst_match_answer_key(ads, answer_key, year):
    r = ov.ranked_weeks(ads, year, "All")
    assert {w["year_week"] for w in r["best"]} == _answer_weeks(answer_key, "BEST", year)
    assert {w["year_week"] for w in r["worst"]} == _answer_weeks(answer_key, "WORST", year)


def _top(ads, cat, yw):
    d = ov.week_drivers(ads, cat, yw // 100, yw % 100)
    return d, d["drivers"][0]


def test_drivers_explain_planted_weeks(ads):
    _, t = _top(ads, "All", 202614)
    assert t["type"] == "event" and t["label"].startswith("Easter this year") and t["impact_pp"] > 5
    assert "last year: W16" in t["label"]
    _, t = _top(ads, "All", 202606)
    assert t["type"] == "weather" and "Snow Event" in t["label"] and t["impact_pp"] < -3
    _, t = _top(ads, "All", 202505)      # best week with no TY event: LY storm
    assert t["side"] == "LY" and "Storm Delta" in t["label"] and t["impact_pp"] > 2
    _, t = _top(ads, "All", 202414)      # Easter moved W14 -> W13
    assert t["side"] == "LY" and "this year: W13" in t["label"] and t["impact_pp"] < -5
    _, t = _top(ads, "Dairy & Eggs", 202514)
    assert t["type"] == "shock" and "availability 87.5%" in t["label"] and t["impact_pp"] < -4
    _, t = _top(ads, "Meat & Poultry", 202541)
    assert t["type"] == "shock" and "Competitor price index 94.0" in t["label"] and t["impact_pp"] < 0


def test_drivers_are_roughly_additive(ads):
    for side in ("best", "worst"):
        for w in ov.ranked_weeks(ads, 2026, "All")[side]:
            total = w["typical_week_yoy_pct"] + w["explained_pp"] + w["unexplained_pp"]
            assert total == pytest.approx(w["sales_yoy_pct"], abs=0.11)
            assert abs(w["unexplained_pp"]) < 3


def test_campaign_context_driver(ads):
    d = ov.week_drivers(ads, "Dairy & Eggs", 2025, 24)
    assert any(x["type"] == "campaign" and "Loyalty Launch" in x["label"] for x in d["drivers"])


# ---- API ----
def test_api_overview(client):
    k = client.get("/overview/kpis", params={"category": "Bakery", "window": "ytd"}).json()
    assert len(k["cards"]) == 3
    assert client.get("/overview/series", params={"metric": "volume"}).status_code == 200
    w = client.get("/overview/weeks", params={"year": 2025}).json()
    assert len(w["best"]) == 3 and len(w["worst"]) == 3
    assert client.get("/overview/kpis", params={"category": "Spaceships"}).status_code == 404
    assert client.get("/overview/series", params={"metric": "margin"}).status_code == 422
    assert client.get("/overview/weeks", params={"year": 2023}).status_code == 404


def test_kpis_agree_with_generator_implementation(ads):
    """Independent cross-check: the generator's own kpis() must agree on whatever data is loaded."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[1] / "tools" / "generate_dummy_ads.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    for y in (2024, 2025, 2026):
        ref = gen.kpis(ads.df, y)
        ours = ov.kpi_card(ads, y, "All", last_week=32)
        assert ours["sales_yoy_pct"] == pytest.approx(ref["sales_yoy"], abs=0.006)
        assert ours["volume_yoy_pct"] == pytest.approx(ref["volume_yoy"], abs=0.006)
        assert ours["inflation_pct"] == pytest.approx(ref["inflation"], abs=0.006)
        assert ours["mix"]["top_category"] == ref["top_mix_cat"]
        assert ours["mix"]["biggest_shift_category"] == ref["biggest_mix_shift"]
