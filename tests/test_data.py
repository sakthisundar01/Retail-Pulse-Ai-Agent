"""Phase 1 - data layer."""
import pandas as pd
import pytest

from app.data import REQUIRED_COLUMNS, DataError, load_ads, validate


def test_grain_and_shape(ads):
    assert ads.df.shape == (2496, 40)
    assert len(ads.categories) == 12
    assert len(set(ads.departments.values())) == 5
    assert not ads.df.duplicated(["category", "year_week"]).any()


def test_zones(ads):
    z = ads.zone_bounds()
    assert z["history"] == {"first_week": 202301, "last_week": 202452, "rows": 1248, "weeks": 104}
    assert z["backtest"] == {"first_week": 202501, "last_week": 202632, "rows": 1008, "weeks": 84}
    assert z["forward"] == {"first_week": 202633, "last_week": 202652, "rows": 240, "weeks": 20}


def test_calendar_markers(ads):
    assert ads.last_actual_week == 202632
    assert ads.first_forecast_week == 202501
    assert ads.years == [2023, 2024, 2025, 2026]
    fwd = ads.df[ads.df.period_type == "forward"]
    assert fwd.actual_sales.isna().all() and fwd.forecast_sales.notna().all()
    assert ads.df[ads.df.period_type == "history"].forecast_sales.isna().all()


def test_event_calendar_is_derived_from_data(ads):
    assert ads.event_weeks("Harvest Festival Weekend") == {2023: [44], 2024: [44], 2025: [44], 2026: [45]}
    assert ads.event_weeks("Easter") == {2023: [14], 2024: [13], 2025: [16], 2026: [14]}


def test_app_never_reads_answer_key(monkeypatch, tmp_path):
    from app import data as data_mod

    seen = []
    real = pd.read_excel

    def spy(path, sheet_name=0, **kw):
        seen.append(sheet_name)
        return real(path, sheet_name=sheet_name, **kw)

    monkeypatch.setattr(data_mod.pd, "read_excel", spy)
    load_ads(data_mod.get_settings().data_path)
    assert seen == ["data"]


def test_validate_rejects_missing_columns(ads):
    with pytest.raises(DataError, match="missing columns"):
        validate(ads.df.drop(columns=["actual_sales"]))


def test_validate_rejects_forward_actuals(ads):
    bad = ads.df.copy()
    bad.loc[bad.period_type == "forward", "actual_sales"] = 1.0
    with pytest.raises(DataError, match="Forward rows"):
        validate(bad)


def test_csv_source_works(ads, tmp_path):
    p = tmp_path / "ads.csv"
    ads.df.to_csv(p, index=False)
    again = load_ads(p)
    assert again.df.shape == ads.df.shape
    assert list(again.df.columns) == REQUIRED_COLUMNS


def test_unknown_category(ads):
    with pytest.raises(KeyError):
        ads.scope("Spaceships")


# ---- API ----
def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["data_loaded"] and r["rows"] == 2496
    assert r["llm_configured"] is False


def test_meta(client):
    m = client.get("/data/meta").json()
    assert m["last_actual_week"] == 202632
    assert m["card_years"] == [2024, 2025, 2026]
    assert len(m["categories"]) == 12
    assert m["departments"] == ["Fresh", "Ambient", "Frozen", "Chilled", "Household"]
    assert "answer_key" not in str(m)
