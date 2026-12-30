"""Data layer: load the ADS from local disk, validate it, and expose small helpers.

The app reads ONLY the `data` sheet (or a CSV export of it). The workbook's
`answer_key` sheet lists the planted stories and is used by the test-suite only;
the app never reads it, so nothing it shows can leak from the answers.
Event calendars, category masters, etc. are derived from the `data` sheet itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import get_settings

SEP = " | "  # multi-value separator used in event_name / campaign_name

REQUIRED_COLUMNS = [
    "year_week", "iso_year", "iso_week", "week_start", "week_ending", "period_type", "department", "category",
    "actual_sales", "actual_volume", "actual_asp", "forecast_sales", "forecast_volume",
    "forecast_sales_lo", "forecast_sales_hi", "model", "sales_error_pct", "volume_error_pct",
    "actual_sales_ly", "actual_volume_ly", "yoy_sales_pct", "yoy_volume_pct", "forecast_yoy_sales_pct",
    "mix_pct_sales", "gross_margin_pct", "gross_profit", "promo_share_pct", "promo_depth_pct",
    "availability_pct", "comp_price_index", "penetration_pct", "loyalty_sales_share_pct",
    "event_name", "campaign_name", "weather_event", "avg_temp_c", "rainfall_mm", "school_holiday_flag",
    "consumer_confidence_idx", "macro_food_cpi_yoy_pct",
]
ZONES = ("history", "backtest", "forward")
DEPT_ORDER = ["Fresh", "Ambient", "Frozen", "Chilled", "Household"]   # dropdown order; unknown depts go last

# Thresholds that mark a category-week as "shocked" (used by Overview drivers and,
# later, by Forecast Assurance's ly_distorted_flag).
AVAILABILITY_SHOCK = 95.0   # on-shelf availability below this
COMP_PRICE_SHOCK = 97.0     # competitor price index below this (= they are >3 % cheaper)


class DataError(RuntimeError):
    pass


@dataclass
class ADS:
    df: pd.DataFrame
    path: Path
    categories: list[str] = field(default_factory=list)
    departments: dict[str, str] = field(default_factory=dict)   # category -> department
    cache: dict = field(default_factory=dict, repr=False)       # per-load memo for derived tables

    # ---- calendar ----------------------------------------------------------------
    @property
    def years(self) -> list[int]:
        return sorted(int(y) for y in self.df.iso_year.unique())

    @property
    def last_actual_week(self) -> int:
        return int(self.df.loc[self.df.actual_sales.notna(), "year_week"].max())

    @property
    def first_forecast_week(self) -> int:
        return int(self.df.loc[self.df.forecast_sales.notna(), "year_week"].min())

    def zone_bounds(self) -> dict[str, dict]:
        out = {}
        for z in ZONES:
            s = self.df.loc[self.df.period_type == z, "year_week"]
            out[z] = {"first_week": int(s.min()), "last_week": int(s.max()),
                      "rows": int(len(s)), "weeks": int(s.nunique())}
        return out

    # ---- events -------------------------------------------------------------------
    def event_calendar(self) -> pd.DataFrame:
        """One row per (event_name, iso_year, iso_week), derived from the data sheet."""
        ev = (self.df[["iso_year", "iso_week", "year_week", "event_name"]]
              .dropna(subset=["event_name"]).drop_duplicates())
        ev = ev.assign(event_name=ev.event_name.str.split(SEP, regex=False)).explode("event_name")
        return ev.drop_duplicates().sort_values(["year_week", "event_name"]).reset_index(drop=True)

    def event_weeks(self, name: str) -> dict[int, list[int]]:
        """{iso_year: [iso_week, ...]} for one event."""
        ev = self.event_calendar()
        ev = ev[ev.event_name == name]
        return {int(y): sorted(int(w) for w in g.iso_week) for y, g in ev.groupby("iso_year")}

    # ---- slicing ------------------------------------------------------------------
    def check_category(self, category: str | None) -> str:
        cat = category or "All"
        if cat != "All" and cat not in self.categories:
            raise KeyError(f"Unknown category {cat!r}. Use 'All' or one of: {', '.join(self.categories)}")
        return cat

    def scope(self, category: str | None) -> pd.DataFrame:
        """Rows for one category, or all rows when category is 'All'/None."""
        cat = self.check_category(category)
        return self.df if cat == "All" else self.df[self.df.category == cat]

    def meta(self) -> dict:
        return {
            "rows": int(len(self.df)),
            "columns": int(self.df.shape[1]),
            "source": self.path.name,
            "categories": [{"category": c, "department": self.departments[c]} for c in self.categories],
            "departments": [d for d in DEPT_ORDER if d in self.departments.values()]
                           + sorted(set(self.departments.values()) - set(DEPT_ORDER)),
            "years": self.years,
            "first_week": int(self.df.year_week.min()),
            "last_week": int(self.df.year_week.max()),
            "last_actual_week": self.last_actual_week,
            "first_forecast_week": self.first_forecast_week,
            "zones": self.zone_bounds(),
            "models": sorted(self.df.model.dropna().unique().tolist()),
            "currency": "EUR",
        }


def split_names(value) -> list[str]:
    """'Easter | Pre-Easter' -> ['Easter', 'Pre-Easter']; NaN/None -> []"""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return []
    return [v.strip() for v in str(value).split(SEP) if v.strip()]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"ADS not found at {path}. Put forecasting_ads.xlsx in data/ or set DATA_PATH.")
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, sheet_name="data")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise DataError(f"Unsupported file type {path.suffix!r}; use .xlsx or .csv")


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"ADS is missing columns: {missing}")
    df = df.copy()
    for c in ("year_week", "iso_year", "iso_week", "school_holiday_flag"):
        df[c] = df[c].astype(int)
    for c in ("week_start", "week_ending"):
        df[c] = pd.to_datetime(df[c])
    for c in ("period_type", "department", "category", "model", "event_name", "campaign_name", "weather_event"):
        df[c] = df[c].astype("object").where(df[c].notna(), None)
    bad_zone = set(df.period_type.unique()) - set(ZONES)
    if bad_zone:
        raise DataError(f"Unexpected period_type values: {bad_zone}")
    if df.duplicated(["category", "year_week"]).any():
        raise DataError("Grain violated: duplicate category x year_week rows")
    if (df.year_week != df.iso_year * 100 + df.iso_week).any():
        raise DataError("year_week does not equal iso_year*100 + iso_week")
    fwd = df[df.period_type == "forward"]
    if fwd.actual_sales.notna().any():
        raise DataError("Forward rows must not contain actuals")
    return df.sort_values(["category", "year_week"]).reset_index(drop=True)


def load_ads(path: str | Path) -> ADS:
    path = Path(path)
    df = validate(_read(path))
    cm = df[["category", "department"]].drop_duplicates()
    rank = {d: i for i, d in enumerate(DEPT_ORDER)}
    order = cm.assign(r=cm.department.map(rank).fillna(len(rank))).sort_values(["r", "category"])
    return ADS(df=df, path=path, categories=order.category.tolist(),
               departments=dict(zip(cm.category, cm.department)))


@lru_cache(maxsize=4)
def _cached(path: str, mtime: float) -> ADS:
    return load_ads(path)


def get_ads() -> ADS:
    """Process-wide cached ADS; reloads automatically if the file on disk changes."""
    path = get_settings().data_path
    if not path.exists():
        raise DataError(f"ADS not found at {path}. Put forecasting_ads.xlsx in data/ or set DATA_PATH.")
    return _cached(str(path), path.stat().st_mtime)
