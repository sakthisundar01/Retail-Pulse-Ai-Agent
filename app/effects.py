"""Deterministic "special week" effects.

Idea: a week's *abnormality* is how far its sales sit above/below a local baseline built
from nearby "clean" weeks of the same year (no event, no named weather, no shock).
Event / weather / shock effects are then estimated by least squares of abnormality on
dummies for each event name, weather name and shock occurrence.

These estimates power the rules-based driver lists in Overview ("Easter fell last
year, not this year: about -8 pp") and, in Phase 3, the event-uplift anchor used by
Forecast Assurance. Everything here is plain pandas/numpy; no AI.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import ADS, AVAILABILITY_SHOCK, COMP_PRICE_SHOCK, split_names

WINDOW = 5      # search this many weeks either side for clean neighbours
N_SIDE = 2      # use up to this many clean neighbours per side
SUM_COLS = ["actual_sales", "actual_volume", "actual_sales_ly", "actual_volume_ly",
            "forecast_sales", "forecast_volume", "gross_profit"]


# ─────────────────────────────── weekly frame ───────────────────────────────
def weekly_frame(ads: ADS, category: str | None) -> pd.DataFrame:
    """One row per ISO week for a category or for the total ('All').

    Sums for money/units; sales-weighted means for promo/margin; event & weather tags
    (identical across categories); campaigns as the union across categories.
    """
    cat = ads.check_category(category)
    key = ("weekly", cat)
    if key in ads.cache:
        return ads.cache[key]
    d = ads.scope(cat)
    wt = d.actual_sales.fillna(d.forecast_sales)
    d = d.assign(_wt=wt, _promo=d.promo_share_pct * wt, _depth=d.promo_depth_pct * wt)
    g = d.groupby(["iso_year", "iso_week"], sort=True)
    out = g[SUM_COLS + ["_wt", "_promo", "_depth"]].sum(min_count=1)
    out["year_week"] = g.year_week.first()
    out["period_type"] = g.period_type.first()
    out["promo_share_pct"] = out._promo / out._wt
    out["promo_depth_pct"] = out._depth / out._wt
    out["gross_margin_pct"] = out.gross_profit / out.actual_sales * 100
    out["avg_temp_c"] = g.avg_temp_c.mean()
    out["events"] = g.event_name.first().map(split_names)
    out["weather"] = g.weather_event.first()
    out["campaigns"] = g.campaign_name.agg(lambda s: sorted({n for v in s for n in split_names(v)}))
    out = out.drop(columns=["_wt", "_promo", "_depth"])
    ads.cache[key] = out
    return out


# ─────────────────────────────── shocks ───────────────────────────────
def shock_table(ads: ADS) -> pd.DataFrame:
    """Category-weeks with availability < 95 % or competitor price index < 97, grouped
    into occurrences (consecutive weeks of the same category & kind)."""
    if "shocks" in ads.cache:
        return ads.cache["shocks"]
    a = ads.df[ads.df.actual_sales.notna()]
    parts = []
    for kind, col, thr in (("availability", "availability_pct", AVAILABILITY_SHOCK),
                           ("competitor_price", "comp_price_index", COMP_PRICE_SHOCK)):
        hit = a[a[col] < thr][["category", "iso_year", "iso_week", "year_week", col, "mix_pct_sales"]]
        parts.append(hit.rename(columns={col: "value"}).assign(kind=kind))
    s = pd.concat(parts).sort_values(["category", "kind", "year_week"]).reset_index(drop=True)
    occ, prev = [], None
    for r in s.itertuples():
        same = (prev is not None and prev.category == r.category and prev.kind == r.kind
                and prev.iso_year == r.iso_year and r.iso_week == prev.iso_week + 1)
        occ.append(occ[-1] if same else f"{r.category}|{r.kind}|{r.year_week}")
        prev = r
    s["occurrence"] = occ
    s["label"] = [
        (f"{c} availability {v:.1f}%" if k == "availability" else f"Competitor price index {v:.1f} in {c}")
        for c, k, v in zip(s.category, s.kind, s.value)
    ]
    ads.cache["shocks"] = s
    return s


def shocks_in_week(ads: ADS, category: str, iso_year: int, iso_week: int) -> pd.DataFrame:
    s = shock_table(ads)
    s = s[(s.iso_year == iso_year) & (s.iso_week == iso_week)]
    return s if category == "All" else s[s.category == category]


# ─────────────────────────────── abnormality ───────────────────────────────
def special_flags(ads: ADS, category: str) -> pd.Series:
    w = weekly_frame(ads, category)
    s = shock_table(ads)
    if category != "All":
        s = s[s.category == category]
    shocked = set(zip(s.iso_year, s.iso_week))
    return pd.Series([bool(ev) or (wx is not None) or (k in shocked)
                      for k, ev, wx in zip(w.index, w.events, w.weather)], index=w.index)


def abnormality(sales: pd.Series, special: pd.Series) -> pd.Series:
    """sales / mean(nearest clean neighbours, same year) - 1, as a fraction."""
    out = {}
    for y, s in sales.dropna().groupby(level=0):
        s = s.droplevel(0)
        sp = special.loc[y].reindex(s.index).fillna(False)
        clean = list(s.index[~sp.values])
        for wk, val in s.items():
            left = [k for k in clean if wk - WINDOW <= k < wk][-N_SIDE:]
            right = [k for k in clean if wk < k <= wk + WINDOW][:N_SIDE]
            nb = left + right or [k for k in s.index if 0 < abs(k - wk) <= 2]
            out[(y, wk)] = val / s.loc[nb].mean() - 1
    return pd.Series(out, name="abnormality").rename_axis(["iso_year", "iso_week"])


# ─────────────────────────────── effect model ───────────────────────────────
@dataclass
class EffectModel:
    category: str
    abnormality: pd.Series                    # fraction, per (iso_year, iso_week) with actuals
    effects: dict[str, float]                 # 'event:Easter' -> effect in pp
    occurrences: dict[str, int]               # how many actual weeks informed each effect
    shared_with: dict[str, list[str]] = field(default_factory=dict)  # effects never seen apart

    def effect(self, key: str) -> float | None:
        return self.effects.get(key)


def fit_effects(ads: ADS, category: str | None) -> EffectModel:
    cat = ads.check_category(category)
    key = ("effects", cat)
    if key in ads.cache:
        return ads.cache[key]
    w = weekly_frame(ads, cat)
    abn = abnormality(w.actual_sales, special_flags(ads, cat))
    shocks = shock_table(ads)
    if cat != "All":
        shocks = shocks[shocks.category == cat]
    else:
        shocks = shocks.iloc[0:0]   # total-level shock impact comes from category models x mix
    shock_occ = {(r.iso_year, r.iso_week): r.occurrence for r in shocks.itertuples()}

    rows, ys = [], []
    for k, a in abn.items():
        tags = [f"event:{e}" for e in w.at[k, "events"]]
        if w.at[k, "weather"] is not None:
            tags.append(f"weather:{w.at[k, 'weather']}")
        if k in shock_occ:
            tags.append(f"shock:{shock_occ[k]}")
        if tags:
            rows.append(tags)
            ys.append(a * 100)
    cols = sorted({t for r in rows for t in r})
    X = np.zeros((len(rows), len(cols)))
    idx = {c: i for i, c in enumerate(cols)}
    for i, r in enumerate(rows):
        for t in r:
            X[i, idx[t]] = 1
    coef = np.linalg.lstsq(X, np.array(ys), rcond=None)[0] if cols else np.array([])
    shared = {}
    for c in cols:   # effects that never occur apart from another one cannot be separated
        twins = [o for o in cols if o != c and np.array_equal(X[:, idx[c]], X[:, idx[o]])]
        if twins:
            shared[c] = twins
    model = EffectModel(category=cat, abnormality=abn,
                        effects={c: float(v) for c, v in zip(cols, coef)},
                        occurrences={c: int(X[:, idx[c]].sum()) for c in cols},
                        shared_with=shared)
    ads.cache[key] = model
    return model


def typical_yoy(ads: ADS, category: str, iso_year: int) -> float | None:
    """Median weekly sales YoY (%) over the year's actualised weeks: the 'normal week'."""
    w = weekly_frame(ads, category)
    if iso_year not in w.index.get_level_values(0):
        return None
    y = w.loc[iso_year]
    yoy = (y.actual_sales / y.actual_sales_ly - 1).dropna() * 100
    return float(yoy.median()) if len(yoy) else None
