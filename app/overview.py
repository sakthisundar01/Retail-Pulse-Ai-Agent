"""Section 00 - Overview: KPI cards, weekly series, best/worst weeks with rules-based drivers,
and the evidence pack that the AI summariser narrates.

Every number here is computed with pandas. The LLM never sees raw rows, only the
evidence pack, and never produces a number that is not in it (see llm.validate_numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ADS
from .effects import fit_effects, shocks_in_week, typical_yoy, weekly_frame

PROMO_DELTA_PP = 2.0       # promo-share change worth mentioning as a driver
TEMP_DELTA_C = 3.0         # temperature change worth mentioning as a driver
MINOR_PP = 0.5             # drivers below this estimated impact are flagged 'minor'
SHARED_NOTE_MIN_PP = 1.0   # mention an event present in both years only if it is this big


def _r(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), nd)


def _last_week(ads: ADS, iso_year: int) -> int:
    """Last actualised ISO week of a year (52 for complete years)."""
    a = ads.df[(ads.df.iso_year == iso_year) & ads.df.actual_sales.notna()]
    return int(a.iso_week.max()) if len(a) else 0


def card_years(ads: ADS) -> list[int]:
    """Years that have actuals AND a prior year with actuals -> the KPI cards."""
    ys = [y for y in ads.years if _last_week(ads, y) and _last_week(ads, y - 1)]
    return ys[-3:]


# ─────────────────────────────── KPI cards ───────────────────────────────
def kpi_card(ads: ADS, iso_year: int, category: str = "All", last_week: int | None = None) -> dict:
    """Year-over-year card for ISO weeks 1..last_week of `iso_year` vs the same weeks LY.

    (1 + sales) = (1 + volume) x (1 + inflation) x (1 + mix effect)
      inflation  = LY-sales-weighted average of category ASP change (like-for-like price)
      mix effect = what's left of the aggregate price change once like-for-like price is
                   removed, i.e. the shift of sales between cheaper and dearer categories.
    """
    cat = ads.check_category(category)
    lw = last_week or _last_week(ads, iso_year)
    d = ads.df[(ads.df.iso_week <= lw) & ads.df.iso_year.isin([iso_year, iso_year - 1])]
    g = d.groupby(["iso_year", "category"])[["actual_sales", "actual_volume", "gross_profit"]].sum()
    T, L = g.xs(iso_year), g.xs(iso_year - 1)
    cats = ads.categories if cat == "All" else [cat]
    t, l = T.loc[cats], L.loc[cats]

    sales = t.actual_sales.sum() / l.actual_sales.sum() - 1
    volume = t.actual_volume.sum() / l.actual_volume.sum() - 1
    asp_change = (t.actual_sales / t.actual_volume) / (l.actual_sales / l.actual_volume) - 1
    inflation = (asp_change * l.actual_sales / l.actual_sales.sum()).sum()
    price_effect = (1 + sales) / (1 + volume) - 1
    mix_effect = (1 + price_effect) / (1 + inflation) - 1

    share_ty = T.actual_sales / T.actual_sales.sum() * 100
    share_ly = L.actual_sales / L.actual_sales.sum() * 100
    shift = (share_ty - share_ly)
    margin_ty = t.gross_profit.sum() / t.actual_sales.sum() * 100
    margin_ly = l.gross_profit.sum() / l.actual_sales.sum() * 100

    if cat == "All":
        top3 = shift.abs().sort_values(ascending=False).index[:3]
        mix = {
            "top_category": share_ty.idxmax(), "top_share_pct": _r(share_ty.max(), 1),
            "biggest_shift_category": top3[0], "biggest_shift_pp": _r(shift[top3[0]]),
            "shifts": [{"category": c, "share_ty_pct": _r(share_ty[c]), "share_ly_pct": _r(share_ly[c]),
                        "shift_pp": _r(shift[c])} for c in top3],
        }
    else:
        mix = {
            "category": cat, "share_ty_pct": _r(share_ty[cat]), "share_ly_pct": _r(share_ly[cat]),
            "shift_pp": _r(shift[cat]),
            "rank": int(share_ty.rank(ascending=False)[cat]), "of": int(len(share_ty)),
        }
    return {
        "period": f"{iso_year - 1} vs {iso_year}",
        "iso_year": iso_year,
        "weeks": [1, lw],
        "window": f"W1-W{lw}",
        "complete_year": lw == 52,
        "category": cat,
        "sales_ty": _r(t.actual_sales.sum(), 0), "sales_ly": _r(l.actual_sales.sum(), 0),
        "volume_ty": _r(t.actual_volume.sum(), 0), "volume_ly": _r(l.actual_volume.sum(), 0),
        "sales_yoy_pct": _r(sales * 100), "volume_yoy_pct": _r(volume * 100),
        "inflation_pct": _r(inflation * 100), "mix_effect_pct": _r(mix_effect * 100),
        "price_effect_pct": _r(price_effect * 100),
        "decomposition_check": _r(((1 + volume) * (1 + inflation) * (1 + mix_effect) - (1 + sales)) * 100, 6),
        "gross_margin_ty_pct": _r(margin_ty), "gross_margin_ly_pct": _r(margin_ly),
        "mix": mix,
        "_raw": {"sales": sales, "volume": volume, "inflation": inflation, "mix_effect": mix_effect},
    }


def kpi_cards(ads: ADS, category: str = "All", window: str = "full") -> list[dict]:
    """Three cards. window='full': complete years use W1-52, the current year its actualised
    weeks. window='ytd': every card uses the current year's actualised weeks (like-for-like)."""
    if window not in {"full", "ytd"}:
        raise ValueError("window must be 'full' or 'ytd'")
    years = card_years(ads)
    ytd = _last_week(ads, years[-1])
    cards = [kpi_card(ads, y, category, last_week=ytd if window == "ytd" else None) for y in years]
    for c in cards:
        c.pop("_raw")
    return cards


# ─────────────────────────────── weekly series ───────────────────────────────
METRICS = {"sales": ("actual_sales", "forecast_sales"), "volume": ("actual_volume", "forecast_volume")}


def weekly_series(ads: ADS, category: str = "All", metric: str = "sales") -> dict:
    if metric not in METRICS:
        raise ValueError("metric must be 'sales' or 'volume'")
    act, fc = METRICS[metric]
    w = weekly_frame(ads, category)
    weeks = list(range(1, 53))
    years, forecast, events, weather = {}, {}, [], []
    for y in ads.years:
        wy = w.loc[y].reindex(weeks)
        years[str(y)] = [None if pd.isna(v) else round(float(v)) for v in wy[act]]
        fwd = wy[act].isna() & wy[fc].notna()
        if fwd.any():
            forecast[str(y)] = [round(float(v)) if f else None for v, f in zip(wy[fc], fwd)]
        for wk, r in wy.iterrows():
            if r.events:
                events.append({"iso_year": y, "iso_week": int(wk), "names": r.events})
            if r.weather is not None:
                weather.append({"iso_year": y, "iso_week": int(wk), "name": r.weather})
    return {"category": ads.check_category(category), "metric": metric,
            "unit": "EUR" if metric == "sales" else "units", "weeks": weeks,
            "actual": years, "forecast": forecast, "events": events, "weather": weather}


# ─────────────────────────────── drivers ───────────────────────────────
def _event_where(ads: ADS, name: str, iso_year: int) -> str | None:
    wk = ads.event_weeks(name).get(iso_year)
    return ", ".join(f"W{w}" for w in wk) if wk else None


def _driver(driver_type, label, side, impact=None, **evidence):
    d = {"type": driver_type, "label": label, "side": side,
         "impact_pp": _r(impact, 1),
         "direction": None if impact is None else ("+" if impact > 0 else "-" if impact < 0 else "0")}
    d["minor"] = impact is not None and abs(impact) < MINOR_PP
    if evidence:
        d["evidence"] = {k: v for k, v in evidence.items() if v is not None}
    return d


def week_drivers(ads: ADS, category: str, iso_year: int, iso_week: int) -> dict:
    """Rules-based explanation of one week's YoY: events, weather, shocks, campaigns, promo,
    temperature, ranked by estimated impact (pp of YoY). No AI."""
    cat = ads.check_category(category)
    w = weekly_frame(ads, cat)
    model = fit_effects(ads, cat)
    ty, ly = (iso_year, iso_week), (iso_year - 1, iso_week)
    rt, rl = w.loc[ty], w.loc[ly]
    yoy = (rt.actual_sales / rl.actual_sales - 1) * 100
    vyoy = (rt.actual_volume / rl.actual_volume - 1) * 100
    typical = typical_yoy(ads, cat, iso_year)
    drivers = []

    # 1. calendar events (incl. shifts between years)
    ev_t, ev_l = set(rt.events), set(rl.events)
    for e in sorted(ev_t | ev_l):
        eff = model.effect(f"event:{e}")
        shared = [s.split(":", 1)[1] for s in model.shared_with.get(f"event:{e}", [])]
        note = f"always coincides with {', '.join(shared)} in history; effect split between them" if shared else None
        if e in ev_t and e in ev_l:
            if eff is not None and abs(eff) >= SHARED_NOTE_MIN_PP:
                drivers.append(_driver("event", f"{e} in this week both years (neutral)", "both", 0.0,
                                       typical_uplift_pp=_r(eff, 1)))
        elif e in ev_t:
            last = _event_where(ads, e, iso_year - 1)
            lab = f"{e} this year, not last year" + (f" (last year: {last})" if last else "")
            drivers.append(_driver("event", lab, "TY", eff, typical_uplift_pp=_r(eff, 1), note=note,
                                   calendar_shift=bool(last)))
        else:
            now = _event_where(ads, e, iso_year)
            lab = f"{e} last year, not this year" + (f" (this year: {now})" if now else "")
            drivers.append(_driver("event", lab, "LY", -eff if eff is not None else None,
                                   typical_uplift_pp=_r(eff, 1), note=note, calendar_shift=bool(now)))

    # 2. named weather
    if rt.weather != rl.weather:
        if rt.weather is not None:
            eff = model.effect(f"weather:{rt.weather}")
            drivers.append(_driver("weather", f"{rt.weather} this week", "TY", eff, typical_effect_pp=_r(eff, 1)))
        if rl.weather is not None:
            eff = model.effect(f"weather:{rl.weather}")
            drivers.append(_driver("weather", f"{rl.weather} in the same week last year", "LY",
                                   -eff if eff is not None else None, typical_effect_pp=_r(eff, 1)))

    # 3. shocks (availability / competitor price)
    for side, (y, wk) in (("TY", ty), ("LY", ly)):
        for s in shocks_in_week(ads, cat, y, wk).itertuples():
            cm = fit_effects(ads, s.category)
            eff = cm.effect(f"shock:{s.occurrence}")
            if eff is not None and cat == "All":
                eff = eff * s.mix_pct_sales / 100          # category effect diluted by its share
            impact = eff if side == "TY" else (-eff if eff is not None else None)
            lab = s.label + (" this week" if side == "TY" else " in the same week last year")
            drivers.append(_driver("shock", lab, side, impact, category=s.category, kind=s.kind,
                                   value=_r(s.value, 1)))

    # 4. campaigns (context, no impact estimate: multi-week, so no clean local baseline)
    c_t, c_l = set(rt.campaigns), set(rl.campaigns)
    for c in sorted(c_t - c_l):
        drivers.append(_driver("campaign", f"{c} running this year, not last year", "TY"))
    for c in sorted(c_l - c_t):
        drivers.append(_driver("campaign", f"{c} ran last year, not this year", "LY"))

    # 5. promo & temperature (context)
    dp = rt.promo_share_pct - rl.promo_share_pct
    if abs(dp) >= PROMO_DELTA_PP:
        drivers.append(_driver("promo", f"Promo share {'up' if dp > 0 else 'down'} {abs(dp):.1f} pp vs last year",
                               "both", None, promo_share_ty_pct=_r(rt.promo_share_pct, 1),
                               promo_share_ly_pct=_r(rl.promo_share_pct, 1), delta_pp=_r(dp, 1)))
    dt = rt.avg_temp_c - rl.avg_temp_c
    if abs(dt) >= TEMP_DELTA_C:
        drivers.append(_driver("temperature", f"{abs(dt):.1f} C {'warmer' if dt > 0 else 'colder'} than last year",
                               "both", None, temp_ty_c=_r(rt.avg_temp_c, 1), temp_ly_c=_r(rl.avg_temp_c, 1),
                               delta_c=_r(dt, 1)))

    drivers.sort(key=lambda d: (d["impact_pp"] is None, -abs(d["impact_pp"] or 0)))
    explained = sum(d["impact_pp"] or 0 for d in drivers)
    return {
        "year_week": int(rt.year_week), "iso_year": iso_year, "iso_week": iso_week,
        "sales": _r(rt.actual_sales, 0), "sales_ly": _r(rl.actual_sales, 0),
        "sales_yoy_pct": _r(yoy, 1), "volume_yoy_pct": _r(vyoy, 1),
        "typical_week_yoy_pct": _r(typical, 1),
        "explained_pp": _r(explained, 1),
        "unexplained_pp": _r(yoy - (typical or 0) - explained, 1),
        "drivers": drivers,
    }


def ranked_weeks(ads: ADS, iso_year: int, category: str = "All", n: int = 3) -> dict:
    cat = ads.check_category(category)
    w = weekly_frame(ads, cat)
    if iso_year not in card_years(ads):
        raise KeyError(f"Year {iso_year} has no prior-year actuals; choose one of {card_years(ads)}")
    y = w.loc[iso_year]
    yoy = (y.actual_sales / y.actual_sales_ly - 1).dropna() * 100
    best = yoy.sort_values(ascending=False).index[:n]
    worst = yoy.sort_values().index[:n]
    return {
        "category": cat, "iso_year": iso_year, "weeks_ranked": int(len(yoy)),
        "typical_week_yoy_pct": _r(typical_yoy(ads, cat, iso_year), 1),
        "best": [week_drivers(ads, cat, iso_year, int(k)) for k in best],
        "worst": [week_drivers(ads, cat, iso_year, int(k)) for k in worst],
        "method": ("YoY = same ISO week last year. Impact (pp) = estimated effect of the event/weather/"
                   "shock from local-baseline regression across all years; context drivers carry no estimate."),
    }


# ─────────────────────────────── evidence pack ───────────────────────────────
def _compact_week(wd: dict, k: int = 3) -> dict:
    top = [d for d in wd["drivers"] if not d["minor"]][:k]
    return {"year_week": wd["year_week"], "sales_yoy_pct": wd["sales_yoy_pct"],
            "typical_week_yoy_pct": wd["typical_week_yoy_pct"],
            "drivers": [{"driver": d["label"], "impact_pp": d["impact_pp"]} for d in top]
            or [{"driver": "no event, weather or shock difference found", "impact_pp": None}]}


def evidence_pack(ads: ADS, category: str = "All", iso_year: int | None = None) -> dict:
    """Everything the AI summariser may talk about, pre-computed and rounded as displayed."""
    cat = ads.check_category(category)
    years = card_years(ads)
    y = iso_year or years[-1]
    lw = _last_week(ads, y)
    cards = kpi_cards(ads, cat, "full")
    focus = next(c for c in cards if c["iso_year"] == y)
    weeks = ranked_weeks(ads, y, cat)
    w = weekly_frame(ads, cat)

    def agg(yr, lo, hi):
        s = w.loc[yr].loc[lo:hi]
        return s.actual_sales.sum(), s.actual_volume.sum(), s.actual_sales_ly.sum(), s.actual_volume_ly.sum()

    s6, v6, s6l, v6l = agg(y, lw - 5, lw)
    p6, _, p6l, _ = agg(y, lw - 11, lw - 6)
    yw = w.loc[y].loc[1:lw]
    lyw = w.loc[y - 1].loc[1:lw]

    def wavg(frame, col):
        return float((frame[col] * frame.actual_sales).sum() / frame.actual_sales.sum())

    pack = {
        "scope": {"category": cat,
                  "department": ads.departments.get(cat, "All departments"),
                  "focus_year": y, "focus_window": f"W1-W{lw}",
                  "data_through": int(w.loc[(y, lw), "year_week"]), "currency": "EUR"},
        "kpi_cards": [{
            "period": c["period"], "window": c["window"],
            "sales_eur_m": _r(c["sales_ty"] / 1e6, 1), "sales_yoy_pct": _r(c["sales_yoy_pct"], 1),
            "volume_yoy_pct": _r(c["volume_yoy_pct"], 1), "inflation_pct": _r(c["inflation_pct"], 1),
            "mix_effect_pct": _r(c["mix_effect_pct"], 1)} for c in cards],
        "best_weeks": [_compact_week(x) for x in weeks["best"]],
        "worst_weeks": [_compact_week(x) for x in weeks["worst"]],
        "typical_week_yoy_pct": weeks["typical_week_yoy_pct"],
        "mix": focus["mix"],
        "margin_and_promo": {
            "gross_margin_pct": _r(focus["gross_margin_ty_pct"], 1),
            "gross_margin_ly_pct": _r(focus["gross_margin_ly_pct"], 1),
            "gross_margin_change_pp": _r(focus["gross_margin_ty_pct"] - focus["gross_margin_ly_pct"], 1),
            "promo_share_pct": _r(wavg(yw, "promo_share_pct"), 1),
            "promo_share_ly_pct": _r(wavg(lyw, "promo_share_pct"), 1),
            "promo_share_change_pp": _r(wavg(yw, "promo_share_pct") - wavg(lyw, "promo_share_pct"), 1),
        },
        "momentum_6w": {
            "weeks": f"{int(w.loc[(y, lw - 5), 'year_week'])}-{int(w.loc[(y, lw), 'year_week'])}",
            "sales_yoy_pct": _r((s6 / s6l - 1) * 100, 1),
            "volume_yoy_pct": _r((v6 / v6l - 1) * 100, 1),
            "prior_6w_sales_yoy_pct": _r((p6 / p6l - 1) * 100, 1),
            "change_pp": _r(((s6 / s6l) - (p6 / p6l)) * 100, 1),
        },
    }
    return pack


# ─────────────────────────────── AI summary ───────────────────────────────
SUMMARY_SYSTEM = """You are a retail performance analyst writing for a commercial director.
You are given an EVIDENCE PACK (JSON) for one category of a fictional grocer, FreshMart.
Write exactly 5 or 6 bullet points, each starting with "- ", each one or two sentences.

Rules:
- Use ONLY facts and numbers that appear in the evidence pack. Copy numbers exactly as given
  (you may drop decimals, e.g. 3.4 -> 3). Never calculate, add, subtract or estimate new numbers.
- Explain WHY using the listed drivers (events, weather, shocks, calendar shifts). If a week has
  no driver, say the cause is not visible in the data. Never invent causes.
- Cover: headline YoY (sales, volume, inflation), best and worst weeks and why, mix,
  margin/promo, and the latest 6-week momentum.
- Plain English, no headings, no preamble, no closing remarks. Use %, pp and EUR."""


def template_summary(pack: dict) -> list[str]:
    """Deterministic fallback used when no LLM is configured. Same evidence, fixed wording."""
    k = next(c for c in pack["kpi_cards"] if c["period"].endswith(str(pack["scope"]["focus_year"])))
    b, wst = pack["best_weeks"][0], pack["worst_weeks"][0]

    def why(wk):
        d = [x for x in wk["drivers"] if x["impact_pp"] is not None]
        return (f"{d[0]['driver']} ({d[0]['impact_pp']:+} pp)" if d else "no clear driver in the data")

    mp, mo = pack["margin_and_promo"], pack["momentum_6w"]
    mix = pack["mix"]
    mix_line = (f"Mix: {mix['top_category']} is the largest category at {mix['top_share_pct']}% of sales; "
                f"the biggest shift is {mix['biggest_shift_category']} at {mix['biggest_shift_pp']:+} pp."
                if "top_category" in mix else
                f"Mix: {mix['category']} is {mix['share_ty_pct']}% of sales ({mix['shift_pp']:+} pp vs last year), "
                f"rank {mix['rank']} of {mix['of']}.")
    mix_part = f" and a mix effect of {k['mix_effect_pct']:+}%" if "top_category" in mix else ""
    return [
        f"{k['period']} ({k['window']}): sales {k['sales_yoy_pct']:+}% on volume {k['volume_yoy_pct']:+}%, "
        f"with inflation of {k['inflation_pct']:+}%{mix_part}.",
        f"Best week {b['year_week']} at {b['sales_yoy_pct']:+}% YoY, mainly {why(b)}.",
        f"Worst week {wst['year_week']} at {wst['sales_yoy_pct']:+}% YoY, mainly {why(wst)}.",
        mix_line,
        f"Gross margin {mp['gross_margin_pct']}% vs {mp['gross_margin_ly_pct']}% last year; promo share "
        f"{mp['promo_share_pct']}% vs {mp['promo_share_ly_pct']}%.",
        f"Last 6 weeks ({mo['weeks']}): sales {mo['sales_yoy_pct']:+}% YoY vs {mo['prior_6w_sales_yoy_pct']:+}% "
        f"in the 6 weeks before ({mo['change_pp']:+} pp).",
    ]


def summarise(ads: ADS, category: str = "All", iso_year: int | None = None, settings=None,
              refresh: bool = False) -> dict:
    """Evidence pack -> one LLM call -> 5-6 bullets, number-validated (template if no LLM)."""
    from .config import get_settings
    from .llm import narrate, parse_bullets

    s = settings or get_settings()
    cat = ads.check_category(category)
    key = ("summary", cat, iso_year, s.llm_provider, s.model)
    if not refresh and key in ads.cache:
        return ads.cache[key]
    pack = evidence_pack(ads, cat, iso_year)
    n = narrate(SUMMARY_SYSTEM, pack,
                task=f"Write the performance summary for {cat} ({pack['scope']['focus_year']}).",
                fallback=lambda p: "\n".join(f"- {b}" for b in template_summary(p)), settings=s)
    out = {"category": cat, "iso_year": pack["scope"]["focus_year"], "bullets": parse_bullets(n.text),
           "source": n.source, "provider": n.provider, "model": n.model, "attempts": n.attempts,
           "verified": n.verified, "unverified_numbers": n.unverified, "error": n.error, "evidence": pack}
    if n.source == "llm" and n.verified:
        ads.cache[key] = out
    return out
