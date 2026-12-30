#!/usr/bin/env python3
"""
generate_dummy_ads.py  (v2)
---------------------------
Builds a FICTIONAL analytic dataset (ADS) for a portfolio demo of a retail
commercial-analytics platform: Overview (YoY KPIs), Forecast Assurance
(why does the SARIMAX model forecast what it forecasts?), Market Intel and an
analyst chatbot.  Every number is simulated; the retailer ("FreshMart"),
categories and events are invented.  Nothing here comes from any real company.

GRAIN   one row per  category x ISO week   (12 categories x 208 weeks = 2,496 rows)
WEEKS   202301 .. 202652  (ISO weeks, capped at 52 per year; ISO 2026 really has
        53 weeks - W53 is left out on purpose so every year lines up week-by-week)

DATA ZONES (column `period_type`)
  history   202301-202452   actuals only            (gives 2023/2024 for YoY)
  backtest  202501-202632   actuals AND model forecast  (forecast vs actual)
  forward   202633-202652   model forecast only, NO actuals (to be explained)

FORECAST QUALITY (backtest zone, sales)
  mean absolute % error = 1.80 %,  typical row 1-3 %,  never above 5 %
  (a few rows near 4-5 %), errors show some sign persistence, and three
  "story" categories drift in the last six weeks.

Usage
  python generate_dummy_ads.py                      # forecasting_ads.xlsx
  python generate_dummy_ads.py --out x.xlsx --seed 7 --csv
"""
import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter

# ───────────────────────── constants ─────────────────────────
YEARS = [2023, 2024, 2025, 2026]
LAST_ACTUAL = 202632
FIRST_FCT = 202501
TARGET_MAPE = 1.80          # % - mean absolute error of sales forecast
ERR_CAP = 4.95              # % - hard cap, nothing above 5 %
INFL = {2023: .060, 2024: .034, 2025: .026, 2026: .031}   # list-price inflation / yr
STORY_WEEKS = [202627, 202628, 202629, 202630, 202631, 202632]
STORY_CATS = {"Beverages": -1, "Ready Meals": -1, "Household Cleaning": +1}  # -1 under, +1 over
EVENT_SHIFT_CATS = ["Snacks & Confectionery", "Bakery"]    # forward forecast mis-places Harvest Festival

# name: dept, weekly sales 2023 (EUR), ASP0, vol growth/yr, inflation factor, season amp,
#       peak day-of-year, event sensitivity, temp sensitivity (per +10C), margin %,
#       error difficulty, price elasticity, base promo share %, promo depth %, penetration %
CATS = {
 "Fruit & Veg":            ("Fresh",     2_200_000, 2.10, .015, 1.10, .06, 200, .6,  .04, 31, 1.15, .25, 18, 22, 82),
 "Dairy & Eggs":           ("Fresh",     2_600_000, 1.85, .005, 1.00, .02,  10, .5,  .00, 27, .80,  .30, 20, 18, 90),
 "Meat & Poultry":         ("Fresh",     2_800_000, 5.40,-.005, 1.15, .05, 190, .9,  .06, 24, .90,  .35, 22, 20, 70),
 "Bakery":                 ("Fresh",     1_100_000, 2.30, .010, 1.05, .03, 355, 1.0, .00, 38, 1.10, .30, 16, 20, 72),
 "Snacks & Confectionery": ("Ambient",   1_900_000, 2.60, .020, 1.00, .05, 350, 1.2, .02, 34, 1.05, .45, 28, 24, 66),
 "Beverages":              ("Ambient",   2_100_000, 1.70, .018, .95,  .12, 200, 1.1, .10, 29, 1.00, .40, 30, 22, 78),
 "Cereals & Breakfast":    ("Ambient",     800_000, 3.10,-.010, 1.00, .05,  20, .5, -.03, 33, .85,  .35, 24, 20, 45),
 "Frozen Foods":           ("Frozen",    1_500_000, 3.30, .025, 1.05, .04,  15, .9,  .05, 30, 1.00, .35, 26, 22, 52),
 "Ready Meals":            ("Chilled",   1_300_000, 4.10, .035, 1.00, .06,  20, 1.0,-.04, 28, 1.10, .40, 24, 21, 40),
 "Household Cleaning":     ("Household", 1_000_000, 3.60,-.015, .90,  .04,  90, .35, .00, 36, .85,  .45, 27, 24, 55),
 "Health & Beauty":        ("Household", 1_200_000, 4.80, .022, .85,  .05,  15, .8,  .00, 42, 1.00, .50, 25, 25, 47),
 "Pet Care":               ("Household",   700_000, 4.20, .030, .95,  .02, 200, .4,  .00, 35, .95,  .30, 18, 18, 28),
}
CAT_KEYS = ["dept", "sales0", "asp0", "vg", "infl_f", "amp", "peak", "ev_sens",
            "temp_sens", "margin", "diff", "elast", "promo0", "depth0", "pen0"]
CAT = {k: dict(zip(CAT_KEYS, v)) for k, v in CATS.items()}
LOYALTY_OFFSET = {"Pet Care": 8, "Health & Beauty": 5, "Fruit & Veg": -4}

# ───────────────────────── calendar & events ─────────────────────────
def iso_key(d, off=0):
    iso = (d + timedelta(weeks=off)).isocalendar()
    return iso[0], iso[1]


def nth_weekday(y, m, wd, n):
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def build_events():
    """name, uplift, affinity dict (default key), {(iso_year, iso_week)} - one row per event"""
    ev = []

    def add(name, up, aff, keys):
        ev.append(dict(name=name, up=up, aff=aff, keys=set(keys)))

    for y in range(2022, 2028):
        e = easter(y)
        first_sat_nov = nth_weekday(y, 11, 5, 1)
        add("New Year", 1.05, dict(default=.6, **{"Health & Beauty": 1.5, "Beverages": 1.3, "Snacks & Confectionery": 1.2}),
            [iso_key(date(y, 1, 4))])
        add("Valentine's Day", 1.06, dict(default=.3, **{"Snacks & Confectionery": 1.8, "Health & Beauty": 1.4}),
            [iso_key(date(y, 2, 14))])
        add("Mother's Day", 1.07, dict(default=.4, **{"Snacks & Confectionery": 1.5, "Bakery": 1.4, "Health & Beauty": 1.5}),
            [iso_key(e - timedelta(days=21))])
        add("Pre-Easter", 1.04, dict(default=.8), [iso_key(e, -1)])
        add("Easter", 1.10, dict(default=.8, **{"Bakery": 1.4, "Snacks & Confectionery": 1.5, "Meat & Poultry": 1.2, "Household Cleaning": .3}),
            [iso_key(e)])
        add("Summer Bank Holiday", 1.04, dict(default=.6, **{"Beverages": 1.6, "Meat & Poultry": 1.5}),
            [iso_key(nth_weekday(y, 8, 0, 1))])
        add("Back to School", 1.03, dict(default=.4, **{"Cereals & Breakfast": 1.6, "Snacks & Confectionery": 1.3, "Bakery": 1.2}),
            [iso_key(date(y, 9, 1)), iso_key(date(y, 9, 1), 1)])
        add("Halloween", 1.05, dict(default=.2, **{"Snacks & Confectionery": 2.0, "Fruit & Veg": 1.5, "Beverages": .8}),
            [iso_key(date(y, 10, 31))])
        add("Harvest Festival Weekend", 1.06, dict(default=.5, **{"Bakery": 1.6, "Fruit & Veg": 1.5, "Snacks & Confectionery": 1.2, "Dairy & Eggs": 1.0}),
            [iso_key(first_sat_nov)])
        add("Black Friday", 1.07, dict(default=.5, **{"Health & Beauty": 1.6, "Household Cleaning": 1.2}),
            [iso_key(nth_weekday(y, 11, 4, 4))])
        xmas = date(y, 12, 25)
        add("Christmas Run-up", 1.05, dict(default=.7, **{"Snacks & Confectionery": 1.3, "Beverages": 1.3}), [iso_key(xmas, -2)])
        add("Pre-Christmas", 1.10, dict(default=.9, **{"Snacks & Confectionery": 1.4, "Beverages": 1.4, "Ready Meals": 1.2, "Bakery": 1.2, "Meat & Poultry": 1.2}),
            [iso_key(xmas, -1)])
        add("Christmas", 1.14, dict(default=.7, **{"Meat & Poultry": 1.5, "Snacks & Confectionery": 1.5, "Beverages": 1.6, "Bakery": 1.2, "Dairy & Eggs": 1.1, "Fruit & Veg": 1.1}),
            [iso_key(xmas)])
    return ev


EVENTS = build_events()

# (name, iso_year, [iso_weeks], categories (None=all), promo bump pp, volume lift)
CAMPAIGNS = []
for _y in YEARS:
    CAMPAIGNS += [
        ("Winter Warmers", _y, range(2, 7), ["Ready Meals", "Cereals & Breakfast", "Dairy & Eggs", "Frozen Foods"], 6, 1.02),
        ("Summer BBQ", _y, range(24, 32), ["Meat & Poultry", "Beverages", "Fruit & Veg", "Bakery"], 5, 1.025),
        ("Back to Routine", _y, range(35, 39), ["Cereals & Breakfast", "Snacks & Confectionery", "Dairy & Eggs", "Bakery"], 5, 1.02),
    ]
CAMPAIGNS += [
    ("Loyalty Launch", 2025, range(20, 27), None, 3, 1.01),
    ("Loyalty Double Points", 2026, range(36, 39), None, 3, 1.012),
]

# (iso_year, iso_week): (name, temp offset C, rain multiplier, global volume multiplier)
WEATHER = {
    (2023, 50): ("Cold Snap", -6.0, .7, .985),
    (2024, 5):  ("Storm Delta", -1.0, 3.0, .965),
    (2024, 29): ("Heatwave", 6.0, .3, 1.010),
    (2025, 27): ("Heatwave", 6.5, .2, 1.012),
    (2025, 43): ("Storm Alpha", -1.0, 3.5, .955),
    (2026, 6):  ("Snow Event", -7.0, 1.5, .950),
    (2026, 29): ("Heatwave", 6.0, .3, 1.010),
}

# category shocks that make some weeks explainable: (cat, year, weeks, availability, comp price idx, vol mult, label)
SHOCKS = [
    ("Dairy & Eggs", 2025, [14, 15], 87.5, None, .93, "Supplier disruption - dairy availability fell"),
    ("Frozen Foods", 2026, [3], 89.0, None, .93, "Depot outage - frozen availability fell"),
    ("Meat & Poultry", 2025, [41, 42], None, 94.0, .95, "Competitor price cut on meat (price index 94)"),
    ("Fruit & Veg", 2026, [19], 90.5, None, .95, "Late frost - produce availability fell"),
    ("Household Cleaning", 2024, [47], None, 93.0, .95, "Competitor deep-discount event (price index 93)"),
    ("Snacks & Confectionery", 2025, [9], None, 95.0, .965, "Competitor confectionery promotion (price index 95)"),
    ("Bakery", 2026, [12], 91.0, None, .955, "Packaging shortage - bakery availability fell"),
    ("Health & Beauty", 2024, [20], 92.0, None, .96, "Supplier delay - beauty availability fell"),
]


def build_calendar():
    rows = []
    for y in YEARS:
        for w in range(1, 53):
            ws = date.fromisocalendar(y, w, 1)
            rows.append(dict(year_week=y * 100 + w, iso_year=y, iso_week=w, week_start=ws,
                             week_ending=ws + timedelta(days=6)))
    cal = pd.DataFrame(rows)
    cal["t"] = np.arange(len(cal))
    cal["doy"] = [(d + timedelta(days=3)).timetuple().tm_yday for d in cal.week_start]
    return cal


def events_for(cat, key):
    """returns (names list, product multiplier) for a category in an ISO week key"""
    names, mult = [], 1.0
    for e in EVENTS:
        if key in e["keys"]:
            names.append(e["name"])
            a = e["aff"].get(cat, e["aff"]["default"])
            mult *= 1 + (e["up"] - 1) * CAT[cat]["ev_sens"] * a
    return names, mult


def school_weeks():
    s = set()
    for y in YEARS:
        s |= {(y, w) for w in [1, 8, 27, 28, 29, 30, 31, 32, 33, 34, 44, 52]}
        s |= {iso_key(easter(y), -1), iso_key(easter(y))}
    return s


# ───────────────────────── forecast-error calibration ─────────────────────────
def make_errors(rng, bt_keys, flag):
    """signed % error (forecast - actual)/actual*100 for every (category, year_week) in the backtest.
    Mixture of magnitude bins -> sign persistence -> per-category difficulty -> story rows
    -> bisection scaling so mean |error| over ALL rows is exactly TARGET_MAPE."""
    cats = list(CATS)
    bins = [(.1, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    probs = [.30, .36, .26, .075, .005]
    story_idx = {}
    raw, sign, rows = [], [], []
    for c in cats:
        z = rng.normal()
        for yw in bt_keys:
            z = .55 * z + np.sqrt(1 - .55 ** 2) * rng.normal()
            b = bins[rng.choice(len(bins), p=probs)]
            m = rng.uniform(*b) * CAT[c]["diff"] * (1.25 if flag[(c, yw)] else 1.0)
            sgn = -1 if z < .1257 else 1                      # ~55 % under-forecast
            rows.append((c, yw))
            raw.append(m)
            sign.append(sgn)
    raw, sign = np.array(raw), np.array(sign)
    is_story = np.array([(c in STORY_CATS and yw in STORY_WEEKS) for c, yw in rows])
    # story rows: fixed sign, rising 2.0 -> 3.3 %
    for i, (c, yw) in enumerate(rows):
        if is_story[i]:
            k = STORY_WEEKS.index(yw)
            raw[i] = 2.0 + 1.3 * k / 5 + rng.uniform(-.12, .12)
            sign[i] = STORY_CATS[c] * -1 * -1 if False else (-1 if STORY_CATS[c] < 0 else +1)
    # a handful of rare "near 5 %" misses, fixed outside the scaling
    cand = np.where(~is_story & (raw > 2.0))[0]
    rare = rng.choice(cand, 5, replace=False)
    raw[rare] = rng.uniform(4.4, ERR_CAP, 5)
    fixed = is_story.copy(); fixed[rare] = True
    BODY_CAP = 3.95
    need = TARGET_MAPE * len(rows) - raw[fixed].sum()
    ns = np.minimum(raw[~fixed], 4.5)
    lo, hi = .05, 5.0
    for _ in range(80):
        s = (lo + hi) / 2
        tot = np.clip(ns * s, .25, BODY_CAP).sum()
        lo, hi = (s, hi) if tot < need else (lo, s)
    mag = raw.copy()
    mag[~fixed] = np.clip(ns * s, .25, BODY_CAP)
    mag = np.round(mag, 3)
    drift = TARGET_MAPE * len(rows) - mag.sum()
    free = np.where(~fixed & (mag < BODY_CAP - .1) & (mag > .4))[0]
    mag[free] += drift / len(free)
    mag = np.round(mag, 3)
    return {rows[i]: float(sign[i] * mag[i]) for i in range(len(rows))}


# ───────────────────────── main generator ─────────────────────────
def generate(seed=42):
    rng = np.random.default_rng(seed)
    cal = build_calendar()
    keys = list(zip(cal.iso_year, cal.iso_week))
    yws = list(cal.year_week)
    n = len(cal)
    nA = int((cal.year_week <= LAST_ACTUAL).sum())          # number of actual weeks (188)

    # --- shared weekly series (weather, macro) ---
    t_norm = 10.5 + 7.5 * np.sin(2 * np.pi * (cal.doy.values - 110) / 365)
    rain_norm = 20 - 4 * np.cos(2 * np.pi * (cal.doy.values - 15) / 365)
    temp, rain, wname, wglob = t_norm.copy(), rain_norm.copy(), [None] * n, np.ones(n)
    for i in range(n):
        if i < nA:
            temp[i] = t_norm[i] + rng.normal(0, 1.6)
            rain[i] = rng.gamma(2.0, rain_norm[i] / 2)
            if keys[i] in WEATHER:
                nm, dt, rm, g = WEATHER[keys[i]]
                temp[i] += dt; rain[i] *= rm; wname[i] = nm; wglob[i] = g
    anchor_t = [0, 52, 104, 156, 187]
    cpi = np.interp(cal.t, anchor_t, [9.5, 4.5, 3.0, 3.3, 3.6])
    conf = np.interp(cal.t, anchor_t, [-38, -27, -21, -18, -15.0])
    ar = 0.0
    for i in range(nA):
        ar = .8 * ar + rng.normal(0, 1.0)
        conf[i] += ar
        cpi[i] += rng.normal(0, .08)
    school = school_weeks()

    # --- event flag per (cat, week) for error calibration ---
    ev_names = {(c, yw): events_for(c, k)[0] for c in CATS for yw, k in zip(yws, keys)}
    flag = {(c, yw): bool(ev_names[(c, yw)]) or (wname[i] is not None)
            for c in CATS for i, yw in enumerate(yws)}
    bt_keys = [yw for yw in yws if FIRST_FCT <= yw <= LAST_ACTUAL]
    err = make_errors(rng, bt_keys, {k: flag[k] for k in flag})

    # --- planted forward anomalies (no event, not event-shift cats) ---
    fwd_quiet = [yw for yw in yws if 202636 <= yw <= 202650]
    pool = [c for c in CATS if c not in EVENT_SHIFT_CATS]
    anomalies = {}
    for c, f in zip(rng.choice(pool, 6, replace=False), [1.07, .92, 1.07, .92, 1.07, .92]):
        cand = [yw for yw in fwd_quiet if not ev_names[(c, yw)] and (c, yw) not in anomalies
                and yw not in {a[1] for a in anomalies}]
        anomalies[(c, int(rng.choice(cand)))] = f

    festival_mult = {c: 1 + .06 * CAT[c]["ev_sens"] * [e for e in EVENTS if e["name"] == "Harvest Festival Weekend"][0]["aff"].get(c, .5)
                     for c in CATS}

    out = []
    for c, p in CAT.items():
        v0 = p["sales0"] / (p["asp0"] * (1 - p["promo0"] / 100 * p["depth0"] / 100))
        # cumulative list-price index (weekly compounding of the yearly rate)
        idx, level = 1.0, []
        for i in range(n):
            idx *= (1 + INFL[keys[i][0]] * p["infl_f"]) ** (1 / 52)
            level.append(idx)
        for i in range(n):
            yw, key, w = yws[i], keys[i], cal.iloc[i]
            evn, evm = events_for(c, key)
            season = 1 + p["amp"] * np.cos(2 * np.pi * (w.doy - p["peak"]) / 365)
            # planned promo (known in advance)
            camp = [cm for cm in CAMPAIGNS if cm[1] == key[0] and key[1] in cm[2] and (cm[3] is None or c in cm[3])]
            camp_names = " | ".join(cm[0] for cm in camp)
            share_p = p["promo0"] + sum(cm[4] for cm in camp) + (3 if evn else 0)
            depth_p = p["depth0"] + (8 if "Black Friday" in evn else 0)
            clift = np.prod([cm[5] for cm in camp] or [1.0])
            plift = 1 + 1.5 * share_p / 100 * depth_p / 100
            exp_vol = v0 * (1 + p["vg"]) ** (w.t / 52) * level[i] ** (-p["elast"]) * season * evm * clift * plift
            exp_asp = p["asp0"] * level[i] * (1 - share_p / 100 * depth_p / 100)
            tn = t_norm[i]

            row = dict(year_week=yw, iso_year=key[0], iso_week=key[1], week_start=w.week_start,
                       week_ending=w.week_ending, department=p["dept"], category=c,
                       event_name=" | ".join(evn) or None, campaign_name=camp_names or None,
                       weather_event=wname[i], avg_temp_c=round(temp[i], 1), rainfall_mm=round(rain[i], 1),
                       school_holiday_flag=int(key in school),
                       consumer_confidence_idx=round(conf[i], 1), macro_food_cpi_yoy_pct=round(cpi[i], 2))

            if yw <= LAST_ACTUAL:
                share_a = np.clip(share_p + rng.normal(0, 1.2), 3, 60)
                depth_a = np.clip(depth_p + rng.normal(0, 1.0), 8, 45)
                avail, comp, smult = 97 + rng.normal(0, .7), 100 + rng.normal(0, 1.1), 1.0
                for (sc, sy, sw, sa, sc_i, sm, _lab) in SHOCKS:
                    if sc == c and sy == key[0] and key[1] in sw:
                        avail = sa if sa else avail
                        comp = sc_i if sc_i else comp
                        smult = sm
                tempf = 1 + p["temp_sens"] * (temp[i] - tn) / 10
                mom = 1.0
                if c in STORY_CATS and yw in STORY_WEEKS:
                    mom = 1 / (1 + err[(c, yw)] / 100)      # actuals drift away from the model
                promo_adj = (1 + 1.5 * share_a / 100 * depth_a / 100) / plift
                vol = (exp_vol * tempf * wglob[i] * smult * mom * promo_adj
                       * (1 + .002 * (comp - 100)) * rng.lognormal(0, .011))
                asp = p["asp0"] * level[i] * (1 - share_a / 100 * depth_a / 100) * rng.lognormal(0, .004)
                sales = vol * asp
                row.update(actual_sales=round(sales), actual_volume=round(vol), actual_asp=round(sales / vol, 3),
                           promo_share_pct=round(share_a, 1), promo_depth_pct=round(depth_a, 1),
                           availability_pct=round(min(avail, 99.5), 1), comp_price_index=round(comp, 1))
                eff = (share_a / 100 * depth_a / 100 - p["promo0"] / 100 * p["depth0"] / 100)
                margin = p["margin"] - 40 * eff + rng.normal(0, .3)
                pen = p["pen0"] * season ** .3 * (1 + (evm - 1) * .3) * rng.lognormal(0, .008)
            else:
                share_a, depth_a = share_p, depth_p
                row.update(promo_share_pct=round(share_p, 1), promo_depth_pct=round(depth_p, 1),
                           availability_pct=97.0, comp_price_index=100.0)
                margin = p["margin"] - 40 * (share_p / 100 * depth_p / 100 - p["promo0"] / 100 * p["depth0"] / 100)
                pen = p["pen0"] * season ** .3 * (1 + (evm - 1) * .3)
                sales = vol = None
            loyal = 48 + 14 * (1 - np.exp(-w.t / 120)) + LOYALTY_OFFSET.get(c, 0)
            loyal += sum(3 for cm in camp if cm[0].startswith("Loyalty")) + (rng.normal(0, .6) if yw <= LAST_ACTUAL else 0)
            row.update(gross_margin_pct=round(margin, 2), penetration_pct=round(min(pen, 98), 1),
                       loyalty_sales_share_pct=round(loyal, 1))
            if yw <= LAST_ACTUAL:
                row["gross_profit"] = round(row["actual_sales"] * margin / 100)

            # ---------------- forecast ----------------
            if FIRST_FCT <= yw <= LAST_ACTUAL:
                es = err[(c, yw)]
                ev = float(np.clip(.85 * es + rng.normal(0, .35), -ERR_CAP, ERR_CAP))
                fs = row["actual_sales"] * (1 + es / 100)
                fv = row["actual_volume"] * (1 + ev / 100)
                sig = .018
                row.update(sales_error_pct=round(es, 3), volume_error_pct=round(ev, 3))
            elif yw > LAST_ACTUAL:
                f = anomalies.get((c, yw), 1.0)
                if c in EVENT_SHIFT_CATS and key == (2026, 44):
                    f *= festival_mult[c]            # model still puts the festival in W44 (LY pattern)
                if c in EVENT_SHIFT_CATS and key == (2026, 45):
                    f /= festival_mult[c]            # ...and misses it in W45 (where it really falls)
                fv = exp_vol * f * rng.lognormal(0, .006)
                fs = fv * exp_asp * rng.lognormal(0, .003)
                h = int(w.t) - (nA - 1)
                sig = .018 + .0009 * h
            else:
                fs = fv = None
            if fs is not None:
                row.update(forecast_sales=round(fs), forecast_volume=round(fv),
                           forecast_sales_lo=round(fs * (1 - 1.645 * sig)), forecast_sales_hi=round(fs * (1 + 1.645 * sig)),
                           model="SARIMAX")
            out.append(row)

    df = pd.DataFrame(out)
    df["period_type"] = np.where(df.year_week < FIRST_FCT, "history",
                          np.where(df.year_week <= LAST_ACTUAL, "backtest", "forward"))
    # mix % (share of weekly total: actual when available, else forecast)
    base = df.actual_sales.fillna(df.forecast_sales)
    df["mix_pct_sales"] = (base / base.groupby(df.year_week).transform("sum") * 100).round(2)
    # calendar-aligned last year (same ISO week, prior year)
    ly = df[["category", "iso_year", "iso_week", "actual_sales", "actual_volume"]].copy()
    ly["iso_year"] += 1
    ly = ly.rename(columns={"actual_sales": "actual_sales_ly", "actual_volume": "actual_volume_ly"})
    df = df.merge(ly, on=["category", "iso_year", "iso_week"], how="left")
    df["yoy_sales_pct"] = ((df.actual_sales / df.actual_sales_ly - 1) * 100).round(2)
    df["yoy_volume_pct"] = ((df.actual_volume / df.actual_volume_ly - 1) * 100).round(2)
    df["forecast_yoy_sales_pct"] = ((df.forecast_sales / df.actual_sales_ly - 1) * 100).round(2)
    cols = ["year_week", "iso_year", "iso_week", "week_start", "week_ending", "period_type", "department", "category",
            "actual_sales", "actual_volume", "actual_asp", "forecast_sales", "forecast_volume",
            "forecast_sales_lo", "forecast_sales_hi", "model", "sales_error_pct", "volume_error_pct",
            "actual_sales_ly", "actual_volume_ly", "yoy_sales_pct", "yoy_volume_pct", "forecast_yoy_sales_pct",
            "mix_pct_sales", "gross_margin_pct", "gross_profit", "promo_share_pct", "promo_depth_pct",
            "availability_pct", "comp_price_index", "penetration_pct", "loyalty_sales_share_pct",
            "event_name", "campaign_name", "weather_event", "avg_temp_c", "rainfall_mm", "school_holiday_flag",
            "consumer_confidence_idx", "macro_food_cpi_yoy_pct"]
    df = df[cols].sort_values(["category", "year_week"]).reset_index(drop=True)
    return df, anomalies, festival_mult


# ───────────────────────── verification & helper tables ─────────────────────────
def kpis(df, y_ty):
    """YTD-actualised KPI card: ISO weeks 1..32 of y_ty vs y_ty-1"""
    w = df[(df.iso_week <= 32) & df.iso_year.isin([y_ty, y_ty - 1])]
    g = w.groupby(["iso_year", "category"])[["actual_sales", "actual_volume"]].sum()
    ty, ly = g.xs(y_ty, level=0), g.xs(y_ty - 1, level=0)
    sales = ty.actual_sales.sum() / ly.actual_sales.sum() - 1
    vol = ty.actual_volume.sum() / ly.actual_volume.sum() - 1
    asp_ch = (ty.actual_sales / ty.actual_volume) / (ly.actual_sales / ly.actual_volume) - 1
    infl = (asp_ch * ly.actual_sales / ly.actual_sales.sum()).sum()     # LY-sales-weighted price change
    mix_ty, mix_ly = ty.actual_sales / ty.actual_sales.sum() * 100, ly.actual_sales / ly.actual_sales.sum() * 100
    return dict(period=f"{y_ty-1} vs {y_ty} (W1-32)", sales_yoy=round(sales * 100, 2), volume_yoy=round(vol * 100, 2),
                inflation=round(infl * 100, 2), top_mix_cat=mix_ty.idxmax(), top_mix_pct=round(mix_ty.max(), 1),
                biggest_mix_shift=(mix_ty - mix_ly).abs().idxmax(), mix_shift_pp=round((mix_ty - mix_ly)[(mix_ty - mix_ly).abs().idxmax()], 2))


def verify(df):
    bt = df[df.period_type == "backtest"]
    ape = bt.sales_error_pct.abs()
    print(f"rows={len(df)}  backtest rows={len(bt)}  forward rows={(df.period_type=='forward').sum()}")
    print(f"sales  MAPE = {ape.mean():.3f}%   volume MAPE = {bt.volume_error_pct.abs().mean():.3f}%")
    print(f"max |err| = {ape.max():.3f}%   median = {ape.median():.2f}%   share >4% = {(ape>4).mean()*100:.1f}%  "
          f"share >3% = {(ape>3).mean()*100:.1f}%  rows >=4.5% = {(ape>=4.5).sum()}")
    print("bins:", {f"{a}-{b}": int(((ape >= a) & (ape < b)).sum()) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]})
    print("under-forecast share = %.1f%%" % ((bt.sales_error_pct < 0).mean() * 100))
    print("MAPE by category:\n", bt.assign(a=ape).groupby("category").a.mean().round(2).to_string())
    fw = df[df.period_type == "forward"]
    print("forward rows with actuals:", int(fw.actual_sales.notna().sum()), "| history rows with forecast:",
          int(df[df.period_type == "history"].forecast_sales.notna().sum()))
    print("last actual week:", int(df[df.actual_sales.notna()].year_week.max()), "| last forecast week:", int(df.forecast_sales.dropna().index.size and df[df.forecast_sales.notna()].year_week.max()))
    for y in (2024, 2025, 2026):
        print(kpis(df, y))
    tot = df[df.actual_sales.notna()].groupby("year_week")[["actual_sales"]].sum()
    print("weekly total actual sales (EUR m): min %.1f / max %.1f" % (tot.actual_sales.min() / 1e6, tot.actual_sales.max() / 1e6))
    print("typical category-week sales EUR m: %.2f-%.2f" % (df.actual_sales.quantile(.05) / 1e6, df.actual_sales.quantile(.95) / 1e6))


def answer_key(df, anomalies, festival_mult):
    rows = [("CALIBRATION", "Backtest 202501-202632 sales MAPE", f"{df[df.period_type=='backtest'].sales_error_pct.abs().mean():.2f}%  (target 1.80%, max {df.sales_error_pct.abs().max():.2f}%)"),
            ("CALIBRATION", "Volume MAPE", f"{df[df.period_type=='backtest'].volume_error_pct.abs().mean():.2f}%")]
    for c, s in STORY_CATS.items():
        rows.append(("STORY: run-rate drift", f"{c}  202627-202632",
                     ("Actuals running ABOVE the model; forecast under-forecasts 2.0-3.4% and the gap widens each week -> forward forecast likely too low"
                      if s < 0 else "Actuals running BELOW the model; forecast over-forecasts 2.0-3.4% and the gap widens -> forward forecast likely too high")))
    for c in EVENT_SHIFT_CATS:
        rows.append(("STORY: event shift", f"{c}  2026-W44 / W45",
                     f"Harvest Festival Weekend fell in W44 in 2025 but falls in W45 in 2026. Model still lifts W44 (x{festival_mult[c]:.3f}) and under-forecasts W45 (/{festival_mult[c]:.3f})."))
    for (c, yw), f in sorted(anomalies.items(), key=lambda x: x[0][1]):
        rows.append(("STORY: unexplained forward anomaly", f"{c}  {yw}",
                     f"Forecast x{f} vs what the structure implies, no event or campaign that week -> a good assurance agent should flag it"))
    for sc, sy, sw, sa, sci, sm, lab in SHOCKS:
        rows.append(("SHOCK (actuals only)", f"{sc}  {sy}-W{','.join(map(str, sw))}", lab))
    for k, (nm, dt, rm, g) in WEATHER.items():
        rows.append(("WEATHER", f"{k[0]}-W{k[1]}", f"{nm} (all categories x{g})"))
    # best / worst weeks (total actual sales YoY)
    wk = df[df.actual_sales.notna()].groupby(["iso_year", "iso_week"])[["actual_sales", "actual_sales_ly"]].sum()
    wk["yoy"] = (wk.actual_sales / wk.actual_sales_ly - 1) * 100
    for y in (2024, 2025, 2026):
        t = wk.loc[y].dropna()
        t = t[t.index <= 32] if y == 2026 else t
        for lab, sel in (("BEST", t.nlargest(3, "yoy")), ("WORST", t.nsmallest(3, "yoy"))):
            for w, r in sel.iterrows():
                sub = df[(df.iso_year == y) & (df.iso_week == w)]
                lysub = df[(df.iso_year == y - 1) & (df.iso_week == w)]
                drivers = sorted({x for s in sub.event_name.dropna() for x in s.split(" | ")})
                lydr = sorted({x for s in lysub.event_name.dropna() for x in s.split(" | ")})
                wx = sub.weather_event.dropna().unique().tolist()
                rows.append((f"{lab} WEEK {y}", f"{y}{w:02d}  YoY {r.yoy:+.1f}%",
                             f"events TY: {drivers or '-'} | events LY: {lydr or '-'} | weather: {wx or '-'}"))
    return pd.DataFrame(rows, columns=["type", "where", "what_is_planted"])


DICT = [
 ("year_week", "int", "ISO year*100 + ISO week (202301-202652)"),
 ("iso_year / iso_week", "int", "ISO calendar, weeks capped at 52 (ISO W53 of 2026 excluded)"),
 ("week_start / week_ending", "date", "Monday / Sunday of the week"),
 ("period_type", "text", "history (actual only) | backtest (actual + forecast) | forward (forecast only)"),
 ("department / category", "text", "12 categories in 5 departments"),
 ("actual_sales / actual_volume / actual_asp", "EUR / units / EUR", "Realised values; blank in forward weeks. asp = sales / volume"),
 ("forecast_sales / forecast_volume", "EUR / units", "SARIMAX forecast, 202501 onward. Backtest rows can be compared with actuals"),
 ("forecast_sales_lo / _hi", "EUR", "~90% prediction interval; widens with horizon"),
 ("sales_error_pct / volume_error_pct", "%", "(forecast - actual) / actual * 100. Negative = under-forecast. Backtest only"),
 ("actual_sales_ly / actual_volume_ly", "EUR / units", "Same ISO week one year earlier (calendar aligned)"),
 ("yoy_sales_pct / yoy_volume_pct", "%", "Actual vs last-year actual"),
 ("forecast_yoy_sales_pct", "%", "Forecast vs last-year actual - useful for forward weeks"),
 ("mix_pct_sales", "%", "Category share of the week's total sales (actual, or forecast in forward weeks)"),
 ("gross_margin_pct / gross_profit", "% / EUR", "Margin falls when promo is deeper"),
 ("promo_share_pct / promo_depth_pct", "%", "Share of sales sold on promo / average discount. Forward = planned"),
 ("availability_pct", "%", "On-shelf availability (forward = assumed 97)"),
 ("comp_price_index", "idx", "Competitor price level vs ours x100; <100 = they are cheaper (forward = 100)"),
 ("penetration_pct", "%", "Share of loyalty households buying the category that week"),
 ("loyalty_sales_share_pct", "%", "Share of sales on a loyalty card"),
 ("event_name", "text", "Calendar events by category-agnostic tag, ' | ' separated"),
 ("campaign_name", "text", "Own marketing campaign running that week"),
 ("weather_event", "text", "Named weather event (actual weeks only)"),
 ("avg_temp_c / rainfall_mm", "C / mm", "Actual weather; forward weeks use climatological normals"),
 ("school_holiday_flag", "0/1", "School holiday week"),
 ("consumer_confidence_idx / macro_food_cpi_yoy_pct", "idx / %", "Macro series; forward = held flat (assumption)"),
]


def write_excel(df, key, path):
    cm = pd.DataFrame([(k, v[0]) for k, v in CATS.items()], columns=["category", "department"])
    ec = []
    for e in EVENTS:
        for k in sorted(e["keys"]):
            if k[0] in YEARS and k[1] <= 52:
                ec.append((e["name"], k[0] * 100 + k[1], e["up"]))
    ec = pd.DataFrame(ec, columns=["event_name", "year_week", "base_uplift"]).sort_values(["year_week", "event_name"])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="data", index=False)
        pd.DataFrame(DICT, columns=["column", "unit", "description"]).to_excel(xw, sheet_name="data_dictionary", index=False)
        cm.to_excel(xw, sheet_name="category_master", index=False)
        ec.to_excel(xw, sheet_name="event_calendar", index=False)
        key.to_excel(xw, sheet_name="answer_key", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(col[0].value)) + 2, 12), 46)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="forecasting_ads.xlsx")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    data, anom, fm = generate(a.seed)
    verify(data)
    write_excel(data, answer_key(data, anom, fm), a.out)
    if a.csv:
        data.to_csv(a.out.rsplit(".", 1)[0] + ".csv", index=False)
    print(f"Wrote {a.out}")
