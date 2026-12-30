"""Retail Pulse API (FastAPI). Run:  uvicorn app.main:app --reload --port 8000"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import overview
from .config import ROOT, get_settings
from .data import ADS, DataError, get_ads

app = FastAPI(
    title="Retail Pulse",
    version="0.2.0",
    description="Retail analytics + forecast assurance for FreshMart (fictional). All figures are simulated.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(KeyError)
async def _not_found(_: Request, e: KeyError):
    return JSONResponse(status_code=404, content={"detail": e.args[0] if e.args else "not found"})


@app.exception_handler(ValueError)
async def _bad_request(_: Request, e: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(e)})


def ads() -> ADS:
    try:
        return get_ads()
    except DataError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


# ─────────────────────────────── UI & meta ───────────────────────────────
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    s = get_settings()
    try:
        a = get_ads()
        data = {"data_loaded": True, "rows": len(a.df), "last_actual_week": a.last_actual_week}
    except DataError as e:
        data = {"data_loaded": False, "error": str(e)}
    return {"status": "ok", **data, "llm_provider": s.llm_provider, "llm_configured": s.llm_configured,
            "llm_model": s.model if s.llm_configured else None}


@app.get("/data/meta")
def data_meta():
    a = ads()
    m = a.meta()
    m["card_years"] = overview.card_years(a)
    return m


# ─────────────────────────────── 00 Overview ───────────────────────────────
@app.get("/overview/kpis")
def overview_kpis(category: str = "All", window: str = Query("full", pattern="^(full|ytd)$")):
    return {"category": category, "window": window, "cards": overview.kpi_cards(ads(), category, window)}


@app.get("/overview/series")
def overview_series(category: str = "All", metric: str = Query("sales", pattern="^(sales|volume)$")):
    return overview.weekly_series(ads(), category, metric)


@app.get("/overview/weeks")
def overview_weeks(year: int | None = None, category: str = "All", n: int = Query(3, ge=1, le=10)):
    a = ads()
    return overview.ranked_weeks(a, year or overview.card_years(a)[-1], category, n)


@app.get("/overview/week")
def overview_week(year_week: int, category: str = "All"):
    """Rules-based drivers for any single actualised week (the strip's click-through)."""
    a = ads()
    y, w = divmod(year_week, 100)
    if y not in overview.card_years(a) or not 1 <= w <= 52 or year_week > a.last_actual_week:
        raise KeyError(f"No actuals with a prior-year comparison for week {year_week}")
    return overview.week_drivers(a, category, y, w)


class SummaryRequest(BaseModel):
    category: str = "All"
    year: int | None = None
    refresh: bool = Field(False, description="ignore the cached narrative and call the LLM again")


@app.post("/overview/summary")
def overview_summary(req: SummaryRequest):
    return overview.summarise(ads(), req.category, req.year, refresh=req.refresh)


@app.get("/overview/evidence")
def overview_evidence(category: str = "All", year: int | None = None):
    """The exact JSON the summariser is given (shown in the UI's Evidence expander)."""
    return overview.evidence_pack(ads(), category, year)
