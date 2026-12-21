"""
HazeWatch AI - REST API backend (FastAPI).

Run from the project folder:
    uvicorn backend.main:app --reload
Then open http://127.0.0.1:8000
"""
import logging
import os
from pathlib import Path
from typing import Annotated

ROOT = Path(__file__).resolve().parent.parent

# Minimal .env loader (so no extra dependency is needed)
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backend import sources  # noqa: E402
from backend.features import FEATURE_INFO, FEATURES, RISK_LEVELS  # noqa: E402
from backend.geo import KALIMANTAN_POLYGON, analysis_grid, in_kalimantan  # noqa: E402
from backend.predictor import Predictor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="HazeWatch AI API",
    description="Prediksi dini kerentanan kebakaran lahan gambut Kalimantan "
                "(Random Forest + Open-Meteo + NASA FIRMS).",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

predictor = Predictor()
GRID = analysis_grid(step=float(os.getenv("GRID_STEP", "0.6")))


@app.get("/api/status")
async def status():
    m = predictor.metrics
    return {
        "app": "HazeWatch AI",
        "model": {
            "accuracy": m.get("accuracy"),
            "f1_macro": m.get("f1_macro"),
            "dataset": m.get("dataset"),
            "synthetic_training_data": m.get("synthetic"),
            "trained_at": m.get("trained_at"),
        },
        "firms_key_configured": bool(sources.FIRMS_MAP_KEY),
        "demo_forced": sources.FORCE_DEMO,
        "grid_points": len(GRID),
        "grid": GRID,
        "weather_query": sources.weather_query(),
        "risk_levels": RISK_LEVELS,
        "features": {f: FEATURE_INFO[f] for f in FEATURES},
        "kalimantan_outline": [[lat, lon] for lon, lat in KALIMANTAN_POLYGON],
    }


@app.get("/api/model")
async def model_info():
    return predictor.metrics


@app.get("/api/hotspots")
async def hotspots(days: int = Query(2, ge=1, le=5)):
    hs, mode = await sources.fetch_hotspots(days)
    return {"mode": mode, "source": sources.FIRMS_SOURCE if mode == "live" else "demo",
            "days": days, "count": len(hs), "hotspots": hs, "updated": sources.now_iso()}


@app.get("/api/predict")
async def predict(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)):
    """Risk for one location: today plus 6-day forecast."""
    weather, wx_mode = await sources.fetch_weather([(lat, lon)])
    return await _build_location(lat, lon, weather[0], wx_mode)


async def _build_location(lat: float, lon: float, days: list[dict], wx_mode: str) -> dict:
    if not days:
        raise HTTPException(502, "Tidak ada data cuaca untuk lokasi ini.")
    hs, hs_mode = await sources.fetch_hotspots(2)
    near = sources.hotspots_near(lat, lon, hs)
    # Hotspots are only observed for "now"; forecast days assume the same count (persistence).
    rows = [{**d, "hotspots_25km": near} for d in days]
    preds = predictor.predict_rows(rows)
    near_list = [h for h in hs if abs(h["lat"] - lat) < 0.5 and abs(h["lon"] - lon) < 0.5]
    return {
        "location": {"lat": lat, "lon": lon, "in_kalimantan": in_kalimantan(lat, lon)},
        "today": {"date": rows[0]["date"], "features": {f: rows[0][f] for f in FEATURES}, **preds[0]},
        "forecast": [{"date": r["date"], "features": {f: r[f] for f in FEATURES}, **p}
                     for r, p in zip(rows, preds)],
        "nearby_hotspots": near_list[:200],
        "data_mode": {"weather": wx_mode, "hotspots": hs_mode},
        "updated": sources.now_iso(),
    }


@app.get("/api/risk-grid")
async def risk_grid(day: int = Query(0, ge=0, le=6)):
    """Risk for every grid point over Kalimantan (day 0 = today)."""
    weather, wx_mode = await sources.fetch_weather(GRID)
    hs, hs_mode = await sources.fetch_hotspots(2)
    return _build_grid(day, weather, wx_mode, hs, hs_mode)


def _build_grid(day: int, weather: list, wx_mode: str, hs: list, hs_mode: str) -> dict:
    pts, rows = [], []
    for (lat, lon), days in zip(GRID, weather):
        if len(days) <= day:
            continue
        r = {**days[day], "hotspots_25km": sources.hotspots_near(lat, lon, hs)}
        pts.append((lat, lon))
        rows.append(r)
    preds = predictor.predict_rows(rows)
    cells = [{"lat": lat, "lon": lon, "date": r["date"], "level": p["level"], "name": p["name"],
              "color": p["color"], "confidence": p["confidence"], "risk_index": p["risk_index"],
              "features": {f: r[f] for f in FEATURES}}
             for (lat, lon), r, p in zip(pts, rows, preds)]
    summary = {RISK_LEVELS[i]["name"]: sum(1 for c in cells if c["level"] == i) for i in range(4)}
    return {"day": day, "date": cells[0]["date"] if cells else None, "cells": cells, "summary": summary,
            "hotspot_count": len(hs), "data_mode": {"weather": wx_mode, "hotspots": hs_mode},
            "updated": sources.now_iso()}


# --- Browser fallback -------------------------------------------------------------
# Open-Meteo limits requests per IP, and hosts like Render share IPs between many apps. When
# the server is blocked, app.js downloads the weather itself and posts it here for prediction.
N_DAYS = sources.PAST_DAYS + sources.FORECAST_DAYS


def _series(lo: float, hi: float):
    return Annotated[list[Annotated[float, Field(ge=lo, le=hi)] | None],
                     Field(min_length=N_DAYS, max_length=N_DAYS)]


class DailyWeather(BaseModel):
    time: Annotated[list[Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]],
                    Field(min_length=N_DAYS, max_length=N_DAYS)]
    temperature_2m_max: _series(-20, 60)
    relative_humidity_2m_min: _series(0, 100)
    precipitation_sum: _series(0, 2000)
    wind_speed_10m_max: _series(0, 400)


class ClientGrid(BaseModel):
    daily: list[DailyWeather] = Field(..., min_length=len(GRID), max_length=len(GRID))


class ClientLocation(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    daily: DailyWeather


@app.post("/api/risk-grid/client")
async def risk_grid_client(body: ClientGrid):
    """All 7 days of the risk grid from weather the browser downloaded (order = status.grid)."""
    weather = sources.derive_client_weather([d.model_dump() for d in body.daily])
    hs, hs_mode = await sources.fetch_hotspots(2)
    return {"days": [_build_grid(d, weather, "live", hs, hs_mode) for d in range(sources.FORECAST_DAYS)]}


@app.post("/api/predict/client")
async def predict_client(body: ClientLocation):
    """Same as /api/predict, from weather the browser downloaded."""
    days = sources.derive_client_weather([body.daily.model_dump()])[0]
    return await _build_location(body.lat, body.lon, days, "live")


class ManualInput(BaseModel):
    temp_max: float = Field(..., ge=10, le=50)
    rh_min: float = Field(..., ge=0, le=100)
    precip: float = Field(..., ge=0, le=500)
    wind_max: float = Field(..., ge=0, le=150)
    precip_7d: float = Field(..., ge=0, le=2000)
    dry_days: int = Field(..., ge=0, le=365)
    hotspots_25km: int = Field(..., ge=0, le=5000)


@app.post("/api/predict/manual")
async def predict_manual(body: ManualInput):
    """What-if simulation: predict risk from user-supplied conditions."""
    row = body.model_dump()
    return {"features": row, **predictor.predict_one(row)}


# Frontend (served last so /api routes take precedence)
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
