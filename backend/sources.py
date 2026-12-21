"""
Open data sources: Open-Meteo (daily weather) and NASA FIRMS (active-fire hotspots).

If an API cannot be reached (no internet, no FIRMS MAP_KEY, rate limit) the app keeps
working in DEMO mode with simulated data, and every response says which mode was used.
"""
import asyncio
import csv
import hashlib
import io
import logging
import math
import os
import random
import time
from datetime import date, datetime, timedelta, timezone

import httpx

from backend.geo import KALIMANTAN_BBOX, count_hotspots_near
from backend.features import HOTSPOT_RADIUS_KM

log = logging.getLogger("hazewatch.sources")

OPEN_METEO_URL = os.getenv("OPEN_METEO_URL", "https://api.open-meteo.com/v1/forecast")
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_MAP_KEY = os.getenv("FIRMS_MAP_KEY", "").strip()
FIRMS_SOURCE = os.getenv("FIRMS_SOURCE", "VIIRS_SNPP_NRT")
FORCE_DEMO = os.getenv("HAZEWATCH_DEMO", "0") == "1"
TIMEOUT = httpx.Timeout(25.0, connect=8.0)

PAST_DAYS = 31      # history needed for 7-day rain sum and dry-spell length
FORECAST_DAYS = 7   # today + 6 days ahead
DAILY_VARS = "temperature_2m_max,relative_humidity_2m_min,precipitation_sum,wind_speed_10m_max"

_cache: dict[str, tuple[float, object]] = {}

WEATHER_TTL = 3 * 3600       # daily forecasts change slowly
RATE_LIMIT_COOLDOWN = 600    # after a 429, leave Open-Meteo alone for 10 minutes
ERROR_COOLDOWN = 30          # after a timeout or other error, so queued requests do not all wait
_weather_lock = asyncio.Lock()
_blocked_until = 0.0


class WeatherError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status} {detail}")
        self.status = status


def _cached(key: str, ttl: int):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    return None


def _store(key: str, value):
    _cache[key] = (time.time(), value)
    return value


# ----------------------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------------------
def _derive_daily_features(daily: dict) -> list[dict]:
    """Daily series (past + forecast) -> feature rows for today and the forecast days."""
    dates = daily["time"]
    tmax = daily["temperature_2m_max"]
    rh = daily["relative_humidity_2m_min"]
    pr = [p if p is not None else 0.0 for p in daily["precipitation_sum"]]
    wind = daily["wind_speed_10m_max"]
    rows = []
    for i in range(PAST_DAYS, len(dates)):
        if tmax[i] is None or rh[i] is None or wind[i] is None:
            continue  # missing values are dropped, as in training
        dry = 0
        j = i
        while j >= 0 and pr[j] < 1.0:
            dry += 1
            j -= 1
        rows.append({
            "date": dates[i],
            "temp_max": round(tmax[i], 1),
            "rh_min": round(rh[i], 0),
            "precip": round(pr[i], 1),
            "wind_max": round(wind[i], 1),
            "precip_7d": round(sum(pr[max(0, i - 6): i + 1]), 1),
            "dry_days": dry,
        })
    return rows


def wib_today() -> str:
    """Today's date in Asia/Jakarta (servers such as Render run on UTC)."""
    return (datetime.now(timezone.utc) + timedelta(hours=7)).date().isoformat()


def weather_query() -> dict:
    """Open-Meteo query shared by the backend and the browser fallback in app.js."""
    return {
        "daily": DAILY_VARS,
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
        "timezone": "Asia/Jakarta",
        "wind_speed_unit": "kmh",
    }


def derive_client_weather(daily: list[dict]) -> list[list[dict]]:
    """Weather fetched by a visitor's browser -> feature rows. Never stored in the shared cache."""
    return [_derive_daily_features(d) for d in daily]


async def _download_weather(points: list[tuple[float, float]]) -> list[list[dict]]:
    results = []
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        for k in range(0, len(points), 100):  # Open-Meteo accepts many points per call
            chunk = points[k:k + 100]
            r = await client.get(OPEN_METEO_URL, params={
                "latitude": ",".join(f"{p[0]:.3f}" for p in chunk),
                "longitude": ",".join(f"{p[1]:.3f}" for p in chunk),
                **weather_query(),
            })
            if r.status_code != 200:  # the body says which limit was hit (minute / hour / day)
                raise WeatherError(r.status_code, r.text[:200])
            data = r.json()
            if isinstance(data, dict):
                data = [data]
            results.extend(_derive_daily_features(d["daily"]) for d in data)
    return results


async def fetch_weather(points: list[tuple[float, float]]) -> tuple[list[list[dict]], str]:
    """Returns (feature rows per point, mode) where mode is 'live' or 'demo'."""
    global _blocked_until
    if not FORCE_DEMO:
        key = f"wx:{wib_today()}:" + hashlib.md5(repr(points).encode()).hexdigest()
        hit = _cached(key, ttl=WEATHER_TTL)
        if hit is not None:
            return hit, "live"
        async with _weather_lock:  # parallel requests wait for one download instead of repeating it
            hit = _cached(key, ttl=WEATHER_TTL)
            if hit is not None:
                return hit, "live"
            if time.time() >= _blocked_until:
                try:
                    return _store(key, await _download_weather(points)), "live"
                except Exception as exc:
                    limited = isinstance(exc, WeatherError) and exc.status == 429
                    _blocked_until = time.time() + (RATE_LIMIT_COOLDOWN if limited else ERROR_COOLDOWN)
                    log.warning("Open-Meteo unavailable (%s: %s)", type(exc).__name__, exc)
            stale = _cache.get(key)  # real data from earlier today beats simulated data
            if stale:
                return stale[1], "live"
    return [_demo_weather(lat, lon) for lat, lon in points], "demo"


def _demo_weather(lat: float, lon: float) -> list[dict]:
    """Plausible, repeatable weather for demos: drier in the south-central peat belt."""
    today = date.today()
    seed = int(hashlib.md5(f"{lat:.2f},{lon:.2f},{today}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    # Dry-season seasonality (Aug-Oct driest) + spatial pattern (south & centre drier)
    doy = today.timetuple().tm_yday
    season = 0.5 + 0.5 * math.cos((doy - 260) / 365 * 2 * math.pi)
    spatial = max(0.0, min(1.0, 0.55 - 0.12 * lat + 0.15 * math.sin(lon * 1.7)))
    base = max(0.0, min(1.0, 0.25 + 0.5 * season * spatial + rng.uniform(-0.15, 0.15)))
    rows, dry = [], rng.randint(0, int(20 * base ** 2) + 1)
    p7 = []
    for k in range(FORECAST_DAYS):
        d = max(0.0, min(1.0, base + rng.uniform(-0.12, 0.12)))
        rain = rng.random() < 0.8 - 0.75 * d
        precip = round(rng.expovariate(1 / (2 + 18 * (1 - d))), 1) if rain else 0.0
        dry = 0 if precip >= 1 else dry + 1
        p7.append(precip)
        hist = rng.uniform(0, 90 * (1 - d) ** 2) if k == 0 else 0
        rows.append({
            "date": (today + timedelta(days=k)).isoformat(),
            "temp_max": round(29 + 7 * d + rng.gauss(0, 0.8), 1),
            "rh_min": round(max(25, 86 - 46 * d + rng.gauss(0, 4))),
            "precip": precip,
            "wind_max": round(8 + 12 * rng.random() + 6 * d, 1),
            "precip_7d": round(hist + sum(p7[-7:]), 1),
            "dry_days": dry,
        })
    return rows


# ----------------------------------------------------------------------------------
# NASA FIRMS hotspots
# ----------------------------------------------------------------------------------
async def fetch_hotspots(days: int = 2) -> tuple[list[dict], str]:
    days = max(1, min(int(days), 5))
    if FIRMS_MAP_KEY and not FORCE_DEMO:
        key = f"firms:{days}"
        hit = _cached(key, ttl=1800)
        if hit is not None:
            return hit, "live"
        w, s, e, n = KALIMANTAN_BBOX
        url = f"{FIRMS_URL}/{FIRMS_MAP_KEY}/{FIRMS_SOURCE}/{w},{s},{e},{n}/{days}"
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                r = await client.get(url)
                r.raise_for_status()
            text = r.text
            if "latitude" not in text.splitlines()[0]:
                raise ValueError(text[:200])
            hs = []
            for row in csv.DictReader(io.StringIO(text)):
                hs.append({
                    "lat": float(row["latitude"]),
                    "lon": float(row["longitude"]),
                    "date": row.get("acq_date"),
                    "time": row.get("acq_time"),
                    "confidence": row.get("confidence"),
                    "frp": float(row["frp"]) if row.get("frp") else None,
                    "satellite": row.get("satellite"),
                    "daynight": row.get("daynight"),
                })
            return _store(key, hs), "live"
        except Exception as exc:
            log.warning("NASA FIRMS unavailable (%s) - using demo hotspots", exc)
    return _demo_hotspots(days), "demo"


# Known peat-fire prone areas (lat, lon, weight) used for demo hotspots
_PEAT_AREAS = [
    (-2.30, 114.00, 1.0),   # Pulang Pisau / Palangka Raya, Kalteng
    (-2.95, 114.45, 0.8),   # Kapuas (ex-PLG), Kalteng
    (-1.85, 110.25, 0.7),   # Ketapang, Kalbar
    (-0.25, 109.55, 0.5),   # Kubu Raya, Kalbar
    (-3.35, 114.70, 0.5),   # Banjar / Banjarbaru, Kalsel
    (-2.85, 112.95, 0.6),   # Kotawaringin Timur, Kalteng
    (-0.45, 117.10, 0.3),   # Kutai Kartanegara, Kaltim
]


def _demo_hotspots(days: int) -> list[dict]:
    today = date.today()
    rng = random.Random(f"hs-{today}-{days}")
    doy = today.timetuple().tm_yday
    season = 0.5 + 0.5 * math.cos((doy - 260) / 365 * 2 * math.pi)
    hs = []
    for lat, lon, wgt in _PEAT_AREAS:
        n = int(rng.gauss(4 + 40 * wgt * season ** 2, 3) * days / 2)
        for _ in range(max(0, n)):
            d = today - timedelta(days=rng.randrange(days))
            hs.append({
                "lat": round(lat + rng.gauss(0, 0.18), 4),
                "lon": round(lon + rng.gauss(0, 0.18), 4),
                "date": d.isoformat(),
                "time": f"{rng.choice([5, 6, 17, 18]):02d}{rng.randrange(60):02d}",
                "confidence": rng.choice(["n", "n", "h", "l"]),
                "frp": round(rng.uniform(1, 40), 1),
                "satellite": "DEMO",
                "daynight": rng.choice(["D", "N"]),
            })
    return hs


def hotspots_near(lat, lon, hotspots) -> int:
    return count_hotspots_near(lat, lon, hotspots, HOTSPOT_RADIUS_KM)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
