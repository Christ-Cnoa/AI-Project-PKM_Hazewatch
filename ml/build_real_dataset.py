"""
Build a REAL training dataset from Open-Meteo (historical weather) + NASA FIRMS (historical hotspots).

For every grid point over Kalimantan and every day in the period:
  features  = that day's weather (Open-Meteo archive) + hotspots within 25 km in the
              previous 48 hours (NASA FIRMS)
  label     = how many hotspots appear within 25 km in the NEXT `--horizon` days:
                0 hotspots          -> 0 Rendah
                1-2                 -> 1 Sedang
                3-9                 -> 2 Tinggi
                10 or more          -> 3 Siaga Darurat
              (thresholds can be changed with --thresholds)

So the model learns to predict the fire activity of the coming days from today's conditions.

Usage (needs internet and a free FIRMS MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/map_key/):
  python -m ml.build_real_dataset --start 2019-01-01 --end 2023-12-31
  python -m ml.train_model          # picks up data/training_data_real.csv automatically

Tips: 2019 and 2023 were strong fire years in Kalimantan; include them.
      Use --step 1.0 for a faster, smaller first run.
"""
import argparse
import csv
import io
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.features import FEATURES, HOTSPOT_RADIUS_KM  # noqa: E402
from backend.geo import KALIMANTAN_BBOX, analysis_grid  # noqa: E402

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
DAILY_VARS = "temperature_2m_max,relative_humidity_2m_min,precipitation_sum,wind_speed_10m_max"


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_with_retry(client, url, params=None, tries=5):
    for i in range(tries):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429:
                raise httpx.HTTPStatusError("rate limited", request=r.request, response=r)
            r.raise_for_status()
            return r
        except Exception as exc:
            wait = 5 * (i + 1)
            print(f"   ! {exc} - retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {tries} tries: {url}")


# ---------------------------------------------------------------- weather
def fetch_weather(client, points, start, end, chunk=20) -> dict:
    """Returns {(lat, lon): DataFrame indexed by date with raw daily vars}."""
    # Start 31 days early so the 7-day sum and dry-spell length are right on the first day
    start_ext = (date.fromisoformat(start) - timedelta(days=31)).isoformat()
    out = {}
    for k in range(0, len(points), chunk):
        part = points[k:k + chunk]
        print(f" - Open-Meteo archive: points {k + 1}-{k + len(part)} / {len(points)}")
        r = get_with_retry(client, ARCHIVE_URL, params={
            "latitude": ",".join(f"{p[0]:.3f}" for p in part),
            "longitude": ",".join(f"{p[1]:.3f}" for p in part),
            "start_date": start_ext, "end_date": end,
            "daily": DAILY_VARS, "timezone": "Asia/Jakarta", "wind_speed_unit": "kmh",
        })
        data = r.json()
        if isinstance(data, dict):
            data = [data]
        for p, d in zip(part, data):
            df = pd.DataFrame(d["daily"]).rename(columns={
                "temperature_2m_max": "temp_max", "relative_humidity_2m_min": "rh_min",
                "precipitation_sum": "precip", "wind_speed_10m_max": "wind_max"})
            df["date"] = pd.to_datetime(df["time"]).dt.date
            df = df.drop(columns="time").set_index("date")
            pr = df["precip"].fillna(0.0)
            df["precip_7d"] = pr.rolling(7, min_periods=1).sum()
            dry = []
            run = 0
            for v in pr:
                run = run + 1 if v < 1.0 else 0
                dry.append(run)
            df["dry_days"] = dry
            out[p] = df
        time.sleep(1.0)  # be polite to the free API
    return out


# ---------------------------------------------------------------- hotspots
def fetch_hotspots(client, key, source, start, end) -> pd.DataFrame:
    """All hotspots in the Kalimantan bbox for [start-2d, end+horizon], 5-day windows."""
    w, s, e, n = KALIMANTAN_BBOX
    d0 = date.fromisoformat(start) - timedelta(days=2)
    d1 = date.fromisoformat(end) + timedelta(days=10)
    rows = []
    cur = d0
    while cur <= d1:
        span = min(5, (d1 - cur).days + 1)
        url = f"{FIRMS_URL}/{key}/{source}/{w},{s},{e},{n}/{span}/{cur.isoformat()}"
        r = get_with_retry(client, url)
        text = r.text
        first = text.splitlines()[0] if text else ""
        if "latitude" not in first:
            raise RuntimeError(f"FIRMS error for {cur}: {text[:200]}")
        for row in csv.DictReader(io.StringIO(text)):
            rows.append((float(row["latitude"]), float(row["longitude"]), row["acq_date"]))
        print(f" - FIRMS {source} {cur} (+{span}d): total {len(rows)} hotspots")
        cur += timedelta(days=span)
        time.sleep(0.3)
    df = pd.DataFrame(rows, columns=["lat", "lon", "date"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def daily_counts(points, hs: pd.DataFrame, days) -> np.ndarray:
    """counts[p, d] = hotspots within radius of point p on day d."""
    P = np.radians(np.array(points))  # (P, 2) lat, lon
    idx = {d: i for i, d in enumerate(days)}
    counts = np.zeros((len(points), len(days)), dtype=np.int32)
    for d, g in hs.groupby("date"):
        if d not in idx or g.empty:
            continue
        H = np.radians(g[["lat", "lon"]].to_numpy())
        dlat = H[None, :, 0] - P[:, None, 0]
        dlon = H[None, :, 1] - P[:, None, 1]
        a = np.sin(dlat / 2) ** 2 + np.cos(P[:, None, 0]) * np.cos(H[None, :, 0]) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
        counts[:, idx[d]] = (dist <= HOTSPOT_RADIUS_KM).sum(axis=1)
    return counts


# ---------------------------------------------------------------- main
def build(start, end, step, source, horizon, thresholds, out):
    load_env()
    key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if not key:
        sys.exit("FIRMS_MAP_KEY is not set. Put it in .env (see .env.example).")
    points = analysis_grid(step)
    print(f"Grid: {len(points)} points (step {step}°), period {start} .. {end}")

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
        weather = fetch_weather(client, points, start, end)
        hs = fetch_hotspots(client, key, source, start, end)

    d_start = date.fromisoformat(start) - timedelta(days=2)
    d_end = date.fromisoformat(end) + timedelta(days=horizon)
    days = [d_start + timedelta(days=i) for i in range((d_end - d_start).days + 1)]
    counts = daily_counts(points, hs, days)
    t1, t2, t3 = thresholds

    records = []
    first = 2  # index of `start` in `days`
    last = len(days) - horizon
    for pi, p in enumerate(points):
        wx = weather[p]
        for di in range(first, last):
            d = days[di]
            if d not in wx.index:
                continue
            row = wx.loc[d]
            if row[["temp_max", "rh_min", "wind_max"]].isna().any():
                continue
            past = int(counts[pi, di - 1: di + 1].sum())              # last 48 h
            future = int(counts[pi, di + 1: di + 1 + horizon].sum())  # next `horizon` days
            label = 0 if future < t1 else 1 if future < t2 else 2 if future < t3 else 3
            records.append({
                "date": d.isoformat(), "lat": p[0], "lon": p[1],
                "temp_max": round(float(row["temp_max"]), 1),
                "rh_min": round(float(row["rh_min"]), 0),
                "precip": 0.0 if pd.isna(row["precip"]) else round(float(row["precip"]), 1),
                "wind_max": round(float(row["wind_max"]), 1),
                "precip_7d": round(float(row["precip_7d"]), 1),
                "dry_days": int(row["dry_days"]),
                "hotspots_25km": past,
                "future_hotspots": future,
                "risk": label,
            })
    df = pd.DataFrame(records)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows -> {out}")
    print("Class balance:\n", df["risk"].value_counts().sort_index())
    print("\nNext: python -m ml.train_model --split time")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--step", type=float, default=0.6, help="grid spacing in degrees")
    ap.add_argument("--source", default="VIIRS_SNPP_SP",
                    help="FIRMS source (VIIRS_SNPP_SP for archive, VIIRS_SNPP_NRT for the last ~2 months)")
    ap.add_argument("--horizon", type=int, default=3, help="days ahead used for the label")
    ap.add_argument("--thresholds", type=int, nargs=3, default=[1, 3, 10],
                    help="hotspot counts that start Sedang, Tinggi, Siaga Darurat")
    ap.add_argument("--out", default=str(ROOT / "data" / "training_data_real.csv"))
    a = ap.parse_args()
    assert FEATURES  # columns written above match backend.features.FEATURES
    build(a.start, a.end, a.step, a.source, a.horizon, a.thresholds, a.out)
