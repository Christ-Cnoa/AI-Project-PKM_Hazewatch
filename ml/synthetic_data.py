"""
Synthetic training data for HazeWatch AI.

Used when the real dataset (ml/build_real_dataset.py) has not been built yet, e.g.
for development and demos. The weather is sampled around Kalimantan's
wet- and dry-season climatology, and each day gets a label from a fire-danger
score that copies how known indices behave (high temperature, low humidity,
long dry spells, wind and nearby active fires all raise the danger).

Labels: 0 Rendah, 1 Sedang, 2 Tinggi, 3 Siaga Darurat.

Run:  python -m ml.synthetic_data  [--n 20000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backend.features import FEATURES

ROOT = Path(__file__).resolve().parent.parent


def generate(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Latent "dryness" of the season/location: 0 = deep wet season, 1 = El Niño dry season
    d = rng.beta(1.6, 1.9, n)

    temp_max = 29.0 + 7.0 * d + rng.normal(0, 1.2, n)
    rh_min = np.clip(86 - 46 * d + rng.normal(0, 6, n), 20, 100)

    precip_7d = rng.gamma(2.0, (120 * (1 - d) ** 2 + 2) / 2.0)
    rain_today = rng.random(n) < (0.85 - 0.75 * d)
    precip = np.where(rain_today, rng.exponential(np.maximum(precip_7d / 7 * 1.5, 0.5)), 0.0)
    precip = np.where(precip < 0.2, 0.0, np.minimum(precip, 150.0))   # cap at extreme-day level
    precip_7d = np.minimum(np.maximum(precip_7d, precip), 400.0)

    mean_dry = 1 + 25 * d ** 2
    dry_days = np.where(precip >= 1.0, 0, rng.geometric(1 / mean_dry) - 1)
    # Long dry spells and big 7-day totals don't go together
    dry_days = np.where(precip_7d > 25, np.minimum(dry_days, 3), dry_days)
    dry_days = np.minimum(dry_days, 60)  # Kalimantan dry spells rarely exceed ~2 months

    wind_max = np.clip(8 + 14 * rng.random(n) + 6 * d + rng.normal(0, 2, n), 2, 45)

    # Fire-danger score (0..1+) from the weather
    s_temp = np.clip((temp_max - 28) / 9, 0, 1)
    s_rh = np.clip((85 - rh_min) / 55, 0, 1)
    s_p7 = np.exp(-precip_7d / 35)
    s_dry = np.clip(dry_days / 20, 0, 1)
    s_wind = np.clip((wind_max - 5) / 30, 0, 1)
    score = 0.27 * s_temp + 0.25 * s_rh + 0.20 * s_p7 + 0.18 * s_dry + 0.10 * s_wind
    score -= np.where(precip > 5, 0.12, 0) + np.where(precip > 20, 0.08, 0)

    # Active fires nearby (NASA FIRMS) — more likely the drier it is
    lam = 0.03 + 45 * np.clip(score, 0, None) ** 4
    hotspots = rng.poisson(lam)
    score += 0.18 * np.clip(np.log1p(hotspots) / np.log(30), 0, 1)

    score += rng.normal(0, 0.035, n)  # unmodelled local factors

    bins = [0.38, 0.53, 0.70]
    label = np.digitize(score, bins)

    df = pd.DataFrame({
        "temp_max": temp_max.round(1),
        "rh_min": rh_min.round(0),
        "precip": precip.round(1),
        "wind_max": wind_max.round(1),
        "precip_7d": precip_7d.round(1),
        "dry_days": dry_days.astype(int),
        "hotspots_25km": hotspots.astype(int),
        "risk": label.astype(int),
    })
    return df[FEATURES + ["risk"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "data" / "training_data_synthetic.csv"))
    a = ap.parse_args()
    df = generate(a.n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df)} rows to {a.out}")
    print(df["risk"].value_counts().sort_index())
