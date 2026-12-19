# HazeWatch AI

Early-warning web app for **peatland fire vulnerability in Kalimantan**, built as described in the PKM-AI paper
*"HazeWatch AI: Pemetaan dan Prediksi Dini Kerentanan Kebakaran Lahan Gambut Kalimantan Menggunakan Algoritma
Random Forest Berbasis Integrasi Data Satelit NASA FIRMS dan Open-Meteo API"*.

- **Model:** Random Forest Classifier (scikit-learn), 80:20 train-test split, 4 classes:
  0 Rendah · 1 Sedang · 2 Tinggi · 3 Siaga Darurat
- **Data:** Open-Meteo API (temperature, humidity, rainfall, wind) + NASA FIRMS API (VIIRS/MODIS hotspots)
- **Backend:** FastAPI REST API, model saved as `.pkl`
- **Frontend:** HTML, CSS, JavaScript + Leaflet.js interactive map

Full technical documentation (Bahasa Indonesia): [`docs/DOKUMENTASI.md`](docs/DOKUMENTASI.md)

## Quick start

Requires Python 3.10+.

**Windows:** double-click `run.bat`  **macOS / Linux:** `./run.sh`

Or by hand:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # macOS/Linux: cp .env.example .env
uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000**.

### NASA FIRMS key (free)
Live satellite hotspots need a MAP_KEY: request one at
https://firms.modaps.eosdis.nasa.gov/api/map_key/ and put it in `.env` as `FIRMS_MAP_KEY=...`.
Open-Meteo needs no key.

If an API can't be reached (no key, no internet), the app keeps working with **demo data**. The chips in the
top bar show `live` or `demo` for weather and hotspots, so you always know which one you're looking at.

## What the dashboard does

| Tab / control | Function |
|---|---|
| Map | Risk grid over Kalimantan (0.6° cells) + NASA FIRMS hotspots of the last 48 h |
| Day slider | Risk map for today and up to 6 days ahead (Open-Meteo forecast) |
| **Lokasi** | Click anywhere: today's risk, class probabilities, weather conditions, 7-day forecast, recommendation |
| **Ringkasan** | Count of cells per risk level, most vulnerable areas, hotspot total |
| **Simulasi** | What-if sliders: change weather/hotspots and see the model's prediction live |
| **Model** | Accuracy, F1, feature importance, confusion matrix |

Deep links: `/?lat=-2.21&lon=113.92` opens a location, `/?tab=model` opens a tab.

## Model features

| Feature | Source | Meaning |
|---|---|---|
| `temp_max` | Open-Meteo | Daily max temperature (°C) |
| `rh_min` | Open-Meteo | Daily min relative humidity (%) |
| `precip` | Open-Meteo | Daily rainfall (mm) |
| `wind_max` | Open-Meteo | Daily max wind speed (km/h) |
| `precip_7d` | Open-Meteo (derived) | Rain over the last 7 days (mm) — peat dryness |
| `dry_days` | Open-Meteo (derived) | Consecutive days with < 1 mm rain |
| `hotspots_25km` | NASA FIRMS | Hotspots within 25 km in the last 48 h |

The paper lists the four weather variables + hotspots. `precip_7d` and `dry_days` come from the same Open-Meteo
rainfall data and capture how dry the peat has become, which a single day's rain can't show.

## Training data — important

The included model (`models/hazewatch_rf.pkl`) is trained on **synthetic data** (`ml/synthetic_data.py`):
weather sampled around Kalimantan's wet/dry-season climate, labelled with a fire-danger rule.
This makes the app work out of the box, but its **~90% accuracy is on simulated data, not real fires**.

For the research results, build a real dataset and retrain:

```bash
# needs FIRMS_MAP_KEY in .env; downloads weather + hotspots for 2019-2023 (takes a while)
python -m ml.build_real_dataset --start 2019-01-01 --end 2023-12-31
# quicker first test:  --start 2023-07-01 --end 2023-10-31 --step 1.0

python -m ml.train_model --split time   # uses data/training_data_real.csv; tests on the newest 20% of days
```

Real labels: number of hotspots within 25 km in the **next 3 days** →
0 = Rendah, 1–2 = Sedang, 3–9 = Tinggi, ≥10 = Siaga Darurat (change with `--thresholds`, `--horizon`).
Real data is very imbalanced (most days have no fire), so report **F1-macro** and the per-class
recall from `models/metrics.json`, not only accuracy.

If your scikit-learn version differs from the one used to save the `.pkl`, the backend retrains the model
automatically at start-up (about 10 seconds).

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/status` | Model summary, data-source status |
| GET | `/api/predict?lat=&lon=` | Risk today + 6-day forecast for one location |
| GET | `/api/risk-grid?day=0..6` | Risk for every grid cell over Kalimantan |
| GET | `/api/hotspots?days=1..5` | NASA FIRMS hotspots in Kalimantan |
| POST | `/api/predict/manual` | Prediction from your own values (JSON with the 7 features) |
| GET | `/api/model` | Full training metrics |

Interactive docs: http://127.0.0.1:8000/docs

## Project structure

```
hazewatch-ai/
├── backend/
│   ├── main.py          FastAPI app + routes, serves the frontend
│   ├── predictor.py     loads the .pkl model, makes predictions
│   ├── sources.py       Open-Meteo + NASA FIRMS clients (with demo fallback)
│   ├── geo.py           Kalimantan outline, grid, distances
│   └── features.py      feature list + risk classes
├── ml/
│   ├── synthetic_data.py      synthetic training data
│   ├── build_real_dataset.py  real dataset from Open-Meteo archive + FIRMS archive
│   └── train_model.py         Random Forest training + evaluation
├── models/              hazewatch_rf.pkl, metrics.json
├── data/                training CSVs
├── frontend/            index.html, style.css, app.js, vendor/leaflet
├── requirements.txt, .env.example, run.bat, run.sh
```

## Notes
- Forecast days use the Open-Meteo forecast; the hotspot count for future days is assumed to stay the same as today.
- The Kalimantan outline is simplified (±10–30 km) and only used to place the grid.
- Data credits: Open-Meteo (CC BY 4.0), NASA FIRMS (LANCE/EOSDIS), map © OpenStreetMap / CARTO.
