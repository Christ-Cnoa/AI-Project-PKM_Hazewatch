"""Shared definitions: model features and risk classes."""

# Order matters: the model is trained on columns in exactly this order.
FEATURES = [
    "temp_max",       # Suhu maksimum harian (°C)            - Open-Meteo
    "rh_min",         # Kelembapan relatif minimum (%)        - Open-Meteo
    "precip",         # Curah hujan harian (mm)               - Open-Meteo
    "wind_max",       # Kecepatan angin maksimum (km/jam)     - Open-Meteo
    "precip_7d",      # Akumulasi hujan 7 hari terakhir (mm)  - Open-Meteo (turunan)
    "dry_days",       # Jumlah hari kering berturut-turut (<1 mm) - Open-Meteo (turunan)
    "hotspots_25km",  # Jumlah titik panas radius 25 km, 48 jam terakhir - NASA FIRMS
]

FEATURE_INFO = {
    "temp_max": {"label": "Suhu maks", "unit": "°C"},
    "rh_min": {"label": "Kelembapan min", "unit": "%"},
    "precip": {"label": "Curah hujan", "unit": "mm"},
    "wind_max": {"label": "Angin maks", "unit": "km/jam"},
    "precip_7d": {"label": "Hujan 7 hari", "unit": "mm"},
    "dry_days": {"label": "Hari kering beruntun", "unit": "hari"},
    "hotspots_25km": {"label": "Titik panas ≤25 km", "unit": "titik"},
}

RISK_LEVELS = {
    0: {"name": "Rendah", "name_en": "Low", "color": "#22d39a"},
    1: {"name": "Sedang", "name_en": "Medium", "color": "#ffd23f"},
    2: {"name": "Tinggi", "name_en": "High", "color": "#ff7a1a"},
    3: {"name": "Siaga Darurat", "name_en": "Emergency", "color": "#ff2d55"},
}

HOTSPOT_RADIUS_KM = 25.0
