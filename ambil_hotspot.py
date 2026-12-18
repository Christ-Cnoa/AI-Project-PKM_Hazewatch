import os
import requests
import pandas as pd
from io import StringIO

key = os.environ["FIRMS_KEY"]
area = "113.42,-2.71,114.42,-1.71"   # west,south,east,north (sekitar Palangka Raya)

url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
       f"{key}/VIIRS_SNPP_SP/{area}/5/2026-08-01")

r = requests.get(url, timeout=60)
if not r.ok:
    print(r.status_code, r.text)
    raise SystemExit

hs = pd.read_csv(StringIO(r.text))
print(hs.shape)
print(hs.columns.tolist())
print(hs[["latitude", "longitude", "acq_date", "confidence"]].head())
print(hs["acq_date"].value_counts().sort_index())
print(hs["confidence"].value_counts())

cek = requests.get(f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{key}/VIIRS_SNPP_SP", timeout=60)
print(cek.text)