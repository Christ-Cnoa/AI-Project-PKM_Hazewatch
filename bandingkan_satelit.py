import os
import time
import requests
import pandas as pd
from io import StringIO

key = os.environ["FIRMS_KEY"]
area = "113.42,-2.71,114.42,-1.71"
sumber = ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "MODIS_SP"]

hasil = {}

for s in sumber:
  kolom = {}
  for tgl in pd.date_range("2026-08-01", "2026-08-10"):
    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{key}/{s}/{area}/1/{tgl.date()}")
    r = requests.get(url, timeout=60)
    if not r.ok:
      print(s, tgl.date(), "ERROR", r.status_code, r.text)
      kolom[str(tgl.date())] = None
      continue
    kolom[str(tgl.date())] = len(pd.read_csv(StringIO(r.text)))
    time.sleep(0.5)
  hasil[s] = kolom
print(pd.DataFrame(hasil))