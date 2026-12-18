import os
import time
import requests
import pandas as pd
from io import StringIO

key = os.environ["FIRMS_KEY"]
area = "113.42,-2.71,114.42,-1.71"

for tgl in pd.date_range("2026-08-01", "2026-08-10"):
    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{key}/VIIRS_SNPP_SP/{area}/1/{tgl.date()}")
    r = requests.get(url, timeout=60)
    if not r.ok:
        print(tgl.date(), "ERROR", r.status_code, r.text)
        continue
    d = pd.read_csv(StringIO(r.text))
    print(tgl.date(), len(d))
    time.sleep(0.5)   # jeda singkat supaya tidak membanjiri server