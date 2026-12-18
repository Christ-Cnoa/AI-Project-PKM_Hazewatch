import os
import time
import requests
import pandas as pd
from io import StringIO

key = os.environ["FIRMS_KEY"]
area = "113.42,-2.71,114.42,-1.71"
sumber = "VIIRS_NOAA20_SP"

awal = pd.Timestamp("2026-06-01")
akhir = pd.Timestamp("2026-09-30")

potongan = []
tgl = awal
while tgl <= akhir:
    n = min(5, (akhir - tgl).days + 1)   # hari tersisa, maksimal 5
    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{key}/{sumber}/{area}/{n}/{tgl.date()}")
    r = requests.get(url, timeout=60)
    if not r.ok:
        print(tgl.date(), r.status_code, r.text)
        raise SystemExit
    potongan.append(pd.read_csv(StringIO(r.text)))
    tgl += pd.Timedelta(days=n)
    time.sleep(0.5)

hs = pd.concat(potongan, ignore_index=True)
hs.to_csv("hotspot_noaa20.csv", index=False)

semua = pd.date_range(awal, akhir).strftime("%Y-%m-%d")
per_hari = hs.groupby("acq_date").size().reindex(semua, fill_value=0)

print("Total deteksi:", len(hs))
print("Hari dengan 0 deteksi:", (per_hari == 0).sum())
print(per_hari[per_hari == 0])