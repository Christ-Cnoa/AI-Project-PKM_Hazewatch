import requests
import pandas as pd

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
  "latitude": -2.21,
  "longitude": 113.92,
  "start_date": "2026-05-03",
  "end_date": "2026-10-31",
  "daily" : "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
  "timezone": "Asia/Jakarta",
}

r = requests.get(url, params = params, timeout=30)

if not r.ok:
  print(r.status_code, r.text)
  raise SystemExit
# r.raise_for_status()
df = pd.DataFrame(r.json()["daily"])

print(df.head())
print(df.shape)

df["time"] = pd.to_datetime(df["time"])
df["hujan_7hari"] = df["precipitation_sum"].rolling(7).sum()
df["hujan_30hari"] = df["precipitation_sum"].rolling(30).sum()

print("Hari hujan 0 mm: ", (df["precipitation_sum"] == 0).sum())
print(df[["time", "precipitation_sum", "hujan_7hari", "hujan_30hari"]].iloc[[0, 6, 29, 100]])
print(df.groupby(df["time"].dt.month)["precipitation_sum"].sum())

df = df.dropna().reset_index(drop=True)
print(df.shape)
print(df["time"].min(), df["time"].max())