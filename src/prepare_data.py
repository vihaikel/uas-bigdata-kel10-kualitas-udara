"""Gabungkan semua sheet tahunan xlsx menjadi satu CSV mentah-gabungan.
Hanya konversi format (Spark tidak bisa membaca xlsx). Pembersihan (duplikat,
null, nilai tidak valid) dilakukan di Spark: src/02_preprocess_spark.py
"""
import sys
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw/AirQuality_Benowo_xv6vmsv.xlsx"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/processed/airquality_benowo_merged.csv"

RENAME = {  # (sama seperti sebelumnya)
    "Datetime_start": "timestamp", "AQI US": "aqi_us", "AQI CN": "aqi_cn",
    "PM2.5 (ug/m3)": "pm25", "PM10 (ug/m3)": "pm10", "PM1 (ug/m3)": "pm1",
    "CO2 (ppm)": "co2", "Temperature (Celsius)": "temp_c",
    "Temperature (Fahrenheit)": "temp_f", "Humidity (%)": "humidity",
}
COLS = ["timestamp", "aqi_us", "aqi_cn", "pm25", "pm10", "pm1", "co2", "temp_c", "temp_f", "humidity"]

sheets = pd.read_excel(SRC, sheet_name=None)
frames = []
for name, df in sheets.items():
    if not name.isdigit():
        continue
    df = df.rename(columns=RENAME).reindex(columns=COLS)
    frames.append(df)
    print(f"{name}: {len(df):>6} baris")

df = pd.concat(frames, ignore_index=True)
# konversi tipe saja; nilai tidak valid -> kosong, ditangani Spark
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df[COLS[1:]] = df[COLS[1:]].apply(pd.to_numeric, errors="coerce").astype("float64")

df.to_csv(OUT, index=False, date_format="%Y-%m-%d %H:%M:%S")
print(f"tersimpan: {OUT} ({len(df)} baris, belum dibersihkan)")