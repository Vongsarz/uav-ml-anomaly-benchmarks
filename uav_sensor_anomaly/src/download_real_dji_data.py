"""Gerçek DJI İHA Uçuş Telemetrisi + Spoofing Veri Seti İndiricisi.

Kaynak:
    https://github.com/lazy-universe/drone-telemetry-unsupervised
    - Gerçek DJI uçuş kayıtları (Inspire 1/2, Mavic Pro/Air/2, Matrice 210/600, Phantom 3/4)
    - 5 zorluk seviyesinde spoofing/anomali uçuşları (baseline, easy, geometry, medium, hard)

Bu script seçilen gerçek ve anomalili uçuş CSV dosyalarını GitHub'dan indirir,
farklı sütun adlarını tek bir şemada birleştirir ve
`uav_sensor_anomaly/data/real_uav_telemetry.csv` dosyasına kaydeder.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import urllib.request
from pathlib import Path

import pandas as pd

RAW_BASE = "https://raw.githubusercontent.com/lazy-universe/drone-telemetry-unsupervised/main/"

# Farklı gerçek DJI modellerinden dengeli bir alt küme (20 gerçek uçuş)
GENUINE_FILES = [
    "dataset/genuine_dji_flights/consistent_dataset/test_flight_01_dji_inspire_2.csv",
    "dataset/genuine_dji_flights/consistent_dataset/test_flight_03_dji_inspire_1.csv",
    "dataset/genuine_dji_flights/consistent_dataset/test_flight_04_dji_inspire_2.csv",
    "dataset/genuine_dji_flights/consistent_dataset/test_flight_05_dji_inspire_2.csv",
    "dataset/genuine_dji_flights/consistent_dataset/test_flight_06_dji_inspire_1.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_02_dji_mavic_pro.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_05_dji_matrice_210.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_09_dji_matrice_210.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_11_dji_matrice_210.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_14_dji_matrice_210.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_16_dji_phantom_4.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_17_dji_phantom_4.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_19_dji_phantom_3.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_20_dji_mavic_pro.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_22_dji_mavic_pro.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_28_dji_mavic_air.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_30_dji_phantom_4_pro_v2.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_39_dji_matrice_600.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_41_dji_mavic_2.csv",
    "dataset/genuine_dji_flights/consistent_dataset/train_flight_42_dji_mavic_2.csv",
]

# 5 zorluk seviyesinden 4'er adet = 20 anomalili/spoofed uçuş
SPOOFED_FILES = [
    f"dataset/spoofed_flights/{tier}_flight_{i}.csv"
    for tier in ["baseline", "easy", "geometry", "medium", "hard"]
    for i in range(1, 5)
]

COLUMN_RENAME_MAP = {
    "speed_horizontal": "ground_speed",
    "speed_vertical": "vertical_speed",
    "direction": "course",
}

STANDARD_COLS = [
    "timestamp",
    "latitude",
    "longitude",
    "altitude",
    "height",
    "ground_speed",
    "vertical_speed",
    "course",
]


def fetch_csv(rel_path: str, timeout: int = 25) -> pd.DataFrame:
    """GitHub ham (raw) URL'inden tek bir CSV dosyasını indirir ve şemasını normalize eder."""
    url = RAW_BASE + rel_path
    req = urllib.request.Request(url, headers={"User-Agent": "uav-anomaly-ml-study"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df = df.rename(columns=COLUMN_RENAME_MAP)

    # Eksik sütun varsa kontrol et
    missing = [c for c in STANDARD_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{rel_path} dosyasında eksik sütunlar: {missing}")

    df = df[STANDARD_COLS].copy()
    for c in STANDARD_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp", "latitude", "longitude"]).sort_values("timestamp").reset_index(drop=True)
    return df


def download_all(output_path: Path) -> pd.DataFrame:
    """Tüm gerçek ve anomalili uçuşları paralel olarak indirir, birleştirir ve kaydeder."""
    tasks: list[tuple[int, str, int, str]] = []
    fid = 1
    for rel in GENUINE_FILES:
        tasks.append((fid, rel, 0, "genuine_dji"))
        fid += 1
    for rel in SPOOFED_FILES:
        tier = Path(rel).stem.split("_")[0]
        tasks.append((fid, rel, 1, f"spoof_{tier}"))
        fid += 1

    print(f"Toplam {len(tasks)} gerçek/spoofing uçuş dosyası paralel indiriliyor...", flush=True)

    def _worker(item: tuple[int, str, int, str]) -> pd.DataFrame | None:
        flight_id, rel, is_anom, cat = item
        for attempt in range(2):
            try:
                df_f = fetch_csv(rel, timeout=15)
                df_f["flight_id"] = flight_id
                df_f["source_file"] = Path(rel).name
                df_f["is_anomaly"] = is_anom
                df_f["category"] = cat
                return df_f
            except Exception as exc:
                if attempt == 1:
                    print(f"  [ATLANDI] {Path(rel).name}: {exc}", flush=True)
        return None

    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_worker, item) for item in tasks]
        done_count = 0
        for fut in as_completed(futures):
            res = fut.result()
            done_count += 1
            if res is not None:
                frames.append(res)
            if done_count % 10 == 0 or done_count == len(tasks):
                print(f"  İndirme ilerlemesi: {done_count}/{len(tasks)} (başarılı: {len(frames)})", flush=True)

    if not frames:
        raise RuntimeError("Hiçbir uçuş dosyası indirilemedi.")

    full_df = pd.concat(frames, ignore_index=True).sort_values(["flight_id", "timestamp"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_path, index=False)

    print(f"\nKaydedildi: {output_path}", flush=True)
    print(f"Toplam ham satır: {len(full_df):,} | Uçuş sayısı: {full_df['flight_id'].nunique()}", flush=True)
    print("\nKategori bazlı uçuş ve satır sayıları:", flush=True)
    summary = full_df.groupby("category").agg(ucus=("flight_id", "nunique"), satir=("timestamp", "count"))
    print(summary.to_string(), flush=True)
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerçek DJI İHA telemetri veri seti indiricisi")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "real_uav_telemetry.csv",
        help="Çıktı CSV dosya yolu",
    )
    args = parser.parse_args()
    download_all(args.output)


if __name__ == "__main__":
    main()
