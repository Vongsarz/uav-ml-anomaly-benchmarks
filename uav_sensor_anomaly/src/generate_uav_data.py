"""Gerçekçi çoklu uçuş İHA sensör telemetri ve anomali veri seti üreticisi.

Amaç:
    Dengesiz (%5 anomali) ve çoklu uçuş (flight_id) yapısına sahip İHA sensör
    verisi üretmek. Böylece:
    - Uçuş bazlı veri bölme (GroupShuffleSplit / StratifiedGroupKFold)
    - Dengesiz veri metrikleri (PR-AUC, F1, Recall, Precision)
    - Denetimsiz (IsolationForest, LOF, OneClassSVM) ve Denetimli
      (LogReg, SVM, RF, HistGBM, XGBoost) modellerin adil karşılaştırması
    gerçekçi biçimde yapılabilir.

Arıza tipleri:
    0 - normal: Normal uçuş rejimi
    1 - motor_degradation: Tek motorda itki/RPM kaybı + titreşim & akım artışı
    2 - gps_spoofing: GPS irtifa/hız verisinin barometre ve IMU'dan sapması
    3 - imu_drift: Jiroskop/ivmeölçer ekseninde sensör kayması (bias/spike)
    4 - battery_sag: Yük altında ani batarya gerilim düşüşü ve ısınma
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate_flight(
    flight_id: int,
    n_steps: int,
    rng: np.random.Generator,
    has_anomaly: bool = False,
    anomaly_type: str = "normal",
) -> pd.DataFrame:
    """Tek bir İHA uçuşuna ait sensör telemetri zaman adımlarını üretir."""
    t = np.arange(n_steps)

    # Uçuş profili: kalkış -> seyir -> hafif manevralar -> alçalma
    phase = t / max(n_steps - 1, 1)
    target_alt = 120.0 * np.sin(np.pi * phase) ** 0.65 + rng.uniform(-5, 5)
    target_alt = np.clip(target_alt, 2.0, None)

    wind_speed = np.clip(
        rng.normal(4.5, 1.8) + 1.2 * np.sin(2 * np.pi * phase * rng.uniform(1, 3)),
        0.0,
        15.0,
    )

    # Normal sensör değerleri (fiziksel olarak birbirine tutarlı)
    baro_alt = target_alt + rng.normal(0.0, 0.35, n_steps)
    gps_alt = target_alt + rng.normal(0.0, 0.65, n_steps)

    airspeed = np.clip(12.0 * np.sin(np.pi * phase) + 0.35 * wind_speed + rng.normal(0, 0.4, n_steps), 0.0, None)
    gps_speed = np.clip(airspeed - 0.25 * wind_speed + rng.normal(0, 0.35, n_steps), 0.0, None)

    # Dört motorlu (quadrotor) baz RPM ve yük
    base_rpm = 5200.0 + 18.0 * wind_speed + 6.5 * np.gradient(target_alt) * 10.0
    motor_rpm_1 = base_rpm + rng.normal(0, 45, n_steps)
    motor_rpm_2 = base_rpm + rng.normal(0, 45, n_steps)
    motor_rpm_3 = base_rpm + rng.normal(0, 45, n_steps)
    motor_rpm_4 = base_rpm + rng.normal(0, 45, n_steps)

    # IMU: ivmeölçer (m/s^2) ve jiroskop (deg/s)
    accel_x = rng.normal(0.0, 0.28, n_steps) + 0.04 * wind_speed
    accel_y = rng.normal(0.0, 0.28, n_steps)
    accel_z = 9.81 + rng.normal(0.0, 0.22, n_steps)

    gyro_roll = rng.normal(0.0, 1.1, n_steps)
    gyro_pitch = rng.normal(0.0, 1.1, n_steps)
    gyro_yaw = rng.normal(0.0, 1.4, n_steps)

    # Batarya: 6S LiPo (25.2V -> ~22.2V)
    battery_voltage = 25.0 - 2.3 * phase + rng.normal(0.0, 0.08, n_steps)
    battery_current = np.clip(
        18.0 + 0.0022 * (base_rpm - 5000.0) + 0.45 * wind_speed + rng.normal(0, 0.7, n_steps),
        5.0,
        None,
    )
    esc_temp_c = 38.0 + 14.0 * phase + 0.25 * (battery_current - 18.0) + rng.normal(0, 0.6, n_steps)
    vibration_rms = np.clip(0.8 + 0.00025 * (base_rpm - 5000.0) + rng.normal(0, 0.12, n_steps), 0.1, None)

    is_anomaly = np.zeros(n_steps, dtype=int)
    fault_label = np.full(n_steps, "normal", dtype=object)

    # Anomali enjeksiyonu (uçuşun belirli bir penceresinde arıza oluşur)
    if has_anomaly and anomaly_type != "normal":
        win_len = int(rng.integers(max(12, n_steps // 10), max(25, n_steps // 4)))
        start = int(rng.integers(int(n_steps * 0.15), max(int(n_steps * 0.15) + 1, n_steps - win_len - 5)))
        end = min(n_steps, start + win_len)
        idx = slice(start, end)
        severity = rng.uniform(0.7, 1.35)

        is_anomaly[idx] = 1
        fault_label[idx] = anomaly_type

        if anomaly_type == "motor_degradation":
            # Motor 1 RPM düşer, diğer motorlar dengelemek için yükselir, titreşim ve akım artar
            motor_rpm_1[idx] -= rng.uniform(420, 780) * severity
            motor_rpm_2[idx] += rng.uniform(160, 320) * severity
            motor_rpm_3[idx] += rng.uniform(160, 320) * severity
            vibration_rms[idx] += rng.uniform(0.9, 1.9) * severity
            gyro_roll[idx] += rng.normal(3.8 * severity, 1.5, end - start)
            battery_current[idx] += rng.uniform(3.5, 7.0) * severity
            esc_temp_c[idx] += rng.uniform(4.0, 9.5) * severity

        elif anomaly_type == "gps_spoofing":
            # GPS irtifa ve hız verisi barometre ve hava hızından tutarsız biçimde sapar
            ramp = np.linspace(0.3, 1.0, end - start)
            gps_alt[idx] += ramp * rng.choice([-1, 1]) * rng.uniform(7.5, 16.0) * severity
            gps_speed[idx] += ramp * rng.choice([-1, 1]) * rng.uniform(3.2, 6.5) * severity

        elif anomaly_type == "imu_drift":
            # Jiroskop ve ivmeölçerde fiziksel olmayan eksen kayması / gürültü
            gyro_pitch[idx] += rng.choice([-1, 1]) * rng.uniform(4.5, 9.5) * severity + rng.normal(0, 1.2, end - start)
            gyro_yaw[idx] += rng.normal(0, 3.8 * severity, end - start)
            accel_x[idx] += rng.normal(1.6 * severity, 0.7, end - start)
            accel_z[idx] += rng.normal(0.0, 1.1 * severity, end - start)

        elif anomaly_type == "battery_sag":
            # Yük altında ani gerilim çökmesi ve ESC/batarya ısınması
            sag = np.linspace(0.4, 1.0, end - start) * rng.uniform(1.6, 3.2) * severity
            battery_voltage[idx] -= sag
            battery_current[idx] += rng.uniform(4.0, 8.5) * severity
            esc_temp_c[idx] += rng.uniform(6.0, 12.0) * severity

    return pd.DataFrame(
        {
            "flight_id": flight_id,
            "step": t,
            "baro_alt_m": baro_alt,
            "gps_alt_m": gps_alt,
            "airspeed_ms": airspeed,
            "gps_speed_ms": gps_speed,
            "wind_speed_ms": wind_speed,
            "motor_rpm_1": motor_rpm_1,
            "motor_rpm_2": motor_rpm_2,
            "motor_rpm_3": motor_rpm_3,
            "motor_rpm_4": motor_rpm_4,
            "accel_x_ms2": accel_x,
            "accel_y_ms2": accel_y,
            "accel_z_ms2": accel_z,
            "gyro_roll_dps": gyro_roll,
            "gyro_pitch_dps": gyro_pitch,
            "gyro_yaw_dps": gyro_yaw,
            "battery_voltage_v": battery_voltage,
            "battery_current_a": battery_current,
            "esc_temp_c": esc_temp_c,
            "vibration_rms": vibration_rms,
            "is_anomaly": is_anomaly,
            "fault_type": fault_label,
        }
    )


def generate_dataset(
    n_flights: int = 80,
    steps_per_flight: int = 180,
    anomaly_flight_ratio: float = 0.30,
    seed: int = 42,
) -> pd.DataFrame:
    """Çoklu uçuşlardan oluşan dengesiz (~%5 anomali) İHA sensör veri setini üretir."""
    rng = np.random.default_rng(seed)
    fault_types = ["motor_degradation", "gps_spoofing", "imu_drift", "battery_sag"]

    n_anom_flights = int(round(n_flights * anomaly_flight_ratio))
    anom_flight_ids = set(rng.choice(np.arange(1, n_flights + 1), size=n_anom_flights, replace=False))

    flights = []
    fault_idx = 0
    for fid in range(1, n_flights + 1):
        if fid in anom_flight_ids:
            ftype = fault_types[fault_idx % len(fault_types)]
            fault_idx += 1
            df_f = simulate_flight(fid, steps_per_flight, rng, has_anomaly=True, anomaly_type=ftype)
        else:
            df_f = simulate_flight(fid, steps_per_flight, rng, has_anomaly=False, anomaly_type="normal")
        flights.append(df_f)

    return pd.concat(flights, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="İHA sensör anomali veri seti üreticisi")
    parser.add_argument("--flights", type=int, default=80, help="Toplam uçuş sayısı")
    parser.add_argument("--steps", type=int, default=180, help="Her uçuşun adım sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "uav_telemetry.csv",
        help="Çıktı CSV dosya yolu",
    )
    args = parser.parse_args()

    df = generate_dataset(n_flights=args.flights, steps_per_flight=args.steps, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    anom_rate = df["is_anomaly"].mean() * 100
    print(f"Veri seti oluşturuldu: {args.output}")
    print(f"Toplam satır: {len(df):,} | Uçuş sayısı: {df['flight_id'].nunique()} | Anomali oranı: %{anom_rate:.2f}")
    print("\nArıza tipi dağılımı:")
    print(df["fault_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
