"""İHA sensör verileri için alana özgü (domain-specific) özellik mühendisliği.

Ham sensör ölçümlerinden fiziksel tutarlılık (redundancy/cross-check) özellikleri
üretilir. Bu özellikler özellikle GPS spoofing, motor dengesizliği ve batarya
çökmesi gibi arızalarda modellerin ayırt ediciliğini ciddi oranda artırır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_SENSOR_COLS = [
    "baro_alt_m",
    "gps_alt_m",
    "airspeed_ms",
    "gps_speed_ms",
    "wind_speed_ms",
    "motor_rpm_1",
    "motor_rpm_2",
    "motor_rpm_3",
    "motor_rpm_4",
    "accel_x_ms2",
    "accel_y_ms2",
    "accel_z_ms2",
    "gyro_roll_dps",
    "gyro_pitch_dps",
    "gyro_yaw_dps",
    "battery_voltage_v",
    "battery_current_a",
    "esc_temp_c",
    "vibration_rms",
]

ENGINEERED_COLS = [
    "alt_diff_gps_baro",
    "speed_diff_gps_air",
    "motor_rpm_mean",
    "motor_rpm_std",
    "motor_rpm_range",
    "accel_magnitude",
    "gyro_magnitude",
    "power_watts",
    "temp_per_amp",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ham İHA telemetrisine fiziksel çapraz kontrol özellikleri ekler."""
    out = df.copy()

    # 1. Sensör çapraz kontrolü (GPS vs Barometre / Hava Hızı)
    out["alt_diff_gps_baro"] = np.abs(out["gps_alt_m"] - out["baro_alt_m"])
    out["speed_diff_gps_air"] = np.abs(out["gps_speed_ms"] - out["airspeed_ms"])

    # 2. Motor simetrisi ve dengesizliği
    rpm_cols = ["motor_rpm_1", "motor_rpm_2", "motor_rpm_3", "motor_rpm_4"]
    rpm_vals = out[rpm_cols].to_numpy()
    out["motor_rpm_mean"] = rpm_vals.mean(axis=1)
    out["motor_rpm_std"] = rpm_vals.std(axis=1)
    out["motor_rpm_range"] = rpm_vals.max(axis=1) - rpm_vals.min(axis=1)

    # 3. IMU bileşke büyüklükleri
    out["accel_magnitude"] = np.sqrt(
        out["accel_x_ms2"] ** 2 + out["accel_y_ms2"] ** 2 + out["accel_z_ms2"] ** 2
    )
    out["gyro_magnitude"] = np.sqrt(
        out["gyro_roll_dps"] ** 2 + out["gyro_pitch_dps"] ** 2 + out["gyro_yaw_dps"] ** 2
    )

    # 4. Güç ve termal verimlilik
    out["power_watts"] = out["battery_voltage_v"] * out["battery_current_a"]
    out["temp_per_amp"] = out["esc_temp_c"] / np.clip(out["battery_current_a"], 1.0, None)

    return out


def get_feature_columns(include_engineered: bool = True) -> list[str]:
    """Model eğitiminde kullanılacak özellik listesini döndürür."""
    if include_engineered:
        return RAW_SENSOR_COLS + ENGINEERED_COLS
    return list(RAW_SENSOR_COLS)
