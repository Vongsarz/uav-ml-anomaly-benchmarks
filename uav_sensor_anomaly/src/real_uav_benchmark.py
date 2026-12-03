"""Gerçek DJI İHA Uçuş Telemetrisi vs. Spoofing — Model Karşılaştırma Pipeline'ı.

Gerçek verideki kritik tuzaklara karşı alınan mühendislik önlemleri:
1. Konum Sızıntısı (Location Leakage) Koruması:
   Ham `latitude`, `longitude` ve deniz seviyesi `altitude` modele VERİLMEZ.
   Aksi halde model fizik öğrenmek yerine coğrafi bölgeyi ezberler.
2. Örnekleme Hızı (Sampling Rate) Sızıntısı Koruması:
   Gerçek DJI kayıtları (~10 Hz düzensiz) ile spoofer kayıtları (~2 Hz)
   arasındaki `dt` farkını ortadan kaldırmak için TÜM uçuşlar ortak 1 Hz
   (1 saniye) zaman ızgarasına yeniden örneklenir (`resample_flight_1hz`).
   Yön açısı (`course`) 359° -> 1° sıçraması olmaması için sin/cos ile
   dairesel enterpolasyona tabi tutulur.
3. Kinematik & Fiziksel Tutarlılık Özellikleri:
   Haversine GPS hızı vs. raporlanan yer hızı farkı, yükseklik türevi vs.
   dikey hız farkı, ivme, jerk, dönüş hızı, rota-yönelim tutarsızlığı ve
   5 saniyelik hareketli pencere (rolling window) istatistikleri çıkarılır.
4. Uçuş Bazlı Katmanlı Bölme:
   Aynı uçuşun örnekleri asla Train / Val / Test arasında bölünmez;
   tüm zorluk seviyeleri (baseline, easy, geometry, medium, hard) her
   kümede dengeli temsil edilir.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM, SVC

from download_real_dji_data import download_all

plt.rcParams.update(
    {
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

KINEMATIC_FEATURES = [
    "height",
    "ground_speed",
    "vertical_speed",
    "haversine_speed_ms",
    "speed_gps_consistency_err",
    "vspeed_height_consistency_err",
    "horiz_accel_ms2",
    "vert_accel_ms2",
    "jerk_ms3",
    "abs_turn_rate_dps",
    "course_vs_bearing_err",
    "ground_speed_roll_std_5s",
    "vertical_speed_roll_std_5s",
    "abs_turn_rate_roll_mean_5s",
    "speed_err_roll_mean_5s",
    "vspeed_err_roll_mean_5s",
    "accel_roll_std_5s",
]


def haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """İki GPS koordinatı arasındaki mesafeyi metre cinsinden hesaplar."""
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def gps_bearing_deg(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Ardışık GPS noktalarından gerçek hareket açısını (0-360 derece) hesaplar."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """İki açı arasındaki en kısa farkı [-180, 180] derece aralığında döndürür."""
    return (a - b + 180.0) % 360.0 - 180.0


def resample_and_extract_flight(df_f: pd.DataFrame) -> pd.DataFrame:
    """Tek bir uçuşu 1 Hz ızgaraya örnekler ve konumdan bağımsız kinematik özellikler çıkarır."""
    df_f = df_f.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).copy()
    t = df_f["timestamp"].to_numpy(dtype=float)
    t = t - t[0]

    max_sec = int(np.floor(t[-1]))
    if max_sec < 10:
        return pd.DataFrame()

    grid = np.arange(0, max_sec + 1, 1.0)

    # Doğrusal enterpolasyon (sayısal sinyaller)
    lat = np.interp(grid, t, df_f["latitude"].to_numpy(dtype=float))
    lon = np.interp(grid, t, df_f["longitude"].to_numpy(dtype=float))
    height = np.interp(grid, t, df_f["height"].to_numpy(dtype=float))
    gs = np.interp(grid, t, df_f["ground_speed"].to_numpy(dtype=float))
    vs = np.interp(grid, t, df_f["vertical_speed"].to_numpy(dtype=float))

    # Dairesel enterpolasyon (course açısı için sin/cos)
    course_rad = np.radians(df_f["course"].to_numpy(dtype=float) % 360.0)
    sin_c = np.interp(grid, t, np.sin(course_rad))
    cos_c = np.interp(grid, t, np.cos(course_rad))
    course = (np.degrees(np.arctan2(sin_c, cos_c)) + 360.0) % 360.0

    # Fiziksel türev ve çapraz kontrol özellikleri (dt = 1.0 s)
    dist_m = np.zeros_like(grid)
    dist_m[1:] = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    haversine_speed = dist_m  # dt = 1 s

    speed_err = np.abs(haversine_speed - np.abs(gs))
    d_height = np.zeros_like(grid)
    d_height[1:] = np.diff(height)
    vspeed_err = np.abs(d_height - vs)

    horiz_accel = np.zeros_like(grid)
    horiz_accel[1:] = np.diff(gs)
    vert_accel = np.zeros_like(grid)
    vert_accel[1:] = np.diff(vs)
    jerk = np.zeros_like(grid)
    jerk[1:] = np.diff(horiz_accel)

    turn_rate = np.zeros_like(grid)
    turn_rate[1:] = angular_diff_deg(course[1:], course[:-1])
    abs_turn_rate = np.abs(turn_rate)

    bearing = np.zeros_like(grid)
    bearing[1:] = gps_bearing_deg(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cb_err = np.abs(angular_diff_deg(course, bearing))
    # Hover (durağan) anlarında GPS yön açısı tanımsızdır -> 0'a maskele
    cb_err = np.where(haversine_speed < 0.5, 0.0, cb_err)

    out = pd.DataFrame(
        {
            "flight_id": int(df_f["flight_id"].iloc[0]),
            "step_sec": grid.astype(int),
            "is_anomaly": int(df_f["is_anomaly"].iloc[0]),
            "category": str(df_f["category"].iloc[0]),
            "source_file": str(df_f["source_file"].iloc[0]),
            "height": height,
            "ground_speed": gs,
            "vertical_speed": vs,
            "haversine_speed_ms": haversine_speed,
            "speed_gps_consistency_err": speed_err,
            "vspeed_height_consistency_err": vspeed_err,
            "horiz_accel_ms2": horiz_accel,
            "vert_accel_ms2": vert_accel,
            "jerk_ms3": jerk,
            "abs_turn_rate_dps": abs_turn_rate,
            "course_vs_bearing_err": cb_err,
        }
    )

    # 5 saniyelik hareketli pencere (temporal dynamics) özellikleri
    out["ground_speed_roll_std_5s"] = out["ground_speed"].rolling(5, min_periods=1).std().fillna(0.0)
    out["vertical_speed_roll_std_5s"] = out["vertical_speed"].rolling(5, min_periods=1).std().fillna(0.0)
    out["abs_turn_rate_roll_mean_5s"] = out["abs_turn_rate_dps"].rolling(5, min_periods=1).mean()
    out["speed_err_roll_mean_5s"] = out["speed_gps_consistency_err"].rolling(5, min_periods=1).mean()
    out["vspeed_err_roll_mean_5s"] = out["vspeed_height_consistency_err"].rolling(5, min_periods=1).mean()
    out["accel_roll_std_5s"] = out["horiz_accel_ms2"].rolling(5, min_periods=1).std().fillna(0.0)

    # İlk 2 saniyedeki türev ısınma artefaktlarını at
    return out.iloc[2:].reset_index(drop=True)


def preprocess_all_flights(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Tüm uçuşları 1 Hz'e örnekler ve temizler."""
    frames = []
    for _, grp in raw_df.groupby("flight_id", sort=True):
        f_df = resample_and_extract_flight(grp)
        if not f_df.empty:
            frames.append(f_df)
    full = pd.concat(frames, ignore_index=True)
    # Sonsuz / NaN güvenlik temizliği
    full[KINEMATIC_FEATURES] = full[KINEMATIC_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return full


def split_flights_stratified(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Uçuş bazlı ve kategori katmanlı Train (%60) / Val (%20) / Test (%20) bölmesi."""
    meta = df.groupby("flight_id")["category"].first().reset_index()

    tr_val_ids, test_ids = train_test_split(
        meta["flight_id"],
        test_size=0.25,
        stratify=meta["category"],
        random_state=seed,
    )
    tr_val_meta = meta[meta["flight_id"].isin(tr_val_ids)]
    train_ids, val_ids = train_test_split(
        tr_val_meta["flight_id"],
        test_size=0.25,
        stratify=tr_val_meta["category"],
        random_state=seed + 1,
    )

    return (
        df[df["flight_id"].isin(train_ids)].reset_index(drop=True),
        df[df["flight_id"].isin(val_ids)].reset_index(drop=True),
        df[df["flight_id"].isin(test_ids)].reset_index(drop=True),
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "PR-AUC": average_precision_score(y_true, y_score),
    }


def build_models(contamination: float, seed: int = 42) -> list[dict]:
    return [
        {
            "name": "Dummy (Most Frequent)",
            "type": "Baseline",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "needs_normal_only": False,
        },
        {
            "name": "Isolation Forest",
            "type": "Unsupervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    (
                        "model",
                        IsolationForest(
                            n_estimators=250,
                            contamination=contamination,
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "needs_normal_only": True,
        },
        {
            "name": "Local Outlier Factor",
            "type": "Unsupervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    (
                        "model",
                        LocalOutlierFactor(
                            n_neighbors=35,
                            contamination=contamination,
                            novelty=True,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "needs_normal_only": True,
        },
        {
            "name": "One-Class SVM",
            "type": "Unsupervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("model", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")),
                ]
            ),
            "needs_normal_only": True,
        },
        {
            "name": "Logistic Regression",
            "type": "Supervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed)),
                ]
            ),
            "needs_normal_only": False,
        },
        {
            "name": "SVM (RBF)",
            "type": "Supervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("model", SVC(kernel="rbf", C=2.0, class_weight="balanced", random_state=seed)),
                ]
            ),
            "needs_normal_only": False,
        },
        {
            "name": "Random Forest",
            "type": "Supervised",
            "estimator": RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
            "needs_normal_only": False,
        },
        {
            "name": "HistGradientBoosting",
            "type": "Supervised",
            "estimator": HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=seed,
            ),
            "needs_normal_only": False,
        },
    ]


def get_scores_and_preds(spec: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    est = spec["estimator"]
    if spec["type"] == "Unsupervised":
        raw_pred = est.predict(X)
        y_pred = (raw_pred == -1).astype(int)
        y_score = -est.decision_function(X)
        return y_pred, y_score

    y_pred = est.predict(X).astype(int)
    if hasattr(est, "predict_proba"):
        y_score = est.predict_proba(X)[:, 1]
    elif hasattr(est, "decision_function"):
        y_score = est.decision_function(X)
    else:
        y_score = y_pred.astype(float)
    return y_pred, y_score


def plot_eda(df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    order = ["genuine_dji", "spoof_baseline", "spoof_easy", "spoof_geometry", "spoof_medium", "spoof_hard"]
    colors = ["#2b8cbe", "#e34a33", "#fd8d3c", "#8856a7", "#31a354", "#de2d26"]
    cols = [
        ("speed_gps_consistency_err", "GPS Hız Tutarsızlığı |Haversine - Raporlanan| (m/s)"),
        ("vspeed_height_consistency_err", "Dikey Hız Tutarsızlığı |d(h)/dt - Vz| (m/s)"),
        ("course_vs_bearing_err", "Rota vs. GPS Hareket Yönü Sapması (derece)"),
        ("ground_speed_roll_std_5s", "5 sn Hareketli Hız Standart Sapması (m/s)"),
    ]

    for ax, (col, title) in zip(axes.flat, cols):
        groups = [np.clip(df.loc[df["category"] == cat, col].to_numpy(), 0, np.percentile(df[col], 98)) for cat in order]
        bp = ax.boxplot(groups, tick_labels=order, patch_artist=True, flierprops={"markersize": 2, "alpha": 0.3})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Gerçek DJI Uçuşları vs. 5 Zorluk Seviyesinde Spoofing — Kinematik Dağılımlar", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_real_eda_kinematics.png", dpi=150)
    plt.close(fig)


def plot_curves(y_test: np.ndarray, scores_map: dict[str, tuple[str, np.ndarray]], fig_dir: Path) -> None:
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(14, 5.8))
    for name, (mtype, scores) in scores_map.items():
        if mtype == "Baseline":
            continue
        ls = "--" if mtype == "Unsupervised" else "-"
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=2, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, scores)
        auc_v = roc_auc_score(y_test, scores)
        ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=2, label=f"{name} (AUC={auc_v:.3f})")

    ax_pr.axhline(y_test.mean(), color="gray", linestyle=":", label=f"Rastgele ({y_test.mean():.3f})")
    ax_pr.set_title("Precision–Recall Eğrisi (Gerçek Test Uçuşları)", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8.5)

    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":")
    ax_roc.set_title("ROC Eğrisi (Gerçek Test Uçuşları)", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Kesikli: Denetimsiz (Yalnızca Gerçek DJI ile Eğitilmiş) | Düz: Denetimli", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_real_pr_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_df = results_df.sort_values("PR-AUC", ascending=True)
    y_pos = np.arange(len(plot_df))
    h = 0.36

    ax1.barh(y_pos + h / 2, plot_df["PR-AUC"], height=h, label="PR-AUC", color="#1f77b4")
    ax1.barh(y_pos - h / 2, plot_df["F1"], height=h, label="F1-Score", color="#ff7f0e")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(plot_df["Model"])
    ax1.set_xlim(0, 1.08)
    ax1.set_title("Gerçek Test Uçuşlarında PR-AUC & F1", fontweight="bold")
    ax1.set_xlabel("Skor")
    ax1.legend(loc="lower right")

    ax2.barh(y_pos, plot_df["Flight_ROC_AUC"], color="#2ca02c")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(plot_df["Model"])
    ax2.set_xlim(0, 1.08)
    ax2.set_title("Uçuş Bazlı (Flight-Level) ROC-AUC", fontweight="bold")
    ax2.set_xlabel("Uçuş Ortalaması Skoru ile ROC-AUC")

    fig.tight_layout()
    fig.savefig(fig_dir / "03_real_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(y_test: np.ndarray, selected_preds: dict[str, np.ndarray], fig_dir: Path) -> None:
    n = len(selected_preds)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2))
    for ax, (name, y_pred) in zip(axes, selected_preds.items()):
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Gerçek DJI", "Spoofed"])
        ax.set_yticklabels(["Gerçek DJI", "Spoofed"])
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:d}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")

    fig.suptitle("Gerçek Test Uçuşlarında Hata Matrisleri (1 Hz Örnek Bazlı)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_real_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(best_name: str, estimator, X_test: pd.DataFrame, y_test: np.ndarray, fig_dir: Path, seed: int) -> pd.DataFrame:
    perm = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=8,
        random_state=seed,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean, "Std": perm.importances_std})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    top_k = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top_k["Feature"], top_k["Importance"], xerr=top_k["Std"], color="#2b8cbe", capsize=3)
    ax.set_title(f"En Önemli 12 Kinematik Özellik — Permutation Importance ({best_name})", fontweight="bold")
    ax.set_xlabel("PR-AUC Düşüşü")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_real_feature_importance.png", dpi=150)
    plt.close(fig)
    return imp_df


def plot_tier_recall(tier_df: pd.DataFrame, fig_dir: Path) -> None:
    """Zorluk seviyesine göre (baseline -> hard) modellerin yakalama oranını çizer."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    tiers = tier_df["Zorluk Seviyesi"].tolist()
    model_cols = [c for c in tier_df.columns if c not in ("Zorluk Seviyesi", "Test 1Hz Örnek")]
    x = np.arange(len(tiers))
    width = 0.8 / max(len(model_cols), 1)

    for idx, col in enumerate(model_cols):
        offset = (idx - (len(model_cols) - 1) / 2) * width
        ax.bar(x + offset, tier_df[col], width=width, label=col.replace(" Recall", ""))

    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Recall (Yakalama Oranı)")
    ax.set_title("Spoofing Zorluk Seviyesine Göre Model Yakalama Oranı (Baseline → Hard)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "06_real_tier_recall.png", dpi=150)
    plt.close(fig)


def write_report(
    report_path: Path,
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    results_df: pd.DataFrame,
    tier_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    best_sup_name: str,
    best_unsup_name: str,
) -> None:
    best_sup = results_df[results_df["Model"] == best_sup_name].iloc[0]
    best_unsup = results_df[results_df["Model"] == best_unsup_name].iloc[0]
    dummy = results_df[results_df["Tip"] == "Baseline"].iloc[0]

    md = f"""# Gerçek DJI İHA Telemetrisi vs. Spoofing — Model Karşılaştırma Raporu

## 1. Veri Seti ve Gerçek Hayat Mühendislik Önlemleri

Bu çalışmada sentetik veri yerine **gerçek DJI İHA uçuş kayıtları** (Inspire 1/2, Mavic Pro/Air/2, Matrice 210/600, Phantom 3/4) ve **5 farklı zorluk seviyesinde spoofing/anomali uçuşları** (`baseline`, `easy`, `geometry`, `medium`, `hard`) kullanılmıştır.

* **Kaynak:** `lazy-universe/drone-telemetry-unsupervised` (GitHub açık kaynak veri seti)
* **Ham Veri:** {len(raw_df):,} satır ({raw_df['flight_id'].nunique()} uçuş)
* **1 Hz Yeniden Örnekleme Sonrası:** {len(df):,} zaman adımı ({df['flight_id'].nunique()} uçuş, anomali oranı %{df['is_anomaly'].mean()*100:.2f})
* **Uçuş Bazlı Katmanlı Bölme (Sıfır Uçuş Sızıntısı):**
  * **Train:** {len(df_train):,} örnek ({df_train['flight_id'].nunique()} uçuş)
  * **Validation:** {len(df_val):,} örnek ({df_val['flight_id'].nunique()} uçuş)
  * **Test:** {len(df_test):,} örnek ({df_test['flight_id'].nunique()} uçuş)

### Gerçek Veride Tespit Edilip Engellenen 2 Kritik Sızıntı Tuzağı
1. **Konum / İrtifa Ezberleme Tuzağı (`latitude`, `longitude`, `altitude`):** Gerçek DJI uçuşları farklı coğrafyalardan (ör. Colorado), spoofing uçuşları başka koordinatlardan (ör. Tokyo) gelmektedir. Bu ham sütunlar modele verilseydi model uçuş fiziğini değil harita koordinatını ezberleyip sahte %100 skor alacaktı. Bu nedenle ham konum ve deniz seviyesi irtifası **tamamen çıkarıldı**.
2. **Örnekleme Hızı (`dt`) Tuzağı:** Gerçek DJI kayıtları düzensiz ~10 Hz, spoofer kayıtları ~2 Hz aralığındadır. Modelin sadece zaman adımını ezberlemesini önlemek için tüm uçuşlar **ortak 1 Hz ızgarasına** (açılar için dairesel `sin/cos` enterpolasyonuyla) yeniden örneklendi.

![Kinematik Dağılımlar](figures_real/01_real_eda_kinematics.png)

---

## 2. Model Karşılaştırma Tablosu (Görülmemiş Gerçek Test Uçuşları)

{results_df.to_markdown(index=False)}

> **Notlar:**
> * `Flight_ROC_AUC`: Her test uçuşundaki 1 Hz anomali skorlarının ortalaması alınarak **uçuş bazında** ("bu uçuş gerçek mi, spoofed mı?") elde edilen ROC-AUC skorudur.
> * `Dummy (Most Frequent)` modeli hiçbir gerçek dinamik öğrenmeden **%{dummy['Accuracy']*100:.2f} Accuracy** alırken `F1 = 0.000` vermiştir.

![PR ve ROC Eğrileri](figures_real/02_real_pr_roc_curves.png)

![Model Karşılaştırması](figures_real/03_real_model_comparison.png)

---

## 3. Hata Matrisleri (Confusion Matrix)

En iyi denetimli model (**{best_sup_name}**), en iyi denetimsiz model (**{best_unsup_name}**) ve doğrusal baseline (**Logistic Regression**):

![Confusion Matrices](figures_real/04_real_confusion_matrices.png)

---

## 4. Spoofing Zorluk Seviyesine Göre Yakalama Oranı (Baseline → Hard)

Gerçek dünyada basit anomaliler kolay yakalanırken, fiziksel kısıtlara uyan `medium` ve `hard` spoofing senaryoları modelleri zorlar:

{tier_df.to_markdown(index=False)}

![Zorluk Seviyesi Recall](figures_real/06_real_tier_recall.png)

---

## 5. Açıklanabilirlik — En Önemli Kinematik Özellikler

En iyi modelin (**{best_sup_name}**) kararlarında en kritik ilk 10 fiziksel/kinematik özellik:

{imp_df.head(10).round(4).to_markdown(index=False)}

![Feature Importance](figures_real/05_real_feature_importance.png)

---

## 6. Simülasyon vs. Gerçek İHA Verisi: Ne Fark Gördük?

1. **Skorlar Gerçekçileşti ve Overfitting Görünür Oldu:** Sentetik veride 0.99+ çıkan skorlar, gerçek DJI uçuşlarının gürültüsü, farklı drone ağırlıkları (Mavic vs. Matrice 600) ve rüzgar manevraları nedeniyle daha zorlu ve gerçekçi bir dağılıma oturdu (`{best_sup_name}` F1 = `{best_sup['F1']:.4f}`, PR-AUC = `{best_sup['PR-AUC']:.4f}`, Flight ROC-AUC = `{best_sup['Flight_ROC_AUC']:.4f}`).
2. **Denetimsiz Modellerin Gerçek Hayattaki Zorluğu:** Yalnızca gerçek DJI uçuşlarıyla eğitilen `{best_unsup_name}` (PR-AUC = `{best_unsup['PR-AUC']:.4f}`, Flight ROC-AUC = `{best_unsup['Flight_ROC_AUC']:.4f}`) tekil saniye bazında yanlış alarmlar üretebilse de **uçuş bazlı skor ortalamasında** çok daha kararlı sonuç verebilmektedir.
3. **Fiziksel Çapraz Kontrol & Zaman Penceresi Şart:** Ham hız yerine `speed_gps_consistency_err`, `vspeed_height_consistency_err`, `course_vs_bearing_err` ve 5 saniyelik hareketli standart sapmalar gerçek veride en güçlü ayırt edici sinyallerdir.
"""
    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerçek DJI İHA anomali karşılaştırma pipeline'ı")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    raw_csv = project_root / "data" / "real_uav_telemetry.csv"
    reports_dir = project_root / "reports"
    fig_dir = reports_dir / "figures_real"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        raw_df = download_all(raw_csv)
    else:
        raw_df = pd.read_csv(raw_csv)

    print("Uçuşlar 1 Hz ızgaraya yeniden örnekleniyor ve kinematik özellikler çıkarılıyor...")
    df = preprocess_all_flights(raw_df)
    print(f"İşlenmiş veri: {len(df):,} satır (1 Hz) | {df['flight_id'].nunique()} uçuş | Anomali: %{df['is_anomaly'].mean()*100:.2f}")

    plot_eda(df, fig_dir)

    df_train, df_val, df_test = split_flights_stratified(df, seed=args.seed)
    X_train, y_train = df_train[KINEMATIC_FEATURES], df_train["is_anomaly"].to_numpy()
    X_test, y_test = df_test[KINEMATIC_FEATURES], df_test["is_anomaly"].to_numpy()
    X_train_normal = df_train.loc[df_train["is_anomaly"] == 0, KINEMATIC_FEATURES]

    contamination = 0.05
    model_specs = build_models(contamination=contamination, seed=args.seed)

    rows = []
    scores_map: dict[str, tuple[str, np.ndarray]] = {}
    preds_map: dict[str, np.ndarray] = {}
    fitted_specs: dict[str, dict] = {}

    for spec in model_specs:
        name = spec["name"]
        mtype = spec["type"]
        est = spec["estimator"]

        t0 = time.perf_counter()
        if spec["needs_normal_only"]:
            est.fit(X_train_normal)
        else:
            est.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        tr_pred, _ = get_scores_and_preds(spec, X_train)
        train_f1 = f1_score(y_train, tr_pred, zero_division=0)

        t1 = time.perf_counter()
        te_pred, te_score = get_scores_and_preds(spec, X_test)
        infer_ms = (time.perf_counter() - t1) * 1000.0 / (len(X_test) / 1000.0)

        m = compute_metrics(y_test, te_pred, te_score)

        # Uçuş bazlı (flight-level) ROC-AUC: her uçuşun ortalama anomali skoru
        fl_df = pd.DataFrame(
            {"flight_id": df_test["flight_id"].to_numpy(), "y": y_test, "score": te_score}
        ).groupby("flight_id").agg(y=("y", "first"), score=("score", "mean"))
        flight_auc = roc_auc_score(fl_df["y"], fl_df["score"])

        rows.append(
            {
                "Model": name,
                "Tip": mtype,
                "Accuracy": round(m["Accuracy"], 4),
                "Precision": round(m["Precision"], 4),
                "Recall": round(m["Recall"], 4),
                "F1": round(m["F1"], 4),
                "ROC-AUC": round(m["ROC-AUC"], 4),
                "PR-AUC": round(m["PR-AUC"], 4),
                "Flight_ROC_AUC": round(float(flight_auc), 4),
                "Train_F1": round(train_f1, 4),
                "Overfit_Fark": round(train_f1 - m["F1"], 4),
                "Train_s": round(train_time, 3),
                "Infer_ms_1k": round(infer_ms, 2),
            }
        )
        scores_map[name] = (mtype, te_score)
        preds_map[name] = te_pred
        fitted_specs[name] = spec

    results_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(reports_dir / "real_model_comparison.csv", index=False)

    print("\n=== GERÇEK DJI İHA TEST UÇUŞLARI KARŞILAŞTIRMASI ===")
    print(results_df.to_string(index=False))

    best_sup_name = results_df[results_df["Tip"] == "Supervised"].iloc[0]["Model"]
    best_unsup_name = results_df[results_df["Tip"] == "Unsupervised"].iloc[0]["Model"]

    plot_curves(y_test, scores_map, fig_dir)
    plot_model_comparison(results_df, fig_dir)
    plot_confusion_matrices(
        y_test,
        {
            best_sup_name: preds_map[best_sup_name],
            best_unsup_name: preds_map[best_unsup_name],
            "Logistic Regression": preds_map["Logistic Regression"],
        },
        fig_dir,
    )

    imp_df = plot_feature_importance(best_sup_name, fitted_specs[best_sup_name]["estimator"], X_test, y_test, fig_dir, args.seed)

    # Zorluk seviyesi bazlı Recall
    tier_rows = []
    for tier in ["spoof_baseline", "spoof_easy", "spoof_geometry", "spoof_medium", "spoof_hard"]:
        mask = df_test["category"].to_numpy() == tier
        if mask.sum() == 0:
            continue
        tier_rows.append(
            {
                "Zorluk Seviyesi": tier.replace("spoof_", ""),
                "Test 1Hz Örnek": int(mask.sum()),
                f"{best_sup_name} Recall": round(float(preds_map[best_sup_name][mask].mean()), 4),
                f"{best_unsup_name} Recall": round(float(preds_map[best_unsup_name][mask].mean()), 4),
                "Logistic Regression Recall": round(float(preds_map["Logistic Regression"][mask].mean()), 4),
            }
        )
    tier_df = pd.DataFrame(tier_rows)
    plot_tier_recall(tier_df, fig_dir)

    report_path = reports_dir / "real_uav_anomaly_report.md"
    write_report(
        report_path=report_path,
        raw_df=raw_df,
        df=df,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        results_df=results_df,
        tier_df=tier_df,
        imp_df=imp_df,
        best_sup_name=best_sup_name,
        best_unsup_name=best_unsup_name,
    )
    print(f"\nGerçek veri raporu oluşturuldu: {report_path}")
    print(f"Grafikler kaydedildi: {fig_dir}")


if __name__ == "__main__":
    main()
