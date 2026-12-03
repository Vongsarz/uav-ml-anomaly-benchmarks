"""İHA Sensör/Anomali Tespiti — Çoklu Model Karşılaştırma ve Raporlama Pipeline'ı.

Bu script:
1. İHA telemetri verisini yükler (yoksa otomatik üretir) ve fiziksel özellikler ekler.
2. Veri sızıntısını önlemek için veriyi UÇUŞ BAZLI (flight_id) olarak Train / Val / Test
   biçiminde böler. Aynı uçuşun örnekleri asla farklı kümelere dağılmaz.
3. Üç farklı yaklaşımı aynı test uçuşları üzerinde karşılaştırır:
   - Baseline: DummyClassifier (dengesiz veride Accuracy tuzağını gösterir)
   - Denetimsiz (Unsupervised) Modeller (yalnızca normal uçuşlarla eğitilir):
       * IsolationForest
       * LocalOutlierFactor (novelty=True)
       * OneClassSVM
   - Denetimli (Supervised) Modeller:
       * LogisticRegression (class_weight="balanced")
       * SVM (RBF, class_weight="balanced")
       * RandomForestClassifier (class_weight="balanced")
       * HistGradientBoostingClassifier (class_weight="balanced")
       * XGBClassifier (scale_pos_weight)
4. En iyi denetimli model için Val kümesinde eşik (threshold) optimizasyonu yapar.
5. En iyi model için Permutation Importance ve arıza tipi bazlı yakalama oranı (Recall)
   hesaplar.
6. `reports/figures/` altına 6 grafik ve `reports/uav_anomaly_report.md` raporunu yazar.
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

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from features import add_domain_features, get_feature_columns
from generate_uav_data import generate_dataset

plt.rcParams.update(
    {
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def split_by_flight(
    df: pd.DataFrame,
    test_size: float = 0.25,
    val_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Veriyi flight_id bazında VE arıza tipine göre katmanlı (stratified) böler.

    Böylece:
    1. Aynı uçuşun örnekleri asla Train/Val/Test arasında bölünmez (uçuş sızıntısı yok).
    2. Her 4 arıza tipi ve normal uçuş oranı Train/Val/Test kümelerinde dengeli dağılır.
    """
    flight_meta = (
        df.groupby("flight_id")["fault_type"]
        .agg(lambda s: next((x for x in s if x != "normal"), "normal"))
        .reset_index()
    )

    tr_val_fids, test_fids = train_test_split(
        flight_meta["flight_id"],
        test_size=test_size,
        stratify=flight_meta["fault_type"],
        random_state=seed,
    )
    tr_val_meta = flight_meta[flight_meta["flight_id"].isin(tr_val_fids)]
    train_fids, val_fids = train_test_split(
        tr_val_meta["flight_id"],
        test_size=val_size,
        stratify=tr_val_meta["fault_type"],
        random_state=seed + 1,
    )

    df_train = df[df["flight_id"].isin(train_fids)].reset_index(drop=True)
    df_val = df[df["flight_id"].isin(val_fids)].reset_index(drop=True)
    df_test = df[df["flight_id"].isin(test_fids)].reset_index(drop=True)
    return df_train, df_val, df_test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Dengesiz anomali tespiti için temel değerlendirme metriklerini hesaplar."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "PR-AUC": average_precision_score(y_true, y_score),
    }


def build_models(pos_weight: float, contamination: float, seed: int = 42) -> list[dict]:
    """Karşılaştırılacak baseline, denetimsiz ve denetimli modelleri tanımlar."""
    models: list[dict] = [
        {
            "name": "Dummy (Most Frequent)",
            "type": "Baseline",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "needs_normal_only": False,
        },
        # --- Denetimsiz (Unsupervised) Anomali Modelleri ---
        {
            "name": "Isolation Forest",
            "type": "Unsupervised",
            "estimator": Pipeline(
                [
                    ("scaler", RobustScaler()),
                    (
                        "model",
                        IsolationForest(
                            n_estimators=200,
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
                    ("model", OneClassSVM(kernel="rbf", nu=min(max(contamination, 0.01), 0.15), gamma="scale")),
                ]
            ),
            "needs_normal_only": True,
        },
        # --- Denetimli (Supervised) Sınıflandırıcılar ---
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
                max_depth=14,
                min_samples_leaf=3,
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
                learning_rate=0.06,
                max_depth=6,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=seed,
            ),
            "needs_normal_only": False,
        },
    ]

    if HAS_XGBOOST:
        models.append(
            {
                "name": "XGBoost",
                "type": "Supervised",
                "estimator": XGBClassifier(
                    n_estimators=250,
                    learning_rate=0.06,
                    max_depth=5,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
                "needs_normal_only": False,
            }
        )

    return models


def get_anomaly_scores_and_preds(model_spec: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Model tipine göre anomali skoru (yüksek = daha anomalik) ve 0/1 tahmin üretir."""
    est = model_spec["estimator"]
    if model_spec["type"] == "Unsupervised":
        # sklearn novelty/outlier modellerinde -1 = anomali, +1 = normal
        raw_pred = est.predict(X)
        y_pred = (raw_pred == -1).astype(int)
        # decision_function düşükse anomali -> negatifini alarak yüksek = anomali yapıyoruz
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
    """Normal ve anomali sınıfları için temel sensör dağılımlarını çizer."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    key_features = [
        ("alt_diff_gps_baro", "|GPS - Barometre İrtifa Farkı| (m)"),
        ("motor_rpm_range", "Motor RPM Açıklığı (max - min)"),
        ("vibration_rms", "Titreşim RMS"),
        ("battery_voltage_v", "Batarya Gerilimi (V)"),
    ]
    order = ["normal", "motor_degradation", "gps_spoofing", "imu_drift", "battery_sag"]
    colors = ["#2b8cbe", "#e34a33", "#8856a7", "#fdbb84", "#31a354"]

    for ax, (col, title) in zip(axes.flat, key_features):
        groups = [df.loc[df["fault_type"] == ft, col].to_numpy() for ft in order]
        bp = ax.boxplot(groups, tick_labels=order, patch_artist=True, flierprops={"markersize": 2, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=18)

    fig.suptitle("İHA Sensör Özelliklerinin Arıza Tiplerine Göre Dağılımı", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_eda_sensor_distributions.png", dpi=150)
    plt.close(fig)


def plot_curves(y_test: np.ndarray, scores_map: dict[str, tuple[str, np.ndarray]], fig_dir: Path) -> None:
    """PR ve ROC eğrilerini yan yana çizer."""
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

    baseline_rate = y_test.mean()
    ax_pr.axhline(baseline_rate, color="gray", linestyle=":", label=f"Rastgele ({baseline_rate:.3f})")
    ax_pr.set_title("Precision–Recall Eğrisi (Dengesiz Veride Kritik)", fontweight="bold")
    ax_pr.set_xlabel("Recall (Arıza Yakalama Oranı)")
    ax_pr.set_ylabel("Precision (Alarm Doğruluğu)")
    ax_pr.legend(loc="lower left", fontsize=8.5)

    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":")
    ax_roc.set_title("ROC Eğrisi", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Kesikli Çizgi: Denetimsiz | Düz Çizgi: Denetimli Modeller", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_pr_roc_curves.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, fig_dir: Path) -> None:
    """F1, PR-AUC ve eğitim süresi karşılaştırma grafiğini çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_df = results_df.sort_values("PR-AUC", ascending=True)

    y_pos = np.arange(len(plot_df))
    bar_h = 0.36
    ax1.barh(y_pos + bar_h / 2, plot_df["PR-AUC"], height=bar_h, label="PR-AUC", color="#1f77b4")
    ax1.barh(y_pos - bar_h / 2, plot_df["F1"], height=bar_h, label="F1-Score", color="#ff7f0e")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(plot_df["Model"])
    ax1.set_xlim(0, 1.08)
    ax1.set_title("Test Uçuşlarında PR-AUC & F1 Karşılaştırması", fontweight="bold")
    ax1.set_xlabel("Skor (Yüksek = Daha İyi)")
    ax1.legend(loc="lower right")

    colors = ["#7f7f7f" if t == "Baseline" else ("#9467bd" if t == "Unsupervised" else "#2ca02c") for t in plot_df["Tip"]]
    ax2.barh(y_pos, plot_df["Train_s"], color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(plot_df["Model"])
    ax2.set_title("Eğitim Süresi (Saniye)", fontweight="bold")
    ax2.set_xlabel("Süre (s)")

    fig.tight_layout()
    fig.savefig(fig_dir / "03_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    selected_preds: dict[str, np.ndarray],
    fig_dir: Path,
) -> None:
    """Seçilen modellerin Confusion Matrix grafiklerini yan yana çizer."""
    n = len(selected_preds)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, selected_preds.items()):
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Anomali"])
        ax.set_yticklabels(["Normal", "Anomali"])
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

    fig.suptitle("Test Uçuşlarında Hata Matrisleri (Confusion Matrix)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(
    best_model_name: str,
    estimator,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    fig_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """En iyi model için Permutation Importance hesaplar ve grafiğini çizer."""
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
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "Importance": perm.importances_mean,
                "Std": perm.importances_std,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    top_k = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top_k["Feature"], top_k["Importance"], xerr=top_k["Std"], color="#2b8cbe", capsize=3)
    ax.set_title(f"En Önemli 12 Sensör/Özellik — Permutation Importance ({best_model_name})", fontweight="bold")
    ax.set_xlabel("PR-AUC Düşüşü (Özellik Karıştırıldığında)")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_feature_importance.png", dpi=150)
    plt.close(fig)
    return imp_df


def plot_threshold_tuning(
    best_model_name: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    fig_dir: Path,
) -> tuple[float, float]:
    """Validation seti üzerinde en iyi F1 eşiğini bulur ve Precision-Recall-F1 eğrisini çizer."""
    thresholds = np.linspace(0.05, 0.95, 91)
    precs, recs, f1s = [], [], []
    for th in thresholds:
        preds = (val_scores >= th).astype(int)
        precs.append(precision_score(y_val, preds, zero_division=0))
        recs.append(recall_score(y_val, preds, zero_division=0))
        f1s.append(f1_score(y_val, preds, zero_division=0))

    best_idx = int(np.argmax(f1s))
    best_th = float(thresholds[best_idx])
    best_val_f1 = float(f1s[best_idx])

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(thresholds, precs, label="Precision", linewidth=2)
    ax.plot(thresholds, recs, label="Recall", linewidth=2)
    ax.plot(thresholds, f1s, label="F1-Score", linewidth=2.5, color="#d62728")
    ax.axvline(best_th, color="black", linestyle="--", label=f"En İyi Eşik = {best_th:.2f} (Val F1={best_val_f1:.3f})")
    ax.set_title(f"Karar Eşiği (Threshold) Analizi — {best_model_name} (Validation Uçuşları)", fontweight="bold")
    ax.set_xlabel("Olasılık Eşiği (Threshold)")
    ax.set_ylabel("Skor")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "06_threshold_tuning.png", dpi=150)
    plt.close(fig)
    return best_th, best_val_f1


def write_report(
    report_path: Path,
    df: pd.DataFrame,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    results_df: pd.DataFrame,
    fault_recall_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    best_sup_name: str,
    best_unsup_name: str,
    best_th: float,
    tuned_test_metrics: dict[str, float],
    default_test_metrics: dict[str, float],
) -> None:
    """GitHub'da doğrudan sergilenebilir kapsamlı Markdown karşılaştırma raporu yazar."""
    anom_rate = df["is_anomaly"].mean() * 100
    best_sup_row = results_df[results_df["Model"] == best_sup_name].iloc[0]
    best_unsup_row = results_df[results_df["Model"] == best_unsup_name].iloc[0]
    dummy_row = results_df[results_df["Tip"] == "Baseline"].iloc[0]

    md = f"""# İHA Sensör / Anomali Tespiti — Model Karşılaştırma Raporu

## 1. Problem Tanımı ve Veri Seti Özeti

Bu çalışmada çoklu İHA uçuşlarından elde edilen sensör telemetrisi (IMU, barometre, GPS, 4 motor RPM, batarya gerilim/akım, ESC sıcaklığı ve titreşim) üzerinde **anomali / arıza tespiti** problemi ele alınmıştır.

* **Toplam Örnek:** {len(df):,} zaman adımı ({df['flight_id'].nunique()} bağımsız uçuş)
* **Anomali Oranı:** %{anom_rate:.2f} *(dengesiz veri seti — imbalanced)*
* **Bölme Stratejisi (Veri Sızıntısını Önleme):** Rastgele satır bölme yerine **uçuş bazlı katmanlı bölme** (`flight_id` + arıza tipi stratifikasyonu) kullanılmıştır. Böylece aynı uçuşa ait örnekler hem eğitim hem test kümesine düşmez ve tüm arıza tipleri her kümede temsil edilir:
  * **Train:** {len(df_train):,} satır ({df_train['flight_id'].nunique()} uçuş, anomali %{df_train['is_anomaly'].mean()*100:.2f})
  * **Validation:** {len(df_val):,} satır ({df_val['flight_id'].nunique()} uçuş, anomali %{df_val['is_anomaly'].mean()*100:.2f})
  * **Test:** {len(df_test):,} satır ({df_test['flight_id'].nunique()} uçuş, anomali %{df_test['is_anomaly'].mean()*100:.2f})
* **Simüle Edilen Arıza Tipleri:** `motor_degradation`, `gps_spoofing`, `imu_drift`, `battery_sag`

![Sensör Dağılımları](figures/01_eda_sensor_distributions.png)

---

## 2. Özellik Mühendisliği ve Ön İşleme

* **Fiziksel Çapraz Kontrol Özellikleri:** Ham sensörlere ek olarak 9 adet alana özgü özellik eklendi (`alt_diff_gps_baro`, `speed_diff_gps_air`, `motor_rpm_mean/std/range`, `accel_magnitude`, `gyro_magnitude`, `power_watts`, `temp_per_amp`).
* **Ölçeklendirme ve Sızıntı Koruması:** Uç değerlere dayanıklı `RobustScaler`, ölçek duyarlı tüm modellerde (Logistic Regression, SVM, IsolationForest, LOF, OneClassSVM) yalnızca `Pipeline` içinde kullanılmıştır.
* **Denetimsiz Eğitim Kuralı:** `IsolationForest`, `LocalOutlierFactor` ve `OneClassSVM` modelleri **yalnızca normal uçuş örnekleriyle** eğitilmiş; hiç arıza etiketi görmeden test uçuşlarındaki anomalileri yakalamaları ölçülmüştür.

---

## 3. Model Karşılaştırma Tablosu (Görülmemiş Test Uçuşları)

{results_df.to_markdown(index=False)}

> **Kritik Gözlem — Accuracy Tuzağı:** `Dummy (Most Frequent)` modeli her örneğe "Normal" diyerek **%{dummy_row['Accuracy']*100:.2f} Accuracy** elde etmiştir; ancak gerçekte **hiçbir arızayı yakalayamamıştır** (`Recall = 0.000`, `F1 = 0.000`). Bu nedenle dengesiz anomali problemlerinde **PR-AUC**, **F1-Score** ve **Recall** ana karar metrikleri olmalıdır.

![PR ve ROC Eğrileri](figures/02_pr_roc_curves.png)

![Model Karşılaştırması](figures/03_model_comparison.png)

---

## 4. Hata Matrisleri (Confusion Matrix)

En iyi denetimli model (**{best_sup_name}**), en iyi denetimsiz model (**{best_unsup_name}**) ve doğrusal baseline (**Logistic Regression**) için test uçuşlarındaki hata matrisleri:

![Confusion Matrices](figures/04_confusion_matrices.png)

---

## 5. Karar Eşiği (Threshold) Optimizasyonu

İHA güvenliğinde varsayılan `0.50` olasılık eşiği her zaman optimal değildir. Veri sızıntısını önlemek için eşik değeri **Validation uçuşlarında** seçilmiş, ardından **Test uçuşlarında** doğrulanmıştır:

| Ayar ({best_sup_name}) | Threshold | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Varsayılan Eşik | 0.50 | {default_test_metrics['Precision']:.4f} | {default_test_metrics['Recall']:.4f} | {default_test_metrics['F1']:.4f} |
| Validation ile Optimize Edilmiş Eşik | {best_th:.2f} | {tuned_test_metrics['Precision']:.4f} | {tuned_test_metrics['Recall']:.4f} | {tuned_test_metrics['F1']:.4f} |

![Threshold Tuning](figures/06_threshold_tuning.png)

---

## 6. Açıklanabilirlik (Permutation Importance) ve Arıza Tipi Analizi

En iyi modelin (**{best_sup_name}**) karar verirken en çok güvendiği ilk 8 özellik:

{imp_df.head(8).round(4).to_markdown(index=False)}

![Feature Importance](figures/05_feature_importance.png)

### Arıza Tipine Göre Yakalama Oranı (Test Recall)

{fault_recall_df.to_markdown(index=False)}

---

## 7. Teknik Çıkarımlar ve Öneriler

1. **Denetimli vs. Denetimsiz Seçim:**
   * Geçmiş arıza etiketleri mevcutsa **{best_sup_name}** (`PR-AUC = {best_sup_row['PR-AUC']:.4f}`, `F1 = {best_sup_row['F1']:.4f}`) çok yüksek doğruluk ve düşük yanlış alarm oranı sunar.
   * Yeni/daha önce hiç görülmemiş (zero-day) arıza tiplerini yakalamak için etiket gerektirmeyen **{best_unsup_name}** (`PR-AUC = {best_unsup_row['PR-AUC']:.4f}`, `F1 = {best_unsup_row['F1']:.4f}`) hibrit güvenlik katmanı olarak devreye alınabilir.
2. **Alan Bilgisinin (Feature Engineering) Gücü:** `alt_diff_gps_baro`, `motor_rpm_range` gibi fiziksel çapraz kontrol özellikleri, ham sensörlere göre arıza sinyallerini doğrudan görünür kılar.
3. **Sonraki Adımlar:**
   * Zaman penceresi özellikleri (son 5–10 adımın hareketli ortalama/standart sapması) eklenerek erken arıza tespiti güçlendirilebilir.
   * Gerçek uçuş günlükleri (örn. PX4 `.ulg` / ALFA veri seti) `--csv` parametresiyle aynı pipeline'a bağlanabilir.
   * `Optuna` ile hiperparametre araması ve `SHAP` ile tekil uçuş açıklaması eklenebilir.
"""
    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="İHA sensör anomali modelleri karşılaştırma aracı")
    parser.add_argument("--csv", type=Path, default=None, help="Harici İHA telemetri CSV yolu (opsiyonel)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_path = args.csv if args.csv is not None else project_root / "data" / "uav_telemetry.csv"
    reports_dir = project_root / "reports"
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Veri yükle veya üret
    if not data_path.exists():
        print("Veri dosyası bulunamadı, sentetik İHA telemetri verisi üretiliyor...")
        df = generate_dataset(n_flights=80, steps_per_flight=180, seed=args.seed)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    # 2. Özellik mühendisliği
    df = add_domain_features(df)
    feature_cols = get_feature_columns(include_engineered=True)

    # EDA grafiği
    plot_eda(df, fig_dir)

    # 3. Uçuş bazlı bölme (Train / Val / Test)
    df_train, df_val, df_test = split_by_flight(df, test_size=0.25, val_size=0.20, seed=args.seed)

    X_train, y_train = df_train[feature_cols], df_train["is_anomaly"].to_numpy()
    X_val, y_val = df_val[feature_cols], df_val["is_anomaly"].to_numpy()
    X_test, y_test = df_test[feature_cols], df_test["is_anomaly"].to_numpy()

    X_train_normal = df_train.loc[df_train["is_anomaly"] == 0, feature_cols]

    pos_count = max(int(y_train.sum()), 1)
    neg_count = int((y_train == 0).sum())
    pos_weight = neg_count / pos_count
    contamination = float(np.clip(y_train.mean(), 0.01, 0.15))

    print(
        f"Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,} "
        f"| Train anomali: %{y_train.mean()*100:.2f}"
    )

    # 4. Modelleri eğit ve değerlendir
    model_specs = build_models(pos_weight=pos_weight, contamination=contamination, seed=args.seed)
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

        # Train skoru (Overfitting kontrolü için)
        tr_pred, _ = get_anomaly_scores_and_preds(spec, X_train)
        train_f1 = f1_score(y_train, tr_pred, zero_division=0)

        # Test tahmini ve hız ölçümü
        t1 = time.perf_counter()
        te_pred, te_score = get_anomaly_scores_and_preds(spec, X_test)
        infer_ms_per_1k = (time.perf_counter() - t1) * 1000.0 / (len(X_test) / 1000.0)

        metrics = compute_metrics(y_test, te_pred, te_score)
        rows.append(
            {
                "Model": name,
                "Tip": mtype,
                "Accuracy": round(metrics["Accuracy"], 4),
                "Precision": round(metrics["Precision"], 4),
                "Recall": round(metrics["Recall"], 4),
                "F1": round(metrics["F1"], 4),
                "ROC-AUC": round(metrics["ROC-AUC"], 4),
                "PR-AUC": round(metrics["PR-AUC"], 4),
                "Train_F1": round(train_f1, 4),
                "Overfit_Fark": round(train_f1 - metrics["F1"], 4),
                "Train_s": round(train_time, 3),
                "Infer_ms_1k": round(infer_ms_per_1k, 2),
            }
        )
        scores_map[name] = (mtype, te_score)
        preds_map[name] = te_pred
        fitted_specs[name] = spec

    results_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    print("\n=== TEST UÇUŞLARI MODEL KARŞILAŞTIRMASI ===")
    print(results_df.to_string(index=False))

    # 5. En iyi denetimli ve denetimsiz modelleri seç
    best_sup_name = results_df[results_df["Tip"] == "Supervised"].iloc[0]["Model"]
    best_unsup_name = results_df[results_df["Tip"] == "Unsupervised"].iloc[0]["Model"]

    # Grafikler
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

    # 6. Threshold tuning (Validation üzerinde -> Test üzerinde değerlendir)
    best_sup_spec = fitted_specs[best_sup_name]
    _, val_scores = get_anomaly_scores_and_preds(best_sup_spec, X_val)
    best_th, _ = plot_threshold_tuning(best_sup_name, y_val, val_scores, fig_dir)

    _, best_test_scores = scores_map[best_sup_name]
    tuned_test_preds = (best_test_scores >= best_th).astype(int)
    default_test_metrics = compute_metrics(y_test, preds_map[best_sup_name], best_test_scores)
    tuned_test_metrics = compute_metrics(y_test, tuned_test_preds, best_test_scores)

    # 7. Permutation Importance
    imp_df = plot_feature_importance(
        best_sup_name,
        best_sup_spec["estimator"],
        X_test,
        y_test,
        fig_dir,
        seed=args.seed,
    )

    # 8. Arıza tipi bazlı Recall karşılaştırması
    fault_rows = []
    for ftype in ["motor_degradation", "gps_spoofing", "imu_drift", "battery_sag"]:
        mask = df_test["fault_type"].to_numpy() == ftype
        if mask.sum() == 0:
            continue
        fault_rows.append(
            {
                "Arıza Tipi": ftype,
                "Test Örnek": int(mask.sum()),
                f"{best_sup_name} Recall": round(float(tuned_test_preds[mask].mean()), 4),
                f"{best_unsup_name} Recall": round(float(preds_map[best_unsup_name][mask].mean()), 4),
                "Logistic Regression Recall": round(float(preds_map["Logistic Regression"][mask].mean()), 4),
            }
        )
    fault_recall_df = pd.DataFrame(fault_rows)

    # 9. Rapor yaz
    report_path = reports_dir / "uav_anomaly_report.md"
    write_report(
        report_path=report_path,
        df=df,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        results_df=results_df,
        fault_recall_df=fault_recall_df,
        imp_df=imp_df,
        best_sup_name=best_sup_name,
        best_unsup_name=best_unsup_name,
        best_th=best_th,
        tuned_test_metrics=tuned_test_metrics,
        default_test_metrics=default_test_metrics,
    )
    print(f"\nRapor oluşturuldu: {report_path}")
    print(f"Grafikler kaydedildi: {fig_dir}")


if __name__ == "__main__":
    main()
