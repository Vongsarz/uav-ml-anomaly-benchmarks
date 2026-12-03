"""Gerçek DJI İHA Verisinde Hiperparametre Optimizasyonu, Düzenlileştirme ve Öğrenme Eğrileri.

Amaç:
    `real_uav_benchmark.py` sonuçlarında Random Forest (Overfit_Fark=0.142) ve
    HistGradientBoosting (Overfit_Fark=0.160) modellerinde gözlemlenen
    ezberleme (overfitting) farkını sistematik biçimde analiz etmek ve azaltmak:

    1. Validation Curves (Doğrulama Eğrileri):
       Tekil hiperparametrelerin (max_depth, min_samples_leaf, l2_regularization)
       Train vs. Uçuş-Bazlı CV (StratifiedGroupKFold) skoruna etkisini gösterir.
    2. Hiperparametre Optimizasyonu (RandomizedSearchCV + StratifiedGroupKFold):
       Test uçuşlarına HİÇ dokunmadan yalnızca Train+Val uçuşları içinde
       uçuş-bazlı 5-katlı CV ile en iyi düzenlileştirilmiş parametreleri arar.
    3. Learning Curves (Öğrenme Eğrileri):
       Eğitim uçuş sayısı arttıkça varsayılan vs. optimize edilmiş modellerin
       genelleme davranışını karşılaştırır.
    4. Öncesi / Sonrası Test Karşılaştırması:
       Görülmemiş 10 test uçuşunda Train_F1, Test_F1, Overfit_Fark, PR-AUC ve
       zorluk seviyesi bazlı Recall farklarını raporlar.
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
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_validate

from real_uav_benchmark import (
    KINEMATIC_FEATURES,
    preprocess_all_flights,
    split_flights_stratified,
)

plt.rcParams.update(
    {
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def eval_param_curve(
    base_estimator,
    param_name: str,
    param_values: list,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cv: StratifiedGroupKFold,
) -> pd.DataFrame:
    """Tek bir hiperparametre için uçuş-bazlı CV Train ve Val F1 eğrisini hesaplar."""
    rows = []
    for val in param_values:
        est = clone(base_estimator)
        est.set_params(**{param_name: val})
        res = cross_validate(
            est,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring="f1",
            return_train_score=True,
            n_jobs=-1,
        )
        rows.append(
            {
                "value": val,
                "train_mean": float(res["train_score"].mean()),
                "train_std": float(res["train_score"].std()),
                "val_mean": float(res["test_score"].mean()),
                "val_std": float(res["test_score"].std()),
            }
        )
    return pd.DataFrame(rows)


def plot_two_validation_curves(
    df1: pd.DataFrame,
    title1: str,
    xlabel1: str,
    df2: pd.DataFrame,
    title2: str,
    xlabel2: str,
    suptitle: str,
    out_path: Path,
    log_x2: bool = False,
) -> None:
    """İki hiperparametrenin Train vs. Group-CV Val F1 doğrulama eğrisini yan yana çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for ax, cdf, title, xlabel, use_log in [
        (ax1, df1, title1, xlabel1, False),
        (ax2, df2, title2, xlabel2, log_x2),
    ]:
        x = np.arange(len(cdf)) if not use_log else cdf["value"].to_numpy(dtype=float)
        ax.plot(x, cdf["train_mean"], marker="o", linewidth=2, color="#1f77b4", label="Train F1")
        ax.fill_between(
            x,
            cdf["train_mean"] - cdf["train_std"],
            np.minimum(1.0, cdf["train_mean"] + cdf["train_std"]),
            alpha=0.15,
            color="#1f77b4",
        )
        ax.plot(x, cdf["val_mean"], marker="s", linewidth=2.2, color="#d62728", label="Group-CV Val F1")
        ax.fill_between(
            x,
            np.maximum(0.0, cdf["val_mean"] - cdf["val_std"]),
            np.minimum(1.0, cdf["val_mean"] + cdf["val_std"]),
            alpha=0.18,
            color="#d62728",
        )
        if not use_log:
            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in cdf["value"]])
        else:
            ax.set_xscale("symlog", linthresh=0.1)
        ax.set_ylim(0.35, 1.05)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("F1-Score")
        ax.legend(loc="lower right")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_flight_learning_curve(
    estimator,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    fractions: list[float],
    seed: int = 42,
) -> pd.DataFrame:
    """Eğitim uçuş sayısı arttıkça Train ve Test F1 öğrenme eğrisini hesaplar."""
    rng = np.random.default_rng(seed)
    X_test = df_test[KINEMATIC_FEATURES]
    y_test = df_test["is_anomaly"].to_numpy()

    flight_meta = df_dev.groupby("flight_id")["is_anomaly"].first().reset_index()
    normal_fids = flight_meta.loc[flight_meta["is_anomaly"] == 0, "flight_id"].to_numpy()
    anom_fids = flight_meta.loc[flight_meta["is_anomaly"] == 1, "flight_id"].to_numpy()

    rows = []
    for frac in fractions:
        tr_scores, te_scores = [], []
        n_norm = max(2, int(round(len(normal_fids) * frac)))
        n_anom = max(2, int(round(len(anom_fids) * frac)))

        n_repeats = 5 if frac < 1.0 else 1
        for _ in range(n_repeats):
            chosen_norm = rng.choice(normal_fids, size=n_norm, replace=False)
            chosen_anom = rng.choice(anom_fids, size=n_anom, replace=False)
            sub_df = df_dev[df_dev["flight_id"].isin(np.concatenate([chosen_norm, chosen_anom]))]

            X_sub = sub_df[KINEMATIC_FEATURES]
            y_sub = sub_df["is_anomaly"].to_numpy()

            est = clone(estimator)
            est.fit(X_sub, y_sub)
            tr_scores.append(f1_score(y_sub, est.predict(X_sub), zero_division=0))
            te_scores.append(f1_score(y_test, est.predict(X_test), zero_division=0))

        rows.append(
            {
                "n_flights": n_norm + n_anom,
                "train_mean": float(np.mean(tr_scores)),
                "train_std": float(np.std(tr_scores)),
                "test_mean": float(np.mean(te_scores)),
                "test_std": float(np.std(te_scores)),
            }
        )
    return pd.DataFrame(rows)


def plot_learning_curves(curves: dict[str, pd.DataFrame], out_path: Path) -> None:
    """Varsayılan vs. Optimize modellerin öğrenme eğrilerini 2x2 panelde çizer."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharey=True)
    for ax, (title, ldf) in zip(axes.flat, curves.items()):
        x = ldf["n_flights"].to_numpy()
        ax.plot(x, ldf["train_mean"], marker="o", linewidth=2, color="#1f77b4", label="Train F1")
        ax.fill_between(
            x,
            ldf["train_mean"] - ldf["train_std"],
            np.minimum(1.0, ldf["train_mean"] + ldf["train_std"]),
            alpha=0.15,
            color="#1f77b4",
        )
        ax.plot(x, ldf["test_mean"], marker="s", linewidth=2.2, color="#2ca02c", label="Test F1 (Görülmemiş Uçuşlar)")
        ax.fill_between(
            x,
            np.maximum(0.0, ldf["test_mean"] - ldf["test_std"]),
            np.minimum(1.0, ldf["test_mean"] + ldf["test_std"]),
            alpha=0.18,
            color="#2ca02c",
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Eğitimde Kullanılan Uçuş Sayısı")
        ax.set_ylabel("F1-Score")
        ax.set_ylim(0.55, 1.04)
        ax.legend(loc="lower right")

    fig.suptitle("Öğrenme Eğrileri (Learning Curves): Eğitim Uçuş Sayısı Arttıkça Genelleme", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_on_test(
    name: str,
    estimator,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    df_test: pd.DataFrame,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Modeli tüm Dev (Train+Val) uçuşlarıyla eğitir ve görülmemiş Test uçuşlarında ölçer."""
    X_test = df_test[KINEMATIC_FEATURES]
    y_test = df_test["is_anomaly"].to_numpy()

    t0 = time.perf_counter()
    estimator.fit(X_dev, y_dev)
    train_s = time.perf_counter() - t0

    tr_pred = estimator.predict(X_dev)
    train_f1 = f1_score(y_dev, tr_pred, zero_division=0)

    t1 = time.perf_counter()
    te_pred = estimator.predict(X_test)
    te_score = estimator.predict_proba(X_test)[:, 1]
    infer_ms = (time.perf_counter() - t1) * 1000.0 / (len(X_test) / 1000.0)

    test_f1 = f1_score(y_test, te_pred, zero_division=0)
    fl_df = pd.DataFrame(
        {"flight_id": df_test["flight_id"].to_numpy(), "y": y_test, "score": te_score}
    ).groupby("flight_id").agg(y=("y", "first"), score=("score", "mean"))
    flight_auc = roc_auc_score(fl_df["y"], fl_df["score"])

    row = {
        "Model": name,
        "Precision": round(float(precision_score(y_test, te_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, te_pred, zero_division=0)), 4),
        "Test_F1": round(float(test_f1), 4),
        "PR-AUC": round(float(average_precision_score(y_test, te_score)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, te_score)), 4),
        "Flight_ROC_AUC": round(float(flight_auc), 4),
        "Train_F1": round(float(train_f1), 4),
        "Overfit_Fark": round(float(train_f1 - test_f1), 4),
        "Train_s": round(float(train_s), 3),
        "Infer_ms_1k": round(float(infer_ms), 2),
    }
    return row, te_pred, te_score


def plot_before_after(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Varsayılan vs. Optimize modellerin Train F1, Test F1 ve Overfitting farkını görselleştirir."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(comp_df))
    w = 0.28

    ax1.bar(x - w, comp_df["Train_F1"], width=w, label="Train F1", color="#1f77b4")
    ax1.bar(x, comp_df["Test_F1"], width=w, label="Test F1", color="#2ca02c")
    ax1.bar(x + w, comp_df["PR-AUC"], width=w, label="Test PR-AUC", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(comp_df["Model"], rotation=15, ha="right")
    ax1.set_ylim(0.5, 1.08)
    ax1.set_title("Optimizasyon Öncesi vs. Sonrası Performans", fontweight="bold")
    ax1.set_ylabel("Skor")
    ax1.legend(loc="lower right")

    colors = ["#d62728" if "Varsayılan" in m else "#2ca02c" for m in comp_df["Model"]]
    bars = ax2.bar(x, comp_df["Overfit_Fark"], color=colors, width=0.5)
    for bar, val in zip(bars, comp_df["Overfit_Fark"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.4f}", ha="center", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_df["Model"], rotation=15, ha="right")
    ax2.set_ylim(0, max(comp_df["Overfit_Fark"].max() * 1.25, 0.15))
    ax2.set_title("Overfitting Farkı (Train_F1 − Test_F1) — Düşük = Daha İyi", fontweight="bold")
    ax2.set_ylabel("Fark")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_tuning_report(
    report_path: Path,
    comp_df: pd.DataFrame,
    tier_df: pd.DataFrame,
    rf_best_params: dict,
    rf_cv_f1: float,
    hgb_best_params: dict,
    hgb_cv_f1: float,
    n_dev_flights: int,
    n_test_flights: int,
) -> None:
    rf_def = comp_df[comp_df["Model"] == "Random Forest (Varsayılan)"].iloc[0]
    rf_tun = comp_df[comp_df["Model"] == "Random Forest (Optimize)"].iloc[0]
    hgb_def = comp_df[comp_df["Model"] == "HistGBM (Varsayılan)"].iloc[0]
    hgb_tun = comp_df[comp_df["Model"] == "HistGBM (Optimize)"].iloc[0]

    md = f"""# Gerçek DJI İHA Verisi — Hiperparametre Optimizasyonu & Öğrenme Eğrileri Raporu

## 1. Deney Tasarımı (Sıfır Uçuş Sızıntısı)

Önceki benchmark çalışmasında (`real_uav_anomaly_report.md`) ağaç tabanlı modellerin eğitim setinde `Train_F1 ≈ 1.000` alırken görülmemiş test uçuşlarında `0.14–0.16` civarında ezberleme (overfitting) farkı gösterdiği tespit edilmişti.

Bu çalışmada:
* **Geliştirme Kümesi (Dev):** {n_dev_flights} uçuş üzerinde **5-katlı `StratifiedGroupKFold(groups=flight_id)`** kullanıldı. Hiçbir uçuş hem eğitim hem doğrulama katına düşmedi.
* **Test Kümesi:** {n_test_flights} bağımsız uçuş hiperparametre araması boyunca **hiç görülmedi**; yalnızca final değerlendirmede kullanıldı.
* **Arama Yöntemi:** `RandomizedSearchCV` ile düzenlileştirme (regularization) odaklı parametre uzayı tarandı.

---

## 2. Doğrulama Eğrileri (Validation Curves — Hiperparametre Etkisi)

### Random Forest (`max_depth` ve `min_samples_leaf`)
Derinlik (`max_depth`) arttıkça `Train F1` hızla 1.00'a yapışırken, `min_samples_leaf` büyütüldüğünde ağaçların tekil gürültülü saniyeleri ezberlemesi engellenir:

![RF Validation Curves](figures_tuning/01_rf_validation_curves.png)

### HistGradientBoosting (`l2_regularization` ve `min_samples_leaf`)
Boosting modellerinde `l2_regularization` (yaprak ağırlıklarına L2 cezası) ve `min_samples_leaf` (bir yaprakta bulunması gereken minimum örnek sayısı) overfitting'i kontrol eden temel fren mekanizmalarıdır:

![HGB Validation Curves](figures_tuning/02_hgb_validation_curves.png)

---

## 3. Bulunan En İyi Hiperparametreler (5-Katlı Uçuş-Bazlı CV)

* **Random Forest (En iyi Group-CV F1 = `{rf_cv_f1:.4f}`):**
  `{rf_best_params}`
* **HistGradientBoosting (En iyi Group-CV F1 = `{hgb_cv_f1:.4f}`):**
  `{hgb_best_params}`

---

## 4. Optimizasyon Öncesi vs. Sonrası Karşılaştırma (Görülmemiş Test Uçuşları)

{comp_df.to_markdown(index=False)}

![Before After Tuning](figures_tuning/04_before_after_tuning.png)

### Zorluk Seviyesine Göre Yakalama Oranı (Test Recall)

{tier_df.to_markdown(index=False)}

---

## 5. Öğrenme Eğrileri (Learning Curves)

Eğitimde kullanılan uçuş sayısı arttıkça Train ve Test F1 eğrilerinin birbirine yaklaşması, modelin daha fazla uçuş verisinden ne kadar fayda sağladığını gösterir:

![Learning Curves](figures_tuning/03_learning_curves.png)

---

## 6. Temel Mühendislik Çıkarımları

1. **Overfitting Farkındaki Değişim:**
   * **Random Forest:** `Overfit_Fark` `{rf_def['Overfit_Fark']:.4f}` → **`{rf_tun['Overfit_Fark']:.4f}`**, `Test_F1` `{rf_def['Test_F1']:.4f}` → **`{rf_tun['Test_F1']:.4f}`**
   * **HistGradientBoosting:** `Overfit_Fark` `{hgb_def['Overfit_Fark']:.4f}` → **`{hgb_tun['Overfit_Fark']:.4f}`**, `Test_F1` `{hgb_def['Test_F1']:.4f}` → **`{hgb_tun['Test_F1']:.4f}`**
2. **Neden Uçuş-Bazlı CV (`StratifiedGroupKFold`) Zorunlu?**
   Klasik `StratifiedKFold` kullanılsaydı aynı uçuşun komşu saniyeleri hem train hem validation'a düşeceği için arama en derin (en çok ezberleyen) ağaçları "en iyi" sanacaktı. `StratifiedGroupKFold`, gerçekten görülmemiş uçuşlarda genelleme yapan daha sade/düzenlileştirilmiş ağaçları seçmeyi sağladı.
3. **Öğrenme Eğrisi Yorumu:**
   Eğitim uçuş sayısı 29'a yaklaştıkça Test F1 hâlâ yukarı eğilim gösteriyorsa, yalnızca hiperparametre ayarı değil **daha fazla çeşitli gerçek uçuş verisi eklemek** de performansı artırmaya devam edecektir.
"""
    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerçek DJI İHA hiperparametre optimizasyonu ve öğrenme eğrileri")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    raw_csv = project_root / "data" / "real_uav_telemetry.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Önce download_real_dji_data.py çalıştırın: {raw_csv}")

    reports_dir = project_root / "reports"
    fig_dir = reports_dir / "figures_tuning"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Gerçek DJI verisi yükleniyor ve 1 Hz kinematik özellikler hazırlanıyor...", flush=True)
    raw_df = pd.read_csv(raw_csv)
    df = preprocess_all_flights(raw_df)

    # Önceki benchmark ile AYNI test uçuşlarını koruyoruz (adil karşılaştırma)
    df_train, df_val, df_test = split_flights_stratified(df, seed=args.seed)
    df_dev = pd.concat([df_train, df_val], ignore_index=True)

    X_dev = df_dev[KINEMATIC_FEATURES]
    y_dev = df_dev["is_anomaly"].to_numpy()
    groups_dev = df_dev["flight_id"].to_numpy()

    n_dev_flights = int(df_dev["flight_id"].nunique())
    n_test_flights = int(df_test["flight_id"].nunique())
    print(f"Dev: {len(df_dev):,} örnek ({n_dev_flights} uçuş) | Test: {len(df_test):,} örnek ({n_test_flights} uçuş)", flush=True)

    cv = StratifiedGroupKFold(n_splits=5)

    # 1. Validation Curves — Random Forest
    print("1/4 Random Forest doğrulama eğrileri hesaplanıyor...", flush=True)
    rf_base = RandomForestClassifier(
        n_estimators=180,
        class_weight="balanced_subsample",
        random_state=args.seed,
        n_jobs=-1,
    )
    rf_depth_df = eval_param_curve(rf_base, "max_depth", [2, 3, 4, 6, 8, 12, 20], X_dev, y_dev, groups_dev, cv)
    rf_leaf_df = eval_param_curve(
        RandomForestClassifier(
            n_estimators=180,
            max_depth=8,
            class_weight="balanced_subsample",
            random_state=args.seed,
            n_jobs=-1,
        ),
        "min_samples_leaf",
        [1, 5, 15, 30, 60, 120],
        X_dev,
        y_dev,
        groups_dev,
        cv,
    )
    plot_two_validation_curves(
        rf_depth_df,
        "max_depth Etkisi",
        "max_depth",
        rf_leaf_df,
        "min_samples_leaf Etkisi (max_depth=8)",
        "min_samples_leaf",
        "Random Forest — Uçuş-Bazlı 5-Katlı CV Doğrulama Eğrileri",
        fig_dir / "01_rf_validation_curves.png",
    )

    # 2. Validation Curves — HistGradientBoosting
    print("2/4 HistGradientBoosting doğrulama eğrileri hesaplanıyor...", flush=True)
    hgb_base = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.05,
        max_depth=5,
        class_weight="balanced",
        random_state=args.seed,
    )
    hgb_l2_df = eval_param_curve(hgb_base, "l2_regularization", [0.0, 0.1, 1.0, 5.0, 20.0, 80.0], X_dev, y_dev, groups_dev, cv)
    hgb_leaf_df = eval_param_curve(hgb_base, "min_samples_leaf", [5, 20, 50, 100, 200, 350], X_dev, y_dev, groups_dev, cv)
    plot_two_validation_curves(
        hgb_leaf_df,
        "min_samples_leaf Etkisi",
        "min_samples_leaf",
        hgb_l2_df,
        "l2_regularization Etkisi",
        "l2_regularization (symlog)",
        "HistGradientBoosting — Uçuş-Bazlı 5-Katlı CV Doğrulama Eğrileri",
        fig_dir / "02_hgb_validation_curves.png",
        log_x2=True,
    )

    # 3. Hiperparametre Optimizasyonu (RandomizedSearchCV + StratifiedGroupKFold)
    print("3/4 Uçuş-bazlı RandomizedSearchCV optimizasyonu çalıştırılıyor...", flush=True)
    rf_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=args.seed,
            n_jobs=-1,
        ),
        param_distributions={
            "n_estimators": [150, 250, 350],
            "max_depth": [3, 4, 5, 6, 8, 10],
            "min_samples_leaf": [10, 20, 35, 50, 80, 120],
            "max_features": ["sqrt", 0.4, 0.6, 0.8],
            "max_samples": [0.6, 0.75, 0.9],
        },
        n_iter=24,
        scoring="f1",
        cv=cv,
        random_state=args.seed,
        n_jobs=-1,
    )
    rf_search.fit(X_dev, y_dev, groups=groups_dev)

    hgb_search = RandomizedSearchCV(
        estimator=HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=False,
            random_state=args.seed,
        ),
        param_distributions={
            "max_iter": [100, 150, 220, 300],
            "learning_rate": [0.02, 0.04, 0.06, 0.1],
            "max_depth": [2, 3, 4, 5, 6],
            "max_leaf_nodes": [7, 15, 25, 31],
            "min_samples_leaf": [30, 60, 100, 180, 250],
            "l2_regularization": [0.5, 2.0, 10.0, 30.0, 80.0],
        },
        n_iter=28,
        scoring="f1",
        cv=cv,
        random_state=args.seed,
        n_jobs=-1,
    )
    hgb_search.fit(X_dev, y_dev, groups=groups_dev)

    # Varsayılan vs. Optimize modeller
    rf_default = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=args.seed,
        n_jobs=-1,
    )
    rf_tuned = clone(rf_search.best_estimator_)

    hgb_default = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=25,
        class_weight="balanced",
        random_state=args.seed,
    )
    hgb_tuned = clone(hgb_search.best_estimator_)

    # 4. Görülmemiş Test Uçuşlarında Öncesi vs. Sonrası Değerlendirme
    print("4/4 Görülmemiş test uçuşlarında değerlendirme ve öğrenme eğrileri hesaplanıyor...", flush=True)
    comp_rows = []
    preds_map: dict[str, np.ndarray] = {}
    for label, est in [
        ("Random Forest (Varsayılan)", rf_default),
        ("Random Forest (Optimize)", rf_tuned),
        ("HistGBM (Varsayılan)", hgb_default),
        ("HistGBM (Optimize)", hgb_tuned),
    ]:
        row, te_pred, _ = evaluate_on_test(label, est, X_dev, y_dev, df_test)
        comp_rows.append(row)
        preds_map[label] = te_pred

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(reports_dir / "tuning_comparison.csv", index=False)

    print("\n=== OPTİMİZASYON ÖNCESİ vs. SONRASI (TEST UÇUŞLARI) ===")
    print(comp_df.to_string(index=False))

    plot_before_after(comp_df, fig_dir / "04_before_after_tuning.png")

    # Zorluk seviyesi bazlı Recall tablosu
    tier_rows = []
    for tier in ["spoof_baseline", "spoof_easy", "spoof_geometry", "spoof_medium", "spoof_hard"]:
        mask = df_test["category"].to_numpy() == tier
        if mask.sum() == 0:
            continue
        tier_rows.append(
            {
                "Zorluk Seviyesi": tier.replace("spoof_", ""),
                "Test 1Hz Örnek": int(mask.sum()),
                "RF Varsayılan": round(float(preds_map["Random Forest (Varsayılan)"][mask].mean()), 4),
                "RF Optimize": round(float(preds_map["Random Forest (Optimize)"][mask].mean()), 4),
                "HistGBM Varsayılan": round(float(preds_map["HistGBM (Varsayılan)"][mask].mean()), 4),
                "HistGBM Optimize": round(float(preds_map["HistGBM (Optimize)"][mask].mean()), 4),
            }
        )
    tier_df = pd.DataFrame(tier_rows)

    # Learning Curves (uçuş sayısı arttıkça)
    fractions = [0.25, 0.45, 0.65, 0.85, 1.0]
    curves = {
        "Random Forest (Varsayılan)": compute_flight_learning_curve(rf_default, df_dev, df_test, fractions, args.seed),
        "Random Forest (Optimize)": compute_flight_learning_curve(rf_tuned, df_dev, df_test, fractions, args.seed),
        "HistGBM (Varsayılan)": compute_flight_learning_curve(hgb_default, df_dev, df_test, fractions, args.seed),
        "HistGBM (Optimize)": compute_flight_learning_curve(hgb_tuned, df_dev, df_test, fractions, args.seed),
    }
    plot_learning_curves(curves, fig_dir / "03_learning_curves.png")

    report_path = reports_dir / "real_uav_tuning_report.md"
    write_tuning_report(
        report_path=report_path,
        comp_df=comp_df,
        tier_df=tier_df,
        rf_best_params=rf_search.best_params_,
        rf_cv_f1=float(rf_search.best_score_),
        hgb_best_params=hgb_search.best_params_,
        hgb_cv_f1=float(hgb_search.best_score_),
        n_dev_flights=n_dev_flights,
        n_test_flights=n_test_flights,
    )
    print(f"\nOptimizasyon raporu oluşturuldu: {report_path}")
    print(f"Grafikler kaydedildi: {fig_dir}")


if __name__ == "__main__":
    main()
