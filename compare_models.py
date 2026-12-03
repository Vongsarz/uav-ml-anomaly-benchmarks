"""Aynı veri seti üzerinde farklı modelleri karşılaştırır.
Kullanım: python compare_models.py --dataset breast_cancer
Çıktı: results/results.csv ve results/report.md
"""
import argparse
import os
import time

import pandas as pd
from sklearn import datasets
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATASETS = {
    "breast_cancer": datasets.load_breast_cancer,
    "iris": datasets.load_iris,
    "wine": datasets.load_wine,
    "digits": datasets.load_digits,
}

# Ölçekleme gerektiren modeller pipeline içinde (veri sızıntısını önler)
MODELS = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
    "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="breast_cancer", choices=DATASETS)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    X, y = DATASETS[args.dataset](return_X_y=True)
    # Nihai test seti ayrılır; karşılaştırma CV ile eğitim kısmında yapılır
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(args.folds, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1_macro"]

    rows = []
    for name, model in MODELS.items():
        t0 = time.time()
        cvr = cross_validate(model, X_tr, y_tr, cv=cv, scoring=scoring)
        fit_t = time.time() - t0
        model.fit(X_tr, y_tr)
        rows.append({
            "model": name,
            "cv_accuracy": cvr["test_accuracy"].mean(),
            "cv_acc_std": cvr["test_accuracy"].std(),
            "cv_f1_macro": cvr["test_f1_macro"].mean(),
            "test_accuracy": model.score(X_te, y_te),
            "cv_time_s": fit_t,
        })

    df = pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False).round(4)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/results.csv", index=False)
    with open("results/report.md", "w", encoding="utf-8") as f:
        f.write(f"# Model Karşılaştırması: {args.dataset}\n\n")
        f.write(f"Örnek: {X.shape[0]}, özellik: {X.shape[1]}, {args.folds}-kat CV\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
