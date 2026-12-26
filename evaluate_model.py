"""Evaluasi lanjutan: confusion matrix dan 5-fold cross-validation.
Skrip ini TIDAK menyimpan atau menimpa models/sleep_classifier.joblib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_model import load_and_prepare_data

BASE = Path(__file__).resolve().parent
OUT = BASE / "lampiran_laporan"
LABELS = ["None", "Insomnia", "Sleep Apnea"]
NUMERIC = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
           "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP", "Diastolic_BP"]
CATEGORICAL = ["Gender", "Occupation", "BMI Category"]


def build_pipeline():
    # Konfigurasi sama dengan train_model.py
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = RandomForestClassifier(n_estimators=200, max_depth=10,
                                   random_state=42, class_weight="balanced")
    return Pipeline([("preprocessor", prep), ("classifier", model)])


def main():
    df = load_and_prepare_data(str(BASE / "data" / "Sleep_health_and_lifestyle_dataset.csv"))
    X, y = df[NUMERIC + CATEGORICAL], df["Sleep Disorder"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pred = build_pipeline().fit(X_train, y_train).predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=LABELS)

    OUT.mkdir(exist_ok=True)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix - Random Forest (data uji)")
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(OUT / "08-confusion-matrix.png", dpi=200)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(build_pipeline(), X, y, cv=cv, scoring=["accuracy", "f1_macro"])

    lines = [f"Akurasi data uji: {accuracy_score(y_test, pred):.2%}", "",
             "Confusion matrix (baris = aktual, kolom = prediksi)",
             "Urutan: " + ", ".join(LABELS)]
    lines += [f"{label:<12}{row.tolist()}" for label, row in zip(LABELS, cm)]
    lines += ["", "5-fold stratified cross-validation"]
    for i, (a, f) in enumerate(zip(scores["test_accuracy"], scores["test_f1_macro"]), 1):
        lines.append(f"Fold {i}: akurasi {a:.2%} | F1 macro {f:.3f}")
    lines.append(f"Rata-rata akurasi: {scores['test_accuracy'].mean():.2%} "
                 f"(std {scores['test_accuracy'].std():.2%})")
    lines.append(f"Rata-rata F1 macro: {scores['test_f1_macro'].mean():.3f} "
                 f"(std {scores['test_f1_macro'].std():.3f})")
    # Evaluasi ketat: profil fitur yang identik tidak boleh ada di latih dan uji sekaligus
    groups = df.groupby(NUMERIC + CATEGORICAL).ngroup()
    grouped = cross_validate(build_pipeline(), X, y, groups=groups,
                             cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),
                             scoring=["accuracy", "f1_macro"])
    lines += ["", "5-fold cross-validation per kelompok profil fitur",
              f"Jumlah baris: {len(df)} | profil fitur unik: {groups.nunique()}",
              f"Rata-rata akurasi: {grouped['test_accuracy'].mean():.2%} "
              f"(std {grouped['test_accuracy'].std():.2%})",
              f"Rata-rata F1 macro: {grouped['test_f1_macro'].mean():.3f} "
              f"(std {grouped['test_f1_macro'].std():.3f})"]
    text = "\n".join(lines)
    (OUT / "08-evaluasi-lanjutan.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
