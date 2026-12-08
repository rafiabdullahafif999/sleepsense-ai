import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/Sleep_health_and_lifestyle_dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "sleep_classifier.joblib")


def load_and_prepare_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Pada dataset Kaggle, nilai "None" sering terbaca sebagai NaN oleh pandas
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None").astype(str).str.strip()

    # Seragamkan label BMI
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"}).str.strip()

    # Pecah Blood Pressure ("126/83") menjadi Systolic_BP dan Diastolic_BP
    bp_split = df["Blood Pressure"].astype(str).str.split("/", expand=True)
    df["Systolic_BP"] = pd.to_numeric(bp_split[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp_split[1], errors="coerce")

    df = df.dropna(subset=["Systolic_BP", "Diastolic_BP"])
    return df


def train():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di '{DATA_PATH}'. "
            "Unduh Sleep_health_and_lifestyle_dataset.csv dari Kaggle lalu taruh di folder data/."
        )

    df = load_and_prepare_data(DATA_PATH)

    numeric_features = [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "Systolic_BP",
        "Diastolic_BP",
    ]
    categorical_features = ["Gender", "Occupation", "BMI Category"]

    X = df[numeric_features + categorical_features]
    y = df["Sleep Disorder"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi Model Random Forest: {acc:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model berhasil disimpan ke: {MODEL_PATH}")


if __name__ == "__main__":
    train()