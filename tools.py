from pathlib import Path

import joblib
import pandas as pd
from langchain_core.tools import tool

from database import get_patient_history
from rag import retrieve_sleep_guide

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sleep_classifier.joblib"
_MODEL = None

NUMERIC_FEATURES = [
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
CATEGORICAL_FEATURES = ["Gender", "Occupation", "BMI Category"]


def _get_model():
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model belum ada di {MODEL_PATH}. Jalankan 'python train_model.py' terlebih dahulu."
            )
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


@tool
def query_patient_history_tool(person_id: str) -> list[dict]:
    """Mencari riwayat skrining tidur sebelumnya milik pasien dari database SQLite."""
    return get_patient_history(person_id=person_id, limit=3)


@tool
def predict_sleep_disorder_tool(
    age: float,
    sleep_duration: float,
    quality_of_sleep: float,
    physical_activity_level: float,
    stress_level: float,
    heart_rate: float,
    daily_steps: float,
    systolic_bp: float,
    diastolic_bp: float,
    gender: str,
    occupation: str,
    bmi_category: str,
) -> dict:
    """Memprediksi gangguan tidur (None, Insomnia, Sleep Apnea) menggunakan model Random Forest."""
    model = _get_model()
    row_df = pd.DataFrame(
        [
            {
                "Age": age,
                "Sleep Duration": sleep_duration,
                "Quality of Sleep": quality_of_sleep,
                "Physical Activity Level": physical_activity_level,
                "Stress Level": stress_level,
                "Heart Rate": heart_rate,
                "Daily Steps": daily_steps,
                "Systolic_BP": systolic_bp,
                "Diastolic_BP": diastolic_bp,
                "Gender": gender,
                "Occupation": occupation,
                "BMI Category": bmi_category,
            }
        ]
    )
    prediction = str(model.predict(row_df)[0])
    probabilities = model.predict_proba(row_df)[0]
    confidence = round(float(max(probabilities)), 4)

    risk_map = {
        "Sleep Apnea": "TINGGI",
        "Insomnia": "SEDANG",
        "None": "RENDAH",
    }
    return {
        "predicted_disorder": prediction,
        "confidence_score": confidence,
        "risk_level": risk_map.get(prediction, "SEDANG"),
    }


@tool
def search_sleep_hygiene_rag_tool(query: str) -> str:
    """Mencari panduan medis sleep hygiene, penanganan insomnia, eskalasi sleep apnea, atau wellness dari basis pengetahuan RAG."""
    chunks = retrieve_sleep_guide(query=query, top_k=2)
    return "\n\n---\n\n".join(chunks)