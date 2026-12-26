import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "sleepsense.db"
CSV_PATH = BASE_DIR / "data" / "Sleep_health_and_lifestyle_dataset.csv"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Inisialisasi 3 tabel SQLite dan seed otomatis dari dataset Kaggle."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                person_id TEXT PRIMARY KEY,
                gender TEXT,
                age INTEGER,
                occupation TEXT,
                sleep_duration REAL,
                quality_of_sleep INTEGER,
                physical_activity_level INTEGER,
                stress_level INTEGER,
                bmi_category TEXT,
                blood_pressure TEXT,
                heart_rate INTEGER,
                daily_steps INTEGER,
                ground_truth_disorder TEXT
            );

            CREATE TABLE IF NOT EXISTS screening_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                predicted_disorder TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                diagnostic_reasoning TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS intervention_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                screening_id INTEGER NOT NULL,
                person_id TEXT NOT NULL,
                agent_path TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                critique_passed INTEGER NOT NULL,
                critique_feedback TEXT,
                revision_count INTEGER NOT NULL,
                final_report TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (screening_id) REFERENCES screening_history(id)
            );
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        if count == 0 and CSV_PATH.exists():
            seed_patients_from_csv(conn)


def seed_patients_from_csv(conn: sqlite3.Connection) -> int:
    df = pd.read_csv(CSV_PATH)
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None").astype(str).str.strip()
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"}).str.strip()

    rows = [
        (
            str(r["Person ID"]).strip(),
            str(r["Gender"]).strip(),
            int(r["Age"]),
            str(r["Occupation"]).strip(),
            float(r["Sleep Duration"]),
            int(r["Quality of Sleep"]),
            int(r["Physical Activity Level"]),
            int(r["Stress Level"]),
            str(r["BMI Category"]).strip(),
            str(r["Blood Pressure"]).strip(),
            int(r["Heart Rate"]),
            int(r["Daily Steps"]),
            str(r["Sleep Disorder"]).strip(),
        )
        for _, r in df.iterrows()
    ]

    conn.executemany(
        """
        INSERT OR IGNORE INTO patients (
            person_id, gender, age, occupation, sleep_duration, quality_of_sleep,
            physical_activity_level, stress_level, bmi_category, blood_pressure,
            heart_rate, daily_steps, ground_truth_disorder
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def get_patient_history(person_id: str, limit: int = 3) -> list[dict]:
    """Mengambil riwayat skrining pasien sebagai Memory jangka panjang agen."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, predicted_disorder, confidence_score, risk_level, created_at
            FROM screening_history
            WHERE person_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (str(person_id).strip(), limit),
        ).fetchall()
    return [dict(row) for row in rows]


def upsert_patient(cleaned: dict) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO patients (
                person_id, gender, age, occupation, sleep_duration, quality_of_sleep,
                physical_activity_level, stress_level, bmi_category, blood_pressure,
                heart_rate, daily_steps, ground_truth_disorder
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(
                (SELECT ground_truth_disorder FROM patients WHERE person_id = ?), 'Unknown'
            ))
            ON CONFLICT(person_id) DO UPDATE SET
                gender = excluded.gender,
                age = excluded.age,
                occupation = excluded.occupation,
                sleep_duration = excluded.sleep_duration,
                quality_of_sleep = excluded.quality_of_sleep,
                physical_activity_level = excluded.physical_activity_level,
                stress_level = excluded.stress_level,
                bmi_category = excluded.bmi_category,
                blood_pressure = excluded.blood_pressure,
                heart_rate = excluded.heart_rate,
                daily_steps = excluded.daily_steps
            """,
            (
                cleaned["Person ID"],
                cleaned["Gender"],
                int(cleaned["Age"]),
                cleaned["Occupation"],
                float(cleaned["Sleep Duration"]),
                int(cleaned["Quality of Sleep"]),
                int(cleaned["Physical Activity Level"]),
                int(cleaned["Stress Level"]),
                cleaned["BMI Category"],
                cleaned["Blood Pressure"],
                int(cleaned["Heart Rate"]),
                int(cleaned["Daily Steps"]),
                cleaned["Person ID"],
            ),
        )
        conn.commit()


def save_screening_result(
    cleaned: dict,
    predicted_disorder: str,
    confidence_score: float,
    risk_level: str,
    diagnostic_reasoning: str,
    agent_path: str,
    recommendation: str,
    critique_passed: bool,
    critique_feedback: str,
    revision_count: int,
    final_report: str,
) -> int:
    """Menyimpan hasil skrining dan log intervensi agen ke SQLite."""
    init_db()
    upsert_patient(cleaned)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO screening_history (
                person_id, predicted_disorder, confidence_score, risk_level,
                diagnostic_reasoning, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned["Person ID"],
                predicted_disorder,
                float(confidence_score),
                risk_level,
                diagnostic_reasoning,
                now,
            ),
        )
        screening_id = cur.lastrowid

        conn.execute(
            """
            INSERT INTO intervention_logs (
                screening_id, person_id, agent_path, recommendation,
                critique_passed, critique_feedback, revision_count,
                final_report, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                screening_id,
                cleaned["Person ID"],
                agent_path,
                recommendation,
                1 if critique_passed else 0,
                critique_feedback,
                int(revision_count),
                final_report,
                now,
            ),
        )
        conn.commit()
    return int(screening_id)


def get_proportional_patients(total_target: int = 15) -> list[dict]:
    """Mengambil sampel pasien dengan jumlah per kelas sebanding dengan distribusi di tabel patients."""
    init_db()
    labels = ("None", "Insomnia", "Sleep Apnea")
    records: list[dict] = []

    with get_connection() as conn:
        counts = {
            label: conn.execute(
                "SELECT COUNT(*) FROM patients WHERE ground_truth_disorder = ?", (label,)
            ).fetchone()[0]
            for label in labels
        }
        total = sum(counts.values())
        if total == 0:
            return records

        # Alokasi proporsional (sisa terbesar), minimal 1 pasien untuk tiap kelas yang ada
        target = min(max(total_target, 3), total)
        quota = {label: target * counts[label] / total for label in labels}
        alloc = {label: max(1, int(quota[label])) if counts[label] else 0 for label in labels}
        while sum(alloc.values()) < target:
            label = max(
                (l for l in labels if alloc[l] < counts[l]), key=lambda l: quota[l] - alloc[l]
            )
            alloc[label] += 1
        while sum(alloc.values()) > target:
            label = max((l for l in labels if alloc[l] > 1), key=lambda l: alloc[l] - quota[l])
            alloc[label] -= 1

        for label in labels:
            rows = conn.execute(
                """
                SELECT * FROM patients
                WHERE ground_truth_disorder = ?
                LIMIT ?
                """,
                (label, alloc[label]),
            ).fetchall()
            for r in rows:
                records.append(
                    {
                        "Person ID": r["person_id"],
                        "Gender": r["gender"],
                        "Age": r["age"],
                        "Occupation": r["occupation"],
                        "Sleep Duration": r["sleep_duration"],
                        "Quality of Sleep": r["quality_of_sleep"],
                        "Physical Activity Level": r["physical_activity_level"],
                        "Stress Level": r["stress_level"],
                        "BMI Category": r["bmi_category"],
                        "Blood Pressure": r["blood_pressure"],
                        "Heart Rate": r["heart_rate"],
                        "Daily Steps": r["daily_steps"],
                    }
                )
    return records


def get_db_stats() -> dict:
    init_db()
    with get_connection() as conn:
        return {
            "total_patients": conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
            "total_screenings": conn.execute("SELECT COUNT(*) FROM screening_history").fetchone()[0],
            "total_interventions": conn.execute("SELECT COUNT(*) FROM intervention_logs").fetchone()[0],
        }


if __name__ == "__main__":
    init_db()
    print("Database SQLite siap:", DB_PATH)
    print("Statistik awal:", get_db_stats())