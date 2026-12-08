from database import get_db_stats, init_db
from graph import graf_pasien, graf_semua_pasien


def jalankan_demo_single():
    kasus_uji = [
        {
            "judul": "1. Kasus Sehat (None -> Wellness Coach -> Critic -> SQLite)",
            "data": {
                "Person ID": "8",
                "Gender": "Male",
                "Age": 29,
                "Occupation": "Doctor",
                "Sleep Duration": 7.8,
                "Quality of Sleep": 8,
                "Physical Activity Level": 75,
                "Stress Level": 4,
                "BMI Category": "Normal Weight",
                "Blood Pressure": "120/80",
                "Heart Rate": 70,
                "Daily Steps": 8000,
            },
        },
        {
            "judul": "2. Kasus Insomnia (-> RAG Advisor -> Critic -> SQLite)",
            "data": {
                "Person ID": "7",
                "Gender": "Male",
                "Age": 45,
                "Occupation": "Teacher",
                "Sleep Duration": 6.2,
                "Quality of Sleep": 5,
                "Physical Activity Level": 40,
                "Stress Level": 8,
                "BMI Category": "Overweight",
                "Blood Pressure": "130/85",
                "Heart Rate": 76,
                "Daily Steps": 4500,
            },
        },
        {
            "judul": "3. Kasus Sleep Apnea (-> Clinical Escalation -> Critic -> SQLite)",
            "data": {
                "Person ID": "4",
                "Gender": "Male",
                "Age": 52,
                "Occupation": "Nurse",
                "Sleep Duration": 5.9,
                "Quality of Sleep": 4,
                "Physical Activity Level": 30,
                "Stress Level": 8,
                "BMI Category": "Obese",
                "Blood Pressure": "140/95",
                "Heart Rate": 85,
                "Daily Steps": 3000,
            },
        },
        {
            "judul": "4. Kasus Data Tidak Valid (-> Review Node)",
            "data": {
                "Person ID": "ERR-99",
                "Gender": "Male",
                "Age": 200,
                "Occupation": "",
                "Sleep Duration": 7.0,
                "Quality of Sleep": 7,
                "Physical Activity Level": 60,
                "Stress Level": 5,
                "BMI Category": "Normal",
                "Blood Pressure": "120-80",
                "Heart Rate": 70,
                "Daily Steps": 7000,
            },
        },
    ]

    for kasus in kasus_uji:
        print(f"\n>>> {kasus['judul']}")
        out = graf_pasien.invoke({"raw_data": kasus["data"], "use_llm": True})
        print(out["final_report"])


def jalankan_demo_batch():
    print("\n\n>>> 5. UJI BATCH DARI SQLITE (15 PASIEN PROPORSIONAL + 2 INVALID)")
    out = graf_semua_pasien.invoke(
        {
            "jalankan_semua": True,
            "jumlah_sampel": 15,
            "sertakan_uji_invalid": True,
            "gunakan_llm": False,
        }
    )
    print("RINGKASAN BATCH :", out["ringkasan"])
    print("STATISTIK SQLITE:", out["statistik_db"])


if __name__ == "__main__":
    init_db()
    print("Statistik Awal SQLite:", get_db_stats())
    jalankan_demo_single()
    jalankan_demo_batch()