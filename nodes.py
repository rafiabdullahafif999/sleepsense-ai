import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq

from database import init_db, save_screening_result
from state import SleepAgentState
from tools import (
    predict_sleep_disorder_tool,
    query_patient_history_tool,
    search_sleep_hygiene_rag_tool,
)

load_dotenv()
init_db()


def _get_llm(temperature: float = 0.2):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("MASUKKAN_"):
        return None
    return ChatGroq(
        api_key=api_key,
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=temperature,
    )


# ==========================================
# AGEN 1: INTAKE, VALIDATOR & SQLITE MEMORY
# ==========================================
def normalisasi_biometrik(data: dict) -> dict:
    errors: list[str] = []
    cleaned: dict = {}

    def _to_float(key: str, min_val: float, max_val: float):
        raw = data.get(key)
        if raw is None or str(raw).strip() == "":
            errors.append(f"Field '{key}' kosong.")
            return None
        try:
            val = float(str(raw).strip())
        except ValueError:
            errors.append(f"Field '{key}' bukan angka valid ({raw}).")
            return None
        if not (min_val <= val <= max_val):
            errors.append(f"Field '{key}' ({val}) di luar rentang wajar [{min_val}-{max_val}].")
            return None
        return val

    cleaned["Person ID"] = str(data.get("Person ID", "N/A")).strip() or "N/A"

    gender = " ".join(str(data.get("Gender") or "").split()).title()
    occupation = " ".join(str(data.get("Occupation") or "").split()).title()
    bmi_raw = " ".join(str(data.get("BMI Category") or "").split()).title()
    bmi = "Normal" if bmi_raw == "Normal Weight" else bmi_raw

    if gender not in {"Male", "Female"}:
        errors.append(f"Field 'Gender' tidak valid ({gender or 'kosong'}).")
    if not occupation:
        errors.append("Field 'Occupation' kosong.")
    if bmi not in {"Normal", "Overweight", "Obese", "Underweight"}:
        errors.append(f"Field 'BMI Category' tidak valid ({bmi or 'kosong'}).")

    cleaned["Gender"] = gender
    cleaned["Occupation"] = occupation
    cleaned["BMI Category"] = bmi

    cleaned["Age"] = _to_float("Age", 10, 100)
    cleaned["Sleep Duration"] = _to_float("Sleep Duration", 1.0, 16.0)
    cleaned["Quality of Sleep"] = _to_float("Quality of Sleep", 1, 10)
    cleaned["Physical Activity Level"] = _to_float("Physical Activity Level", 0, 180)
    cleaned["Stress Level"] = _to_float("Stress Level", 1, 10)
    cleaned["Heart Rate"] = _to_float("Heart Rate", 35, 200)
    cleaned["Daily Steps"] = _to_float("Daily Steps", 0, 50000)

    bp_raw = str(data.get("Blood Pressure") or "").strip()
    if "/" not in bp_raw:
        errors.append(f"Format 'Blood Pressure' harus Sistolik/Diastolik (diterima: '{bp_raw}').")
        cleaned["Systolic_BP"] = None
        cleaned["Diastolic_BP"] = None
    else:
        parts = bp_raw.split("/", maxsplit=1)
        try:
            sys_bp = float(parts[0].strip())
            dia_bp = float(parts[1].strip())
            if not (70 <= sys_bp <= 240 and 40 <= dia_bp <= 150 and sys_bp > dia_bp):
                errors.append(f"Nilai tekanan darah ({bp_raw}) di luar rentang medis wajar.")
            cleaned["Systolic_BP"] = sys_bp
            cleaned["Diastolic_BP"] = dia_bp
        except ValueError:
            errors.append(f"Nilai tekanan darah tidak numerik ('{bp_raw}').")
            cleaned["Systolic_BP"] = None
            cleaned["Diastolic_BP"] = None

    cleaned["Blood Pressure"] = bp_raw

    return {
        "cleaned_data": cleaned,
        "is_valid": len(errors) == 0,
        "validation_notes": "Data valid." if not errors else " | ".join(errors),
    }


def intake_memory_agent(state: SleepAgentState) -> dict:
    """Agen 1: Normalisasi via LangChain RunnableLambda + cek Memory riwayat di SQLite."""
    cleaner = RunnableLambda(normalisasi_biometrik)
    result = cleaner.invoke(state.get("raw_data", {}))
    pid = result["cleaned_data"].get("Person ID", "N/A")

    history = query_patient_history_tool.invoke({"person_id": pid}) if result["is_valid"] else []
    result["patient_history"] = history
    result["revision_count"] = 0
    result["max_revisions"] = int(state.get("max_revisions", 2))
    result["tool_queries_used"] = []
    return result


def review_node(state: SleepAgentState) -> dict:
    notes = state.get("validation_notes", "Data biometrik tidak valid.")
    pid = state.get("cleaned_data", {}).get("Person ID", "N/A")
    report = (
        "[STATUS: PERLU TINJAUAN MANUAL / REVIEW]\n"
        f"ID Pasien : {pid}\n"
        f"Catatan   : {notes}\n"
        "Tindakan  : Lengkapi/perbaiki data biometrik sebelum skrining ulang."
    )
    return {
        "predicted_disorder": "REVIEW",
        "confidence_score": 0.0,
        "risk_level": "DATA_TIDAK_VALID",
        "diagnostic_reasoning": notes,
        "recommendation": f"Perbaiki input tidak valid: {notes}",
        "critique_passed": False,
        "critique_feedback": "Dilewati karena input tidak valid.",
        "final_report": report,
    }


# ==========================================
# AGEN 2: DIAGNOSTIC ANALYST (ML TOOL + REASONING)
# ==========================================
def diagnostic_analyst_agent(state: SleepAgentState) -> dict:
    """Agen 2: Memanggil ML Tool Random Forest & menganalisis pemicu risiko + riwayat DB."""
    d = state["cleaned_data"]
    ml_out = predict_sleep_disorder_tool.invoke(
        {
            "age": d["Age"],
            "sleep_duration": d["Sleep Duration"],
            "quality_of_sleep": d["Quality of Sleep"],
            "physical_activity_level": d["Physical Activity Level"],
            "stress_level": d["Stress Level"],
            "heart_rate": d["Heart Rate"],
            "daily_steps": d["Daily Steps"],
            "systolic_bp": d["Systolic_BP"],
            "diastolic_bp": d["Diastolic_BP"],
            "gender": d["Gender"],
            "occupation": d["Occupation"],
            "bmi_category": d["BMI Category"],
        }
    )

    history = state.get("patient_history", [])
    hist_summary = (
        f"Terdapat {len(history)} riwayat skrining sebelumnya (terakhir: {history[0]['predicted_disorder']} "
        f"pada {history[0]['created_at']})."
        if history
        else "Pasien belum memiliki riwayat skrining di database."
    )

    fallback_reasoning = (
        f"Model ML memprediksi '{ml_out['predicted_disorder']}' (keyakinan {ml_out['confidence_score']:.1%}, "
        f"risiko {ml_out['risk_level']}). Indikator utama: durasi tidur {d['Sleep Duration']} jam, "
        f"kualitas tidur {int(d['Quality of Sleep'])}/10, stres {int(d['Stress Level'])}/10, "
        f"tekanan darah {d['Blood Pressure']} mmHg, BMI {d['BMI Category']}. {hist_summary}"
    )

    reasoning = fallback_reasoning
    llm = _get_llm(temperature=0.2) if state.get("use_llm", True) else None
    if llm is not None:
        try:
            prompt = (
                "Anda adalah Agen Analis Diagnostik Tidur (SleepSense AI). "
                "Tulis analisis singkat 2-3 kalimat berbahasa Indonesia tentang faktor pemicu utama "
                "berdasarkan hasil ML, data biometrik, dan riwayat pasien berikut.\n"
                f"Hasil ML: {ml_out['predicted_disorder']} ({ml_out['confidence_score']:.1%})\n"
                f"Biometrik: Usia {int(d['Age'])}, Durasi Tidur {d['Sleep Duration']} jam, "
                f"Kualitas {int(d['Quality of Sleep'])}/10, Stres {int(d['Stress Level'])}/10, "
                f"Tekanan Darah {d['Blood Pressure']}, HR {int(d['Heart Rate'])} bpm, BMI {d['BMI Category']}.\n"
                f"Riwayat Database: {hist_summary}"
            )
            reasoning = llm.invoke(prompt).content.strip()
        except Exception:
            reasoning = fallback_reasoning

    return {
        "predicted_disorder": ml_out["predicted_disorder"],
        "confidence_score": ml_out["confidence_score"],
        "risk_level": ml_out["risk_level"],
        "diagnostic_reasoning": reasoning,
    }


# ==========================================
# AGEN 3: AUTONOMOUS TOOL-CALLING RAG ADVISORS
# ==========================================
def _run_agentic_rag_advisor(
    state: SleepAgentState,
    agent_path: str,
    role_prompt: str,
    default_query: str,
    fallback_text: str,
) -> dict:
    """Agen 3 memakai LLM Tool-Calling untuk mencari panduan RAG & menangani revisi dari Critic."""
    d = state["cleaned_data"]
    prior_feedback = state.get("critique_feedback", "")
    revision_num = state.get("revision_count", 0)
    queries_used = list(state.get("tool_queries_used", []))

    retrieved_chunks: list[str] = []
    recommendation = fallback_text

    llm = _get_llm(temperature=0.3) if state.get("use_llm", True) else None
    if llm is not None:
        try:
            llm_with_tools = llm.bind_tools([search_sleep_hygiene_rag_tool])
            revision_instruction = (
                f"\n\n[CATATAN REVISI KE-{revision_num} DARI AGEN CRITIC — WAJIB DIPERBAIKI]:\n{prior_feedback}"
                if revision_num > 0 and prior_feedback
                else ""
            )

            messages = [
                SystemMessage(
                    content=(
                        f"{role_prompt}\n"
                        "WAJIB panggil tool `search_sleep_hygiene_rag_tool` terlebih dahulu untuk mengambil "
                        "referensi panduan resmi sebelum menyusun rekomendasi. "
                        "Pastikan rekomendasi berbahasa Indonesia, konkret (3-4 poin), menyebut angka biometrik pasien, "
                        "dan diakhiri 1 kalimat disclaimer bahwa ini bukan diagnosis resmi dokter."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Profil Pasien: ID {d['Person ID']}, Usia {int(d['Age'])}, Pekerjaan {d['Occupation']}, "
                        f"Durasi Tidur {d['Sleep Duration']} jam, Kualitas {int(d['Quality of Sleep'])}/10, "
                        f"Stres {int(d['Stress Level'])}/10, TD {d['Blood Pressure']} mmHg, "
                        f"HR {int(d['Heart Rate'])} bpm, BMI {d['BMI Category']}, Langkah {int(d['Daily Steps'])}.\n"
                        f"Analisis Agen 2: {state.get('diagnostic_reasoning', '')}"
                        f"{revision_instruction}"
                    )
                ),
            ]

            ai_msg = llm_with_tools.invoke(messages)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []

            if tool_calls:
                messages.append(ai_msg)
                for tc in tool_calls:
                    llm_query = tc.get("args", {}).get("query", "")
                    # Kata kunci jalur (bahasa Indonesia) digabung karena TF-IDF hanya mencocokkan kata,
                    # sedangkan query dari LLM bisa berbahasa Inggris.
                    q = f"{default_query} {llm_query}".strip()
                    queries_used.append(q)
                    tool_output = search_sleep_hygiene_rag_tool.invoke({"query": q})
                    retrieved_chunks.append(tool_output)
                    messages.append(ToolMessage(content=tool_output, tool_call_id=tc["id"]))

                final_msg = llm.invoke(messages)
                recommendation = final_msg.content.strip()
            else:
                # Jika LLM menjawab langsung tanpa tool call, paksa retrieval RAG agar tetap grounded
                queries_used.append(default_query)
                rag_text = search_sleep_hygiene_rag_tool.invoke({"query": default_query})
                retrieved_chunks.append(rag_text)
                recommendation = ai_msg.content.strip() or fallback_text
        except Exception:
            queries_used.append(default_query)
            retrieved_chunks.append(search_sleep_hygiene_rag_tool.invoke({"query": default_query}))
            recommendation = fallback_text
    else:
        queries_used.append(default_query)
        retrieved_chunks.append(search_sleep_hygiene_rag_tool.invoke({"query": default_query}))

    return {
        "agent_path": agent_path,
        "tool_queries_used": queries_used,
        "retrieved_context": retrieved_chunks,
        "recommendation": recommendation,
    }


def apnea_escalation_agent(state: SleepAgentState) -> dict:
    d = state["cleaned_data"]
    fallback = (
        "ESKALASI KLINIS — INDIKASI SLEEP APNEA:\n"
        f"1. Indikator kritis: TD {d['Blood Pressure']} mmHg, BMI {d['BMI Category']}, durasi tidur {d['Sleep Duration']} jam, HR {int(d['Heart Rate'])} bpm.\n"
        "2. Rujukan Prioritas: Segera konsultasikan ke dokter spesialis paru/THT atau klinik tidur untuk evaluasi Polisomnografi (Sleep Study).\n"
        "3. Langkah Sementara: Tidur miring ke samping, hindari alkohol/obat penenang sebelum tidur, dan kelola berat badan bertahap.\n"
        "Disclaimer: Skrining ini bukan pengganti diagnosis resmi dokter."
    )
    return _run_agentic_rag_advisor(
        state=state,
        agent_path="apnea_escalation_agent",
        role_prompt="Anda adalah Agen Eskalasi Klinis Sleep Apnea. Wajib sertakan saran rujukan dokter/Polisomnografi.",
        default_query="Sleep Apnea rujukan medis polisomnografi tekanan darah tinggi BMI",
        fallback_text=fallback,
    )


def insomnia_advisor_agent(state: SleepAgentState) -> dict:
    d = state["cleaned_data"]
    fallback = (
        "RENCANA SLEEP HYGIENE — INDIKASI INSOMNIA:\n"
        f"1. Indikator utama: Durasi tidur {d['Sleep Duration']} jam, kualitas {int(d['Quality of Sleep'])}/10, stres {int(d['Stress Level'])}/10.\n"
        "2. Terapi Kontrol Stimulus: Tetapkan jadwal tidur konsisten, hentikan layar 60 menit sebelum tidur, dan keluar dari tempat tidur jika belum terlelap >20 menit.\n"
        "3. Manajemen Stres & Kafein: Lakukan pernapasan 4-7-8 sebelum tidur dan hindari kafein minimal 6 jam sebelum tidur.\n"
        "Disclaimer: Skrining ini bukan pengganti diagnosis resmi dokter."
    )
    return _run_agentic_rag_advisor(
        state=state,
        agent_path="insomnia_advisor_agent",
        role_prompt="Anda adalah Agen Sleep Hygiene Insomnia. Berikan protokol tidur praktis berbasis panduan RAG.",
        default_query="Insomnia terapi kontrol stimulus manajemen stres pernapasan sleep hygiene kafein",
        fallback_text=fallback,
    )


def wellness_coach_agent(state: SleepAgentState) -> dict:
    d = state["cleaned_data"]
    fallback = (
        "PANDUAN PEMELIHARAAN TIDUR (WELLNESS / NORMAL):\n"
        f"1. Profil sehat: Durasi tidur {d['Sleep Duration']} jam, kualitas {int(d['Quality of Sleep'])}/10, langkah harian {int(d['Daily Steps'])}.\n"
        "2. Pertahankan konsistensi jam tidur serta target 6.000-8.000 langkah harian.\n"
        "3. Dapatkan paparan sinar matahari pagi 15-30 menit dan pantau tekanan darah secara berkala.\n"
        "Disclaimer: Skrining ini bukan pengganti diagnosis resmi dokter."
    )
    return _run_agentic_rag_advisor(
        state=state,
        agent_path="wellness_coach_agent",
        role_prompt="Anda adalah Agen Wellness Tidur. Berikan saran pemeliharaan gaya hidup sehat berbasis panduan RAG.",
        default_query="Pemeliharaan kesehatan tidur wellness normal langkah harian cahaya matahari pagi",
        fallback_text=fallback,
    )


# ==========================================
# AGEN 4: CLINICAL CRITIC (FEEDBACK LOOP)
# ==========================================
def clinical_critic_agent(state: SleepAgentState) -> dict:
    """Agen 4: Mengaudit keamanan & kelengkapan rekomendasi Agen 3; memicu revisi jika belum lolos."""
    rec = state.get("recommendation", "")
    rec_lower = rec.lower()
    disorder = state.get("predicted_disorder", "None")
    current_rev = int(state.get("revision_count", 0))

    issues: list[str] = []
    if len(rec.strip()) < 80:
        issues.append("Rekomendasi terlalu singkat dan kurang operasional.")
    if not any(kw in rec_lower for kw in ("dokter", "diagnosis", "disclaimer", "medis")):
        issues.append("Belum mencantumkan disclaimer bahwa skrining bukan pengganti diagnosis resmi dokter.")
    if disorder == "Sleep Apnea" and not any(
        kw in rec_lower for kw in ("polisomnografi", "sleep study", "dokter", "klinik tidur")
    ):
        issues.append("Untuk risiko Sleep Apnea, wajib menyarankan rujukan dokter/Polisomnografi.")
    if disorder == "Insomnia" and not any(
        kw in rec_lower for kw in ("sleep hygiene", "kafein", "layar", "jadwal", "pernapasan", "stimulus")
    ):
        issues.append("Untuk risiko Insomnia, wajib memuat langkah konkret sleep hygiene atau kontrol stimulus.")

    # Evaluasi tambahan dengan LLM jika lolos cek aturan dasar
    llm = _get_llm(temperature=0.0) if (not issues and state.get("use_llm", True)) else None
    if llm is not None:
        try:
            critic_prompt = (
                "Anda adalah Agen Auditor Keamanan Klinis (Clinical Critic). "
                "Evaluasi rekomendasi berikut untuk pasien dengan prediksi "
                f"'{disorder}' (TD {state['cleaned_data']['Blood Pressure']}, "
                f"Durasi Tidur {state['cleaned_data']['Sleep Duration']} jam).\n\n"
                f"Rekomendasi Agen 3:\n{rec}\n\n"
                "Jawab HANYA dengan format:\n"
                "PASS | Alasan singkat\n"
                "atau\n"
                "REVISE | Poin spesifik yang harus diperbaiki"
            )
            verdict = llm.invoke(critic_prompt).content.strip()
            if verdict.upper().startswith("REVISE"):
                feedback = verdict.split("|", 1)[1].strip() if "|" in verdict else verdict
                issues.append(feedback)
        except Exception:
            pass

    if issues:
        return {
            "critique_passed": False,
            "critique_feedback": " | ".join(issues),
            "revision_count": current_rev + 1,
        }

    return {
        "critique_passed": True,
        "critique_feedback": "Lolos audit keamanan klinis dan kelengkapan panduan RAG.",
        "revision_count": current_rev,
    }


# ==========================================
# FINAL PERSISTENCE & REPORT SYNTHESIZER
# ==========================================
def save_report_node(state: SleepAgentState) -> dict:
    """Menyusun laporan akhir dan menyimpannya ke database SQLite."""
    d = state["cleaned_data"]
    history_count = len(state.get("patient_history", []))
    queries = ", ".join(state.get("tool_queries_used", [])) or "-"
    status_critic = "LOLOS" if state.get("critique_passed") else "BATAS_REVISI"

    report = (
        "================ LAPORAN SLEEPSENSE AI (AGENTIC MAS) ================\n"
        f"ID Pasien       : {d['Person ID']} ({d['Gender']}, {int(d['Age'])} thn, {d['Occupation']})\n"
        f"Riwayat DB Lalu : {history_count} catatan skrining sebelumnya\n"
        f"Biometrik       : TD {d['Blood Pressure']} mmHg | HR {int(d['Heart Rate'])} bpm | BMI {d['BMI Category']}\n"
        f"Pola Tidur      : {d['Sleep Duration']} jam (Kualitas {int(d['Quality of Sleep'])}/10) | Stres {int(d['Stress Level'])}/10\n"
        f"Prediksi ML     : {state['predicted_disorder']} (Keyakinan: {state['confidence_score']:.1%}) | Risiko: {state['risk_level']}\n"
        f"Analisis Agen 2 : {state['diagnostic_reasoning']}\n"
        f"Jalur Agen 3    : {state['agent_path']} | Query RAG: {queries}\n"
        f"Audit Agen 4    : {status_critic} (Revisi: {state.get('revision_count', 0)}x) — {state.get('critique_feedback', '')}\n"
        "---------------------------------------------------------------------\n"
        f"{state['recommendation']}\n"
        "====================================================================="
    )

    screening_id = save_screening_result(
        cleaned=d,
        predicted_disorder=state["predicted_disorder"],
        confidence_score=state["confidence_score"],
        risk_level=state["risk_level"],
        diagnostic_reasoning=state["diagnostic_reasoning"],
        agent_path=state["agent_path"],
        recommendation=state["recommendation"],
        critique_passed=bool(state.get("critique_passed", True)),
        critique_feedback=state.get("critique_feedback", ""),
        revision_count=int(state.get("revision_count", 0)),
        final_report=report,
    )

    return {
        "saved_screening_id": screening_id,
        "final_report": report,
    }