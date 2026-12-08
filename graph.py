from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from database import get_db_stats, get_proportional_patients, init_db
from nodes import (
    apnea_escalation_agent,
    clinical_critic_agent,
    diagnostic_analyst_agent,
    insomnia_advisor_agent,
    intake_memory_agent,
    review_node,
    save_report_node,
    wellness_coach_agent,
)
from state import SleepAgentState

init_db()


# ==========================================
# 3 LAPIS CONDITIONAL ROUTING
# ==========================================
def rute_validasi(state: SleepAgentState) -> str:
    """Routing 1: Pisahkan data biometrik valid vs tidak valid."""
    return "diagnostic_analyst_agent" if state.get("is_valid", False) else "review_node"


def rute_intervensi(state: SleepAgentState) -> str:
    """Routing 2: Arahkan ke Agen 3 spesialis berdasarkan hasil prediksi ML."""
    disorder = state.get("predicted_disorder", "None")
    if disorder == "Sleep Apnea":
        return "apnea_escalation_agent"
    if disorder == "Insomnia":
        return "insomnia_advisor_agent"
    return "wellness_coach_agent"


def rute_feedback_critic(state: SleepAgentState) -> str:
    """Routing 3 (Cyclic Feedback Loop): Jika Critic menolak, kembalikan ke Agen 3 untuk revisi."""
    passed = state.get("critique_passed", True)
    rev_count = int(state.get("revision_count", 0))
    max_rev = int(state.get("max_revisions", 2))

    if not passed and rev_count <= max_rev:
        return state.get("agent_path", "wellness_coach_agent")
    return "save_report_node"


# ==========================================
# GRAPH 1: PROSES SATU PASIEN (graf_pasien)
# ==========================================
alur_pasien = StateGraph(SleepAgentState)

alur_pasien.add_node("intake_memory_agent", intake_memory_agent)
alur_pasien.add_node("review_node", review_node)
alur_pasien.add_node("diagnostic_analyst_agent", diagnostic_analyst_agent)
alur_pasien.add_node("apnea_escalation_agent", apnea_escalation_agent)
alur_pasien.add_node("insomnia_advisor_agent", insomnia_advisor_agent)
alur_pasien.add_node("wellness_coach_agent", wellness_coach_agent)
alur_pasien.add_node("clinical_critic_agent", clinical_critic_agent)
alur_pasien.add_node("save_report_node", save_report_node)

alur_pasien.add_edge(START, "intake_memory_agent")

alur_pasien.add_conditional_edges(
    "intake_memory_agent",
    rute_validasi,
    {
        "review_node": "review_node",
        "diagnostic_analyst_agent": "diagnostic_analyst_agent",
    },
)

alur_pasien.add_conditional_edges(
    "diagnostic_analyst_agent",
    rute_intervensi,
    {
        "apnea_escalation_agent": "apnea_escalation_agent",
        "insomnia_advisor_agent": "insomnia_advisor_agent",
        "wellness_coach_agent": "wellness_coach_agent",
    },
)

alur_pasien.add_edge("apnea_escalation_agent", "clinical_critic_agent")
alur_pasien.add_edge("insomnia_advisor_agent", "clinical_critic_agent")
alur_pasien.add_edge("wellness_coach_agent", "clinical_critic_agent")

alur_pasien.add_conditional_edges(
    "clinical_critic_agent",
    rute_feedback_critic,
    {
        "apnea_escalation_agent": "apnea_escalation_agent",
        "insomnia_advisor_agent": "insomnia_advisor_agent",
        "wellness_coach_agent": "wellness_coach_agent",
        "save_report_node": "save_report_node",
    },
)

alur_pasien.add_edge("save_report_node", END)
alur_pasien.add_edge("review_node", END)

graf_pasien = alur_pasien.compile()


# ==========================================
# GRAPH 2: BATCH DARI DATABASE SQLITE (graf_semua_pasien)
# ==========================================
class BatchState(TypedDict, total=False):
    jalankan_semua: bool
    jumlah_sampel: int
    sertakan_uji_invalid: bool
    gunakan_llm: bool
    hasil: list[dict]
    ringkasan: dict
    statistik_db: dict


def proses_semua_pasien(state: BatchState) -> dict:
    if not state.get("jalankan_semua", True):
        return {"hasil": [], "ringkasan": {}, "statistik_db": get_db_stats()}

    records = get_proportional_patients(int(state.get("jumlah_sampel", 15)))

    if state.get("sertakan_uji_invalid", True):
        records.append(
            {
                "Person ID": "ERR-01",
                "Gender": "Male",
                "Age": 32,
                "Occupation": "",
                "Sleep Duration": 6.5,
                "Quality of Sleep": 6,
                "Physical Activity Level": 45,
                "Stress Level": 7,
                "BMI Category": "Normal",
                "Blood Pressure": "120-80",
                "Heart Rate": 72,
                "Daily Steps": 6000,
            }
        )
        records.append(
            {
                "Person ID": "ERR-02",
                "Gender": "Female",
                "Age": 150,
                "Occupation": "Nurse",
                "Sleep Duration": 7.0,
                "Quality of Sleep": 7,
                "Physical Activity Level": 50,
                "Stress Level": 5,
                "BMI Category": "Normal",
                "Blood Pressure": "80/130",
                "Heart Rate": 70,
                "Daily Steps": 7000,
            }
        )

    use_llm = bool(state.get("gunakan_llm", False))
    hasil = []
    for row in records:
        out = graf_pasien.invoke({"raw_data": row, "use_llm": use_llm})
        hasil.append(
            {
                "person_id": out["cleaned_data"].get("Person ID"),
                "valid": out["is_valid"],
                "predicted_disorder": out["predicted_disorder"],
                "confidence": out["confidence_score"],
                "risk_level": out["risk_level"],
                "revisions": out.get("revision_count", 0),
                "saved_screening_id": out.get("saved_screening_id"),
            }
        )

    ringkasan = {
        "total_diproses": len(hasil),
        "None": sum(r["predicted_disorder"] == "None" for r in hasil),
        "Insomnia": sum(r["predicted_disorder"] == "Insomnia" for r in hasil),
        "Sleep Apnea": sum(r["predicted_disorder"] == "Sleep Apnea" for r in hasil),
        "REVIEW": sum(r["predicted_disorder"] == "REVIEW" for r in hasil),
    }

    return {
        "hasil": hasil,
        "ringkasan": ringkasan,
        "statistik_db": get_db_stats(),
    }


alur_semua = StateGraph(BatchState)
alur_semua.add_node("proses_semua_pasien", proses_semua_pasien)
alur_semua.add_edge(START, "proses_semua_pasien")
alur_semua.add_edge("proses_semua_pasien", END)

graf_semua_pasien = alur_semua.compile()