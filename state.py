from typing import TypedDict


class SleepAgentState(TypedDict, total=False):
    raw_data: dict                  # Input data mentah pasien
    use_llm: bool                   # True = Groq Tool-Calling + Reasoning; False = mode cepat/batch
    max_revisions: int              # Batas maksimal loop revisi antara Agen 3 & Agen 4 (default 2)
    cleaned_data: dict              # Hasil normalisasi biometrik dari Agen 1
    is_valid: bool                  # Status validitas data biometrik
    validation_notes: str           # Detail error jika data tidak valid
    patient_history: list[dict]     # Memory riwayat skrining pasien dari SQLite
    predicted_disorder: str         # None | Insomnia | Sleep Apnea | REVIEW
    confidence_score: float         # Skor keyakinan prediksi ML (0.0 - 1.0)
    risk_level: str                 # TINGGI | SEDANG | RENDAH | DATA_TIDAK_VALID
    diagnostic_reasoning: str       # Analisis pemicu risiko oleh Agen 2
    agent_path: str                 # Jalur Agen 3 yang dipilih (apnea / insomnia / wellness)
    tool_queries_used: list[str]    # Query RAG yang diputuskan secara otonom oleh Agen 3
    retrieved_context: list[str]    # Potongan dokumen RAG yang diambil
    recommendation: str             # Rencana intervensi dari Agen 3
    critique_passed: bool           # Keputusan Agen 4 Critic (True = lolos, False = revisi)
    critique_feedback: str          # Catatan kritik dari Agen 4 untuk perbaikan Agen 3
    revision_count: int             # Jumlah iterasi revisi yang sudah terjadi
    saved_screening_id: int         # ID record yang berhasil disimpan ke SQLite
    final_report: str               # Laporan akhir terstruktur