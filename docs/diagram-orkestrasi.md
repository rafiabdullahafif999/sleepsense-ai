# Diagram Orkestrasi SleepSense AI

Diagram berikut merangkum alur yang dirangkai dalam `graph.py`. Agen menggunakan state bersama `SleepAgentState` yang didefinisikan dalam `state.py`.

## Graf skrining satu pasien

```mermaid
flowchart TD
    START([Mulai]) --> intake[intake_memory_agent<br/>Normalisasi, validasi, dan riwayat SQLite]

    intake -->|Data valid| diagnostic[diagnostic_analyst_agent<br/>Prediksi Random Forest dan analisis risiko]
    intake -->|Data tidak valid| review[review_node<br/>Laporan perlu tinjauan manual]
    review --> END_REVIEW([Selesai])

    diagnostic -->|Sleep Apnea| apnea[apnea_escalation_agent<br/>RAG dan eskalasi klinis]
    diagnostic -->|Insomnia| insomnia[insomnia_advisor_agent<br/>RAG dan saran sleep hygiene]
    diagnostic -->|None / normal| wellness[wellness_coach_agent<br/>RAG dan pemeliharaan tidur]

    apnea --> critic[clinical_critic_agent<br/>Audit keamanan dan kelengkapan]
    insomnia --> critic
    wellness --> critic

    critic -->|Belum lolos dan masih ada jatah revisi| revise{Kembali ke agen spesialis<br/>sesuai agent_path}
    revise --> apnea
    revise --> insomnia
    revise --> wellness
    critic -->|Lolos atau batas revisi tercapai| save[save_report_node<br/>Susun laporan dan simpan ke SQLite]
    save --> END([Selesai])
```

Cabang review mengakhiri proses tanpa melewati agen diagnosis, spesialis, critic, atau penyimpanan laporan. Pada cabang valid, hasil prediksi menentukan agen spesialis yang dijalankan. Jika critic menolak rekomendasi, state membawa feedback kembali ke agen spesialis untuk revisi sampai lolos atau batas revisi tercapai.

## Graf batch pasien

```mermaid
flowchart LR
    START_BATCH([Mulai]) --> process[proses_semua_pasien<br/>Ambil sampel proporsional dari SQLite]
    process --> invalid{Sertakan data invalid?}
    invalid -->|Ya| add_invalid[Tambahkan dua kasus invalid]
    invalid -->|Tidak| run
    add_invalid --> run[Untuk setiap pasien, panggil graf skrining satu pasien]
    run --> summarize[Hitung ringkasan hasil dan statistik SQLite]
    summarize --> END_BATCH([Selesai])
```

Graf batch memanggil `graf_pasien` untuk setiap data yang diproses, lalu mengumpulkan hasil dan statistik database. Jika pengujian invalid diaktifkan, dua kasus invalid ditambahkan ke daftar batch; keduanya berakhir melalui `review_node` pada graf skrining pasien.

## Pemetaan komponen

| Komponen | Tanggung jawab |
|---|---|
| `intake_memory_agent` | Menormalkan dan memvalidasi data biometrik serta mengambil riwayat pasien dari SQLite. |
| `diagnostic_analyst_agent` | Memanggil model Random Forest dan merangkum faktor risiko. |
| Agen spesialis | Memilih rekomendasi wellness, insomnia, atau eskalasi sleep apnea; menggunakan retrieval RAG dan LLM Groq jika diaktifkan. |
| `clinical_critic_agent` | Memeriksa kelengkapan dan keamanan rekomendasi serta memberi feedback revisi. |
| `save_report_node` | Menyusun laporan akhir dan menyimpan hasil skrining valid ke SQLite. |
| `review_node` | Menyampaikan catatan untuk data invalid dan menghentikan alur. |

Prediksi aplikasi merupakan skrining awal dan edukasi preventif, bukan diagnosis medis.
