(() => {
  "use strict";

  const PRESETS = {
    healthy: {
      "Person ID": "8",
      Gender: "Male",
      Age: 29,
      Occupation: "Doctor",
      "Sleep Duration": 7.8,
      "Quality of Sleep": 8,
      "Physical Activity Level": 75,
      "Stress Level": 4,
      "BMI Category": "Normal",
      "Blood Pressure": "120/80",
      "Heart Rate": 70,
      "Daily Steps": 8000,
    },
    insomnia: {
      "Person ID": "7",
      Gender: "Male",
      Age: 45,
      Occupation: "Teacher",
      "Sleep Duration": 6.2,
      "Quality of Sleep": 5,
      "Physical Activity Level": 40,
      "Stress Level": 8,
      "BMI Category": "Overweight",
      "Blood Pressure": "130/85",
      "Heart Rate": 76,
      "Daily Steps": 4500,
    },
    apnea: {
      "Person ID": "4",
      Gender: "Male",
      Age: 52,
      Occupation: "Nurse",
      "Sleep Duration": 5.9,
      "Quality of Sleep": 4,
      "Physical Activity Level": 30,
      "Stress Level": 8,
      "BMI Category": "Obese",
      "Blood Pressure": "140/95",
      "Heart Rate": 85,
      "Daily Steps": 3000,
    },
    invalid: {
      "Person ID": "ERR-99",
      Gender: "Male",
      Age: 200,
      Occupation: "",
      "Sleep Duration": 7.0,
      "Quality of Sleep": 7,
      "Physical Activity Level": 60,
      "Stress Level": 5,
      "BMI Category": "Normal",
      "Blood Pressure": "120-80",
      "Heart Rate": 70,
      "Daily Steps": 7000,
    },
  };

  const FIELD_IDS = {
    "Person ID": "person_id",
    Gender: "gender",
    Age: "age",
    Occupation: "occupation",
    "Sleep Duration": "sleep_duration",
    "Quality of Sleep": "quality_of_sleep",
    "Physical Activity Level": "physical_activity",
    "Stress Level": "stress_level",
    "BMI Category": "bmi_category",
    "Blood Pressure": "blood_pressure",
    "Heart Rate": "heart_rate",
    "Daily Steps": "daily_steps",
  };

  let historyCache = [];
  let searchDebounce = null;

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getDisorderMeta(disorder) {
    if (disorder === "None") {
      return { toneClass: "tone-safe", badgeClass: "status-safe", label: "None (Normal)" };
    }
    if (disorder === "Insomnia") {
      return { toneClass: "tone-insomnia", badgeClass: "status-insomnia", label: "Insomnia" };
    }
    if (disorder === "Sleep Apnea") {
      return { toneClass: "tone-apnea", badgeClass: "status-apnea", label: "Sleep Apnea" };
    }
    return { toneClass: "tone-apnea", badgeClass: "status-apnea", label: disorder || "REVIEW" };
  }

  function getRiskBadgeClass(riskLevel) {
    if (riskLevel === "RENDAH") return "status-safe";
    if (riskLevel === "SEDANG") return "status-insomnia";
    if (riskLevel === "TINGGI" || riskLevel === "DATA_TIDAK_VALID") return "status-apnea";
    return "status-neutral";
  }

  function getSpecialistLabel(agentPath) {
    if (agentPath === "apnea_escalation_agent") return "Eskalasi Klinis Sleep Apnea";
    if (agentPath === "insomnia_advisor_agent") return "Sleep Hygiene Insomnia";
    if (agentPath === "wellness_coach_agent") return "Wellness Coaching";
    return "Review Data Invalid";
  }

  function showAlert(el, message, type = "info") {
    el.textContent = message;
    el.className = `inline-alert alert-${type}`;
  }

  function hideAlert(el) {
    el.className = "inline-alert hidden";
    el.textContent = "";
  }

  function setButtonLoading(button, isLoading, loadingText, defaultText) {
    button.disabled = isLoading;
    const spinner = button.querySelector(".btn-spinner");
    const label = button.querySelector(".btn-label");
    if (spinner) spinner.classList.toggle("hidden", !isLoading);
    if (label) label.textContent = isLoading ? loadingText : defaultText;
  }

  function updateStatsUI(stats) {
    if (!stats) return;
    $("header-patients").textContent = stats.total_patients ?? "-";
    $("header-screenings").textContent = stats.total_screenings ?? "-";
    $("stat-total-patients").textContent = stats.total_patients ?? "-";
    $("stat-total-screenings").textContent = stats.total_screenings ?? "-";
    $("stat-total-interventions").textContent = stats.total_interventions ?? "-";
  }

  function applyFormData(data) {
    Object.entries(FIELD_IDS).forEach(([key, domId]) => {
      const el = $(domId);
      if (!el) return;
      const val = data[key];
      if (key === "BMI Category" && val === "Normal Weight") {
        el.value = "Normal";
      } else {
        el.value = val ?? "";
      }
    });
  }

  function collectFormData() {
    const rawData = {};
    Object.entries(FIELD_IDS).forEach(([key, domId]) => {
      rawData[key] = $(domId).value;
    });
    return {
      raw_data: rawData,
      use_llm: $("use_llm").checked,
      max_revisions: Number($("max_revisions").value || 2),
    };
  }

  function renderRecommendation(targetEl, text) {
    const raw = String(text || "").trim();
    if (!raw) {
      targetEl.textContent = "-";
      return;
    }

    const lines = raw.split(/\r?\n/);
    const disclaimerLines = [];
    const mainLines = [];

    lines.forEach((line) => {
      if (/\bdisclaimer\b/i.test(line)) {
        disclaimerLines.push(line.trim());
      } else {
        mainLines.push(line);
      }
    });

    const mainText = mainLines.join("\n").trim();
    let html = `<div>${escapeHtml(mainText || raw)}</div>`;
    if (disclaimerLines.length > 0) {
      html += `<div class="disclaimer-callout">${escapeHtml(disclaimerLines.join(" "))}</div>`;
    }
    targetEl.innerHTML = html;
  }

  function renderScreeningResult(result) {
    $("results-empty").classList.add("hidden");
    $("results-container").classList.remove("hidden");

    const disorder = result.predicted_disorder || "REVIEW";
    const meta = getDisorderMeta(disorder);
    const confidence = Number(result.confidence_score || 0);
    const confidencePct = `${(confidence * 100).toFixed(1)}%`;
    const riskLevel = result.risk_level || "DATA_TIDAK_VALID";
    const cleaned = result.cleaned_data || {};

    const banner = $("summary-banner");
    banner.className = `card summary-card ${meta.toneClass}`;

    $("res-disorder").textContent = meta.label;
    const riskBadge = $("res-risk-badge");
    riskBadge.textContent = `Risiko: ${riskLevel}`;
    riskBadge.className = `status-badge ${getRiskBadgeClass(riskLevel)}`;

    $("res-screening-id").textContent =
      result.saved_screening_id !== undefined && result.saved_screening_id !== null
        ? `#${result.saved_screening_id}`
        : "Tidak disimpan (REVIEW)";

    const ageText = cleaned.Age !== null && cleaned.Age !== undefined ? `${Math.round(cleaned.Age)} thn` : "? thn";
    $("res-person-summary").textContent = `${cleaned["Person ID"] || "-"} (${cleaned.Gender || "-"}, ${ageText})`;

    $("res-confidence-text").textContent = confidencePct;
    $("res-confidence-bar").style.width = `${Math.max(0, Math.min(100, confidence * 100))}%`;

    // Agen 1: Intake & Memory
    const isValid = Boolean(result.is_valid);
    const validBadge = $("res-valid-badge");
    validBadge.textContent = isValid ? "VALID" : "TIDAK VALID";
    validBadge.className = `status-badge ${isValid ? "status-safe" : "status-apnea"}`;
    $("res-validation-notes").textContent = result.validation_notes || "-";

    const history = Array.isArray(result.patient_history) ? result.patient_history : [];
    $("res-history-count").textContent = `${history.length} catatan`;
    const historyList = $("res-history-list");
    if (history.length === 0) {
      historyList.innerHTML = `<div class="history-empty">Belum ada riwayat skrining sebelumnya di SQLite (kunjungan pertama atau input invalid).</div>`;
    } else {
      historyList.innerHTML = history
        .map((item) => {
          const itemMeta = getDisorderMeta(item.predicted_disorder);
          const conf = `${(Number(item.confidence_score || 0) * 100).toFixed(1)}%`;
          return `
            <div class="history-item">
              <div>
                <strong>#${escapeHtml(item.id)}</strong> &middot;
                <span class="status-badge ${itemMeta.badgeClass}">${escapeHtml(item.predicted_disorder)}</span>
                <span style="margin-left:0.35rem;color:var(--text-secondary);">(${conf}, ${escapeHtml(item.risk_level)})</span>
              </div>
              <span style="color:var(--text-muted);font-size:0.75rem;">${escapeHtml(item.created_at)}</span>
            </div>
          `;
        })
        .join("");
    }

    // Agen 2: Diagnostic Analyst
    const mlMini = $("res-ml-mini-badge");
    mlMini.textContent = isValid ? `${disorder} · ${confidencePct}` : "Dilewati";
    mlMini.className = `status-badge ${isValid ? meta.badgeClass : "status-neutral"}`;
    $("res-diagnostic-reasoning").textContent = result.diagnostic_reasoning || "-";

    // Agen 3: Specialist RAG Advisor
    const agentPath = result.agent_path || "review_node";
    $("res-agent-path").textContent = agentPath;
    const specBadge = $("res-specialist-badge");
    specBadge.textContent = getSpecialistLabel(agentPath);
    specBadge.className = `status-badge ${isValid ? meta.badgeClass : "status-apnea"}`;

    const queries = Array.isArray(result.tool_queries_used) ? result.tool_queries_used : [];
    const queriesEl = $("res-rag-queries");
    if (queries.length === 0) {
      queriesEl.innerHTML = `<span class="history-empty">Tidak ada query RAG yang dijalankan.</span>`;
    } else {
      queriesEl.innerHTML = queries.map((q) => `<span class="query-chip">${escapeHtml(q)}</span>`).join("");
    }

    renderRecommendation($("res-recommendation"), result.recommendation);

    const contexts = Array.isArray(result.retrieved_context) ? result.retrieved_context : [];
    $("res-rag-count").textContent = contexts.length;
    const contextWrap = $("res-rag-context-wrap");
    if (contexts.length === 0) {
      contextWrap.classList.add("hidden");
    } else {
      contextWrap.classList.remove("hidden");
      $("res-rag-context").innerHTML = contexts
        .map((chunk) => `<div class="rag-chunk">${escapeHtml(chunk)}</div>`)
        .join("");
    }

    // Agen 4: Clinical Critic
    const revCount = Number(result.revision_count || 0);
    $("res-revision-pill").textContent = `Revisi: ${revCount}x`;
    const criticBadge = $("res-critic-badge");
    if (!isValid) {
      criticBadge.textContent = "Dilewati (Invalid)";
      criticBadge.className = "status-badge status-neutral";
    } else if (result.critique_passed) {
      criticBadge.textContent = "LOLOS AUDIT";
      criticBadge.className = "status-badge status-safe";
    } else {
      criticBadge.textContent = "BATAS REVISI";
      criticBadge.className = "status-badge status-insomnia";
    }
    $("res-critic-feedback").textContent = result.critique_feedback || "-";

    // Full Report
    $("res-final-report").textContent = result.final_report || "-";
  }

  async function fetchHistoryAndStats() {
    const personId = encodeURIComponent($("filter-person-id").value.trim());
    const disorder = encodeURIComponent($("filter-disorder").value);
    try {
      const resp = await fetch(`/api/history?person_id=${personId}&disorder=${disorder}&limit=120`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Gagal memuat riwayat");

      updateStatsUI(data.stats);
      historyCache = Array.isArray(data.records) ? data.records : [];
      renderHistoryTable(historyCache);
    } catch (err) {
      $("history-table-body").innerHTML = `<tr><td colspan="10" class="table-empty">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  function renderHistoryTable(records) {
    const tbody = $("history-table-body");
    if (!records || records.length === 0) {
      tbody.innerHTML = `<tr><td colspan="10" class="table-empty">Tidak ada catatan skrining yang cocok.</td></tr>`;
      return;
    }

    tbody.innerHTML = records
      .map((row, idx) => {
        const meta = getDisorderMeta(row.predicted_disorder);
        const conf = `${(Number(row.confidence_score || 0) * 100).toFixed(1)}%`;
        const criticPassed = row.critique_passed === 1 || row.critique_passed === true;
        return `
          <tr>
            <td><strong>#${escapeHtml(row.id)}</strong></td>
            <td><code>${escapeHtml(row.person_id)}</code></td>
            <td><span class="status-badge ${meta.badgeClass}">${escapeHtml(row.predicted_disorder)}</span></td>
            <td>${conf}</td>
            <td><span class="status-badge ${getRiskBadgeClass(row.risk_level)}">${escapeHtml(row.risk_level)}</span></td>
            <td><code>${escapeHtml(row.agent_path || "-")}</code></td>
            <td>
              <span class="status-badge ${criticPassed ? "status-safe" : "status-insomnia"}">
                ${criticPassed ? "LOLOS" : "REVISI"}
              </span>
            </td>
            <td>${escapeHtml(row.revision_count ?? 0)}x</td>
            <td style="white-space:nowrap;color:var(--text-muted);">${escapeHtml(row.created_at)}</td>
            <td>
              <button type="button" class="btn-secondary btn-sm btn-view-detail" data-idx="${idx}">Detail</button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function openDetailModal(row) {
    $("modal-title").textContent = `Detail Skrining #${row.id} — Pasien ${row.person_id}`;
    $("modal-subtitle").textContent = `${row.predicted_disorder} (${(Number(row.confidence_score || 0) * 100).toFixed(1)}%) · Risiko ${row.risk_level} · ${row.created_at}`;
    $("modal-reasoning").textContent = row.diagnostic_reasoning || "-";
    renderRecommendation($("modal-recommendation"), row.recommendation || "-");
    const criticText = row.critique_passed ? "LOLOS" : "BATAS_REVISI";
    $("modal-critic").textContent = `${criticText} (${row.revision_count ?? 0}x revisi) — ${row.critique_feedback || "-"}`;
    $("modal-report").textContent = row.final_report || "-";
    $("detail-modal").classList.remove("hidden");
  }

  function renderBatchOutput(data) {
    const ringkasan = data.ringkasan || {};
    const hasil = Array.isArray(data.hasil) ? data.hasil : [];

    $("batch-summary-pills").innerHTML = `
      <span class="summary-pill">Total Diproses: <strong>${escapeHtml(ringkasan.total_diproses ?? hasil.length)}</strong></span>
      <span class="summary-pill status-safe">None: <strong>${escapeHtml(ringkasan.None ?? 0)}</strong></span>
      <span class="summary-pill status-insomnia">Insomnia: <strong>${escapeHtml(ringkasan.Insomnia ?? 0)}</strong></span>
      <span class="summary-pill status-apnea">Sleep Apnea: <strong>${escapeHtml(ringkasan["Sleep Apnea"] ?? 0)}</strong></span>
      <span class="summary-pill status-neutral">REVIEW (Invalid): <strong>${escapeHtml(ringkasan.REVIEW ?? 0)}</strong></span>
    `;

    $("batch-table-body").innerHTML = hasil
      .map((item) => {
        const meta = getDisorderMeta(item.predicted_disorder);
        const conf = `${(Number(item.confidence || 0) * 100).toFixed(1)}%`;
        return `
          <tr>
            <td><code>${escapeHtml(item.person_id)}</code></td>
            <td>
              <span class="status-badge ${item.valid ? "status-safe" : "status-apnea"}">
                ${item.valid ? "VALID" : "INVALID"}
              </span>
            </td>
            <td><span class="status-badge ${meta.badgeClass}">${escapeHtml(item.predicted_disorder)}</span></td>
            <td>${conf}</td>
            <td><span class="status-badge ${getRiskBadgeClass(item.risk_level)}">${escapeHtml(item.risk_level)}</span></td>
            <td>${escapeHtml(item.revisions ?? 0)}x</td>
            <td>${item.saved_screening_id ? `#${escapeHtml(item.saved_screening_id)}` : "-"}</td>
          </tr>
        `;
      })
      .join("");

    $("batch-results").classList.remove("hidden");
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === targetId);
        });
        if (targetId === "tab-history-batch") {
          fetchHistoryAndStats();
        }
      });
    });
  }

  function initEvents() {
    // Preset buttons
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = PRESETS[btn.dataset.preset];
        if (!preset) return;
        applyFormData(preset);
        showAlert($("form-feedback"), `Preset '${btn.textContent.trim()}' dimuat ke formulir.`, "info");
      });
    });

    // Patient lookup from SQLite
    $("btn-lookup-patient").addEventListener("click", async () => {
      const pid = $("person_id").value.trim();
      const feedback = $("form-feedback");
      if (!pid) {
        showAlert(feedback, "Masukkan Person ID terlebih dahulu untuk memuat data dari SQLite.", "error");
        return;
      }
      try {
        const resp = await fetch(`/api/patient/${encodeURIComponent(pid)}`);
        const data = await resp.json();
        if (!resp.ok) {
          showAlert(feedback, data.error || "Pasien belum ada di SQLite (akan tercatat sebagai pasien baru saat skrining).", "info");
          return;
        }
        const p = data.patient;
        applyFormData({
          "Person ID": p.person_id,
          Gender: p.gender,
          Age: p.age,
          Occupation: p.occupation,
          "Sleep Duration": p.sleep_duration,
          "Quality of Sleep": p.quality_of_sleep,
          "Physical Activity Level": p.physical_activity_level,
          "Stress Level": p.stress_level,
          "BMI Category": p.bmi_category,
          "Blood Pressure": p.blood_pressure,
          "Heart Rate": p.heart_rate,
          "Daily Steps": p.daily_steps,
        });
        showAlert(
          feedback,
          `Profil pasien '${p.person_id}' dimuat dari SQLite (label awal dataset: ${p.ground_truth_disorder}).`,
          "info"
        );
      } catch (err) {
        showAlert(feedback, `Gagal memuat pasien: ${err.message}`, "error");
      }
    });

    // Run single screening (graf_pasien)
    $("screening-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const feedback = $("form-feedback");
      hideAlert(feedback);
      const btn = $("btn-run-screening");
      setButtonLoading(btn, true, "Memproses Multi-Agent...", "Jalankan Skrining");

      try {
        const payload = collectFormData();
        const resp = await fetch("/api/screen", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || "Terjadi kesalahan saat memproses skrining.");
        }

        renderScreeningResult(data.result);
        updateStatsUI(data.stats);
        fetchHistoryAndStats();
      } catch (err) {
        showAlert(feedback, err.message, "error");
      } finally {
        setButtonLoading(btn, false, "Memproses Multi-Agent...", "Jalankan Skrining");
      }
    });

    // Copy final report
    $("btn-copy-report").addEventListener("click", async () => {
      const text = $("res-final-report").textContent;
      if (!text || text === "-") return;
      try {
        await navigator.clipboard.writeText(text);
        const btn = $("btn-copy-report");
        btn.textContent = "Tersalin!";
        setTimeout(() => {
          btn.textContent = "Salin Laporan";
        }, 1500);
      } catch {
        // Ignore clipboard errors in non-HTTPS contexts
      }
    });

    // Run batch (graf_semua_pasien)
    $("batch-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const feedback = $("batch-feedback");
      hideAlert(feedback);
      const btn = $("btn-run-batch");
      setButtonLoading(btn, true, "Menjalankan Batch...", "Jalankan Uji Batch");

      try {
        const payload = {
          jumlah_sampel: Number($("batch_samples").value || 15),
          sertakan_uji_invalid: $("batch_invalid").checked,
          gunakan_llm: $("batch_use_llm").checked,
        };
        const resp = await fetch("/api/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || "Gagal menjalankan uji batch.");
        }
        renderBatchOutput(data);
        updateStatsUI(data.statistik_db);
        fetchHistoryAndStats();
      } catch (err) {
        showAlert(feedback, err.message, "error");
      } finally {
        setButtonLoading(btn, false, "Menjalankan Batch...", "Jalankan Uji Batch");
      }
    });

    // History filters
    $("filter-person-id").addEventListener("input", () => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(fetchHistoryAndStats, 220);
    });
    $("filter-disorder").addEventListener("change", fetchHistoryAndStats);
    $("btn-refresh-history").addEventListener("click", fetchHistoryAndStats);

    // Table detail button delegation
    $("history-table-body").addEventListener("click", (e) => {
      const btn = e.target.closest(".btn-view-detail");
      if (!btn) return;
      const idx = Number(btn.dataset.idx);
      const row = historyCache[idx];
      if (row) openDetailModal(row);
    });

    // Modal close
    $("btn-close-modal").addEventListener("click", () => {
      $("detail-modal").classList.add("hidden");
    });
    $("detail-modal").addEventListener("click", (e) => {
      if (e.target === $("detail-modal")) {
        $("detail-modal").classList.add("hidden");
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("detail-modal").classList.add("hidden");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initEvents();
    fetchHistoryAndStats();
  });
})();
