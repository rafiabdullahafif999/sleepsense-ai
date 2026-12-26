"""Web UI server for SleepSense AI.

Runs an independent Starlette + Uvicorn web server in ``ui_app/`` and safely
imports ``graf_pasien``, ``graf_semua_pasien``, and SQLite helpers from the
existing SleepSense AI modules without modifying any original project files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = UI_DIR / "static"
ROOT_DIR = UI_DIR.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import database  # noqa: E402
from graph import graf_pasien, graf_semua_pasien  # noqa: E402


def _read_history(person_id: str = "", disorder: str = "", limit: int = 100) -> list[dict[str, Any]]:
    """Read screening history joined with intervention logs (read-only)."""
    query = """
        SELECT
            sh.id,
            sh.person_id,
            sh.predicted_disorder,
            sh.confidence_score,
            sh.risk_level,
            sh.diagnostic_reasoning,
            sh.created_at,
            il.agent_path,
            il.recommendation,
            il.critique_passed,
            il.critique_feedback,
            il.revision_count,
            il.final_report
        FROM screening_history AS sh
        LEFT JOIN intervention_logs AS il ON il.screening_id = sh.id
    """
    clauses: list[str] = []
    params: list[Any] = []

    if person_id.strip():
        clauses.append("LOWER(sh.person_id) LIKE LOWER(?)")
        params.append(f"%{person_id.strip()}%")
    if disorder.strip() and disorder.strip().upper() != "ALL":
        clauses.append("sh.predicted_disorder = ?")
        params.append(disorder.strip())

    if clauses:
        query += " WHERE " + " AND ".join(clauses)

    query += " ORDER BY sh.id DESC LIMIT ?"
    params.append(max(1, min(int(limit), 500)))

    with database.get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def _read_patient_profile(person_id: str) -> dict[str, Any] | None:
    """Fetch an existing patient baseline profile by Person ID (read-only)."""
    pid = person_id.strip()
    if not pid:
        return None
    with database.get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                person_id, gender, age, occupation, sleep_duration,
                quality_of_sleep, physical_activity_level, stress_level,
                bmi_category, blood_pressure, heart_rate, daily_steps,
                ground_truth_disorder
            FROM patients
            WHERE person_id = ?
            """,
            (pid,),
        ).fetchone()
    return dict(row) if row else None


async def index(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "sleepsense-ai-ui"})


async def api_stats(request: Request) -> JSONResponse:
    stats = await anyio.to_thread.run_sync(database.get_db_stats)
    return JSONResponse(stats)


async def api_history(request: Request) -> JSONResponse:
    person_id = request.query_params.get("person_id", "")
    disorder = request.query_params.get("disorder", "")
    raw_limit = request.query_params.get("limit", "100")
    try:
        limit = int(raw_limit)
    except ValueError:
        limit = 100

    rows = await anyio.to_thread.run_sync(_read_history, person_id, disorder, limit)
    stats = await anyio.to_thread.run_sync(database.get_db_stats)
    return JSONResponse({"records": rows, "stats": stats})


async def api_patient(request: Request) -> JSONResponse:
    person_id = request.path_params.get("person_id", "")
    profile = await anyio.to_thread.run_sync(_read_patient_profile, person_id)
    if profile is None:
        return JSONResponse({"error": f"Pasien dengan Person ID '{person_id}' tidak ditemukan."}, status_code=404)
    return JSONResponse({"patient": profile})


async def api_screen(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Body JSON tidak valid."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "Payload harus berupa objek JSON."}, status_code=400)

    raw_data = payload.get("raw_data")
    if not isinstance(raw_data, dict):
        return JSONResponse({"error": "Field 'raw_data' harus berupa objek JSON."}, status_code=400)

    use_llm = bool(payload.get("use_llm", True))
    try:
        max_revisions = max(0, min(int(payload.get("max_revisions", 2)), 10))
    except (TypeError, ValueError):
        max_revisions = 2

    graph_input = {
        "raw_data": raw_data,
        "use_llm": use_llm,
        "max_revisions": max_revisions,
    }

    try:
        result = await anyio.to_thread.run_sync(graf_pasien.invoke, graph_input)
        stats = await anyio.to_thread.run_sync(database.get_db_stats)
    except Exception as exc:
        return JSONResponse({"error": f"Gagal menjalankan skrining: {exc}"}, status_code=500)

    return JSONResponse({"result": result, "stats": stats})


async def api_batch(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Body JSON tidak valid."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "Payload harus berupa objek JSON."}, status_code=400)

    try:
        jumlah_sampel = max(3, min(int(payload.get("jumlah_sampel", 15)), 150))
    except (TypeError, ValueError):
        jumlah_sampel = 15

    sertakan_uji_invalid = bool(payload.get("sertakan_uji_invalid", True))
    gunakan_llm = bool(payload.get("gunakan_llm", False))

    batch_input = {
        "jalankan_semua": True,
        "jumlah_sampel": jumlah_sampel,
        "sertakan_uji_invalid": sertakan_uji_invalid,
        "gunakan_llm": gunakan_llm,
    }

    try:
        output = await anyio.to_thread.run_sync(graf_semua_pasien.invoke, batch_input)
    except Exception as exc:
        return JSONResponse({"error": f"Gagal menjalankan uji batch: {exc}"}, status_code=500)

    return JSONResponse(output)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/health", health, methods=["GET"]),
    Route("/api/stats", api_stats, methods=["GET"]),
    Route("/api/history", api_history, methods=["GET"]),
    Route("/api/patient/{person_id}", api_patient, methods=["GET"]),
    Route("/api/screen", api_screen, methods=["POST"]),
    Route("/api/batch", api_batch, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    # Di hosting, variabel PORT disediakan platform sehingga server harus terbuka ke luar.
    # Di komputer lokal (tanpa PORT) tetap 127.0.0.1:8000.
    import os

    port = os.getenv("PORT")
    uvicorn.run(
        app,
        host="0.0.0.0" if port else "127.0.0.1",
        port=int(port or 8000),
        log_level="info",
    )
