"""Vercel entrypoint. Streamlit stays available locally; this serves the same models."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from web_api import compare, meta, patient_row, score, suggest  # noqa: E402

app = FastAPI(title="Pulse · ICU Readmission Predictor")
PAGE = ROOT / "web" / "index.html"


class ScoreBody(BaseModel):
    model: str = "l2_logistic"
    patient: str | None = None
    overrides: dict | None = None
    models: list[str] | None = None


@app.get("/")
def home() -> FileResponse:
    if not PAGE.exists():
        raise HTTPException(status_code=500, detail="Page is missing")
    return FileResponse(PAGE)


@app.get("/api/meta")
def api_meta() -> dict:
    return meta()


@app.get("/api/patient")
def api_patient(label: str) -> dict:
    return patient_row(label)


@app.post("/api/score")
def api_score(body: ScoreBody) -> dict:
    return score(body.model, body.patient, body.overrides)


@app.post("/api/compare")
def api_compare(body: ScoreBody) -> dict:
    return compare(body.patient, body.overrides, body.models)


@app.post("/api/suggest")
def api_suggest(body: ScoreBody) -> dict:
    return suggest(body.model, body.patient, body.overrides)
