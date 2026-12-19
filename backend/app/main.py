"""FastAPI entry point for the CareerLens AI backend."""

from __future__ import annotations

import json
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.core.service import MatchService, ModelNotReadyError
from app.schemas import AnalyzeResponse, BatchRankResponse, HealthResponse, JobPosting, ModelInfo

app = FastAPI(title="CareerLens AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_service() -> MatchService:
    return MatchService()


async def _read_pdf(upload: UploadFile | None) -> bytes | None:
    if upload is None or not upload.filename:
        return None
    if not upload.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF resumes are accepted.")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    return data


@app.get("/api/health", response_model=HealthResponse)
def health() -> dict:
    return get_service().health()


@app.get("/api/models", response_model=list[ModelInfo])
def models() -> list[dict]:
    return get_service().model_list()


@app.get("/api/sample")
def sample() -> dict:
    return _call(lambda: get_service().sample())


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    cv_file: UploadFile | None = File(default=None),
    cv_text: str = Form(default=""),
    job_description: str = Form(...),
    model_choice: str = Form(default=""),
) -> dict:
    pdf = await _read_pdf(cv_file)
    if pdf is None and not cv_text.strip():
        raise HTTPException(status_code=400, detail="Provide a PDF resume or paste the resume text.")
    return _call(lambda: get_service().analyze(cv_text, job_description, pdf, model_choice or None))


@app.post("/api/batch-rank", response_model=BatchRankResponse)
async def batch_rank(
    cv_file: UploadFile | None = File(default=None),
    cv_text: str = Form(default=""),
    jobs: str = Form(...),
    model_choice: str = Form(default=""),
) -> dict:
    try:
        raw_jobs = json.loads(jobs)
        job_list = [JobPosting(**entry).model_dump() for entry in raw_jobs]
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=f"Jobs must be a JSON list of {{title, description}}: {error}") from error
    if not job_list:
        raise HTTPException(status_code=400, detail="Add at least one job description.")
    pdf = await _read_pdf(cv_file)
    if pdf is None and not cv_text.strip():
        raise HTTPException(status_code=400, detail="Provide a PDF resume or paste the resume text.")
    return {"results": _call(lambda: get_service().rank(cv_text, job_list, pdf, model_choice or None))}


@app.get("/api/evaluation")
def evaluation() -> dict:
    return _call(lambda: get_service().evaluation())


def _call(action):
    try:
        return action()
    except ModelNotReadyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
