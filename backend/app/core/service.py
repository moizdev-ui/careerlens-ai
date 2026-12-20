"""Inference and evaluation service."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.core.dataset_loader import LABEL_NAMES
from app.core.extractor import REQUIRED_COLUMNS
from app.core.models import MatchModel
from app.core.paths import (
    CHART_DIR,
    DATASET_STATS_FILE,
    EVALUATION_FILE,
    MODEL_DIR,
    MODEL_INDEX_FILE,
    SAMPLE_JOBS_FILE,
    SAMPLE_ROW_FILE,
    SKILL_GRAPH_FILE,
)
from app.core.planner import SkillPathPlanner, build_skill_graph, load_skill_graph
from app.core.preprocessor import TextPreprocessor

PARTIAL_CREDIT_FOR_MEDIUM = 0.5


class ModelNotReadyError(RuntimeError):
    pass


@dataclass
class CandidateDocument:
    clean_text: str
    skills: list[str]
    years: float
    evidence_skills: list[str]
    required_skills: list[str]
    preferred_skills: list[str]


class MatchService:
    """Load persisted models once for reuse across requests."""

    def __init__(self) -> None:
        self.preprocessor = TextPreprocessor()
        self.models: dict[str, MatchModel] = {}
        self.best_letter: str | None = None
        self._load_models()
        graph = load_skill_graph(SKILL_GRAPH_FILE) if SKILL_GRAPH_FILE.exists() else build_skill_graph()
        self.planner = SkillPathPlanner(graph)
        self.graph = graph

    def _load_models(self) -> None:
        if not MODEL_INDEX_FILE.exists():
            return
        index = json.loads(MODEL_INDEX_FILE.read_text())
        self.best_letter = index["best"]
        for entry in index["models"]:
            path = MODEL_DIR / entry["file"]
            if path.exists():
                self.models[entry["letter"]] = MatchModel.load(path)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": bool(self.models),
            "model_name": self.best_letter,
            "models": self.model_list(),
            "dataset": self._dataset_stats(),
        }

    def model_list(self) -> list[dict[str, Any]]:
        if not MODEL_INDEX_FILE.exists():
            return []
        index = json.loads(MODEL_INDEX_FILE.read_text())
        return [
            {"letter": entry["letter"], "label": f"Model {entry['letter']}", "is_best": entry["letter"] == index["best"]}
            for entry in index["models"]
            if entry["letter"] in self.models
        ]

    def sample(self) -> dict[str, Any]:
        if not SAMPLE_ROW_FILE.exists():
            raise ModelNotReadyError("Run backend/train_evaluate.py to create the sample pair.")
        row = json.loads(SAMPLE_ROW_FILE.read_text())
        return {
            "resume_text": row["resume_text"],
            "job_description": row["job_description"],
            "jobs": self._sample_jobs(limit=5),
        }

    def evaluation(self) -> dict[str, Any]:
        if not EVALUATION_FILE.exists():
            raise ModelNotReadyError("Run backend/train_evaluate.py to create the evaluation summary.")
        report = json.loads(EVALUATION_FILE.read_text())
        report["charts"] = {
            "benchmark": self._chart_image("model_benchmark_5run.png"),
            "confusion_matrix": self._chart_image("best_model_confusion_matrix.png"),
        }
        report["dataset"] = self._dataset_stats()
        return report

    def analyze(self, cv_source: str, job_description: str, pdf_bytes: bytes | None = None, model_letter: str | None = None) -> dict[str, Any]:
        letter, model = self._model(model_letter)
        cv_raw = self.preprocessor.extract_text_from_pdf(pdf_bytes) if pdf_bytes else cv_source
        cv = self._document(cv_raw)
        job = self._document(job_description, is_job=True)
        if not cv.clean_text:
            raise ValueError("The resume is empty. Upload a readable PDF or paste the resume text.")
        if not job.clean_text:
            raise ValueError("The job description is empty.")

        frame = self._frame(cv, job)
        probabilities = model.predict_proba(frame)[0]
        tier = int(model.predict(frame)[0])
        likelihood = self._likelihood(probabilities)

        matched = sorted(set(cv.skills) & set(job.skills))
        missing = sorted(set(job.skills) - set(cv.skills))
        plan = self.planner.plan(set(cv.skills), set(job.skills))

        return {
            "model": letter,
            "likelihood": round(likelihood, 3),
            "match_tier": LABEL_NAMES[tier],
            "candidate_years": cv.years,
            "required_years": job.years,
            "experience_gap": round(cv.years - job.years, 1),
            "experience_summary": self._experience_summary(cv.years, job.years),
            "matched_skills": matched,
            "missing_skills": missing,
            "learning_plan": plan.to_dict(),
            "likelihood_explanation": (
                f"Likelihood = probability of Strong Match + {PARTIAL_CREDIT_FOR_MEDIUM:g} × probability of Medium Match. "
                f"Model output: Weak {probabilities[0]:.0%}, Medium {probabilities[1]:.0%}, Strong {probabilities[2]:.0%}."
            ),
        }

    def rank(self, cv_source: str, jobs: list[dict[str, str]], pdf_bytes: bytes | None = None, model_letter: str | None = None) -> list[dict[str, Any]]:
        letter, model = self._model(model_letter)
        cv_raw = self.preprocessor.extract_text_from_pdf(pdf_bytes) if pdf_bytes else cv_source
        cv = self._document(cv_raw)
        if not cv.clean_text:
            raise ValueError("The resume is empty. Upload a readable PDF or paste the resume text.")
        rows = []
        for job_entry in jobs:
            job = self._document(job_entry["description"], is_job=True)
            frame = self._frame(cv, job)
            probabilities = model.predict_proba(frame)[0]
            tier = int(model.predict(frame)[0])
            matched = set(cv.skills) & set(job.skills)
            missing = sorted(set(job.skills) - set(cv.skills), key=lambda s: -self.graph.nodes[s]["hours"])
            rows.append(
                {
                    "title": job_entry.get("title") or "Untitled role",
                    "likelihood": round(self._likelihood(probabilities), 3),
                    "match_tier": LABEL_NAMES[tier],
                    "skill_coverage": round(len(matched) / max(1, len(job.skills)), 3),
                    "top_missing_skill": missing[0] if missing else None,
                }
            )
        rows.sort(key=lambda row: row["likelihood"], reverse=True)
        for position, row in enumerate(rows, start=1):
            row["rank"] = position
        return rows

    def _model(self, letter: str | None) -> tuple[str, MatchModel]:
        if not self.models:
            raise ModelNotReadyError("The model has not been trained yet. Run backend/train_evaluate.py.")
        chosen = letter or self.best_letter
        if chosen not in self.models:
            raise ValueError(f"Unknown model '{chosen}'. Choose one of: {', '.join(sorted(self.models))}.")
        return chosen, self.models[chosen]

    @staticmethod
    def _likelihood(probabilities: np.ndarray) -> float:
        return float(probabilities[2] + PARTIAL_CREDIT_FOR_MEDIUM * probabilities[1])

    @staticmethod
    def _experience_summary(candidate_years: float, required_years: float) -> str:
        def format_years(years: float) -> str:
            unit = "year" if years == 1 else "years"
            return f"{years:g} {unit}"

        candidate = format_years(candidate_years)
        required = format_years(required_years)
        if required_years <= 0:
            return f"The job does not state a required number of years. You have {candidate}."
        if candidate_years >= required_years:
            return f"You have {candidate}. The job asks for {required}, so you meet this requirement."
        gap = format_years(required_years - candidate_years)
        return f"You have {candidate}. The job asks for {required}, so you are {gap} short."

    def _document(self, raw_text: str, is_job: bool = False) -> CandidateDocument:
        required, preferred = self.preprocessor.extract_job_skill_groups(raw_text) if is_job else ([], [])
        return CandidateDocument(
            clean_text=self.preprocessor.clean_text(raw_text),
            skills=self.preprocessor.extract_skills(raw_text),
            years=self.preprocessor.extract_experience_years(raw_text),
            evidence_skills=self.preprocessor.extract_evidence_skills(raw_text) if not is_job else [],
            required_skills=required,
            preferred_skills=preferred,
        )

    @staticmethod
    def _frame(cv: CandidateDocument, job: CandidateDocument) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "cv_text": cv.clean_text,
                    "jd_text": job.clean_text,
                    "cv_skills": cv.skills,
                    "jd_skills": job.skills,
                    "cv_years": cv.years,
                    "jd_years": job.years,
                    "cv_evidence_skills": cv.evidence_skills,
                    "jd_required_skills": job.required_skills or job.skills,
                    "jd_preferred_skills": job.preferred_skills,
                }
            ],
            columns=REQUIRED_COLUMNS,
        )

    @staticmethod
    def _sample_jobs(limit: int) -> list[dict[str, str]]:
        if not SAMPLE_JOBS_FILE.exists():
            return []
        return json.loads(SAMPLE_JOBS_FILE.read_text())[:limit]

    @staticmethod
    def _chart_image(filename: str) -> str:
        return base64.b64encode((CHART_DIR / filename).read_bytes()).decode("ascii")

    @staticmethod
    def _dataset_stats() -> dict[str, Any] | None:
        if not DATASET_STATS_FILE.exists():
            return None
        stats = json.loads(DATASET_STATS_FILE.read_text())
        return {
            "source": stats["source"],
            "total_cleaned_pairs": stats["total_cleaned_pairs"],
            "class_distribution": stats["class_distribution"],
            "feature_count": stats.get("feature_count", 0),
            "train_test_split": stats["train_test_split"],
        }
