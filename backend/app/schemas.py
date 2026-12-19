"""Pydantic models describing the API's request and response payloads."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    description: str = Field(min_length=1)


class LearningStep(BaseModel):
    skill: str
    kind: Literal["required", "prerequisite"]
    prerequisites: list[str]
    hours: float
    cumulative_hours: float


class LearningPlan(BaseModel):
    steps: list[LearningStep]
    total_hours: float
    states_explored: int
    unreachable: list[str]


class AnalyzeResponse(BaseModel):
    model: str
    likelihood: float
    match_tier: str
    candidate_years: float
    required_years: float
    experience_gap: float
    experience_summary: str
    matched_skills: list[str]
    missing_skills: list[str]
    learning_plan: LearningPlan
    likelihood_explanation: str


class RankedJob(BaseModel):
    rank: int
    title: str
    likelihood: float
    match_tier: str
    skill_coverage: float
    top_missing_skill: Optional[str]


class BatchRankResponse(BaseModel):
    results: list[RankedJob]


class ModelInfo(BaseModel):
    letter: str
    label: str
    is_best: bool


class SampleResponse(BaseModel):
    resume_text: str
    job_description: str
    jobs: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str]
    models: list[ModelInfo]
    dataset: Optional[dict[str, Any]]
