"""Unit tests on small hand-written examples (not the dataset)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from app.core.extractor import DENSE_FEATURES, REQUIRED_COLUMNS, HybridFeatureExtractor
from app.core.models import MatchModel, build_candidates
from app.core.planner import SkillPathPlanner, build_skill_graph
from app.core.preprocessor import TextPreprocessor
from app.core.service import MatchService
from app.core.visualizer import ChartGenerator
from app.schemas import AnalyzeResponse

pre = TextPreprocessor()


def test_clean_text_keeps_language_tokens():
    cleaned = pre.clean_text("Email me at a@b.com. Built C++ and C# services, see https://x.io")
    assert "cpp" in cleaned and "csharp" in cleaned and "@" not in cleaned and "https" not in cleaned


def test_extract_skills_and_years():
    text = "5+ years of Python, Scikit-Learn and Node.js. Jan 2019 - 2021 at Acme."
    skills = pre.extract_skills(text)
    assert {"python", "scikit-learn", "node.js"} <= set(skills)
    assert pre.extract_experience_years("I have 5+ years of experience") == 5.0


def test_job_skills_are_split_by_required_and_preferred_section():
    required, preferred = pre.extract_job_skill_groups(
        "Requirements: Python and PostgreSQL. Nice to have: Docker and AWS."
    )
    assert {"python", "postgresql"} <= set(required)
    assert {"docker", "aws"} <= set(preferred)
    assert not set(required) & set(preferred)


def test_action_oriented_resume_evidence_is_extracted():
    evidence = pre.extract_evidence_skills("Skills: Python, SQL. Developed Python services and optimized SQL queries.")
    assert {"python", "sql"} <= set(evidence)


def test_experience_ranges_merge_overlaps_and_ignore_future_years():
    current_year = date.today().year
    text = f"2019-2023; 2021-present; 2020-{current_year + 5}"
    assert pre.extract_experience_years(text) == current_year - 2019


def test_likelihood_uses_model_class_probabilities():
    assert MatchService._likelihood(np.array([0.2, 0.4, 0.4])) == pytest.approx(0.6)


def test_planner_returns_prerequisite_ordered_plan():
    planner = SkillPathPlanner(build_skill_graph())
    plan = planner.plan({"python"}, {"deep learning"})
    names = [step.skill for step in plan.steps]
    assert names.index("numpy") < names.index("pandas") < names.index("scikit-learn")
    assert names.index("machine learning") < names.index("deep learning")
    assert plan.total_hours == pytest.approx(sum(step.hours for step in plan.steps))


def test_service_tags_required_skills_and_prerequisites_in_learning_plan():
    class StubModel:
        def predict_proba(self, frame):
            return np.array([[0.1, 0.2, 0.7]])

        def predict(self, frame):
            return np.array([2])

    service = MatchService.__new__(MatchService)
    service.preprocessor = pre
    service.models = {"A": StubModel()}
    service.best_letter = "A"
    service.planner = SkillPathPlanner(build_skill_graph())

    result = AnalyzeResponse.model_validate(service.analyze("Python", "deep learning", model_letter="A"))
    kinds = {step.skill: step.kind for step in result.learning_plan.steps}

    assert kinds["deep learning"] == "required"
    assert kinds["numpy"] == "prerequisite"
    assert len(result.matched_skills) == 0
    assert len(result.missing_skills) == 1
    assert all(kind in {"required", "prerequisite"} for kind in kinds.values())


def test_planner_empty_when_no_gap():
    plan = SkillPathPlanner().plan({"python"}, {"python"})
    assert plan.steps == [] and plan.total_hours == 0


def _synthetic_pairs(n: int = 90, seed: int = 0) -> pd.DataFrame:
    """Tiny hand-written pairs whose label follows skill overlap. Used only to exercise code paths."""
    rng = np.random.default_rng(seed)
    skill_pool = ["python", "sql", "docker", "aws", "react", "excel"]
    rows = []
    for _ in range(n):
        label = int(rng.integers(0, 3))
        jd = list(rng.choice(skill_pool, size=3, replace=False))
        keep = {0: 0, 1: 2, 2: 3}[label]
        cv = jd[:keep] + [s for s in skill_pool if s not in jd][: 2]
        rows.append(
            {
                "cv_text": " ".join(cv) + " experience",
                "jd_text": " ".join(jd) + " role",
                "cv_skills": cv,
                "jd_skills": jd,
                "cv_years": float(rng.integers(0, 10)),
                "jd_years": float(rng.integers(0, 6)),
                "cv_evidence_skills": cv[: max(0, min(len(cv), keep))],
                "jd_required_skills": jd[:2],
                "jd_preferred_skills": jd[2:],
                "label": label,
            }
        )
    return pd.DataFrame(rows)


def test_extractor_shape_and_dense_names():
    frame = _synthetic_pairs(30)
    extractor = HybridFeatureExtractor(max_features=50).fit(frame[REQUIRED_COLUMNS])
    matrix = extractor.transform(frame[REQUIRED_COLUMNS])
    dense = extractor.dense_signals(frame[REQUIRED_COLUMNS])
    assert matrix.shape[0] == 30
    assert matrix.shape[1] == 2 * len(extractor.vectorizer_.vocabulary_) + len(DENSE_FEATURES)
    assert set(("required_skill_coverage", "preferred_skill_coverage", "evidence_weighted_coverage", "related_skill_coverage")) <= set(dense.columns)


def test_related_skill_score_does_not_claim_exact_skill_match():
    from app.core.extractor import _skill_similarity

    assert _skill_similarity("sql", {"postgresql"}) == pytest.approx(0.65)
    assert _skill_similarity("sql", {"python"}) == 0


def test_candidates_are_single_pipelines():
    assert set(build_candidates()) == {"logistic_regression", "linear_svm_calibrated", "sgd_linear", "gradient_boosting", "neural_network"}


def test_match_model_round_trip(tmp_path):
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    frame = _synthetic_pairs(120)
    train, test = train_test_split(frame, test_size=0.2, stratify=frame["label"], random_state=1)
    pipeline = Pipeline([("features", HybridFeatureExtractor(max_features=200)), ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    pipeline.fit(train[REQUIRED_COLUMNS], train["label"])
    model = MatchModel(pipeline, class_weights=np.array([1.0, 1.0, 1.0]))
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = MatchModel.load(path)
    assert loaded.predict(test[REQUIRED_COLUMNS]).shape == (len(test),)
    assert set(np.unique(loaded.predict(test[REQUIRED_COLUMNS]))) <= {0, 1, 2}


def test_charts_render_base64(tmp_path):
    charts = ChartGenerator(output_dir=tmp_path)
    encoded = charts.plot_feature_breakdown({"Text similarity": 0.4, "Skill overlap": 0.7})
    assert encoded.startswith("iVBOR")
    encoded = charts.plot_class_probabilities({"Weak": 0.2, "Medium": 0.3, "Strong": 0.5})
    assert encoded.startswith("iVBOR")


def test_svd_output_is_dense_and_compact():
    frame = _synthetic_pairs(40)
    extractor = HybridFeatureExtractor(max_features=60, svd_components=5).fit(frame[REQUIRED_COLUMNS])
    matrix = extractor.transform(frame[REQUIRED_COLUMNS])
    assert matrix.shape == (40, 5 + len(DENSE_FEATURES))


def test_gradient_boosting_candidate_fits_on_dense_features():
    from sklearn.base import clone

    frame = _synthetic_pairs(150)
    spec = build_candidates()["gradient_boosting"]
    estimator = clone(spec.build(0))
    estimator.set_params(features__svd_components=5, features__max_features=60, classifier__max_iter=30)
    estimator.fit(frame[REQUIRED_COLUMNS], frame["label"])
    assert estimator.predict_proba(frame[REQUIRED_COLUMNS]).shape == (150, 3)


def test_split_keeps_all_training_pairs_and_balances_test():
    from train_evaluate import make_split, training_subset

    frame = _synthetic_pairs(300, seed=3)
    train, test = make_split(frame, 42)
    assert len(train) == int(round(0.8 * len(frame)))
    counts = test["label"].value_counts().to_dict()
    assert counts[0] == counts[1] or abs(counts[0] - counts[1]) <= 1
    assert len(training_subset(train, "all", 42)) == len(train)
    assert len(training_subset(train, "subset", 42)) <= len(train)
