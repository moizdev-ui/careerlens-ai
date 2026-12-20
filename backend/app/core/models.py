"""Single production match model: candidate search, decision tuning and persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.core.extractor import REQUIRED_COLUMNS, HybridFeatureExtractor

CLASS_NAMES = ["Weak Match", "Medium Match", "Strong Match"]


@dataclass
class CandidateSpec:
    name: str
    build: Callable[[int], Any]
    params: dict[str, Any] = field(default_factory=dict)


def build_candidates() -> dict[str, CandidateSpec]:
    feature_space = {
        "features__max_features": [1000, 1500, 2500],
        "features__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "features__svd_components": [0],
    }

    def pipeline(estimator: Any) -> Pipeline:
        return Pipeline([("features", HybridFeatureExtractor()), ("classifier", estimator)])

    return {
        "logistic_regression": CandidateSpec(
            name="logistic_regression",
            build=lambda seed: pipeline(
                LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
            ),
            params={**feature_space, "classifier__C": loguniform(1e-2, 1e2)},
        ),
        "linear_svm_calibrated": CandidateSpec(
            name="linear_svm_calibrated",
            build=lambda seed: pipeline(
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", max_iter=10000, random_state=seed), cv=3
                )
            ),
            params={**feature_space, "classifier__estimator__C": loguniform(1e-2, 1e2)},
        ),
        "sgd_linear": CandidateSpec(
            name="sgd_linear",
            build=lambda seed: pipeline(
                SGDClassifier(
                    loss="modified_huber", class_weight="balanced", max_iter=3000, random_state=seed
                )
            ),
            params={**feature_space, "classifier__alpha": loguniform(1e-5, 1e-2)},
        ),
        "gradient_boosting": CandidateSpec(
            name="gradient_boosting",
            build=lambda seed: pipeline(
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=seed,
                )
            ),
            params={
                "features__max_features": [1500, 2500],
                "features__ngram_range": [(1, 2), (1, 3)],
                "features__svd_components": [100, 200],
                "classifier__learning_rate": loguniform(0.03, 0.3),
                "classifier__max_leaf_nodes": [15, 31, 63],
                "classifier__max_iter": [300, 600],
                "classifier__l2_regularization": loguniform(1e-3, 10),
            },
        ),
        "neural_network": CandidateSpec(
            name="neural_network",
            build=lambda seed: pipeline(
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    early_stopping=True,
                    max_iter=300,
                    random_state=seed,
                )
            ),
            params={
                **feature_space,
                "classifier__alpha": loguniform(1e-5, 1e-2),
                "classifier__learning_rate_init": loguniform(1e-4, 1e-2),
            },
        ),
    }


@dataclass
class SearchResult:
    name: str
    cv_f1_mean: float
    cv_f1_std: float
    best_params: dict[str, Any]
    estimator: Pipeline


def search_candidates(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
    n_iter: int = 12,
    n_splits: int = 5,
) -> list[SearchResult]:
    """Tune every candidate on the training split only, scored by macro F1."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results: list[SearchResult] = []
    for name, spec in build_candidates().items():
        search = RandomizedSearchCV(
            spec.build(seed),
            param_distributions=spec.params,
            n_iter=n_iter,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            random_state=seed,
            refit=True,
        )
        search.fit(X, y)
        best_index = search.best_index_
        std = float(search.cv_results_["std_test_score"][best_index])
        results.append(
            SearchResult(
                name=name,
                cv_f1_mean=float(search.best_score_),
                cv_f1_std=std,
                best_params=search.best_params_,
                estimator=search.best_estimator_,
            )
        )
    return sorted(results, key=lambda result: result.cv_f1_mean, reverse=True)


def tune_class_weights(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Find per-class multipliers that maximise macro F1 on out-of-fold probabilities.

    Returns (weights, macro_f1_before, macro_f1_after). Weights are normalised so the
    Strong Match multiplier is 1.0.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba")
    before = f1_score(y, oof.argmax(axis=1), average="macro")
    best_weights, best_score = np.ones(3), before
    grid = np.linspace(0.6, 1.6, 11)
    for w_weak in grid:
        for w_medium in grid:
            weights = np.array([w_weak, w_medium, 1.0])
            score = f1_score(y, (oof * weights).argmax(axis=1), average="macro")
            if score > best_score + 1e-9:
                best_weights, best_score = weights, score
    return best_weights, float(before), float(best_score)


class MatchModel:
    def __init__(
        self,
        pipeline: Pipeline,
        class_weights: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.class_weights = np.ones(3) if class_weights is None else np.asarray(class_weights, dtype=float)
        self.metadata = metadata or {}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check(X)
        return self.pipeline.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) * self.class_weights).argmax(axis=1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "MatchModel":
        return joblib.load(path)

    @staticmethod
    def _check(X: pd.DataFrame) -> None:
        missing = [column for column in REQUIRED_COLUMNS if column not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
