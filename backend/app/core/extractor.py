"""Hybrid feature extraction: TF-IDF blocks, optional SVD compression, and domain signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from app.core.planner import DEFAULT_HOURS, SKILL_HOURS

DENSE_FEATURES = [
    "tfidf_cosine",
    "skill_jaccard",
    "skill_coverage",
    "missing_skill_count",
    "exp_delta",
    "exp_ratio",
    "length_ratio",
    "cv_skill_count",
    "jd_skill_count",
    "weighted_coverage",
    "required_skill_coverage",
    "preferred_skill_coverage",
    "evidence_weighted_coverage",
    "related_skill_coverage",
]

REQUIRED_COLUMNS = [
    "cv_text",
    "jd_text",
    "cv_skills",
    "jd_skills",
    "cv_years",
    "jd_years",
    "cv_evidence_skills",
    "jd_required_skills",
    "jd_preferred_skills",
]

RELATED_SKILLS = {
    "postgresql": {"sql"},
    "mysql": {"sql"},
    "sqlite": {"sql"},
    "pandas": {"python", "data analysis"},
    "pytorch": {"machine learning", "deep learning"},
    "tensorflow": {"machine learning", "deep learning"},
    "scikit-learn": {"machine learning", "python"},
    "natural language processing": {"nlp"},
}


class HybridFeatureExtractor(BaseEstimator, TransformerMixin):
    """Builds features for each resume-job pair.

    With ``svd_components=0`` the output is sparse: [CV TF-IDF | JD TF-IDF | scaled signals],
    suited to linear models and the MLP. With ``svd_components>0`` the two TF-IDF blocks are
    compressed to dense components first, which gradient boosting needs.

    Every statistic (vocabulary, IDF weights, SVD basis, scaling) is learned in ``fit`` only,
    so wrapping this transformer in a Pipeline keeps cross-validation free of leakage.
    """

    def __init__(
        self,
        max_features: int = 1500,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        svd_components: int = 0,
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.svd_components = svd_components

    def fit(self, X: pd.DataFrame, y=None):
        self._check_columns(X)
        corpus = pd.concat([X["cv_text"], X["jd_text"]]).tolist()
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            min_df=min(self.min_df, max(1, len(corpus) // 100)),
        )
        self.vectorizer_.fit(corpus)
        cv_matrix, jd_matrix = self._text_matrices(X)
        if self.svd_components > 0:
            self.svd_ = TruncatedSVD(n_components=self.svd_components, random_state=42)
            self.svd_.fit(sparse.hstack([cv_matrix, jd_matrix]).tocsr())
        self.scaler_ = StandardScaler().fit(self._dense_block(X, cv_matrix, jd_matrix))
        return self

    def transform(self, X: pd.DataFrame):
        self._check_columns(X)
        cv_matrix, jd_matrix = self._text_matrices(X)
        dense_values = self._dense_block(X, cv_matrix, jd_matrix)
        dense_values = dense_values[:, : self.scaler_.n_features_in_]
        dense = self.scaler_.transform(dense_values)
        if self.svd_components > 0:
            compressed = self.svd_.transform(sparse.hstack([cv_matrix, jd_matrix]).tocsr())
            return np.hstack([compressed, dense])
        return sparse.hstack([cv_matrix, jd_matrix, sparse.csr_matrix(dense)]).tocsr()

    def dense_signals(self, X: pd.DataFrame) -> pd.DataFrame:
        """Unscaled domain signals, used for charts and explanations."""
        cv_matrix, jd_matrix = self._text_matrices(X)
        return pd.DataFrame(self._dense_block(X, cv_matrix, jd_matrix), columns=DENSE_FEATURES, index=X.index)

    def _text_matrices(self, X: pd.DataFrame):
        cv_matrix = self.vectorizer_.transform(X["cv_text"].tolist())
        jd_matrix = self.vectorizer_.transform(X["jd_text"].tolist())
        return cv_matrix, jd_matrix

    def _dense_block(self, X: pd.DataFrame, cv_matrix, jd_matrix) -> np.ndarray:
        cosine = np.asarray(cv_matrix.multiply(jd_matrix).sum(axis=1)).ravel()
        rows = []
        for index, row in enumerate(X.itertuples(index=False)):
            cv_skills, jd_skills = set(row.cv_skills), set(row.jd_skills)
            required = set(row.jd_required_skills) or jd_skills
            preferred = set(row.jd_preferred_skills) - required
            evidence = set(row.cv_evidence_skills) & cv_skills
            inter = cv_skills & jd_skills
            union = cv_skills | jd_skills
            cv_years, jd_years = float(row.cv_years), float(row.jd_years)
            cv_tokens = len(str(row.cv_text).split())
            jd_tokens = len(str(row.jd_text).split())
            scored_skills = required | preferred
            total_weight = sum(_hours(skill) for skill in jd_skills)
            matched_weight = sum(_hours(skill) for skill in inter)
            required_coverage = sum(_skill_similarity(skill, cv_skills) for skill in required) / max(1, len(required))
            preferred_coverage = sum(_skill_similarity(skill, cv_skills) for skill in preferred) / max(1, len(preferred))
            evidence_score = sum(
                1.0 if skill in evidence else 0.6 if _skill_similarity(skill, evidence) > 0 else _skill_similarity(skill, cv_skills) * 0.6
                for skill in required
            ) / max(1, len(required))
            related_coverage = sum(_skill_similarity(skill, cv_skills) for skill in jd_skills) / max(1, len(jd_skills))
            rows.append(
                [
                    float(cosine[index]),
                    len(inter) / len(union) if union else 0.0,
                    len(inter) / max(1, len(jd_skills)),
                    float(len(jd_skills - cv_skills)),
                    cv_years - jd_years,
                    min(2.0, cv_years / max(0.5, jd_years)),
                    cv_tokens / max(1, jd_tokens),
                    float(len(cv_skills)),
                    float(len(jd_skills)),
                    matched_weight / total_weight if total_weight else 0.0,
                    required_coverage,
                    preferred_coverage,
                    evidence_score,
                    related_coverage,
                ]
            )
        return np.asarray(rows, dtype=float)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        missing = [column for column in REQUIRED_COLUMNS if column not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")


def _skill_similarity(required_skill: str, candidate_skills: set[str]) -> float:
    if required_skill in candidate_skills:
        return 1.0
    related = RELATED_SKILLS.get(required_skill, set())
    if any(skill in related for skill in candidate_skills):
        return 0.65
    if any(required_skill in RELATED_SKILLS.get(skill, set()) for skill in candidate_skills):
        return 0.65
    return 0.0


def _hours(skill: str) -> float:
    return float(SKILL_HOURS.get(skill, DEFAULT_HOURS))
