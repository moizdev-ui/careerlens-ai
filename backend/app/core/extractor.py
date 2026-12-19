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
]

REQUIRED_COLUMNS = ["cv_text", "jd_text", "cv_skills", "jd_skills", "cv_years", "jd_years"]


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
        dense = self.scaler_.transform(self._dense_block(X, cv_matrix, jd_matrix))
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
            inter = cv_skills & jd_skills
            union = cv_skills | jd_skills
            cv_years, jd_years = float(row.cv_years), float(row.jd_years)
            cv_tokens = len(str(row.cv_text).split())
            jd_tokens = len(str(row.jd_text).split())
            total_weight = sum(_hours(skill) for skill in jd_skills)
            matched_weight = sum(_hours(skill) for skill in inter)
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
                ]
            )
        return np.asarray(rows, dtype=float)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        missing = [column for column in REQUIRED_COLUMNS if column not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")


def _hours(skill: str) -> float:
    return float(SKILL_HOURS.get(skill, DEFAULT_HOURS))
