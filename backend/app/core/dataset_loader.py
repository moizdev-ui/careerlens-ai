"""Downloads the Hugging Face job-resume dataset and builds the pair table."""

from __future__ import annotations

import json
from typing import Iterable

import pandas as pd

from app.core.paths import (
    CLEANED_PAIRS_FILE,
    DATASET_STATS_FILE,
    PROCESSED_DIR,
    RAW_DIR,
    SAMPLE_JOBS_FILE,
    SAMPLE_ROW_FILE,
)
from app.core.preprocessor import TextPreprocessor

HF_REPO_ID = "Saharsha11/job-resume-matching"
RAW_TABLES = ("cv", "job", "matches")
LABEL_MAP = {"weak_positive": 0, "medium_positive": 1, "strong_positive": 2}
LABEL_NAMES = ["Weak Match", "Medium Match", "Strong Match"]
SAMPLE_PER_CLASS = 1200
PRECOMPUTED_SCORE_COLUMNS = ["semantic_score", "skill_score", "candidate_rank", "candidate_rank_pct", "final_score", "raw_score"]
RAW_TEXT_COLUMNS = ["cv_raw", "jd_raw"]

CV_TEXT_COLUMNS = ["resume_text", "cv_text", "resume", "text", "content"]
CV_YEARS_COLUMNS = ["candidate_experience_years", "experience_years", "years_experience", "total_experience_years"]
JOB_TEXT_COLUMNS = ["job_description", "description", "jd_text", "job_text"]
JOB_YEARS_COLUMNS = ["required_experience_years", "required_years", "years_experience", "experience_years"]
CATEGORY_COLUMNS = ["category", "job_category", "industry"]


class DatasetManager:
    """Loads the three raw tables, joins them, optionally balances classes and exports artifacts."""

    def __init__(self, preprocessor: TextPreprocessor | None = None) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()

    def load_raw(self) -> dict[str, pd.DataFrame]:
        if not all((RAW_DIR / f"{name}.csv").exists() for name in RAW_TABLES):
            self._download()
        return {name: pd.read_csv(RAW_DIR / f"{name}.csv") for name in RAW_TABLES}

    def _download(self) -> None:
        from datasets import load_dataset

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for name in RAW_TABLES:
            dataset = load_dataset(HF_REPO_ID, data_files=f"{name}.csv", split="train")
            dataset.to_pandas().to_csv(RAW_DIR / f"{name}.csv", index=False)

    def build_pairs(self, tables: dict[str, pd.DataFrame], per_class: int | None = None, seed: int = 42) -> pd.DataFrame:
        """Join matches with candidate and job text.

        per_class=None keeps every labelled pair. An integer keeps all Strong pairs and
        samples that many Weak and Medium pairs, as the earlier 3,174-pair version did.
        """
        matches = tables["matches"][["candidate_id", "job_id", "label_strength"]].copy()
        matches = matches[matches["label_strength"].isin(LABEL_MAP)]
        matches["label"] = matches["label_strength"].map(LABEL_MAP).astype(int)
        matches["candidate_id"] = matches["candidate_id"].astype(str)
        matches["job_id"] = matches["job_id"].astype(str)

        candidates = self._standardise(tables["cv"], "candidate_id", CV_TEXT_COLUMNS, CV_YEARS_COLUMNS, prefix="cv")
        jobs = self._standardise(tables["job"], "job_id", JOB_TEXT_COLUMNS, JOB_YEARS_COLUMNS, prefix="jd", category=True)
        joined = matches.merge(candidates, on="candidate_id", how="inner").merge(jobs, on="job_id", how="inner")

        if per_class is None:
            selected = joined
        else:
            parts = [joined[joined["label"] == 2]]
            for label in (0, 1):
                parts.append(self._stratified_sample(joined[joined["label"] == label], per_class, seed))
            selected = pd.concat(parts)
        selected = selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return self._add_features(selected)

    def export(self, pairs: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict:
        """Write cleaned_pairs.csv, dataset_stats.json, sample_row.json and sample_jobs.json."""
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        pairs.drop(columns=RAW_TEXT_COLUMNS).to_csv(CLEANED_PAIRS_FILE, index=False)

        stats = {
            "source": HF_REPO_ID,
            "raw_records": {name: int(len(table)) for name, table in tables.items()},
            "raw_label_distribution": {
                str(key): int(value) for key, value in tables["matches"]["label_strength"].value_counts().items()
            },
            "total_cleaned_pairs": int(len(pairs)),
            "class_distribution": {LABEL_NAMES[i]: int((pairs["label"] == i).sum()) for i in range(3)},
            "category_distribution": {str(k): int(v) for k, v in pairs["category"].value_counts().items()},
            "train_test_split": "80/20 stratified on the full pair table; test set balanced (see train_evaluate.py)",
            "excluded_precomputed_columns": PRECOMPUTED_SCORE_COLUMNS,
        }
        DATASET_STATS_FILE.write_text(json.dumps(stats, indent=2))

        row = pairs.iloc[0]
        sample_row = {
            "candidate_id": row["candidate_id"],
            "job_id": row["job_id"],
            "category": row["category"],
            "label": LABEL_NAMES[int(row["label"])],
            "candidate_experience_years": float(row["cv_years"]),
            "required_experience_years": float(row["jd_years"]),
            "resume_skills": json.loads(row["cv_skills"]),
            "job_skills": json.loads(row["jd_skills"]),
            "resume_text": row["cv_raw"],
            "job_description": row["jd_raw"],
        }
        SAMPLE_ROW_FILE.write_text(json.dumps(sample_row, indent=2))

        unique_jobs = pairs.drop_duplicates(subset=["job_id"]).head(5)
        sample_jobs = [
            {"title": f"{str(job['category']).title()} role {index + 1}", "description": job["jd_raw"]}
            for index, job in enumerate(unique_jobs.to_dict("records"))
        ]
        SAMPLE_JOBS_FILE.write_text(json.dumps(sample_jobs, indent=2))
        return stats

    def _standardise(
        self,
        frame: pd.DataFrame,
        id_column: str,
        text_candidates: Iterable[str],
        years_candidates: Iterable[str],
        prefix: str,
        category: bool = False,
    ) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                id_column: frame[id_column].astype(str),
                f"{prefix}_raw": frame[self._find(frame, text_candidates, id_column, "text")].fillna("").astype(str),
            }
        )
        years_column = self._find(frame, years_candidates, id_column, "years", required=False)
        out[f"{prefix}_years"] = (
            pd.to_numeric(frame[years_column], errors="coerce").fillna(0.0) if years_column else 0.0
        )
        if category:
            category_column = self._find(frame, CATEGORY_COLUMNS, id_column, "category", required=False)
            out["category"] = frame[category_column].astype(str) if category_column else "UNKNOWN"
        return out.drop_duplicates(subset=[id_column])

    @staticmethod
    def _find(frame: pd.DataFrame, candidates: Iterable[str], table: str, role: str, required: bool = True) -> str | None:
        for name in candidates:
            if name in frame.columns:
                return name
        if required:
            raise KeyError(
                f"No {role} column in the '{table}' table. Expected one of {list(candidates)}; "
                f"found {list(frame.columns)}."
            )
        return None

    @staticmethod
    def _stratified_sample(pool: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
        """Sample each job category in proportion so no single industry dominates a class."""
        if len(pool) <= per_class:
            return pool
        fraction = per_class / len(pool)
        sampled = pool.groupby("category", group_keys=False).sample(frac=fraction, random_state=seed)
        if len(sampled) > per_class:
            sampled = sampled.sample(n=per_class, random_state=seed)
        return sampled

    def _add_features(self, pairs: pd.DataFrame) -> pd.DataFrame:
        cv_documents = pairs[["candidate_id", "cv_raw"]].drop_duplicates("candidate_id")
        jd_documents = pairs[["job_id", "jd_raw"]].drop_duplicates("job_id")
        cv_cache = {key: self._resume_features(text) for key, text in zip(cv_documents["candidate_id"], cv_documents["cv_raw"])}
        jd_cache = {key: self._job_features(text) for key, text in zip(jd_documents["job_id"], jd_documents["jd_raw"])}
        return pd.DataFrame(
            {
                "candidate_id": pairs["candidate_id"].values,
                "job_id": pairs["job_id"].values,
                "category": pairs["category"].values,
                "label": pairs["label"].values,
                "cv_text": pairs["candidate_id"].map(lambda k: cv_cache[k]["text"]).values,
                "cv_skills": pairs["candidate_id"].map(lambda k: json.dumps(cv_cache[k]["skills"])).values,
                "cv_evidence_skills": pairs["candidate_id"].map(lambda k: json.dumps(cv_cache[k]["evidence_skills"])).values,
                "cv_years": pairs["cv_years"].values,
                "jd_text": pairs["job_id"].map(lambda k: jd_cache[k]["text"]).values,
                "jd_skills": pairs["job_id"].map(lambda k: json.dumps(jd_cache[k]["skills"])).values,
                "jd_required_skills": pairs["job_id"].map(lambda k: json.dumps(jd_cache[k]["required_skills"])).values,
                "jd_preferred_skills": pairs["job_id"].map(lambda k: json.dumps(jd_cache[k]["preferred_skills"])).values,
                "jd_years": pairs["jd_years"].values,
                "cv_raw": pairs["cv_raw"].values,
                "jd_raw": pairs["jd_raw"].values,
            }
        )

    def _resume_features(self, raw_text: str) -> dict:
        return {
            "text": self.preprocessor.clean_text(raw_text),
            "skills": self.preprocessor.extract_skills(raw_text),
            "evidence_skills": self.preprocessor.extract_evidence_skills(raw_text),
        }

    def _job_features(self, raw_text: str) -> dict:
        required, preferred = self.preprocessor.extract_job_skill_groups(raw_text)
        return {
            "text": self.preprocessor.clean_text(raw_text),
            "skills": self.preprocessor.extract_skills(raw_text),
            "required_skills": required,
            "preferred_skills": preferred,
        }
