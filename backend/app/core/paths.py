"""Filesystem locations shared by training, the API and the reports."""

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
MODEL_DIR = BACKEND_DIR / "saved_models"
REPORT_DIR = BACKEND_DIR / "reports"
CHART_DIR = REPORT_DIR / "charts"

for _folder in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR, CHART_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

MODEL_INDEX_FILE = MODEL_DIR / "models_index.json"
SKILL_GRAPH_FILE = MODEL_DIR / "skill_graph.joblib"
EVALUATION_FILE = REPORT_DIR / "evaluation_summary.json"
DATASET_STATS_FILE = PROCESSED_DIR / "dataset_stats.json"
SAMPLE_ROW_FILE = PROCESSED_DIR / "sample_row.json"
SAMPLE_JOBS_FILE = PROCESSED_DIR / "sample_jobs.json"
CLEANED_PAIRS_FILE = PROCESSED_DIR / "cleaned_pairs.csv"
STRATEGY_FILE = REPORT_DIR / "strategy_comparison.csv"
