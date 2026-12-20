# CareerLens AI

A resume-to-job matching app. Upload a PDF or paste resume text and a job description to see a model-based match estimate, experience summary, missing skills, and an ordered learning plan.

Built for CIS-315 Introduction to Artificial Intelligence.

## How it works

1. Training pairs come only from the Hugging Face dataset `Saharsha11/job-resume-matching`. Precomputed score fields are excluded from model features.
2. The pipeline combines TF-IDF word/phrase features with fourteen domain signals, including required/preferred skill coverage, action-verb skill evidence, and related-skill matches. Related technologies use explicit mappings, not pretrained semantic embeddings. The feature extractor is fitted within each training fold.
3. Five classifiers are tuned on the training split using randomized search and five-fold stratified cross-validation with macro F1. Class weights are tuned using out-of-fold predictions. All candidates are evaluated on the same balanced test set for each seed; test results do not select the best model.
4. The selected model's probabilities are sigmoid-calibrated using training-only cross-validation. Calibration metrics are reported separately from class-adjusted classification metrics.
5. The learning planner uses A* over a skill prerequisite graph to order missing required skills and their prerequisites by estimated learning hours.

## Project layout

```
backend/
  app/
    core/        dataset_loader, preprocessor, extractor, models, planner, visualizer, service, paths
    main.py      FastAPI routes
    schemas.py   request and response models
  train_evaluate.py   builds the dataset, trains the model, runs 5 evaluation seeds
  tests/              unit tests on small hand-written examples
frontend/        Vue 3 + Vite interface (Match and Performance views)
requirements.txt
```

## Setup

Requires Python 3.12 or 3.13 and Node.js 20+. Training downloads the dataset from Hugging Face if the local raw-data cache is absent, so internet access is required on the first run.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Frontend

```bash
cd frontend
npm ci
```

## Train and evaluate

From the project root, with the virtual environment active:

```bash
python backend/train_evaluate.py                        # all pairs (default)
python backend/train_evaluate.py --train-data subset    # earlier 3,174-pair style training set
python backend/train_evaluate.py --n-iter 8             # random-search iterations per candidate
```

The full-data cross-validation run can take a long time. It prints progress and `Done` when finished.

This writes:

- `backend/data/processed/cleaned_pairs.csv`, `dataset_stats.json`, `sample_row.json`
- `backend/saved_models/model_A.joblib` to `model_E.joblib` (one per tested model), `models_index.json`, and `skill_graph.joblib`
- `backend/reports/evaluation_summary.json` (all models, mean ± SD) and `strategy_comparison.csv`
- Charts in `backend/reports/charts/`

Run this before starting the app. The server loads the trained model once at startup, so restart it after retraining.

## What the app shows

- **Your chance of getting this job:** a match estimate from the selected model's class probabilities.
- **Your experience:** your years against the years the job asks for, with overlapping employment date ranges counted once.
- **Skills you are missing:** detected job skills are counted separately from prerequisite skills in the learning plan.

Use the **Model to test** dropdown to switch between the saved models. The Performance page compares them.

## Run the app

Terminal 1, backend:

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2, frontend:

```bash
cd frontend
npm run dev
```

Open http://localhost:5173. Select **Load sample** to try a real pair from the dataset.

## Evaluation

The best candidate is selected by unweighted cross-validated macro F1 on the training split. Reported classification metrics use class-adjusted predictions, with decision weights tuned from out-of-fold training predictions. The selected model's displayed class probabilities are sigmoid-calibrated using training-only cross-validation; Brier score, log loss, and expected calibration error are included in the evaluation report. Each seed creates a balanced test set (634 rows), shared by all candidates for that seed; these results do not reflect the dataset's real-world class prevalence. The saved previous evaluation is compared with the new feature run when available. Record experiment results and the team's rationale in `docs/EXPERIMENT_LOG.md`.

## Tests

```bash
cd backend
python -m pytest
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Model status and dataset summary |
| GET | `/api/models` | Available trained models |
| GET | `/api/sample` | Resume and job sample from the dataset |
| POST | `/api/analyze` | PDF or pasted resume text and a job description → match result and learning plan |
| POST | `/api/batch-rank` | Resume and a JSON list of `{title, description}` → ranked jobs |
| GET | `/api/evaluation` | Model metrics and charts |
