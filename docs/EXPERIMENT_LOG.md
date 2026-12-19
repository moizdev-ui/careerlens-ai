# Experiment log

Fill this in yourselves as you run each experiment. Every row must come from your own run
(paste the numbers from `backend/reports/strategy_comparison.csv` and `evaluation_summary.json`),
and every "why" must be your reasoning. Do not copy text from this template or from an AI tool
without understanding it, because the viva will ask about each row.

## Full-data tuning comparison

Both runs use the same five-fold `StratifiedKFold` macro-F1 search on the training split, with
8 randomized parameter settings per candidate (the current default). The subset run used 2,539
training rows; the full-data run used 98,048. Each seed produces a balanced 634-row test set,
shared by all candidates for that seed; test rows are not used for tuning. The subset report only gives one approximate score
for the linear models as a group, so individual subset scores and test scores are intentionally
left unfilled rather than guessed. The team should fill in the justification column in their own
words after reviewing the run artifacts.

The full-data CV scores are not directly comparable to the subset scores as evidence of a code
regression: `training_subset` retains every Strong pair but samples Weak and Medium pairs by
category, while `--train-data all` includes all Weak and Medium rows. The larger run therefore
changes the validation population and difficulty. Class weighting means class imbalance alone is
not a sufficient explanation; use per-class CV scores and any convergence warnings from the run
to investigate further. Model ranking uses unweighted CV predictions, while reported test metrics
use class-adjusted predictions with weights tuned from out-of-fold training predictions. Test
metrics use balanced test sets and should not be read as real-world-prevalence estimates. The pipeline fits TF-IDF and dense-signal scaling inside each training
fold, so the current feature extraction code does not show train/validation leakage.

| Model | Subset CV macro F1 (2,539 rows) | Full-data CV macro F1 (98,048 rows) | Search settings | Team's reason for change (fill in) |
|---|---:|---:|---|---|
| Logistic regression | ~0.78 (linear models, reported collectively) | 0.6396 | `C`: log-uniform 0.01–100; balanced class weights; max_iter=3000 | |
| Calibrated linear SVM | ~0.78 (linear models, reported collectively) | 0.5649 | `C`: log-uniform 0.01–100; balanced class weights; max_iter=10000; calibration CV=3 | |
| Linear SGD | ~0.78 (linear models, reported collectively) | 0.6443 | `alpha`: log-uniform 1e-5–1e-2; balanced class weights; max_iter=3000 | |
| Gradient boosting | Not reported | 0.7215 | learning rate 0.03–0.3; max leaf nodes 15/31/63; max_iter 300/600; L2 1e-3–10; SVD 100/200 | |
| Neural network | Not reported | 0.7808 | hidden layers 128/64; alpha 1e-5–1e-2; learning rate 1e-4–1e-2; max_iter=300 | |

## Earlier experiments

| # | What we changed | Why we changed it (our reasoning) | Training data | Best model | CV macro F1 (mean ± SD) | Test macro F1 (5 runs) | Kept? and why |
|---|---|---|---|---|---|---|---|
| 1 | Baseline: MLP on 3,174 balanced pairs (previous report) | Starting point from the first report | 3,174 subset | MLP | | 76.48% ± 0.50% (old run) | Baseline |
| 2 | | | | | | | |
| 3 | | | | | | | |

## Parameters we chose and why

For each parameter in `backend/app/core/models.py` (search ranges) and the final chosen values
in `backend/reports/evaluation_summary.json`, write one line: the value, the range we searched,
and what the result showed us.

| Parameter | Range searched | Chosen value | What our experiment showed |
|---|---|---|---|
| | | | |

## Decisions we are not sure about

List anything you would change with more time, or anything the viva might challenge.
