"""Build the dataset, tune every candidate model, save each one, and evaluate them over 5 seeds.

Run from the project root:
    python backend/train_evaluate.py                       # all pairs for training (default)
    python backend/train_evaluate.py --train-data subset   # earlier 3,174-pair style training set

Every candidate is tuned on the training split only (5-fold cross-validation, macro F1).
Each candidate is then scored on the same balanced test sets across 5 seeds. Models are
saved as model_A.joblib, model_B.joblib, ... in the order of their cross-validated score.
The app lets the user choose among them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from app.core.dataset_loader import LABEL_NAMES as CLASS_NAMES  # noqa: E402
from app.core.dataset_loader import DatasetManager  # noqa: E402
from app.core.extractor import REQUIRED_COLUMNS  # noqa: E402
from app.core.models import MatchModel, search_candidates, tune_class_weights  # noqa: E402
from app.core.paths import (  # noqa: E402
    CLEANED_PAIRS_FILE,
    DATASET_STATS_FILE,
    EVALUATION_FILE,
    MODEL_DIR,
    MODEL_INDEX_FILE,
    SKILL_GRAPH_FILE,
    STRATEGY_FILE,
)
from app.core.planner import build_skill_graph, save_skill_graph  # noqa: E402
from app.core.visualizer import ChartGenerator  # noqa: E402

SEEDS = [42, 102, 202, 302, 402]
PRIMARY_SEED = 42
TEST_PER_CLASS = 240
SUBSET_PER_CLASS = 960
LETTERS = "ABCDEFGH"


def load_model_frame(path: Path = CLEANED_PAIRS_FILE) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["cv_text"] = frame["cv_text"].fillna("")
    frame["jd_text"] = frame["jd_text"].fillna("")
    for column in ("cv_skills", "jd_skills", "cv_evidence_skills", "jd_required_skills", "jd_preferred_skills"):
        frame[column] = frame[column].apply(json.loads)
    return frame


def make_split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 stratified split. Training keeps every pair; the test set is balanced."""
    train, test_pool = train_test_split(frame, test_size=0.2, stratify=frame["label"], random_state=seed)
    return train.reset_index(drop=True), balanced_test(test_pool, seed).reset_index(drop=True)


def balanced_test(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = [pool[pool["label"] == 2]]
    for label in (0, 1):
        parts.append(DatasetManager._stratified_sample(pool[pool["label"] == label], TEST_PER_CLASS, seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def training_subset(train: pd.DataFrame, mode: str, seed: int) -> pd.DataFrame:
    """'all' keeps every training pair. 'subset' keeps all Strong and samples the others evenly."""
    if mode == "all":
        return train
    parts = [train[train["label"] == 2]]
    for label in (0, 1):
        parts.append(DatasetManager._stratified_sample(train[train["label"] == label], SUBSET_PER_CLASS, seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
    }


def probability_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    one_hot = np.eye(len(CLASS_NAMES))[y_true]
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if selected.any():
            ece += float(selected.mean()) * abs(float(correct[selected].mean()) - float(confidence[selected].mean()))
    return {
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "log_loss": float(log_loss(y_true, probabilities, labels=np.arange(len(CLASS_NAMES)))),
        "expected_calibration_error": ece,
    }


def aggregate(runs: list[dict], keys: list[str] | None = None) -> dict:
    keys = keys or ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    return {
        key: {
            "mean": float(np.mean([run[key] for run in runs])),
            "std": float(np.std([run[key] for run in runs], ddof=1)),
        }
        for key in keys
    }


def per_class_summary(runs: list[dict]) -> dict:
    return {
        name: {
            metric: {
                "mean": float(np.mean([run["per_class"][name][metric] for run in runs])),
                "std": float(np.std([run["per_class"][name][metric] for run in runs], ddof=1)),
            }
            for metric in ("precision", "recall", "f1")
        }
        for name in CLASS_NAMES
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train, save and evaluate the CareerLens match models.")
    parser.add_argument("--train-data", choices=["all", "subset"], default="all")
    parser.add_argument("--n-iter", type=int, default=8, help="Random-search iterations per candidate.")
    args = parser.parse_args(argv)
    baseline_evaluation = json.loads(EVALUATION_FILE.read_text()) if EVALUATION_FILE.exists() else None

    manager = DatasetManager()
    tables = manager.load_raw()
    pairs = manager.build_pairs(tables, per_class=None)
    manager.export(pairs, tables)
    frame = load_model_frame()
    print(f"Pairs in table: {len(frame)} | distribution: {frame['label'].value_counts().sort_index().tolist()}")

    train_full, primary_test = make_split(frame, PRIMARY_SEED)
    train = training_subset(train_full, args.train_data, PRIMARY_SEED)
    X_train, y_train = train[REQUIRED_COLUMNS], train["label"].to_numpy()
    print(f"Training rows: {len(train)} ({args.train_data}) | balanced test rows: {len(primary_test)}")

    print("Tuning every candidate on the training split (macro F1, 5-fold CV)...")
    results = search_candidates(X_train, y_train, seed=PRIMARY_SEED, n_iter=args.n_iter)
    feature_count = int(results[0].estimator.named_steps["features"].transform(X_train.head(2)).shape[1])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    charts = ChartGenerator()
    models_report, index_entries, strategy_rows = [], [], []
    per_seed_scores: dict[str, list[dict]] = {}

    for rank, result in enumerate(results):
        letter = LETTERS[rank]
        print(f"Model {letter}: {result.name} (CV macro F1 {result.cv_f1_mean:.4f})")
        weights, oof_before, oof_after = tune_class_weights(result.estimator, X_train, y_train, seed=PRIMARY_SEED)

        runs = []
        calibrated_probability_runs = []
        for seed in SEEDS:
            seed_train_full, seed_test = make_split(frame, seed)
            seed_train = training_subset(seed_train_full, args.train_data, seed)
            seed_y = seed_train["label"].to_numpy()
            test_y = seed_test["label"].to_numpy()
            model = clone(result.estimator).fit(seed_train[REQUIRED_COLUMNS], seed_y)
            proba = model.predict_proba(seed_test[REQUIRED_COLUMNS])
            weighted_prediction = (proba * weights).argmax(axis=1)
            run = score(test_y, weighted_prediction)
            run.update(probability_metrics(test_y, proba))
            run["seed"] = seed
            run["confusion_matrix"] = confusion_matrix(test_y, weighted_prediction, labels=[0, 1, 2]).tolist()
            if rank == 0:
                calibrated = CalibratedClassifierCV(
                    estimator=clone(result.estimator), method="sigmoid", cv=3
                ).fit(seed_train[REQUIRED_COLUMNS], seed_y)
                calibrated_probabilities = calibrated.predict_proba(seed_test[REQUIRED_COLUMNS])
                calibrated_probability_runs.append(probability_metrics(test_y, calibrated_probabilities))
            runs.append(run)
        per_seed_scores[letter] = runs
        summary = aggregate(runs, ["accuracy", "macro_precision", "macro_recall", "macro_f1", "brier_score", "log_loss", "expected_calibration_error"])
        calibrated_summary = aggregate(calibrated_probability_runs, ["brier_score", "log_loss", "expected_calibration_error"]) if rank == 0 else None

        MatchModel(
            pipeline=result.estimator,
            class_weights=weights,
            metadata={"letter": letter, "candidate": result.name, "best_params": {k: str(v) for k, v in result.best_params.items()}},
        ).save(MODEL_DIR / f"model_{letter}.joblib")

        models_report.append(
            {
                "letter": letter,
                "candidate": result.name,
                "cv_macro_f1": {"mean": result.cv_f1_mean, "std": result.cv_f1_std},
                "oof_macro_f1_before_weights": oof_before,
                "oof_macro_f1_after_weights": oof_after,
                "decision_weights": {name: float(w) for name, w in zip(CLASS_NAMES, weights)},
                "best_params": {k: str(v) for k, v in result.best_params.items()},
                "summary": summary,
                "per_class": per_class_summary(runs),
                "macro_f1_per_seed": [round(run["macro_f1"], 4) for run in runs],
                "calibrated_probability_metrics": calibrated_summary,
            }
        )
        index_entries.append({"letter": letter, "candidate": result.name, "file": f"model_{letter}.joblib", "weights": weights.tolist()})
        strategy_rows.append(
            {
                "model": letter,
                "candidate": result.name,
                "cv_macro_f1_mean": round(result.cv_f1_mean, 4),
                "cv_macro_f1_std": round(result.cv_f1_std, 4),
                "test_macro_f1_mean_5_runs": round(summary["macro_f1"]["mean"], 4),
                "test_macro_f1_std_5_runs": round(summary["macro_f1"]["std"], 4),
                "test_accuracy_mean_5_runs": round(summary["accuracy"]["mean"], 4),
            }
        )

    best = models_report[0]
    best_runs = per_seed_scores[best["letter"]]
    best_matrix = best_runs[0]["confusion_matrix"]

    save_skill_graph(build_skill_graph(), SKILL_GRAPH_FILE)
    final_calibrator = CalibratedClassifierCV(
        estimator=clone(results[0].estimator), method="sigmoid", cv=5
    ).fit(X_train, y_train)
    calibrated_model = MatchModel(
        pipeline=final_calibrator,
        class_weights=np.asarray(index_entries[0]["weights"]),
        metadata={
            "letter": best["letter"],
            "candidate": best["candidate"],
            "probability_calibration": "sigmoid, 5-fold cross-validation on training data",
        },
    )
    calibrated_model.save(MODEL_DIR / f"model_{best['letter']}.joblib")
    MODEL_INDEX_FILE.write_text(json.dumps({"best": best["letter"], "models": index_entries}, indent=2))
    calibrated_model.save(MODEL_DIR / "match_model.joblib")

    charts.plot_model_benchmark(best["summary"])
    charts.plot_confusion_matrix(best_matrix, CLASS_NAMES)
    charts.plot_strategy_comparison(
        [
            {"strategy": f"{row['model']} {row['candidate']}", "cv_macro_f1_mean": row["cv_macro_f1_mean"], "cv_macro_f1_std": row["cv_macro_f1_std"]}
            for row in strategy_rows
        ]
    )

    stats = json.loads(DATASET_STATS_FILE.read_text())
    stats["feature_count"] = feature_count
    stats["train_test_split"] = f"80/20 stratified; training uses {args.train_data} pairs; test set balanced"
    DATASET_STATS_FILE.write_text(json.dumps(stats, indent=2))

    pd.DataFrame(strategy_rows).to_csv(STRATEGY_FILE, index=False)
    evaluation = {
        "best": best["letter"],
        "class_names": CLASS_NAMES,
        "seeds": SEEDS,
        "split": "stratified 80/20; balanced test set",
        "training": {"data": args.train_data, "rows_primary_split": int(len(train)), "search_iterations": args.n_iter},
        "dataset_pairs": int(len(frame)),
        "models": models_report,
        "summary": best["summary"],
        "per_class": best["per_class"],
        "decision_weights": best["decision_weights"],
        "primary_confusion_matrix": best_matrix,
        "runs": best_runs,
        "probability_calibration": {
            "method": "sigmoid calibration using training-only cross-validation",
            "uncalibrated_test_metrics": {
                key: best["summary"][key] for key in ("brier_score", "log_loss", "expected_calibration_error")
            },
            "calibrated_test_metrics": best["calibrated_probability_metrics"],
            "baseline_comparison": (
                {
                    "baseline_best_model": baseline_evaluation.get("models", [{}])[0].get("candidate"),
                    "baseline_metrics": {
                        key: baseline_evaluation["summary"][key]
                        for key in ("accuracy", "macro_f1")
                        if key in baseline_evaluation["summary"]
                    },
                    "updated_best_model": best["candidate"],
                    "updated_metrics": {
                        "accuracy": best["summary"]["accuracy"],
                        "macro_f1": best["summary"]["macro_f1"],
                    },
                    "delta": {
                        key: best["summary"][key]["mean"] - baseline_evaluation["summary"][key]["mean"]
                        for key in ("accuracy", "macro_f1")
                    },
                    "baseline_calibration_metrics": "not recorded in the previous evaluation",
                    "test_protocol": "same five seeds and balanced-test construction as the saved baseline",
                }
                if baseline_evaluation and "summary" in baseline_evaluation
                else None
            ),
        },
    }
    EVALUATION_FILE.write_text(json.dumps(evaluation, indent=2))
    print(json.dumps({"best": best["letter"], "candidates": [(m["letter"], m["candidate"], round(m["summary"]["macro_f1"]["mean"], 4)) for m in models_report]}, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
