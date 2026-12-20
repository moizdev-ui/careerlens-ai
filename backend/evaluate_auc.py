"""Compute one-vs-rest ROC AUC on the seed-42 holdout using saved models.

Run from the project root:
    python backend/evaluate_auc.py
Writes saved_models/auc_summary.json and ROC/AUC plots under reports/charts/.
This scores the already-trained models without refitting; results cover seed 42 only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from train_evaluate import PRIMARY_SEED, load_model_frame, make_split  # noqa: E402
from app.core.extractor import REQUIRED_COLUMNS  # noqa: E402
from app.core.models import MatchModel  # noqa: E402
from app.core.paths import CHART_DIR, CLEANED_PAIRS_FILE, MODEL_DIR  # noqa: E402

CLASS_NAMES = ["Weak", "Medium", "Strong"]
LETTERS = "ABCDE"


def main() -> None:
    frame = load_model_frame(CLEANED_PAIRS_FILE)
    _, test = make_split(frame, PRIMARY_SEED)
    y = test["label"].to_numpy()
    summary = {}
    curves = {}
    print(f"Seed {PRIMARY_SEED} holdout | one-vs-rest ROC AUC")
    print(f"{'Model':<6}{'Candidate':<24}{'Weak':>10}{'Medium':>10}{'Strong':>10}{'Macro':>10}")

    for letter in LETTERS:
        path = MODEL_DIR / f"model_{letter}.joblib"
        if not path.exists():
            continue
        saved = MatchModel.load(path)
        name = saved.metadata.get("candidate", "") if isinstance(saved.metadata, dict) else ""
        proba = saved.predict_proba(test[REQUIRED_COLUMNS])
        aucs = [float(roc_auc_score((y == k).astype(int), proba[:, k])) for k in range(3)]
        roc_data = [roc_curve((y == k).astype(int), proba[:, k]) for k in range(3)]
        row = {class_name: {"auc": auc} for class_name, auc in zip(CLASS_NAMES, aucs)}
        row["macro"] = {"auc": float(np.mean(aucs))}
        row["candidate"] = name
        row["seed"] = PRIMARY_SEED
        summary[letter] = row
        curves[letter] = (name, aucs, roc_data)
        print(f"{letter:<6}{name:<24}{aucs[0]:>10.4f}{aucs[1]:>10.4f}{aucs[2]:>10.4f}{np.mean(aucs):>10.4f}")

    if not summary:
        raise FileNotFoundError(f"No saved model files found in {MODEL_DIR}")

    out = MODEL_DIR / "auc_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(16, 5), sharex=True, sharey=True)
    for class_index, (ax, class_name) in enumerate(zip(axes, CLASS_NAMES)):
        for model_index, (letter, (name, aucs, roc_data)) in enumerate(curves.items()):
            fpr, tpr, _ = roc_data[class_index]
            ax.plot(fpr, tpr, color=colors(model_index), label=f"{letter} {name} (AUC {aucs[class_index]:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(title=f"{class_name} vs rest", xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"One-vs-rest ROC curves (seed {PRIMARY_SEED} holdout)")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "roc_auc_curves_seed42.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    for letter, (name, aucs, roc_data) in curves.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        for class_index, class_name in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_data[class_index]
            ax.plot(fpr, tpr, label=f"{class_name} (AUC {aucs[class_index]:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"Model {letter}: {name} (seed {PRIMARY_SEED})")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(CHART_DIR / f"roc_auc_model_{letter}_seed42.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    labels = list(curves)
    names = [curves[letter][0] for letter in labels]
    class_values = [[curves[letter][1][i] for i in range(len(CLASS_NAMES))] for letter in labels]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
    for class_index, class_name in enumerate(CLASS_NAMES):
        values = [values[class_index] for values in class_values]
        bars = ax.bar(x + (class_index - 1) * width, values, width, label=class_name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, [f"{letter}\n{name}" for letter, name in zip(labels, names)])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ROC AUC")
    ax.set_title(f"Per-class ROC AUC by model (seed {PRIMARY_SEED})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / "roc_auc_class_comparison_seed42.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    macro_values = [float(np.mean(curves[letter][1])) for letter in labels]
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.3), 4.5))
    bars = ax.bar(labels, macro_values, color=[colors(i) for i in range(len(labels))])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Model")
    ax.set_ylabel("Macro ROC AUC")
    ax.set_title(f"Macro ROC AUC by model (seed {PRIMARY_SEED})")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "roc_auc_macro_comparison_seed42.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    heatmap_values = np.asarray([curves[letter][1] + [macro_values[i]] for i, letter in enumerate(labels)])
    fig, ax = plt.subplots(figsize=(7, max(3.5, len(labels) * 0.7)))
    image = ax.imshow(heatmap_values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), CLASS_NAMES + ["Macro"])
    ax.set_yticks(range(len(labels)), [f"{letter} {curves[letter][0]}" for letter in labels])
    ax.set_title(f"ROC AUC heatmap (seed {PRIMARY_SEED})")
    for i in range(heatmap_values.shape[0]):
        for j in range(heatmap_values.shape[1]):
            ax.text(j, i, f"{heatmap_values[i, j]:.3f}", ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, label="ROC AUC")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "roc_auc_heatmap_seed42.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved summary to {out}")
    print(f"Saved ROC/AUC plots to {CHART_DIR}")


if __name__ == "__main__":
    main()
