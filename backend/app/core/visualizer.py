"""Matplotlib chart rendering for the web app and the written report."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from app.core.paths import CHART_DIR  # noqa: E402

PRIMARY = "#1f3a5f"
MUTED = "#8a94a6"
ACCENT = "#2a7f62"
GRID = "#d9dde5"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#222222",
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


class ChartGenerator:
    """Renders charts as base64 PNG strings and, optionally, as static files."""

    def __init__(self, output_dir: Path = CHART_DIR, web_dpi: int = 130, report_dpi: int = 250) -> None:
        self.output_dir = output_dir
        self.web_dpi = web_dpi
        self.report_dpi = report_dpi
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_feature_breakdown(self, signals: Mapping[str, float]) -> str:
        labels = list(signals.keys())
        values = [float(signals[label]) for label in labels]
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        bars = ax.barh(labels, values, color=PRIMARY, height=0.55)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Score (0 to 1)")
        ax.set_title("Match signals")
        ax.invert_yaxis()
        for bar, value in zip(bars, values):
            ax.text(min(value + 0.015, 0.98), bar.get_y() + bar.get_height() / 2, f"{value:.0%}", va="center", fontsize=9)
        return self._to_base64(fig, self.web_dpi)

    def plot_class_probabilities(self, probabilities: Mapping[str, float]) -> str:
        labels = list(probabilities.keys())
        values = [float(probabilities[label]) for label in labels]
        colors = [MUTED, MUTED, ACCENT]
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        bars = ax.bar(labels, values, color=colors[: len(labels)], width=0.55)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title("Match level likelihood")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.0%}", ha="center", fontsize=9)
        return self._to_base64(fig, self.web_dpi)

    def plot_model_benchmark(self, summary: Mapping[str, Mapping[str, float]], save_as: str | None = "model_benchmark_5run.png") -> str:
        metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
        labels = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
        means = [summary[m]["mean"] for m in metrics]
        stds = [summary[m]["std"] for m in metrics]
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        x = np.arange(len(metrics))
        ax.bar(x, means, yerr=stds, capsize=5, color=PRIMARY, width=0.55, error_kw={"ecolor": "#333333", "lw": 1})
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title("Test performance over 5 runs (mean ± SD)")
        for xi, mean in zip(x, means):
            ax.text(xi, mean + 0.04, f"{mean:.1%}", ha="center", fontsize=9)
        return self._finish(fig, save_as)

    def plot_confusion_matrix(self, matrix: Sequence[Sequence[int]], class_names: Sequence[str], save_as: str | None = "best_model_confusion_matrix.png") -> str:
        cm = np.asarray(matrix, dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        normalised = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised recall")
        ax.set_xticks(range(len(class_names)), class_names, rotation=20, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (primary split)")
        ax.grid(False)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                colour = "white" if normalised[i, j] > 0.6 else "#222222"
                ax.text(j, i, f"{int(cm[i, j])}\n({normalised[i, j]:.1%})", ha="center", va="center", color=colour, fontsize=9)
        return self._finish(fig, save_as)

    def plot_strategy_comparison(self, rows: Sequence[Mapping[str, float]], save_as: str | None = "strategy_comparison.png") -> str:
        labels = [row["strategy"] for row in rows]
        means = [row["cv_macro_f1_mean"] for row in rows]
        stds = [row["cv_macro_f1_std"] for row in rows]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        y = np.arange(len(rows))
        ax.barh(y, means, xerr=stds, color=PRIMARY, height=0.55, error_kw={"ecolor": "#333333", "lw": 1})
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Cross-validated macro F1 (training split, mean ± SD)")
        ax.set_title("Candidate comparison")
        return self._finish(fig, save_as)

    def _finish(self, fig, save_as: str | None) -> str:
        if save_as:
            fig.savefig(self.output_dir / save_as, dpi=self.report_dpi, bbox_inches="tight")
        encoded = self._to_base64(fig, self.web_dpi)
        return encoded

    @staticmethod
    def _to_base64(fig, dpi: int) -> str:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
