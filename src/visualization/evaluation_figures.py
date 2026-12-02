"""Plot the temporal evaluation and cross-dataset feature ablations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASETS = ("CIC-IDS2017", "UNSW-NB15")
MODEL_LABELS = {"Logistic Regression": "LR", "Random Forest": "RF", "MLP": "MLP"}
FEATURES = {
    "flow_duration_s": "Duration",
    "fwd_packets": "Forward packets",
    "bwd_packets": "Backward packets",
    "fwd_bytes": "Forward bytes",
    "bwd_bytes": "Backward bytes",
}


def plot_temporal(tables, figures):
    data = pd.read_csv(tables / "temporal_evaluation_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), sharey=True, layout="constrained")
    x = np.arange(len(MODEL_LABELS))
    for axis, name in zip(axes, DATASETS):
        rows = data.loc[data.dataset == name].set_index("model").loc[list(MODEL_LABELS)]
        axis.bar(x - .19, rows.f1_mean, width=.36, color="#27678d", label="F1")
        axis.bar(x + .19, rows.ap_mean, width=.36, color="#be682c", label="Average precision")
        axis.axhline(rows.test_prevalence.iloc[0], color="#374151", linestyle="--", label="Test prevalence")
        axis.set(title=name, xticks=x, xticklabels=MODEL_LABELS.values(), ylim=(0, 1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d8dee4", linewidth=.6)
    axes[0].set_ylabel("Mean across three seeds")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(figures / "temporal_evaluation.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def plot_feature_ablation(tables, figures):
    rows = []
    for key, model in (("logistic", "LR"), ("forest", "RF")):
        data = pd.read_csv(tables / f"feature_ablation_{key}_summary.csv")
        for name, direction in zip(DATASETS, ("CIC to UNSW", "UNSW to CIC")):
            subset = data.loc[(data.source == name) & (data.evaluation == "cross")]
            rows.append((f"{model}\n{direction}", subset.set_index("removed_feature").loc[list(FEATURES), "delta_ap_mean"]))
    values = np.column_stack([column for _, column in rows])
    limit = max(.01, np.abs(values).max())
    fig, ax = plt.subplots(figsize=(7.1, 3.4), layout="constrained")
    cells = ax.imshow(values, vmin=-limit, vmax=limit, cmap="RdBu", aspect="auto")
    ax.set(title="Cross-dataset average precision after feature removal",
           xticks=np.arange(len(rows)), xticklabels=[label for label, _ in rows],
           yticks=np.arange(len(FEATURES)), yticklabels=FEATURES.values())
    for (i, j), value in np.ndenumerate(values):
        color = "white" if abs(value) > .65 * limit else "#17283b"
        label = "0.000" if abs(value) < .0005 else f"{value:+.3f}"
        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(cells, ax=ax, label="Δ AP relative to the full model", fraction=.05)
    fig.savefig(figures / "feature_ablation_cross.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    tables, figures = root / "results" / "tables", root / "results" / "figures"
    figures.mkdir(exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "CYB-1"
    plot_temporal(tables, figures)
    plot_feature_ablation(tables, figures)
