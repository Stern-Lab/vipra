#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from textwrap import fill

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


RELEASE_ROOT = Path(__file__).resolve().parents[2]
THESIS_SCRIPT = RELEASE_ROOT / "external/thesis/figure2_embedding_landscape.py"
OUT_DIR = RELEASE_ROOT / "outputs/pca_review"
ANNOTATED_PLOT_COLOR = "#3F3F3F"
UNKNOWN_PLOT_COLOR = "#E1E1E1"


def load_thesis_module():
    sys.path.insert(0, str(THESIS_SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("thesis_figure2_embedding_landscape", THESIS_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {THESIS_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_projection(X: np.ndarray, metadata: pd.DataFrame):
    annotated_mask = metadata["annotated"].to_numpy(dtype=bool)
    scaler = StandardScaler()
    X_annotated_scaled = scaler.fit_transform(X[annotated_mask])

    pca = PCA(n_components=2, svd_solver="full", random_state=42)
    annotated_pca = pca.fit_transform(X_annotated_scaled).astype(np.float32, copy=False)
    unannotated_pca = pca.transform(scaler.transform(X[~annotated_mask])).astype(np.float32, copy=False)

    pca_coords = np.empty((len(metadata), 2), dtype=np.float32)
    pca_coords[annotated_mask] = annotated_pca
    pca_coords[~annotated_mask] = unannotated_pca
    return pca_coords, pca.explained_variance_ratio_


def clean_axis(ax: plt.Axes, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontsize=9.2)
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.tick_params(axis="both", labelsize=8, length=2.5, color="#888888")
    ax.grid(True, color="#D7D7D7", linewidth=0.65, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B5B5B5")
    ax.spines["bottom"].set_color("#B5B5B5")
    ax.set_aspect("equal", adjustable="box")


def add_panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(
        0.01,
        0.99,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        zorder=10,
    )


def plot_focus(
    ax: plt.Axes,
    coords: np.ndarray,
    metadata: pd.DataFrame,
    label: str,
    color: str,
    letter: str,
    *,
    xlabel: str,
    ylabel: str,
    thesis,
) -> None:
    annotated = metadata["annotated"].to_numpy(dtype=bool)
    focus = metadata["go_terms"].apply(lambda terms: label in terms).to_numpy(dtype=bool)
    ax.scatter(coords[annotated, 0], coords[annotated, 1], s=3.0, c=ANNOTATED_PLOT_COLOR, alpha=0.18, linewidths=0)
    ax.scatter(coords[focus, 0], coords[focus, 1], s=6.5, c=color, alpha=0.82, linewidths=0)
    clean_axis(ax, xlabel, ylabel)
    add_panel_label(ax, letter)


def set_shared_limits(axes, coords: np.ndarray) -> None:
    x_padding = 0.02
    y_padding = 0.18
    x_span, y_span = np.ptp(coords[:, 0]), np.ptp(coords[:, 1])
    xlim = (coords[:, 0].min() - x_padding * x_span, coords[:, 0].max() + x_padding * x_span)
    ylim = (coords[:, 1].min() - y_padding * y_span, coords[:, 1].max() + y_padding * y_span)
    for ax in axes:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)


def add_legend(fig: plt.Figure, thesis, metadata: pd.DataFrame, focus_categories: list[str]) -> None:
    focus_counts = [
        int(metadata["go_terms"].apply(lambda terms, label=label: label in terms).sum())
        for label in thesis.FOCUS_LABELS
    ]
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=5,
            markerfacecolor=ANNOTATED_PLOT_COLOR, markeredgewidth=0,
            label="Other annotated clusters",
        ),
    ]
    for letter, label, category, focus_n in zip("ABC", thesis.FOCUS_LABELS, focus_categories, focus_counts):
        handles.append(
            Line2D(
                [], [], marker="o", linestyle="none", markersize=6,
                markerfacecolor=thesis.CATEGORY_COLORS[category], markeredgewidth=0,
                label=f"{letter}: {fill(label, width=72)} ({category}; n={focus_n:,})",
            )
        )
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=1,
        frameon=False,
        fontsize=thesis.LEGEND_SIZE,
        handletextpad=0.55,
        labelspacing=0.65,
    )


def plot_three_panel(stem: str, coords: np.ndarray, metadata: pd.DataFrame, variance: np.ndarray, thesis) -> None:
    metadata_table = pd.read_csv(thesis.GO_META_PATH, sep="\t")
    term_to_category = dict(zip(metadata_table["go_term"], metadata_table["category"]))
    focus_categories = [term_to_category[label] for label in thesis.FOCUS_LABELS]

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 6.45), sharex=True, sharey=True)
    xlabel = f"PC1 ({variance[0] * 100:.1f}% variance)"
    ylabel = f"PC2 ({variance[1] * 100:.1f}% variance)"
    for i, (ax, label, category) in enumerate(zip(axes, thesis.FOCUS_LABELS, focus_categories)):
        plot_focus(
            ax,
            coords,
            metadata,
            label,
            thesis.CATEGORY_COLORS[category],
            chr(ord("A") + i),
            xlabel=xlabel,
            ylabel=ylabel if i == 0 else "",
            thesis=thesis,
        )
    set_shared_limits(axes, coords[metadata["annotated"].to_numpy(dtype=bool)])
    add_legend(fig, thesis, metadata, focus_categories)
    fig.subplots_adjust(left=0.088, right=0.995, bottom=0.23, top=0.955, wspace=0.12)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thesis = load_thesis_module()
    X, metadata = thesis.load_dataset(thesis.DATASETS["50% identity"])
    pca_coords, variance = fit_projection(X, metadata)

    pd.DataFrame(
        {
            "cluster_id": metadata["cluster_id"],
            "annotation_status": np.where(metadata["annotated"], "annotated", "unknown"),
            "PC1": pca_coords[:, 0],
            "PC2": pca_coords[:, 1],
        }
    ).to_csv(OUT_DIR / "figure2_pca_coordinates_cov0_id0.5_cov0.7.tsv.gz", sep="\t", index=False)
    pd.DataFrame(
        {
            "PC": ["PC1", "PC2"],
            "explained_variance_ratio": variance,
            "explained_variance_percent": variance * 100.0,
        }
    ).to_csv(OUT_DIR / "figure2_pca_explained_variance.tsv", sep="\t", index=False)
    plot_three_panel("figure2_direct_pca_landscape", pca_coords, metadata, variance, thesis)


if __name__ == "__main__":
    main()
