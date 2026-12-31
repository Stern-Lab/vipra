#!/usr/bin/env python3
"""Figure 2: PCA landscape of ESM2 cluster embeddings, three label-focused panels.

Requires the ESM2/ESMFold embedding archive, which is not part of the release.
Generate it with software_release/embeddings/esmfold_embeddings.py (needs a GPU),
or pass an existing copy as the first argument.

Writes the figure plus the PC coordinates and explained variance, so the numbers
quoted in the caption can be checked without rerunning the projection.

Near but not identical to the published figure. The release cohort carries 80
annotated clusters that the published run dropped for want of stored member
sequences, which moves PC1 from 15.148% to 15.152% (so the axis label reads 15.2%
rather than 15.1%) and adds one cluster each to panels B and C (374 and 302
against the published 373 and 301). Panel A and PC2 are unchanged. None of this
touches the 8,487-cluster evaluation set used everywhere else.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from textwrap import fill

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from figure_style import (CATEGORY_COLORS, LEGEND_SIZE, apply_thesis_figure_style,
                          display_category)

apply_thesis_figure_style()
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
COHORT = RELEASE_ROOT / "data_release/benchmark_cohorts/mmseqs_unsliced_clusters/id0.5"
GO_META_PATH = (RELEASE_ROOT /
                "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv")
OUT_FIGS = RELEASE_ROOT / "outputs/figures"
OUT_TABLES = RELEASE_ROOT / "outputs/tables"

DEFAULT_EMBEDDINGS = RELEASE_ROOT / "external/embeddings/esmfold_vertebrate_reps.npz"
EMBEDDINGS = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_EMBEDDINGS

FOCUS_LABELS = [
    "T=1 icosahedral viral capsid",
    "RNA-directed RNA polymerase activity",
    "symbiont-mediated perturbation of host ubiquitin-like protein modification",
]

ANNOTATED_COLOR = "#4D4D4D"
UNKNOWN_COLOR = "#D6D6D6"
def parse_terms(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (SyntaxError, ValueError):
            pass
    return [x.strip() for x in text.split(";") if x.strip()]


def load_dataset() -> tuple[np.ndarray, pd.DataFrame]:
    annotated_path = COHORT / "vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz"
    all_path = COHORT / "vertebrate_cluster_summary.tsv.gz"
    embeddings_path = EMBEDDINGS
    if not embeddings_path.exists():
        raise SystemExit(
            f"Embedding archive not found: {embeddings_path}\n"
            "It is not part of the release (about 205 MB). Either pass a path as the\n"
            "first argument, or place a copy at external/embeddings/.\n"
            "To generate it, run software_release/embeddings/esmfold_embeddings.py on\n"
            "the id0.5 vertebrate representatives; that step needs a GPU."
        )

    annotated = pd.read_csv(annotated_path, sep="\t", usecols=["cluster_id", "go_list"])
    all_clusters = pd.read_csv(all_path, sep="\t", usecols=["cluster_id"])
    annotated["cluster_id"] = annotated["cluster_id"].astype(str)
    all_clusters["cluster_id"] = all_clusters["cluster_id"].astype(str)
    annotated["go_terms"] = annotated["go_list"].apply(parse_terms)

    archive = np.load(embeddings_path, allow_pickle=True)
    entries = np.asarray([str(x) for x in archive["entries"]], dtype=object)
    embeddings = archive["esm2"].astype(np.float32, copy=False)
    valid = np.isfinite(embeddings).all(axis=1) & np.any(embeddings != 0, axis=1)
    entry_to_index = {entry: i for i, entry in enumerate(entries[valid])}
    valid_embeddings = embeddings[valid]

    annotated_ids = set(annotated["cluster_id"])
    metadata = all_clusters[all_clusters["cluster_id"].isin(entry_to_index)].copy()
    metadata["annotated"] = metadata["cluster_id"].isin(annotated_ids)
    term_map = dict(zip(annotated["cluster_id"], annotated["go_terms"]))
    metadata["go_terms"] = metadata["cluster_id"].map(term_map).apply(
        lambda x: x if isinstance(x, list) else []
    )
    X = np.vstack([valid_embeddings[entry_to_index[x]] for x in metadata["cluster_id"]])
    return X.astype(np.float32, copy=False), metadata.reset_index(drop=True)


def project_dataset(X: np.ndarray, metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """PC1/PC2 fitted on the annotated clusters; unannotated clusters projected in."""
    annotated_mask = metadata["annotated"].to_numpy(dtype=bool)
    scaler = StandardScaler()
    X_annotated_scaled = scaler.fit_transform(X[annotated_mask])

    pca = PCA(n_components=2, svd_solver="full", random_state=42)
    annotated_pca = pca.fit_transform(X_annotated_scaled).astype(np.float32, copy=False)
    unannotated_pca = pca.transform(
        scaler.transform(X[~annotated_mask])
    ).astype(np.float32, copy=False)

    coords = np.empty((len(metadata), 2), dtype=np.float32)
    coords[annotated_mask] = annotated_pca
    coords[~annotated_mask] = unannotated_pca
    return coords, pca.explained_variance_ratio_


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
        0.01, 0.99, letter, transform=ax.transAxes, ha="left", va="top",
        fontsize=14, fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        zorder=10,
    )


def plot_focus(ax, coords, metadata, label, color, letter, *, xlabel, ylabel) -> None:
    annotated = metadata["annotated"].to_numpy(dtype=bool)
    focus = metadata["go_terms"].apply(lambda terms: label in terms).to_numpy(dtype=bool)
    ax.scatter(coords[annotated, 0], coords[annotated, 1], s=3.0,
               c=ANNOTATED_COLOR, alpha=0.18, linewidths=0)
    ax.scatter(coords[focus, 0], coords[focus, 1], s=6.5,
               c=color, alpha=0.82, linewidths=0)
    clean_axis(ax, xlabel, ylabel)
    add_panel_label(ax, letter)


def set_shared_limits(axes, coords: np.ndarray) -> None:
    x_padding, y_padding = 0.02, 0.18
    x_span, y_span = np.ptp(coords[:, 0]), np.ptp(coords[:, 1])
    xlim = (coords[:, 0].min() - x_padding * x_span,
            coords[:, 0].max() + x_padding * x_span)
    ylim = (coords[:, 1].min() - y_padding * y_span,
            coords[:, 1].max() + y_padding * y_span)
    for ax in axes:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)


def main() -> None:
    metadata_table = pd.read_csv(GO_META_PATH, sep="\t")
    term_to_category = dict(zip(metadata_table["go_term"], metadata_table["category"]))
    missing = [label for label in FOCUS_LABELS if label not in term_to_category]
    if missing:
        raise ValueError(f"Missing curated category mapping for: {missing}")
    focus_categories = [term_to_category[label] for label in FOCUS_LABELS]
    unknown = [c for c in focus_categories if c not in CATEGORY_COLORS]
    if unknown:
        raise ValueError(f"Mapped categories absent from shared palette: {unknown}")

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    print(f"Embeddings: {EMBEDDINGS}", flush=True)
    print("Loading and projecting the 50% identity cohort", flush=True)
    X, metadata = load_dataset()
    coords, variance = project_dataset(X, metadata)
    n_annotated = int(metadata["annotated"].sum())
    print(f"clusters: {len(metadata):,} ({n_annotated:,} annotated, "
          f"{len(metadata) - n_annotated:,} unannotated)")
    print(f"PC1 {variance[0] * 100:.1f}%, PC2 {variance[1] * 100:.1f}% of variance")

    pd.DataFrame({
        "cluster_id": metadata["cluster_id"],
        "annotation_status": np.where(metadata["annotated"], "annotated", "unknown"),
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
    }).to_csv(OUT_TABLES / "figure2_pca_coordinates.tsv.gz", sep="\t", index=False)
    pd.DataFrame({
        "PC": ["PC1", "PC2"],
        "explained_variance_ratio": variance,
        "explained_variance_percent": variance * 100.0,
    }).to_csv(OUT_TABLES / "figure2_pca_explained_variance.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 6.45), sharex=True, sharey=True)
    xlabel = f"PC1 ({variance[0] * 100:.1f}% variance)"
    ylabel = f"PC2 ({variance[1] * 100:.1f}% variance)"
    for i, (ax, label, category) in enumerate(zip(axes, FOCUS_LABELS, focus_categories)):
        plot_focus(ax, coords, metadata, label, CATEGORY_COLORS[category],
                   chr(ord("A") + i), xlabel=xlabel, ylabel=ylabel if i == 0 else "")
    set_shared_limits(axes, coords[metadata["annotated"].to_numpy(dtype=bool)])

    focus_counts = [
        int(metadata["go_terms"].apply(lambda terms, lab=label: lab in terms).sum())
        for label in FOCUS_LABELS
    ]
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=5,
                      markerfacecolor=ANNOTATED_COLOR, markeredgewidth=0,
                      label="Other annotated clusters")]
    for letter, label, category, n in zip("ABC", FOCUS_LABELS, focus_categories, focus_counts):
        handles.append(Line2D(
            [], [], marker="o", linestyle="none", markersize=6,
            markerfacecolor=CATEGORY_COLORS[category], markeredgewidth=0,
            label=f"{letter}: {fill(label, width=72)} "
                  f"({display_category(category)}; n={n:,})",
        ))
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               bbox_to_anchor=(0.5, 0.055), ncol=1, frameon=False, fontsize=LEGEND_SIZE,
               handletextpad=0.55, labelspacing=0.65)
    fig.subplots_adjust(left=0.088, right=0.995, bottom=0.23, top=0.955, wspace=0.12)
    out = OUT_FIGS / "figure2_embedding_landscape.png"
    fig.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
