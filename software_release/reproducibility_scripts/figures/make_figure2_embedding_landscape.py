#!/usr/bin/env python3
"""Figure 2: UMAP landscape of ESM2 cluster embeddings, three label-focused panels.

Requires the ESM2/ESMFold embedding archive, which is not part of the release.
Generate it with software_release/embeddings/esmfold_embeddings.py (needs a GPU),
or pass an existing copy as the first argument. Also needs umap-learn, which the
release environment does not install: conda install -c conda-forge umap-learn
(0.6.1 was used here). It is kept out of environment_vipra.yml because it pulls
numba and llvmlite, which pin hard and can break the solve for that environment.

Visually equivalent to the published figure, not identical to it: the UMAP layout
depends on the umap-learn version, and the release cohort carries 80 clusters that
the published run dropped for want of stored member sequences. Neither affects the
8,487-cluster evaluation set used everywhere else.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from textwrap import fill

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from figure_style import CATEGORY_COLORS, LEGEND_SIZE, apply_thesis_figure_style, display_category

apply_thesis_figure_style()
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap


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


def project_dataset(X: np.ndarray, metadata: pd.DataFrame) -> np.ndarray:
    annotated_mask = metadata["annotated"].to_numpy(dtype=bool)
    scaler = StandardScaler()
    X_annotated_scaled = scaler.fit_transform(X[annotated_mask])
    # Match the original thesis visualization: UMAP is built from PC1 and PC2.
    # Using all PCs needed for 90% variance produces many remote UMAP islands and
    # visually compresses the main landscape, making this descriptive view much
    # harder to read.
    pca = PCA(n_components=2, svd_solver="full", random_state=42)
    X_annotated_pca = pca.fit_transform(X_annotated_scaled).astype(np.float32, copy=False)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        transform_seed=42,
    )
    annotated_z = reducer.fit_transform(X_annotated_pca)
    unannotated_mask = ~annotated_mask
    unannotated_pca = pca.transform(scaler.transform(X[unannotated_mask])).astype(
        np.float32, copy=False
    )
    unannotated_z = reducer.transform(unannotated_pca)

    z = np.empty((len(metadata), 2), dtype=np.float32)
    z[annotated_mask] = annotated_z
    z[unannotated_mask] = unannotated_z
    return z


def clean_axis(ax: plt.Axes) -> None:
    ax.set_xlabel("UMAP 1", fontsize=9.2)
    ax.set_ylabel("UMAP 2", fontsize=9.2)
    ax.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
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


def plot_focus(
    ax: plt.Axes,
    z: np.ndarray,
    metadata: pd.DataFrame,
    label: str,
    color: str,
    letter: str,
) -> None:
    annotated = metadata["annotated"].to_numpy(dtype=bool)
    focus = metadata["go_terms"].apply(lambda terms: label in terms).to_numpy(dtype=bool)
    background = annotated & ~focus
    ax.scatter(z[~annotated, 0], z[~annotated, 1], s=3.0, c=UNKNOWN_COLOR,
               alpha=0.20, linewidths=0)
    ax.scatter(z[background, 0], z[background, 1], s=3.0, c=ANNOTATED_COLOR,
               alpha=0.11, linewidths=0)
    ax.scatter(z[focus, 0], z[focus, 1], s=6.5, c=color,
               alpha=0.82, linewidths=0)
    clean_axis(ax)
    add_panel_label(ax, letter)


def main() -> None:
    metadata_table = pd.read_csv(GO_META_PATH, sep="\t")
    term_to_category = dict(zip(metadata_table["go_term"], metadata_table["category"]))
    missing = [label for label in FOCUS_LABELS if label not in term_to_category]
    if missing:
        raise ValueError(f"Missing curated category mapping for: {missing}")
    focus_categories = [term_to_category[label] for label in FOCUS_LABELS]
    unknown_categories = [category for category in focus_categories if category not in CATEGORY_COLORS]
    if unknown_categories:
        raise ValueError(f"Mapped categories absent from shared palette: {unknown_categories}")

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    print(f"Embeddings: {EMBEDDINGS}", flush=True)
    print("Loading and projecting the 50% identity cohort", flush=True)
    X, metadata50 = load_dataset()
    z50 = project_dataset(X, metadata50)
    pd.DataFrame({
        "cluster_id": metadata50["cluster_id"],
        "annotation_status": np.where(metadata50["annotated"], "annotated", "unknown"),
        "UMAP1": z50[:, 0],
        "UMAP2": z50[:, 1],
    }).to_csv(OUT_TABLES / "figure2_embedding_coordinates.tsv.gz", sep="\t", index=False)

    # A compact source canvas keeps legend text readable when LaTeX scales the
    # three-panel figure to the thesis text width.
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 5.5), sharex=True, sharey=True)
    fig._thesis_axis_label_size = 12.0
    padding = 0.02
    x_span, y_span = np.ptp(z50[:, 0]), np.ptp(z50[:, 1])
    limits = (
        (z50[:, 0].min() - padding * x_span, z50[:, 0].max() + padding * x_span),
        (z50[:, 1].min() - padding * y_span, z50[:, 1].max() + padding * y_span),
    )
    for i, (ax, label, category) in enumerate(zip(axes, FOCUS_LABELS, focus_categories)):
        plot_focus(ax, z50, metadata50, label, CATEGORY_COLORS[category], chr(ord("A") + i))
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])

    legend_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=ANNOTATED_COLOR,
               markeredgewidth=0, label="Annotated clusters"),
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=UNKNOWN_COLOR,
               markeredgewidth=0, label="Unknown clusters (projected)"),
    ]
    for letter, label, category in zip("ABC", FOCUS_LABELS, focus_categories):
        legend_handles.append(Line2D(
            [], [], marker="o", linestyle="none", markersize=6,
            markerfacecolor=CATEGORY_COLORS[category], markeredgewidth=0,
            label=f"{letter}: {fill(label, width=72)} ({display_category(category)})",
        ))
    fig.legend(legend_handles, [h.get_label() for h in legend_handles], loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=1, frameon=False, fontsize=LEGEND_SIZE,
               handletextpad=0.55, labelspacing=0.65)
    fig.subplots_adjust(left=0.035, right=0.995, bottom=0.52, top=0.98, wspace=0.08)
    fig.savefig(OUT_FIGS / "figure2_embedding_landscape.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
