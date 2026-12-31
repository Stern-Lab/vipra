#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import apply_category_display_labels, apply_thesis_figure_style

apply_thesis_figure_style()
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


RELEASE_ROOT = Path(__file__).resolve().parent.parents[2]
BOOTSTRAP_DIR = RELEASE_ROOT / "data_release/homology_benchmark"
ANALYSIS_DIR = RELEASE_ROOT / "data_release/figure_source_data/embedding_pct_change"
OUT_DIR = RELEASE_ROOT / "outputs/figures"
EMBEDDING_STATS = ANALYSIS_DIR / "reference_stats.tsv"
FOLD_SUPPORT = ANALYSIS_DIR / "per_label_fold_support_id0.5.tsv"

# Empty-fold convention, set by the figure script before summarize_delta() is called.
#   "after"  per-term AP rescaled to the mean over folds with at least one positive; published
#   "before" empty folds left scored as AP = 0; reproduces reference_stats.tsv
MODE = "after"


CATEGORY_ORDER = [
    "1. Virion structure",
    "2. Entry & trafficking",
    "3. Assembly & release",
    "4. Genome replication & viral enzymes",
    "5. Transcription & gene regulation",
    "6. Membrane association & subcellular localization",
    "7. Host subversion & immune antagonism",
    "8. Molecular binding",
]

MODEL_ORDER = [
    "mlp",
    "mlp_joint",
    "lightgbm",
    "logreg",
]

SUMMARY_ORDER = CATEGORY_ORDER


# ============================================================
# Consistent colors throughout the entire figure
# ============================================================

HOMOLOGY_COLOR = sns.color_palette("muted").as_hex()[0]
BEST_LEARNED_COLOR = sns.color_palette("muted").as_hex()[1]

EMBED_ORDER = [
    "esmfold",
    "openfold",
]

EMBED_LABELS = {
    "esm2": "ESM2",
    "prott5": "ProtT5",
    "esmfold": "ESMFold",
    "openfold": "OpenFold",
}

EMBED_COLORS = {
    "esm2": sns.color_palette("muted").as_hex()[3],
    "prott5": sns.color_palette("muted").as_hex()[9],
    "esmfold": sns.color_palette("muted").as_hex()[2],
    "openfold": sns.color_palette("muted").as_hex()[4],
}

OVERALL_COLORS = {
    "BLASTP top-5": HOMOLOGY_COLOR,
    "HHsearch top-5": HOMOLOGY_COLOR,
    "ESM2": EMBED_COLORS["esm2"],
    "ProtT5": EMBED_COLORS["prott5"],
    "ESMFold": EMBED_COLORS["esmfold"],
    "OpenFold": EMBED_COLORS["openfold"],
}


def correct_ap_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Rescale ap_mean from a 5-fold mean to a mean over the k folds with a positive.

    The grid averaged every term's AP over all 5 folds, scoring a fold with no
    positive example as AP = 0. The paper skips those folds, so each term's value
    is multiplied by 5 / k, with k read from the shipped per-term fold support.
    """
    support = pd.read_csv(FOLD_SUPPORT, sep="\t", index_col=0)
    assert support.shape == (89, 5), f"expected an 89 x 5 support table, got {support.shape}"
    k = (support > 0).sum(axis=1)
    out = df.copy()
    kk = k.reindex(out["label"].astype(str)).to_numpy()
    assert not pd.isna(kk).any(), "labels without fold support"
    if "n_folds" in out:
        assert (out["n_folds"] == 5).all()
    out["ap_mean"] = out["ap_mean"] * 5 / kk
    return out


def read_tsv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.name == "per_label_by_run.tsv":
        # The release ships the id0.5 slice of this table, gzipped.
        path = ANALYSIS_DIR / "per_label_by_run_id0.5.tsv.gz"
        df = pd.read_csv(path, sep="\t")
        if MODE == "after":
            df = correct_ap_mean(df)
        return apply_category_display_labels(df)
    sep = "\t" if path.suffixes and path.suffixes[0] == ".tsv" else ","
    return apply_category_display_labels(pd.read_csv(path, sep=sep))


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="x",
        alpha=0.16,
        linewidth=0.8,
    )
    ax.set_axisbelow(True)


def panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    *,
    x: float = 0.0,
    y: float = 1.07,
) -> None:
    """
    Draw the panel letter and title above the plotting area.

    Using clip_on=False ensures the title is not clipped by the axes.
    """
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=22,
        clip_on=False,
        fontweight="bold"
    )



def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    run = read_tsv(
        BOOTSTRAP_DIR / "bootstrap_summary.csv"
    )

    # Keep the learned method fixed to the benchmark-selected ViPRA
    # configuration.  The previous table selected a different learned
    # representation within each category, using the same evaluation folds
    # displayed in the figure.  The homology comparator remains the stronger
    # observed baseline in each category and is described as such in the
    # manuscript.
    deltas = read_tsv(BOOTSTRAP_DIR / "paired_method_deltas.csv")
    category_rows = []
    for category_name in CATEGORY_ORDER:
        category_run = run.loc[run["category"].eq(category_name)].set_index("method")
        homology_method = category_run.loc[["BLASTP", "HHsearch"], "macro_ap"].idxmax()
        learned = category_run.loc["OpenFold"]
        homology = category_run.loc[homology_method]
        delta = deltas.loc[
            deltas["category"].eq(category_name)
            & deltas["learned_method"].eq("OpenFold")
            & deltas["homology_method"].eq(homology_method)
        ]
        if len(delta) != 1:
            raise ValueError(
                f"Expected one OpenFold/{homology_method} delta for {category_name}, "
                f"found {len(delta)}"
            )
        delta = delta.iloc[0]
        category_rows.append(
            {
                "category": category_name,
                "learned_method": "OpenFold",
                "learned_ap": learned["macro_ap"],
                "learned_ci_low": learned["ci_low"],
                "learned_ci_high": learned["ci_high"],
                "homology_method": homology_method,
                "homology_ap": homology["macro_ap"],
                "homology_ci_low": homology["ci_low"],
                "homology_ci_high": homology["ci_high"],
                "delta_ap": delta["delta_ap"],
                "delta_ci_low": delta["delta_ci_low"],
                "delta_ci_high": delta["delta_ci_high"],
            }
        )
    category = pd.DataFrame(category_rows)

    return run, category


def summarize_overall(
    run: pd.DataFrame,
) -> pd.DataFrame:
    labels = {"BLASTP": "BLASTP top-5", "HHsearch": "HHsearch top-5"}
    overall = run.loc[run["category"].eq("Overall")].copy()
    overall["label"] = overall["method"].map(labels).fillna(overall["method"])
    return overall.rename(columns={"macro_ap": "value"})[
        ["label", "value", "ci_low", "ci_high"]
    ]


def summarize_category_dumbbell(
    category_table: pd.DataFrame,
) -> pd.DataFrame:
    return (
        category_table.rename(
            columns={
                "learned_ap": "learned",
                "homology_ap": "homology",
                "delta_ap": "delta",
            }
        )
        .assign(learned_embedding=lambda frame: frame["learned_method"].str.lower())
        .sort_values("delta", ascending=False)
        .reset_index(drop=True)
    )


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjust p-values while preserving their original order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def significance_label(q_value: float) -> str:
    if q_value < 0.001:
        return "***"
    if q_value < 0.01:
        return "**"
    if q_value < 0.05:
        return "*"
    return "ns"


def summarize_delta() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = read_tsv(
        ANALYSIS_DIR / "per_label_by_run.tsv"
    )

    df = df.loc[
        df["dataset"].eq("id0.5")
        & df["label_allowlist_tag"].eq(
            "go_terms_above_0.5_percent_in_both"
        )
    ].copy()

    df = df.loc[
        df["embedding"].isin(
            [
                "esm2",
                *EMBED_ORDER,
            ]
        )
    ].copy()

    rows = []

    group_columns = [
        "model",
        "config",
        "seed",
        "category",
        "embedding",
    ]

    for group_key, group in df.groupby(
        group_columns,
        observed=True,
    ):
        (
            model,
            config,
            seed,
            category,
            embedding,
        ) = group_key

        support_weighted_ap = np.average(
            group["ap_mean"],
            weights=group["total_support"],
        )

        rows.append(
            {
                "model": model,
                "config": config,
                "seed": seed,
                "category": category,
                "embedding": embedding,
                "support_weighted_ap": float(
                    support_weighted_ap
                ),
            }
        )

    paired = pd.DataFrame(rows)

    delta_rows = []

    pair_columns = [
        "model",
        "config",
        "seed",
        "category",
    ]

    for group_key, group in paired.groupby(
        pair_columns,
        observed=True,
    ):
        (
            model,
            config,
            seed,
            category,
        ) = group_key

        base = group.loc[
            group["embedding"].eq("esm2"),
            "support_weighted_ap",
        ]

        if len(base) != 1:
            continue

        base_value = float(
            base.iloc[0]
        )

        for embedding in EMBED_ORDER:
            comparison = group.loc[
                group["embedding"].eq(embedding),
                "support_weighted_ap",
            ]

            if len(comparison) != 1:
                continue

            if base_value == 0:
                pct_change = float("nan")
            else:
                pct_change = (
                    float(comparison.iloc[0])
                    / base_value
                    - 1.0
                ) * 100.0

            delta_rows.append(
                {
                    "model": model,
                    "config": config,
                    "seed": seed,
                    "category": category,
                    "embedding": embedding,
                    "pct_change": pct_change,
                }
            )

    delta = pd.DataFrame(
        delta_rows
    )

    summary_rows = []

    for category in SUMMARY_ORDER:
        for embedding in EMBED_ORDER:
            values = delta.loc[
                delta["category"].eq(category)
                & delta["embedding"].eq(embedding),
                "pct_change",
            ].dropna()

            if values.empty:
                continue

            if len(values) > 1:
                ci95 = (
                    float(
                        values.std(ddof=1)
                    )
                    / np.sqrt(len(values))
                    * 1.96
                )
            else:
                ci95 = 0.0

            summary_rows.append(
                {
                    "category": category,
                    "embedding": embedding,
                    "mean_pct_change": float(
                        values.mean()
                    ),
                    "ci95_pct_change": ci95,
                    "significant": False,
                }
            )

    summary = pd.DataFrame(summary_rows)

    # Treat random seeds as the independent experimental units. Model/config
    # variants are first matched across embeddings and averaged within seed,
    # avoiding pseudoreplication from the hyperparameter grid.
    wide = paired.pivot(
        index=["model", "config", "seed", "category"],
        columns="embedding",
        values="support_weighted_ap",
    ).dropna(subset=["esm2", "esmfold", "openfold"])
    seed_level = (
        wide.groupby(["seed", "category"], observed=True)[["esm2", "esmfold", "openfold"]]
        .mean()
        .reset_index()
    )
    seed_level["esmfold_vs_esm2"] = (
        seed_level["esmfold"] / seed_level["esm2"] - 1.0
    ) * 100.0
    seed_level["openfold_vs_esm2"] = (
        seed_level["openfold"] / seed_level["esm2"] - 1.0
    ) * 100.0
    seed_level["openfold_vs_esmfold"] = (
        seed_level["openfold_vs_esm2"] - seed_level["esmfold_vs_esm2"]
    )

    test_rows = []
    comparisons = [
        ("esmfold_vs_esm2", "ESMFold", "ESM2"),
        ("openfold_vs_esm2", "OpenFold", "ESM2"),
        ("openfold_vs_esmfold", "OpenFold", "ESMFold"),
    ]
    for category in SUMMARY_ORDER:
        category_seed = seed_level.loc[seed_level["category"].eq(category)]
        for comparison, method_a, method_b in comparisons:
            values = category_seed[comparison].dropna().to_numpy(dtype=float)
            test = stats.wilcoxon(
                values,
                alternative="two-sided",
                zero_method="wilcox",
                method="exact",
            )
            test_rows.append(
                {
                    "category": category,
                    "comparison": comparison,
                    "method_a": method_a,
                    "method_b": method_b,
                    "n_paired_seeds": len(values),
                    "mean_delta_percentage_points": float(np.mean(values)),
                    "median_delta_percentage_points": float(np.median(values)),
                    "p_two_sided_exact_wilcoxon": float(test.pvalue),
                }
            )

    tests = pd.DataFrame(test_rows)
    tests["q_holm_all_24"] = holm_adjust(
        tests["p_two_sided_exact_wilcoxon"].to_numpy(dtype=float)
    )
    tests["q_holm_within_comparison"] = np.nan
    for comparison in tests["comparison"].unique():
        mask = tests["comparison"].eq(comparison)
        tests.loc[mask, "q_holm_within_comparison"] = holm_adjust(
            tests.loc[mask, "p_two_sided_exact_wilcoxon"].to_numpy(dtype=float)
        )
    tests["significance"] = tests["q_holm_within_comparison"].map(significance_label)
    return summary, tests


def plot_overall(
    ax: plt.Axes,
    overall: pd.DataFrame,
) -> None:
    order = (
        overall
        .sort_values(
            "value",
            ascending=True,
        )
        .reset_index(drop=True)
    )

    ypos = np.arange(
        len(order)
    )

    colors = [
        OVERALL_COLORS[label]
        for label in order["label"]
    ]

    ax.barh(
        ypos,
        order["value"],
        xerr=np.vstack(
            [
                order["value"] - order["ci_low"],
                order["ci_high"] - order["value"],
            ]
        ),
        color=colors,
        edgecolor="none",
        capsize=4,
        height=0.66,
    )

    ax.set_yticks(
        ypos,
        [
            {
                "BLASTP top-5": "BLASTP",
                "HHsearch top-5": "HHsearch",
            }.get(label, label)
            for label in order["label"]
        ],
    )

    ax.set_xlabel(
        "Macro average precision"
    )

    ax.invert_yaxis()

    clean_axes(ax)

    maximum = float(
        np.nanmax(order["value"].to_numpy())
    )

    ax.set_xlim(
        0,
        min(
            1.0,
            maximum + 0.12,
        ),
    )

    for yy, row in zip(
        ypos,
        order.itertuples(index=False),
    ):
        ax.text(
            row.value + 0.008,
            yy,
            f"{row.value:.3f}",
            va="center",
            ha="left",
            fontsize=18,
            color="#1F2937",
        )


def plot_dumbbell(
    ax: plt.Axes,
    category: pd.DataFrame,
) -> None:
    y = np.arange(
        len(category)
    )

    learned_colors = [
        BEST_LEARNED_COLOR
        for _ in category["learned_embedding"]
    ]

    ax.hlines(
        y,
        category["homology"],
        category["learned"],
        color="#94A3B8",
        linewidth=1.8,
        zorder=1,
    )

    ax.scatter(
        category["homology"],
        y,
        s=180,
        color=HOMOLOGY_COLOR,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )

    ax.scatter(
        category["learned"],
        y,
        s=180,
        color=learned_colors,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )

    ax.errorbar(
        category["homology"],
        y,
        xerr=np.vstack(
            [
                category["homology"] - category["homology_ci_low"],
                category["homology_ci_high"] - category["homology"],
            ]
        ),
        fmt="none",
        ecolor=HOMOLOGY_COLOR,
        elinewidth=1.2,
        capsize=3,
        zorder=2,
    )

    ax.errorbar(
        category["learned"],
        y,
        xerr=np.vstack(
            [
                category["learned"] - category["learned_ci_low"],
                category["learned_ci_high"] - category["learned"],
            ]
        ),
        fmt="none",
        ecolor=BEST_LEARNED_COLOR,
        elinewidth=1.2,
        capsize=3,
        zorder=2,
    )

    ax.set_yticks(
        y,
        [
            fill(
                category_name,
                width=32,
            )
            for category_name
            in category["category"]
        ],
    )

    ax.tick_params(
        axis="y",
        labelsize=10,
    )

    ax.set_xlabel(
        "Macro average precision"
    )

    ax.invert_yaxis()

    clean_axes(ax)

    rightmost = np.maximum(
        category["learned"].to_numpy(),
        category["homology"].to_numpy(),
    )

    maximum = float(np.nanmax(rightmost))

    ax.set_xlim(
        0,
        min(
            1.0,
            maximum + 0.10,
        ),
    )

    # Build the legend explicitly so the same embedding colors
    # are used in every panel.
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=HOMOLOGY_COLOR,
            markeredgecolor="white",
            markersize=13,
            label="Best homology baseline",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=BEST_LEARNED_COLOR,
            markeredgecolor="white",
            markersize=13,
            label="Selected ViPRA (OpenFold)",
        ),
    ]

    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        fontsize=9.5,
        handletextpad=0.5,
        columnspacing=1.5,
        borderaxespad=0.0,
    )


def plot_delta(
    ax: plt.Axes,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
) -> None:
    category_order = (
        summary.groupby("category", observed=True)["mean_pct_change"]
        .max()
        .sort_values(ascending=True)
        .index
        .tolist()
    )
    order = category_order

    ypos = np.arange(
        len(order)
    )

    upper_bounds = (
        summary["mean_pct_change"]
        + summary["ci95_pct_change"]
    )

    maximum = float(
        np.nanmax(
            upper_bounds
        )
    )

    bar_height = 0.28

    offsets = {
        "esmfold": -bar_height / 2,
        "openfold": bar_height / 2,
    }

    plotted = {}
    for embedding in EMBED_ORDER:
        sub = (
            summary.loc[
                summary["embedding"].eq(embedding)
            ]
            .set_index("category")
            .reindex(order)
        )

        values = sub[
            "mean_pct_change"
        ].to_numpy(dtype=float)

        errors = sub[
            "ci95_pct_change"
        ].to_numpy(dtype=float)
        plotted[embedding] = (values, errors)

        ax.barh(
            ypos + offsets[embedding],
            values,
            xerr=errors,
            color=EMBED_COLORS[embedding],
            edgecolor="none",
            capsize=4,
            height=bar_height * 0.92,
            label=EMBED_LABELS[embedding],
        )

    direct_tests = (
        tests.loc[tests["comparison"].eq("openfold_vs_esmfold")]
        .set_index("category")
        .reindex(order)
    )
    pad = max(0.06, maximum * 0.018)
    bracket_right = []
    esmfold_values, esmfold_errors = plotted["esmfold"]
    openfold_values, openfold_errors = plotted["openfold"]
    for index, (yy, marker) in enumerate(zip(ypos, direct_tests["significance"])):
        esmfold_end = esmfold_values[index] + esmfold_errors[index]
        openfold_end = openfold_values[index] + openfold_errors[index]
        bracket_x = max(esmfold_end, openfold_end) + pad
        bracket_right.append(bracket_x)
        ax.plot(
            [esmfold_end, bracket_x, bracket_x, openfold_end],
            [
                yy + offsets["esmfold"],
                yy + offsets["esmfold"],
                yy + offsets["openfold"],
                yy + offsets["openfold"],
            ],
            color="#374151",
            linewidth=1.15,
            clip_on=False,
        )
        ax.text(
            bracket_x + pad * 0.45,
            yy,
            marker,
            ha="left",
            va="center",
            fontsize=13,
            fontweight="bold" if marker != "ns" else "normal",
            color="#111827",
        )

    ax.axvline(
        0,
        color="#3F3F3F",
        linewidth=1.1,
    )

    ax.set_xlim(
        0,
        max(1.8, max(bracket_right) + pad * 2.8),
    )

    ax.set_xlabel(
        "Percent change in support-weighted\n"
        "mean GO-term AP vs ESM2"
    )

    ax.set_yticks(
        ypos,
        [
            fill(
                category_name,
                width=20,
            )
            for category_name
            in order
        ]
    )

    ax.tick_params(
        axis="y",
        labelsize=10,
    )

    ax.invert_yaxis()

    clean_axes(ax)

    ax.grid(
        axis="y",
        alpha=0.0,
    )

    ax.set_ylabel("")

    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=9.5,
        handlelength=1.5,
        handletextpad=0.5,
    )

def build_figure() -> None:
    sns.set_theme(
        style="whitegrid",
        context="talk",
        font="DejaVu Sans",
    )

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    run, category_table = load_tables()

    overall = summarize_overall(
        run
    )

    category = summarize_category_dumbbell(
        category_table
    )

    delta, embedding_tests = summarize_delta()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    embedding_tests.to_csv(EMBEDDING_STATS, sep="\t", index=False)

    # Main benchmark figure: overall 89-term macro AP first, followed by the
    # fixed selected ViPRA configuration versus the stronger observed homology
    # baseline in each category.
    fig = plt.figure(figsize=(15.4, 10.4))
    fig._thesis_axis_label_size = 24
    fig._thesis_xtick_label_size = 20
    fig._thesis_ytick_label_size = 16
    fig._thesis_legend_size = 20

    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[
            0.78,
            1.22,
        ],
        left=0.08,
        right=0.97,
        bottom=0.15,
        top=0.88,
        wspace=0.98,
    )

    ax_overall = fig.add_subplot(gs[0, 0])
    panel_title(ax_overall, "A", "Overall performance", y=1.04)
    plot_overall(ax_overall, overall)

    ax_dumbbell = fig.add_subplot(gs[0, 1])
    panel_title(
        ax_dumbbell,
        "B",
        "Learned representation vs homology",
        x=-0.58,
        y=1.04,
    )
    plot_dumbbell(ax_dumbbell, category)

    fig.savefig(
        OUT_DIR / "figure3_benchmark.png",
        dpi=400,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT_DIR / "figure3_benchmark.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    # Former panel C is generated independently, without altering its values
    # or its data-driven category ordering.
    fig, ax_delta = plt.subplots(figsize=(8.6, 6.8))
    fig._thesis_axis_label_size = 17
    fig._thesis_ytick_label_size = 14
    plot_delta(ax_delta, delta, embedding_tests)
    fig.savefig(OUT_DIR / "figure_s_embedding_pct_change.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure_s_embedding_pct_change.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    build_figure()


if __name__ == "__main__":
    main()
