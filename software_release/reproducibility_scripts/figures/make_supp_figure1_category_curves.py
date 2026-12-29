#!/usr/bin/env python3
"""Supplementary Figure S1: per-class performance under close-relative-excluded folds.

  a  pooled precision-recall curves by class, best overall configuration
  b  ViPRA per-term AP by class

Usage: make_supp_figure1_category_curves.py [after|before]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
SRC = RELEASE_ROOT / "data_release/figure_source_data"
CURVES = SRC / "category_curves/similarity"
OUT_FIGS = RELEASE_ROOT / "outputs/figures"

sys.path.insert(0, str(HERE))
from figure_style import (  # noqa: E402
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    LEGEND_SIZE,
    apply_category_display_labels,
    apply_thesis_figure_style,
    display_category,
)

apply_thesis_figure_style()   # import-time side effect in Bar's module; explicit here

MODE = sys.argv[1] if len(sys.argv) > 1 else "after"
assert MODE in ("after", "before"), MODE
OUT = OUT_FIGS / (f"supp_figure1_category_curves{'' if MODE == 'after' else '_before'}.png")


# --- from benchmark_curves_clean.py (Bar Jacobi), unchanged ---
TARGET_DATASET = "id0.5"


CATEGORY_LEGEND_LABELS = {
    "1. Virion structure": "1. Virion structure",
    "2. Entry & trafficking": "2. Entry &\ntrafficking",
    "3. Assembly & release": "3. Assembly &\nrelease",
    "4. Genome replication & viral enzymes": "4. Genome replication &\nviral enzymes",
    "5. Transcription & gene regulation": "5. Transcription &\ngene regulation",
    "6. Membrane association & subcellular localization": "6. Membrane association &\nsubcellular localization",
    "7. Host subversion & immune antagonism": "7. Host subversion &\nimmune antagonism",
    "8. Molecular binding": "8. Molecular\nbinding",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return apply_category_display_labels(pd.read_csv(path, sep="\t"))


def clean_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("#BFC5CC")
    ax.grid(axis="both", alpha=0.14, linewidth=0.8)
    ax.set_axisbelow(True)


def load_curve_views(analysis_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    pr = read_tsv(analysis_dir / "category_pr_curves.tsv")
    roc = read_tsv(analysis_dir / "category_roc_curves.tsv")
    category_summary = read_tsv(analysis_dir / "category_summary.tsv")
    category_best = (
        category_summary.loc[category_summary["dataset"].eq(TARGET_DATASET)]
        .sort_values("macro_ap_mean", ascending=False)
        .drop_duplicates("category", keep="first")
        .copy()
    )

    key_cols = ["dataset", "embedding", "model", "config", "category"]
    if "label_allowlist_tag" in pr.columns and "label_allowlist_tag" in category_best.columns:
        key_cols.append("label_allowlist_tag")

    def category_selected(curves: pd.DataFrame) -> pd.DataFrame:
        all_configs = curves.loc[
            curves["dataset"].eq(TARGET_DATASET) & curves["scope"].eq("all_runs_mean")
        ].copy()
        return all_configs.merge(category_best[key_cols].drop_duplicates(), on=key_cols, how="inner")

    def overall_selected(curves: pd.DataFrame) -> pd.DataFrame:
        return curves.loc[
            curves["dataset"].eq(TARGET_DATASET) & curves["scope"].eq("best_model_mean")
        ].copy()

    return {
        "category_best": {"pr": category_selected(pr), "roc": category_selected(roc)},
        "overall_best": {"pr": overall_selected(pr), "roc": overall_selected(roc)},
    }


def panel_label(ax, letter: str, title: str = "") -> None:
    ax.text(
        -0.015,
        1.025,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="bold",
    )


def _panel_metric_rows(df: pd.DataFrame, value_col: str, std_col: str | None) -> list[tuple[str, float, float]]:
    rows: list[tuple[str, float, float]] = []
    for category in CATEGORY_ORDER:
        sub = df.loc[df["category"].eq(category)]
        if sub.empty:
            continue
        value = float(sub.iloc[0][value_col])
        std = float(sub.iloc[0][std_col]) if std_col and std_col in sub.columns else float("nan")
        rows.append((category, value, std))
    return rows


def plot_curves(
    fig,
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    y_std_col: str | None,
    show_ylabel: bool,
    show_xlabel: bool,
    split_label: str,
    metric_label: str,
    legend_outside: bool = False,
    legend_ax=None,
    legend_category_order: list[str] | None = None,
) -> None:
    df = df.copy()
    df["category"] = pd.Categorical(df["category"], CATEGORY_ORDER, ordered=True)
    for category in CATEGORY_ORDER:
        sub = df.loc[df["category"].eq(category)].sort_values(x_col)
        if sub.empty:
            continue
        color = CATEGORY_COLORS[category]
        ax.plot(sub[x_col], sub[y_col], color=color, lw=2.1, label=category)
        if y_std_col and y_std_col in sub.columns:
            std = pd.to_numeric(sub[y_std_col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(std).any():
                x = sub[x_col].to_numpy(dtype=float)
                y = sub[y_col].to_numpy(dtype=float)
                ax.fill_between(x, y - std, y + std, color=color, alpha=0.12, linewidth=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    clean_axes(ax)
    if show_xlabel:
        ax.set_xlabel(metric_label)
    if show_ylabel:
        ax.set_ylabel("Precision" if y_col == "precision" else "True positive rate")
    else:
        ax.set_ylabel("")
    if x_col == "fpr":
        ax.plot([0, 1], [0, 1], color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.85)

    metric_col = "average_precision_mean" if y_col == "precision" else "auroc_mean"
    metric_std_col = "average_precision_std" if y_col == "precision" else "auroc_std"
    metric_title = "AP" if y_col == "precision" else "AUROC"
    metric_rows = _panel_metric_rows(df, metric_col, metric_std_col)
    metric_handles = [
        plt.Line2D([0], [0], color=CATEGORY_COLORS[category], lw=2.4)
        for category, _, _ in metric_rows
    ]
    metric_labels = []
    for category, value, std in metric_rows:
        category_label = CATEGORY_LEGEND_LABELS[category].replace("\n", " ")
        if np.isfinite(std):
            value_label = f"{value:.3f} \u00b1 {std:.3f}"
        else:
            value_label = f"{value:.3f}"
        metric_labels.append(
            f"{category_label} (AP {value_label})" if legend_outside else value_label
        )
    legend_in_grid = legend_ax is not None
    if legend_in_grid:
        if legend_category_order is None:
            metric_rows = sorted(metric_rows, key=lambda row: row[1], reverse=True)
        else:
            rank = {category: i for i, category in enumerate(legend_category_order)}
            metric_rows = sorted(metric_rows, key=lambda row: rank.get(row[0], len(rank)))
        legend_ax.set_axis_off()
        legend_ax.text(
            0.50, 0.96, "Pooled protein--term AP\n(mean \u00b1 SD)",
            transform=legend_ax.transAxes, ha="center", va="top",
            fontsize=16.0, fontweight="bold", linespacing=1.10, color="#20242A",
        )
        for row, (category, value, std) in enumerate(metric_rows):
            y = 0.78 - row * 0.105
            category_label = CATEGORY_LEGEND_LABELS[category]
            legend_ax.plot(
                [0.010, 0.060], [y, y], transform=legend_ax.transAxes,
                color=CATEGORY_COLORS[category], lw=4.0, solid_capstyle="round",
                clip_on=False,
            )
            legend_ax.text(
                0.08, y, category_label, transform=legend_ax.transAxes,
                ha="left", va="center", fontsize=13.0, linespacing=1.00,
                color="#262B31",
            )
            legend_ax.text(
                0.98, y, f"{value:.3f} \u00b1 {std:.3f}", transform=legend_ax.transAxes,
                ha="right", va="center", fontsize=13.0, color="#262B31",
            )
        return

    legend_owner = fig if legend_outside else ax
    metric_legend = legend_owner.legend(
        metric_handles,
        metric_labels,
        title=(
            "Precision\u2013recall summary by biological category\n"
            "Average precision: mean \u00b1 SD across seed\u2013fold evaluations"
            if legend_outside else metric_title
        ),
        loc="center" if legend_in_grid else ("upper center" if legend_outside else ("lower right" if y_col == "tpr" else "lower left")),
        bbox_to_anchor=(0.5, 0.5) if legend_in_grid else ((0.5, 0.995) if legend_outside else ((0.988, 0.02) if y_col == "tpr" else (0.012, 0.02))),
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=17.0 if legend_in_grid else 13.5,
        title_fontsize=18.5 if legend_in_grid else 14.5,
        ncol=1 if legend_in_grid else 2,
        columnspacing=1.2,
        handlelength=1.8 if legend_in_grid else 1.3,
        handletextpad=0.75 if legend_in_grid else 0.45,
        labelspacing=0.72 if legend_in_grid else 0.25,
        borderpad=0.75 if legend_in_grid else 0.32,
    )
    if not legend_outside and not legend_in_grid:
        ax.add_artist(metric_legend)


def plot_per_label_boxplots(ax, per_label: pd.DataFrame, category_order: list[str]) -> None:
    per_label = per_label.copy()
    per_label["category"] = pd.Categorical(per_label["category"], category_order, ordered=True)
    sns.boxplot(
        data=per_label,
        x="macro_ap",
        y="category",
        hue="category",
        order=category_order,
        hue_order=category_order,
        palette=CATEGORY_COLORS,
        width=0.64,
        fliersize=0,
        linewidth=1.0,
        saturation=0.78,
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Per-GO-term average precision")
    ax.set_ylabel("")
    ax.set_yticklabels([])
    ax.tick_params(axis="y", left=False)
    clean_axes(ax)
    ax.grid(axis="x", alpha=0.16, linewidth=0.8)
    ax.grid(axis="y", visible=False)
# --- end ------------------------------------------------------


def per_label_table(mode):
    """ViPRA per-term AP by class, from the released per-term table."""
    pt = pd.read_csv(SRC / "per_term_ap.tsv", sep="\t")
    pt = pt[(pt.scenario == "similarity") & (pt.method == "OpenFold") & (pt.convention == mode)]
    out = pt[["category", "go_term", "ap", "support"]].rename(
        columns={"go_term": "label", "ap": "macro_ap"}).copy()
    assert len(out) == 89, len(out)
    out = out.loc[out["category"].isin(CATEGORY_ORDER)].copy()
    assert len(out) == 87, len(out)
    return out


def main():
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Sans")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 15, "axes.labelsize": 17,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    curve_views = load_curve_views(CURVES)
    per_label = per_label_table(MODE)

    sw = per_label.groupby("category", observed=True).apply(
        lambda g: np.average(g["macro_ap"], weights=g["support"]), include_groups=False)
    order = sw.sort_values(ascending=False).index.astype(str).tolist()
    print("support-weighted AP (" + MODE + "):\n" + sw.loc[order].round(4).to_string())

    fig = plt.figure(figsize=(20, 8.6))
    fig._thesis_max_width_in = 20
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.18, 1.32])
    ax_pr, ax_legend, ax_terms = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_pr._thesis_axis_label_size = 24
    ax_terms._thesis_axis_label_size = 24
    fig._thesis_axis_label_size = 21
    fig._thesis_xtick_label_size = 16
    fig._thesis_ytick_label_size = 16
    fig.patch.set_facecolor("white")
    for ax, letter in zip([ax_pr, ax_terms], "AB"):
        panel_label(ax, letter)
    plot_curves(fig, ax_pr, curve_views["overall_best"]["pr"], "recall", "precision", "precision_std",
                show_ylabel=True, show_xlabel=True, split_label="", metric_label="Recall",
                legend_outside=True, legend_ax=ax_legend, legend_category_order=order)
    plot_per_label_boxplots(ax_terms, per_label, order)
    for ax in [ax_pr, ax_terms]:
        ax.xaxis.labelpad = 12
        ax.yaxis.labelpad = 12
    fig.subplots_adjust(left=0.065, right=0.965, top=0.97, bottom=0.18, wspace=0.24)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)
    print(f"wrote {OUT}")

    q = per_label.groupby("category", observed=True)["macro_ap"].describe()[
        ["count", "min", "25%", "50%", "75%", "max"]]
    print(q.loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
