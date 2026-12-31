#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import apply_thesis_figure_style

apply_thesis_figure_style()
import numpy as np
import pandas as pd
import seaborn as sns


RELEASE_ROOT = Path(__file__).resolve().parent.parents[2]
CATEGORY_FILE = (RELEASE_ROOT /
                 "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv")
OUT_DIR = RELEASE_ROOT / "outputs/figures"
BASE_OUT = RELEASE_ROOT / "data_release/figure_source_data/finetuning_runs"

# Empty-fold convention, set by the figure script before main() is called.
#   "after"  per-term AP averaged over folds with at least one positive; published
#   "before" empty folds scored AP = 0; reproduces metrics_summary.json
MODE = "after"
TAG = "empty_fold_fixed"

CONDITION_ORDER = ["sequence", "fusion"]
CONDITION_LABELS = {
    "sequence": "Sequence only",
    "fusion": "OpenFold fusion",
}
LAYER_ORDER = [0, 1, 2]
EXPECTED_SEEDS = list(range(42, 47))
LAYER_LABELS = {
    0: "Frozen",
    1: "Last 1 layer",
    2: "Last 2 layers",
}
LAYER_COLORS = {
    0: "#B9C2CC",
    1: "#4C78A8",
    2: "#54A24B",
}
DELTA_LABELS = {
    1: "Last 1 layer",
    2: "Last 2 layers",
}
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

MODEL_DIRS = {
    "sequence": "matched_mlp",
    "fusion": "matched_mlp_openfold",
}
MODEL_NAMES = {
    "sequence": "esm2_matched_mlp",
    "fusion": "esm2_matched_mlp_openfold",
}
COMPARABILITY_KEYS = [
    "summary",
    "representatives_fasta",
    "label_allowlist_tsv",
    "fold_col",
    "label_col",
    "label_sep",
    "max_length",
    "mlp_hidden_dim",
    "mlp_layers",
    "activation",
    "dropout",
    "use_pos_weight",
    "early_stopping_validation_fraction",
]


def clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#D8DDE3", linewidth=0.7, alpha=0.45)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)


def load_category_map() -> dict[str, str]:
    df = pd.read_csv(CATEGORY_FILE, sep="\t")
    df["category"] = df["category"].replace(
        {
            "Host interaction": "6. Membrane association & subcellular localization",
            "Host cell localization": "6. Membrane association & subcellular localization",
        }
    )
    return dict(zip(df["go_term"], df["category"]))


def infer_condition(model_name: str) -> str:
    if "openfold" in model_name:
        return "fusion"
    return "sequence"


def intended_run_dir(condition: str, unfreeze_layers: int, seed: int) -> Path:
    return BASE_OUT / "id0.5" / "esm2" / MODEL_DIRS[condition] / f"u{unfreeze_layers}" / f"seed{seed}"


def audit_intended_runs() -> pd.DataFrame:
    """Audit the exact 2 x 3 x 5 grid and refuse unmatched analyses."""
    records: list[dict[str, object]] = []
    reference_signature = None

    for condition in CONDITION_ORDER:
        completed: list[int] = []
        failed: list[str] = []
        comparable = True
        baseline_dir = intended_run_dir(condition, 0, EXPECTED_SEEDS[0])
        baseline_config = None
        if (baseline_dir / "config.json").exists():
            baseline_config = json.loads((baseline_dir / "config.json").read_text())

        for layer in LAYER_ORDER:
            completed.clear()
            failed.clear()
            comparable = baseline_config is not None
            for seed in EXPECTED_SEEDS:
                run_dir = intended_run_dir(condition, layer, seed)
                required = [
                    run_dir / "config.json",
                    run_dir / "metrics_summary.json",
                    run_dir / "metrics_per_fold.csv",
                    run_dir / "per_label_metrics_all.csv",
                ]
                missing = [path.name for path in required if not path.exists()]
                if missing:
                    failed.append(f"{seed} (missing {', '.join(missing)})")
                    comparable = False
                    continue
                try:
                    config = json.loads(required[0].read_text())
                    summary = json.loads(required[1].read_text())
                    folds = pd.read_csv(required[2])
                    per_label = pd.read_csv(required[3])
                    fold_ids = tuple(sorted(int(value) for value in folds["fold"].unique()))
                    label_fold = frozenset(
                        zip(
                            per_label["fold"].astype(int),
                            per_label["label"].astype(str),
                            per_label["support"].astype(int),
                        )
                    )
                    fold_sizes = tuple(
                        folds.sort_values("fold")[["fold", "n_train", "n_val", "n_test"]]
                        .astype(int)
                        .itertuples(index=False, name=None)
                    )
                    assert config["seed"] == seed
                    assert config["unfreeze_layers"] == layer
                    assert config["model_name"] == MODEL_NAMES[condition]
                    assert fold_ids == (0, 1, 2, 3, 4)
                    assert len(label_fold) == 5 * 89
                    assert "macro_ap" in summary["mean"]
                    assert {"macro_ap", "micro_ap"}.issubset(folds.columns)
                except Exception as exc:
                    failed.append(f"{seed} (invalid: {exc})")
                    comparable = False
                    continue

                signature = ({key: config.get(key) for key in COMPARABILITY_KEYS}, fold_ids, fold_sizes, label_fold)
                if reference_signature is None:
                    reference_signature = signature
                if signature != reference_signature:
                    failed.append(f"{seed} (fold, label, or evaluation mismatch)")
                    comparable = False
                    continue
                if baseline_config is None or any(
                    config.get(key) != baseline_config.get(key) for key in COMPARABILITY_KEYS
                ):
                    failed.append(f"{seed} (not comparable with frozen baseline)")
                    comparable = False
                    continue
                completed.append(seed)

            records.append(
                {
                    "configuration": f"{CONDITION_LABELS[condition]}; {LAYER_LABELS[layer]}",
                    "condition": condition,
                    "unfreeze_layers": layer,
                    "expected_seeds": ",".join(map(str, EXPECTED_SEEDS)),
                    "completed_seeds": ",".join(map(str, completed)),
                    "missing_or_failed_seeds": "; ".join(failed) if failed else "none",
                    "directly_comparable_with_frozen_baseline": bool(comparable and completed == EXPECTED_SEEDS),
                }
            )

    audit = pd.DataFrame(records)
    if not audit["directly_comparable_with_frozen_baseline"].all():
        problems = audit.loc[~audit["directly_comparable_with_frozen_baseline"]]
        raise RuntimeError("Incomplete or incomparable fine-tuning grid:\n" + problems.to_string(index=False))
    return audit


def iter_completed_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    label_to_category = load_category_map()
    run_rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []

    for condition in CONDITION_ORDER:
        for requested_layer in LAYER_ORDER:
            for requested_seed in EXPECTED_SEEDS:
                run_dir = intended_run_dir(condition, requested_layer, requested_seed)
                summary_path = run_dir / "metrics_summary.json"
                config_path = run_dir / "config.json"
                per_label_path = run_dir / "per_label_metrics_all.csv"
                if not config_path.exists() or not per_label_path.exists():
                    continue

                try:
                    config = json.loads(config_path.read_text())
                    summary = json.loads(summary_path.read_text())
                except Exception:
                    continue

                model_name = str(config.get("model_name", ""))
                if model_name not in {"esm2_matched_mlp", "esm2_matched_mlp_openfold"}:
                    continue

                observed_condition = infer_condition(model_name)
                if observed_condition != condition:
                    continue
                unfreeze_layers = int(config.get("unfreeze_layers", -1))
                seed = int(config.get("seed", -1))
                if unfreeze_layers not in LAYER_ORDER or seed < 0:
                    continue

                mean_metrics = summary.get("mean", {})
                if "macro_ap" not in mean_metrics:
                    continue

                run_rows.append(
                    {
                        "condition": condition,
                        "unfreeze_layers": unfreeze_layers,
                        "seed": seed,
                        "run_dir": str(run_dir),
                        "macro_ap": float(mean_metrics["macro_ap"]),
                        "micro_ap": float(mean_metrics.get("micro_ap", np.nan)),
                        "macro_f1": float(mean_metrics.get("macro_f1", np.nan)),
                        "best_val_macro_ap": float(mean_metrics.get("best_val_macro_ap", np.nan)),
                    }
                )

                per_label = pd.read_csv(per_label_path)
                if "category" in per_label.columns:
                    per_label["category"] = per_label["category"].replace(
                        {
                            "Host interaction": "6. Membrane association & subcellular localization",
                            "Host cell localization": "6. Membrane association & subcellular localization",
                        }
                    )
                if "category" not in per_label.columns:
                    per_label["category"] = per_label["label"].map(label_to_category)
                per_label = per_label.dropna(subset=["category"]).copy()
                per_label["support"] = per_label["support"].astype(float)
                per_label["average_precision"] = per_label["average_precision"].astype(float)

                for category, sub in per_label.groupby("category", observed=True):
                    weights = sub["support"].to_numpy(dtype=float)
                    values = sub["average_precision"].to_numpy(dtype=float)
                    if weights.size == 0 or float(weights.sum()) <= 0:
                        continue
                    category_rows.append(
                        {
                            "condition": condition,
                            "unfreeze_layers": unfreeze_layers,
                            "seed": seed,
                            "category": str(category),
                            "support_weighted_ap": float(np.average(values, weights=weights)),
                            "n_labels": int(len(sub)),
                        }
                    )

    run_df = pd.DataFrame(run_rows)
    category_df = pd.DataFrame(category_rows)

    if run_df.empty:
        raise ValueError(f"No completed runs found under {BASE_OUT}")

    recomputed = run_df["run_dir"].map(term_macro_ap)
    if MODE == "before":
        gap = (recomputed - run_df["macro_ap"]).abs().max()
        print(f"check: recomputed macro AP vs metrics_summary.json, max |diff| = {gap:.2e}")
        assert gap < 1e-9, "'before' must reproduce the stored macro AP"
    run_df = run_df.copy()
    run_df["macro_ap"] = recomputed

    return run_df, category_df


def term_macro_ap(run_dir) -> float:
    """Run-level macro AP: per term, mean over folds, then mean over the 89 terms.

    Panel B is a support-weighted mean over term-fold rows, so empty folds already
    carry zero weight there and it is unaffected by MODE.
    """
    d = pd.read_csv(Path(run_dir) / "per_label_metrics_all.csv")
    assert d.groupby("label").fold.nunique().eq(5).all()
    assert d.label.nunique() == 89, f"{run_dir}: {d.label.nunique()} terms"
    if MODE == "after":
        d = d[d.support > 0]
    return float(d.groupby("label").average_precision.mean().mean())


def summarize_runs(run_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        run_df.groupby(["condition", "unfreeze_layers"], as_index=False)
        .agg(
            mean_macro_ap=("macro_ap", "mean"),
            std_macro_ap=("macro_ap", "std"),
            n_runs=("macro_ap", "size"),
        )
        .sort_values(
            ["condition", "unfreeze_layers"],
            key=lambda s: s.map(
                {
                    "sequence": 0,
                    "fusion": 1,
                    0: 0,
                    1: 1,
                    2: 2,
                }
            ),
        )
        .reset_index(drop=True)
    )
    summary["ci95_macro_ap"] = summary["std_macro_ap"].fillna(0.0) / np.sqrt(summary["n_runs"].clip(lower=1)) * 1.96
    return summary


def summarize_categories(category_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        category_df.groupby(["condition", "unfreeze_layers", "category"], as_index=False)
        .agg(
            mean_support_weighted_ap=("support_weighted_ap", "mean"),
            std_support_weighted_ap=("support_weighted_ap", "std"),
            n_runs=("support_weighted_ap", "size"),
        )
        .sort_values(
            ["condition", "category", "unfreeze_layers"],
            key=lambda s: s.map(
                {
                    "sequence": 0,
                    "fusion": 1,
                    **{category: idx for idx, category in enumerate(CATEGORY_ORDER)},
                    0: 0,
                    1: 1,
                    2: 2,
                }
            ),
        )
        .reset_index(drop=True)
    )
    summary["ci95_support_weighted_ap"] = summary["std_support_weighted_ap"].fillna(0.0) / np.sqrt(summary["n_runs"].clip(lower=1)) * 1.96
    return summary


def summarize_deltas(category_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition in CONDITION_ORDER:
        cond_df = category_df.loc[category_df["condition"].eq(condition)].copy()
        for category in CATEGORY_ORDER:
            sub = cond_df.loc[cond_df["category"].eq(category)]
            if sub.empty:
                continue
            pivot = sub.pivot(index="seed", columns="unfreeze_layers", values="support_weighted_ap")
            if 0 not in pivot.columns:
                continue
            for layer in [1, 2]:
                if layer not in pivot.columns:
                    continue
                paired = pivot[[0, layer]].dropna()
                if paired.empty:
                    continue
                delta = paired[layer] - paired[0]
                rows.append(
                    {
                        "condition": condition,
                        "category": category,
                        "comparison_layer": layer,
                        "mean_delta": float(delta.mean()),
                        "std_delta": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                        "ci95_delta": float(delta.std(ddof=1) / np.sqrt(len(delta)) * 1.96) if len(delta) > 1 else 0.0,
                        "n_pairs": int(len(delta)),
                    }
                )
    return pd.DataFrame(rows)


def order_categories_by_delta(delta_df: pd.DataFrame, condition: str = "sequence") -> list[str]:
    cond = delta_df.loc[delta_df["condition"].eq(condition)].copy()
    if cond.empty:
        return CATEGORY_ORDER
    order_df = (
        cond.groupby("category", as_index=False)["mean_delta"]
        .max()
        .sort_values(["mean_delta", "category"], ascending=[False, True])
    )
    ordered = [str(cat) for cat in order_df["category"].tolist()]
    ordered.extend([cat for cat in CATEGORY_ORDER if cat not in ordered])
    return ordered


def plot_macro_panel(
    ax: plt.Axes,
    run_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    condition: str,
    xlim: tuple[float, float] | None = None,
) -> None:
    sub_summary = summary_df.loc[summary_df["condition"].eq(condition)].set_index("unfreeze_layers").reindex(LAYER_ORDER)
    y = np.arange(len(LAYER_ORDER))
    values = sub_summary["mean_macro_ap"].to_numpy(dtype=float)
    errs = sub_summary["ci95_macro_ap"].to_numpy(dtype=float)
    ax.barh(
        y, values, xerr=errs,
        color=[LAYER_COLORS[layer] for layer in LAYER_ORDER],
        edgecolor="none", height=0.58,
        error_kw={"elinewidth": 1.4, "capsize": 4, "capthick": 1.4, "ecolor": "#59636E"},
        zorder=2,
    )
    for ypos, value, error in zip(y, values, errs):
        ax.annotate(
            f"{value:.3f}",
            (value + error, ypos),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=16,
            color="#30343A",
            clip_on=False,
        )

    ax.set_yticks(y, [LAYER_LABELS[layer] for layer in LAYER_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Macro AP across seeds", labelpad=10)
    if xlim is not None:
        ax.set_xlim(*xlim)
    clean_axes(ax)


def plot_frozen_category_panel(
    ax: plt.Axes,
    category_df: pd.DataFrame,
    condition: str,
    category_order: list[str],
    xlim: tuple[float, float] | None = None,
) -> None:
    y = np.arange(len(category_order))
    frozen = category_df.loc[
        category_df["condition"].eq(condition) & category_df["unfreeze_layers"].eq(0)
    ]
    grouped = frozen.groupby("category")["support_weighted_ap"]
    values = grouped.mean().reindex(category_order).to_numpy(dtype=float)
    errs = (1.96 * grouped.std(ddof=1) / np.sqrt(grouped.count())).reindex(category_order).to_numpy(dtype=float)
    ax.errorbar(
        values, y, xerr=errs, fmt="D", color=LAYER_COLORS[0], ecolor=LAYER_COLORS[0],
        markersize=11, markeredgecolor="white", markeredgewidth=0.8,
        elinewidth=1.25, capsize=3.5, capthick=1.25, zorder=3,
    )

    ax.set_yticks(y, [textwrap.fill(category, width=24) for category in category_order])
    ax.invert_yaxis()
    ax.set_xlabel("Frozen AP", labelpad=10)
    if xlim is not None:
        ax.set_xlim(*xlim)
    clean_axes(ax)


def plot_category_delta_panel(
    ax: plt.Axes,
    delta_summary: pd.DataFrame,
    condition: str,
    category_order: list[str],
    xlim: tuple[float, float] | None = None,
) -> None:
    y = np.arange(len(category_order))
    offsets = {1: -0.13, 2: 0.13}
    cond = delta_summary.loc[delta_summary["condition"].eq(condition)]
    ax.axvline(0, color="#98A2AD", linewidth=1.0, zorder=1)
    for layer in [1, 2]:
        sub = cond.loc[cond["comparison_layer"].eq(layer)].set_index("category").reindex(category_order)
        ax.errorbar(
            100.0 * sub["mean_delta"].to_numpy(dtype=float),
            y + offsets[layer],
            xerr=100.0 * sub["ci95_delta"].to_numpy(dtype=float),
            fmt="o" if layer == 1 else "s",
            color=LAYER_COLORS[layer],
            ecolor=LAYER_COLORS[layer],
            markersize=12,
            markeredgecolor="white",
            markeredgewidth=0.7,
            elinewidth=2.0,
            capsize=4.5,
            capthick=2.0,
            zorder=3,
        )
    ax.set_yticks(y, [textwrap.fill(category, width=24) for category in category_order])
    ax.invert_yaxis()
    ax.set_xlabel("Support-weighted AP change\n(percentage points)", labelpad=10)
    if xlim is not None:
        ax.set_xlim(*xlim)
    clean_axes(ax)


def label_panel(ax: plt.Axes, letter: str, title: str, x: float = -0.18) -> None:
    ax.text(
        x,
        1.05,
        letter,
        transform=ax.transAxes,
        fontsize=24,
        fontweight="bold",
        va="top",
        ha="left",
    )
    ax.text(
        0.02,
        1.015,
        title,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color="#202020",
        va="top",
        ha="left",
        zorder=5,
    )


def savefig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")


def main() -> None:
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.titlepad": 10,
        }
    )

    audit_df = audit_intended_runs()
    run_df, category_df = iter_completed_runs()
    run_df = run_df.sort_values(["condition", "unfreeze_layers", "seed"]).reset_index(drop=True)
    category_df = category_df.sort_values(["condition", "category", "unfreeze_layers", "seed"]).reset_index(drop=True)

    run_summary = summarize_runs(run_df)
    category_summary = summarize_categories(category_df)
    delta_summary = summarize_deltas(category_df)
    category_order = order_categories_by_delta(delta_summary, condition="sequence")

    macro_min = float(np.nanmin(run_summary["mean_macro_ap"] - run_summary["ci95_macro_ap"]))
    macro_max = float(np.nanmax(run_summary["mean_macro_ap"] + run_summary["ci95_macro_ap"]))
    macro_xlim = (macro_min - 0.004, macro_max + 0.006)
    delta_min = float((100.0 * (delta_summary["mean_delta"] - delta_summary["ci95_delta"])).min())
    delta_max = float((100.0 * (delta_summary["mean_delta"] + delta_summary["ci95_delta"])).max())
    delta_xlim = (min(-0.5, delta_min - 0.25), delta_max + 0.25)

    summary_dir = RELEASE_ROOT / "outputs/tables" / f"supp_figure_s6_finetuning_{TAG}"
    summary_dir.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(summary_dir / "run_completeness_audit.tsv", sep="\t", index=False)
    run_summary.to_csv(summary_dir / "run_summary.tsv", sep="\t", index=False)
    category_summary.to_csv(summary_dir / "category_summary.tsv", sep="\t", index=False)
    delta_summary.to_csv(summary_dir / "category_delta_summary.tsv", sep="\t", index=False)
    run_df.to_csv(summary_dir / "run_level_summary.tsv", sep="\t", index=False)
    category_df.to_csv(summary_dir / "category_level_summary.tsv", sep="\t", index=False)

    fig = plt.figure(figsize=(9.6, 10.4), constrained_layout=False)
    fig._thesis_axis_label_size = 16.0
    fig._thesis_xtick_label_size = 13.0
    fig._thesis_ytick_label_size = 13.0
    fig._thesis_legend_size = 13.0
    outer = fig.add_gridspec(2, 1, height_ratios=[0.72, 2.0], hspace=0.42)
    ax_macro = fig.add_subplot(outer[0, 0])
    ax_delta = fig.add_subplot(outer[1, 0])

    plot_macro_panel(ax_macro, run_df, run_summary, "fusion", xlim=macro_xlim)
    plot_category_delta_panel(ax_delta, delta_summary, "fusion", category_order, xlim=delta_xlim)

    label_panel(ax_macro, "A", "OpenFold-fusion macro AP", x=-0.12)
    label_panel(ax_delta, "B", "OpenFold-fusion category changes", x=-0.12)

    legend_handles = [
        Line2D(
            [0], [0], marker="o", color=LAYER_COLORS[1], linestyle="none",
            markersize=14, markeredgecolor="white", markeredgewidth=0.8,
            label=LAYER_LABELS[1],
        ),
        Line2D(
            [0], [0], marker="s", color=LAYER_COLORS[2], linestyle="none",
            markersize=14, markeredgecolor="white", markeredgewidth=0.8,
            label=LAYER_LABELS[2],
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.67),
        ncol=2,
        frameon=False,
        handletextpad=0.55,
        columnspacing=1.6,
    )

    fig.subplots_adjust(
        left=0.36,
        right=0.97,
        bottom=0.08,
        top=0.96,
    )

    savefig(fig, f"supp_figure_s6_finetuning_{TAG}")
    plt.close(fig)

    print(run_summary)
    print(delta_summary)
    print(OUT_DIR / f"supp_figure_s6_finetuning_{TAG}.png")


if __name__ == "__main__":
    main()
