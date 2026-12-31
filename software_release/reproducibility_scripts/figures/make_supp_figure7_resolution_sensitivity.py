#!/usr/bin/env python3
"""Supplementary Figure S7: overall and per-class AP at 30% versus 50% clustering identity.

Usage: make_supp_figure7_resolution_sensitivity.py [after|before]
  after  (default) per-term AP averaged over folds with at least one positive; published
  before           empty folds scored AP = 0; reproduces the superseded values
"""
from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
SRC = RELEASE_ROOT / "data_release/figure_source_data/resolution_sensitivity"
ALLOWLIST = (RELEASE_ROOT /
             "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv")
OUT_FIGS = RELEASE_ROOT / "outputs/figures"
OUT_TABLES = RELEASE_ROOT / "outputs/tables"

MODE = sys.argv[1] if len(sys.argv) > 1 else "after"
assert MODE in ("after", "before"), f"mode must be after or before, got {MODE!r}"
TAG = "empty_fold_fixed" if MODE == "after" else "before_fix_check"

DATASETS = ("id0.3", "id0.5")
SEEDS = range(42, 52)


def load_category_map() -> pd.Series:
    """Term to class, for the 87 terms carrying a class assignment."""
    al = pd.read_csv(ALLOWLIST, sep="\t")
    al = al[al.include_in_category_analysis.astype(bool)]
    m = al.set_index("go_term")["category_FINAL"]
    assert len(m) == 87, f"expected 87 assigned terms, got {len(m)}"
    assert m.nunique() == 8, f"expected 8 classes, got {m.nunique()}"
    return m


def recompute(label_cat: pd.Series):
    """Macro AP per dataset: mean over terms, then over seeds."""
    overall, cat_rows = {}, []
    for ds in DATASETS:
        per_seed_overall, per_seed_cat = [], []
        for s in SEEDS:
            d = pd.read_csv(SRC / "runs" / f"{ds}_seed{s}.csv")
            assert d.groupby("label").fold.nunique().eq(5).all()
            assert d.label.nunique() == 89, f"{ds} seed{s}: {d.label.nunique()} terms"
            if MODE == "after":
                d = d[d.support > 0]
            term = d.groupby("label").average_precision.mean()
            assert len(term) == 89
            per_seed_overall.append(term.mean())
            t = term[term.index.isin(label_cat.index)]
            per_seed_cat.append(t.groupby(label_cat.loc[t.index].values).mean())
        overall[ds] = float(np.mean(per_seed_overall))
        cm = pd.concat(per_seed_cat, axis=1).mean(axis=1)
        cat_rows += [dict(dataset=ds, category=c, macro_ap_mean=v) for c, v in cm.items()]
    return overall, pd.DataFrame(cat_rows)


def plot(overall: dict, cats: pd.DataFrame) -> Path:
    order = sorted(cats[cats.dataset.eq("id0.5")].category)
    display = lambda x: re.sub(r"^\d+\.\s+", "", x)

    plt.rcParams.update({
        "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "legend.fontsize": 11,
    })
    fig, axes = plt.subplots(
        2, 1, figsize=(9.2, 9.0),
        gridspec_kw={"height_ratios": [0.75, 2.25], "hspace": 0.38},
    )
    for ax, letter in zip(axes, "AB"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=16)

    vals = [overall[d] for d in DATASETS]
    y_overall = np.arange(2)
    axes[0].barh(y_overall, vals, color=["#9ECAE1", "#3182BD"], height=0.58)
    axes[0].set_yticks(y_overall, ["30% identity", "50% identity"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Overall macro average precision")
    axes[0].set_xlim(0, 0.9)
    for ypos, value in zip(y_overall, vals):
        axes[0].text(value + 0.015, ypos, f"{value:.3f}", va="center", fontsize=11)

    y = np.arange(len(order))
    height = 0.36
    for i, (dataset, label, color) in enumerate(
            (("id0.3", "30%", "#9ECAE1"), ("id0.5", "50%", "#3182BD"))):
        sub = cats[cats.dataset.eq(dataset)].set_index("category").loc[order]
        axes[1].barh(y + (i - 0.5) * height, sub.macro_ap_mean, height, label=label, color=color)
    axes[1].set_yticks(y, [textwrap.fill(display(v), width=30) for v in order])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Category macro average precision")
    axes[1].set_xlim(0, 0.9)
    axes[1].legend(title="Clustering identity", loc="lower center",
                   bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.34, right=0.97, top=0.97, bottom=0.08)

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    path = OUT_FIGS / f"supp_figure_s7_resolution_sensitivity_{TAG}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    label_cat = load_category_map()
    overall, cats = recompute(label_cat)

    ref_overall = pd.read_csv(SRC / "best_overall_configs.tsv", sep="\t")
    ref_cats = pd.read_csv(SRC / "category_summary.tsv", sep="\t")
    keep = (ref_cats.embedding.eq("openfold") & ref_cats.model.eq("mlp")
            & ref_cats.config.eq("h256_l2_e200_es0")
            & ~ref_cats.use_protein_properties & ~ref_cats.use_taxonomy_features)
    ref_cats = ref_cats[keep]

    r_over = {ds: float(ref_overall.loc[ref_overall.dataset.eq(ds), "mean_macro_ap_mean"].iloc[0])
              for ds in DATASETS}
    m = cats.merge(ref_cats[["dataset", "category", "macro_ap_mean"]],
                   on=["dataset", "category"], suffixes=("", "_ref"))
    assert len(m) == 16, f"expected 16 dataset-class rows, got {len(m)}"
    gap = (m.macro_ap_mean - m.macro_ap_mean_ref).abs().max()

    print(f"mode: {MODE}")
    print("overall: " + ", ".join(
        f"{ds} {overall[ds]:.4f} (reference {r_over[ds]:.4f})" for ds in DATASETS))
    print(f"class max |diff| vs reference: {gap:.2e}")
    if MODE == "before":
        assert max(abs(overall[d] - r_over[d]) for d in DATASETS) < 1e-6
        assert gap < 1e-6

    fig_path = plot(overall, cats)

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    tab = OUT_TABLES / f"supp_figure_s7_resolution_sensitivity_values_{TAG}.tsv"
    pd.concat([
        pd.DataFrame([dict(dataset=d, category="OVERALL (89 terms)", macro_ap_mean=v)
                      for d, v in overall.items()]),
        m[["dataset", "category", "macro_ap_mean", "macro_ap_mean_ref"]],
    ]).to_csv(tab, sep="\t", index=False, float_format="%.6f")

    print(f"wrote {fig_path}")
    print(f"wrote {tab}")


if __name__ == "__main__":
    main()
