#!/usr/bin/env python3
"""Figure 5: what predicts how well a GO term is learned.

  A  ViPRA AP against log10 support, coloured by class
  B  partial residuals of AP on homology isolation, adjusted for support and class

Usage: make_figure5_support_isolation.py [overlap|published]
       overlap   (default) the 8,111 clusters shared with the homology benchmark
       published the 8,487 AP cohort against the 8,785 metric cohort
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure as mfig
import matplotlib.pyplot as plt
import figure_style as tfs
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats

HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
SRC = RELEASE_ROOT / "data_release/figure_source_data"
OUT_FIGS = RELEASE_ROOT / "outputs/figures"
OUT_TABLES = RELEASE_ROOT / "outputs/tables"

sys.path.insert(0, str(HERE))
from figure_style import CATEGORY_COLORS, CATEGORY_ORDER  # noqa: E402

METRIC = "isolated_frac"   # 1 - nn_binary: positives with no HHsearch-related same-term cluster
MODE = sys.argv[1] if len(sys.argv) > 1 else "overlap"
assert MODE in ("published", "overlap"), MODE
OUTBASE = OUT_TABLES / ("figure5_support_isolation" + ("" if MODE == "overlap" else "_published"))


# --- panels A and the letters, from figure5_support_diversity.py (Bar Jacobi), unchanged ---
def plot_support_vs_ap(ax, label_df, fit) -> None:
    log_support = np.log10(label_df["support"].to_numpy(dtype=float))
    for category in CATEGORY_ORDER:
        sub = label_df.loc[label_df["category"].eq(category)]
        if sub.empty:
            continue
        ax.scatter(
            np.log10(sub["support"]), sub["ap"], s=110, alpha=0.9,
            color=CATEGORY_COLORS[category], edgecolors="white",
            linewidths=0.45, label=category,
        )
    xs = np.linspace(float(log_support.min()), float(log_support.max()), 200)
    ax.plot(xs, fit.intercept + fit.slope * xs, color="#202020", linewidth=2.0)
    ax.set_xlabel(r"$\log_{10}$ support")
    ax.set_ylabel("Mean AP")
    ax.grid(color="#D8D8D8", linewidth=0.8, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # statistic goes in the sparsest corner so it does not cover points
    x_scaled = (log_support - log_support.min()) / (log_support.max() - log_support.min())
    ap = label_df["ap"].to_numpy(dtype=float)
    y_scaled = (ap - ap.min()) / (ap.max() - ap.min())
    corners = {
        "upper left": ((x_scaled < 0.42) & (y_scaled > 0.58)).sum(),
        "upper right": ((x_scaled > 0.58) & (y_scaled > 0.58)).sum(),
        "lower left": ((x_scaled < 0.42) & (y_scaled < 0.42)).sum(),
        "lower right": ((x_scaled > 0.58) & (y_scaled < 0.42)).sum(),
    }
    corner = min(corners, key=corners.get)
    positions = {
        "upper left": (0.03, 0.97, "left", "top"),
        "upper right": (0.97, 0.97, "right", "top"),
        "lower left": (0.03, 0.04, "left", "bottom"),
        "lower right": (0.97, 0.04, "right", "bottom"),
    }
    tx, ty, ha, va = positions[corner]
    ax.text(
        tx, ty, f"Pearson r = {fit.rvalue:.3f}\n$R^2$ = {fit.rvalue ** 2:.3f}",
        transform=ax.transAxes, va=va, ha=ha, fontsize=20,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D0D0D0", alpha=0.92),
    )


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(0.02, 0.98, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=18, fontweight="bold")
    ax.set_title(title, loc="left", fontsize=18, pad=10)
# --- end ---------------------------------------------------------------------------------


def plot_isolation_partial_residuals(ax, regression_df):
    """Panel B: homology isolation against AP, adjusted for support and class."""
    df = regression_df.copy()
    df["log_support"] = np.log10(df["support"].to_numpy(dtype=float))

    ap_base = smf.ols("ap_mean ~ log_support + C(category)", data=df).fit()
    metric_base = smf.ols(f"{METRIC} ~ log_support + C(category)", data=df).fit()
    ap_full = smf.ols(
        f"ap_mean ~ log_support + C(category) + {METRIC}", data=df
    ).fit()
    f_stat, p_value, _ = ap_full.compare_f_test(ap_base)

    df["ap_residual"] = ap_base.resid
    df["isolation_residual"] = metric_base.resid
    partial_model = smf.ols("ap_residual ~ isolation_residual", data=df).fit()
    partial_r2 = float(partial_model.rsquared)
    delta_r2 = float(ap_full.rsquared - ap_base.rsquared)

    for category in CATEGORY_ORDER:
        sub = df.loc[df["category"].eq(category)]
        if sub.empty:
            continue
        ax.scatter(
            sub["isolation_residual"],
            sub["ap_residual"],
            s=110,
            alpha=0.9,
            color=CATEGORY_COLORS[category],
            edgecolors="white",
            linewidths=0.45,
        )

    xs = np.linspace(
        float(df["isolation_residual"].min()),
        float(df["isolation_residual"].max()),
        200,
    )
    ax.plot(
        xs,
        partial_model.params["Intercept"]
        + partial_model.params["isolation_residual"] * xs,
        color="#202020",
        linewidth=2.0,
    )
    ax.axhline(0.0, color="#9A9A9A", linewidth=1.0, zorder=0)
    ax.axvline(0.0, color="#9A9A9A", linewidth=1.0, zorder=0)
    ax.set_xlabel("Homology isolation residual")
    ax.set_ylabel("ViPRA AP residual")
    ax.grid(color="#D8D8D8", linewidth=0.8, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    text = (rf"Partial $R^2$ = {partial_r2:.3f}" + "\n"
            + rf"$\Delta R^2$ = {delta_r2:.3f}; $P$ = {p_value:.1e}")
    pts = ax.transData.transform(df[["isolation_residual", "ap_residual"]].to_numpy())
    cands = [(0.97, 0.04, "right", "bottom")] + [
        (cx, yy, ha, "bottom") for yy in np.arange(0.02, 0.9, 0.02)
        for cx, ha in [(0.97, "right"), (0.03, "left"), (0.5, "center")]]
    for cx, cy, ha, va in cands:   # paper position first; move only if it hides a point
        t = ax.text(cx, cy, text, transform=ax.transAxes, ha=ha, va=va, fontsize=16,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                              edgecolor="#D0D0D0", alpha=0.92))
        ax.figure.canvas.draw(); bb = t.get_bbox_patch().get_window_extent()
        if not ((pts[:, 0] > bb.x0 - 12) & (pts[:, 0] < bb.x1 + 12) &
                (pts[:, 1] > bb.y0 - 12) & (pts[:, 1] < bb.y1 + 12)).any():
            print(f"panel B box at {(cx, round(float(cy), 2))}"); break
        t.remove()
    else:
        raise RuntimeError("no free box position")

    source = df[
        [
            "go_term",
            "category",
            "support",
            "log_support",
            "ap_mean",
            METRIC,
            "ap_residual",
            "isolation_residual",
        ]
    ]
    stats_df = pd.DataFrame(
        [
            {"metric": "n_terms", "value": len(df)},
            {"metric": "support_category_r2", "value": ap_base.rsquared},
            {"metric": "support_category_isolated_frac_r2", "value": ap_full.rsquared},
            {"metric": "isolated_frac_delta_r2", "value": delta_r2},
            {"metric": "isolated_frac_partial_r2", "value": partial_r2},
            {"metric": "isolated_frac_beta", "value": float(ap_full.params[METRIC])},
            {"metric": "isolated_frac_f_stat", "value": f_stat},
            {"metric": "isolated_frac_f_test_p", "value": p_value},
        ]
    )
    return source, stats_df


def main() -> None:
    # Panel geometry and styling follow figure5_support_diversity.py (Bar Jacobi).
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.titlepad": 10,
        }
    )

    # cached join: reproduces join_label_tables("id0.5") exactly on every shared column
    df = pd.read_csv(SRC / "vipra_only_ap.tsv", sep="\t")[
        ["go_term", "category", "support", "ap_mean", "label", "dispersion", "vipra_ap"]
    ].rename(columns={"dispersion": "pairwise_homology_dispersion"})
    df = df.loc[df["support"].gt(0)].copy()
    assert len(df) == 87 and df["vipra_ap"].notna().all()
    df["ap_mean"] = df["vipra_ap"]   # ViPRA's own AP, empty-fold corrected (replaced below in overlap mode)

    # New metric: isolated_frac = 1 - nn_binary, on the universe matching MODE.
    nn = pd.read_csv(SRC / "family_and_nn_metrics.tsv", sep="\t")
    universe = "overlap_8111" if MODE == "overlap" else "bar_8785"
    nn = nn.loc[nn["universe"].eq(universe), ["go_term", "n", "nn_binary", "dispersion", "category"]]
    nn = nn.rename(columns={"category": "category_nn"})
    assert nn["go_term"].is_unique
    df = df.merge(nn, on="go_term", how="inner", validate="one_to_one")
    assert len(df) == 87, len(df)
    assert (df["category"] == df["category_nn"]).all(), "category mismatch"
    if MODE == "published":
        dmax = float((df["dispersion"] - df["pairwise_homology_dispersion"]).abs().max())
        print(f"max |dispersion(nn table) - dispersion(Bar join)| : {dmax:.2e}")
        assert dmax < 1e-9, "universe mismatch between nn table and Bar's dispersion"
    else:
        ov = pd.read_csv(SRC / "overlap_vipra_ap.tsv", sep="\t")[["go_term", "vipra_ap_overlap"]]
        od = pd.read_csv(SRC / "overlap_dispersion_and_ap.tsv", sep="\t")[["go_term", "n"]].rename(columns={"n": "n_od"})
        df = df.merge(ov, on="go_term", validate="one_to_one").merge(od, on="go_term", validate="one_to_one")
        assert len(df) == 87 and (df["n"] == df["n_od"]).all(), "overlap support mismatch"
        print(f"overlap support: {df['n'].min()}-{df['n'].max()}; published support was {df['support'].min()}-{df['support'].max()}")
        df["support"] = df["n"]                 # positives among the 8,111
        df["ap_mean"] = df["vipra_ap_overlap"]  # ViPRA AP restricted to the 8,111, empty-fold corrected
    df[METRIC] = 1.0 - df["nn_binary"]          # fraction of a term's positives with no same-term homolog
    assert df["ap_mean"].notna().all()
    print(f"isolated_frac range      : {df[METRIC].min():.3f} - {df[METRIC].max():.3f}, median {df[METRIC].median():.3f}")

    x = np.log10(df["support"].to_numpy(dtype=float))
    y = df["ap_mean"].to_numpy(dtype=float)
    fit = stats.linregress(x, y)
    df["expected_ap"] = fit.intercept + fit.slope * np.log10(df["support"])
    df["residual"] = df["ap_mean"] - df["expected_ap"]
    regression_df = df.copy()

    label_df = (
        df.groupby(["label", "category"], as_index=False)
        .agg(
            support=("support", "median"),
            ap=("ap_mean", "mean"),
            expected_ap=("expected_ap", "first"),
            residual=("residual", "mean"),
        )
        .copy()
    )

    # ---- sanity checks -------------------------------------------------
    print(f"terms after join         : {len(df)}")
    print(f"duplicate go_term        : {int(df['go_term'].duplicated().sum())}")
    print(f"categories               : {df['category'].nunique()}")
    print(f"missing in modelled cols : "
          f"{int(df[['ap_mean', 'support', METRIC, 'category']].isna().sum().sum())}")
    print(f"panel A Pearson r        : {fit.rvalue:.6f}   R2 = {fit.rvalue**2:.6f}")

    fig = plt.figure(figsize=(12.8, 6.8))
    fig._thesis_axis_label_size = 23
    fig._thesis_xtick_label_size = 18
    fig._thesis_ytick_label_size = 18
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(
        1, 2, left=0.075, right=0.98, bottom=0.16, top=0.94, wspace=0.38
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    # Published figure carries no panel titles, only the bold letters.
    panel_label(ax_a, "A", "")
    panel_label(ax_b, "B", "")

    plot_support_vs_ap(ax_a, label_df, fit)
    print(f"panel A y-label from Bar's function: {ax_a.get_ylabel()!r}")
    ax_a.set_ylabel("ViPRA AP")
    source, stats_df = plot_isolation_partial_residuals(ax_b, regression_df)

    SAVE = getattr(tfs, "_original_savefig", mfig.Figure.savefig)
    out = OUT_FIGS / (OUTBASE.name + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    SAVE(fig, out, dpi=400, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    source.to_csv(OUTBASE.with_suffix(".residuals.tsv"), sep="\t", index=False)
    stats_df.to_csv(OUTBASE.with_suffix(".stats.tsv"), sep="\t", index=False)

    print()
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
