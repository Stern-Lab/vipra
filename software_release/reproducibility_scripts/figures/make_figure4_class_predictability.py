#!/usr/bin/env python3
"""Figure 4: predictability under both evaluation regimes, on the same 8,487 clusters.

  a  ViPRA per-term AP by class, close-relative-excluded folds
  b  the same, family-partitioned folds
  c  family-partitioned class macro AP, ViPRA against the better homology method
  d  family-partitioned overall 89-term macro AP for all five methods

Usage: make_figure4_class_predictability.py [after|before]
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure as mfig
import numpy as np
import pandas as pd
import seaborn as sns
from textwrap import fill

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as tfs  # noqa: E402
from figure_style import CATEGORY_COLORS, CATEGORY_ORDER, display_category, apply_thesis_figure_style  # noqa: E402
apply_thesis_figure_style()

# --- panels c and d, from figure3_benchmark.py (Bar Jacobi), unchanged ----
HOMOLOGY_COLOR = sns.color_palette("muted").as_hex()[0]

BEST_LEARNED_COLOR = sns.color_palette("muted").as_hex()[1]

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

def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="x",
        alpha=0.16,
        linewidth=0.8,
    )
    ax.set_axisbelow(True)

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
# --- end -----------------------------------------------------------------

SAVE = getattr(tfs, "_original_savefig", mfig.Figure.savefig)   # bypass the savefig override in figure_style
ARGS = sys.argv[1:]
CONV = ARGS[0] if ARGS else "after"
assert CONV in ("after", "before")
HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
SRC = RELEASE_ROOT / "data_release/figure_source_data"
OUT = RELEASE_ROOT / "outputs/figures" / ("figure4_class_predictability.png" if CONV == "after"
                                          else "figure4_class_predictability_before.png")

pt = pd.read_csv(SRC / "per_term_ap.tsv", sep="\t", keep_default_na=False)
pt = pt[pt.convention.eq(CONV)]
ov = pd.read_csv(SRC / "overall_macro_ap.tsv", sep="\t").set_index(["scenario", "method"])[CONV]
cl = pd.read_csv(SRC / "class_macro_ap.tsv", sep="\t").set_index(["scenario", "method", "category"])[CONV]


def violin_data(scen):
    d = pt[pt.scenario.eq(scen) & pt.method.eq("OpenFold") & pt.category.ne("")]
    assert len(d) == 87 and d.go_term.is_unique and d.ap.notna().all(), (scen, len(d))
    return d.rename(columns={"ap": "macro_ap"})


def violin_panel(ax, data):   # Bar's panel(), title dropped
    order = list(CATEGORY_ORDER)
    for i, c in enumerate(order):
        v = data.loc[data.category.eq(c), "macro_ap"].to_numpy(float)
        y = len(order) - 1 - i
        vp = ax.violinplot([v], positions=[y], vert=False, widths=0.72, showmeans=False, showmedians=False,
                           showextrema=False, bw_method=0.45)
        for b in vp["bodies"]:
            b.set_facecolor(CATEGORY_COLORS[c]); b.set_edgecolor("#303030"); b.set_linewidth(0.7); b.set_alpha(0.72)
        m = float(v.mean())
        assert abs(m - cl[(data.scenario.iloc[0], "OpenFold", c)]) < 5e-5, c   # class mean = class_macro_ap.tsv
        ax.scatter([m], [y], marker="D", s=60, color=CATEGORY_COLORS[c], edgecolor="#202020", linewidth=0.7, zorder=4)
        ax.text(m + 0.025, y, f"{m:.3f}", va="center", fontsize=10.5)
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([display_category(c) for c in reversed(order)])
    ax.set_xlabel("GO-term average precision")
    ax.grid(axis="x", color="#dddddd", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# panel c
lab = {"BLASTP": "BLASTP top-5", "HHsearch": "HHsearch top-5", "ESM2": "ESM2", "ESMFold": "ESMFold", "OpenFold": "OpenFold"}
overall_plot = pd.DataFrame([{"label": l, "value": float(ov[("family", m)])} for m, l in lab.items()])
overall_plot["ci_low"] = overall_plot["ci_high"] = overall_plot["value"]

# panel d table
rows = []
for c in CATEGORY_ORDER:
    hm = max(["BLASTP", "HHsearch"], key=lambda m: cl[("family", m, c)])
    lv, hv = float(cl[("family", "OpenFold", c)]), float(cl[("family", hm, c)])
    rows.append(dict(category=display_category(c), learned=lv, homology=hv, delta=lv - hv, learned_embedding="openfold",
                     homology_method=hm, learned_ci_low=lv, learned_ci_high=lv, homology_ci_low=hv, homology_ci_high=hv))
cat_plot = pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)   # sorted by gap, as Bar

fig = plt.figure(figsize=(14.5, 11.5))
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.16, left=0.05, right=0.98, top=0.95, bottom=0.07)
ax_a = fig.add_subplot(gs[0, 0]); ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
violin_panel(ax_a, violin_data("similarity")); violin_panel(ax_b, violin_data("family"))
ax_b.tick_params(axis="y", labelleft=False)
ax_c = fig.add_subplot(gs[1, 0]); plot_dumbbell(ax_c, cat_plot)   # c = dumbbell, under a
ax_c.set_yticks(range(len(cat_plot)), list(cat_plot.category))   # unwrapped labels, as in a
ax_d = fig.add_subplot(gs[1, 1]); plot_overall(ax_d, overall_plot)   # d = overall bars
for cont in ax_d.containers:   # zero-length error bars leave cap ticks at the bar ends; remove them
    if getattr(cont, "errorbar", None) is not None:
        cont.errorbar.remove()

# uniform typography
for ax in (ax_a, ax_b, ax_c, ax_d):
    ax.xaxis.label.set_fontsize(14)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
for t in ax_d.texts:
    t.set_fontsize(12)
ax_c.get_legend().remove()
ax_c.legend(handles=[plt.Line2D([0], [0], marker="o", ls="none", mfc=HOMOLOGY_COLOR, mec="white", ms=11,
                                label="Best homology baseline"),
                     plt.Line2D([0], [0], marker="o", ls="none", mfc=BEST_LEARNED_COLOR, mec="white", ms=11,
                                label="Selected ViPRA (OpenFold)")],
            frameon=False, fontsize=12,
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
for ax, l, x in [(ax_a, "a", -0.62), (ax_b, "b", -0.04), (ax_c, "c", -0.62), (ax_d, "d", -0.04)]:
    ax.text(x, 1.04, l, transform=ax.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
SAVE(fig, OUT, dpi=400, bbox_inches="tight")
print("wrote", OUT)
print(overall_plot[["label", "value"]].round(4).to_string(index=False))
print(cat_plot[["category", "learned", "homology", "homology_method", "delta"]].round(4).to_string(index=False))
