#!/usr/bin/env python3
"""Figure 1: label composition of the two benchmark cohorts.

  a  clusters per functional class, 30% and 50% identity
  b  cumulative cluster coverage against term frequency, 50% identity
  c  the eight classes and their representative GO terms

Usage: make_figure1_cohort_composition.py
"""
import sys
from pathlib import Path

from collections import Counter

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
COHORTS = RELEASE_ROOT / "data_release/benchmark_cohorts"
CLUSTERS = COHORTS / "mmseqs_unsliced_clusters"
OUT_FIGS = RELEASE_ROOT / "outputs/figures"
OUT_TABLES = RELEASE_ROOT / "outputs/tables"

sys.path.insert(0, str(HERE))
from figure_style import (  # noqa: E402
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    apply_category_display_labels,
    apply_thesis_figure_style,
)

N30 = 7898
N50 = 8487


# --- from appendix_cluster_label_distribution.py (Bar Jacobi), paths repointed ---
GO_META_PATH = COHORTS / "go_terms_above_0.5_percent_in_both_FINAL.tsv"


RESOURCE_COLORS = {"30% identity": "#9BB7D4", "50% identity": "#2F6C9E"}


RESOURCE_MARKERS = {"30% identity": "s", "50% identity": "o"}


REPRESENTATIVE_TERMS = {
    "8. Molecular binding": [
        ("DNA binding", "MF"),
        ("ATP binding", "MF"),
        ("zinc ion binding", "MF"),
    ],
    "2. Entry & trafficking": [
        ("symbiont entry into host cell", "BP"),
        ("virion attachment to host cell", "BP"),
        ("viral penetration into host nucleus", "BP"),
    ],
    "3. Assembly & release": [
        ("viral DNA genome packaging", "BP"),
        ("viral release from host cell", "BP"),
        ("viral capsid assembly", "BP"),
    ],
    "5. Transcription & gene regulation": [
        ("DNA-templated transcription", "BP"),
        ("DNA-binding transcription factor activity", "MF"),
        ("regulation of DNA-templated transcription", "BP"),
    ],
    "4. Genome replication & viral enzymes": [
        ("DNA replication", "BP"),
        ("proteolysis", "BP"),
        ("hydrolase activity", "MF"),
    ],
    "6. Membrane association & subcellular localization": [
        ("membrane", "CC"),
        ("host cell nucleus", "CC"),
        ("host cell cytoplasm", "CC"),
    ],
    "7. Host subversion & immune antagonism": [
        ("symbiont-mediated suppression of host type I interferon-mediated signaling pathway", "BP"),
        ("symbiont-mediated suppression of host innate immune response", "BP"),
        ("immune response", "BP"),
    ],
    "1. Virion structure": [
        ("viral envelope", "CC"),
        ("virion membrane", "CC"),
        ("structural molecule activity", "MF"),
    ],
}


CATEGORY_DISPLAY = {
    "1. Virion structure": "1. Virion structure",
    "2. Entry & trafficking": "2. Entry & trafficking",
    "3. Assembly & release": "3. Assembly & release",
    "4. Genome replication & viral enzymes": "4. Genome replication &\nviral enzymes",
    "5. Transcription & gene regulation": "5. Transcription &\ngene regulation",
    "6. Membrane association & subcellular localization": "6. Membrane association &\nsubcellular localization",
    "7. Host subversion & immune antagonism": "7. Host subversion &\nimmune antagonism",
    "8. Molecular binding": "8. Molecular binding",
}


TERM_DISPLAY = {
    "viral DNA genome packaging": "viral DNA genome\npackaging",
    "symbiont entry into host cell": "entry into host cell",
    "virion attachment to host cell": "virion attachment\nto host cell",
    "viral release from host cell": "viral release from\nhost cell",
    "DNA-templated transcription": "DNA-templated\ntranscription",
    "DNA-binding transcription factor activity": "DNA-binding\ntranscription factor\nactivity",
    "regulation of DNA-templated transcription": "regulation of\nDNA-templated\ntranscription",
    "RNA-directed RNA polymerase activity": "RNA-directed RNA\npolymerase activity",
    "symbiont-mediated suppression of host type I interferon-mediated signaling pathway": "suppression of type I\ninterferon signaling",
    "symbiont-mediated suppression of host innate immune response": "suppression of innate\nimmune response",
}


def parse_terms(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [term.strip() for term in str(value).split(";") if term.strip()]


def load_resource(data_root: Path, identity: str) -> pd.DataFrame:
    path = data_root / f"id{identity}/vertebrate_cluster_summary.tsv.gz"   # release layout
    if not path.exists():
        raise FileNotFoundError(f"Missing vertebrate cluster table: {path}")
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=["cluster_id", "size", "n_go_terms", "go_names"],
    )
    frame["terms"] = frame["go_names"].apply(parse_terms)
    return frame


def category_totals(resource: pd.DataFrame, go_meta: pd.DataFrame) -> pd.DataFrame:
    term_to_category = dict(zip(go_meta["go_term"], go_meta["category"]))
    rows = []
    for row in resource.itertuples(index=False):
        categories = {
            term_to_category[term]
            for term in row.terms
            if term in term_to_category
        }
        for category in categories:
            rows.append((row.cluster_id, row.size, category))
    long = pd.DataFrame(rows, columns=["cluster_id", "size", "category"])
    return (
        long.groupby("category", as_index=False)
        .agg(n_clusters=("cluster_id", "nunique"), n_sequences=("size", "sum"))
        .set_index("category")
        .reindex(CATEGORY_ORDER)
        .reset_index()
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        0.01,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="top",
        color="#111827",
    )


def draw_panel_a(ax: plt.Axes, totals_by_resource: dict[str, pd.DataFrame]) -> None:
    for resource_label, totals in totals_by_resource.items():
        for row in totals.itertuples(index=False):
            ax.scatter(
                row.n_clusters,
                row.n_sequences,
                s=155,
                marker=RESOURCE_MARKERS[resource_label],
                color=CATEGORY_COLORS[row.category],
                edgecolor="#334155",
                linewidth=0.8,
                zorder=3,
            )
    ax.set_xlabel(r"Clusters ($\times 10^3$)")
    ax.set_ylabel(r"Sequences ($\times 10^6$)")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value / 1e3:g}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value / 1e6:g}")
    ax.grid(True, color="#D8D8D8", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    resolution_handles = [
        Line2D(
            [0],
            [0],
            marker=RESOURCE_MARKERS[label],
            linestyle="none",
            markerfacecolor="#CBD5E1",
            markeredgecolor="#334155",
            markersize=9,
            label=label,
        )
        for label in ("30% identity", "50% identity")
    ]
    ax.legend(handles=resolution_handles, frameon=False, loc="upper left")
    panel_letter(ax, "A")


def draw_panel_b(ax: plt.Axes, resource: pd.DataFrame, selected_terms: set[str]) -> None:
    retained_counts = resource["terms"].apply(
        lambda terms: len(set(terms).intersection(selected_terms))
    )
    frequencies = retained_counts.value_counts().sort_index()
    x = np.arange(int(retained_counts.max()) + 1)
    y = frequencies.reindex(x, fill_value=0).to_numpy()
    ax.bar(x, y, width=0.86, color="#5B8DB8", edgecolor="white", linewidth=0.35)
    ax.set_xlabel("Retained GO labels per cluster")
    ax.set_ylabel("Clusters")
    ax.set_yscale("log")
    ax.set_xlim(-0.8, x.max() + 0.8)
    ax.grid(True, axis="y", color="#D8D8D8", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    panel_letter(ax, "B")


def validate_representative_terms(go_meta: pd.DataFrame) -> None:
    category_by_term = dict(zip(go_meta["go_term"], go_meta["category"]))
    errors = []
    for category, terms in REPRESENTATIVE_TERMS.items():
        for term, domain in terms:
            actual = category_by_term.get(term)
            if actual != category:
                errors.append(f"{term!r}: expected {category!r}, found {actual!r}")
            if domain not in {"MF", "BP", "CC"}:
                errors.append(f"{term!r}: invalid GO domain {domain!r}")
    if errors:
        raise ValueError("Representative-term mapping failed validation:\n" + "\n".join(errors))


def draw_panel_c(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, len(CATEGORY_ORDER) - 0.45)
    ax.invert_yaxis()
    ax.axis("off")
    category_x = 0.015
    term_x = [0.32, 0.55, 0.78]
    for row, category in enumerate(CATEGORY_ORDER):
        color = CATEGORY_COLORS[category]
        ax.add_patch(
            plt.Rectangle(
                (category_x, row - 0.35), 0.29, 0.70,
                facecolor=color, edgecolor="#475569", linewidth=0.75,
                transform=ax.transData,
            )
        )
        ax.text(
            0.16, row, CATEGORY_DISPLAY[category], ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#172033",
        )
        for x, (term, domain) in zip(term_x, REPRESENTATIVE_TERMS[category]):
            ax.text(
                x, row, domain, ha="left", va="center", fontsize=8.7,
                fontweight="bold", color="#334155",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F1F5F9",
                      "edgecolor": "#64748B", "linewidth": 0.7},
            )
            ax.text(
                x + 0.045, row, TERM_DISPLAY.get(term, term), ha="left", va="center",
                fontsize=7.9, color="#111827", linespacing=1.05,
            )
    ax.text(
        0.32, -0.48, "Representative retained GO terms (official domain)",
        ha="left", va="bottom", fontsize=10.5, fontweight="bold", color="#334155",
    )
    panel_letter(ax, "C")
# --- end -------------------------------------------------------------------------

_upper_panel_letter = panel_letter


def panel_letter(ax, letter):   # paper figure uses lowercase letters
    _upper_panel_letter(ax, letter.lower())


def cohort(identity, ids, expected):
    res = load_resource(CLUSTERS, identity)
    sub = res[res.cluster_id.isin(set(ids))].copy()
    if len(sub) != expected or sub.cluster_id.duplicated().any():
        raise RuntimeError(f"id{identity}: {len(sub)} clusters matched, expected {expected}")
    print(f"id{identity}: resource {len(res):,} clusters -> cohort {len(sub):,}; "
          f"sequences {int(sub['size'].sum()):,}")
    return sub


def main():
    ids50 = pd.read_csv(COHORTS / "matched_cluster_ids.csv")["cluster_id"].astype(str).tolist()
    ids30 = [l.strip() for l in (COHORTS / "common_cluster_ids_id0.3.txt").read_text().splitlines() if l.strip()]
    if len(ids50) != N50 or len(set(ids50)) != N50:
        raise RuntimeError(f"50% cohort: {len(ids50)} ids, expected {N50}")
    if len(ids30) != N30 or len(set(ids30)) != N30:
        raise RuntimeError(f"30% cohort: {len(ids30)} ids, expected {N30}")

    apply_thesis_figure_style()
    sns.set_theme(style="white", context="talk", font="DejaVu Sans")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    go_all = apply_category_display_labels(pd.read_csv(GO_META_PATH, sep="\t"))
    go = go_all.loc[go_all["category"].isin(CATEGORY_ORDER)].copy()
    validate_representative_terms(go)
    print(f"retained terms {len(go_all)}, class-assigned {len(go)}")

    resources = {"30% identity": cohort("0.3", ids30, N30),
                 "50% identity": cohort("0.5", ids50, N50)}
    selected = set(go_all["go_term"])
    for label, r in resources.items():
        n = r["terms"].apply(lambda t: len(set(t) & selected))
        print(f"{label}: clusters with 0 retained labels {int((n == 0).sum())}; max labels {int(n.max())}")
    totals = {label: category_totals(r, go) for label, r in resources.items()}

    fig = plt.figure(figsize=(15.4, 11.8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.55], hspace=0.34, wspace=0.28)
    ax_a, ax_b, ax_c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    draw_panel_a(ax_a, totals)
    draw_panel_b(ax_b, resources["50% identity"], selected)
    draw_panel_c(ax_c)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.97, bottom=0.045)

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    png = OUT_FIGS / "figure1_cohort_composition.png"
    fig.savefig(png, dpi=400, bbox_inches="tight")
    plt.close(fig)

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    tab = pd.concat([t.assign(resource=l) for l, t in totals.items()], ignore_index=True)
    tab.to_csv(OUT_TABLES / "figure1_cohort_composition_class_totals.tsv", sep="\t", index=False)
    print(tab.to_string(index=False))
    print("->", png)


if __name__ == "__main__":
    main()
