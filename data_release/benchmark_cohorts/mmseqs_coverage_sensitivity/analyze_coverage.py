#!/usr/bin/env python3
"""Analyze lower-coverage, identity-qualified MMseqs2 representative hits.

The primary analysis is deliberately benchmark-focused.  Sensitive all-vs-all
searches are run over the supervised cluster representatives.  An existing
member-sequence MMseqs2 clustering at 50% coverage is summarized separately,
because a representative search is not equivalent to a member-level search.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RELEASE_ROOT = Path(__file__).resolve().parents[3]
ROOT = RELEASE_ROOT / "data_release/benchmark_cohorts/mmseqs_unsliced_clusters"
SETTINGS = {
    "id0.3": {
        "identity": 0.3,
        "dataset": "cov0_id0.3_cov0.7",
    },
    "id0.5": {
        "identity": 0.5,
        "dataset": "cov0_id0.5_cov0.7",
    },
}
THRESHOLDS = (0.7, 0.5, 0.3)
PAIR_FIELDS = [
    "query", "target", "pident", "alnlen", "qlen", "tlen", "qcov",
    "tcov", "evalue", "bits", "qstart", "qend", "tstart", "tend",
]


class UnionFind:
    def __init__(self, nodes=()):
        self.parent = {x: x for x in nodes}
        self.size = {x: 1 for x in nodes}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.size[x] = 1
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def parse_terms(value) -> frozenset[str]:
    if pd.isna(value) or not str(value).strip():
        return frozenset()
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return frozenset(str(x).strip() for x in parsed if str(x).strip())
        except (ValueError, SyntaxError):
            pass
    return frozenset(x.strip() for x in text.split(";") if x.strip())


def load_summary(path: Path) -> pd.DataFrame:
    wanted = [
        "cluster_id", "size", "go_strat", "go_names", "canonical_names",
        "uniprot_members", "similarity_group", "cv_fold",
    ]
    df = pd.read_csv(path, sep="\t", compression="gzip", usecols=lambda x: x in wanted)
    df["cluster_id"] = df["cluster_id"].astype(str)
    df["go_terms"] = df["go_strat"].map(parse_terms)
    return df.set_index("cluster_id", drop=False)


def load_pairs(path: Path, identity: float) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    missing = set(PAIR_FIELDS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    df = df[df["query"] != df["target"]].copy()
    # MMseqs convertalis emits pident as percent for this format.
    df = df[df["pident"] >= identity * 100 - 1e-9].copy()
    df["pair_a"] = np.where(df["query"] < df["target"], df["query"], df["target"])
    df["pair_b"] = np.where(df["query"] < df["target"], df["target"], df["query"])
    # Keep the best-scoring direction when reciprocal hits are present.
    df = (
        df.sort_values(["pair_a", "pair_b", "bits", "evalue"], ascending=[True, True, False, True])
        .drop_duplicates(["pair_a", "pair_b"], keep="first")
        .reset_index(drop=True)
    )
    df["coverage"] = df[["qcov", "tcov"]].min(axis=1)
    df["max_coverage"] = df[["qcov", "tcov"]].max(axis=1)
    df["length_ratio"] = df[["qlen", "tlen"]].min(axis=1) / df[["qlen", "tlen"]].max(axis=1)
    df["coverage_bin"] = pd.cut(
        df["coverage"], [-np.inf, 0.3, 0.5, 0.7, np.inf],
        right=False, labels=["<30%", "30–50%", "50–70%", "≥70%"],
    )
    return df


def component_stats(nodes, pairs: pd.DataFrame, threshold: float, meta: pd.DataFrame):
    uf = UnionFind(nodes)
    edges = pairs[pairs["coverage"] >= threshold]
    for row in edges.itertuples(index=False):
        uf.union(row.pair_a, row.pair_b)

    groups = defaultdict(list)
    for node in nodes:
        groups[uf.find(node)].append(node)
    sizes = np.asarray([len(x) for x in groups.values()], dtype=int)

    mixed_label = 0
    mixed_fold = 0
    joined_nodes = 0
    for members in groups.values():
        if len(members) > 1:
            joined_nodes += len(members)
        label_signatures = {meta.at[x, "go_terms"] for x in members if x in meta.index}
        folds = {str(meta.at[x, "cv_fold"]) for x in members if x in meta.index}
        if len(label_signatures) > 1:
            mixed_label += 1
        if len(folds) > 1:
            mixed_fold += 1

    edge_folds = edges.apply(
        lambda r: str(meta.at[r.pair_a, "cv_fold"]) != str(meta.at[r.pair_b, "cv_fold"]), axis=1
    ) if len(edges) else pd.Series(dtype=bool)
    row = {
        "coverage_threshold": threshold,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_components": len(groups),
        "n_non_singleton_components": int((sizes > 1).sum()),
        "n_clusters_joining_another": joined_nodes,
        "fraction_clusters_joining_another": joined_nodes / len(nodes),
        "median_component_size": float(np.median(sizes)),
        "p90_component_size": float(np.quantile(sizes, 0.90)),
        "p95_component_size": float(np.quantile(sizes, 0.95)),
        "p99_component_size": float(np.quantile(sizes, 0.99)),
        "max_component_size": int(sizes.max()),
        "mixed_label_components": mixed_label,
        "mixed_fold_components": mixed_fold,
        "cross_fold_edges": int(edge_folds.sum()),
        "n_unique_go_labels": len(set().union(*(meta.at[x, "go_terms"] for x in nodes))),
        "go_positive_cluster_support": int(sum(bool(meta.at[x, "go_terms"]) for x in nodes)),
    }
    component_rows = []
    for members in sorted(groups.values(), key=lambda x: (-len(x), sorted(x)[0])):
        component_rows.append({
            "coverage_threshold": threshold,
            "component_id": sorted(members)[0],
            "size": len(members),
            "n_folds": len({str(meta.at[x, "cv_fold"]) for x in members}),
            "n_label_signatures": len({meta.at[x, "go_terms"] for x in members}),
            "members": ";".join(sorted(members)),
        })
    return row, component_rows


def member_level_50_stats(setting: str, meta: pd.DataFrame) -> dict:
    dataset = SETTINGS[setting]["dataset"]
    work = ROOT / "trees/unsliced" / dataset / "go_terms_similarity_cv_mmseqs"
    mapping_path = work / "benchmark_members_map.tsv"
    clusters_path = work / "members_cluster.tsv"

    member_to_cluster = {}
    with mapping_path.open() as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for member, cluster in reader:
            member_to_cluster[member] = cluster

    nodes = list(meta.index)
    uf = UnionFind(nodes)
    mmseqs_rep_to_cluster = {}
    used_members = 0
    with clusters_path.open() as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 2:
                continue
            mmseqs_rep, member = row[0], row[1]
            cluster = member_to_cluster.get(member)
            if cluster is None or cluster not in meta.index:
                continue
            used_members += 1
            anchor = mmseqs_rep_to_cluster.setdefault(mmseqs_rep, cluster)
            uf.union(anchor, cluster)

    groups = defaultdict(list)
    for node in nodes:
        groups[uf.find(node)].append(node)
    sizes = np.asarray([len(x) for x in groups.values()], dtype=int)
    mixed_folds = sum(
        len({str(meta.at[x, "cv_fold"]) for x in members}) > 1
        for members in groups.values()
    )
    mixed_labels = sum(
        len({meta.at[x, "go_terms"] for x in members}) > 1
        for members in groups.values()
    )
    return {
        "setting": setting,
        "analysis_level": "all benchmark member sequences (existing MMseqs cluster)",
        "coverage_threshold": 0.5,
        "n_benchmark_members": len(member_to_cluster),
        "n_member_rows_used": used_members,
        "n_supervised_clusters": len(nodes),
        "n_components": len(groups),
        "n_non_singleton_components": int((sizes > 1).sum()),
        "n_clusters_joining_another": int(sizes[sizes > 1].sum()),
        "fraction_clusters_joining_another": float(sizes[sizes > 1].sum() / len(nodes)),
        "median_component_size": float(np.median(sizes)),
        "p95_component_size": float(np.quantile(sizes, 0.95)),
        "p99_component_size": float(np.quantile(sizes, 0.99)),
        "max_component_size": int(sizes.max()),
        "mixed_label_components": mixed_labels,
        "mixed_fold_components": mixed_folds,
    }


def annotate_pairs(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for side, source in (("q", "query"), ("t", "target")):
        out[f"{side}_cluster"] = out[source]
        out[f"{side}_cluster_size"] = out[source].map(meta["size"])
        out[f"{side}_fold"] = out[source].map(meta["cv_fold"])
        out[f"{side}_go"] = out[source].map(meta["go_strat"])
        out[f"{side}_names"] = out[source].map(meta["canonical_names"])
        out[f"{side}_uniprot_members"] = out[source].map(meta["uniprot_members"])
    return out


def choose_inspection_rows(pairs: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for label in ("50–70%", "30–50%"):
        sub = pairs[pairs["coverage_bin"].astype(str) == label].sort_values(
            ["pident", "bits"], ascending=False
        )
        chosen.append(sub.head(8).assign(inspection_reason=f"highest identity at {label} coverage"))

    excluded = pairs[(pairs["coverage"] >= 0.3) & (pairs["coverage"] < 0.7)].copy()
    excluded["combined_original_cluster_size"] = (
        excluded["q_cluster_size"].fillna(0) + excluded["t_cluster_size"].fillna(0)
    )
    distinct = excluded[
        excluded["q_go"].fillna("").astype(str) != excluded["t_go"].fillna("").astype(str)
    ].sort_values(["combined_original_cluster_size", "pident"], ascending=False)
    chosen.append(distinct.head(10).assign(
        inspection_reason="large-cluster bridge with different GO-label signatures"
    ))
    out = pd.concat(chosen, ignore_index=True).drop_duplicates(["pair_a", "pair_b"])
    keep = [
        "inspection_reason", "query", "target", "pident", "alnlen", "qlen", "tlen",
        "qstart", "qend", "tstart", "tend", "qcov", "tcov", "coverage",
        "length_ratio", "evalue", "bits", "q_cluster_size", "t_cluster_size",
        "q_fold", "t_fold", "q_go", "t_go", "q_names", "t_names",
        "q_uniprot_members", "t_uniprot_members",
    ]
    return out[keep]


def analyze_setting(setting: str, base: Path):
    cfg = SETTINGS[setting]
    dataset = cfg["dataset"]
    # The June member-sequence split under trees/ is the final benchmark.  The
    # older May file under mmseqs/ was based on centroids and is not used for
    # fold-connectivity claims.
    summary = ROOT / "trees/unsliced" / dataset / "vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz"
    meta = load_summary(summary)
    raw = base / "raw" / f"{setting}_alignments.tsv"
    pairs = load_pairs(raw, cfg["identity"])
    pairs = pairs[pairs["pair_a"].isin(meta.index) & pairs["pair_b"].isin(meta.index)].copy()
    pairs = annotate_pairs(pairs, meta)
    nodes = list(meta.index)

    pairs.to_csv(base / "tables" / f"{setting}_deduplicated_pairs.tsv.gz", sep="\t", index=False, compression="gzip")
    bins = (
        pairs.groupby("coverage_bin", observed=False).size().rename("n_pairs").reset_index()
    )
    bins["fraction"] = bins["n_pairs"] / len(pairs)
    bins.insert(0, "setting", setting)
    morphology = []
    for coverage_bin, group in pairs.groupby("coverage_bin", observed=False):
        morphology.append({
            "setting": setting,
            "coverage_bin": str(coverage_bin),
            "n_pairs": len(group),
            "median_length_ratio": float(group["length_ratio"].median()),
            "p10_length_ratio": float(group["length_ratio"].quantile(0.10)),
            "p90_length_ratio": float(group["length_ratio"].quantile(0.90)),
            "fraction_one_sequence_at_least_90pct_covered": float((group["max_coverage"] >= 0.9).mean()),
            "fraction_length_ratio_below_0.7": float((group["length_ratio"] < 0.7).mean()),
            "fraction_both_sequences_at_least_50pct_covered": float((group["coverage"] >= 0.5).mean()),
        })

    excluded = pairs[pairs["coverage"] < 0.7]
    participating = set(excluded["pair_a"]) | set(excluded["pair_b"])
    asym = excluded[(excluded["max_coverage"] >= 0.7)]
    pair_summary = {
        "setting": setting,
        "identity_threshold": cfg["identity"],
        "n_supervised_clusters": len(nodes),
        "n_identity_qualified_pairs": len(pairs),
        "n_pairs_below_70pct_coverage": len(excluded),
        "fraction_pairs_below_70pct_coverage": len(excluded) / len(pairs) if len(pairs) else 0,
        "n_clusters_touched_by_below_70pct_pairs": len(participating),
        "fraction_clusters_touched_by_below_70pct_pairs": len(participating) / len(nodes),
        "n_asymmetric_below_70pct_pairs": len(asym),
        "fraction_excluded_pairs_asymmetric": len(asym) / len(excluded) if len(excluded) else 0,
        "excluded_length_ratio_median": float(excluded["length_ratio"].median()),
        "excluded_length_ratio_p10": float(excluded["length_ratio"].quantile(0.1)),
        "excluded_length_ratio_p90": float(excluded["length_ratio"].quantile(0.9)),
    }

    component_summary, component_rows = [], []
    for threshold in THRESHOLDS:
        row, rows = component_stats(nodes, pairs, threshold, meta)
        row["setting"] = setting
        row["analysis_level"] = "supervised cluster representatives"
        component_summary.append(row)
        component_rows.extend(dict(setting=setting, **x) for x in rows)

    inspection = choose_inspection_rows(pairs)
    inspection.insert(0, "setting", setting)
    return bins, morphology, pair_summary, component_summary, component_rows, inspection, pairs


def make_figure(all_pairs, component_summary: pd.DataFrame, out: Path):
    """Write a dependency-free, publication-ready SVG figure."""
    colors = {"id0.3": "#31688e", "id0.5": "#35b779"}
    width, height = 1100, 430
    panels = [(70, 35, 430, 320), (630, 35, 430, 320)]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:14px;fill:#222}.tick{font-size:12px}.axis{stroke:#333;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}</style>',
    ]

    # Left: common-bin density curves.
    x0, y0, w, h = panels[0]
    edges = np.linspace(0, 1, 41)
    densities = {}
    ymax = 0.0
    for setting in SETTINGS:
        vals, _ = np.histogram(all_pairs[setting]["coverage"], bins=edges, density=True)
        densities[setting] = vals
        ymax = max(ymax, float(vals.max()))
    ymax *= 1.08
    for tick in np.linspace(0, ymax, 5):
        y = y0 + h - tick / ymax * h
        svg.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}"/>')
        svg.append(f'<text class="tick" text-anchor="end" x="{x0-8}" y="{y+4:.1f}">{tick:.1f}</text>')
    for tick in np.linspace(0, 1, 6):
        x = x0 + tick * w
        svg.append(f'<line class="axis" x1="{x:.1f}" y1="{y0+h}" x2="{x:.1f}" y2="{y0+h+5}"/>')
        svg.append(f'<text class="tick" text-anchor="middle" x="{x:.1f}" y="{y0+h+20}">{tick:.1f}</text>')
    cutoff_x = x0 + 0.7 * w
    svg.append(f'<line x1="{cutoff_x}" y1="{y0}" x2="{cutoff_x}" y2="{y0+h}" stroke="#555" stroke-dasharray="5,5"/>')
    centers = (edges[:-1] + edges[1:]) / 2
    for setting, vals in densities.items():
        points = " ".join(
            f"{x0 + x*w:.1f},{y0 + h - y/ymax*h:.1f}" for x, y in zip(centers, vals)
        )
        svg.append(f'<polyline fill="none" stroke="{colors[setting]}" stroke-width="2.5" points="{points}"/>')
    svg.extend([
        f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>',
        f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>',
        f'<text text-anchor="middle" x="{x0+w/2}" y="{height-18}">Pair coverage: min(query, target)</text>',
        f'<text text-anchor="middle" transform="translate(18 {y0+h/2}) rotate(-90)">Density</text>',
    ])

    # Right: component counts, shared threshold axis.
    x0, y0, w, h = panels[1]
    ymin = float(component_summary["n_components"].min())
    ymax2 = float(component_summary["n_components"].max())
    pad = max(1.0, (ymax2 - ymin) * 0.08)
    ymin, ymax2 = ymin - pad, ymax2 + pad
    for tick in np.linspace(ymin, ymax2, 5):
        y = y0 + h - (tick-ymin)/(ymax2-ymin)*h
        svg.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}"/>')
        svg.append(f'<text class="tick" text-anchor="end" x="{x0-8}" y="{y+4:.1f}">{tick:.0f}</text>')
    for tick in (30, 50, 70):
        x = x0 + (tick-25)/50*w
        svg.append(f'<line class="axis" x1="{x:.1f}" y1="{y0+h}" x2="{x:.1f}" y2="{y0+h+5}"/>')
        svg.append(f'<text class="tick" text-anchor="middle" x="{x:.1f}" y="{y0+h+20}">{tick}</text>')
    for setting in SETTINGS:
        sub = component_summary[component_summary["setting"] == setting].sort_values("coverage_threshold")
        pts = []
        for row in sub.itertuples(index=False):
            x = x0 + (row.coverage_threshold*100-25)/50*w
            y = y0 + h - (row.n_components-ymin)/(ymax2-ymin)*h
            pts.append((x, y))
        svg.append(f'<polyline fill="none" stroke="{colors[setting]}" stroke-width="2.5" points="' + " ".join(f"{x:.1f},{y:.1f}" for x,y in pts) + '"/>')
        for x, y in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[setting]}"/>')
    svg.extend([
        f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>',
        f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>',
        f'<text text-anchor="middle" x="{x0+w/2}" y="{height-18}">Minimum coverage threshold (%)</text>',
        f'<text text-anchor="middle" transform="translate(570 {y0+h/2}) rotate(-90)">Representative connected components</text>',
    ])
    for i, setting in enumerate(SETTINGS):
        yy = 55 + i * 22
        svg.append(f'<line x1="850" y1="{yy}" x2="880" y2="{yy}" stroke="{colors[setting]}" stroke-width="3"/>')
        svg.append(f'<text x="888" y="{yy+5}">{int(SETTINGS[setting]["identity"]*100)}% identity</text>')
    svg.append('</svg>')
    out.write_text("\n".join(svg) + "\n")

    # Also emit a PDF for direct inclusion in the thesis.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    plot_bins = np.linspace(0, 1, 41)
    for setting in SETTINGS:
        axes[0].hist(
            all_pairs[setting]["coverage"], bins=plot_bins, histtype="step",
            linewidth=2, density=True, color=colors[setting],
            label=f"{int(SETTINGS[setting]['identity']*100)}% identity",
        )
    axes[0].axvline(0.7, color="0.25", linestyle="--", linewidth=1)
    axes[0].set(xlim=(0, 1), xlabel="Pair coverage: min(query, target)", ylabel="Density")
    axes[0].legend(frameon=False)
    for setting in SETTINGS:
        sub = component_summary[component_summary["setting"] == setting].sort_values("coverage_threshold")
        axes[1].plot(
            sub["coverage_threshold"] * 100, sub["n_components"], marker="o",
            linewidth=2, color=colors[setting],
            label=f"{int(SETTINGS[setting]['identity']*100)}% identity",
        )
    axes[1].set(
        xlim=(25, 75), xticks=[30, 50, 70], xlabel="Minimum coverage threshold (%)",
        ylabel="Representative connected components",
    )
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--skip-member-level", action="store_true")
    args = parser.parse_args()
    base = args.analysis_dir
    (base / "tables").mkdir(parents=True, exist_ok=True)
    (base / "figures").mkdir(parents=True, exist_ok=True)

    bins_all, morphology_all, pair_summaries, component_summaries, component_rows_all, inspections = [], [], [], [], [], []
    all_pairs = {}
    metas = {}
    for setting in SETTINGS:
        bins, morphology, pair_summary, comp_summary, comp_rows, inspection, pairs = analyze_setting(setting, base)
        bins_all.append(bins)
        morphology_all.extend(morphology)
        pair_summaries.append(pair_summary)
        component_summaries.extend(comp_summary)
        component_rows_all.extend(comp_rows)
        inspections.append(inspection)
        all_pairs[setting] = pairs
        dataset = SETTINGS[setting]["dataset"]
        metas[setting] = load_summary(
            ROOT / "trees/unsliced" / dataset / "vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz"
        )

    bins_df = pd.concat(bins_all, ignore_index=True)
    pair_df = pd.DataFrame(pair_summaries)
    component_df = pd.DataFrame(component_summaries)
    inspection_df = pd.concat(inspections, ignore_index=True)
    bins_df.to_csv(base / "tables/coverage_bins.tsv", sep="\t", index=False)
    pd.DataFrame(morphology_all).to_csv(base / "tables/pair_morphology_by_coverage.tsv", sep="\t", index=False)
    pair_df.to_csv(base / "tables/pair_summary.tsv", sep="\t", index=False)
    component_df.to_csv(base / "tables/representative_component_sensitivity.tsv", sep="\t", index=False)
    pd.DataFrame(component_rows_all).to_csv(base / "tables/representative_components.tsv.gz", sep="\t", index=False, compression="gzip")
    inspection_df.to_csv(base / "tables/inspection_candidates.tsv", sep="\t", index=False)

    member_rows = []
    if not args.skip_member_level:
        for setting in SETTINGS:
            member_rows.append(member_level_50_stats(setting, metas[setting]))
        pd.DataFrame(member_rows).to_csv(base / "tables/member_level_50pct_summary.tsv", sep="\t", index=False)

    make_figure(all_pairs, component_df, base / "figures/coverage_and_component_sensitivity.svg")
    manifest = {
        "mmseqs_version": "18.8cc5c",
        "coverage_definition": "min(qcov, tcov), corresponding to original --cov-mode 0",
        "representative_search": {
            "sensitivity": 7.5,
            "evalue": 0.001,
            "coverage_filter": 0,
            "max_seqs": 1000000,
        },
        "settings": SETTINGS,
    }
    (base / "tables/run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
