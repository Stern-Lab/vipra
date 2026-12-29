#!/usr/bin/env python3
"""Matched held-out-cluster bootstrap for the thesis homology comparison.

The same resampled cluster indices are used for every method.  For learned
models, average precision is calculated for each seed and fold before averaging,
matching the statistic reported for the original benchmark.  The intervals
therefore isolate uncertainty in the held-out cluster sample while retaining
the benchmark's averaging over seeds.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score


RELEASE_ROOT = Path(__file__).resolve().parents[2]
LEARNED_ROOT = RELEASE_ROOT / "data_release/learned_benchmark_predictions"
HOMOLOGY_ROOT = RELEASE_ROOT / "data_release/homology_benchmark"
# Term -> class map. The allowlist carries the same assignment as the analysis grid.
CATEGORY_TABLE = RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv"
OUT_DIR = RELEASE_ROOT / "outputs/homology_bootstrap"

def _category_order() -> list[str]:
    """The paper's eight classes, read from the allowlist so the two cannot drift."""
    t = pd.read_csv(CATEGORY_TABLE, sep="\t",
                    usecols=["category", "include_in_category_analysis"])
    return sorted(t.loc[t["include_in_category_analysis"], "category"].dropna().unique())


CATEGORY_ORDER = _category_order()

LEARNED_RUNS = {
    "ESM2": LEARNED_ROOT / "esm2_mlp_h256_l2_e500_es0",
    "ProtT5": LEARNED_ROOT / "prott5_mlp_h256_l2_e500_es0",
    "ESMFold": LEARNED_ROOT / "esmfold_mlp_h256_l2_e200_es0",
    "OpenFold": LEARNED_ROOT / "openfold_mlp_h256_l2_e200_es0",
}
HOMOLOGY_RUNS = {
    "BLASTP": HOMOLOGY_ROOT / "blastp",
    "HHsearch": HOMOLOGY_ROOT / "hhsearch_full",
}
METHOD_ORDER = ["BLASTP", "HHsearch", "ProtT5", "ESM2", "ESMFold", "OpenFold"]
METHOD_GROUP = {
    "BLASTP": "homology",
    "HHsearch": "homology",
    "ProtT5": "learned",
    "ESM2": "learned",
    "ESMFold": "learned",
    "OpenFold": "learned",
}


@dataclass
class Predictions:
    ids: np.ndarray
    folds: np.ndarray
    labels: list[str]
    y_true: np.ndarray
    y_score: np.ndarray


def _load_fold_set(run_dir: Path, score_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids, folds, truths, scores = [], [], [], []
    for fold in range(5):
        fold_dir = run_dir / f"fold_{fold}"
        index = pd.read_csv(fold_dir / "test_index.csv")
        ids.append(index["cluster_id"].astype(str).to_numpy())
        folds.append(np.full(len(index), fold, dtype=np.int8))
        truths.append(np.load(fold_dir / "y_true.npy"))
        scores.append(np.load(fold_dir / score_name))
    all_ids = np.concatenate(ids)
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError(f"Held-out cluster IDs are not unique in {run_dir}")
    return all_ids, np.concatenate(folds), np.concatenate(truths), np.concatenate(scores)


def load_learned(base_dir: Path) -> Predictions:
    reference_ids = reference_folds = reference_true = labels = None
    seed_scores = []
    for seed in range(42, 52):
        run_dir = base_dir / f"seed{seed}"
        lb = joblib.load(run_dir / "label_binarizer.joblib")
        seed_labels = [str(value) for value in lb.classes_]
        ids, folds, y_true, y_score = _load_fold_set(run_dir, "y_prob.npy")
        order = np.argsort(ids)
        ids, folds, y_true, y_score = ids[order], folds[order], y_true[order], y_score[order]
        if reference_ids is None:
            reference_ids = ids
            reference_folds = folds
            reference_true = y_true
            labels = seed_labels
        else:
            if seed_labels != labels or not np.array_equal(ids, reference_ids):
                raise ValueError(f"Seed alignment differs in {run_dir}")
            if not np.array_equal(folds, reference_folds):
                raise ValueError(f"Fold assignments differ in {run_dir}")
            if not np.array_equal(y_true, reference_true):
                raise ValueError(f"Held-out labels differ in {run_dir}")
        seed_scores.append(y_score.astype(np.float32, copy=False))
    return Predictions(reference_ids, reference_folds, labels, reference_true, np.stack(seed_scores))


def load_homology(run_dir: Path) -> Predictions:
    labels = [line.strip() for line in (run_dir / "labels.txt").read_text().splitlines() if line.strip()]
    ids, folds, y_true, y_score = _load_fold_set(run_dir, "y_score.npy")
    order = np.argsort(ids)
    return Predictions(ids[order], folds[order], labels, y_true[order], y_score[order][None, ...])


def align_predictions(raw: dict[str, Predictions]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, dict[str, np.ndarray]]:
    common_ids = set(raw[METHOD_ORDER[0]].ids)
    common_labels = set(raw[METHOD_ORDER[0]].labels)
    for pred in raw.values():
        common_ids.intersection_update(pred.ids)
        common_labels.intersection_update(pred.labels)
    ids = np.array(sorted(common_ids))
    labels = [label for label in raw["ESM2"].labels if label in common_labels]
    if len(labels) != 89:
        raise ValueError(f"Expected 89 shared GO labels, found {len(labels)}")

    truth = folds = None
    scores: dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        pred = raw[method]
        row_lookup = {value: i for i, value in enumerate(pred.ids)}
        col_lookup = {value: i for i, value in enumerate(pred.labels)}
        rows = np.array([row_lookup[value] for value in ids])
        cols = np.array([col_lookup[value] for value in labels])
        method_true = pred.y_true[rows][:, cols]
        method_folds = pred.folds[rows]
        scores[method] = pred.y_score[:, rows][:, :, cols]
        if truth is None:
            truth = method_true
            folds = method_folds
        elif not np.array_equal(method_true, truth):
            raise ValueError(f"Ground-truth labels differ after alignment for {method}")
        elif not np.array_equal(method_folds, folds):
            raise ValueError(f"Fold assignments differ after alignment for {method}")
    return ids, folds, labels, truth, scores


def load_categories(labels: list[str]) -> dict[str, np.ndarray]:
    table = pd.read_csv(
        CATEGORY_TABLE, sep="\t",
        usecols=["go_term", "category", "include_in_category_analysis"],
    )
    excluded = set(table.loc[~table["include_in_category_analysis"], "go_term"].astype(str))
    table = table.loc[table["include_in_category_analysis"]].drop_duplicates()
    mapping = dict(zip(table["go_term"].astype(str), table["category"].astype(str)))
    missing = [l for l in labels if l not in mapping and l not in excluded]
    if missing:
        raise ValueError(f"Missing category assignments for: {missing}")
    dropped = sorted(l for l in labels if l in excluded)
    if dropped:
        print(f"Class summaries exclude {len(dropped)} umbrella term(s): {', '.join(dropped)}")
    return {
        category: np.array([i for i, label in enumerate(labels)
                            if mapping.get(label) == category], dtype=int)
        for category in CATEGORY_ORDER
    }


def metric_rows(
    bootstrap: int,
    indices: np.ndarray,
    folds: np.ndarray,
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    category_indices: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    rows = []
    for method in METHOD_ORDER:
        seed_fold_ap = []
        for seed_score in scores[method]:
            for fold in range(5):
                fold_indices = indices[folds[indices] == fold]
                # A fold with no positive example for a term carries no information
                # about that term; it is skipped, not scored 0. This is the paper's
                # convention. Averaging a 0 in instead shifts macro AP by about 0.011.
                has_positive = y_true[fold_indices].sum(axis=0) > 0
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="No positive class found")
                    fold_ap = average_precision_score(
                        y_true[fold_indices], seed_score[fold_indices], average=None
                    )
                seed_fold_ap.append(np.where(has_positive, fold_ap, np.nan))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            per_label = np.nanmean(seed_fold_ap, axis=0)
            rows.append({"bootstrap": bootstrap, "method": method, "category": "Overall",
                         "macro_ap": float(np.nanmean(per_label))})
            for category, columns in category_indices.items():
                rows.append(
                    {
                        "bootstrap": bootstrap,
                        "method": method,
                        "category": category,
                        "macro_ap": float(np.nanmean(per_label[columns])),
                    }
                )
    return rows


def summarize(distribution: pd.DataFrame, point: pd.DataFrame) -> pd.DataFrame:
    ci = (
        distribution.groupby(["method", "category"], observed=True)["macro_ap"]
        .quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "ci_low", 0.975: "ci_high"})
        .reset_index()
    )
    result = point.merge(ci, on=["method", "category"], validate="one_to_one")
    result["method_group"] = result["method"].map(METHOD_GROUP)
    return result


def best_category_comparisons(summary: pd.DataFrame, distribution: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category in CATEGORY_ORDER:
        sub = summary.loc[summary["category"].eq(category)]
        learned = sub.loc[sub["method_group"].eq("learned")].sort_values("macro_ap", ascending=False).iloc[0]
        homology = sub.loc[sub["method_group"].eq("homology")].sort_values("macro_ap", ascending=False).iloc[0]
        learned_boot = distribution.loc[
            distribution["category"].eq(category) & distribution["method"].eq(learned["method"]),
            ["bootstrap", "macro_ap"],
        ].rename(columns={"macro_ap": "learned_ap"})
        homology_boot = distribution.loc[
            distribution["category"].eq(category) & distribution["method"].eq(homology["method"]),
            ["bootstrap", "macro_ap"],
        ].rename(columns={"macro_ap": "homology_ap"})
        paired = learned_boot.merge(homology_boot, on="bootstrap", validate="one_to_one")
        delta = paired["learned_ap"] - paired["homology_ap"]
        rows.append(
            {
                "category": category,
                "learned_method": learned["method"],
                "learned_ap": learned["macro_ap"],
                "learned_ci_low": learned["ci_low"],
                "learned_ci_high": learned["ci_high"],
                "homology_method": homology["method"],
                "homology_ap": homology["macro_ap"],
                "homology_ci_low": homology["ci_low"],
                "homology_ci_high": homology["ci_high"],
                "delta_ap": learned["macro_ap"] - homology["macro_ap"],
                "delta_ci_low": float(delta.quantile(0.025)),
                "delta_ci_high": float(delta.quantile(0.975)),
            }
        )
    return pd.DataFrame(rows)


def paired_method_deltas(summary: pd.DataFrame, distribution: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired bootstrap differences for every learned--homology pair."""
    rows = []
    for category in ["Overall", *CATEGORY_ORDER]:
        point = summary.loc[summary["category"].eq(category)].set_index("method")
        boot = distribution.loc[distribution["category"].eq(category)].pivot(
            index="bootstrap", columns="method", values="macro_ap"
        )
        for learned in [method for method in METHOD_ORDER if METHOD_GROUP[method] == "learned"]:
            for homology in [method for method in METHOD_ORDER if METHOD_GROUP[method] == "homology"]:
                delta = boot[learned] - boot[homology]
                rows.append(
                    {
                        "category": category,
                        "learned_method": learned,
                        "homology_method": homology,
                        "delta_ap": float(point.loc[learned, "macro_ap"] - point.loc[homology, "macro_ap"]),
                        "delta_ci_low": float(delta.quantile(0.025)),
                        "delta_ci_high": float(delta.quantile(0.975)),
                    }
                )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = {name: load_learned(path) for name, path in LEARNED_RUNS.items()}
    raw.update({name: load_homology(path) for name, path in HOMOLOGY_RUNS.items()})
    ids, folds, labels, y_true, scores = align_predictions(raw)
    category_indices = load_categories(labels)

    full_indices = np.arange(len(ids))
    point_rows = metric_rows(-1, full_indices, folds, y_true, scores, category_indices)
    point = pd.DataFrame(point_rows).drop(columns="bootstrap")

    seed_sequence = np.random.SeedSequence(args.seed)
    child_seeds = seed_sequence.spawn(args.n_bootstrap)
    fold_indices = [np.flatnonzero(folds == fold) for fold in range(5)]
    sampled_indices = []
    for seed in child_seeds:
        rng = np.random.default_rng(seed)
        sampled_indices.append(
            np.concatenate([rng.choice(index, size=len(index), replace=True) for index in fold_indices])
        )
    nested = Parallel(n_jobs=args.jobs, verbose=10, max_nbytes="10M")(
        delayed(metric_rows)(i, indices, folds, y_true, scores, category_indices)
        for i, indices in enumerate(sampled_indices)
    )
    distribution = pd.DataFrame([row for group in nested for row in group])
    summary = summarize(distribution, point)
    best = best_category_comparisons(summary, distribution)
    deltas = paired_method_deltas(summary, distribution)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    distribution.to_csv(OUT_DIR / "bootstrap_distribution.csv.gz", index=False)
    summary.to_csv(OUT_DIR / "bootstrap_summary.csv", index=False)
    best.to_csv(OUT_DIR / "category_best_comparison.csv", index=False)
    deltas.to_csv(OUT_DIR / "paired_method_deltas.csv", index=False)
    pd.DataFrame({"cluster_id": ids}).to_csv(OUT_DIR / "matched_cluster_ids.csv", index=False)
    manifest = {
        "n_bootstrap": args.n_bootstrap,
        "random_seed": args.seed,
        "n_matched_clusters": len(ids),
        "n_labels": len(labels),
        "learned_predictions": "AP calculated for each seed 42--51 and fold, then averaged",
        "bootstrap_unit": "held-out protein cluster, resampled with replacement within each fold",
        "paired_resamples": True,
        "homology_score_definition": {
            "BLASTP": "BLASTP bit score",
            "HHsearch": "score in column 12 of HHsearch 12-column BLAST-tab output",
            "transfer": "filter at E-value <= 1e-3, rank by score, retain top five training-fold hits, and take the maximum score per GO term",
        },
        "learned_runs": {name: str(path) for name, path in LEARNED_RUNS.items()},
        "homology_runs": {name: str(path) for name, path in HOMOLOGY_RUNS.items()},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.loc[summary["category"].eq("Overall")].to_string(index=False))
    print(f"Wrote bootstrap results to {OUT_DIR}")


if __name__ == "__main__":
    main()
