#!/usr/bin/env python3
"""Paired cluster-level randomization tests for the homology comparison.

The complete 89-label score vectors of OpenFold and a homology baseline are
randomly exchanged within held-out clusters.  Exchanges are shared across the
ten OpenFold seeds, folds are preserved, and the primary mean fold/seed macro
AP statistic is recomputed after every permutation.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from homology_bootstrap import (
    HOMOLOGY_RUNS,
    LEARNED_RUNS,
    OUT_DIR,
    align_predictions,
    load_homology,
    load_learned,
)


COMPARISONS = ["BLASTP", "HHsearch"]


def macro_ap_by_seed_fold(y_true: np.ndarray, scores: np.ndarray, folds: np.ndarray) -> float:
    """Return the benchmark statistic averaged across seeds, folds and labels."""
    values = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No positive class found")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for seed_scores in scores:
            for fold in range(5):
                index = folds == fold
                # folds with no positive example for a term are skipped, not scored 0
                has_positive = y_true[index].sum(axis=0) > 0
                fold_ap = average_precision_score(y_true[index], seed_scores[index], average=None)
                values.append(np.where(has_positive, fold_ap, np.nan))
        return float(np.nanmean(values))


def permuted_deltas(
    seed: np.random.SeedSequence,
    folds: np.ndarray,
    y_true: np.ndarray,
    openfold: np.ndarray,
    homology_scores: dict[str, np.ndarray],
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    exchange = rng.integers(0, 2, size=len(folds), dtype=np.int8).astype(bool)
    exchange = exchange[None, :, None]
    result = {}
    for baseline, baseline_scores in homology_scores.items():
        reference = np.broadcast_to(baseline_scores, openfold.shape)
        permuted_openfold = np.where(exchange, reference, openfold)
        permuted_baseline = np.where(exchange, openfold, reference)
        result[baseline] = (
            macro_ap_by_seed_fold(y_true, permuted_openfold, folds)
            - macro_ap_by_seed_fold(y_true, permuted_baseline, folds)
        )
    return result


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-adjust p-values while preserving their original order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_permutations < 1:
        raise ValueError("n-permutations must be positive")

    # Load the complete matched set so alignment uses the same cohort and label
    # order as the bootstrap analysis.
    raw = {name: load_learned(path) for name, path in LEARNED_RUNS.items()}
    raw.update({name: load_homology(path) for name, path in HOMOLOGY_RUNS.items()})
    ids, folds, labels, y_true, scores = align_predictions(raw)
    if len(ids) != 8_487 or len(labels) != 89:
        raise ValueError(f"Expected 8,487 clusters and 89 labels, found {len(ids)} and {len(labels)}")

    openfold = scores["OpenFold"]
    homology_scores = {name: scores[name] for name in COMPARISONS}
    observed_openfold = macro_ap_by_seed_fold(y_true, openfold, folds)
    observed = {
        name: observed_openfold - macro_ap_by_seed_fold(y_true, value, folds)
        for name, value in homology_scores.items()
    }

    seeds = np.random.SeedSequence(args.seed).spawn(args.n_permutations)
    null_results = Parallel(n_jobs=args.jobs, verbose=10, max_nbytes="10M")(
        delayed(permuted_deltas)(seed, folds, y_true, openfold, homology_scores)
        for seed in seeds
    )
    distribution = pd.DataFrame(null_results)
    distribution.index.name = "permutation"

    rows = []
    for baseline in COMPARISONS:
        null = distribution[baseline].to_numpy()
        one_sided = (1 + np.count_nonzero(null >= observed[baseline])) / (args.n_permutations + 1)
        two_sided = (1 + np.count_nonzero(np.abs(null) >= abs(observed[baseline]))) / (
            args.n_permutations + 1
        )
        rows.append(
            {
                "learned_method": "OpenFold",
                "homology_method": baseline,
                "observed_delta_ap": observed[baseline],
                "n_permutations": args.n_permutations,
                "null_mean": float(np.mean(null)),
                "null_sd": float(np.std(null, ddof=1)),
                "p_one_sided": one_sided,
                "p_two_sided": two_sided,
            }
        )
    summary = pd.DataFrame(rows)
    summary["p_two_sided_holm"] = holm_adjust(summary["p_two_sided"].tolist())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    distribution.rename(columns={name: f"openfold_minus_{name.lower()}" for name in COMPARISONS}).to_csv(
        args.output_dir / "randomization_null_distribution.csv.gz"
    )
    summary.to_csv(args.output_dir / "paired_randomization_tests.csv", index=False)
    pd.DataFrame(
        {
            "parameter": [
                "random_seed",
                "n_permutations",
                "n_clusters",
                "n_labels",
                "exchange_unit",
                "fold_handling",
                "seed_handling",
                "p_value_correction",
            ],
            "value": [
                args.seed,
                args.n_permutations,
                len(ids),
                len(labels),
                "held-out cluster (all 89 prediction scores exchanged together)",
                "original folds preserved",
                "same cluster exchange applied to all 10 OpenFold seeds",
                "Holm correction across BLASTP and HHsearch comparisons",
            ],
        }
    ).to_csv(args.output_dir / "randomization_test_manifest.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Wrote randomization-test results to {args.output_dir}")


if __name__ == "__main__":
    main()
