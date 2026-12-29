#!/usr/bin/env python3
"""Create the common embedding cohort used for the homology bootstrap."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


RELEASE_ROOT = Path(__file__).resolve().parents[2]
# The paper's folds. The id0.5 split table under mmseqs_unsliced_clusters is a
# different, larger run (9,263 clusters) whose folds do not match the released
# predictions; it must not be used here.
DEFAULT_METADATA = RELEASE_ROOT / "data_release/benchmark_cohorts/matched_cluster_summary.tsv.gz"
LEARNED_ROOT = RELEASE_ROOT / "data_release/learned_benchmark_predictions"
LEARNED_RUNS = [
    LEARNED_ROOT / "esm2_mlp_h256_l2_e500_es0",
    LEARNED_ROOT / "prott5_mlp_h256_l2_e500_es0",
    LEARNED_ROOT / "esmfold_mlp_h256_l2_e200_es0",
    LEARNED_ROOT / "openfold_mlp_h256_l2_e200_es0",
]
DEFAULT_OUTPUT = RELEASE_ROOT / "outputs/homology_bootstrap/matched_cluster_summary.tsv.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def run_index(run: Path, seed: int) -> pd.DataFrame:
    frames = []
    for fold in range(5):
        index = pd.read_csv(run / f"seed{seed}/fold_{fold}/test_index.csv")
        index = index[["cluster_id"]].copy()
        index["cluster_id"] = index["cluster_id"].astype(str)
        index["cv_fold"] = fold
        frames.append(index)
    result = pd.concat(frames, ignore_index=True)
    if result["cluster_id"].duplicated().any():
        raise ValueError(f"Duplicate held-out IDs in {run}/seed{seed}")
    return result


def main() -> None:
    args = parse_args()
    metadata = pd.read_csv(args.metadata, sep="\t")
    metadata["cluster_id"] = metadata["cluster_id"].astype(str)
    metadata["cv_fold"] = metadata["cv_fold"].astype(int)
    metadata_folds = metadata.set_index("cluster_id")["cv_fold"]

    common_ids: set[str] | None = None
    for run in LEARNED_RUNS:
        for seed in range(42, 52):
            index = run_index(run, seed)
            expected = index["cluster_id"].map(metadata_folds)
            if expected.isna().any() or not expected.astype(int).equals(index["cv_fold"]):
                raise ValueError(f"Fold assignments do not match the source metadata in {run}/seed{seed}")
            ids = set(index["cluster_id"])
            common_ids = ids if common_ids is None else common_ids & ids

    cohort = metadata.loc[metadata["cluster_id"].isin(common_ids)].copy()
    cohort = cohort.sort_values(["cv_fold", "cluster_id"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(args.output, sep="\t", index=False, compression="gzip")
    counts = cohort["cv_fold"].value_counts().sort_index().to_dict()
    print(f"Wrote {len(cohort):,} clusters to {args.output}")
    print(f"Fold counts: {counts}")


if __name__ == "__main__":
    main()
