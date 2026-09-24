#!/usr/bin/env python3
"""Build fold-matched HHsearch label-transfer predictions from BLAST-tab files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


RELEASE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = RELEASE_ROOT / "data_release/benchmark_cohorts/matched_cluster_summary.tsv.gz"
DEFAULT_BLASTTAB_DIR = RELEASE_ROOT / "external/hhsearch_blasttab"
DEFAULT_LABELS = RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both.tsv"
DEFAULT_OUTPUT = RELEASE_ROOT / "outputs/recomputed_homology/hhsearch_full"


def parse_keywords(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def iter_blasttab_hits(path: Path):
    """Yield target, E-value and score from HHsearch's 12-column BLAST-tab output."""
    with path.open(errors="ignore") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 12:
                raise ValueError(f"Malformed HHsearch BLAST-tab row in {path}: {line.rstrip()}")
            yield Path(parts[1]).stem, float(parts[10]), float(parts[11])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--blasttab-dir", type=Path, default=DEFAULT_BLASTTAB_DIR)
    parser.add_argument("--label-allowlist", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evalue", type=float, default=1e-3)
    parser.add_argument("--max-hits", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = pd.read_csv(args.metadata, sep="\t")
    metadata["cluster_id"] = metadata["cluster_id"].astype(str)
    metadata["cv_fold"] = metadata["cv_fold"].astype(int)
    label_table = pd.read_csv(args.label_allowlist, sep="\t")
    label_column = next(column for column in ["label", "go_term", "term"] if column in label_table)
    labels = label_table[label_column].dropna().astype(str).str.strip().tolist()
    label_to_index = {label: i for i, label in enumerate(labels)}

    ids = metadata["cluster_id"].tolist()
    id_set = set(ids)
    folds = dict(zip(metadata["cluster_id"], metadata["cv_fold"]))
    annotations = {
        row.cluster_id: [label for label in parse_keywords(row.go_names) if label in label_to_index]
        for row in metadata.itertuples(index=False)
    }
    missing = [
        cluster_id
        for cluster_id in ids
        if not (args.blasttab_dir / f"{cluster_id}.tsv").exists()
        or (args.blasttab_dir / f"{cluster_id}.tsv").stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} nonempty HHsearch BLAST-tab files; examples={missing[:10]}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "labels.txt").write_text("\n".join(labels) + "\n")
    fold_metrics = []
    for fold in range(5):
        test_ids = metadata.loc[metadata["cv_fold"].eq(fold), "cluster_id"].tolist()
        y_true = np.zeros((len(test_ids), len(labels)), dtype=np.int8)
        y_score = np.zeros((len(test_ids), len(labels)), dtype=np.float32)
        for row_index, query in enumerate(test_ids):
            for label in annotations[query]:
                y_true[row_index, label_to_index[label]] = 1
            eligible = [
                (target, score)
                for target, evalue, score in iter_blasttab_hits(args.blasttab_dir / f"{query}.tsv")
                if target != query
                and target in id_set
                and folds[target] != fold
                and evalue <= args.evalue
            ]
            eligible.sort(key=lambda item: item[1], reverse=True)
            for target, score in eligible[: args.max_hits]:
                for label in annotations[target]:
                    column = label_to_index[label]
                    y_score[row_index, column] = max(y_score[row_index, column], score)
        fold_dir = args.output_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        np.save(fold_dir / "y_true.npy", y_true)
        np.save(fold_dir / "y_score.npy", y_score)
        pd.DataFrame({"cluster_id": test_ids}).to_csv(fold_dir / "test_index.csv", index=False)
        per_label_ap = average_precision_score(y_true, y_score, average=None)
        fold_metrics.append({"fold": fold, "macro_ap": float(np.mean(per_label_ap)), "n_test": len(test_ids)})
        print(f"fold={fold} n={len(test_ids)} macro_ap={np.mean(per_label_ap):.6f}", flush=True)
    metrics = pd.DataFrame(fold_metrics)
    metrics.to_csv(args.output_dir / "metrics_per_fold.csv", index=False)
    print(f"mean_macro_ap={metrics['macro_ap'].mean():.6f}")


if __name__ == "__main__":
    main()
