#!/usr/bin/env python3
"""Run top-5 BLASTP transfer on the exact folds used by the embedding benchmark."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


RELEASE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = RELEASE_ROOT / "data_release/benchmark_cohorts/matched_cluster_summary.tsv.gz"
DEFAULT_FASTA = (
    RELEASE_ROOT
    / "data_release/benchmark_cohorts/mmseqs_unsliced_clusters/id0.5/vertebrate_representatives.fasta"
)
DEFAULT_LABELS = RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both.tsv"
DEFAULT_OUTPUT = RELEASE_ROOT / "outputs/recomputed_homology/blastp"


def parse_fasta(path: Path, wanted: set[str]) -> dict[str, str]:
    sequences: dict[str, str] = {}
    current = None
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if current in wanted:
                    sequences[current] = "".join(chunks)
                current = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
    if current in wanted:
        sequences[current] = "".join(chunks)
    missing = sorted(wanted - sequences.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} representative sequences; examples={missing[:10]}")
    return sequences


def write_fasta(path: Path, ids: list[str], sequences: dict[str, str]) -> None:
    with path.open("w") as handle:
        for cluster_id in ids:
            sequence = sequences[cluster_id]
            handle.write(f">{cluster_id}\n")
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def parse_keywords(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def normalize_blast_id(value: object) -> str:
    text = str(value)
    parts = text.split("|")
    if len(parts) >= 3 and parts[0] in {"sp", "tr"}:
        return parts[1]
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--representatives-fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--label-allowlist", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evalue", type=float, default=1e-3)
    parser.add_argument("--max-hits", type=int, default=5)
    parser.add_argument("--threads", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = pd.read_csv(args.metadata, sep="\t")
    metadata["cluster_id"] = metadata["cluster_id"].astype(str)
    metadata["cv_fold"] = metadata["cv_fold"].astype(int)
    ids = metadata["cluster_id"].tolist()
    sequences = parse_fasta(args.representatives_fasta, set(ids))

    label_table = pd.read_csv(args.label_allowlist, sep="\t")
    label_column = next(column for column in ["label", "go_term", "term"] if column in label_table)
    labels = label_table[label_column].dropna().astype(str).str.strip().tolist()
    label_to_index = {label: i for i, label in enumerate(labels)}
    annotations = {
        row.cluster_id: [label for label in parse_keywords(row.go_names) if label in label_to_index]
        for row in metadata.itertuples(index=False)
    }
    makeblastdb = str(Path(sys.executable).with_name("makeblastdb"))
    blastp = str(Path(sys.executable).with_name("blastp"))

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "labels.txt").write_text("\n".join(labels) + "\n")
    fold_metrics = []
    for fold in range(5):
        fold_dir = args.output_dir / f"fold_{fold}"
        fold_dir.mkdir()
        train_ids = metadata.loc[metadata["cv_fold"].ne(fold), "cluster_id"].tolist()
        test_ids = metadata.loc[metadata["cv_fold"].eq(fold), "cluster_id"].tolist()
        train_fasta = fold_dir / "train.fasta"
        test_fasta = fold_dir / "test.fasta"
        db = fold_dir / "db"
        hits_path = fold_dir / "hits.tsv"
        write_fasta(train_fasta, train_ids, sequences)
        write_fasta(test_fasta, test_ids, sequences)
        subprocess.run(
            [makeblastdb, "-in", str(train_fasta), "-dbtype", "prot", "-parse_seqids", "-out", str(db)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                blastp, "-query", str(test_fasta), "-db", str(db),
                "-evalue", str(args.evalue), "-num_threads", str(args.threads),
                "-max_target_seqs", str(args.max_hits),
                "-outfmt", "6 qseqid sseqid evalue bitscore", "-out", str(hits_path),
            ],
            check=True,
        )

        y_true = np.zeros((len(test_ids), len(labels)), dtype=np.int8)
        y_score = np.zeros((len(test_ids), len(labels)), dtype=np.float32)
        row_lookup = {cluster_id: i for i, cluster_id in enumerate(test_ids)}
        for cluster_id, row_index in row_lookup.items():
            for label in annotations[cluster_id]:
                y_true[row_index, label_to_index[label]] = 1
        if hits_path.stat().st_size:
            hits = pd.read_csv(hits_path, sep="\t", names=["query", "target", "evalue", "score"])
            for hit in hits.itertuples(index=False):
                query = normalize_blast_id(hit.query)
                target = normalize_blast_id(hit.target)
                row_index = row_lookup[query]
                for label in annotations[target]:
                    column = label_to_index[label]
                    y_score[row_index, column] = max(y_score[row_index, column], float(hit.score))
        np.save(fold_dir / "y_true.npy", y_true)
        np.save(fold_dir / "y_score.npy", y_score)
        pd.DataFrame({"cluster_id": test_ids}).to_csv(fold_dir / "test_index.csv", index=False)
        per_label_ap = average_precision_score(y_true, y_score, average=None)
        fold_metrics.append({"fold": fold, "macro_ap": float(np.mean(per_label_ap)), "n_test": len(test_ids)})
        for path in [train_fasta, test_fasta, hits_path]:
            path.unlink()
        for path in fold_dir.glob("db.*"):
            path.unlink()
        print(f"fold={fold} n={len(test_ids)} macro_ap={np.mean(per_label_ap):.6f}", flush=True)
    metrics = pd.DataFrame(fold_metrics)
    metrics.to_csv(args.output_dir / "metrics_per_fold.csv", index=False)
    print(f"mean_macro_ap={metrics['macro_ap'].mean():.6f}")


if __name__ == "__main__":
    main()
