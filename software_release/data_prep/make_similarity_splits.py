#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import io
import logging
import random
import subprocess
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


RELEASE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = (
    RELEASE_ROOT
    / "data_release/benchmark_cohorts/mmseqs_unsliced_clusters/id0.5/vertebrate_cluster_summary.tsv.gz"
)
# Per-cluster member archives (~93 GB, 15,193 tarballs). Not part of the release;
# see external/README.md. Pass --tree-dir to point at a local copy.
DEFAULT_TREE_DIR = RELEASE_ROOT / "external/cluster_trees/id0.5"
# The paper's 0.5% allowlist. The 1% file this previously defaulted to is a wider,
# superseded cut.
DEFAULT_GO_TERMS = (
    RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv"
)
DEFAULT_OUTPUT = RELEASE_ROOT / "outputs/splits/vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz"
DEFAULT_AUDIT_OUTPUT = RELEASE_ROOT / "outputs/splits/vertebrate_cluster_summary_go_terms_similarity_split_cv_raw_train_test_audit.tsv.gz"
DEFAULT_WORK_DIR = RELEASE_ROOT / "outputs/splits/go_terms_similarity_cv_mmseqs"


@dataclass(frozen=True)
class ClusterRow:
    cluster_id: str
    row: dict[str, str]
    go_terms: list[str]
    go_terms_str: str


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def run_cmd(cmd: list[str]) -> None:
    logging.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if result.stdout:
            logging.error("STDOUT:\n%s", result.stdout.strip())
        if result.stderr:
            logging.error("STDERR:\n%s", result.stderr.strip())
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    if result.stdout.strip():
        logging.debug(result.stdout.strip())
    if result.stderr.strip():
        logging.debug(result.stderr.strip())


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path, "rt")


def parse_list(x: object) -> list[str]:
    if x is None:
        return []
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return []
    return [part.strip() for part in s.split(";") if part.strip()]


def join_list(values: Iterable[str]) -> str:
    return ";".join(v for v in values if v)


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 1.0
    return numerator / denominator


def cluster_archive_path(tree_dir: Path, cluster_id: str) -> Path | None:
    candidates = [
        tree_dir / f"{cluster_id}.tar.gz",
        tree_dir / cluster_id,
        tree_dir / f"{cluster_id}.tar",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def fasta_records_from_handle(handle: Iterator[str]) -> Iterator[tuple[str, str]]:
    header = None
    seq_lines: list[str] = []

    for raw in handle:
        line = raw.rstrip("\n")
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(seq_lines)
            header = line[1:].split(None, 1)[0].strip()
            seq_lines = []
        else:
            seq_lines.append(line.strip())

    if header is not None:
        yield header, "".join(seq_lines)


def read_fasta_records_from_path(path: Path) -> Iterator[tuple[str, str]]:
    with open_text(path) as handle:
        yield from fasta_records_from_handle(handle)


def read_fasta_records_from_tar(archive: Path) -> Iterator[tuple[str, str]]:
    with tarfile.open(archive, "r:*") as tar:
        member = None
        for candidate in tar.getmembers():
            if candidate.isfile() and candidate.name.endswith(".faa"):
                member = candidate
                break
        if member is None:
            raise ValueError(f"No .faa file found in {archive}")
        extracted = tar.extractfile(member)
        if extracted is None:
            raise ValueError(f"Could not extract {member.name} from {archive}")
        with io.TextIOWrapper(extracted, encoding="utf-8") as handle:
            yield from fasta_records_from_handle(handle)


def iter_cluster_members(tree_dir: Path, cluster_id: str) -> Iterator[tuple[str, str]]:
    archive = cluster_archive_path(tree_dir, cluster_id)
    if archive is None:
        raise FileNotFoundError(f"No archive or directory found for cluster {cluster_id}")

    if archive.is_dir():
        faa_candidates = sorted(list(archive.rglob("*.faa")))
        if not faa_candidates:
            raise FileNotFoundError(f"No .faa file found under {archive}")
        yield from read_fasta_records_from_path(faa_candidates[0])
    else:
        yield from read_fasta_records_from_tar(archive)


def load_go_labels(go_terms_path: Path) -> set[str]:
    with open_text(go_terms_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        # The notebook expected a "label" column; every allowlist on disk calls
        # it "go_term".
        label_col = "label" if "label" in fields else "go_term"
        if label_col not in fields:
            raise ValueError(
                f"Expected column 'go_term' or 'label' in {go_terms_path}"
            )
        labels = set()
        for row in reader:
            label = (row.get(label_col) or "").strip()
            if label:
                labels.add(label)
    return labels


def load_summary(
    summary_path: Path,
    label_col: str,
    selected_terms: set[str],
) -> list[ClusterRow]:
    rows: list[ClusterRow] = []
    with open_text(summary_path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if "cluster_id" not in (reader.fieldnames or []):
            raise ValueError("Summary must contain 'cluster_id'")
        if label_col not in (reader.fieldnames or []):
            raise ValueError(f"Summary must contain {label_col!r}")

        for row in reader:
            cluster_id = (row.get("cluster_id") or "").strip()
            if not cluster_id:
                continue
            go_terms = [x for x in parse_list(row.get(label_col)) if x in selected_terms]
            if not go_terms:
                continue
            rows.append(
                ClusterRow(
                    cluster_id=cluster_id,
                    row=row,
                    go_terms=go_terms,
                    go_terms_str=join_list(go_terms),
                )
            )
    return rows


def write_member_fasta_and_map(
    tree_dir: Path,
    cluster_rows: list[ClusterRow],
    fasta_path: Path,
    map_path: Path,
) -> tuple[list[str], dict[str, str]]:
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.parent.mkdir(parents=True, exist_ok=True)

    kept_cluster_ids: list[str] = []
    member_to_cluster: dict[str, str] = {}
    missing: list[str] = []

    with open(fasta_path, "wt") as fasta_out, open(map_path, "wt", newline="") as map_out:
        writer = csv.writer(map_out, delimiter="\t")
        writer.writerow(["member_id", "cluster_id"])

        for cluster in cluster_rows:
            try:
                members = list(iter_cluster_members(tree_dir, cluster.cluster_id))
            except FileNotFoundError:
                missing.append(cluster.cluster_id)
                continue

            if not members:
                missing.append(cluster.cluster_id)
                continue

            kept_cluster_ids.append(cluster.cluster_id)
            for member_id, seq in members:
                if member_id in member_to_cluster and member_to_cluster[member_id] != cluster.cluster_id:
                    raise RuntimeError(
                        f"Duplicate member ID {member_id} found in clusters "
                        f"{member_to_cluster[member_id]} and {cluster.cluster_id}"
                    )
                member_to_cluster[member_id] = cluster.cluster_id
                fasta_out.write(f">{member_id}\n{seq}\n")
                writer.writerow([member_id, cluster.cluster_id])

    if missing:
        logging.warning("Dropping %d clusters with no tree archive or no sequences", len(missing))
        logging.info("Missing clusters: %s", ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))

    return kept_cluster_ids, member_to_cluster


def mmseqs_db_complete(prefix: Path) -> bool:
    required = [
        Path(f"{prefix}.dbtype"),
        Path(f"{prefix}.index"),
        Path(f"{prefix}.lookup"),
        Path(f"{prefix}.source"),
    ]
    return all(p.exists() for p in required)


def run_mmseqs_cluster(
    members_fasta: Path,
    work_dir: Path,
    min_seq_id: float,
    coverage: float,
    cov_mode: int,
    threads: int,
    force: bool,
) -> Path:
    db = work_dir / "members_db"
    cluster_db = work_dir / "members_cluster_db"
    tmp = work_dir / "tmp"
    tsv = work_dir / "members_cluster.tsv"

    if tsv.exists() and tsv.stat().st_size > 0 and not force:
        logging.info("Using existing MMseqs cluster TSV: %s", tsv)
        return tsv

    tmp.mkdir(parents=True, exist_ok=True)
    if not mmseqs_db_complete(db):
        run_cmd(["mmseqs", "createdb", str(members_fasta), str(db), "--threads", str(threads)])

    run_cmd(
        [
            "mmseqs",
            "cluster",
            str(db),
            str(cluster_db),
            str(tmp),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
            "--cov-mode",
            str(cov_mode),
            "--cluster-mode",
            "2",
            "--threads",
            str(threads),
        ]
    )

    run_cmd(["mmseqs", "createtsv", str(db), str(db), str(cluster_db), str(tsv)])
    return tsv


def load_member_components(
    member_cluster_tsv: Path,
    member_to_cluster: dict[str, str],
    uf: UnionFind,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    component_to_clusters: dict[str, set[str]] = defaultdict(set)
    cluster_to_components: dict[str, set[str]] = defaultdict(set)

    with open(member_cluster_tsv, "rt") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                continue
            rep_id, member_id = row[0].strip(), row[1].strip()
            if not rep_id or not member_id:
                continue
            cluster_id = member_to_cluster.get(member_id)
            if cluster_id is None:
                continue

            cluster_node = f"cluster::{cluster_id}"
            component_node = f"component::{rep_id}"
            uf.union(cluster_node, component_node)
            component_to_clusters[rep_id].add(cluster_id)
            cluster_to_components[cluster_id].add(rep_id)

    return component_to_clusters, cluster_to_components


def build_similarity_groups(
    cluster_rows: list[ClusterRow],
    component_to_clusters: dict[str, set[str]],
    uf: UnionFind,
) -> tuple[list[dict], dict[str, dict]]:
    groups_by_root: dict[str, list[str]] = defaultdict(list)
    for cluster in cluster_rows:
        root = uf.find(f"cluster::{cluster.cluster_id}")
        groups_by_root[root].append(cluster.cluster_id)

    group_defs: list[dict] = []
    cluster_to_group: dict[str, dict] = {}

    for root, cluster_ids in groups_by_root.items():
        cluster_ids = sorted(cluster_ids)
        group_defs.append(
            {
                "root": root,
                "cluster_ids": cluster_ids,
                "size": len(cluster_ids),
                "anchor": cluster_ids[0],
                "label_counts": None,
            }
        )

    group_defs.sort(key=lambda g: (-g["size"], g["anchor"]))

    for idx, group in enumerate(group_defs):
        group["similarity_group"] = f"group_{idx:05d}"
        for cluster_id in group["cluster_ids"]:
            cluster_to_group[cluster_id] = group

    return group_defs, cluster_to_group


def score_folds(
    fold_counts: list[list[float]],
    fold_sizes: list[float],
    target_counts: list[float],
    target_size: float,
) -> float:
    label_score = 0.0
    for f in range(len(fold_counts)):
        for j, target in enumerate(target_counts):
            if target <= 0:
                continue
            ratio = safe_ratio(fold_counts[f][j], target)
            label_score += (ratio - 1.0) ** 2

    size_score = 0.0
    if target_size > 0:
        for size in fold_sizes:
            size_score += (safe_ratio(size, target_size) - 1.0) ** 2

    return label_score + 100.0 * size_score


def compute_fold_assignment(
    cluster_rows: list[ClusterRow],
    cluster_to_group: dict[str, dict],
    labels: list[str],
    n_folds: int,
    n_restarts: int,
    max_local_passes: int,
) -> tuple[dict[str, int], list[dict], float]:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cluster_by_id = {row.cluster_id: row for row in cluster_rows}

    groups: list[dict] = []
    for group in sorted({id(v): v for v in cluster_to_group.values()}.values(), key=lambda g: g["similarity_group"]):
        counts = [0.0 for _ in labels]
        for cluster_id in group["cluster_ids"]:
            cluster = cluster_by_id[cluster_id]
            for term in cluster.go_terms:
                counts[label_to_idx[term]] += 1.0
        group["label_counts"] = counts
        groups.append(group)

    total_counts = [0.0 for _ in labels]
    for group in groups:
        for i, count in enumerate(group["label_counts"]):
            total_counts[i] += count

    target_counts = [count / n_folds for count in total_counts]
    target_size = len(cluster_rows) / float(n_folds)

    logging.info("Similarity groups: %d", len(groups))
    logging.info("Target fold size: %.1f", target_size)
    logging.info("Largest similarity groups:")
    for group in sorted(groups, key=lambda g: g["size"], reverse=True)[:15]:
        logging.info("  %s: %d clusters", group["similarity_group"], group["size"])

    order = sorted(
        range(len(groups)),
        key=lambda i: (
            groups[i]["size"],
            sum(1 for x in groups[i]["label_counts"] if x > 0),
            sum(groups[i]["label_counts"]),
        ),
        reverse=True,
    )

    rng = random.Random(42)

    def greedy(ordering: list[int]):
        solution = [-1 for _ in groups]
        fold_counts = [[0.0 for _ in labels] for _ in range(n_folds)]
        fold_sizes = [0.0 for _ in range(n_folds)]

        for gi in ordering:
            group = groups[gi]
            best_fold = 0
            best_score = float("inf")

            for fold in range(n_folds):
                for j, value in enumerate(group["label_counts"]):
                    fold_counts[fold][j] += value
                fold_sizes[fold] += group["size"]

                s = score_folds(fold_counts, fold_sizes, target_counts, target_size)

                for j, value in enumerate(group["label_counts"]):
                    fold_counts[fold][j] -= value
                fold_sizes[fold] -= group["size"]

                if s < best_score:
                    best_score = s
                    best_fold = fold

            solution[gi] = best_fold
            for j, value in enumerate(group["label_counts"]):
                fold_counts[best_fold][j] += value
            fold_sizes[best_fold] += group["size"]

        return solution, fold_counts, fold_sizes

    def local_search(solution: list[int], fold_counts: list[list[float]], fold_sizes: list[float]):
        current = score_folds(fold_counts, fold_sizes, target_counts, target_size)

        for _ in range(max_local_passes):
            improved = False
            for gi in rng.sample(range(len(groups)), k=len(groups)):
                group = groups[gi]
                old_fold = solution[gi]
                best_fold = old_fold
                best_score = current

                for new_fold in range(n_folds):
                    if new_fold == old_fold:
                        continue

                    for j, value in enumerate(group["label_counts"]):
                        fold_counts[old_fold][j] -= value
                        fold_counts[new_fold][j] += value
                    fold_sizes[old_fold] -= group["size"]
                    fold_sizes[new_fold] += group["size"]

                    s = score_folds(fold_counts, fold_sizes, target_counts, target_size)

                    for j, value in enumerate(group["label_counts"]):
                        fold_counts[new_fold][j] -= value
                        fold_counts[old_fold][j] += value
                    fold_sizes[new_fold] -= group["size"]
                    fold_sizes[old_fold] += group["size"]

                    if s < best_score:
                        best_score = s
                        best_fold = new_fold

                if best_fold != old_fold:
                    for j, value in enumerate(group["label_counts"]):
                        fold_counts[old_fold][j] -= value
                        fold_counts[best_fold][j] += value
                    fold_sizes[old_fold] -= group["size"]
                    fold_sizes[best_fold] += group["size"]
                    solution[gi] = best_fold
                    current = best_score
                    improved = True

            if not improved:
                break

        return solution, fold_counts, fold_sizes, current

    best_score = float("inf")
    best_solution: list[int] | None = None

    for _ in range(n_restarts):
        ordering = order.copy()
        swap_n = max(1, int(0.10 * len(ordering)))
        swap_idx = rng.sample(range(len(ordering)), k=swap_n)
        shuffled = [ordering[i] for i in swap_idx]
        rng.shuffle(shuffled)
        for j, idx in enumerate(swap_idx):
            ordering[idx] = shuffled[j]

        solution, fold_counts, fold_sizes = greedy(ordering)
        solution, fold_counts, fold_sizes, s = local_search(solution, fold_counts, fold_sizes)

        if s < best_score:
            best_score = s
            best_solution = solution.copy()

    if best_solution is None:
        raise RuntimeError("Could not find a fold assignment")

    logging.info("Best fold score: %.4f", best_score)

    cluster_to_fold: dict[str, int] = {}
    for group_index, group in enumerate(groups):
        fold = best_solution[group_index]
        for cluster_id in group["cluster_ids"]:
            cluster_to_fold[cluster_id] = fold

    return cluster_to_fold, groups, best_score


def audit_raw_train_test_similarity(
    member_cluster_tsv: Path,
    member_to_cluster: dict[str, str],
    cluster_to_fold: dict[str, int],
    audit_output: Path,
) -> int:
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    violations: dict[str, dict] = {}

    with open(member_cluster_tsv, "rt") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                continue
            rep_id, member_id = row[0].strip(), row[1].strip()
            cluster_id = member_to_cluster.get(member_id)
            if cluster_id is None:
                continue
            fold = cluster_to_fold.get(cluster_id)
            if fold is None:
                continue

            entry = violations.setdefault(
                rep_id,
                {
                    "component_rep": rep_id,
                    "clusters": set(),
                    "folds": set(),
                },
            )
            entry["clusters"].add(cluster_id)
            entry["folds"].add(fold)

    rows = []
    for entry in violations.values():
        folds = sorted(entry["folds"])
        if len(folds) > 1:
            rows.append(
                {
                    "component_rep": entry["component_rep"],
                    "n_clusters": len(entry["clusters"]),
                    "n_folds": len(folds),
                    "folds": ";".join(str(f) for f in folds),
                    "clusters": ";".join(sorted(entry["clusters"])),
                }
            )

    with gzip.open(audit_output, "wt", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=["component_rep", "n_clusters", "n_folds", "folds", "clusters"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    if rows:
        logging.error("Raw train-test similarity audit found %d leaking components", len(rows))
        for row in rows[:20]:
            logging.error(
                "  component %s touches folds %s via clusters %s",
                row["component_rep"],
                row["folds"],
                row["clusters"],
            )
        raise RuntimeError("Raw train-test similarity leakage detected")

    logging.info("Raw train-test similarity audit: no leaking components")
    return 0


def write_output(
    output_path: Path,
    cluster_rows: list[ClusterRow],
    cluster_to_group: dict[str, dict],
    cluster_to_fold: dict[str, int],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    original_fields = list(cluster_rows[0].row.keys()) if cluster_rows else []
    extra_fields = [
        "go_list",
        "go_strat",
        "similarity_group",
        "similarity_group_size",
        "cv_fold",
    ]

    with gzip.open(output_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=original_fields + extra_fields)
        writer.writeheader()

        for cluster in cluster_rows:
            group = cluster_to_group[cluster.cluster_id]
            row = dict(cluster.row)
            row["go_list"] = join_list(parse_list(cluster.row.get("go_names", "")))
            row["go_strat"] = cluster.go_terms_str
            row["similarity_group"] = group["similarity_group"]
            row["similarity_group_size"] = group["size"]
            row["cv_fold"] = cluster_to_fold[cluster.cluster_id]
            writer.writerow(row)


def log_fold_summary(output_rows: list[ClusterRow], cluster_to_fold: dict[str, int], cluster_to_group: dict[str, dict], n_folds: int) -> None:
    fold_sizes = defaultdict(int)
    fold_group_counts = defaultdict(set)
    fold_terms = defaultdict(list)

    for cluster in output_rows:
        fold = cluster_to_fold[cluster.cluster_id]
        fold_sizes[fold] += 1
        fold_group_counts[fold].add(cluster_to_group[cluster.cluster_id]["similarity_group"])
        fold_terms[fold].extend(cluster.go_terms)

    logging.info("Fold sizes:\n%s", "\n".join(f"  fold {f}: {fold_sizes[f]}" for f in range(n_folds)))
    logging.info(
        "Similarity groups per fold:\n%s",
        "\n".join(f"  fold {f}: {len(fold_group_counts[f])}" for f in range(n_folds)),
    )
    logging.info("Top GO labels per fold:")
    for f in range(n_folds):
        counts = defaultdict(int)
        for term in fold_terms[f]:
            counts[term] += 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        logging.info("  fold %d: %s", f, ", ".join(f"{term}={count}" for term, count in top))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make similarity-aware CV splits for UniProt clusters.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--tree-dir", type=Path, default=DEFAULT_TREE_DIR)
    parser.add_argument("--go-terms", type=Path, default=DEFAULT_GO_TERMS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--label-col", default="go_names")
    parser.add_argument("--n-folds", type=int, default=5)
    # 0.5 matches the release's default --summary (id0.5). The id0.3 cohort was
    # built by rerunning with --min-seq-id 0.3 against the id0.3 summary.
    parser.add_argument("--min-seq-id", type=float, default=0.5)
    parser.add_argument("--coverage", type=float, default=0.5)
    parser.add_argument("--cov-mode", type=int, default=0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--n-restarts", type=int, default=50)
    parser.add_argument("--max-local-passes", type=int, default=30)
    parser.add_argument("--force-mmseqs", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    args.work_dir.mkdir(parents=True, exist_ok=True)

    selected_terms = load_go_labels(args.go_terms)
    logging.info("Selected GO labels: %d", len(selected_terms))

    cluster_rows = load_summary(args.summary, args.label_col, selected_terms)
    with open_text(args.summary) as handle:
        input_clusters = sum(1 for _ in csv.reader(handle, delimiter="\t")) - 1
    logging.info("Input clusters: %d", input_clusters)
    logging.info("GO-labelled benchmark clusters: %d", len(cluster_rows))

    members_fasta = args.work_dir / "benchmark_members.fasta"
    member_map = args.work_dir / "benchmark_members_map.tsv"
    kept_cluster_ids, member_to_cluster = write_member_fasta_and_map(
        tree_dir=args.tree_dir,
        cluster_rows=cluster_rows,
        fasta_path=members_fasta,
        map_path=member_map,
    )

    kept_cluster_ids_set = set(kept_cluster_ids)
    cluster_rows = [row for row in cluster_rows if row.cluster_id in kept_cluster_ids_set]
    logging.info("Clusters with available tree archives: %d", len(cluster_rows))

    member_cluster_tsv = run_mmseqs_cluster(
        members_fasta=members_fasta,
        work_dir=args.work_dir,
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        cov_mode=args.cov_mode,
        threads=args.threads,
        force=args.force_mmseqs,
    )

    uf = UnionFind()
    for cluster in cluster_rows:
        uf.add(f"cluster::{cluster.cluster_id}")

    component_to_clusters, _cluster_to_components = load_member_components(
        member_cluster_tsv=member_cluster_tsv,
        member_to_cluster=member_to_cluster,
        uf=uf,
    )

    if not component_to_clusters:
        raise RuntimeError("No similarity components were constructed")

    group_defs, cluster_to_group = build_similarity_groups(
        cluster_rows=cluster_rows,
        component_to_clusters=component_to_clusters,
        uf=uf,
    )

    labels = sorted(selected_terms)
    cluster_to_fold, groups, best_score = compute_fold_assignment(
        cluster_rows=cluster_rows,
        cluster_to_group=cluster_to_group,
        labels=labels,
        n_folds=args.n_folds,
        n_restarts=args.n_restarts,
        max_local_passes=args.max_local_passes,
    )

    logging.info("Best fold score: %.4f", best_score)
    logging.info("Similarity groups: %d", len(groups))
    logging.info("Connected components per group are built from all members in %s", args.tree_dir)

    audit_raw_train_test_similarity(
        member_cluster_tsv=member_cluster_tsv,
        member_to_cluster=member_to_cluster,
        cluster_to_fold=cluster_to_fold,
        audit_output=args.audit_output,
    )

    write_output(
        output_path=args.output,
        cluster_rows=cluster_rows,
        cluster_to_group=cluster_to_group,
        cluster_to_fold=cluster_to_fold,
    )

    log_fold_summary(
        output_rows=cluster_rows,
        cluster_to_fold=cluster_to_fold,
        cluster_to_group=cluster_to_group,
        n_folds=args.n_folds,
    )

    logging.info("Saved split TSV: %s", args.output)
    logging.info("Saved audit TSV: %s", args.audit_output)


if __name__ == "__main__":
    main()
