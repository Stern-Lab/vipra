#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${HERE}/../../.." && pwd)"
MMSEQS="${MMSEQS:-mmseqs}"
PYTHON="${PYTHON:-python}"

"$MMSEQS" version

run_search() {
    local setting="$1"
    local min_identity="$2"
    local dataset="cov0_id${min_identity}_cov0.7"
    local fasta="${RELEASE_ROOT}/data_release/benchmark_cohorts/mmseqs_unsliced_clusters/id${min_identity}/vertebrate_representatives.fasta"
    mkdir -p "${HERE}/raw" "${HERE}/tmp/${setting}"
    "$MMSEQS" easy-search "$fasta" "$fasta" \
        "${HERE}/raw/${setting}_alignments.tsv" "${HERE}/tmp/${setting}" \
        --min-seq-id "$min_identity" \
        -c 0 \
        --cov-mode 0 \
        -e 0.001 \
        -s 7.5 \
        --max-seqs 1000000 \
        --threads 16 \
        --format-mode 4 \
        --format-output query,target,pident,alnlen,qlen,tlen,qcov,tcov,evalue,bits,qstart,qend,tstart,tend
}

run_search id0.3 0.3
run_search id0.5 0.5

"$PYTHON" "${HERE}/analyze_coverage.py" --analysis-dir "$HERE"
