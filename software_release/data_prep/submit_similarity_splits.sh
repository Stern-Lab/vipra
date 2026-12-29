#!/usr/bin/env bash

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${HERE}/../.." && pwd)"
PYTHON="${PYTHON:-python}"
SCRIPT="${HERE}/make_similarity_splits.py"

# Cluster summaries ship with the release; the per-cluster member archives (~93 GB)
# do not. Set BASE to a local copy of the trees directory.
BASE="${BASE:?set BASE to the directory holding trees/unsliced and mmseqs/unsliced}"
OUTDIR="${BASE}/trees/unsliced"

# Site-specific; edit for your scheduler.
PARTITION="sternadi-pool"
ACCOUNT="sternadi-users_v2"
QOS="owner"
CPUS=16
MEM="128G"
TIME="7-00:00:00"

submit_dataset() {
    local dataset="$1"
    local min_seq_id="$2"
    local tree_dir="${OUTDIR}/cov0_id${dataset}_cov0.7"
    local summary="${BASE}/mmseqs/unsliced/cov0_id${dataset}_cov0.7/vertebrate_cluster_summary.tsv.gz"
    local output="${tree_dir}/vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz"
    local audit_output="${tree_dir}/vertebrate_cluster_summary_go_terms_similarity_split_cv_raw_train_test_audit.tsv.gz"
    local work_dir="${tree_dir}/go_terms_similarity_cv_mmseqs"
    local job_name="simsplit_${dataset}"
    local log_dir="${tree_dir}/logs"

    mkdir -p "$log_dir"

    sbatch \
        --job-name="$job_name" \
        --partition="$PARTITION" \
        --account="$ACCOUNT" \
        --qos="$QOS" \
        --cpus-per-task="$CPUS" \
        --mem="$MEM" \
        --time="$TIME" \
        --output="${log_dir}/${job_name}_%j.out" \
        --error="${log_dir}/${job_name}_%j.err" \
        --wrap="$PYTHON $SCRIPT \
            --summary $summary \
            --tree-dir $tree_dir \
            --output $output \
            --audit-output $audit_output \
            --work-dir $work_dir \
            --min-seq-id $min_seq_id \
            --coverage 0.5 \
            --cov-mode 0 \
            --threads $CPUS"
}

submit_dataset "0.3" "0.3"
submit_dataset "0.5" "0.5"
