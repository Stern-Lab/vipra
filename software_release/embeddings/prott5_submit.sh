#!/usr/bin/env bash

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "$HERE/../.." && pwd)"
# Representative FASTAs and the embedding outputs are not part of the release.
# Set IDENTITY (id0.5 or id0.3) and BASE to a local copy of the mmseqs tree.
IDENTITY="${IDENTITY:-id0.5}"
BASE="${BASE:?set BASE to the mmseqs unsliced directory, e.g. .../mmseqs/unsliced}"
COHORT="$BASE/cov0_${IDENTITY}_cov0.7"

set -euo pipefail

# Self-contained ProtT5 submission for the same representatives used by
# esmfold_submit.sh. Normal use takes no arguments:
#
#   conda activate prott5
#   bash data_prep/uniprot/prott5_submit.sh

# ==========================
# User parameters
# ==========================
INPUT="$COHORT/vertebrate_representatives.fasta"
OUTPUT_DIR="$COHORT/prott5/vertebrate/reps"
FINAL_H5="${OUTPUT_DIR}/prott5_embeddings.h5"
PYTHON_SCRIPT="$HERE/prott5_embeddings.py"
SUBMIT_SCRIPT="$HERE/prott5_submit.sh"

PYTHON=${PYTHON:-python}
MODEL=${MODEL:-Rostlab/prot_t5_xl_half_uniref50-enc}
CHUNK_SIZE=${CHUNK_SIZE:-2000}
MAX_TOKENS=${MAX_TOKENS:-4000}
STORE_DTYPE=${STORE_DTYPE:-float16}
ARRAY_MAX_CONCURRENT=${ARRAY_MAX_CONCURRENT:-20}

PARTITION=${PARTITION:-gpu-general-pool}
ACCOUNT=${ACCOUNT:-sternadi-users_v2}
QOS=${QOS:-public}
GPUS=${GPUS:-1}
CPUS=${CPUS:-4}
MEM=${MEM:-32G}
TIME=${TIME:-7-00:00:00}
EXCLUDE_NODES="compute-0-300,compute-0-285,compute-0-62,compute-0-103,compute-0-283,compute-0-376,compute-0-284,compute-0-282,compute-0-293,compute-0-292,compute-0-102"

MERGE_PARTITION=${MERGE_PARTITION:-power-general-shared-pool}
MERGE_MEM=${MERGE_MEM:-8G}
MERGE_TIME=${MERGE_TIME:-02:00:00}

configure_cache() {
    local task_suffix=${SLURM_ARRAY_TASK_ID:-merge}
    local shared_cache=${PROTT5_CACHE:-/sternadi/nobackup/volume1/${USER}/.prott5_cache}
    export HF_HOME="${shared_cache}/huggingface"
    export TRANSFORMERS_CACHE="${HF_HOME}/hub"
    export TOKENIZERS_PARALLELISM=false
    export HDF5_USE_FILE_LOCKING=FALSE
    export TMPDIR="/tmp/${USER}/prott5_${SLURM_JOB_ID:-local}_${task_suffix}"
    mkdir -p "$HF_HOME" "$TMPDIR"
}

# ==========================
# Internal array worker
# ==========================
if [[ ${1:-} == "--worker" ]]; then
    if [[ $# -ne 7 ]]; then
        echo "worker usage: $0 --worker INPUT SHARD_DIR CHUNK_SIZE MAX_TOKENS MODEL STORE_DTYPE" >&2
        exit 2
    fi
    task_id=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
    chunk_size=$4
    start=$((task_id * chunk_size))
    end=$((start + chunk_size))
    configure_cache
    mkdir -p "$3"
    exec "$PYTHON" "$PYTHON_SCRIPT" \
        --input "$2" \
        --output "$3/prott5_chunk_${task_id}.h5" \
        --start "$start" \
        --end "$end" \
        --model "$6" \
        --max-tokens "$5" \
        --store-dtype "$7" \
        --resume
fi

# ==========================
# Internal dependent merger
# ==========================
if [[ ${1:-} == "--merge" ]]; then
    if [[ $# -ne 4 ]]; then
        echo "merge usage: $0 --merge SHARD_DIR FINAL_H5 BASE_H5_OR_DASH" >&2
        exit 2
    fi
    configure_cache
    if [[ $4 == "-" ]]; then
        exec "$PYTHON" "$PYTHON_SCRIPT" --merge "$2" --output "$3"
    else
        exec "$PYTHON" "$PYTHON_SCRIPT" --merge "$2" --base "$4" --output "$3"
    fi
fi

if [[ $# -ne 0 ]]; then
    echo "Normal usage takes no arguments: bash $SUBMIT_SCRIPT" >&2
    exit 2
fi

# ==========================
# Find missing entries
# ==========================
if [[ ! -f $INPUT ]]; then
    echo "Input FASTA does not exist: $INPUT" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/logs"
run_tag=$(date +%Y%m%d_%H%M%S)
run_dir="$OUTPUT_DIR/submission_${run_tag}"
shard_dir="$run_dir/shards"
existing_txt="$run_dir/existing_entries.txt"
filtered_fasta="$run_dir/queries_missing_prott5.fasta"
mkdir -p "$shard_dir"

base_h5="-"
if [[ -f $FINAL_H5 ]]; then
    echo "Existing ProtT5 HDF5 found; validating and extracting completed entries"
    "$PYTHON" "$PYTHON_SCRIPT" --list-entries "$FINAL_H5" > "$existing_txt"
    echo "  $(wc -l < "$existing_txt") completed entries found"

    awk '
    BEGIN {
        while ((getline < existing_file) > 0) seen[$1] = 1
    }
    /^>/ {
        id = substr($0, 2)
        sub(/[ \t].*/, "", id)
        keep = !(id in seen)
    }
    keep { print }
    ' existing_file="$existing_txt" "$INPUT" > "$filtered_fasta"
    base_h5="$FINAL_H5"
else
    echo "No existing ProtT5 HDF5 found; processing all sequences"
    cp "$INPUT" "$filtered_fasta"
fi

original_count=$(grep -c '^>' "$INPUT" || true)
missing_count=$(grep -c '^>' "$filtered_fasta" || true)
echo "Original FASTA entries: $original_count"
echo "Sequences to process:   $missing_count"

if (( missing_count == 0 )); then
    echo "Nothing to process; $FINAL_H5 already covers the input FASTA."
    exit 0
fi

chunk_count=$(((missing_count + CHUNK_SIZE - 1) / CHUNK_SIZE))
echo "Chunk size:       $CHUNK_SIZE"
echo "Number of chunks: $chunk_count"

# ==========================
# Submit array + safe merge
# ==========================
array_job_id=$(sbatch --parsable \
    --array="0-$((chunk_count - 1))%${ARRAY_MAX_CONCURRENT}" \
    --partition="$PARTITION" \
    --account="$ACCOUNT" \
    --qos="$QOS" \
    --exclude="$EXCLUDE_NODES" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$TIME" \
    --job-name=prott5_missing \
    --output="$OUTPUT_DIR/logs/prott5_%A_%a.out" \
    "$SUBMIT_SCRIPT" --worker "$filtered_fasta" "$shard_dir" \
        "$CHUNK_SIZE" "$MAX_TOKENS" "$MODEL" "$STORE_DTYPE")
array_job_id=${array_job_id%%;*}

merge_job_id=$(sbatch --parsable \
    --dependency="afterok:${array_job_id}" \
    --partition="$MERGE_PARTITION" \
    --account="$ACCOUNT" \
    --qos="$QOS" \
    --cpus-per-task=1 \
    --mem="$MERGE_MEM" \
    --time="$MERGE_TIME" \
    --job-name=prott5_merge \
    --output="$OUTPUT_DIR/logs/prott5_merge_%j.out" \
    "$SUBMIT_SCRIPT" --merge "$shard_dir" "$FINAL_H5" "$base_h5")
merge_job_id=${merge_job_id%%;*}

echo "Submitted $chunk_count ProtT5 array tasks as job $array_job_id"
echo "Submitted merge job $merge_job_id (afterok:$array_job_id)"
echo "Final classifier-ready HDF5: $FINAL_H5"
