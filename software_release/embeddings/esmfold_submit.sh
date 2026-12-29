#!/usr/bin/env bash

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "$HERE/../.." && pwd)"
# Representative FASTAs and the embedding outputs are not part of the release.
# Set IDENTITY (id0.5 or id0.3) and BASE to a local copy of the mmseqs tree.
IDENTITY="${IDENTITY:-id0.5}"
BASE="${BASE:?set BASE to the mmseqs unsliced directory, e.g. .../mmseqs/unsliced}"
COHORT="$BASE/cov0_${IDENTITY}_cov0.7"

set -euo pipefail

# ==========================
# User parameters
# ==========================
INPUT="$COHORT/vertebrate_representatives.fasta"
OUTPUT_DIR="$COHORT/esmfold/vertebrate/reps"
SCRIPT="$HERE/esmfold_embeddings.py"

# Existing NPZ with completed entries
EXISTING_NPZ="$OUTPUT_DIR/esmfold_vertebrate_reps.npz"
CHUNK_SIZE=2000            # sequences per array task
SAVE_INTERVAL=100          # how often Parquet parts are flushed
FLAGS="--resume --fold"            # optional

PARTITION="gpu-general-pool"
ACCOUNT="sternadi-users_v2"
GPUS=1
CPUS=4
MEM="32G"
TIME="7-00:00:00"

# ==========================
# Prep
# ==========================
mkdir -p "$OUTPUT_DIR"

EXISTING_TXT="${OUTPUT_DIR}/existing_entries.txt"
FILTERED_FASTA="${OUTPUT_DIR}/queries_missing_esmfold.fasta"

# ==========================
# Determine if resume is possible
# ==========================

if [ -f "$EXISTING_NPZ" ]; then
    echo "📦 Existing NPZ found — extracting completed entries"

    python3 - << EOF > "$EXISTING_TXT"
import numpy as np
npz = np.load("$EXISTING_NPZ", allow_pickle=True)
for e in npz["entries"]:
    print(e)
EOF

    echo "   → $(wc -l < "$EXISTING_TXT") existing entries found"

    echo "🧬 Filtering FASTA to missing entries only"

    awk '
    BEGIN {
        while ((getline < "'"$EXISTING_TXT"'") > 0) seen[$1]=1
    }
    {
        if ($0 ~ /^>/) {
            id = substr($0,2)
            sub(/[ \t].*/, "", id)
            keep = !(id in seen)
        }
        if (keep) print
    }
    ' "$INPUT" > "$FILTERED_FASTA"

else
    echo "📦 No existing NPZ found — processing all sequences"

    # No filtering needed
    cp "$INPUT" "$FILTERED_FASTA"
fi

# ==========================
# Count sequences
# ==========================

N=$(grep -c "^>" "$FILTERED_FASTA" || true)

echo "Original FASTA entries : $(grep -c '^>' "$INPUT")"
echo "Sequences to process   : $N"

if [ "$N" -eq 0 ]; then
    echo "✅ Nothing to process — exiting."
    exit 0
fi

# ==========================
# Compute array size
# ==========================

NCHUNKS=$(( (N + CHUNK_SIZE - 1) / CHUNK_SIZE ))

echo "Chunk size       : $CHUNK_SIZE"
echo "Number of chunks : $NCHUNKS"

# ==========================
# Submit job array
# ==========================
echo "🚀 Submitting SLURM array job"

sbatch --array=0-$((NCHUNKS - 1)) \
    -p "$PARTITION" \
    -A "$ACCOUNT" \
    --qos public \
    --exclude=compute-0-300,compute-0-285,compute-0-62,compute-0-103,compute-0-283,compute-0-376,compute-0-284,compute-0-282,compute-0-293,compute-0-292,compute-0-102 \
    --gres=gpu:$GPUS \
    --cpus-per-task=$CPUS \
    --mem=$MEM \
    --time=$TIME \
    --job-name="esmfold_array_missing" \
    --output="${OUTPUT_DIR}/esmfold_%A_%a.out" \
    $HERE/esmfold_array_worker.sh \
        "$FILTERED_FASTA" \
        "$OUTPUT_DIR" \
        "$SCRIPT" \
        "$CHUNK_SIZE" \
        "$SAVE_INTERVAL" \
        "$FLAGS"

echo "🎉 Submitted array job with $NCHUNKS tasks"
