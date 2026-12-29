#!/usr/bin/env bash

set -euo pipefail

INPUT=$1
OUTPUT_DIR=$2
SCRIPT=$3
CHUNK_SIZE=$4
SAVE_INTERVAL=$5
FLAGS=$6

TASK_ID=${SLURM_ARRAY_TASK_ID}
JOB_ID=${SLURM_JOB_ID}

##############################################
# 1) SAFE PERSISTENT CACHE DIR (GLOBAL CACHE)
##############################################

CACHE="/sternadi/nobackup/volume1/$USER/.esmfold_cache"

export XDG_CACHE_HOME="$CACHE"
export TORCH_HOME="$CACHE/torch"
export HF_HOME="$CACHE/hf"

# Global read-only Triton cache (compiled kernels)
export TRITON_CACHE_READ_DIR="$CACHE/triton"
mkdir -p "$TORCH_HOME" "$TRITON_CACHE_READ_DIR" "$HF_HOME"


##############################################
# 2) NODE-LOCAL ACCELERATION (Triton writes)
##############################################

# Per-node, isolated, fast temporary cache for kernel writes
NODE_LOCAL_CACHE="/tmp/$USER/triton_nodecache_${SLURM_NODEID}/task_${TASK_ID}"
mkdir -p "$NODE_LOCAL_CACHE"

# Triton writes new kernels to node-local cache
export TRITON_CACHE_DIR="$NODE_LOCAL_CACHE"

echo "=== CACHE CONFIGURATION ==="
echo "XDG_CACHE_HOME:              $XDG_CACHE_HOME"
echo "TORCH_HOME:                  $TORCH_HOME"
echo "HF_HOME:                     $HF_HOME"
echo "Triton READ cache:           $TRITON_CACHE_READ_DIR"
echo "Triton WRITE cache (per-node): $TRITON_CACHE_DIR"


##############################################
# 3) COMPUTE FASTA RANGE
##############################################
START=$((TASK_ID * CHUNK_SIZE))
END=$((START + CHUNK_SIZE))

echo "SLURM Job: $JOB_ID"
echo "Node:      $(hostname)"
echo "Task ID:   $TASK_ID"
echo "FASTA entries: $START → $END"

##############################################
# CUDA VERSION CHECK (driver runtime)
##############################################
CUDA_VER=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}')
MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)

echo "🔍 Detected CUDA driver runtime: $CUDA_VER"

# Require CUDA < 13
if [ "$MAJOR" -ge 13 ]; then
    echo "❌ CUDA runtime $CUDA_VER is >= 13 — this env is not compatible. Exiting."
    exit 1
fi

echo "✅ CUDA runtime is < 13. Continuing..."


##############################################
# 4) PER-TASK OUTPUT DIRECTORY
##############################################
OUTDIR="${OUTPUT_DIR}/job_${JOB_ID}/task_${TASK_ID}"
mkdir -p "$OUTDIR"

echo "Output directory: $OUTDIR"


##############################################
# 5) RUN PYTHON WORKER
##############################################
python "$SCRIPT" \
    --input "$INPUT" \
    --output "$OUTDIR" \
    --start "$START" \
    --end "$END" \
    --resume \
    --save-interval "$SAVE_INTERVAL" \
    $FLAGS

echo "Task $TASK_ID completed."
