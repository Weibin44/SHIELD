#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}
PYTHON=${PYTHON:-python}
MODE=$1
DATASET=$2
shift 2
if [ "$MODE" = train ]; then
    GPUS=${GPUS:-10}
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
        -m shield.train --dataset "$DATASET" --deepspeed "$ROOT/configs/zero3.json" "$@"
elif [ "$MODE" = infer ]; then
    exec "$PYTHON" -m shield.infer --dataset "$DATASET" "$@"
else
    echo 'Expected train or infer' >&2
    exit 2
fi
