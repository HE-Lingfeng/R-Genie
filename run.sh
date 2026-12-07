#!/usr/bin/env bash
set -euo pipefail

exec python -m torch.distributed.run --standalone --nproc_per_node="${RGENIE_GPUS:-2}" \
  --module training.train_rgenie "$@"
