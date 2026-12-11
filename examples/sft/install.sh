#!/usr/bin/env bash
# Install SFT-only dependencies separately from the RL environment.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
export WORK_DIR=${WORK_DIR:?set WORK_DIR}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export LOCAL_DIR=${LOCAL_DIR:-$WORK_DIR/cache/sft}
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export DS_BUILD_OPS=0 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-6}
uv pip install --python "$VERL_ENV/bin/python" --target "$WORK_DIR/envs/sft" --no-build-isolation --no-deps \
  deepspeed==0.20.0 hjson==3.1.0 accelerate==1.16.0 triton==3.7.1 liger-kernel==0.8.5 \
  flash-linear-attention==0.6.0 fla-core==0.6.0 causal-conv1d==1.7.0
