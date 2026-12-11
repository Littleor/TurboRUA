#!/usr/bin/env bash
# Keeps the model of a run's every EVERY-th checkpoint, which verl prunes to its last trainer.max_actor_ckpt_to_keep:
# hard links of the actor's weights (not its optimizer's, nor the data in flight) in RUN/keep/global_step_<step>, which
# scripts/export_checkpoint.sh turns into a model directory as it does RUN/ckpt/global_step_<step>. It looks every minute
# while the process PID lives, then once more:
#   bash scripts/keep_checkpoints.sh <run dir> <every> <pid>
set -euo pipefail
shopt -s nullglob

RUN=${1:?the run directory}
EVERY=${2:?keep every EVERY-th step}
PID=${3:?the process to keep looking while it lives}

keep() {
  # the latest checkpoint verl finished writing
  local latest
  latest=$(cat "$RUN/ckpt/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0)
  for ckpt in "$RUN"/ckpt/global_step_*; do
    local step=${ckpt##*_}
    local kept=$RUN/keep/global_step_$step
    if [ $((step % EVERY)) != 0 ] || [ "$step" -gt "$latest" ] || [ -d "$kept" ]; then
      continue
    fi
    mkdir -p "$kept.partial/actor"
    cp -al "$ckpt"/actor/model_world_size_* "$ckpt/actor/fsdp_config.json" "$ckpt/actor/huggingface" "$kept.partial/actor/"
    mv "$kept.partial" "$kept"
    echo "kept global_step_$step"
  done
}

while kill -0 "$PID" 2> /dev/null; do
  keep
  sleep 60
done
keep
