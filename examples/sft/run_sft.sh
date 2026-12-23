#!/usr/bin/env bash
# SFT of Qwen3.5-4B on one eight-A100 node from TurboRUA-Data (scripts/download_dataset.sh) or a per-source episode
# export: every epoch's end is exported as a Hugging Face model in RUN/models/epoch_<k>, which RL Stage 1 takes as
# MODEL. ZeRO-2 packs episodes by default; pass --no-pack-episodes for padded batches.
# Use --preflight for three updates with the full training schedule.
#   WORK_DIR=<work dir> RUN=<run dir> bash examples/sft/run_sft.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
export WORK_DIR=${WORK_DIR:?set WORK_DIR}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.5-4B}
DATA_DIR=${DATA_DIR:-$WORK_DIR/datasets/TurboRUA-Data}
# configurations of 336labs/TurboRUA-Data to train on (available: teacher_sampling, student_sampling,
# teacher_sampling_cleancot, expert_libero_official, expert_extra)
SOURCES=${SOURCES:-teacher_sampling student_sampling expert_libero_official expert_extra}
RUN=${RUN:?set a unique RUN}
PROJECT_NAME=${PROJECT_NAME:-turborua-sft}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(basename "$RUN")}
NPROC=${NPROC:-8}
# GPUs sharing a micro-batch's sequence (Ulysses): with NPROC / SP data-parallel ranks, an update's episodes dealt
# between them
SP=${SP:-8}
# a micro-batch's tokens on each GPU: 81,920 peaks at about 71 GB of an A100's 80 GB on the export's heaviest
# micro-batches; times SP at least the longest episode's
TOKENS_PER_GPU=${TOKENS_PER_GPU:-81920}
# ---- end user-adjustable ----

export LOCAL_DIR=${LOCAL_DIR:-$WORK_DIR/cache/a100-4b}
export PYTHONPATH=$ROOT/turborua/utils/sitecustomize:$ROOT:$ROOT/3rdparty/verl/src
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
read -ra SOURCE_LIST <<< "$SOURCES"
SFT_BACKEND=${SFT_BACKEND:-zero2}
case "$SFT_BACKEND" in
  zero2)
    [[ "$SP" == "$NPROC" ]] || { echo "ZeRO-2 needs SP=NPROC" >&2; exit 1; }
    ;;
  fsdp2) ;;
  *) echo "Unknown SFT_BACKEND: $SFT_BACKEND" >&2; exit 1 ;;
esac
# optional SwanLab key: export SWANLAB_API_KEY=...
SWANLAB_ENV_FILE=${SWANLAB_ENV_FILE:-$WORK_DIR/secrets/swanlab.env}
if [ -f "$SWANLAB_ENV_FILE" ]; then
  # shellcheck source=/dev/null
  source "$SWANLAB_ENV_FILE"
fi
if [ -n "${SWANLAB_API_KEY:-}" ]; then
  export SWANLAB_API_KEY
fi
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_LOG_DIR=$RUN/swanlog
if [ -z "${LOGGER:-}" ]; then
  if [ -n "${SWANLAB_API_KEY:-}" ]; then
    LOGGER='[console,swanlab]'
  else
    LOGGER='[console,tensorboard]'
  fi
fi
export TENSORBOARD_DIR=$RUN/tensorboard
if [ ! -d "$DATA_DIR" ]; then
  echo "DATA_DIR not found: $DATA_DIR (run: WORK_DIR=$WORK_DIR bash scripts/download_dataset.sh)" >&2
  exit 1
fi
mkdir -p "$RUN" "$LOCAL_DIR"
git -C "$ROOT" rev-parse HEAD > "$RUN/commit" 2> /dev/null || true

if [ "$SFT_BACKEND" = "zero2" ]; then
  export PYTHONPATH=$ROOT:$ROOT/3rdparty/verl/src:${SFT_DEPS:-$WORK_DIR/envs/sft}
  EXTRA_ARGS=(
    --project-name "$PROJECT_NAME"
    --experiment-name "$EXPERIMENT_NAME"
  )
  if [[ ",$LOGGER," =~ [^a-zA-Z0-9_]swanlab[^a-zA-Z0-9_] ]]; then
    EXTRA_ARGS+=(--swanlab)
  else
    EXTRA_ARGS+=(--no-swanlab)
  fi
  exec torchrun --standalone --nproc_per_node="$NPROC" -m turborua.sft.zero2 \
    --model "$MODEL" --data-dir "$DATA_DIR" --run "$RUN" --sources "${SOURCE_LIST[@]}" "${EXTRA_ARGS[@]}" "$@"
fi
IFS=,
SOURCES_CSV="${SOURCE_LIST[*]}"
unset IFS

# the family's model settings, kernels and precision (turborua/models/qwen3_5/sft.yaml), FlashAttention 2 on the A100
exec torchrun --standalone --nproc_per_node="$NPROC" -m turborua.sft.main \
  +qwen3_5=sft \
  +model.override_config.attn_implementation=flash_attention_2 \
  "hydra.run.dir=$RUN/hydra/$(date +%Y%m%d-%H%M%S)" \
  "model.path=$MODEL" \
  "data.data_dir=$DATA_DIR" \
  "data.sources=[$SOURCES_CSV]" \
  "engine.ulysses_sequence_parallel_size=$SP" \
  "data.max_token_len_per_gpu=$TOKENS_PER_GPU" \
  "trainer.n_gpus_per_node=$NPROC" \
  "trainer.logger=$LOGGER" \
  "trainer.project_name=$PROJECT_NAME" \
  "trainer.experiment_name=$EXPERIMENT_NAME" \
  "trainer.default_local_dir=$RUN/ckpt" \
  "trainer.export_dir=$RUN/models" \
  "$@"
