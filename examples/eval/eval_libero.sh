#!/usr/bin/env bash
# Evaluates a model on LIBERO (default: fixed 400-episode subset; also supports full 2,000-episode LIBERO and
# LIBERO-Para / LIBERO-Para Obj via EPISODES) without training (turborua/eval/embodied.py). Records and a summary land
# in RUN/val_dumps/eval_<EVAL_STEP>{.jsonl,_summary.json}. Run on the Ray head of a cluster whose GPU nodes started as
# rollout (scripts/start_ray_node.sh rollout). Extra arguments are Hydra overrides:
#   WORK_DIR=<work dir> MODEL=<model dir> EVAL_STEP=<step> RUN=<run dir> bash examples/eval/eval_libero.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
RUN=${RUN:?the run directory}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
MODEL=${MODEL:?the model directory to evaluate}
MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_5_4b.sh}
EVAL_STEP=${EVAL_STEP:?an integer: the step of the evaluated checkpoint}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/turborua}
# Episodes: files of turborua/envs/libero/configs or your own, comma-separated
EPISODES=${EPISODES:-$ROOT/turborua/envs/libero/configs/subset_400.json}
N=${N:-1}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-256000}
# A turn whose reasoning ends in a block of 300+ characters repeated this many times in a row is cut off and ends its
# episode as a failure (turborua/agent_loop/repetition.py); 0: never
REPEAT_STOP=${REPEAT_STOP:-12}
# Seed of the episodes' order and of every request's sampling (SeedClient); empty: unseeded
SEED=${SEED-64}
# Training-free sliding context window over completed turns (turborua/agent_loop/context_window.py); empty keeps full context
CONTEXT_KEEP_FIRST=${CONTEXT_KEEP_FIRST:-}
CONTEXT_KEEP_RECENT=${CONTEXT_KEEP_RECENT:-}
CONTEXT_COMPACT_EVICTED=${CONTEXT_COMPACT_EVICTED:-}
CONTEXT_COMPACT_KEEP_IMAGES=${CONTEXT_COMPACT_KEEP_IMAGES:-}
CONTEXT_TRIGGER_TOKENS=${CONTEXT_TRIGGER_TOKENS:-}
CONTEXT_TRIGGER_TURNS=${CONTEXT_TRIGGER_TURNS:-}
CONTEXT_MAX_MILESTONES=${CONTEXT_MAX_MILESTONES:-}
CONTEXT_TYPED_MILESTONES=${CONTEXT_TYPED_MILESTONES:-}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
# ---- end user-adjustable ----

MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=../models/qwen3_5_4b.sh
source "$MODEL_FILE"

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars

# ---- environment family ----
TOOL_CONFIG=$ROOT/turborua/envs/libero/configs/tool_config.yaml
IMAGE_TOKENS=$(model_image_tokens 512 512)
FAMILY_ARGS=(
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
)

# ---- derived ----
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
RUN_DIR=$(readlink -m "$RUN")
TURBORUA_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

# ---- parameter arrays ----
DATA_ARGS=(
  "data.train_files=[$EPISODES]"
  "data.val_files=[$EPISODES]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.eval_step="$EVAL_STEP"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN")"
  hydra.run.dir="$RUN/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

EXTERNAL_MODULES=turborua.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/turborua/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  # Evaluation scores binary task success, including when launched from a process-reward training shell.
  "$ENV_VAR.TURBORUA_PROCESS_REWARD='0'"
  "${FAMILY_ARGS[@]}"
)
if [ "$REPEAT_STOP" != 0 ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_REPEAT_STOP='$REPEAT_STOP'")
fi
if [ -n "$SEED" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_SEED='$SEED'")
  DATA_ARGS+=(data.seed="$SEED")
fi
if [ "${EVAL_TURN_TOKENS:-0}" != 0 ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_TURN_TOKENS='$EVAL_TURN_TOKENS'")
fi
if [ -n "$CONTEXT_KEEP_FIRST" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_KEEP_FIRST='$CONTEXT_KEEP_FIRST'")
fi
if [ -n "$CONTEXT_KEEP_RECENT" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_KEEP_RECENT='$CONTEXT_KEEP_RECENT'")
fi
if [ -n "$CONTEXT_COMPACT_EVICTED" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_COMPACT_EVICTED='$CONTEXT_COMPACT_EVICTED'")
fi
if [ -n "$CONTEXT_COMPACT_KEEP_IMAGES" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_COMPACT_KEEP_IMAGES='$CONTEXT_COMPACT_KEEP_IMAGES'")
fi
if [ -n "$CONTEXT_TRIGGER_TOKENS" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_TRIGGER_TOKENS='$CONTEXT_TRIGGER_TOKENS'")
fi
if [ -n "$CONTEXT_TRIGGER_TURNS" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_TRIGGER_TURNS='$CONTEXT_TRIGGER_TURNS'")
fi
if [ -n "$CONTEXT_MAX_MILESTONES" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_MAX_MILESTONES='$CONTEXT_MAX_MILESTONES'")
fi
if [ -n "$CONTEXT_TYPED_MILESTONES" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_CONTEXT_TYPED_MILESTONES='$CONTEXT_TYPED_MILESTONES'")
fi

# ---- launch ----
mkdir -p "$RUN"
# shellcheck source=../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export TURBORUA_LOG_DIR
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/turborua/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
git -C "$ROOT" rev-parse HEAD > "$RUN/commit" 2> /dev/null || true

bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"

python -m turborua.monitor.progress_panel \
  --target "$N" \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT

python -m turborua.eval.embodied \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
