#!/usr/bin/env bash
# Stage 1 online RL of TurboRUA (Qwen3.5-4B) from a cold-start SFT checkpoint on one 8-GPU node (examples/rl/start_ray.sh):
# GRPO with privileged milestone process reward, token-level degeneration/failed-turn penalty, outcome-preserving action
# efficiency reward, and low_var_kl regularization to the SFT reference policy (offloaded on the host between passes).
# Extra arguments are Hydra overrides; an existing RUN resumes from RUN/ckpt.
#   WORK_DIR=<work dir> MODEL=<sft model dir> RUN=<run dir> bash examples/rl/run_stage1.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
export WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
MODEL=${MODEL:?the cold-start SFT model directory}
RUN=${RUN:?the run directory}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
MODEL_FILE=${MODEL_FILE:-$ROOT/examples/models/qwen3_5_4b.sh}
LOCAL_DIR=${LOCAL_DIR:-$WORK_DIR/cache/a100-4b}
# Ray cluster started by examples/rl/start_ray.sh (or scripts/start_ray_node.sh for multi-node)
export RAY_ADDRESS=${RAY_ADDRESS:-127.0.0.2:6380}
RAY_NODE_IP=${RAY_NODE_IP:-127.0.0.2}
NODE_GPUS=${NODE_GPUS:-8}
TRAINER_NNODES=${TRAINER_NNODES:-1}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-2}
export ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-$((NODE_GPUS - TRAINER_GPUS_PER_NODE))}
# Episodes: all four LIBERO suites weighted by cold-start SFT difficulty
EPISODES=${EPISODES:-$ROOT/turborua/envs/libero/configs/libero_stage1.json}
STEPS=${STEPS:-150}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-8}
N=${N:-8}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-160000}
TURN_TOKENS=${TURN_TOKENS:-40000}
# 16 sessions per replica on 90% GPU memory keeps long libero_10 contexts in the KV prefix cache
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-16}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
# Reward & regularization recipe
PROCESS_REWARD=${PROCESS_REWARD:-1}
FAILED_TURN_PENALTY=${FAILED_TURN_PENALTY:-1}
TURN_LENGTH_PENALTY=${TURN_LENGTH_PENALTY:-0}
EFFICIENCY_BETA=${EFFICIENCY_BETA:-0.5}
KL_COEF=${KL_COEF:-0.01}
SAVE_FREQ=${SAVE_FREQ:-5}
# KEEP_EVERY: hard-link the actor weights of every KEEP_EVERY-th step into RUN/keep (scripts/keep_checkpoints.sh)
KEEP_EVERY=${KEEP_EVERY:-5}
PROJECT_NAME=${PROJECT_NAME:-turborua-rl}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(basename "$RUN")}
# ---- end user-adjustable ----

SWANLAB_ENV_FILE=${SWANLAB_ENV_FILE:-$WORK_DIR/secrets/swanlab.env}
if [ -f "$SWANLAB_ENV_FILE" ]; then
  # shellcheck source=/dev/null
  source "$SWANLAB_ENV_FILE"
fi
if [ -z "${LOGGER:-}" ]; then
  if [ -n "${SWANLAB_API_KEY:-}" ]; then
    LOGGER='["console","file","tensorboard","swanlab"]'
  else
    LOGGER='["console","file","tensorboard"]'
  fi
fi

# the run's longest sequence
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# shellcheck source=../models/qwen3_5_4b.sh
source "$MODEL_FILE"

# ---- derived ----
TOOL_CONFIG=$ROOT/turborua/envs/libero/configs/tool_config.yaml
IMAGE_TOKENS=$(model_image_tokens 512 512)
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
RUN_DIR=$(readlink -m "$RUN")
TURBORUA_LOG_DIR=$RUN_DIR/sim
SWANLAB_LOG_DIR=$RUN_DIR/swanlog
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

# ---- parameter arrays ----
DATA_ARGS=(
  "data.train_files=[$EPISODES]"
  "data.val_files=[$ROOT/turborua/envs/libero/configs/libero_goal_val.json]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

ACTOR_ARGS=(
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
  actor_rollout_ref.actor.use_kl_loss=true
  actor_rollout_ref.actor.kl_loss_coef="$KL_COEF"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.ref.fsdp_config.param_offload=true
  +algorithm.efficiency_gap_fraction=0.49
  +algorithm.efficiency_slots_per_eight=2
  algorithm.norm_adv_by_std_in_grpo=false
  +algorithm.failure_prefix_floor=true
)

TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$TRAINER_GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.save_freq="$SAVE_FREQ"
  trainer.logger="$LOGGER"
  trainer.project_name="$PROJECT_NAME"
  trainer.experiment_name="$EXPERIMENT_NAME"
  trainer.default_local_dir="$RUN/ckpt"
  hydra.run.dir="$RUN/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
EXTERNAL_MODULES=turborua.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/turborua/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
)
if [ -n "$RAY_NODE_IP" ]; then
  RAY_ARGS+=("+ray_kwargs.ray_init._node_ip_address=$RAY_NODE_IP")
fi
if [ -n "${SWANLAB_API_KEY:-}" ]; then
  RAY_ARGS+=(
    "$ENV_VAR.SWANLAB_LOG_DIR=$SWANLAB_LOG_DIR"
    "$ENV_VAR.SWANLAB_MODE=${SWANLAB_MODE:-cloud}"
  )
fi

if [ "$PROCESS_REWARD" = 1 ]; then
  ACTOR_ARGS+=(algorithm.adv_estimator=grpo_progress +algorithm.adv_extra_key=advantage)
  RAY_ARGS+=("$ENV_VAR.TURBORUA_PROCESS_REWARD='1'")
fi
if [ "$EFFICIENCY_BETA" != 0 ]; then
  [ "$PROCESS_REWARD" = 1 ] || { echo "EFFICIENCY_BETA requires PROCESS_REWARD=1" >&2; exit 1; }
  ACTOR_ARGS+=("+algorithm.efficiency_beta=$EFFICIENCY_BETA")
  RAY_ARGS+=("$ENV_VAR.TURBORUA_EFFICIENCY='1'")
fi
if [ "$FAILED_TURN_PENALTY" = 1 ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_FAILED_TURN_PENALTY='1'")
fi
if [ "$TURN_LENGTH_PENALTY" != 0 ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_TURN_LENGTH_PENALTY='$TURN_LENGTH_PENALTY'")
fi
if [ -n "$TURN_TOKENS" ]; then
  RAY_ARGS+=("$ENV_VAR.TURBORUA_TURN_TOKENS='$TURN_TOKENS'")
fi

# ---- launch ----
mkdir -p "$RUN" "$LOCAL_DIR"
# shellcheck source=../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export TURBORUA_LOG_DIR
export SWANLAB_LOG_DIR
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/turborua/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
git -C "$ROOT" rev-parse HEAD > "$RUN/commit" 2> /dev/null || true

# Verify the patched verl checkout matches 3rdparty/verl/patches
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"

KEEP_PID=
if [ -n "$KEEP_EVERY" ] && [ "$KEEP_EVERY" != 0 ]; then
  bash "$ROOT/scripts/keep_checkpoints.sh" "$RUN" "$KEEP_EVERY" $$ >> "$RUN/keep.log" 2>&1 &
  KEEP_PID=$!
fi

python -m turborua.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
trap 'kill "$PROGRESS_PID" ${KEEP_PID:+"$KEEP_PID"} 2> /dev/null || true' EXIT

python -m turborua.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
