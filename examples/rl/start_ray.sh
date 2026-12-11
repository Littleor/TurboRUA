#!/usr/bin/env bash
# Starts two logical Ray nodes on one 8-GPU host to enforce the trainer / rollout GPU split (default: 6 rollout GPUs +
# 2 trainer GPUs, 16 sessions per replica -> 96 LIBERO simulator slots).
#   WORK_DIR=<work dir> bash examples/rl/start_ray.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

export WORK_DIR=${WORK_DIR:?set WORK_DIR}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the trainer's GPUs are the last TRAINER_GPUS_PER_NODE of the node, the rollout's the others
NODE_GPUS=${NODE_GPUS:-8}
TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-2}
# Leave CPU slots for storage and reward actors alongside the trainer placement group.
TRAINER_CPUS=${TRAINER_CPUS:-$((8 * TRAINER_GPUS_PER_NODE))}
ROLLOUT_GPUS_PER_NODE=$((NODE_GPUS - TRAINER_GPUS_PER_NODE))
TRAINER_DEVICES=$(seq -s, "$ROLLOUT_GPUS_PER_NODE" "$((NODE_GPUS - 1))")
ROLLOUT_DEVICES=$(seq -s, 0 $((ROLLOUT_GPUS_PER_NODE - 1)))
# a LIBERO slot per session (run_stage1.sh's SESSIONS_PER_REPLICA): each episode keeps its scene in its own simulator
# process between calls (LiberoEnv.KEPT_SCENE_N)
LIBERO_SLOTS=$((ROLLOUT_GPUS_PER_NODE * ${SESSIONS_PER_REPLICA:-16}))
export LOCAL_DIR=${LOCAL_DIR:-$WORK_DIR/cache/a100-4b}
export PYTHONPATH=$ROOT/turborua/utils/sitecustomize:$ROOT:$ROOT/3rdparty/verl/src

SWANLAB_ENV_FILE=${SWANLAB_ENV_FILE:-$WORK_DIR/secrets/swanlab.env}
if [ -f "$SWANLAB_ENV_FILE" ]; then
  # shellcheck source=/dev/null
  source "$SWANLAB_ENV_FILE"
fi
# shellcheck source=../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
mkdir -p "$LOCAL_DIR"
# Ray appends /ray/session_<timestamp>_<pid>/sockets/plasma_store (~67 bytes) to RAY_TMPDIR, which must stay under
# Linux's 107-byte AF_UNIX socket path limit regardless of WORK_DIR length.
RAY_TMPDIR_BASE=${RAY_TMPDIR_BASE:-/tmp/turborua-ray-${UID:-$(id -u)}}
mkdir -p -m 700 "$RAY_TMPDIR_BASE/h" "$RAY_TMPDIR_BASE/r"

CUDA_VISIBLE_DEVICES=$TRAINER_DEVICES RAY_TMPDIR=$RAY_TMPDIR_BASE/h \
  ray start --head --node-ip-address=127.0.0.2 --port=6380 \
  --num-gpus="$TRAINER_GPUS_PER_NODE" --num-cpus="$TRAINER_CPUS" --resources="{\"trainer\":$TRAINER_GPUS_PER_NODE}" \
  --object-store-memory=8589934592 --include-dashboard=false \
  --min-worker-port=20000 --max-worker-port=21999 --block &
HEAD_PID=$!
WORKER_PID=
trap 'kill ${WORKER_PID:+"$WORKER_PID"} "$HEAD_PID" 2>/dev/null || true' EXIT

ready=false
for _ in {1..30}; do
  if ray status --address=127.0.0.2:6380 > /dev/null 2>&1; then
    ready=true
    break
  fi
  kill -0 "$HEAD_PID"
  sleep 2
done
$ready

CUDA_VISIBLE_DEVICES=$ROLLOUT_DEVICES RAY_TMPDIR=$RAY_TMPDIR_BASE/r \
  ray start --address=127.0.0.2:6380 --node-ip-address=127.0.0.3 \
  --num-gpus="$ROLLOUT_GPUS_PER_NODE" --num-cpus=$((80 + LIBERO_SLOTS)) \
  --resources="{\"rollout\":$ROLLOUT_GPUS_PER_NODE,\"libero\":$LIBERO_SLOTS}" \
  --object-store-memory=34359738368 \
  --min-worker-port=22000 --max-worker-port=24999 --block &
WORKER_PID=$!
wait -n "$HEAD_PID" "$WORKER_PID"
