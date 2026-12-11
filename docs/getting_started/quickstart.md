# Quick Start

This guide walks through the full TurboRUA pipeline on a single 8×A100 80 GB node: Cold-Start SFT, Online RL (Stage 1), Checkpoint Export, and Evaluation on LIBERO, LIBERO-Plus, and LIBERO-Para.

Prerequisite: complete [Installation](installation.md).

## 1. Cold-Start SFT

Download and restore `336labs/TurboRUA-Data` into `$WORK_DIR/datasets/TurboRUA-Data` (set `HF_TOKEN` if accessing a private repository):

```bash
export WORK_DIR=/path/to/turborua-work
bash scripts/download_dataset.sh
```

Install the ZeRO-2 dependencies once after `libero_run`, then train `Qwen/Qwen3.5-4B` on the restored dataset:

```bash
export WORK_DIR=/path/to/turborua-work
bash examples/sft/install.sh
RUN=$WORK_DIR/runs/sft/qwen3_5_4b_sft \
  bash examples/sft/run_sft.sh
```

Each epoch exports a Hugging Face model to `$RUN/models/epoch_<k>`. Re-running the same command resumes from the latest checkpoint in `$RUN/ckpt/`. See [`examples/sft/README.md`](../../examples/sft/README.md).

## 2. Online RL (Stage 1)

Stage 1 RL runs on one 8-GPU node split into 6 rollout GPUs (vLLM TP1 replicas + LIBERO simulators) and 2 FSDP2 trainer GPUs.

Start Ray in terminal 1 (leave it running):

```bash
export WORK_DIR=/path/to/turborua-work
bash examples/rl/start_ray.sh
```

Launch Stage 1 RL from terminal 2:

```bash
export WORK_DIR=/path/to/turborua-work
MODEL=$WORK_DIR/runs/sft/qwen3_5_4b_sft/models/epoch_4 \
RUN=$WORK_DIR/runs/rl/stage1 \
  bash examples/rl/run_stage1.sh
```

Monitor live progress from a third terminal:

```bash
RAY_ADDRESS=127.0.0.2:6380 $WORK_DIR/envs/verl/bin/python -m turborua.monitor.progress_panel \
  --target 64 --group 8 --run $WORK_DIR/runs/rl/stage1
```

Stop and restart Ray between distinct RL runs so the detached progress tracker starts fresh. See [`examples/rl/README.md`](../../examples/rl/README.md).

## 3. Export an RL Checkpoint

Convert an FSDP checkpoint (`ckpt/global_step_<step>` or `keep/global_step_<step>`) to a Hugging Face model directory:

```bash
export WORK_DIR=/path/to/turborua-work
bash scripts/export_checkpoint.sh \
  "$WORK_DIR/runs/rl/stage1/keep/global_step_60" \
  "$WORK_DIR/models/turborua-stage1-step60"
```

## 4. Evaluate

Start a rollout-only Ray node on the evaluation host (terminal 1):

```bash
export WORK_DIR=/path/to/turborua-work
export PORT=6391 LIBERO_SERVERS_PER_NODE=32
bash scripts/start_ray_node.sh rollout
```

Run evaluation from terminal 2:

```bash
export WORK_DIR=/path/to/turborua-work
export RAY_ADDRESS=127.0.0.1:6391
export GPUS_PER_NODE=8
export MODEL=$WORK_DIR/models/turborua-stage1-step60

# LIBERO (default: 400-episode subset)
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_step60 \
  bash examples/eval/eval_libero.sh

# LIBERO-Plus (default: 280-episode subset; requires scripts/install.sh libero_plus)
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_plus_step60 \
  bash examples/eval/eval_libero_plus.sh

# LIBERO-Para Obj (259 paraphrases)
EPISODES=$PWD/turborua/envs/libero/configs/libero_para_obj.json \
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_para_obj_step60 \
  bash examples/eval/eval_libero.sh
```

Results and summaries land in `$RUN/val_dumps/eval_<step>.jsonl` and `$RUN/val_dumps/eval_<step>_summary.json`. See [`examples/eval/README.md`](../../examples/eval/README.md).
