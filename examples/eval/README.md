# Evaluation

TurboRUA evaluates checkpoints without training using the exact same vLLM rollout stack, prompt protocol, and CPU-rendered MuJoCo/LIBERO simulator servers as RL (`turborua.eval.embodied`).

| Benchmark | Script | Episode Config | Episodes |
| --- | --- | --- | --- |
| **LIBERO** (fast default) | `eval_libero.sh` | `turborua/envs/libero/configs/subset_400.json` | 400 |
| **LIBERO** (full) | `eval_libero.sh` | `turborua/envs/libero/configs/libero_all.json` | 2,000 |
| **LIBERO-Long** | `eval_libero.sh` | `turborua/envs/libero/configs/libero_long.json` | 500 |
| **LIBERO-Plus** (default) | `eval_libero_plus.sh` | `turborua/envs/libero_plus/configs/subset_280.json` | 280 |
| **LIBERO-Plus** (full) | `eval_libero_plus.sh` | `turborua/envs/libero_plus/configs/all.json` | 10,030 |
| **LIBERO-Para** (Obj) | `eval_libero.sh` | `turborua/envs/libero/configs/libero_para_obj.json` | 259 |
| **LIBERO-Para** (full) | `eval_libero.sh` | `turborua/envs/libero/configs/libero_para.json` | 4,092 |
| **LIBERO-PRO** (optional) | `eval_libero_pro.sh` | `turborua/envs/libero_pro/configs/all.json` | 10,000 |
| **RoboDojo** (optional) | `eval_robodojo.sh` | `turborua/envs/robodojo/configs/pickup_align_all.json` | 328 |
| **RoboLab-120** (optional) | `eval_robolab.sh` | `turborua/envs/robolab/configs/benchmark.json` | 120 |
| **General VLM/LLM** (optional) | `eval_general.sh` | `turborua/configs/general.yaml` | EvalScope |

## Running Evaluation

1. Start a rollout-only Ray cluster on the GPU machine (terminal 1):

```bash
export WORK_DIR=/path/to/turborua-work
export PORT=6391 NUM_CPUS=120 OBJECT_STORE_GB=32 LIBERO_SERVERS_PER_NODE=32
bash scripts/start_ray_node.sh rollout
```

2. Run an evaluation recipe from terminal 2 (set `GPUS_PER_NODE` to your machine's GPU count, e.g. `4` or `8`):

```bash
export WORK_DIR=/path/to/turborua-work
export RAY_ADDRESS=127.0.0.1:6391
export GPUS_PER_NODE=8
export MODEL=/path/to/exported-model

# LIBERO400 (default)
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero400 \
  bash examples/eval/eval_libero.sh

# Full LIBERO (2,000 episodes)
EPISODES=$PWD/turborua/envs/libero/configs/libero_all.json \
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_full \
  bash examples/eval/eval_libero.sh

# LIBERO-Plus (default: 280 episodes; requires scripts/install.sh libero_plus)
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_plus_280 \
  bash examples/eval/eval_libero_plus.sh

# LIBERO-Para Obj (259 episodes)
EPISODES=$PWD/turborua/envs/libero/configs/libero_para_obj.json \
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_para_obj \
  bash examples/eval/eval_libero.sh
```

## Protocol & Outputs

- **Sampling & budgets**: `N=1`, `temperature=1.0`, `top_p=0.95`, `MAX_PROMPT=4096`, `MAX_RESPONSE=256000`, `EVAL_TURN_TOKENS=64000`, `REPEAT_STOP=12`, `SEED=64`, `TURBORUA_PROCESS_REWARD=0` (binary task success).
- **Outputs**: Each completed trajectory is flushed immediately to `$RUN/val_dumps/eval_<EVAL_STEP>.jsonl`; once all episodes finish, `$RUN/val_dumps/eval_<EVAL_STEP>_summary.json` records overall and per-suite/category success rates.
- **Resume**: Re-running with the same `RUN` keeps finished episodes in `eval_<EVAL_STEP>.jsonl` and evaluates only the remaining ones. Use a fresh `RUN` directory to evaluate a checkpoint from scratch.

## Subset Details

- **LIBERO400 (`subset_400.json`)**: 8 distinct initial states per task for Goal, Spatial, and Object (80 each) and 16 per task for Long (`libero_10`, 160 total), strictly containing `subset_160.json`. Rebuild identically with `python examples/eval/libero_subset.py`.
- **LIBERO-Plus Subset (`subset_280.json`)**: Stratified 280-episode subset across all 4 suites and all 7 perturbation categories (10 base tasks × 7 categories × 4 suites, excluding invalid tasks in `bad_tasks.json`).
- **LIBERO-Para (`libero_para_obj.json` / `libero_para.json`)**: Paraphrased `libero_goal` instructions at initial state `0`, executed directly on `eval_libero.sh`.

## Training-Free Sliding Context Window (Inference)

Every embodied evaluation script supports TurboRUA's training-free sliding context window (`turborua/agent_loop/context_window.py`). Leaving these variables unset keeps the full episode context verbatim.

```bash
CONTEXT_KEEP_FIRST=1 \
CONTEXT_KEEP_RECENT=3 \
CONTEXT_COMPACT_EVICTED=1 \
CONTEXT_COMPACT_KEEP_IMAGES=0 \
CONTEXT_TRIGGER_TURNS=20 \
CONTEXT_MAX_MILESTONES=4 \
CONTEXT_TYPED_MILESTONES=1 \
EVAL_STEP=60 RUN=$WORK_DIR/runs/eval/libero_long_window \
EPISODES=$PWD/turborua/envs/libero/configs/libero_long.json \
  bash examples/eval/eval_libero.sh
```

| Variable | Effect |
| --- | --- |
| `CONTEXT_KEEP_FIRST` | Number of initial completed turns retained in full |
| `CONTEXT_KEEP_RECENT` | Number of most recent completed turns retained in full |
| `CONTEXT_COMPACT_EVICTED` | `1`: retain evicted middle turns as text-only proprioceptive state + JSON action (no images, no `<think>` CoT) instead of dropping them |
| `CONTEXT_COMPACT_KEEP_IMAGES` | `0` (default): text-only state/action without images; `1` (with `CONTEXT_COMPACT_EVICTED=1`): keep user images and strip only `<think>` reasoning |
| `CONTEXT_TRIGGER_TOKENS` / `CONTEXT_TRIGGER_TURNS` | Lazy trigger gate: keep full context until uncompacted prompt reaches this token threshold or exceeds this many turns (e.g. `20` triggers from turn 21 onward) |
| `CONTEXT_MAX_MILESTONES` | Pin up to `N` proprioceptive milestone turns in full outside the first/recent window |
| `CONTEXT_TYPED_MILESTONES` | `1` (with `CONTEXT_MAX_MILESTONES > 0`): enable typed lifecycle-managed milestone slots (active grasp, failure/retry, stage completion) |

## General-Capability Evaluation (Optional)

Requires `bash scripts/install.sh evalscope`. Start vLLM servers on GPU nodes, then run EvalScope through the built-in router:

```bash
export WORK_DIR=/path/to/turborua-work MODEL=/path/to/model NAME=turborua RUN=$WORK_DIR/runs/eval/general
bash examples/eval/eval_general.sh serve                                # terminal 1
bash examples/eval/eval_general.sh run localhost:8000,localhost:8001    # terminal 2
```
