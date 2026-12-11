# Online RL — Stage 1 (Qwen3.5-4B on 8×A100 80 GB)

[`run_stage1.sh`](run_stage1.sh) runs online RL on a single 8×A100 80 GB node from a cold-start SFT checkpoint, using two logical Ray nodes started by [`start_ray.sh`](start_ray.sh) (default: 6 rollout GPUs + 2 FSDP2 trainer GPUs).

## Recipe Details

- **Episodes**: [`turborua/envs/libero/configs/libero_stage1.json`](../../turborua/envs/libero/configs/libero_stage1.json) covers all four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) weighted by task difficulty (50 / 25 / 10 trials per task).
- **Separate-async rollout & training**: 6 TP1 vLLM replicas (`SESSIONS_PER_REPLICA=16`, `GPU_MEMORY_UTILIZATION=0.90`, 96 concurrent sessions and 96 CPU-rendered LIBERO simulator servers) generate trajectories asynchronously while 2 FSDP2 trainer GPUs update on `BATCH=8` groups × `N=8` rollouts (`MAX_PROMPT=4096`, `MAX_RESPONSE=160000`, `TURN_TOKENS=40000`, `STEPS=150`).
- **Advantage & rewards (`grpo_progress`)**:
  - **Privileged milestone process reward** (`PROCESS_REWARD=1`): assigns each trajectory's highest milestone progress to the turn that achieved it, with unnormalized GRPO differences (`norm_adv_by_std_in_grpo=false`) and failure-prefix floor (`failure_prefix_floor=true`).
  - **Token-level degeneration & failed-turn penalty** (`FAILED_TURN_PENALTY=1`): marks parse failures, budget loops, and degenerated reasoning (from exact onset token) with advantage capped at `-1.0`.
  - **Outcome-preserving action-efficiency reward** (`EFFICIENCY_BETA=0.5`, `efficiency_gap_fraction=0.49`, `efficiency_slots_per_eight=2`): ranks peers within identical outcome tiers by action chunks and simulator steps while strictly preserving outcome ordering.
- **KL regularization & precision**: `low_var_kl` (`KL_COEF=0.01`) to the starting SFT model (reference weights offloaded to host between passes), `loss_agg_mode=seq-mean-token-mean`, bypass-mode REINFORCE with score centering (`topk_log_probs=32`), FP32 vision tower / residual stream / head logits, activation offload, and host-offloaded AdamW states (`lr=1e-6`).
- **Checkpoints**: Saves every `SAVE_FREQ=5` steps (keeping the latest 2 full checkpoints with optimizer state in `$RUN/ckpt/`) and hard-links actor weights every `KEEP_EVERY=5` steps into `$RUN/keep/`.

## Usage

Terminal 1 — start Ray (keep running):

```bash
export WORK_DIR=/path/to/turborua-work
bash examples/rl/start_ray.sh
```

Terminal 2 — launch Stage 1 RL:

```bash
export WORK_DIR=/path/to/turborua-work
MODEL=$WORK_DIR/runs/sft/qwen3_5_4b_sft/models/epoch_4 \
RUN=$WORK_DIR/runs/rl/stage1 \
  bash examples/rl/run_stage1.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `WORK_DIR` | Required | Directory built by `scripts/install.sh` |
| `MODEL` | Required | Cold-start SFT checkpoint directory |
| `RUN` | Required | Run output directory (re-running resumes from `$RUN/ckpt`) |
| `EPISODES` | `turborua/envs/libero/configs/libero_stage1.json` | Episode config file(s), comma-separated |
| `STEPS` / `BATCH` / `N` | `150` / `8` / `8` | Training steps, groups per step, rollouts per group |
| `TRAINER_GPUS_PER_NODE` | `2` | Trainer GPUs (must match `start_ray.sh`) |
| `SESSIONS_PER_REPLICA` | `16` | Concurrent sessions per rollout GPU |
| `KL_COEF` | `0.01` | KL regularization weight to the SFT reference policy |
| `SAVE_FREQ` / `KEEP_EVERY` | `5` / `5` | Checkpoint save interval / permanent actor weight archive interval |

Extra positional arguments are Hydra overrides of [`turborua/configs/training.yaml`](../../turborua/configs/training.yaml). Restart `start_ray.sh` between independent runs so the detached progress tracker starts cleanly.

### Exporting a Checkpoint for Evaluation

```bash
WORK_DIR=/path/to/turborua-work \
  bash scripts/export_checkpoint.sh \
    $WORK_DIR/runs/rl/stage1/keep/global_step_60 \
    $WORK_DIR/models/turborua-stage1-step60
```
