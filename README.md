<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="TurboRUA" width="300">
</picture>

### Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents

[![TurboRUA-RL on the RUA Leaderboard (4B models)](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/turborua-4b-rl/size.svg)](https://leaderboard.ieai.cc/?size=4B#board)
[![TurboRUA-SFT on the RUA Leaderboard (4B models)](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/turborua-4b-sft/size.svg)](https://leaderboard.ieai.cc/?size=4B#board)
<!-- <a href="https://littleor.github.io/RUA-Leaderboards/model/turborua-4b-rl/"><img src="https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/turborua-4b-rl.svg" alt="TurboRUA-RL on the RUA Leaderboard"></a> -->
<!-- <a href="https://littleor.github.io/RUA-Leaderboards/model/turborua-4b-sft/"><img src="https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/turborua-4b-sft.svg" alt="TurboRUA-SFT on the RUA Leaderboard"></a> -->

<a href="https://littleor.github.io/TurboRUA/"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2612.21840"><img src="assets/badges/paper.svg" alt="TurboRUA Paper (arXiv)"></a>
<a href="https://huggingface.co/collections/336labs/turborua"><img src="assets/badges/huggingface-models.svg" alt="Hugging Face Models"></a>
<a href="https://huggingface.co/datasets/336labs/TurboRUA-Data"><img src="assets/badges/huggingface-datasets.svg" alt="Hugging Face Datasets"></a>

</div>

**TurboRUA** is a framework for training and running compact, tool-free robot-use agents (RUAs). Our agent uses Qwen3.5-4B to generate robot actions directly from language instructions, RGB images, robot states, and interaction history, without external perception tools or motion primitives.

<p align="center"><img src="assets/overview.png" width="100%" alt="TurboRUA overview"></p>

- **Train efficiently.** Training takes 344 A100 GPU-hours on a single 8×A100 node (8 h SFT + 35 h RL; ~5 h SFT with episode packing).
- **Think faster.** TurboRUA (RL) averages 8.62 s per action on one RTX 5090, 3.6× faster than 27B PEAR (31.02 s).
- **Act better.** TurboRUA (RL) achieves 74.7% success on LIBERO, on par with 27B PEAR (74.4%). It outperforms both PEAR and the tool-augmented CaPtain-4B on unseen LIBERO-Plus perturbations (68.9%) and LIBERO-Para object-reference paraphrases (63.3%).

We train in two stages: **multi-source supervised fine-tuning (SFT)** on teacher, expert, and student trajectories, followed by **online reinforcement learning (RL)** in simulation. At inference, **test-time context management** keeps key turns in full and compacts the rest of the interaction history to robot states and actions.

## News

- **2026-12-24:** TurboRUA joined the [RUA Leaderboard](https://littleor.github.io/RUA-Leaderboards/), where [TurboRUA (RL)](https://littleor.github.io/RUA-Leaderboards/model/turborua-4b-rl/) ranks 2nd and [TurboRUA (SFT)](https://littleor.github.io/RUA-Leaderboards/model/turborua-4b-sft/) ranks 6th on LIBERO.
- **2026-12-17:** [Episode packing](examples/sft/README.md#episode-packing) is now the default for ZeRO-2 SFT, cutting time to the epoch 4 checkpoint from 8 h 12 min to 5 h 01 min on 8×A100 80 GB (1.63× speedup).
- **2026-12-14:** We released the [TurboRUA paper](https://arxiv.org/abs/2612.21840) and open-sourced our [training and evaluation code](https://github.com/Littleor/TurboRUA), [model checkpoints](https://huggingface.co/collections/336labs/turborua), and [training dataset](https://huggingface.co/datasets/336labs/TurboRUA-Data).

## Release

- [x] [Paper (arXiv)](https://arxiv.org/abs/2612.21840)
- [x] Model checkpoints
- [x] Training data
- [x] Training and evaluation code

## Installation

Use [`scripts/install.sh`](scripts/install.sh) to set up the base environments under one `WORK_DIR` (outside `$HOME`). The [SFT instructions](#1-multi-source-sft) include the separate ZeRO-2 install step. See [`docs/getting_started/installation.md`](docs/getting_started/installation.md) for full requirements and options.

```bash
git clone https://github.com/Littleor/TurboRUA.git && cd TurboRUA
export WORK_DIR=/path/to/turborua-work

# Base model (Qwen/Qwen3.5-4B) + LIBERO simulator + veRL/vLLM training environment + GPU & sim checks
bash scripts/install.sh libero_run

# Optional: LIBERO-Plus simulator environment (for LIBERO-Plus evaluation)
bash scripts/install.sh libero_plus
```

To enable SwanLab logging, install the optional extra and place `export SWANLAB_API_KEY=...` in `$WORK_DIR/secrets/swanlab.env` (mode `600`):

```bash
$WORK_DIR/bin/uv pip install --python "$WORK_DIR/envs/verl/bin/python" swanlab
```

## Training

### 1. Multi-Source SFT

Download and verify the SFT dataset ([`336labs/TurboRUA-Data`](https://huggingface.co/datasets/336labs/TurboRUA-Data)) into `$WORK_DIR/datasets/TurboRUA-Data` (~36 GB disk space after extracting image shards):

```bash
export WORK_DIR=/path/to/turborua-work
bash scripts/download_dataset.sh
```

Fine-tune `Qwen/Qwen3.5-4B` on a single 8×A100 80 GB node with ZeRO-2, Ulysses SP8, and a frozen vision encoder (merger trained at 0.5× LR). By default, [`examples/sft/run_sft.sh`](examples/sft/run_sft.sh) reads `$WORK_DIR/datasets/TurboRUA-Data` with `SOURCES="teacher_sampling student_sampling expert_libero_official expert_extra"` and uses [`turborua/models/qwen3_5/chat_template.jinja`](turborua/models/qwen3_5/chat_template.jinja) so every assistant turn keeps its reasoning in context. Each epoch end is exported as a Hugging Face checkpoint under `$RUN/models/epoch_<k>`. See [`examples/sft/README.md`](examples/sft/README.md).

```bash
export WORK_DIR=/path/to/turborua-work
bash examples/sft/install.sh
RUN=$WORK_DIR/runs/sft/qwen3_5_4b_sft \
  bash examples/sft/run_sft.sh
```

ZeRO-2 packs episodes by default. Pass `--no-pack-episodes` to use right-padded batches.

### 2. Online RL

Starting from TurboRUA (SFT), run online GRPO across all four LIBERO suites (`turborua/envs/libero/configs/libero_stage1.json`) on one 8×A100 node (6 rollout GPUs + 2 FSDP2 trainer GPUs).

The **process reward** tracks task milestones using privileged simulator states. **Token-level advantage assignment** penalizes degenerate generation. For episodes with the same process reward, the **efficiency-oriented advantage adjustment** (`efficiency_beta=0.5`) favors fewer actions and simulator steps. A KL penalty (`low_var_kl`, `kl_loss_coef=0.01`) keeps the policy close to the frozen SFT reference. See [`examples/rl/README.md`](examples/rl/README.md).

Start the two logical Ray nodes (keep running in terminal 1):

```bash
export WORK_DIR=/path/to/turborua-work
bash examples/rl/start_ray.sh
```

Launch online RL (terminal 2):

```bash
export WORK_DIR=/path/to/turborua-work
MODEL=$WORK_DIR/runs/sft/qwen3_5_4b_sft/models/epoch_4 \
RUN=$WORK_DIR/runs/rl/stage1 \
  bash examples/rl/run_stage1.sh
```

Export a saved RL checkpoint to a Hugging Face model directory (preserving `fp32` modules `visual` and `A_log`). This example uses the actor weights retained at step 60:

```bash
export WORK_DIR=/path/to/turborua-work
STEP=60
bash scripts/export_checkpoint.sh \
  "$WORK_DIR/runs/rl/stage1/keep/global_step_$STEP" \
  "$WORK_DIR/models/turborua-stage1-step$STEP"
```

## Evaluation

Start a rollout-only Ray node on your own GPU machine (terminal 1; `LIBERO_SERVERS_PER_NODE=16` or match your CPU cores):

```bash
export WORK_DIR=/path/to/turborua-work
export PORT=6391 LIBERO_SERVERS_PER_NODE=32
bash scripts/start_ray_node.sh rollout
```

Run evaluation from terminal 2 (set `GPUS_PER_NODE` to match your machine, e.g. `4` or `8`). Results and summaries are written to `$RUN/val_dumps/eval_<step>.jsonl` and `$RUN/val_dumps/eval_<step>_summary.json`. Re-running with the same `RUN` resumes automatically. See [`examples/eval/README.md`](examples/eval/README.md).

```bash
export WORK_DIR=/path/to/turborua-work
export RAY_ADDRESS=127.0.0.1:6391
export GPUS_PER_NODE=8
export EVAL_STEP=60
export MODEL="$WORK_DIR/models/turborua-stage1-step$EVAL_STEP"

# LIBERO (default: fixed 400-episode subset; full 2,000: EPISODES=$PWD/turborua/envs/libero/configs/libero_all.json)
RUN=$WORK_DIR/runs/eval/libero \
  bash examples/eval/eval_libero.sh

# LIBERO-Plus (default: 280-episode subset; full 10,030: all.json)
RUN=$WORK_DIR/runs/eval/libero_plus \
  bash examples/eval/eval_libero_plus.sh

# LIBERO-Para (259 object-reference paraphrases; full 4,092: libero_para.json)
EPISODES=$PWD/turborua/envs/libero/configs/libero_para_obj.json \
RUN=$WORK_DIR/runs/eval/libero_para_obj \
  bash examples/eval/eval_libero.sh
```

### Test-Time Context Management

The evaluation scripts keep the full history by default. With the [paper's settings](examples/eval/README.md#training-free-sliding-context-window-inference), context compaction starts once the history exceeds 20 turns. The agent retains the first turn, the three most recent turns, and up to four **sink turns** marking key events such as grasps or slips in full. For all other turns, it keeps only the textual robot state and action.

Optional evaluators for LIBERO-PRO, RoboDojo, RoboLab-120, and general-capability EvalScope benchmarks are also included under [`examples/eval/`](examples/eval/README.md).

## Repository Structure

```text
TurboRUA/
├── turborua/                  # Core Python package
│   ├── sft/                   # Multi-turn episode SFT trainer, dataset, FSDP engine & HF export
│   ├── trainer/               # Online RL trainer, token-level advantages, efficiency adjustment, replay buffer
│   ├── agent_loop/            # Multi-turn agent loop, test-time context management, degeneration/repetition detectors
│   ├── rollout/               # vLLM async server, fp32 module preservation, NCCL weight sync, optional LMCache
│   ├── eval/                  # Embodied rollout evaluator & optional general EvalScope runner
│   ├── envs/                  # LIBERO (with privileged milestones), LIBERO-Plus, LIBERO-PRO, RoboDojo, RoboLab
│   ├── models/qwen3_5/        # Portable Qwen3.5 precision/training kernels & tool parser
│   ├── sim/                   # Process-isolated simulator server pool & client
│   ├── monitor/               # Live progress tracker & terminal/JSON monitor
│   ├── configs/               # Base, RL training, embodied evaluation, and general evaluation Hydra configs
│   └── utils/                 # Logging, model merger, Ray & FD-table helpers
├── examples/
│   ├── models/qwen3_5_4b.sh   # Qwen3.5-4B model & hardware settings
│   ├── sft/                   # Multi-source SFT recipe
│   ├── rl/                    # Single-node Ray launcher & online RL recipe
│   └── eval/                  # LIBERO / LIBERO-Plus / LIBERO-Para (+ optional PRO/RoboDojo/RoboLab/General)
├── scripts/                   # Reproducible uv/conda-forge installer, model & dataset download, Ray & export
├── 3rdparty/                  # Pinned upstream veRL (and optional disabled LMCache) patch stacks
├── docs/                      # Installation & quick-start guides
└── tests/                     # CPU, GPU, and simulator test suite
```

## Citation

```bibtex
@misc{zhang2026thinkfasteractbetter,
  title         = {Think Faster, Act Better: Scaling Down Tool-Free Robot-Use Agents},
  author        = {Dengming Zhang and Jun-Tao Tang and Kengyi Wang and Xiru Hu and Chenyu Wang and Minghao Liu and Enrong Xie and Yilin Yang and Mingda Chen},
  year          = {2026},
  eprint        = {2612.21840},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.21840},
}
```
