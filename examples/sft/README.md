# Cold-Start SFT (Qwen3.5-4B on 8×A100 80 GB)

[`run_sft.sh`](run_sft.sh) fine-tunes `Qwen/Qwen3.5-4B` on [`336labs/TurboRUA-Data`](https://huggingface.co/datasets/336labs/TurboRUA-Data) (or a custom per-source episode export) using BF16, ZeRO-2 and Ulysses sequence parallelism.

## Dataset Download

Download and restore `336labs/TurboRUA-Data` to `$WORK_DIR/datasets/TurboRUA-Data` (set `HF_TOKEN` if accessing a private repository):

```bash
export WORK_DIR=/path/to/turborua-work
bash scripts/download_dataset.sh
```

[`scripts/download_dataset.sh`](../../scripts/download_dataset.sh) downloads the Hugging Face dataset repository and runs its `restore_dataset.py`, which verifies `SHA256SUMS`, extracts `media/part-*.tar` into `$DATA_DIR/media/<sha256>.png`, verifies every image hash against `media_manifest.jsonl`, and checks all image references across the five configurations (~36 GB disk space including archives and extracted PNGs).

Available configurations in `336labs/TurboRUA-Data`:

| Configuration | Episodes | Description |
| --- | ---: | --- |
| `teacher_sampling` | 2,263 | Teacher-sampled trajectories with original reasoning |
| `student_sampling` | 367 | Student-sampled trajectories |
| `teacher_sampling_cleancot` | 2,263 | Paired teacher trajectories with cleaned reasoning |
| `expert_libero_official` | 266 | Expert-annotated official LIBERO demonstration trajectories |
| `expert_extra` | 392 | Additional expert-annotated trajectories |

## Recipe Details

- Each update trains on four complete episodes shared by all SP ranks. The sampler mixes tasks and sources by length quartile and keeps the final partial batch.
- The [chat template](../../turborua/models/qwen3_5/chat_template.jinja) retains every assistant turn's reasoning. The loss averages over all supervised tokens after the generation prompt through `<|im_end|>\n`, including the newline.
- The vision encoder is frozen except for the merger. AdamW uses a learning rate of `1e-5` for the language model and `5e-6` for the merger, weight decay `0.01` on matrices, and gradient clipping at `1.0`. The five-epoch cosine schedule starts with 5% linear warmup (rounded up). Seed: `20261204`.

## Episode Packing

ZeRO-2 packs episodes by default (`--pack-episodes`). After the model computes multimodal positions, the language model drops right padding and keeps only the trailing padding needed to split the sequence evenly across GPUs. FlashAttention, causal convolution, and DeltaNet each respect episode boundaries. Labels shift within each episode before packing, so no target crosses into the next episode.

On one node with **8×A100 80 GB**, Qwen3.5-4B took **5 h 01 min** with packing versus **8 h 12 min** with `--no-pack-episodes` (1.63× faster). We measured wall time from launch through saving checkpoint 3,288 at the end of epoch 4, including checkpoint writes. Both runs used BF16, ZeRO-2, Ulysses SP8, the four default sources (3,288 episodes), and the same five-epoch learning-rate schedule. The supervised token count and learning rate matched at every update. Different CUDA kernels can still produce small numerical differences.

## Usage

```bash
export WORK_DIR=/path/to/turborua-work
# After scripts/install.sh, install the SFT dependencies separately from the RL environment.
bash examples/sft/install.sh
# Optional: two ordinary updates and a longest-episode stress test. No checkpoint is saved.
RUN=$WORK_DIR/runs/sft/preflight bash examples/sft/run_sft.sh --preflight
RUN=$WORK_DIR/runs/sft/qwen3_5_4b_sft \
  bash examples/sft/run_sft.sh
```

To use right-padded batches instead, use a separate run directory:

```bash
RUN=$WORK_DIR/runs/sft/qwen3_5_4b_sft_padded \
  bash examples/sft/run_sft.sh --no-pack-episodes
```

The packing options apply only to the default ZeRO-2 backend. Packing requires FlashAttention 2, flash-linear-attention, and causal-conv1d from the installation steps above.

| Variable | Default | Meaning |
| --- | --- | --- |
| `WORK_DIR` | Required | Directory built by `scripts/install.sh` |
| `RUN` | Required | Unique output directory for checkpoints, exports, and logs |
| `DATA_DIR` | `$WORK_DIR/datasets/TurboRUA-Data` | Dataset directory prepared by `scripts/download_dataset.sh` |
| `MODEL` | `$WORK_DIR/models/Qwen3.5-4B` | Base model directory |
| `SOURCES` | `teacher_sampling student_sampling expert_libero_official expert_extra` | Space-separated dataset configurations to train on |
| `NPROC` / `SP` | `8` / `8` | GPUs and Ulysses sequence-parallel size |
| `SFT_BACKEND` | `zero2` | One SP group (`SP=NPROC`), or `fsdp2` for the packed veRL trainer |
| `PROJECT_NAME` / `EXPERIMENT_NAME` | `turborua-sft` / `$(basename "$RUN")` | SwanLab project and run name (both backends) |
| `SWANLAB_ENV_FILE` / `SWANLAB_MODE` | `$WORK_DIR/secrets/swanlab.env` / `cloud` | Optional SwanLab key file and mode (`cloud`, `online`, `local`, `offline`, `disabled`; skipped in `--preflight`) |

The default backend logs to SwanLab automatically when `SWANLAB_API_KEY` is present (or pass `--no-swanlab` / `LOGGER='[console]'` to disable it), saves every epoch as a Hugging Face checkpoint under `$RUN/ckpt/checkpoint-<step>` (linked at `$RUN/models/epoch_<k>`), and retains DeepSpeed resume state only on the latest saved epoch checkpoint. Re-run the same command to resume from the latest checkpoint.

### Optional FSDP2 Backend

With `SFT_BACKEND=fsdp2`, `TOKENS_PER_GPU` sets the micro-batch token budget (default 81920). Extra positional arguments are Hydra overrides of [config.yaml](../../turborua/sft/config.yaml), e.g. `loss.cot_weight=0.5`.

To re-export the latest FSDP2 checkpoint, set `RUN` to your FSDP2 run directory and use a new target directory:

```bash
export WORK_DIR=/path/to/turborua-work
RUN="$WORK_DIR/runs/sft/qwen3_5_4b_sft_fsdp2"
STEP=$(cat "$RUN/ckpt/latest_checkpointed_iteration.txt")
PYTHONPATH="$PWD:$PWD/3rdparty/verl/src" "$WORK_DIR/envs/verl/bin/python" -m turborua.sft.export \
  --checkpoint "$RUN/ckpt/global_step_$STEP" \
  --model "$WORK_DIR/models/Qwen3.5-4B" \
  --chat-template turborua/models/qwen3_5/chat_template.jinja \
  --fp32-modules visual A_log \
  --target "$RUN/models/manual_step_$STEP"
```
