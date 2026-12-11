# Installation

[`scripts/install.sh`](../../scripts/install.sh) builds the base environments, simulator checkouts, and model cache under a single `WORK_DIR` outside `$HOME`. The default ZeRO-2 SFT backend requires a separate install step.

## Requirements

- **GPU**: NVIDIA GPUs with a CUDA 13-capable driver (e.g., 8×A100 80 GB for SFT and Stage 1 RL; 4–8 GPUs for evaluation).
- **OS**: Linux on `x86_64` or `aarch64`.
- **Host tools**: `bash` >= 4.4, `git`, `curl`, `tar`, `patch`, `perl`, `gcc`, and `g++`.
- **Network** during install: PyPI, PyTorch wheel index, GitHub, conda-forge, Hugging Face Hub, and FlashInfer wheel index.

The installer manages its own `uv`, `micromamba`, and Python builds inside `$WORK_DIR`.

## Quick Install

On a GPU node:

```bash
git clone https://github.com/Littleor/TurboRUA.git && cd TurboRUA
export WORK_DIR=/path/to/turborua-work
bash scripts/install.sh libero_run
```

`libero_run` sets up the shared environment for SFT, Stage 1 RL, and LIBERO / LIBERO-Para evaluation, then verifies the installation:

1. Downloads `Qwen/Qwen3.5-4B` from the Hugging Face Hub to `$WORK_DIR/models/Qwen3.5-4B`.
2. Builds the LIBERO simulator environment (`$WORK_DIR/envs/libero`) and software-rendering Mesa (`$WORK_DIR/envs/mesa`).
3. Builds the training and rollout environment (`$WORK_DIR/envs/verl`): PyTorch, vLLM, patched veRL (`3rdparty/verl`), `flash-attn` 2, FlashInfer cubins, and `turborua` (editable).
4. Runs GPU environment checks (`tests/test_training_environment_on_gpu.py`) and executes one LIBERO simulator action (`turborua.sim.checker`).

A successful install ends with:

```text
LiberoEnv: <n> native actions in <t> s, frames [(512, 512), (512, 512)]
```

### Installing ZeRO-2 for SFT

After `libero_run`, install the default SFT backend's dependencies into `$WORK_DIR/envs/sft`. This leaves the RL environment unchanged. Skip this step for FSDP2 SFT, RL, or evaluation only.

```bash
bash examples/sft/install.sh
```

### Installing LIBERO-Plus

For LIBERO-Plus evaluation, install its separate simulator environment (which also installs ImageMagick for sensor noise and downloads the LIBERO-Plus scene assets):

```bash
WORK_DIR=/path/to/turborua-work bash scripts/install.sh libero_plus
```

### Optional SwanLab Logging

```bash
$WORK_DIR/bin/uv pip install --python "$WORK_DIR/envs/verl/bin/python" swanlab
```

Store `export SWANLAB_API_KEY=...` in `$WORK_DIR/secrets/swanlab.env` (`chmod 600`) outside the repository.

## Targets

| Target | Installs |
| --- | --- |
| `libero_run` | Model + `libero` + `verl` + GPU & simulator verification |
| `verl` | Training and rollout environment (`$WORK_DIR/envs/verl`; pass `INSTALL_LMCACHE=1` to also build optional LMCache) |
| `libero` | LIBERO simulator environment + Mesa (`$WORK_DIR/envs/libero`) |
| `libero_plus` | LIBERO-Plus simulator environment + Mesa + ImageMagick + assets (`$WORK_DIR/envs/libero_plus`) |
| `libero_pro` | Optional LIBERO-PRO simulator environment + Mesa (`$WORK_DIR/envs/libero_pro`) |
| `robodojo` | Optional Ray environment for RoboDojo simulator nodes (`$WORK_DIR/envs/robodojo`) |
| `robolab` | Optional RoboLab runtime and environment (`$WORK_DIR/envs/robolab`) |
| `evalscope` | Optional general-capability VLM/LLM evaluation environment and datasets (`$WORK_DIR/envs/evalscope`) |
| `numactl` | Optional `numactl` and `numastat` via conda-forge (needed only if enabling LMCache sidecars) |
| `mesa` | Mesa software EGL renderer (`$WORK_DIR/envs/mesa`) |
| `imagemagick` | ImageMagick for LIBERO-Plus sensor noise (`$WORK_DIR/envs/imagemagick`) |

## Environment Variables

| Variable | Target | Meaning |
| --- | --- | --- |
| `WORK_DIR` | all | Work directory outside `$HOME` (required) |
| `MODEL_FILE` | `libero_run`, `download_model.sh` | Model config file (default: `examples/models/qwen3_5_4b.sh`) |
| `CUDA_ARCH` | `verl`, `libero_run` | Target compute capability when compiling without a local GPU (auto-detected on GPU nodes; fallback `8.0`) |
| `MAX_JOBS` | `verl`, `libero_run` | Parallel compile jobs for `flash-attn` (default: `min(nproc, 64)`) |
| `NO_GPU=1` | `verl` | Skip CUDA toolkit and `flash-attn` source build (enough for CPU tests) |

## Next Steps

- [Quick Start](quickstart.md)
