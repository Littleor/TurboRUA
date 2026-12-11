#!/usr/bin/env bash
# The training and rollout environment, $WORK_DIR/envs/verl: torch and vLLM on CUDA 13, verl from its patched checkout
# (3rdparty/verl) and TurboRUA, both editable, and what is compiled for a GPU: the CUDA toolkit inside the environment,
# FlashInfer's precompiled kernels and flash-attn 2.
#   WORK_DIR=<work dir> bash scripts/install.sh verl
#   NO_GPU=1: without what is compiled for a GPU, which is what the CPU tests need
#   CUDA_ARCH=<compute capability>: the GPU to compile for (e.g. 8.0 for A100, 9.0 for H100) when not the machine's own
#   MAX_JOBS=<n>: the parallel compile jobs of source builds
#   INSTALL_LMCACHE=1: optionally build and install the patched LMCache wheel (3rdparty/LMCache); off by default
set -euo pipefail

USER_FLASHINFER_CUBIN_WHEELS_URL=${FLASHINFER_CUBIN_WHEELS_URL:-}
# shellcheck source=../common.sh
source "$(dirname "$0")/../common.sh"
FLASHINFER_CUBIN_WHEELS_URL=${USER_FLASHINFER_CUBIN_WHEELS_URL:-$FLASHINFER_CUBIN_WHEELS_URL}

VERL_SRC=$ROOT/3rdparty/verl/src
VERL_ENV=$ENVS/verl
PYTHON=$VERL_ENV/bin/python
LMCACHE_DIR=$ROOT/3rdparty/LMCache
INSTALL_LMCACHE=${INSTALL_LMCACHE:-0}
# the parallel compile jobs of each source build on a machine with as many CPUs, unless MAX_JOBS names another number
FLASH_ATTN_2_JOB_N=64
LMCACHE_JOB_N=32

# for every install below: the versions TurboRUA runs with, each with the hashes of its files, and the versions that
# replace what another package requires
export UV_CONSTRAINT=$INSTALL_DIR/verl/constraints.txt
export UV_OVERRIDE=$INSTALL_DIR/verl/overrides.txt

# The parallel compile jobs of a source build whose own number is $1.
compile_job_n() {
  local cpu_n

  cpu_n=$(nproc)
  echo "${MAX_JOBS:-$((cpu_n < $1 ? cpu_n : $1))}"
}

# The environment's packages in one resolution: the GPU stack and what TurboRUA adds (the extra verl of pyproject.toml)
# with the requirements of verl, which is checked out at its pinned commit with the patches of 3rdparty/verl when it is
# missing. Then verl and TurboRUA, editable.
install_packages() {
  create_environment "$VERL_ENV" "$VERL_PYTHON_VERSION"
  bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh"

  uv pip install --python "$PYTHON" --torch-backend="$CUDA_TAG" \
    -r "$ROOT/pyproject.toml" --extra verl -r "$VERL_SRC/requirements.txt"
  uv pip install --python "$PYTHON" --no-deps -e "$VERL_SRC" -e "$ROOT"
}

# The compiler, nvvm and the remaining headers next to the library wheels torch brought, which makes the environment a
# complete CUDA_HOME for FlashInfer's JIT, torch extensions and the builds below: a machine needs no CUDA toolkit of its
# own. With them (the extra verl_gpu) FlashInfer's precompiled kernels, from its own index, and the builds' tools.
install_cuda_toolkit() {
  uv pip install --python "$PYTHON" --find-links "$FLASHINFER_CUBIN_WHEELS_URL" \
    -r "$ROOT/pyproject.toml" --extra verl_gpu
  link_cuda_toolkit "$CUDA_TOOLKIT"
}

# flash-attn 2 for the FSDP actor and SFT (removing padding and Ulysses sequence parallelism need its varlen kernels).
# It has no wheel for this torch on CUDA 13, so it is built for CUDA_ARCH, in the environment itself (no isolation).
install_flash_attn_2() {
  local inputs

  inputs=$(cat <(grep -E '^(flash-attn|torch)==' "$UV_CONSTRAINT") <(echo "$CUDA_ARCH $VERL_PYTHON_VERSION") |
    inputs_hash)
  if is_made_from "$VERL_ENV/.turborua_inputs_flash_attn_2" "$inputs"; then
    return
  fi

  CUDA_HOME=$CUDA_TOOLKIT \
    TORCH_CUDA_ARCH_LIST=$CUDA_ARCH \
    FLASH_ATTN_CUDA_ARCHS=${CUDA_ARCH//./} \
    FLASH_ATTENTION_FORCE_BUILD=TRUE \
    MAX_JOBS=$(compile_job_n "$FLASH_ATTN_2_JOB_N") \
    uv pip install --python "$PYTHON" --no-build-isolation --reinstall-package flash-attn \
    --refresh-package flash-attn flash-attn
  echo "$inputs" > "$VERL_ENV/.turborua_inputs_flash_attn_2"
}

# Optional patched LMCache wheel (3rdparty/LMCache), built only when INSTALL_LMCACHE=1.
install_lmcache() {
  local inputs wheel_dir wheels

  inputs=$(cat "$LMCACHE_DIR/UPSTREAM" "$LMCACHE_DIR"/patches/* "$LMCACHE_DIR"/scripts/*.sh \
    <(grep '^torch==' "$UV_CONSTRAINT") <(echo "$CUDA_ARCH $VERL_PYTHON_VERSION") | inputs_hash)
  wheel_dir=$WORK_DIR/wheels/lmcache-$inputs
  wheels=("$wheel_dir"/lmcache-*.whl)
  if [ ! -e "${wheels[0]}" ]; then
    LMCACHE_SRC=$WORK_DIR/src/LMCache \
      PYTHON=$PYTHON \
      CUDA_HOME=$CUDA_TOOLKIT \
      TORCH_CUDA_ARCH_LIST=$CUDA_ARCH \
      MAX_JOBS=$(compile_job_n "$LMCACHE_JOB_N") \
      bash "$LMCACHE_DIR/scripts/build_lmcache_wheel.sh" "$wheel_dir"
    wheels=("$wheel_dir"/lmcache-*.whl)
  fi

  if ! is_made_from "$VERL_ENV/.turborua_inputs_lmcache" "$inputs"; then
    uv pip install --python "$PYTHON" --reinstall-package lmcache "${wheels[0]}"
    echo "$inputs" > "$VERL_ENV/.turborua_inputs_lmcache"
  fi
}

# CUDA_ARCH: the compute capability the source builds target: the caller's, else the machine's first GPU's, else
# DEFAULT_CUDA_ARCH (8.0 for A100). A machine with the driver's tools and no GPU prints its error on stdout, so only a
# compute capability is taken from the output.
MACHINE_CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null |
  grep -m 1 -xE '[0-9]+\.[0-9]+' || true)
CUDA_ARCH=${CUDA_ARCH:-${MACHINE_CUDA_ARCH:-$DEFAULT_CUDA_ARCH}}

require_tools curl getent tar sha256sum git perl
install_uv
install_packages
if [ -z "${NO_GPU:-}" ]; then
  require_tools gcc g++
  # where the environment's CUDA wheels put the toolkit, among the packages of its Python
  CUDA_TOOLKIT=$("$PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
  install_cuda_toolkit
  install_flash_attn_2
  if [ "$INSTALL_LMCACHE" = 1 ]; then
    install_lmcache
  fi
fi
# The environment's test, under the variables its processes run with: FlashInfer makes its workspace when it is
# imported, under the home directory unless they name another place.
(
  export VERL_ENV LOCAL_DIR=$WORK_DIR/cache/environment_test
  # shellcheck source=../../gpu_process_variables.sh
  source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
  "$PYTHON" -m pytest "$ROOT/tests/test_training_environment_on_cpu.py"
)
