import importlib
import importlib.util

import pytest
from vllm.engine.arg_utils import EngineArgs

# what a run imports of the stack scripts/install.sh verl installed, and TurboRUA's modules that import the most of it
STACK_MODULES = ("numpy", "torch", "triton", "vllm", "ray", "transformers", "verl")
TURBORUA_MODULES = (
    "turborua.agent_loop.agent_loop",
    "turborua.envs.tool",
    "turborua.envs.libero.env",
    "turborua.rollout.server",
    "turborua.sft.main",
)
# vLLM's compiled operators, under the name of its build: the stable-ABI wheels ship the second
VLLM_OPS_MODULES = ("vllm._C", "vllm._C_stable_libtorch")


@pytest.mark.parametrize("module", STACK_MODULES + TURBORUA_MODULES)
def test_the_environment_imports_the_stack_and_turborua(module):
    importlib.import_module(module)


def test_vllm_ships_its_compiled_operators():
    assert any(importlib.util.find_spec(module) for module in VLLM_OPS_MODULES)


def test_vllm_takes_the_mamba_cache_mode_the_model_family_s_config_sets():
    assert hasattr(EngineArgs, "mamba_cache_mode")
