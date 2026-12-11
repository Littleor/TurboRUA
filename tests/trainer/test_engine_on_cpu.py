from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from turborua.models.kernels import TrainingKernels
from turborua.trainer.config import TurboRUAFSDPEngineConfig
from turborua.trainer.engine import TurboRUAFSDPEngine
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.engine import EngineRegistry, FSDPEngineWithLMHead

# the fake below by class path, as fsdp_config names the kernels
KERNELS = f"{__name__}.FakeKernels"
EVENTS = []  # what the fake was asked to do, in order


class FakeKernels(TrainingKernels):
    """Training kernels that record what the engine asks of them."""

    @classmethod
    def install(cls, module, fp32_residual, use_fused_kernels, fused_kernels_backend) -> None:
        EVENTS.append(("install", fp32_residual, use_fused_kernels, fused_kernels_backend))


@pytest.fixture
def events():
    """The fake's record, empty at the start of a test."""
    EVENTS.clear()

    return EVENTS


@pytest.fixture
def nvidia_gpu(monkeypatch):
    """The engine registry's lookup as on an NVIDIA GPU machine."""
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "nvidia")


class EngineUnderTest:
    """A TurboRUAFSDPEngine without verl's constructor, which needs a process group."""

    @staticmethod
    def of(kernels=None, **engine_config) -> TurboRUAFSDPEngine:
        engine = object.__new__(TurboRUAFSDPEngine)
        engine.kernels = kernels
        engine.support_fused_score_centering = kernels is not None
        engine.use_remove_padding = True
        engine.use_ulysses_sp = False
        engine.engine_config = SimpleNamespace(mixed_precision={"fp32_residual": True}, **engine_config)
        engine.model_config = SimpleNamespace(
            fused_kernel_options={"impl_backend": "torch"}, use_fused_kernels=True, enable_gradient_checkpointing=True
        )

        return engine


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_the_registry_builds_turborua_s_engine_for_a_language_model_only(nvidia_gpu, strategy):
    assert EngineRegistry.get_engine_cls("language_model", strategy) is TurboRUAFSDPEngine
    assert not issubclass(EngineRegistry.get_engine_cls("value_model", strategy), TurboRUAFSDPEngine)


def test_a_config_with_kernels_refuses_to_build_another_engine(monkeypatch, nvidia_gpu, events):
    assert TurboRUAFSDPEngineConfig(strategy="fsdp2", kernels=KERNELS).kernels == KERNELS
    # the driver builds the config too: it does not import the kernels to do so
    assert events == []

    # a vendor without an engine of its own: the registry falls back to the device's, which is verl's
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "another")
    with pytest.raises(RuntimeError, match="FSDPEngineWithLMHead, not TurboRUAFSDPEngine"):
        TurboRUAFSDPEngineConfig(strategy="fsdp2", kernels=KERNELS)
    # without TurboRUA's keys the engine it builds is verl's in what it does: nothing to refuse
    TurboRUAFSDPEngineConfig(strategy="fsdp2")


def test_an_fp32_residual_stream_needs_kernels(nvidia_gpu):
    with pytest.raises(
        ValueError, match="actor.fsdp_config.mixed_precision.fp32_residual requires actor.fsdp_config.kernels"
    ):
        TurboRUAFSDPEngineConfig(strategy="fsdp2", mixed_precision={"fp32_residual": True})


def test_the_engine_installs_the_kernels_on_the_module_verl_built(monkeypatch, events):
    monkeypatch.setattr(FSDPEngineWithLMHead, "_build_module", lambda self: events.append(("verl",)) or "module")

    assert EngineUnderTest.of(FakeKernels)._build_module() == "module"
    assert events == [("verl",), ("install", True, True, "torch")]

    events.clear()
    assert EngineUnderTest.of()._build_module() == "module"
    assert events == [("verl",)]


@pytest.mark.parametrize("has_kernels", [True, False])
def test_fused_score_centering_takes_its_term_from_the_kernels_forward_only(has_kernels):
    lengths = torch.tensor([3, 2])
    tokens, head_size = int(lengths.sum()), 4
    offsets = torch.cat([torch.tensor([0]), lengths.cumsum(0)])
    micro_batch = TensorDict(
        {"input_ids": torch.nested.nested_tensor_from_jagged(torch.zeros(tokens, dtype=torch.long), offsets=offsets)},
        batch_size=[],
    )
    tu.assign_non_tensor(
        micro_batch,
        use_remove_padding=True,
        use_fused_kernels=True,
        pad_mode=DatasetPadMode.NO_PADDING,
        score_centering=True,
    )
    # a fused forward's output on the packed tokens: no logits, the log-probs at the rollout's head ids
    output = SimpleNamespace(
        log_probs=torch.zeros(1, tokens),
        entropy=torch.zeros(1, tokens),
        head_log_probs=torch.randn(1, tokens, head_size),
    )
    output_args = {"input_ids_rmpad_rolled": None, "temperature_rmpad": None, "pad_size": 0}
    engine = EngineUnderTest.of(FakeKernels if has_kernels else None)

    def centering(train_head_log_probs, data):
        return {"sc_correction": train_head_log_probs.sum(-1)}

    assert bool(engine.has_fused_score_centering(micro_batch)) is has_kernels
    if has_kernels:
        model_output = engine.prepare_model_outputs(output, output_args, micro_batch, centering)
        assert torch.equal(model_output["sc_correction"].values(), output.head_log_probs[0].sum(-1))
    else:
        # verl's engine in all it does: it has no fused forward that returns the head's log-probs
        with pytest.raises(NotImplementedError, match="score_centering=True is not supported with use_fused_kernels"):
            engine.prepare_model_outputs(output, output_args, micro_batch, centering)
