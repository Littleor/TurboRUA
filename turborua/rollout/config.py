from dataclasses import dataclass, field

from verl.workers.config import RolloutConfig


@dataclass
class TurboRUARolloutConfig(RolloutConfig):
    """verl's rollout config with the keys of TurboRUA's vLLM server, its worker extension and its weight sync."""

    VLLM_NAME = "vllm"  # verl's rollout name of vLLM's replicas, under which TurboRUA's replica registers
    NCCL_BACKEND = "nccl"  # verl's name of the NCCL checkpoint engine, under which TurboRUA's engine registers
    # the module that registers TurboRUA's NCCL engine as the backend nccl
    # (rollout.checkpoint_engine.custom_backend_module)
    NCCL_BACKEND_MODULE = "turborua.rollout.checkpoint_engine"

    # weights the vLLM replicas keep in fp32 instead of dtype, by substrings of their names: built in fp32, then loaded
    # and synced in fp32. The sync casts every other weight to dtype, so a weight vLLM itself keeps in fp32 belongs
    # here too.
    fp32_modules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()

        # without the module, backend=nccl is verl's own engine, which sends every weight in the trainer's dtype and
        # keeps the allocator's cache
        engine_config = self.checkpoint_engine
        if (
            engine_config.backend == self.NCCL_BACKEND
            and engine_config.custom_backend_module != self.NCCL_BACKEND_MODULE
        ):
            raise ValueError(
                "rollout.checkpoint_engine.backend=nccl requires rollout.checkpoint_engine.custom_backend_module="
                f"{self.NCCL_BACKEND_MODULE}: the module registers TurboRUA's NCCL engine under that name."
            )
