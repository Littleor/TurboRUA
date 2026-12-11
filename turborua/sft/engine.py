from dataclasses import dataclass

import torch

from turborua.trainer.config import TurboRUAFSDPEngineConfig
from turborua.trainer.engine import TurboRUAFSDPEngine
from verl.workers.config import FSDPEngineConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine import EngineRegistry


@dataclass
class TurboRUASFTEngineConfig(TurboRUAFSDPEngineConfig):
    """TurboRUA's FSDP engine config with what SFT trains of a vision-language model's vision tower."""

    # the vision encoder keeps its weights but for its merger, the projection into the language model
    freeze_vision_encoder: bool = True
    # the merger's learning rate, as a fraction of optim.lr
    vision_merger_lr_ratio: float = 0.5

    def __post_init__(self) -> None:
        # verl's checks; TurboRUA's own would require its RL engine, where the SFT engine is the one to build
        FSDPEngineConfig.__post_init__(self)
        TurboRUASFTEngine.require_registered(self.strategy)


# under a vendor key of its own, which turborua/sft/main.py has verl look up (VERL_ENGINE_VENDOR): RL keeps its engine
@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device="cuda", vendor="turborua_sft")
class TurboRUASFTEngine(TurboRUAFSDPEngine):
    """TurboRUA's FSDP engine, the RL actor's, with SFT's parameters: the vision encoder frozen but for its merger, which
    trains at a fraction of the learning rate, and no weight decay on biases and norms (the 1-d weights)."""

    VENDOR = "turborua_sft"
    VISION_PREFIX = "model.visual."  # the vision tower's parameters
    MERGER_PREFIX = "model.visual.merger."  # its merger's

    def _build_module(self):
        module = super()._build_module()

        if self.engine_config.freeze_vision_encoder:
            for name, parameter in module.named_parameters():
                if name.startswith(self.VISION_PREFIX) and not name.startswith(self.MERGER_PREFIX):
                    parameter.requires_grad_(False)

        return module

    def _build_optimizer(self, module):
        # one group per learning rate and weight decay; FSDP2 keeps the parameters' names and their logical shapes
        config = self.optimizer_config
        groups = {}
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            lr = config.lr * (self.engine_config.vision_merger_lr_ratio if name.startswith(self.MERGER_PREFIX) else 1)
            weight_decay = config.weight_decay if parameter.ndim > 1 else 0.0
            groups.setdefault((lr, weight_decay), []).append(parameter)

        # optim.lr's groups first: verl reports the first group's learning rate
        groups = dict(sorted(groups.items(), key=lambda item: -item[0][0]))
        if torch.distributed.get_rank() == 0:
            for (lr, decay), params in groups.items():
                print(f"optimizer group lr={lr:g} weight_decay={decay:g}: {sum(p.numel() for p in params):,} weights")

        return build_optimizer(
            [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()], config
        )
