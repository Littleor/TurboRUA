from collections.abc import Callable
from typing import Any

import torch
from tensordict import TensorDict

from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.ulysses import slice_input_tensor
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


# under verl's own backend names, in place of verl's class: on the vendor's key, which the registry looks up before
# the device-only key verl's FSDP engine is registered on
@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device="cuda", vendor="nvidia")
class TurboRUAFSDPEngine(FSDPEngineWithLMHead):
    """verl's FSDP engine of a language model with a model family's portable training kernels on the module."""

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ) -> None:
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

        # verl's own config class (a reference policy's) has no kernels key: the engine is then verl's
        kernels_path = getattr(engine_config, "kernels", None)
        self.kernels = load_class_from_fqn(kernels_path, "actor.fsdp_config.kernels") if kernels_path else None
        # read by verl's guard: a family's fused forward returns the log-probs at score centering's head ids
        self.support_fused_score_centering = self.kernels is not None

    @classmethod
    def require_registered(cls, strategy: str) -> None:
        """Raise unless the engine registry builds this engine for a language model in this process."""
        engine_class = EngineRegistry.get_engine_cls("language_model", strategy)
        if engine_class is not cls:
            raise RuntimeError(
                f"actor.fsdp_config.strategy={strategy} builds {engine_class.__name__}, not {cls.__name__}: the actor "
                "would train without actor.fsdp_config.kernels"
            )

    def _build_module(self) -> torch.nn.Module:
        module = super()._build_module()
        if self.kernels is None:
            return module

        fused_kernel_options = self.model_config.fused_kernel_options
        fused_kernels_backend = fused_kernel_options.get("impl_backend") if fused_kernel_options is not None else None
        use_fused_kernels = self.model_config.use_fused_kernels

        self.kernels.install(
            module,
            fp32_residual=(self.engine_config.mixed_precision or {}).get("fp32_residual", False),
            use_fused_kernels=use_fused_kernels,
            fused_kernels_backend=fused_kernels_backend,
        )

        return module

    def prepare_model_inputs(self, micro_batch: TensorDict) -> tuple[dict, dict]:
        model_inputs, output_args = super().prepare_model_inputs(micro_batch)

        if self.has_fused_score_centering(micro_batch):
            # the rollout's top-K head, whose log-probs the fused forward returns next to the labels'
            head_ids = micro_batch["rollout_topk_ids"].values().unsqueeze(0)
            model_inputs["head_ids"] = slice_input_tensor(head_ids, dim=1) if self.use_ulysses_sp else head_ids

        return model_inputs, output_args

    def prepare_model_outputs(
        self, output: Any, output_args: dict, micro_batch: TensorDict, logits_processor_func: Callable
    ) -> dict:
        model_output = super().prepare_model_outputs(output, output_args, micro_batch, logits_processor_func)

        if self.has_fused_score_centering(micro_batch):
            # the centering term from the log-probs of the rollout's head that the fused forward returned
            outputs = logits_processor_func(train_head_log_probs=output.head_log_probs, data=micro_batch)
            cu_seqlens = micro_batch["input_ids"].offsets()
            for k, v in outputs.items():
                v = self._gather_and_unpad_packed(v.squeeze(0), output_args["pad_size"])
                model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

        return model_output

    def has_fused_score_centering(self, micro_batch: TensorDict) -> bool:
        """Whether the batch's score centering takes its term from the family's fused forward of packed inputs."""
        return (
            self.support_fused_score_centering
            and tu.get_non_tensor_data(data=micro_batch, key="score_centering", default=False)
            and tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
            and tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        )
