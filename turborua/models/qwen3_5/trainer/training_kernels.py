from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionAttention

from turborua.models.kernels import TrainingKernels
from turborua.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
from turborua.models.qwen3_5.trainer.head import Fp32Head
from turborua.models.qwen3_5.trainer.residual_stream import Fp32ResidualStream
from turborua.models.qwen3_5.trainer.rms_norm import PreciseRMSNorm
from turborua.models.qwen3_5.trainer.vision_attention import BatchedVisionAttention


class Qwen3_5TrainingKernels(TrainingKernels):
    """The portable training kernels of a Qwen3.5 actor (fsdp_config.kernels): batched vision attention, the residual
    stream and the head's logits in fp32, and precise RMSNorms."""

    MODEL_TYPES = ("qwen3_5", "qwen3_5_moe")  # the dense and the mixture-of-experts architecture
    FUSED_KERNELS_BACKEND = "torch"  # the backend of verl's fused kernels whose forward the family replaces

    @classmethod
    def install(cls, module, fp32_residual: bool, use_fused_kernels: bool, fused_kernels_backend: str | None) -> None:
        if module.config.model_type not in cls.MODEL_TYPES:
            raise NotImplementedError(f"{cls.__name__} are for Qwen3.5, not {module.config.model_type}")

        BatchedVisionAttention.install(Qwen3_5VisionAttention)
        BatchedVisionAttention.install(Qwen3_5MoeVisionAttention)
        if fp32_residual:
            Fp32ResidualStream.install(module)
        if use_fused_kernels:
            Fp32Head.install(module.lm_head)
        PreciseRMSNorm.install(module.model.language_model)
        if use_fused_kernels and fused_kernels_backend == cls.FUSED_KERNELS_BACKEND:
            ForwardWithTorchBackend.install(type(module))
