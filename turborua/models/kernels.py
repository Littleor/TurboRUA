from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    import torch


class TrainingKernels(ABC):
    """A model family's portable training kernels for the module the FSDP engine built, named by fsdp_config.kernels as
    a class path."""

    @classmethod
    @abstractmethod
    def install(
        cls, module: torch.nn.Module, fp32_residual: bool, use_fused_kernels: bool, fused_kernels_backend: str | None
    ) -> None:
        """Apply the family's portable patches to the module verl built and patched, before FSDP wraps it."""
