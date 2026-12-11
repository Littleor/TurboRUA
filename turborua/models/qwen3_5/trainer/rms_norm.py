from types import MethodType

import torch
import triton
import triton.language as tl
from liger_kernel.ops.rms_norm import _str_to_casting_mode, rms_norm_backward
from liger_kernel.ops.utils import calculate_settings


@triton.jit
def _square_kernel(X, S, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    tl.store(S + i, x * x, i < N)


@triton.jit
def _normalize_kernel(X, W, VAR, Y, RSTD, N: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // D, i % D

    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    var = tl.load(VAR + row, i < N, other=0)

    rstd = tl.rsqrt(var + EPS)
    y = (x * rstd) * (1.0 + w)

    tl.store(Y + i, y, i < N)
    tl.store(RSTD + row, rstd, (i < N) & (col == 0))


class PreciseRMSNormFunction(torch.autograd.Function):
    """Qwen3.5's (1 + w) RMSNorm with the stock forward rounding and Liger's backward kernel."""

    NORM_ELEMENTS = 1024  # elements per program of the two element-wise kernels

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        shape = x.shape
        x = x.contiguous()

        # the stock forward squares in fp32 and reduces with torch's own tree; keeping that reduction (and no fp fusion)
        # keeps its rounding (this model amplifies rounding-level changes in its early layers)
        squares = torch.empty_like(x, dtype=torch.float32)
        _square_kernel[(triton.cdiv(x.numel(), PreciseRMSNormFunction.NORM_ELEMENTS),)](
            x, squares, x.numel(), PreciseRMSNormFunction.NORM_ELEMENTS, enable_fp_fusion=False
        )
        variance = squares.mean(-1, keepdim=True)

        # the output in the autocast dtype the next linear layers compute in: the norms of an fp32 residual stream would
        # otherwise hand them fp32, which autocast casts once for each layer that reads it
        is_autocast = torch.is_autocast_enabled("cuda")
        out = torch.empty_like(x, dtype=torch.get_autocast_dtype("cuda") if is_autocast else x.dtype)
        rstd = torch.empty(x.numel() // shape[-1], device=x.device, dtype=torch.float32)
        _normalize_kernel[(triton.cdiv(x.numel(), PreciseRMSNormFunction.NORM_ELEMENTS),)](
            x,
            weight,
            variance,
            out,
            rstd,
            x.numel(),
            shape[-1],
            eps,
            PreciseRMSNormFunction.NORM_ELEMENTS,
            enable_fp_fusion=False,
        )

        ctx.save_for_backward(x.view(-1, shape[-1]), weight, rstd)
        ctx.settings = calculate_settings(shape[-1])

        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        block, warps = ctx.settings

        # Liger allocates dx like dy: an fp32 input keeps an fp32 gradient
        dx, dw = rms_norm_backward(
            dy.to(x.dtype).contiguous(), x, weight, rstd, 1.0, _str_to_casting_mode["gemma"], block, warps, False, None
        )
        return dx, dw, None


class PreciseRMSNorm:
    """The precise RMSNorm as the forward of a Qwen3.5 text model's norms."""

    @classmethod
    def install(cls, text_model) -> None:
        """Install the precise RMSNorm on the text model's layer norms and final norm (q/k norms stay stock)."""
        norms = [text_model.norm]

        for layer in text_model.layers:
            norms.extend((layer.input_layernorm, layer.post_attention_layernorm))

        for norm in norms:
            norm.forward = MethodType(cls.forward, norm)

    @staticmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return PreciseRMSNormFunction.apply(x, self.weight, self.eps)
