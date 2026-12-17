"""Check the actual FlashAttention, causal-conv1d and DeltaNet kernels on a small text model."""

from types import SimpleNamespace

import pytest
import torch

from turborua.sft import sequence_parallel as sp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA SFT environment")
def test_packed_mixer_outputs_and_gradients_match_padded(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if not qwen.is_fast_path_available:
        pytest.skip("install the optional ZeRO-2 SFT dependencies")
    torch.manual_seed(17)
    config = qwen.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "partial_rotary_factor": 1.0,
        },
    )
    config._attn_implementation = "sdpa"
    model = qwen.Qwen3_5TextModel(config).to("cuda", torch.bfloat16).train()
    # One rank: both Ulysses exchanges are identities. Exercise the real mixers.
    monkeypatch.setattr(
        sp, "dist", SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 1, get_rank=lambda: 0)
    )
    monkeypatch.setattr(sp, "heads", lambda x: x)
    monkeypatch.setattr(sp, "tokens", lambda x: x)
    sp.install(SimpleNamespace(model=SimpleNamespace(language_model=model)), 1)
    x = torch.randn(2, 83, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.arange(83, device="cuda") < torch.tensor([37, 83], device="cuda")[:, None]
    packed = model(inputs_embeds=x, attention_mask=mask).last_hidden_state[0]
    # Changing the entire first episode cannot affect any token in the second.
    changed = x.detach().clone()
    changed[0].neg_()
    with torch.no_grad():
        other = model(inputs_embeds=changed, attention_mask=mask).last_hidden_state[0]
    torch.testing.assert_close(packed[37:], other[37:], atol=0, rtol=0)

    model.pack_episodes = False
    padded = model(inputs_embeds=x, attention_mask=mask).last_hidden_state[mask]
    grad = torch.randn_like(packed)
    for actual, expected in (
        (packed, padded),
        (torch.autograd.grad(packed, x, grad)[0], torch.autograd.grad(padded, x, grad)[0]),
    ):
        relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert relative_error < 0.02
