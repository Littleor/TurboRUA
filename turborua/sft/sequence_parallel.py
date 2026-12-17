"""Ulysses for native Qwen3.5: full causal attention and full-history DeltaNet.

Each rank owns a contiguous token shard between layers. All-to-all exchanges
token shards for head shards inside both mixers, so convolution and recurrence
see the entire episode. Parameters retain their original names and shapes.
"""

from types import MethodType
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _exchange(x, to_heads):
    p = dist.get_world_size()
    b, s, h, d = x.shape
    if to_heads:
        if h % p:
            raise ValueError("Mixer heads must divide the sequence parallel group")
        send = x.reshape(b, s, p, h // p, d).permute(2, 0, 1, 3, 4).contiguous()
    else:
        if s % p:
            raise ValueError("Full sequence must divide the sequence parallel group")
        send = x.reshape(b, p, s // p, h, d).permute(1, 0, 2, 3, 4).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    if to_heads:
        return received.permute(1, 0, 2, 3, 4).reshape(b, p * s, h // p, d)
    return received.permute(1, 2, 0, 3, 4).reshape(b, s // p, p * h, d)


class Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, to_heads):
        ctx.to_heads = to_heads
        return _exchange(x, to_heads)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, not ctx.to_heads), None


def heads(x):
    return Exchange.apply(x, True)


def tokens(x):
    return Exchange.apply(x, False)


def local_tokens(x, dim, value=0):
    """Right-pad future positions, then select a rank's contiguous token shard."""
    p, rank = dist.get_world_size(), dist.get_rank()
    n = x.shape[dim]
    padding = (-n) % p
    if padding:
        shape = list(x.shape)
        shape[dim] = padding
        x = torch.cat([x, x.new_full(shape, value)], dim=dim)
    return x.chunk(p, dim=dim)[rank].contiguous()


class EpisodeBoundaries(NamedTuple):
    cu_seqlens: torch.Tensor
    seq_idx: torch.Tensor
    max_seqlen: int


def shift_targets(labels, attention_mask=None):
    """Shift within each padded row before packing or splitting across SP ranks."""
    targets = F.pad(labels[:, 1:], (0, 1), value=-100)
    if attention_mask is None:
        return targets
    return targets[attention_mask.bool()].unsqueeze(0)


def pack_episodes(inputs_embeds, position_ids, attention_mask):
    """Keep each episode's multimodal positions and reset all three sequence mixers."""
    keep = attention_mask.bool()
    lengths = keep.sum(-1, dtype=torch.int32)
    hidden = inputs_embeds[keep].unsqueeze(0)
    positions = position_ids[:, keep].unsqueeze(1)
    # local_tokens adds future-only alignment padding to the very last episode.
    lengths[-1] += (-hidden.size(1)) % dist.get_world_size()
    cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    ids = torch.arange(len(lengths), device=keep.device, dtype=torch.int32)
    seq_idx = ids.repeat_interleave(lengths).unsqueeze(0).contiguous()
    return hidden, positions, EpisodeBoundaries(cu, seq_idx, int(lengths.max()))


def attention(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    if past_key_values is not None:
        raise ValueError("Sequence parallel training does not use inference caches")
    b, s, _ = hidden_states.shape
    q, gate = self.q_proj(hidden_states).view(b, s, -1, self.head_dim * 2).chunk(2, dim=-1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(b, s, -1, self.head_dim)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(b, s, -1, self.head_dim)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    # Qwen3.5-4B has four KV heads. With SP8, repeat each KV head for
    # the two adjacent query-head groups before exchanging token shards.
    # Autograd sums both copies back into the original projection gradient.
    size = dist.get_world_size()
    if k.shape[1] < size:
        if size % k.shape[1]:
            raise ValueError("KV heads must divide the sequence parallel group")
        repeats = size // k.shape[1]
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=2)
    q, k, v = heads(q.transpose(1, 2)), heads(k.transpose(1, 2)), heads(v)
    if attention_mask is not None:
        from flash_attn import flash_attn_varlen_func

        cu, longest = attention_mask.cu_seqlens, attention_mask.max_seqlen
        out = flash_attn_varlen_func(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            cu,
            cu,
            longest,
            longest,
            softmax_scale=self.scaling,
            causal=True,
        ).unsqueeze(0)
    else:
        # CUDA must use Flash SDPA; never allocate quadratic attention matrices.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backends = [SDPBackend.FLASH_ATTENTION] if q.is_cuda else [SDPBackend.MATH]
        with sdpa_kernel(backends):
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                dropout_p=0.0,
                scale=self.scaling,
                enable_gqa=True,
            ).transpose(1, 2)
    out = tokens(out).reshape(b, s, -1)
    return self.o_proj(out * gate.reshape(b, s, -1).sigmoid()), None


def delta_net(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if cache_params is not None:
        raise ValueError("Sequence parallel training does not use inference caches")
    p, rank = dist.get_world_size(), dist.get_rank()
    b, s, _ = hidden_states.shape
    projected = self.in_proj_qkv(hidden_states)
    q, k, v = projected.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = heads(q.reshape(b, s, self.num_k_heads, self.head_k_dim))
    k = heads(k.reshape(b, s, self.num_k_heads, self.head_k_dim))
    v = heads(v.reshape(b, s, self.num_v_heads, self.head_v_dim))
    full = s * p
    kd, vd = self.key_dim // p, self.value_dim // p
    indices = torch.cat(
        [
            torch.arange(rank * kd, (rank + 1) * kd, device=hidden_states.device),
            torch.arange(self.key_dim + rank * kd, self.key_dim + (rank + 1) * kd, device=hidden_states.device),
            torch.arange(2 * self.key_dim + rank * vd, 2 * self.key_dim + (rank + 1) * vd, device=hidden_states.device),
        ]
    )
    weight = self.conv1d.weight.squeeze(1).index_select(0, indices).contiguous()
    # Keep the native channels-last convolution layout. Its CUDA backward
    # uses a different accumulation path from a forced channels-first copy.
    mixed = torch.cat([q.flatten(2), k.flatten(2), v.flatten(2)], dim=-1).transpose(1, 2)
    if self.causal_conv1d_fn is not None and mixed.is_cuda:
        seq_idx = None if attention_mask is None else attention_mask.seq_idx
        mixed = self.causal_conv1d_fn(x=mixed, weight=weight, bias=None, activation=self.activation, seq_idx=seq_idx)
    else:
        if attention_mask is not None:
            raise RuntimeError("Packed training requires CUDA causal-conv1d with seq_idx")
        mixed = F.silu(
            F.conv1d(mixed, weight[:, None], padding=self.conv_kernel_size - 1, groups=weight.shape[0])[..., :full]
        )
    q, k, v = mixed.transpose(1, 2).split([kd, kd, vd], dim=-1)
    q = q.reshape(b, full, self.num_k_heads // p, self.head_k_dim)
    k = k.reshape(b, full, self.num_k_heads // p, self.head_k_dim)
    v = v.reshape(b, full, self.num_v_heads // p, self.head_v_dim)
    a = heads(self.in_proj_a(hidden_states).unsqueeze(-1)).squeeze(-1)
    beta = heads(self.in_proj_b(hidden_states).unsqueeze(-1)).squeeze(-1).sigmoid()
    h = self.num_v_heads // p
    g = -self.A_log[rank * h : (rank + 1) * h].float().exp() * F.softplus(
        a.float() + self.dt_bias[rank * h : (rank + 1) * h]
    )
    repeats = self.num_v_heads // self.num_k_heads
    if repeats > 1:
        q, k = q.repeat_interleave(repeats, dim=2), k.repeat_interleave(repeats, dim=2)
    out, _ = self.chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        **({"cu_seqlens": attention_mask.cu_seqlens} if attention_mask is not None else {}),
    )
    out = tokens(out)
    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    out = self.norm(out.reshape(-1, self.head_v_dim), z).reshape(b, s, self.value_dim)
    return self.out_proj(out)


def text_forward(
    self,
    input_ids=None,
    inputs_embeds=None,
    position_ids=None,
    attention_mask=None,
    past_key_values=None,
    use_cache=False,
    **kwargs,
):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast

    if inputs_embeds is None or past_key_values is not None:
        raise ValueError("Expected complete embeddings without inference caches")
    # Match the native text-only fallback; image episodes already supply
    # their global multimodal positions from the parent model.
    if position_ids is None:
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids[None].expand(4, *position_ids.shape)
    if attention_mask is not None:
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(inputs_embeds.shape[:2]):
            raise ValueError("Expected a two-dimensional episode attention mask")
        valid = ((attention_mask == 0) | (attention_mask == 1)).all()
        valid &= (attention_mask[:, 0] == 1).all()
        valid &= (attention_mask[:, :-1] >= attention_mask[:, 1:]).all()
        if not bool(valid):
            raise ValueError("Only complete independent episodes with right padding are supported")
    boundaries = None
    if self.pack_episodes:
        if attention_mask is None:
            raise ValueError("Packing requires an episode attention mask")
        inputs_embeds, position_ids, boundaries = pack_episodes(inputs_embeds, position_ids, attention_mask)
    hidden = local_tokens(inputs_embeds, 1)
    positions = local_tokens(position_ids, -1)
    if positions.ndim == 3 and positions.shape[0] == 4:
        positions = positions[1:]
    embeddings = self.rotary_emb(hidden, positions)
    for layer in self.layers:
        hidden = layer(
            hidden, position_embeddings=embeddings, attention_mask=boundaries, past_key_values=None, use_cache=False
        )
    return Qwen3_5ModelOutputWithPast(last_hidden_state=self.norm(hidden))


def install(model, size, *, pack_episodes=True):
    if not dist.is_initialized() or dist.get_world_size() != size:
        raise ValueError("Sequence parallel group must equal the distributed world")
    language = model.model.language_model
    config = language.config
    if any(n % size for n in (config.num_attention_heads, config.linear_num_key_heads, config.linear_num_value_heads)):
        raise ValueError("Qwen mixer head counts do not divide the group")
    kv_heads = config.num_key_value_heads
    if kv_heads % size and size % kv_heads:
        raise ValueError("KV heads and sequence parallel group must divide one another")
    language.pack_episodes = pack_episodes
    language.forward = MethodType(text_forward, language)
    for layer in language.layers:
        if layer.layer_type == "full_attention":
            layer.self_attn.forward = MethodType(attention, layer.self_attn)
        else:
            layer.linear_attn.forward = MethodType(delta_net, layer.linear_attn)
