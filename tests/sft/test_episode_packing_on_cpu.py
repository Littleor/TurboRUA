import pytest
import torch
import torch.nn.functional as F

from turborua.sft import sequence_parallel as sp


def test_targets_never_cross_episodes_but_do_cross_rank_boundaries(monkeypatch):
    # Supervised first tokens expose a shift accidentally performed after flattening.
    labels = torch.tensor([[10, 11, 12, -100, -100], [20, -100, 22, 23, 24], [30, 31, -100, -100, -100]])
    mask = torch.arange(5) < torch.tensor([3, 5, 2])[:, None]
    targets = sp.shift_targets(labels, mask)
    assert torch.equal(targets[0], sp.shift_targets(labels)[mask])
    monkeypatch.setattr(sp.dist, "get_world_size", lambda: 4)
    for rank, expected in enumerate(([11, 12, -100], [-100, 22, 23], [24, -100, 31], [-100, -100, -100])):
        monkeypatch.setattr(sp.dist, "get_rank", lambda rank=rank: rank)
        assert sp.local_tokens(targets, -1, -100).tolist() == [expected]


@pytest.mark.parametrize("lengths", [[5], [3, 5], [5, 3, 2]])
def test_packed_positions_loss_and_gradients_match_separate_episodes(monkeypatch, lengths):
    monkeypatch.setattr(sp.dist, "get_world_size", lambda: 4)
    torch.manual_seed(17)
    batch, width = len(lengths), max(lengths)
    mask = torch.arange(width) < torch.tensor(lengths)[:, None]
    positions = torch.arange(4 * batch * width).reshape(4, batch, width)
    x = torch.randn(batch, width, 8, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(8, (batch, width)).masked_fill(~mask, -100)
    hidden, pos, bounds = sp.pack_episodes(x, positions, mask)
    assert torch.equal(pos[:, 0], torch.cat([positions[:, i, :n] for i, n in enumerate(lengths)], dim=1))
    aligned = lengths.copy()
    aligned[-1] += (-sum(lengths)) % 4
    assert bounds.cu_seqlens.tolist() == [0, *torch.tensor(aligned).cumsum(0).tolist()]
    assert bounds.seq_idx.tolist() == [[i for i, n in enumerate(aligned) for _ in range(n)]]
    assert bounds.max_seqlen == max(aligned)

    def causal(z):
        return F.scaled_dot_product_attention(z, z, z, is_causal=True)

    # CPU reference for the variable-length kernel, using its actual offsets.
    offsets = bounds.cu_seqlens.tolist()
    logits = torch.cat([causal(hidden[:, a:b]) for a, b in zip(offsets, offsets[1:])], dim=1)
    packed = F.cross_entropy(logits.flatten(0, 1), sp.shift_targets(labels, mask).flatten())
    padded = F.cross_entropy(causal(x).flatten(0, 1), sp.shift_targets(labels).flatten())
    torch.testing.assert_close(packed, padded)
    torch.testing.assert_close(torch.autograd.grad(packed, x)[0], torch.autograd.grad(padded, x)[0])
