"""Tests for rotary position embedding (RoPE): apply_rope, the angle tables, and the model switch.

Default test config: n_embd=32, n_head=4 -> hs=8 (4 pairs), block_size=8.
"""

import math

import pytest
import torch

from gpt.config import GptConfig
from gpt.model import Gpt, MultiHead, apply_rope


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def rope_tables(mh, positions):
    """cos/sin rows for the given positions, shaped to broadcast like in forward."""
    return mh.cos[positions], mh.sin[positions]


# ---------- the angle tables ----------

def test_tables_shape_one_row_per_position():
    mh = MultiHead(GptConfig(pos="rope"))
    hs = 32 // 4
    assert mh.cos.shape == (8, hs // 2)  # (block_size, hs/2)
    assert mh.sin.shape == (8, hs // 2)


def test_tables_match_formula():
    mh = MultiHead(GptConfig(pos="rope"))
    hs = 8
    for m in range(8):
        for i in range(hs // 2):
            angle = m * 10000 ** (-2 * i / hs)
            assert mh.cos[m, i].item() == pytest.approx(math.cos(angle), abs=1e-6)
            assert mh.sin[m, i].item() == pytest.approx(math.sin(angle), abs=1e-6)


def test_tables_are_buffers_not_parameters_and_not_saved():
    mh = MultiHead(GptConfig(pos="rope"))
    names = {n for n, _ in mh.named_parameters()}
    assert not any("cos" in n or "sin" in n for n in names)
    assert "cos" not in mh.state_dict() and "sin" not in mh.state_dict()  # persistent=False


def test_learned_has_no_tables():
    mh = MultiHead(GptConfig())
    assert mh.rope is False
    assert not hasattr(mh, "cos")


# ---------- apply_rope ----------

def test_shape_unchanged():
    mh = MultiHead(GptConfig(pos="rope"))
    x = torch.randn(2, 4, 8, 8)
    assert apply_rope(x, mh.cos[:8], mh.sin[:8]).shape == x.shape


def test_position_zero_is_identity():
    mh = MultiHead(GptConfig(pos="rope"))
    x = torch.randn(2, 4, 1, 8)  # one token at position 0
    torch.testing.assert_close(apply_rope(x, mh.cos[:1], mh.sin[:1]), x)


def test_rotation_keeps_length_of_every_pair():
    mh = MultiHead(GptConfig(pos="rope"))
    x = torch.randn(2, 4, 8, 8)
    y = apply_rope(x, mh.cos[:8], mh.sin[:8])
    pair_len = lambda t: t[..., 0::2] ** 2 + t[..., 1::2] ** 2
    torch.testing.assert_close(pair_len(y), pair_len(x))


def test_one_pair_by_hand():
    # hs=2: one pair (a, b) = (1, 0) rotated by 90 degrees -> (0, 1)
    x = torch.tensor([1.0, 0.0]).view(1, 1, 1, 2)
    cos = torch.tensor([[0.0]])
    sin = torch.tensor([[1.0]])
    torch.testing.assert_close(apply_rope(x, cos, sin), torch.tensor([0.0, 1.0]).view(1, 1, 1, 2))


def test_pairs_stay_in_place():
    # rotating only pair 1 must not touch pair 0's slots (checks stack + flatten order)
    x = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 1, 1, 4)
    cos = torch.tensor([[1.0, 0.0]])   # pair 0: no turn, pair 1: 90 degrees
    sin = torch.tensor([[0.0, 1.0]])
    out = apply_rope(x, cos, sin).flatten()
    assert out.tolist() == pytest.approx([1.0, 2.0, -4.0, 3.0])


def test_score_depends_only_on_relative_position():
    # q at m, k at n gives the same dot product as q at m+s, k at n+s
    mh = MultiHead(GptConfig(pos="rope"))
    q = torch.randn(8)
    k = torch.randn(8)

    def score(m, n):
        qm = apply_rope(q.view(1, 1, 1, 8), mh.cos[m:m + 1], mh.sin[m:m + 1])
        kn = apply_rope(k.view(1, 1, 1, 8), mh.cos[n:n + 1], mh.sin[n:n + 1])
        return (qm * kn).sum().item()

    assert score(1, 3) == pytest.approx(score(4, 6), abs=1e-5)
    assert score(0, 5) == pytest.approx(score(2, 7), abs=1e-5)
    assert score(1, 3) != pytest.approx(score(1, 5), abs=1e-3)  # different gap, different score


def test_does_not_modify_input():
    mh = MultiHead(GptConfig(pos="rope"))
    x = torch.randn(2, 4, 8, 8)
    before = x.clone()
    apply_rope(x, mh.cos[:8], mh.sin[:8])
    torch.testing.assert_close(x, before)


# ---------- the model ----------

def test_bad_pos_raises():
    with pytest.raises(ValueError):
        Gpt(GptConfig(pos="Rope"))


def test_rope_removes_exactly_the_position_table():
    learned = Gpt(GptConfig())
    rope = Gpt(GptConfig(pos="rope"))
    assert rope.p_embd_table is None
    assert n_params(learned) - n_params(rope) == 8 * 32  # block_size * n_embd


def test_full_size_param_count():
    cfg = dict(vocab_size=50257, block_size=256, n_embd=384, n_layer=6, n_head=6)
    assert n_params(Gpt(GptConfig(**cfg, pos="rope"))) == 49_294_417


@pytest.mark.parametrize("T", [1, 3, 8])
def test_forward_runs_for_any_length(T):
    model = Gpt(GptConfig(pos="rope"))
    ids = torch.randint(0, 65, (2, T))
    logits, loss = model(ids, ids)
    assert logits.shape == (2 * T, 65)
    assert torch.isfinite(loss)


def test_backward_works():
    model = Gpt(GptConfig(pos="rope"))
    ids = torch.randint(0, 65, (2, 8))
    _, loss = model(ids, ids)
    loss.backward()
    assert model.blocks[0].sa.qkv.weight.grad is not None


def test_generate_works_with_rope():
    torch.manual_seed(0)
    model = Gpt(GptConfig(pos="rope"))
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=12)
    assert out.shape == (1, 13)  # longer than block_size, so cropping is exercised too


def test_rope_with_gqa():
    model = Gpt(GptConfig(pos="rope", n_kv_head=2))
    ids = torch.randint(0, 65, (2, 8))
    _, loss = model(ids, ids)
    assert torch.isfinite(loss)


def test_learned_model_unchanged():
    # same seed -> learned model gives the same output with or without the pos field set
    torch.manual_seed(0)
    a = Gpt(GptConfig())
    torch.manual_seed(0)
    b = Gpt(GptConfig(pos="learned"))
    ids = torch.randint(0, 65, (2, 8))
    torch.testing.assert_close(a(ids)[0], b(ids)[0])
    assert a.p_embd_table is not None
