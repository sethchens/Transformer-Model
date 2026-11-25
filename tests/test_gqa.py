import pytest
import torch

from gpt.config import GptConfig
from gpt.model import Gpt, MultiHead

# default test config: n_embd=32, n_head=4 -> hs=8; valid n_kv_head: 1, 2, 4


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------- the default is still the baseline ----------

def test_none_means_n_kv_equals_n_head():
    mh = MultiHead(GptConfig())
    assert mh.n_kv == 4 and mh.hpg == 1


def test_default_model_is_identical_to_explicit_mha():
    # n_kv_head=None and n_kv_head=n_head must build the exact same model
    torch.manual_seed(0)
    a = Gpt(GptConfig())
    torch.manual_seed(0)
    b = Gpt(GptConfig(n_kv_head=4))
    ids = torch.randint(0, 65, (2, 8))
    assert n_params(a) == n_params(b)
    assert torch.equal(a(ids)[0], b(ids)[0])


# ---------- sizes ----------

@pytest.mark.parametrize("n_kv, width", [(4, 32 + 2 * 4 * 8), (2, 32 + 2 * 2 * 8), (1, 32 + 2 * 1 * 8)])
def test_qkv_output_width(n_kv, width):
    # Q is always C wide; K and V are n_kv * hs wide each
    mh = MultiHead(GptConfig(n_kv_head=n_kv))
    assert mh.qkv.out_features == width


@pytest.mark.parametrize("n_kv", [1, 2, 4])
def test_output_shape_unchanged(n_kv):
    cfg = GptConfig(n_kv_head=n_kv)
    x = torch.randn(2, cfg.block_size, cfg.n_embd)
    assert MultiHead(cfg)(x).shape == x.shape


@pytest.mark.parametrize("n_kv", [1, 2])
def test_parameter_saving_formula(n_kv):
    # each layer drops 2*(H - G) heads of K/V, each hs*(C+1) params (weights + bias)
    cfg = GptConfig()
    saved = n_params(Gpt(cfg)) - n_params(Gpt(GptConfig(n_kv_head=n_kv)))
    hs = cfg.n_embd // cfg.n_head
    assert saved == cfg.n_layer * 2 * (cfg.n_head - n_kv) * hs * (cfg.n_embd + 1)


def test_real_model_param_count_with_two_groups():
    # Supplement T, section T.4.1: 49,392,721 -> 48,210,001
    cfg = GptConfig(vocab_size=50257, block_size=256, n_embd=384, n_layer=6, n_head=6, n_kv_head=2)
    assert n_params(Gpt(cfg)) == 48_210_001


# ---------- bad settings ----------

@pytest.mark.parametrize("n_kv", [3, 5])
def test_uneven_groups_raise(n_kv):
    with pytest.raises(ValueError):
        MultiHead(GptConfig(n_kv_head=n_kv))


# ---------- the grouping is [A, A, B, B], not [A, B, A, B] ----------

def test_neighbouring_heads_share_keys():
    # Make every query head ask the same question. Then two heads attend the same way
    # exactly when they share K. With repeat_interleave, heads 0,1 share group A and
    # heads 2,3 share group B; with .repeat, heads 0 and 2 would share instead.
    torch.manual_seed(0)
    cfg = GptConfig(n_kv_head=2)
    mh = MultiHead(cfg)
    C, hs = cfg.n_embd, mh.hs
    with torch.no_grad():
        for h in range(1, cfg.n_head):
            mh.qkv.weight[h * hs:(h + 1) * hs] = mh.qkv.weight[0:hs]
            mh.qkv.bias[h * hs:(h + 1) * hs] = mh.qkv.bias[0:hs]
    mh(torch.randn(1, cfg.block_size, C))
    w = mh.last_weights  # (B, n_head, T, T)
    assert torch.allclose(w[:, 0], w[:, 1])      # same group A
    assert torch.allclose(w[:, 2], w[:, 3])      # same group B
    assert not torch.allclose(w[:, 0], w[:, 2])  # different groups


# ---------- the whole model still runs ----------

@pytest.mark.parametrize("n_kv", [1, 2])
def test_forward_loss_and_generate(n_kv):
    model = Gpt(GptConfig(n_kv_head=n_kv))
    ids = torch.randint(0, 65, (2, 8))
    _, loss = model(ids, ids)
    assert torch.isfinite(loss)
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 10, temp=0.8, top_k=5)
    assert out.shape == (1, 11)
