import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm import data, engine, model

CFG = {"vocab": 37, "ctx": 48, "dim": 32, "heads": 4, "layers": 2}


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = model.GPT(**CFG).eval()
    with torch.no_grad():  # layer norms and biases away from their trivial initial values
        for p in m.parameters():
            if p.dim() == 1:
                p.add_(0.3 * torch.randn_like(p))
    w = m.export()
    return m, w, np.random.default_rng(0).integers(0, CFG["vocab"], CFG["ctx"]).astype(np.int32)


def test_c_logits_match_pytorch_at_every_position(net):
    m, w, tokens = net
    with torch.no_grad():
        ref = m(torch.from_numpy(tokens).long()[None])[0].numpy()
    got = engine.Engine(CFG, w).logits(tokens)
    assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-4


def test_weights_round_trip_through_export(net):
    m, w, tokens = net
    again = model.from_weights(CFG, w)
    x = torch.from_numpy(tokens).long()[None]
    with torch.no_grad():
        assert torch.allclose(m(x), again(x), atol=1e-6)


def test_cache_and_recompute_generate_the_same_tokens(net):
    _, w, tokens = net
    e = engine.Engine(CFG, w)
    a, ta = e.generate(tokens[:5], 30, cache=True)
    b, tb = e.generate(tokens[:5], 30, cache=False)
    assert np.array_equal(a, b) and len(a) == 30 and (ta > 0).all() and (tb > 0).all()


def test_generation_is_greedy_and_stops_at_the_context_limit(net):
    _, w, tokens = net
    e = engine.Engine(CFG, w)
    out, _ = e.generate(tokens[:5], 1000)
    assert len(out) == CFG["ctx"] - 5
    e.reset()
    for t in tokens[:4]:
        e.step(t)
    assert out[0] == int(np.argmax(e.step(tokens[4])))


def test_context_overflow_is_reported(net):
    _, w, tokens = net
    e = engine.Engine(CFG, w)
    e.logits(tokens)
    with pytest.raises(ValueError):
        e.step(0)


def test_nll_matches_pytorch_cross_entropy(net):
    m, w, _ = net
    seq = np.random.default_rng(1).integers(0, CFG["vocab"], 2 * CFG["ctx"] + 7).astype(np.int32)
    total, count = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(seq) - 1, CFG["ctx"]):
            x = torch.from_numpy(seq[s:s + CFG["ctx"]]).long()
            y = torch.from_numpy(seq[s + 1:s + CFG["ctx"] + 1]).long()
            x = x[:len(y)]
            total += F.cross_entropy(m(x[None])[0], y, reduction="sum").item()
            count += len(y)
    assert engine.Engine(CFG, w).nll(seq) == pytest.approx(total / count, rel=1e-4)


def test_quantized_matrix_error_is_at_most_half_a_step():
    w = np.random.default_rng(0).standard_normal((20, 7)).astype(np.float32)
    for bits in (8, 4):
        for per_output in (True, False):
            q, s = engine.quantize_matrix(w, bits, per_output)
            assert np.abs(q).max() <= 2 ** (bits - 1) - 1
            assert np.all(np.abs(q * s - w) <= s / 2 + 1e-6)


def test_eight_bit_engine_is_close_and_smaller_and_coarser_bits_are_worse(net):
    _, w, tokens = net
    ref = engine.Engine(CFG, w)
    e8, e3 = engine.Engine(CFG, w, bits=8), engine.Engine(CFG, w, bits=3)
    a, b, c = ref.logits(tokens), e8.logits(tokens), e3.logits(tokens)
    assert np.abs(a - b).max() < 0.1 * np.abs(a).max()
    assert np.abs(a - c).mean() > 3 * np.abs(a - b).mean()
    assert e8.bytes < ref.bytes
    q, _ = e8.generate(tokens[:5], 20, cache=True)
    r, _ = e8.generate(tokens[:5], 20, cache=False)
    assert np.array_equal(q, r)


def test_sampling_is_reproducible():
    vocab = data.Vocab("abcdefghijklmnopqrstuvwxyz ()=:\n_.,0")
    cfg = dict(CFG, vocab=len(vocab))
    torch.manual_seed(1)
    e = engine.Engine(cfg, model.GPT(**cfg).export())
    a = engine.sample(e, vocab, "def f(", 20, seed=3)
    assert a == engine.sample(e, vocab, "def f(", 20, seed=3) and a.startswith("def f(") and len(a) == 26


def test_corpus_and_vocab():
    vocab, train, val = data.load(limit=20000)
    assert len(train) == 18000 and len(val) == 2000 and train.max() < len(vocab)
    assert vocab.decode(vocab.encode("import os")) == "import os"
