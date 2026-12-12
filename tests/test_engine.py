import json

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cloudex import Engine
from cloudex.bench import benchmark, reference
from cloudex.cache import Layer
from cloudex.cli import main
from cloudex.engine import Lookup


def test_buffer_views_and_growth():
    layer = Layer(False)
    layer.capacity = 5
    x = torch.randn(1, 2, 3, 16)
    k, _ = layer.update(x, -x)
    tail = x[:, :, :1] * 2
    new, _ = layer.update(tail, tail)
    assert k.data_ptr() == new.data_ptr()
    layer.crop(2)
    layer.capacity = 7
    k, v = layer.update(x, -x)
    torch.testing.assert_close(k, torch.cat((x[:, :, :2], x), dim=2))
    torch.testing.assert_close(v, -k)
    with pytest.raises(ValueError):
        layer.update(x, x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_compact_cache_error_and_size(dtype):
    x = torch.randn(1, 2, 8, 64).to(dtype)
    x[..., 0, :] = 0
    layer = Layer(True)
    layer.capacity = 8
    k, v = layer.update(x, -x)
    assert k.dtype == dtype
    assert layer.k.nbytes == 2 * 8 * (64 + 4)
    assert layer.k.nbytes < x.numel() * x.element_size()
    torch.testing.assert_close(k.float(), x.float(), atol=x.abs().max().item() / 127, rtol=0.005)
    torch.testing.assert_close(v, -k)


def test_prefix_branch_and_reset(engine):
    seq = [2, 3, 4, 5, 6, 7, 8]
    for prompt, expected in [(seq, 0), (seq, 6), (seq[:4], 3), ([3, 3, 4], 0)]:
        ref = reference(engine, prompt, 9)
        result = engine.generate_ids(prompt, max_new_tokens=9, ignore_eos=True)
        assert result.reused_tokens == expected
        assert result.tokens == ref.tokens
        assert all(layer.length == len(prompt) + 8 for layer in engine.cache.layers)
    engine.reset()
    assert engine.cache.nbytes == 0


def test_lookup():
    lookup = Lookup()
    assert lookup.propose([1, 2, 3], 2) == []
    assert lookup.propose([1, 2, 3, 5, 6, 1, 2, 3], 2) == [5, 6]


def test_lookup_acceptance_and_rejection(engine):
    # A constant argmax guarantees that both matching and wrong drafts occur.
    with torch.no_grad():
        engine.model.lm_head.weight.zero_()
    prompt = [0, 0, 0, 0, 7, 0, 0, 0]
    result = engine.generate_ids(prompt, max_new_tokens=13, draft_tokens=4)
    assert result.tokens == [0] * 13
    assert result.accepted_drafts > 0
    assert engine.cache.tokens == prompt + [0] * 12


@pytest.mark.parametrize("width", [0, 1, 5])
def test_greedy_parity_with_branch(engine, width):
    for seq in [[2, 3, 4] * 5, [2, 3, 4] * 3 + [8, 2, 4]]:
        expected = reference(engine, seq, 21).tokens
        actual = engine.generate_ids(seq, max_new_tokens=21, draft_tokens=width, ignore_eos=True)
        assert actual.tokens == expected


def test_eos_and_options(engine):
    engine.eos = set(range(9))
    assert len(engine.generate_ids([2], max_new_tokens=10).tokens) == 1
    assert len(engine.generate_ids([2], max_new_tokens=1, temperature=0.5, top_k=1).tokens) == 1
    for options in [
        {"max_new_tokens": 256},
        {"temperature": -1},
        {"temperature": 1, "draft_tokens": 2},
    ]:
        with pytest.raises(ValueError):
            engine.generate_ids([2], **options)
    with pytest.raises(ValueError):
        engine.generate_ids([])


def test_failed_call_discards_partial_state(engine, monkeypatch):
    engine.generate_ids([2, 3], max_new_tokens=2)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(engine.cache.layers[-1], "update", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        engine.generate_ids([2, 3, 5])
    assert engine.cache.tokens == []
    assert engine.cache.nbytes == 0


@pytest.mark.parametrize(
    "config_cls,model_cls", [(Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]
)
def test_qwen(engine, config_cls, model_cls):
    cfg = config_cls(
        vocab_size=9,
        hidden_size=64,
        intermediate_size=128,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    local = Engine(model_cls(cfg), engine.tokenizer, chunk_size=3)
    prompt = [3, 4, 5, 6, 7, 8]
    expected = reference(local, prompt, 6).tokens
    assert local.generate_ids(prompt, max_new_tokens=6, ignore_eos=True).tokens == expected


def test_benchmark(engine):
    stats = benchmark(engine, [2, 3, 4, 5] * 8, tokens=6, repeats=1)
    assert stats["shared_prefix"]["matches_dynamic"]
    assert stats["shared_prefix"]["reused_tokens"] == 31
    assert stats["cold"]["reused_tokens"] == 0
    assert stats["cold"]["peak_cuda_allocated_bytes"] is None
    assert engine.cache.nbytes == 0


def test_cli(checkpoint, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "cloudex",
            "bench",
            str(checkpoint),
            "sky blue",
            "--device",
            "cpu",
            "--tokens",
            "2",
            "--kv",
            "int8",
            "--repeats",
            "1",
        ],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["dynamic"]["kv_buffer_bytes"] > result["cold"]["kv_buffer_bytes"]


def test_large_limit_allocates_incrementally():
    from cloudex.cache import Buffer

    buf = Buffer(False)
    data = torch.ones((1, 1, 8, 4))
    buf.write(data, 0, 131072)
    assert buf.data.size(-2) == 512
    result = buf.write(torch.zeros((1, 1, 506, 4)), 8, 131072)
    assert torch.equal(result[..., :8, :], data)
    assert result.size(-2) == 514
