import math

import pytest
from safetensors.torch import load_file

from cloudex import Engine
from cloudex.tune import records, train


def test_mask_and_lines(tmp_path, engine):
    data = tmp_path / "local.jsonl"
    data.write_text('{"prompt":"sky blue","completion":" gray"}\n', encoding="utf-8")
    assert list(records(data, engine.tokenizer, 4)) == [([4, 5, 7, 1], [-100, -100, 7, 1])]
    with pytest.raises(ValueError, match="exceeds"):
        list(records(data, engine.tokenizer, 3))
    data.write_text("\n{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2"):
        list(records(data, engine.tokenizer, 10))


def test_train_and_reload(tmp_path, checkpoint):
    data = tmp_path / "local.jsonl"
    data.write_text('{"prompt":"cloud","completion":" white"}\n' * 3, encoding="utf-8")
    dest = tmp_path / "lora"
    stats = train(checkpoint, data, dest, device="cpu", rank=2, accumulate=2)
    assert stats["steps"] == 2
    assert math.isfinite(stats["epoch_loss"][0])
    trained = load_file(dest / "adapter_model.safetensors")
    assert any(t.count_nonzero() for name, t in trained.items() if "lora_B" in name)
    loaded = Engine.open(checkpoint, device="cpu", adapter=dest)
    assert isinstance(loaded.generate("cloud", max_new_tokens=3), str)
    with pytest.raises(ValueError, match="already exists"):
        train(checkpoint, data, dest, device="cpu")
