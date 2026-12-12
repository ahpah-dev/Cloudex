"""Offline synthetic microbenchmark. Run after installing Cloudex."""

import json
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from cloudex import Engine
from cloudex.bench import benchmark


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    config = LlamaConfig(
        hidden_size=384,
        intermediate_size=1024,
        num_attention_heads=6,
        num_key_value_heads=2,
        num_hidden_layers=6,
        vocab_size=4096,
        max_position_embeddings=4096,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(config).eval()
    prompt = torch.randint(3, config.vocab_size, (2048,)).tolist()
    results = {}
    for mode in ["native", "int8"]:
        engine = Engine(model, SimpleNamespace(eos_token_id=2), kv=mode)
        results[mode] = benchmark(engine, prompt, tokens=32, repeats=5)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
