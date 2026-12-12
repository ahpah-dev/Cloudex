"""Compare identical weights and token budgets, with no downloads or EOS shortcuts."""

import platform
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import DynamicCache

from .engine import Result


@torch.inference_mode()
def reference(engine, prompt, budget):
    """Standard dynamic KV caching and last-token logits with the same SDPA model."""
    start = perf_counter()
    ids = torch.tensor([prompt], device=engine.device)
    cache = DynamicCache(config=engine.model.config)
    generated = []
    for i in range(budget):
        logits = engine.model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        ).logits
        ids = logits[:, -1].argmax(-1, keepdim=True)
        generated.append(ids.item())
        if i == 0:
            first = perf_counter()
    elapsed = perf_counter() - start
    size = sum(
        t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values)
    )
    return Result(generated, len(prompt), 0, 0, 1000 * (first - start), elapsed, size)


def benchmark(engine, prompt, *, tokens=32, repeats=3, draft_tokens=0):
    if repeats < 1 or tokens < 1 or not prompt or len(prompt) + tokens > engine.context:
        raise ValueError("Check benchmark repeats, prompt and token budget against model context")
    cuda = engine.device.type == "cuda"
    cases = ("dynamic", "cold", "shared_prefix")
    samples = {case: [] for case in cases}

    def invoke(case):
        if case == "dynamic":
            return reference(engine, prompt, tokens)
        return engine.generate_ids(
            prompt, max_new_tokens=tokens, draft_tokens=draft_tokens, ignore_eos=True
        )

    try:
        for iteration in range(repeats + 1):  # discard a warm-up of every path
            for case in cases:
                if case != "shared_prefix":
                    engine.reset()
                if cuda:
                    torch.cuda.synchronize(engine.device)
                    torch.cuda.reset_peak_memory_stats(engine.device)
                result = invoke(case)
                peak = torch.cuda.max_memory_allocated(engine.device) if cuda else None
                if iteration:
                    samples[case].append((result, peak))
    finally:
        engine.reset()

    expected = samples["dynamic"][0][0].tokens
    output = {
        "device": torch.cuda.get_device_name(engine.device) if cuda else platform.machine(),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "model_type": engine.model.config.model_type,
        "dtype": str(engine.model.dtype),
        "prompt_tokens": len(prompt),
        "generated_tokens": tokens,
        "repeats": repeats,
        "chunk_size": engine.chunk_size,
        "draft_tokens": draft_tokens,
        "cache_format": "int8" if engine.compact else "native",
    }
    for case, runs in samples.items():
        results = [r for r, _ in runs]
        sec = median(r.seconds for r in results)
        output[case] = {
            "median_seconds": sec,
            "median_first_token_ms": median(r.first_token_ms for r in results),
            "overall_tokens_per_second": tokens / sec,
            "peak_cuda_allocated_bytes": max(p for _, p in runs) if cuda else None,
            "kv_buffer_bytes": max(r.cache_bytes for r in results),
            "reused_tokens": results[0].reused_tokens,
            "accepted_drafts": results[0].accepted_drafts,
            "matches_dynamic": all(r.tokens == expected for r in results),
            "speedup_over_dynamic": output["dynamic"]["median_seconds"] / sec
            if case != "dynamic"
            else 1,
        }
    return output
