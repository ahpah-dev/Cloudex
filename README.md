![Cloudex — local inference and fine-tuning](assets/cloudex.svg)

Cloudex runs local Llama, Qwen2 and Qwen3 text checkpoints on a CPU or one NVIDIA GPU. Keep a session open to reuse work between turns, fit a LoRA adapter on your own examples, and measure the effect on your workload.

**Scope** · Single sequence, dense full-attention models, Hugging Face Safetensors directories with a tokenizer. No hosted endpoint, remote model code or automatic model downloads. GGUF, sliding windows, multimodal models, MoE and prequantized checkpoints are outside this version.

## Cloudex Studio

On Windows, open **Cloudex** from the desktop or Start menu after installing its shortcut. Studio opens a standalone browser window. Pick a model at the top, type a message and press Enter. Shift+Enter adds a line. Ctrl+K starts a new conversation.

For a fresh checkout, install the dependencies into a virtual environment named `.venv` using the steps below. Run `.\Install-Shortcut.ps1` in PowerShell from the repository root. You can also run `cloudex-studio` in the activated environment.

- **Models** lists each Safetensors checkpoint in its own subdirectory under `models/`. Use Refresh after adding a directory. The first message loads the selected model. Unload releases it.
- **Settings** controls the device, weight precision, KV cache, response limit and sampling temperature. Auto uses a free-memory estimate to select CUDA or CPU. Choose CPU manually if the GPU runs out of memory.
- **Fine-tuning** accepts a local prompt/completion JSONL file up to 6 MB. Select the resulting adapter under Models. The Benchmarks panel compares three decoding paths against the same prompt.
- **Privacy**. Studio listens on `127.0.0.1:47831`. It stores chats and attached text in local browser storage, including in the dedicated Windows browser profile under `%LOCALAPPDATA%\Cloudex\Browser`. Delete a chat with the × beside its title. Use a trusted PC and keep the port local.

## First run

Use Python 3.11 in a virtual environment. Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first, then run these commands from the repository root. Replace `./models/local` with a local checkpoint directory containing `config.json`, tokenizer files and weights.

```sh
python -m pip install -e .
cloudex run ./models/local "The first sign of rain was" --tokens 64
cloudex chat ./models/local
```

Chat uses the tokenizer's chat template. Type `/clear` to release the session cache or `/quit` to leave. For a single instruction, use `cloudex run ./models/local "Explain cirrus clouds" --chat-template`. For sampling, add `--temperature 0.7 --top-k 40`. The default is greedy decoding.

## Where the work goes

| Control | What changes | Tradeoff |
| --- | --- | --- |
| Persistent `Engine` | Reuses the longest exact token prefix and replays one prompt token to get logits | Benefits repeat turns. An unrelated prompt starts fresh. |
| Native KV buffers | Writes keys and values into reserved slices, then gives SDPA only the active region | Reserves room for the requested output even if EOS comes early. |
| `--chunk-size 512` | Bounds prefill activations and computes only the needed final logits | Smaller blocks can lower peaks while adding launches. |
| `--draft 4` | Checks continuations from earlier three-token phrases in one model pass | Greedy only. Repetitive text helps, frequent rejections cost time. |
| `--kv int8` | Stores each key and value vector as signed bytes plus one FP32 scale | Lossy. Reconstructs one layer at a time and can slow long decodes. |
| `--weights nf4` or `int8` | Quantizes supported linear weights at load time on CUDA | Requires the quant extra. Quality and speed depend on the model and device. |

For example, at head size 128, the compact cache uses 132 bytes per vector versus 256 bytes in FP16. That's **48.4% less persistent KV storage** by layout. This calculation excludes model weights, temporary tensors and the allocator. Peak VRAM can behave differently. The native cache follows model precision, including FP32 on CPU.

```python
from cloudex import Engine

engine = Engine.open("./models/local", kv="native")
for question in ["How does fog form?", "What is dew?"]:
    prompt = engine.encode("Explain in one sentence. " + question)
    result = engine.generate_ids(prompt, max_new_tokens=40)
    print(engine.tokenizer.decode(result.tokens, skip_special_tokens=True))
    print(result.reused_tokens, "prompt tokens reused")
engine.reset()
```

Use one engine per trust boundary. The engine retains the last sequence and its largest buffers in memory until reset. Reset after changing weights or adapters. The token budget includes all prompt tokens and must fit the model context.

## Measure it

```sh
cloudex bench ./models/local - --tokens 64 --repeats 5 < prompt.txt
cloudex bench ./models/local - --tokens 64 --repeats 5 --kv int8 < prompt.txt
```

In PowerShell use `Get-Content -Raw prompt.txt | cloudex bench ./models/local - --tokens 64 --repeats 5`. Use a representative long prompt. Each JSON report discards one warm-up per path and compares three runs on the same loaded model, precision and device.

1. **dynamic** uses Transformers DynamicCache, SDPA and last-token logits.
2. **cold** starts Cloudex with an empty KV cache. Model loading and tokenization are excluded from every timing.
3. **shared_prefix** immediately repeats the exact prompt, reusing all but its last token. This is a favorable case for time to first token.

All paths ignore EOS and produce the same number of greedy tokens. Check `matches_dynamic` alongside median wall time, overall tokens per second, first-token latency and peak live CUDA allocations. CPU reports null for CUDA memory. Compare separate invocations for changes to weight precision. A speedup below 1 means the baseline won. No universal throughput or VRAM improvement is assumed.

### Synthetic CPU check

Run `python examples/microbench.py` to repeat a quick check without external weights. This run used a randomly initialized six-layer Llama, 2,048 input tokens, 32 generated tokens, four CPU threads and FP32. Medians cover five runs after warm-up on Windows with PyTorch 2.13.0 and Transformers 5.17.0.

| Path | Time to first token | Overall tokens/s | Relative throughput |
| --- | ---: | ---: | ---: |
| Transformers dynamic KV | 580 ms | 28.1 | 1.00x |
| Cloudex cold | 550 ms | 30.2 | 1.08x |
| Cloudex repeated prompt | 16 ms | 62.3 | 2.22x |

Repeating the prompt skipped 2,047 token positions. All three paths generated the same token IDs. A separate INT8 run reduced persistent KV storage from 12,773,376 to 3,392,928 bytes (73.4% below FP32) with 29.1 tokens/s cold and 56.3 tokens/s on repeat. These numbers describe a synthetic CPU workload. They do not measure peak GPU memory or predict a trained model's output quality.

## Train an adapter

The example data demonstrates the format. For useful adaptation, supply your own UTF-8 JSONL with one prompt and completion per row. Include any leading whitespace required in the answer. The trainer encodes the prompt and completion separately, masks the prompt in the loss, and appends EOS when available. It rejects overlength rows instead of truncating answers.

```sh
cloudex tune ./models/local examples/forecast.jsonl ./adapters/weather --epochs 3 --rank 8
cloudex run ./models/local "Cloud type: Cirrus" --adapter ./adapters/weather
```

The trainer freezes the base model, trains attention projections with LoRA and weights accumulated losses by target token count. `--accumulate` sets the number of examples per optimizer step. Use `--max-length` to cap the per-example sequence size. Gradient checkpointing is on unless you specify `--no-checkpoint`. Tokenized examples live in host RAM. Choose a new directory for each run. It will contain the adapter, its configuration and a `training.json` loss summary.

For CUDA quantization and QLoRA, install the optional dependency and load matching weight precision at inference.

```sh
python -m pip install -e ".[quant]"
cloudex tune ./models/local examples/forecast.jsonl ./adapters/qlora --weights nf4
cloudex run ./models/local "Cloud type: Cirrus" --weights nf4 --adapter ./adapters/qlora --kv int8
```

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests
```

Tests construct tiny random checkpoints locally. They cover prefix branching, draft verification, numerical error in INT8 storage, reference comparisons, CLI benchmarking, training and adapter reload. The Transformers dependency is constrained to 5.17.x because the engine integrates with its [cache interface](https://huggingface.co/docs/transformers/en/kv_cache). See also [bitsandbytes quantization](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) and [PEFT quantized training](https://huggingface.co/docs/peft/en/developer_guides/quantization).

## License

Cloudex code is released under [The Unlicense](LICENSE). Model weights, datasets and dependencies retain their own licenses.
