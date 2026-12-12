![Cloudex — local inference and fine-tuning](assets/cloudex.svg)

Cloudex runs language models locally with streaming chat, a live Hugging Face browser, performance measurements and LoRA training.

| Checkpoint | Runtime | Capabilities |
| --- | --- | --- |
| GGUF, including split files | Local llama.cpp server | Text inference for supported dense and mixture-of-experts architectures, including community fine-tunes. Tested with Qwen4 35B A3B and Inkling 2 Mini. |
| Floating-point Safetensors directory | Native PyTorch engine | Dense full-attention Llama, Qwen2 and Qwen3 text inference, LoRA training and adapter loading. |

Both paths use local weights. A GGUF must contain a complete model with a compatible chat template. Separate LoRA files, image projectors and draft heads are excluded from the GGUF picker.

## Cloudex Studio

On Windows, open **Cloudex** from the desktop or Start menu after installing its shortcut. Studio opens a standalone browser window. Pick a model at the top, type a message and press Enter. Shift+Enter adds a line. Ctrl+K starts a new conversation.

For a fresh checkout, install the dependencies into a virtual environment named `.venv` using the steps below. Run `.\Install-Shortcut.ps1` in PowerShell from the repository root. You can also run `cloudex-studio` in the activated environment.

- **Models** lists Safetensors folders and GGUF files under `models/` plus GGUFs from your Hugging Face cache. Select **Use in chat** to load on first use or **Load model** to prepare it immediately. Select **Detach** to leave a shared server running or **Unload** to release a Cloudex model.
- **Inference settings** includes device and memory controls for the selected format, a response limit and temperature. Native Auto estimates free VRAM before choosing CUDA or CPU.
- **Fine-tuning** accepts a local prompt/completion JSONL file up to 6 MB for supported Safetensors models. Select the new adapter under **Models**.
- **Benchmarks** measures the selected runtime. Compare runs on your own hardware with a representative prompt.
- **Privacy** · Studio listens on `127.0.0.1:47831`. It stores chats and attached text in local browser storage, including in the dedicated Windows profile under `%LOCALAPPDATA%\Cloudex\Browser`. Delete a chat with the × beside its title. Use a trusted PC and keep the port local.

### Longer replies

**Settings → Response limit** offers up to 131,072 tokens. The default is 16,384. On first use after upgrading, Studio raises old 512 and 2,048 reply settings and the old 2,048 context setting to 16,384. You can select smaller limits again. The CLI uses 16,384 for interactive chat and 64 for one-off runs.

The limit is a ceiling. The prompt, chat template, history and output share one context window. Studio measures the formatted prompt and fits the response to the available space. It leaves one token of margin for GGUF. A full window requires a fresh conversation or a larger context. A model can finish earlier. Hover over the reply statistics to see the budget. Native KV buffers grow as text arrives.

For longer GGUF runs, choose a supported **Context window** before starting the server. Large windows need more memory and can affect speed. Auto reuses the actual window of an existing server. It cannot resize a running server. Recent llama.cpp builds with `/apply-template` and `/tokenize` are required.

### Coding agents

1. Open **Coding agents** and select a tool-capable GGUF. Verify the full path to a trusted project. It defaults to the directory where you started Studio.
2. Click **Connect** on an installed Windows client. Cloudex loads or reuses the selected model, enables a loopback API and opens a new Windows Terminal window in the selected project folder. Cloudex uses the installed `wt.exe` alias, including Windows Terminal Preview, and falls back to the system console if Terminal is unavailable. Enter the task in that window. Normal client onboarding, permissions and project trust checks still apply.
3. Keep Studio open. **Disconnect** revokes the session key and leaves terminals and shared model servers running. Loading another engine or exiting Studio also ends the connection. Reconnect after a restart.

| Client | Connection |
| --- | --- |
| Codex CLI | OpenAI Responses with an isolated Codex home |
| [Claude Code](https://code.claude.com/docs/en/llm-gateway) | Anthropic Messages |
| [OpenCode](https://opencode.ai/docs/models/), [Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-llm-models), Cline CLI, Kilo Code CLI, [Qwen Code](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/), Pi, [Aider](https://aider.chat/docs/llms/openai-compat.html), [Continue CLI](https://docs.continue.dev/cli/configuration), [Mistral Vibe](https://docs.mistral.ai/vibe/code/cli/configuration) | OpenAI-compatible Chat Completions |
| [VS Code Copilot Chat](https://code.visualstudio.com/docs/agent-customization/model-providers), [Continue](https://docs.continue.dev/reference), [Zed](https://zed.dev/docs/ai/use-api-access), Cline, Kilo and Roo extensions | Open **Editors & API access** and copy settings into the local editor. |

Install clients separately and restart Studio to refresh PATH. Detection includes common npm launchers and the Kilo CLI bundled with VS Code. A detected launcher may require additional setup. Support depends on the client version and model template. Agent prompts and tool schemas can consume thousands of tokens. Clients manage their own output limits. Studio's response style and limit apply to Studio chat.

The API is off until you connect. Under **Editors & API access**, enable it to copy the session key. The default OpenAI base URL is `http://127.0.0.1:47831/v1` and the model ID is `cloudex`. Anthropic clients use the same URL without `/v1`. The gateway supports `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages` and `/v1/messages/count_tokens` with Bearer or x-api-key authentication. It forwards streaming and tool calls to the local llama.cpp build. Only the client executes tools. Requests are serialized and limited to 8 MiB.

Keep keys and copied profiles out of version control. Use trusted local clients that support custom endpoints. Cloudex does not create a public tunnel. Vendor-hosted services cannot reach this PC's loopback address. Clients can read files, run commands and contact their own services. Cloudex uses launch arguments, child environment variables and per-launch files under `%LOCALAPPDATA%\Cloudex\Agents`. These files may contain session credentials or client history and persist after disconnect.

### GGUF and mixture of experts

For new servers, install a [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases) that supports your hardware, model architecture, tokenizer and quantization. Set `CLOUDEX_LLAMA_SERVER` to the full executable path before launching Studio or put `llama-server` on PATH. On Windows, Cloudex also checks the Unsloth build at `%USERPROFILE%\.unsloth\llama.cpp\build\bin\Release\llama-server.exe` before PATH. The runtime and model files are separate downloads.

1. Open **Model Hub** and choose a shortcut or the **GGUF · llama.cpp** filter. Try [Qwen4 35B A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) or [Inkling 2 Mini](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF). Search by publisher or repository for other families and merged fine-tunes. Labels such as *uncensored* and *abliterated* come from publishers and do not guarantee behavior.
2. Review the model card, license, quantization, total size and part count. Choose **Download** and then **Start chat**. Already installed variants appear first. For a manual import, place all shards in one folder under `models/`, preserving filenames, and refresh **Models**.
3. Start with **Auto**. The number of active experts affects computation per token. All weights still need disk space and the working set can exceed available RAM and VRAM. A smaller quantization and shorter context can help avoid paging. Check answer quality after changing precision.

| GGUF execution | Behavior |
| --- | --- |
| Auto | Reuses an idle local llama-server for the exact file when available, preferring larger configured expert caches. Otherwise starts an offline server with automatic placement. Falls back to CPU when nvidia-smi reports under 1,536 MiB free on every GPU. |
| Hybrid | Starts a separate server with expert weights on CPU and other layers eligible for GPU offload. |
| CPU only | Starts a separate server with accelerator offload disabled. |

Shared servers must declare `--host 127.0.0.1`, use an absolute model path and expose matching `/props` and `/slots`. Cloudex sends your chat to that local process, which retains its own context, logging and caching settings. Chat asks you to retry busy matches. Coding clients can connect while the model is busy. A shared process stays running when Cloudex exits.

New servers use a private loopback port, a temporary API key and one slot. Studio starts with a 16,384-token context. The CLI defaults to 4,096 tokens. GPU modes request Flash Attention and Q8 KV storage, with a 768 MiB fit margin and automatic MoE cache sizing where supported. Inkling uses zero thinking effort and discourages the thinking delimiter when the tokenizer identifies it, favoring shorter responses. This can trade reasoning quality for lower latency.

```sh
cloudex run ./models/tuned.gguf "Explain cirrus clouds" --tokens 128
cloudex chat ./models/tuned.gguf --context 65536 --tokens 32768
cloudex chat ./models/moe-00001-of-00002.gguf --device hybrid --context 4096
cloudex bench ./models/tuned.gguf "Explain why the sky is blue" --device auto
```

GGUF benchmarks run the same prompt twice with greedy decoding and up to 16 generated tokens each time. The first pass may already have a cached prefix. The report separates first visible text latency, overall throughput, server decode speed and reused prompt tokens. Timing starts after loading the model. The server's generated token count may include control and reasoning tokens.

### Faster everyday chat on Qwen4

Studio keeps the selected style and temperature for Qwen4. **Balanced** is the default. **Quick** is optional. Quick uses greedy decoding and asks for short, direct answers to everyday questions. It keeps your context, message history and output budget. Ask for more detail when needed. Select **Quick** in the composer and choose **Balanced** to restore the usual style and sampling temperature. Studio remembers this choice separately for Qwen4.

For compatible Qwen4 GGUFs with an embedded multi-token prediction head, a new GPU or hybrid server can propose up to four tokens per step. The main model checks the drafts. If the server exits while starting this feature, Cloudex retries without it. Shared servers keep their existing settings. The benchmark panel reports how many drafts the model accepted when the server supplies those counts.

Time to a complete answer depends on the number of generated tokens, expert cache hits, prompt length and system memory pressure. **Benchmarks** sends the same prompt twice without the Quick style instruction to isolate runtime performance. Use several fresh questions in Chat to compare everyday latency.

The optional [SM120 CUDA backend](kernels/blackwell/README.md) provides specialized expert-cache and reduction kernels for compatible Qwen4 GGUF builds on RTX Blackwell. Its benchmark checks equal token IDs at a fixed output length.

### Live Hugging Face Model Hub

Studio searches public [Hugging Face](https://huggingface.co/models) repositories through the [Hub API](https://huggingface.co/docs/hub/api). The default filter covers native families. **All text Safetensors** includes view-only results from other architectures. Choose **GGUF · llama.cpp** to browse quantized models independently of those families.

Cloudex pins the revision, checks hashes and moves verified files under `models/`. Only the selected GGUF variant and its required shards are downloaded. The catalog also reads snapshots in `HF_HUB_CACHE` or the default Hugging Face cache. Cancellation discards staging files. Existing model directories are preserved.

Search terms, filters and selected repository requests go to Hugging Face and its download service. Prompts, attachments and chat history stay local. Hub downloads require public, ungated files. Native downloads need standard floating-point Safetensors with `config.json` and `tokenizer.json`. Cloudex does not run Python code from model repositories.

## Python installation and native first run

Use Python 3.11 in a virtual environment. Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first, then run these commands from the repository root. Replace `./models/local` with a local checkpoint directory containing `config.json`, tokenizer files and weights.

```sh
python -m pip install -e .
cloudex run ./models/local "The first sign of rain was" --tokens 64
cloudex chat ./models/local
```

Chat uses the tokenizer's chat template. Type `/clear` to release the session cache or `/quit` to leave. For a single instruction, use `cloudex run ./models/local "Explain cirrus clouds" --chat-template`. For sampling, add `--temperature 0.7 --top-k 40`. The default is greedy decoding.

## Native engine controls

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

## Native benchmarks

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

## Train a Safetensors adapter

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

Tests construct tiny random checkpoints locally and simulate the Hub and llama.cpp server. They cover prefix branching, draft verification, numerical error in INT8 storage, reference comparisons, CLI benchmarking, training and adapter reload. The Transformers dependency is constrained to 5.17.x because the engine integrates with its [cache interface](https://huggingface.co/docs/transformers/en/kv_cache). See also [bitsandbytes quantization](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes) and [PEFT quantized training](https://huggingface.co/docs/peft/en/developer_guides/quantization).

## License

Cloudex code is released under [The Unlicense](LICENSE). Model weights, datasets and dependencies retain their own licenses.
