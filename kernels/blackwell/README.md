# Qwen4 on RTX Blackwell

This optional backend targets compute capability **12.0**. It uses the same GGUF tensors and the same sampler as the original server. It does not change the prompt, quantization, context size, draft length, or number of generated tokens.

* The expert cache uses a warp match to identify duplicate misses. A fully resident batch skips eviction. A bounded grid copies only the rows that missed.
* The eight-expert reduction specializes the scaled and unscaled paths. It keeps the FP32 multiply and fused multiply-add order. Other shapes use the host runtime's kernels.

The build requires a compatible **Unsloth llama.cpp** source tree and matching Windows x64 server binaries. The integration checks the content hashes of the two source files it modifies in a separate staging directory. The build was designed for the source packaged with b13121-7c2e69172. The CUDA toolchain, the external source, the resulting library and the model weights are not included here. Their respective licenses apply. In particular, the external MoE cache source carries an AGPL-3.0-only notice. Keep the build private or review its terms before distribution.

## Build and check

Use a Visual Studio x64 developer shell with CUDA 13, Ninja, Python 3.11+ and CMake. Run from the Cloudex project root. Replace the example source and runtime paths with local paths. Use a new staging directory.

```powershell
$llama = "$HOME\.unsloth\llama.cpp"
$work = ".venv\bw"
python kernels/blackwell/prepare.py "$llama\ggml" "$work\ggml"
cmake -S "$work\ggml" -B "$work\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120-real -DGGML_NATIVE=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TESTS=OFF -DGGML_CUDA_GRAPHS=ON -DGGML_CPU=OFF
cmake --build "$work\build" --target ggml-cuda -j 4
python kernels/blackwell/check.py "$work\ggml"
& "$work\check.exe"
python kernels/blackwell/package_runtime.py "$llama\build\bin\Release" "$work\build\bin\ggml-cuda.dll" "$env:CUDA_PATH\bin\x64" "$work\runtime"
```

The isolated test compares output bits, expert IDs, cache state and copied bytes. It also times CUDA graphs on synthetic data. These times are not model throughput.

## Measure the same workload

Launch the staged server with your normal model options on loopback, with `CLOUDEX_SM120=0` for the first run. Run the measurement in another shell. Restart the same staged server with `CLOUDEX_SM120=1` and identical arguments, then repeat. Set `CLOUDEX_TRACE=1` to see which operators are reached. The benchmark takes one warm-up sample followed by three questions and two repeats of each. It measures 64 generated tokens per sample, uses a fixed seed and temperature 0.4, and rejects differences in prompts or output token IDs. Run multiple trials in alternating order. Host paging and the GPU expert cache can dominate the timings.

```powershell
python kernels/blackwell/benchmark.py --port 8080 --output .venv/bw/base.json
# Restart with the custom kernels enabled before the second measurement.
python kernels/blackwell/benchmark.py --port 8080 --output .venv/bw/custom.json
python kernels/blackwell/benchmark.py --compare .venv/bw/base.json .venv/bw/custom.json
```

For Cloudex-managed servers, set `CLOUDEX_SM120_SERVER` to the tested executable. Alternatively, copy the tested runtime into `cloudex-sm120` under the active Python environment and create an empty `verified` file in that directory. The executable must be named `llama-server.exe`. Auto checks existing shared servers first. A shared process cannot change kernels in place. Explicit `CLOUDEX_LLAMA_SERVER` takes precedence. Set `CLOUDEX_SM120=0` to disable the automatic side build. CPU execution and other architectures keep their normal backend.

## Local placement profiles

A tested side build can carry an optional `qwen4-profile.json` beside the executable. The profile has the first shard's `file` name, total `bytes`, minimum available `vram_mib` and `ram_mib`, `host_layers`, `cache_mib`, and a `custom` boolean. Use `false` to keep stock kernels with the measured placement. `CLOUDEX_SM120=1` explicitly selects custom kernels for that build. A filename and size match is a placement hint, not a content integrity check.

Auto applies a matching profile only for contexts up to 4,096 tokens, when memory permits and the server supports the MoE cache. If a profiled server fails at startup, Cloudex retries automatic placement. Shared servers retain the context and memory split they were launched with.
