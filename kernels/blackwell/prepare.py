"""Stage a private SM120 ggml build from a compatible local source checkout."""

import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = "34c671ade8b6dcfab87ea375cc47a52bdc2a4157b9ba0129e1e219f259493d13"
MIX = "0d46261d710bff78304de95daeedb5c9643d85c05fc33e68ca1fbd1cad2db3ff"
FLAGS = """
#include <cstdlib>
#include <cstdio>
static bool cloudex_enabled(const char * op) {
    const char * setting = std::getenv("CLOUDEX_SM120");
    const bool enabled = setting && setting[0] == '1';
    if (enabled && std::getenv("CLOUDEX_TRACE")) {
        std::fprintf(stderr, "Cloudex SM120: %s\\n", op);
    }
    return enabled;
}
"""


def checked(path, digest):
    data = path.read_text(encoding="utf8")
    if hashlib.sha256(data.encode()).hexdigest() != digest:
        raise ValueError(f"Unsupported source revision for {path.name}. No changes made.")
    return data


def replace(data, before, after):
    if data.count(before) != 1:
        raise ValueError(f"Missing or ambiguous integration point: {before}")
    return data.replace(before, after)


def cache_kernel(data):
    # Keep the library's cache replacement, pinning, order and eviction policy.
    data = replace(
        data,
        "static __global__ void moe_cache_assign(",
        FLAGS + "\ntemplate<bool fast>\nstatic __global__ void moe_cache_assign(",
    )
    a = data.index("        bool first = e >= 0;")
    b = data.index("        // a previous group", a)
    original = data[a:b].replace("bool first =", "first =")
    data = (
        data[:a]
        + """
        bool first;
        if (fast) {
            // One match instruction replaces 32 lane shuffles. Invalid lanes
            // carry -1 and never claim a slot. Keep the lowest lane per ID.
            unsigned peers = __match_any_sync(0xffffffffu, e);
            first = e >= 0 && __ffs(peers) == lane + 1;
        } else {
"""
        + original
        + "        }\n"
        + data[b:]
    )
    # No misses means no victims, hand updates or slot rewrites. The hit pass
    # already pinned live entries and counted distinct experts.
    marker = "    // victims:"
    data = replace(
        data,
        marker,
        """
    if (fast && n_miss == 0) {
        const unsigned unique = __reduce_add_sync(0xffffffffu, unsigned(n_hit));
        if (lane == 0) {
            *n_fill = 0;
            *reinterpret_cast<unsigned long long *>(state + 2) += unique;
        }
        return;
    }

"""
        + marker,
    )
    a = data.index("    moe_cache_assign<<<")
    b = data.index("    CUDA_CHECK", a)
    call = data[a:b]
    data = (
        data[:a]
        + """
    static const bool opt = cloudex_enabled("expert cache");
    const bool fast = opt && ggml_cuda_info().devices[ctx.device].cc == 1200 &&
                      ne0 == 8 && n_ids <= 64;
    if (fast) {
"""
        + call.replace("assign<<<", "assign<true><<<")
        + "    } else {\n"
        + call.replace("assign<<<", "assign<false><<<")
        + "    }\n"
        + data[b:]
    )
    marker = "bool ggml_cuda_moe_cache_lookup_supported"
    data = replace(data, marker, '#include "cloudex-fetch.cuh"\n\n' + marker)
    marker = "    const int64_t chunk ="
    data = replace(
        data,
        marker,
        """
    if (fast && max_nb > 0 && max_nb <= (1LL << 28)) {
        const int tiles = int((max_nb + 16383) / 16384);
        cloudex_fill<<<96, 256, 0, stream>>>((const int32_t *)dst->data, n_ids, ne0,
                                              args, n_banks, tiles);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
"""
        + marker,
    )
    return data


def mix_kernel(data):
    marker = "static __global__ void moe_weighted_reduction_f32"
    data = replace(data, marker, FLAGS + '\n#include "cloudex-reduce.cuh"\n\n' + marker)
    marker = "    launch_moe_weighted_reduction((const float *)"
    return replace(
        data,
        marker,
        """
    static const bool opt = cloudex_enabled("mix8");
    if (opt && ggml_cuda_info().devices[ctx.device].cc == 1200 &&
        n_expert_used == 8 && n_tokens <= 8 && n_embd <= 65536) {
        const dim3 grid((n_embd + 63) / 64, n_tokens);
        const ggml_cuda_kernel_launch_params shape(grid, 64, 0, stream);
        ggml_cuda_kernel_launch(expert_scale ? cloudex_mix8<true> : cloudex_mix8<false>,
            shape, (const float *)experts->data,
            expert_scale ? (const float *)expert_scale->data : (const float *)nullptr,
            (const float *)weights->data, (float *)dst->data, int(n_embd));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
"""
        + marker,
    )


def stage(source, output):
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose an empty build directory outside the source tree.")
    rel = Path("src/ggml-cuda")
    cache = cache_kernel(checked(source / rel / "moe-cache.cu", CACHE))
    mix = mix_kernel(checked(source / rel / "moe-weighted-reduction.cu", MIX))
    shutil.copytree(source, output)
    # Embedded ggml source trees may omit the standalone pkg-config template.
    (output / "ggml.pc.in").touch()
    (output / rel / "moe-cache.cu").write_text(cache, encoding="utf8")
    (output / rel / "moe-weighted-reduction.cu").write_text(mix, encoding="utf8")
    for name in ("fetch.cuh", "reduce.cuh"):
        shutil.copyfile(HERE / name, output / rel / ("cloudex-" + name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Unmodified ggml subdirectory of llama.cpp")
    parser.add_argument("output", type=Path, help="New private directory for the build")
    args = parser.parse_args()
    stage(args.source, args.output)
