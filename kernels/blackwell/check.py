"""Compile the SM120 checks with nvcc from a developer shell."""

import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compile_check(source):
    folder = source / "src/ggml-cuda"
    cache = (folder / "moe-cache.cu").read_text()
    mix = (folder / "moe-weighted-reduction.cu").read_text()
    reference = cache[
        cache.index("#define MOE_CACHE_HDR") : cache.index(
            "bool ggml_cuda_moe_cache_lookup_supported"
        )
    ]
    reference += mix[
        mix.index("static __global__ void moe_weighted_reduction_f32") : mix.index(
            "static void launch_moe_weighted_reduction"
        )
    ]
    (folder / "reference.cuh").write_text(reference)
    subprocess.run(
        [
            "nvcc",
            "-arch=sm_120a",
            "--use_fast_math",
            "-std=c++17",
            "-I",
            str(folder),
            str(HERE / "check.cu"),
            "-o",
            str(source.parent / "check.exe"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    compile_check(parser.parse_args().source.resolve())
