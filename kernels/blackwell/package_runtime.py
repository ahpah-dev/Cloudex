"""Assemble a private Windows runtime without modifying an existing llama.cpp installation."""

import argparse
import shutil
from pathlib import Path


def package(stock, backend, cuda, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new destination. {destination} already exists.")
    files = [stock / "llama-server.exe", stock / "ggml-base.dll", stock / "ggml.dll", backend]
    files.extend(
        f for f in stock.glob("*.dll") if f.name.startswith(("ggml-cpu-", "llama", "mtmd"))
    )
    for name in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
        files.append(cuda / name)
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(str(f))
    destination.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, destination / f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path, help="Compatible Windows llama.cpp server directory")
    p.add_argument("backend", type=Path, help="New ggml-cuda.dll")
    p.add_argument("cuda", type=Path, help="Directory with the CUDA 13 runtime and cuBLAS DLLs")
    p.add_argument("destination", type=Path, help="New, empty side build directory")
    a = p.parse_args()
    package(a.stock, a.backend, a.cuda, a.destination)
