"""Shared CUDA extension compiler/loader targeting Blackwell (sm_120) with CUDA 13.2 + ninja.

Ensures `/usr/local/cuda/bin` (CUDA 13.2) always shadows legacy `/usr/bin/nvcc`,
caches compiled `.so` binaries under `~/.cache/hula_cuda_ext/`, and compiles
cleanly for the active GPU's compute capability.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import torch


def _configure_cuda_env() -> str:
    """Ensure CUDA_HOME and PATH point to CUDA 13.x and venv ninja rather than legacy /usr/bin/nvcc."""
    venv_bin = str(Path(sys.executable).resolve().parent)
    if (Path(venv_bin) / "ninja").exists():
        cur_path = os.environ.get("PATH", "")
        if venv_bin not in cur_path.split(":"):
            os.environ["PATH"] = f"{venv_bin}:{cur_path}" if cur_path else venv_bin
    for candidate in ("/usr/local/cuda-13.2", "/usr/local/cuda"):
        nvcc = Path(candidate) / "bin" / "nvcc"
        if nvcc.exists():
            os.environ["CUDA_HOME"] = candidate
            bin_dir = str(Path(candidate) / "bin")
            cur_path = os.environ.get("PATH", "")
            if not cur_path.startswith(bin_dir + ":"):
                os.environ["PATH"] = f"{bin_dir}:{cur_path}"
            break
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        return f"sm_{major}{minor}"
    return "sm_120"


@lru_cache(maxsize=32)
def load_cuda_extension(
    name: str,
    sources: tuple[str, ...],
    extra_cuda_cflags: tuple[str, ...] = (),
    extra_cflags: tuple[str, ...] = ("-O3",),
):
    """Compile (once) and load a PyTorch CUDA C++ extension via ninja."""
    from torch.utils.cpp_extension import load

    arch = _configure_cuda_env()
    build_dir = Path.home() / ".cache" / "hula_cuda_ext" / f"{name}_{arch}"
    build_dir.mkdir(parents=True, exist_ok=True)

    cuda_flags = [
        "-O3",
        f"-arch={arch}",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        *extra_cuda_cflags,
    ]
    return load(
        name=name,
        sources=list(sources),
        extra_cflags=list(extra_cflags),
        extra_cuda_cflags=cuda_flags,
        build_directory=str(build_dir),
        verbose=False,
    )
