#!/usr/bin/env python3
"""Build the xmoe EXL3 MoE extension for this environment's PyTorch.

The sources come from the DeepSeek V4.1 EXL3 overlay (recipe/kernels/xmoe) with
tools/xmoe-caller-locks.patch applied: xmoe_set_locks hands xmoe two caller-owned
lock buffers, so preparation can place them in core storage instead of xmoe
allocating them with cudaMalloc. The build compiles SM120a SASS only and writes
<kernel-cache>/xmoe/xmoe.so, where hyperflare_recipes.components.exl3.kernels
loads it.

    .venv/bin/python tools/build_xmoe.py --overlay OVERLAY --kernel-cache ~/.cache/flare/kernels
"""

import argparse
import glob
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

PATCH = Path(__file__).with_name("xmoe-caller-locks.patch")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--kernel-cache", type=Path, required=True)
    args = parser.parse_args()
    # Build-tool inputs, read by torch.utils.cpp_extension in this process only.
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    os.environ.setdefault("MAX_JOBS", "8")
    from torch.utils.cpp_extension import load

    output = args.kernel_cache / "xmoe"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(shutil.copytree(args.overlay / "recipe/kernels/xmoe", Path(scratch) / "xmoe"))
        for path in (source, *source.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)
        subprocess.run(["patch", "--quiet", "-p1", "-d", str(source), "-i", str(PATCH)], check=True)
        build = Path(scratch) / "build"
        build.mkdir()
        module = load(name="xmoe", sources=[str(source / "bindings.cpp"), str(source / "quant/exl3_moe.cu"),
                                            str(source / "quant/exl3_devctx.cu"),
                                            *sorted(glob.glob(str(source / "quant/comp_units/exl3_moe_inst_k*_cb*.cu")))],
                      extra_cflags=["-Ofast"], extra_cuda_cflags=["-lineinfo", "-O3", "--use_fast_math"],
                      build_directory=str(build), verbose=False)
        shutil.copy2(module.__file__, output / "xmoe.so")
    print(output / "xmoe.so")


if __name__ == "__main__":
    main()
