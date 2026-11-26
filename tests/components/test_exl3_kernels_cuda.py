"""The xmoe extension built for the recipe environment exposes its MoE entry points as SM120a SASS."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned GPU")

CACHE = Path.home() / ".cache/flare/kernels"


def test_xmoe_exports_moe_entry_points():
    from hyperflare_recipes.components.exl3.kernels import load_xmoe

    module = load_xmoe(CACHE)
    for name in ("exl3_moe", "exl3_moe_max_concurrency", "xmoe_set_sm_budget", "xmoe_set_force_group",
                 "xmoe_set_lock_slot", "xmoe_set_group_width"):
        assert hasattr(module, name), name


def test_xmoe_contains_sm120a_sass():
    from hyperflare_recipes.components.exl3.kernels import xmoe_path

    cuobjdump = shutil.which("cuobjdump")
    assert cuobjdump is not None, "cuobjdump must be on PATH (nix develop provides it)"
    path = xmoe_path(CACHE)
    elves = subprocess.run([cuobjdump, "--list-elf", str(path)], check=True, capture_output=True, text=True).stdout
    assert "sm_120a" in elves
    ptx = subprocess.run([cuobjdump, "--list-ptx", str(path)], capture_output=True, text=True).stdout
    assert ptx.strip() == ""


def test_missing_xmoe_names_the_build_tool(tmp_path):
    from hyperflare_recipes.components.exl3.kernels import load_xmoe

    with pytest.raises(FileNotFoundError, match="tools/build_xmoe.py"):
        load_xmoe(tmp_path)
