"""The DeepSeek V4.1 loader transfers EXL3 experts unchanged into device and mapped-host storage."""

import ctypes
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_DSV41_EXL3_SNAPSHOT"),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and FLARE_DSV41_EXL3_SNAPSHOT")

LAYER = 3


def _mapped_host(owners):
    """Pinned host bytes with a CUDA view at the same address, as CoreStorage.host_allocate provides."""
    from b12x.sequence._shared.disk_table import _tensor_from_pointer

    def allocate(nbytes):
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        owners.append(host)
        return _tensor_from_pointer(host.data_ptr(), shape=(nbytes,), dtype=torch.uint8,
                                    device=torch.device("cuda", 0), nbytes=nbytes)
    return allocate


@pytest.mark.parametrize("rank", [0, 1])
def test_loader_places_exl3_experts_by_host_plan(rank):
    from safetensors import safe_open

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.exl3.plan import load_host_plan
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader
    from hyperflare_recipes.recipes.deepseek41_exl3.recipe import HOST_PLAN

    snapshot = Path(os.environ["FLARE_DSV41_EXL3_SNAPSHOT"])
    host = load_host_plan(HOST_PLAN, layers=40, experts=384)[LAYER]
    owners = []
    manifest = inspect_indexed_checkpoint(snapshot)
    with DeepSeekWeightLoader(manifest, torch.device("cuda", 0), shard=TensorParallelShard(rank, 2),
                              prefixes=(f"layers.{LAYER}.ffn.experts.",)) as loader:
        experts = loader.load_exl3_experts(LAYER, host, host_allocate=_mapped_host(owners))
    assert experts.host == host and experts.bits == 3
    index = loader.manifest.tensors
    width = 72
    for expert in (min(host), min(set(range(384)) - host)):
        name = f"layers.{LAYER}.ffn.experts.{expert}.w1.trellis"
        with safe_open(snapshot / index[name].shard, framework="pt") as file:
            gate = file.get_tensor(name)[:, rank * width:(rank + 1) * width]
            down_suh = file.get_tensor(name.replace("w1.trellis", "w2.suh"))[rank * 1152:(rank + 1) * 1152]
        assert torch.equal(experts.gate[expert].trellis.cpu(), gate)
        assert torch.equal(experts.down[expert].suh.cpu(), down_suh)
        pointer = experts.gate[expert].trellis.data_ptr()
        on_host = any(o.data_ptr() <= pointer < o.data_ptr() + o.nbytes for o in owners)
        assert on_host == (expert in host)
