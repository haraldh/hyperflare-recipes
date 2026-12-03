"""Captured EXL3 MCG routed experts of mixed bit widths equal the sum of their single-expert outputs.

A layer whose experts use K2 and K3 runs one exl3_moe launch per width, each with the other
width's expert counts negated. The reference never mixes widths: it calls the component once per
routed expert with one route per row (one launch, one expert, weight 1) and combines those
outputs with the route weights in FP32. Kernel arithmetic is the xmoe build's own.
"""

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_DSV41_EXL3_MCG_SNAPSHOT"),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and FLARE_DSV41_EXL3_MCG_SNAPSHOT")

LAYER, RANK, WORLD, EXPERTS, TOP_K, HIDDEN, LIMIT = 3, 0, 2, 384, 6, 5120, 10.0
KERNELS = Path.home() / ".cache/flare/kernels"


class _Checkpoint:
    def __init__(self, snapshot: Path):
        import json

        from safetensors import safe_open

        self.snapshot = snapshot
        self.index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}
        self.safe_open = safe_open

    def source(self, name):
        file = self.index[name]
        if file not in self.files:
            self.files[file] = self.safe_open(self.snapshot / file, framework="pt")
        return self.files[file].get_tensor(name)

    def has(self, name):
        return name in self.index


def _load(host):
    from hyperflare_recipes.components.exl3.weights import load_exl3_experts

    def copy(destination, source):
        destination.copy_(source)

    return load_exl3_experts(
        _Checkpoint(Path(os.environ["FLARE_DSV41_EXL3_MCG_SNAPSHOT"])), LAYER, rank=RANK, world=WORLD,
        experts=EXPERTS, host=host,
        device_allocate=lambda n: torch.empty(n, dtype=torch.uint8, device="cuda"),
        host_allocate=lambda n: torch.empty(n, dtype=torch.uint8, pin_memory=True),
        copy=copy)


@pytest.fixture(scope="module")
def device_layer():
    layer = _load(frozenset())
    assert layer.codebook == "mcg" and set(layer.bits) == {2, 3}
    return layer


@pytest.fixture(scope="module")
def pools(device_layer):
    k2 = [e for e, k in enumerate(device_layer.bits) if k == 2]
    k3 = [e for e, k in enumerate(device_layer.bits) if k == 3]
    return k2, k3


@pytest.fixture(scope="module")
def workspace():
    from hyperflare_recipes.components.exl3.kernels import load_xmoe
    from hyperflare_recipes.components.exl3.moe import Exl3Workspace

    return Exl3Workspace.allocate(load_xmoe(KERNELS), torch.device("cuda"), hidden=HIDDEN,
                                  intermediate=2304 // WORLD, allocate=torch.empty)


def _experts(experts, workspace):
    from hyperflare_recipes.components.exl3.moe import PreparedExl3RoutedExperts

    return PreparedExl3RoutedExperts(experts, workspace=workspace, act_limit=LIMIT, name="layers.3.experts")


def _routes(rows, pool, *, seed=0):
    """Each row picks TOP_K distinct experts from `pool`, with positive weights summing to 1.5."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    source = (torch.randn(rows, HIDDEN, device="cuda", generator=generator) * 0.5).to(torch.bfloat16)
    choices = torch.tensor(pool, device="cuda")
    ids = torch.stack([choices[torch.randperm(len(pool), device="cuda", generator=generator)[:TOP_K]]
                       for _ in range(rows)])
    weights = torch.rand(rows, TOP_K, device="cuda", generator=generator) + 0.1
    return source, ids.to(torch.int32).contiguous(), (weights / weights.sum(1, keepdim=True) * 1.5).contiguous()


def _captured(experts, source, ids, weights):
    """Warm once, capture into a graph, then replay and return the graph's output."""
    experts(source, ids, weights)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="global"):
        output = experts(source, ids, weights)
    graph.replay()
    torch.cuda.synchronize()
    return output.clone()


def _reference(experts, source, ids, weights):
    """Sum of single-expert, single-route calls weighted in FP32."""
    expected = torch.zeros(source.shape, dtype=torch.float32, device=source.device)
    ones = torch.ones(source.shape[0], 1, device=source.device)
    for expert in ids.unique().tolist():
        alone = experts(source, torch.full((source.shape[0], 1), expert, dtype=torch.int32, device=source.device),
                        ones).float()
        expected += alone * (weights * (ids == expert)).sum(1, keepdim=True)
    return expected


def _row_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-6)).max().item()


# Per-row relative L2 bound. Measured on SM120 (layer 3, rank 0 of 2, five seeds per case): the
# mixed call differs from the FP32 sum of single-expert calls by 2.6e-3 to 2.7e-3 for 1 to 2049
# rows, because the reference rounds each single-expert output to BF16 (2**-8 relative per
# element) before weighting while the mixed call accumulates in FP32; host groups differ from the
# all-device layer by up to 2.0e-3 (group against flat kernel); a captured call repeats within
# 4e-6.
BOUND = 8e-3


@pytest.mark.parametrize("rows", [1, 6, 24, 2049])
def test_mixed_widths_match_single_expert_sum(device_layer, pools, workspace, rows):
    k2, k3 = pools
    experts = _experts(device_layer, workspace)
    source, ids, weights = _routes(rows, k2[:6] + k3[:6], seed=rows)
    assert (torch.isin(ids, torch.tensor(k2, device="cuda")).any(1)
            & torch.isin(ids, torch.tensor(k3, device="cuda")).any(1)).any()
    expected = _reference(experts, source, ids, weights)
    assert expected.abs().sum() > 0
    assert _row_error(_captured(experts, source, ids, weights), expected) <= BOUND


def test_host_groups_of_both_widths_match_device_layer(device_layer, pools, workspace):
    k2, k3 = pools
    split = _experts(_load(frozenset(k2[:3] + k3[:3])), workspace)
    plain = _experts(device_layer, workspace)
    source, ids, weights = _routes(24, k2[:6] + k3[:6], seed=7)
    assert _row_error(_captured(split, source, ids, weights), _captured(plain, source, ids, weights)) <= BOUND


def test_inactive_rows_stay_zero(device_layer, pools, workspace):
    k2, k3 = pools
    experts = _experts(device_layer, workspace)
    source, ids, weights = _routes(24, k2[:6] + k3[:6], seed=3)
    padded_ids, padded_weights = ids.clone(), weights.clone()
    padded_ids[6:], padded_weights[6:] = -1, 0
    active = _captured(experts, source[:6].contiguous(), ids[:6].contiguous(), weights[:6].contiguous())
    padded = _captured(experts, source, padded_ids, padded_weights)
    assert _row_error(padded[:6], active) <= 1e-6
    assert torch.count_nonzero(padded[6:]) == 0
