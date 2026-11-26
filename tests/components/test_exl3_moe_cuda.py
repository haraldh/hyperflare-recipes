"""Captured EXL3 routed experts with mapped-host experts match the plain single-launch xmoe computation.

The reference is the same component built with every expert in device memory and run eagerly: one
exl3_moe launch per 2048-row slice, no SM budget, no auxiliary stream. The tests therefore check what
the prepared component adds: host placement, the split launch, stream joins, row slicing,
graph capture and inactive rows. Kernel arithmetic is the EXL3 pack's measured kernel.
"""

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_DSV41_EXL3_SNAPSHOT"),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and FLARE_DSV41_EXL3_SNAPSHOT")

LAYER, RANK, WORLD, EXPERTS, TOP_K, HIDDEN, LIMIT = 3, 0, 2, 384, 6, 5120, 10.0
KERNELS = Path.home() / ".cache/flare/kernels"
PLAN = (Path(__file__).resolve().parents[2]
        / "hyperflare_recipes/recipes/deepseek41_exl3/assets/plan-blend30-dh.json")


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


def _copy(destination, source):
    destination.copy_(source)


def _load(host):
    from hyperflare_recipes.components.exl3.weights import load_exl3_experts

    return load_exl3_experts(
        _Checkpoint(Path(os.environ["FLARE_DSV41_EXL3_SNAPSHOT"])), LAYER, rank=RANK, world=WORLD,
        experts=EXPERTS, host=host,
        device_allocate=lambda n: torch.empty(n, dtype=torch.uint8, device="cuda"),
        host_allocate=lambda n: torch.empty(n, dtype=torch.uint8, pin_memory=True),
        copy=_copy)


@pytest.fixture(scope="module")
def layers():
    from hyperflare_recipes.components.exl3.plan import load_host_plan

    host = load_host_plan(PLAN, layers=40, experts=EXPERTS)[LAYER]
    assert host, "blend30 must place experts of this layer in host memory"
    return {"split": _load(host), "device": _load(frozenset())}


@pytest.fixture(scope="module")
def workspace():
    from hyperflare_recipes.components.exl3.kernels import load_xmoe
    from hyperflare_recipes.components.exl3.moe import Exl3Workspace

    return Exl3Workspace.allocate(load_xmoe(KERNELS), torch.device("cuda"), hidden=HIDDEN,
                                  intermediate=2304 // WORLD, allocate=torch.empty)


def _experts(experts, workspace):
    from hyperflare_recipes.components.exl3.moe import PreparedExl3RoutedExperts

    return PreparedExl3RoutedExperts(experts, workspace=workspace, act_limit=LIMIT, name="layers.3.experts")


def _routes(rows, *, seed=0, choices=None):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    source = (torch.randn(rows, HIDDEN, device="cuda", generator=generator) * 0.5).to(torch.bfloat16)
    if choices is None:
        ids = torch.stack([torch.randperm(EXPERTS, device="cuda", generator=generator)[:TOP_K] for _ in range(rows)])
    else:
        ids = torch.tensor(choices, device="cuda").expand(rows, TOP_K)
    weights = torch.rand(rows, TOP_K, device="cuda", generator=generator)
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


def _row_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-6)).max().item()


# Per-row relative L2 bound. Measured on SM120 (layer 3, rank 0 of 2, 108 host experts): the split
# launch differs from the single-launch reference by 1.6e-3 to 1.9e-3 for 1 to 4096 rows, because
# host experts run the group kernel and the reference runs the flat kernel; capture adds at most
# 1.1e-4 (atomic accumulation order), and the reference repeats within 1.1e-4. BF16 output
# rounding alone is 2**-8 relative per element.
BOUND = 8e-3


@pytest.mark.parametrize("rows", [1, 6, 24, 4096])
def test_exl3_moe_matches_reference(layers, workspace, rows):
    split, plain = _experts(layers["split"], workspace), _experts(layers["device"], workspace)
    source, ids, weights = _routes(rows)
    expected = plain(source, ids, weights)
    assert expected.abs().sum() > 0
    assert _row_error(_captured(split, source, ids, weights), expected) <= BOUND


def test_exl3_moe_skewed_prefill_matches_reference(layers, workspace):
    host = sorted(layers["split"].host)
    device = [e for e in range(EXPERTS) if e not in layers["split"].host]
    split, plain = _experts(layers["split"], workspace), _experts(layers["device"], workspace)
    # Every one of 4096 rows selects the same three device and three host experts: 4096 rows per expert.
    source, ids, weights = _routes(4096, choices=[device[0], host[0], device[1], host[1], device[2], host[2]])
    expected = plain(source, ids, weights)
    assert _row_error(_captured(split, source, ids, weights), expected) <= BOUND


@pytest.mark.parametrize("placement", ["host", "device"])
def test_exl3_moe_all_host_and_no_host_routes(layers, workspace, placement):
    pool = sorted(layers["split"].host) if placement == "host" else [
        e for e in range(EXPERTS) if e not in layers["split"].host]
    split, plain = _experts(layers["split"], workspace), _experts(layers["device"], workspace)
    source, ids, weights = _routes(24, choices=pool[:TOP_K])
    expected = plain(source, ids, weights)
    assert _row_error(_captured(split, source, ids, weights), expected) <= BOUND


def test_exl3_moe_inactive_rows_do_not_change_active_output(layers, workspace):
    split = _experts(layers["split"], workspace)
    source, ids, weights = _routes(24, seed=3)
    padded_ids, padded_weights = ids.clone(), weights.clone()
    padded_ids[6:], padded_weights[6:] = -1, 0
    active = _captured(split, source[:6].contiguous(), ids[:6].contiguous(), weights[:6].contiguous())
    padded = _captured(split, source, padded_ids, padded_weights)
    assert _row_error(padded[:6], active) <= 1e-6
    assert torch.count_nonzero(padded[6:]) == 0


def test_exl3_moe_is_linear_in_route_weights(layers, workspace):
    split = _experts(layers["split"], workspace)
    source, ids, weights = _routes(24, seed=5)
    single = _captured(split, source, ids, weights)
    double = _captured(split, source, ids, weights * 2)
    assert _row_error(double, single * 2) <= BOUND
    assert torch.count_nonzero(_captured(split, source, ids, torch.zeros_like(weights))) == 0


def test_exl3_moe_skewed_rows_match_single_row_calls(layers, workspace):
    """Each row depends only on itself; a one-row call cannot exceed the per-expert row capacity."""
    host = sorted(layers["split"].host)
    device = [e for e in range(EXPERTS) if e not in layers["split"].host]
    split, plain = _experts(layers["split"], workspace), _experts(layers["device"], workspace)
    source, ids, weights = _routes(4096, seed=11, choices=[device[0], host[0], device[1], host[1], device[2], host[2]])
    full = _captured(split, source, ids, weights)
    for row in (0, 2047, 2048, 4095):
        alone = plain(source[row:row + 1].contiguous(), ids[row:row + 1].contiguous(), weights[row:row + 1].contiguous())
        assert _row_error(full[row:row + 1], alone) <= BOUND, row
