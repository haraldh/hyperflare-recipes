"""EXL3 expert sharding matches the vLLM EXL3 plugin and the host plan selects mapped-host placement."""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.exl3.plan import load_host_plan
from hyperflare_recipes.components.exl3.weights import (
    Exl3Projection, load_exl3_experts, shard_columns, shard_rows)

ASSET = (Path(__file__).resolve().parents[2]
         / "hyperflare_recipes/recipes/deepseek41_exl3/assets/plan-blend30-dh.json")
HIDDEN, INTERMEDIATE = 5120, 2304


def _projection(rows, columns, generator, bits=3, codebook="mul1"):
    """An EXL3 projection with the pack's layout: 16x16 tiles of 16 * bits int16 words."""
    return Exl3Projection(
        trellis=torch.randint(-2**15, 2**15, (rows // 16, columns // 16, 16 * bits), dtype=torch.int16,
                              generator=generator),
        suh=torch.randn(rows, generator=generator).half(), svh=torch.randn(columns, generator=generator).half(),
        mcg=codebook == "mcg", mul1=codebook == "mul1")


def test_host_plan_reads_blend30():
    plan = load_host_plan(ASSET, layers=40, experts=384)
    assert len(plan) == 40
    assert 1 in plan[0] and 0 not in plan[0]
    assert all(1 <= len(layer) <= 383 for layer in plan)


def test_host_plan_rejects_out_of_range(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"language_model.model.layers.0.ffn.experts": [384]}))
    with pytest.raises(ValueError, match="384"):
        load_host_plan(path, layers=40, experts=384)


def _vllm_exl3():
    overlay = os.environ.get("FLARE_EXL3_OVERLAY")
    if overlay is None:
        pytest.skip("requires FLARE_EXL3_OVERLAY")
    path = Path(overlay) / "rootfs/usr/local/lib/python3.12/dist-packages/vllm_exl3/exl3.py"
    # exl3.py imports vLLM only inside functions this test does not call; stub the module-level imports.
    for name in ("vllm", "vllm.logger", "vllm.model_executor", "vllm.model_executor.layers",
                 "vllm.model_executor.layers.quantization", "vllm.model_executor.layers.quantization.base_config"):
        sys.modules.setdefault(name, types.ModuleType(name))
    spec = importlib.util.spec_from_file_location("vllm_exl3_reference", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # noqa: BLE001  Report what the reference import needs.
        pytest.skip(f"vllm_exl3 reference not importable without vLLM: {error!r}")
    return module


@pytest.mark.parametrize("rank", [0, 1])
def test_shard_matches_vllm_exl3(rank):
    reference = _vllm_exl3()
    generator = torch.Generator().manual_seed(rank)
    gate = _projection(HIDDEN, INTERMEDIATE, generator)
    down = _projection(INTERMEDIATE, HIDDEN, generator)
    columns, rows = shard_columns(gate, rank, 2), shard_rows(down, rank, 2)
    for field in ("trellis", "suh", "svh"):
        assert torch.equal(getattr(columns, field), reference.shard_exl3_col(getattr(gate, field), field, rank, 2))
        assert torch.equal(getattr(rows, field), reference.shard_exl3_row(getattr(down, field), field, rank, 2))


class _Loader:
    """Checkpoint sources for the experts of layer 0, read by name; `bits[e]` is expert e's K."""

    def __init__(self, bits=(3, 3), codebook="mul1"):
        generator = torch.Generator().manual_seed(7)
        self.sources = {}
        for expert, k in enumerate(bits):
            for projection, (rows, columns) in (("w1", (HIDDEN, INTERMEDIATE)), ("w3", (HIDDEN, INTERMEDIATE)),
                                                ("w2", (INTERMEDIATE, HIDDEN))):
                prefix = f"layers.0.ffn.experts.{expert}.{projection}"
                p = _projection(rows, columns, generator, k, codebook)
                self.sources |= {f"{prefix}.trellis": p.trellis, f"{prefix}.suh": p.suh, f"{prefix}.svh": p.svh,
                                 f"{prefix}.{codebook}": torch.tensor(0, dtype=torch.int32)}

    def source(self, name):
        return self.sources[name]

    def has(self, name):
        return name in self.sources


def test_exl3_experts_route_host_ids_to_host_copy():
    loader, placed = _Loader(), {"device": [], "host": []}

    def storage(kind):
        def allocate(nbytes):
            buffer = torch.empty(nbytes, dtype=torch.uint8)
            placed[kind].append(buffer)
            return buffer
        return allocate

    def copy(destination, source):
        destination.copy_(source)

    experts = load_exl3_experts(loader, 0, rank=1, world=2, experts=2, host=frozenset({1}),
                                device_allocate=storage("device"), host_allocate=storage("host"), copy=copy)
    assert experts.host == frozenset({1}) and experts.bits == (3, 3) and experts.codebook == "mul1"
    host_bytes, = placed["host"]
    device_bytes, = placed["device"]
    for expert, buffer in ((0, device_bytes), (1, host_bytes)):
        for projection in (experts.gate[expert], experts.up[expert], experts.down[expert]):
            for tensor in (projection.trellis, projection.suh, projection.svh):
                start = tensor.data_ptr() - buffer.data_ptr()
                assert 0 <= start and start + tensor.nbytes <= buffer.nbytes
        prefix = f"layers.0.ffn.experts.{expert}"
        assert torch.equal(experts.gate[expert].trellis, loader.sources[prefix + ".w1.trellis"][:, 72:])
        assert torch.equal(experts.down[expert].suh, loader.sources[prefix + ".w2.suh"][1152:])
        assert experts.gate[expert].mul1 and not experts.gate[expert].mcg


def _device(nbytes):
    return torch.empty(nbytes, dtype=torch.uint8)


def _copy(destination, source):
    destination.copy_(source)


def test_exl3_experts_keep_mixed_mcg_bit_widths():
    loader = _Loader(bits=(2, 3, 2), codebook="mcg")
    experts = load_exl3_experts(loader, 0, rank=0, world=2, experts=3, host=frozenset(),
                                device_allocate=_device, host_allocate=_device, copy=_copy)
    assert experts.bits == (2, 3, 2) and experts.codebook == "mcg"
    assert [experts.down[e].trellis.shape[2] for e in range(3)] == [32, 48, 32]
    assert experts.gate[1].mcg and not experts.gate[1].mul1


def test_exl3_experts_reject_mixed_widths_within_an_expert():
    loader = _Loader(bits=(2, 2), codebook="mcg")
    name = "layers.0.ffn.experts.1.w2.trellis"
    loader.sources[name] = torch.zeros(*loader.sources[name].shape[:2], 48, dtype=torch.int16)
    with pytest.raises(ValueError, match="expert 1"):
        load_exl3_experts(loader, 0, rank=0, world=2, experts=2, host=frozenset(),
                          device_allocate=_device, host_allocate=_device, copy=_copy)


def test_exl3_experts_reject_mixed_codebooks():
    loader = _Loader(bits=(3, 3), codebook="mul1")
    for projection in ("w1", "w3", "w2"):
        prefix = f"layers.0.ffn.experts.1.{projection}"
        loader.sources[prefix + ".mcg"] = loader.sources.pop(prefix + ".mul1")
    with pytest.raises(ValueError, match="codebook"):
        load_exl3_experts(loader, 0, rank=0, world=2, experts=2, host=frozenset(),
                          device_allocate=_device, host_allocate=_device, copy=_copy)


def test_launch_groups_split_bit_widths_and_placement():
    from hyperflare_recipes.components.exl3.moe import launch_groups

    groups = launch_groups((2, 3, 2, 3, 2), frozenset({3, 4}))
    assert [(g.bits, g.host, g.experts) for g in groups] == [
        (2, False, (0, 2)), (3, False, (1,)), (2, True, (4,)), (3, True, (3,))]
    for group in groups:
        assert group.mask.dtype == torch.bool and group.mask.shape == (6,) and not group.mask[5]
        assert group.mask.nonzero().flatten().tolist() == list(group.experts)
    assert [(g.bits, g.host) for g in launch_groups((3, 3), frozenset())] == [(3, False)]


def test_prepared_experts_keep_their_storage_alive():
    """The pointer tables hold raw addresses, so the component must own the expert tensors."""
    import gc
    import types
    import weakref

    from hyperflare_recipes.components.exl3.moe import PreparedExl3RoutedExperts

    experts = load_exl3_experts(_Loader(bits=(2, 3), codebook="mcg"), 0, rank=0, world=2, experts=2,
                                host=frozenset(), device_allocate=_device, host_allocate=_device, copy=_copy)
    workspace = types.SimpleNamespace(state_gate=torch.empty(0), multiprocessors=1)
    prepared = PreparedExl3RoutedExperts(experts, workspace=workspace, act_limit=10.0, name="layers.0.experts")
    alive = weakref.ref(experts)
    del experts
    gc.collect()
    assert alive() is not None
    assert prepared.pointers[0].tolist() == [p.trellis.data_ptr() for p in alive().gate]
