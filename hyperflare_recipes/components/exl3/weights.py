"""EXL3 routed-expert weights, partitioned for tensor parallelism and placed in device or mapped host storage.

Each projection is an EXL3 trellis of 16x16 tiles, `[in / 16, out / 16, 16 * bits]` int16, with
input (`suh`) and output (`svh`) sign vectors for its Hadamard rotations. Tensor parallelism
splits the expert intermediate dimension: gate and up keep half of their output tiles and
`svh`, down keeps half of its input tiles and `suh`, as the vLLM EXL3 plugin does.

Experts of one layer may use different bit widths; the three projections of one expert share
one width, and every expert of a layer uses one codebook (MCG or MUL1).
"""

from dataclasses import dataclass

import torch

_ALIGNMENT = 256
_PROJECTIONS = (("gate", "w1"), ("up", "w3"), ("down", "w2"))
_POINTER_TABLES = tuple(f"{projection}_{field}" for projection, _ in _PROJECTIONS
                        for field in ("trellis", "suh", "svh"))


@dataclass(frozen=True)
class Exl3Projection:
    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    mcg: bool
    mul1: bool


def _part(size: int, rank: int, world: int) -> slice:
    if size % world:
        raise ValueError(f"EXL3 dimension {size} is not divisible by {world} ranks")
    width = size // world
    return slice(rank * width, (rank + 1) * width)


def shard_columns(p: Exl3Projection, rank: int, world: int) -> Exl3Projection:
    """Gate and up: keep this rank's output tiles and output signs."""
    return Exl3Projection(p.trellis[:, _part(p.trellis.shape[1], rank, world)], p.suh,
                          p.svh[_part(p.svh.shape[0], rank, world)], p.mcg, p.mul1)


def shard_rows(p: Exl3Projection, rank: int, world: int) -> Exl3Projection:
    """Down: keep this rank's input tiles and input signs."""
    return Exl3Projection(p.trellis[_part(p.trellis.shape[0], rank, world)],
                          p.suh[_part(p.suh.shape[0], rank, world)], p.svh, p.mcg, p.mul1)


@dataclass(frozen=True)
class Exl3Experts:
    gate: tuple[Exl3Projection, ...]
    up: tuple[Exl3Projection, ...]
    down: tuple[Exl3Projection, ...]
    host: frozenset[int]
    bits: tuple[int, ...]  # Per expert.
    codebook: str  # "mcg" or "mul1".

    def pointer_tables(self, device) -> dict[str, torch.Tensor]:
        """Per-expert int64 address tables in the order exl3_moe consumes them."""
        tables = {}
        for name in _POINTER_TABLES:
            projection, field = name.split("_")
            tables[name] = torch.tensor([getattr(p, field).data_ptr() for p in getattr(self, projection)],
                                        dtype=torch.int64, device=device)
        return tables


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGNMENT) * _ALIGNMENT


def load_exl3_experts(loader, layer: int, *, rank: int, world: int, experts: int, host: frozenset[int],
                      device_allocate, host_allocate, copy) -> Exl3Experts:
    """Load one layer's rank-local EXL3 experts.

    `loader.source(name)` returns a sliceable checkpoint view and `loader.has(name)` reports
    marker tensors. `device_allocate(nbytes)` and `host_allocate(nbytes)` return one uint8
    buffer each for the layer's device and host experts (the host buffer is the GPU view of a
    mapped host region); `copy(destination, source)` transfers a checkpoint view.
    """
    sources = {}
    for expert in range(experts):
        for role, name in _PROJECTIONS:
            prefix = f"layers.{layer}.ffn.experts.{expert}.{name}"
            p = Exl3Projection(loader.source(prefix + ".trellis"), loader.source(prefix + ".suh"),
                               loader.source(prefix + ".svh"), loader.has(prefix + ".mcg"),
                               loader.has(prefix + ".mul1"))
            if p.mcg == p.mul1:
                raise ValueError(f"{prefix} must carry exactly one EXL3 codebook marker (mcg or mul1)")
            sources[expert, role] = shard_rows(p, rank, world) if role == "down" else shard_columns(p, rank, world)
    bits = []
    for expert in range(experts):
        widths = {sources[expert, role].trellis.shape[2] // 16 for role, _ in _PROJECTIONS}
        if len(widths) != 1:
            raise ValueError(f"layer {layer} expert {expert} mixes EXL3 bit widths {sorted(widths)}")
        bits.append(widths.pop())
    codebooks = {"mcg" if p.mcg else "mul1" for p in sources.values()}
    if len(codebooks) != 1:
        raise ValueError(f"layer {layer} mixes EXL3 codebooks {sorted(codebooks)}")

    def size(ids):
        return sum(_aligned(getattr(sources[e, role], field).nbytes)
                   for e in ids for role, _ in _PROJECTIONS for field in ("trellis", "suh", "svh"))

    placement = {False: [e for e in range(experts) if e not in host], True: sorted(host)}
    buffers = {False: device_allocate(size(placement[False])) if placement[False] else None,
               True: host_allocate(size(placement[True])) if placement[True] else None}
    loaded = {}
    for on_host, ids in placement.items():
        cursor = 0
        for expert in ids:
            for role, _ in _PROJECTIONS:
                source, fields = sources[expert, role], {}
                for field in ("trellis", "suh", "svh"):
                    view = getattr(source, field)
                    target = buffers[on_host][cursor:cursor + view.nbytes].view(view.dtype).view(view.shape)
                    copy(target, view)
                    fields[field] = target
                    cursor += _aligned(view.nbytes)
                loaded[expert, role] = Exl3Projection(**fields, mcg=source.mcg, mul1=source.mul1)
    return Exl3Experts(*(tuple(loaded[e, role] for e in range(experts)) for role, _ in _PROJECTIONS),
                       host=frozenset(host), bits=tuple(bits), codebook=codebooks.pop())
