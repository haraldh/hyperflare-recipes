"""Captured EXL3 routed experts executed by xmoe, with host-resident experts on an auxiliary stream.

`exl3_moe` covers at most `TEMP_ROWS` rows per expert in one launch. A token selects an expert
at most once, so a launch over at most `TEMP_ROWS` tokens cannot overflow; larger calls run as
consecutive launches over fixed row slices. The slice boundaries depend only on the captured
shape, so no host synchronization decides the dispatch.

One exl3_moe launch serves experts of one bit width. Each slice issues one launch per launch
group (`launch_groups`: one bit width on one placement), all accumulating into the same FP32
output with atomics. Expert counts are negated for the experts a launch skips, which keeps the
row offsets of the shared sorted route list.

When a layer has host-resident experts, device groups run on the current stream; host groups run
on an auxiliary stream with their own lock buffer, temporary groups and SM budget, so their PCIe
reads overlap the device experts. Both grids must be co-resident because their group barriers
spin; the budgets partition the SMs between them. Groups on one stream run one after another.

Router IDs of -1 (inactive or padded rows) map to the ignored sentinel bin.
"""

from dataclasses import dataclass

import torch

from .weights import Exl3Experts

TEMP_ROWS = 2048
SMS_PER_EXPERT_GROUP = 8
ACTIVATION_SILU = 0
# SM budgets for the host-expert launch, and its expert group width, as the EXL3 pack serves them.
HOST_SMS_DECODE, HOST_SMS_PREFILL, HOST_GROUP_WIDTH, DECODE_ROWS = 32, 64, 16, 64

_XMOE = None
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
_WORKSPACES: dict[int, "Exl3Workspace"] = {}


@dataclass(frozen=True)
class Exl3Workspace:
    """exl3_moe temporaries shared by every layer; captured layers execute serially.

    It also owns xmoe's two lock buffers (tile locks, barrier counters and scheduler state for
    the main- and auxiliary-stream launches), zero-initialized and self-resetting. They come
    from the same allocator as the temporaries, so a prepared core records them as owned
    storage instead of memory xmoe allocated itself.
    """

    state_gate: torch.Tensor
    state_up: torch.Tensor
    intermediate_gate: torch.Tensor
    intermediate_up: torch.Tensor
    locks: torch.Tensor
    locks_alt: torch.Tensor
    multiprocessors: int

    @classmethod
    def allocate(cls, xmoe, device: torch.device, *, hidden: int, intermediate: int, allocate=torch.empty):
        global _XMOE
        _XMOE = xmoe
        index = device.index if device.index is not None else torch.cuda.current_device()
        groups = int(xmoe.exl3_moe_max_concurrency(index))
        state = [allocate((groups, TEMP_ROWS, hidden), dtype=torch.float16, device=device) for _ in range(2)]
        inner = [allocate((groups, TEMP_ROWS, intermediate), dtype=torch.float16, device=device) for _ in range(2)]
        locks = [allocate((int(xmoe.xmoe_lock_bytes()),), dtype=torch.uint8, device=device).zero_() for _ in range(2)]
        xmoe.xmoe_set_locks(index, locks[0].data_ptr(), locks[1].data_ptr())
        workspace = cls(*state, *inner, *locks, torch.cuda.get_device_properties(index).multi_processor_count)
        _WORKSPACES[index] = workspace
        return workspace

    @staticmethod
    def current(device: torch.device) -> "Exl3Workspace":
        """The workspace weight loading allocated for this device."""
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index not in _WORKSPACES:
            raise RuntimeError(f"no EXL3 workspace was allocated for cuda:{index}")
        return _WORKSPACES[index]

    def temps(self, groups: slice) -> list[torch.Tensor]:
        return [t[groups] for t in (self.state_gate, self.state_up, self.intermediate_gate, self.intermediate_up)]


@dataclass(frozen=True)
class LaunchGroup:
    """Experts one exl3_moe launch serves: one bit width on one placement."""

    bits: int
    host: bool
    experts: tuple[int, ...]
    mask: torch.Tensor  # bool, one entry per expert plus the ignored sentinel bin (always False)


def launch_groups(bits: tuple[int, ...], host: frozenset[int]) -> tuple[LaunchGroup, ...]:
    """Device groups first, then host groups, each in ascending bit width."""
    groups = []
    for on_host in (False, True):
        for width in sorted(set(bits)):
            members = tuple(e for e, k in enumerate(bits) if k == width and (e in host) == on_host)
            if members:
                mask = torch.zeros(len(bits) + 1, dtype=torch.bool)
                mask[list(members)] = True
                groups.append(LaunchGroup(width, on_host, members, mask))
    return tuple(groups)


@torch.library.custom_op("hyperflare_exl3::routed_experts", mutates_args=())
def routed_experts(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, masks: list[torch.Tensor],
                   group_bits: list[int], group_host: list[bool], pointers: list[torch.Tensor],
                   temps: list[torch.Tensor], mcg: bool, act_limit: float, multiprocessors: int) -> torch.Tensor:
    rows, hidden = source.shape
    accumulator = torch.zeros(rows, hidden, dtype=torch.float32, device=source.device)
    half = source.to(torch.float16)
    for start in range(0, rows, TEMP_ROWS):
        stop = min(start + TEMP_ROWS, rows)
        _launch(half[start:stop], accumulator[start:stop], ids[start:stop], weights[start:stop], masks,
                group_bits, group_host, pointers, temps, mcg, act_limit, multiprocessors)
    return accumulator.to(source.dtype)


@routed_experts.register_fake
def _(source, ids, weights, masks, group_bits, group_host, pointers, temps, mcg, act_limit, multiprocessors):
    return torch.empty_like(source)


def _launch(half, accumulator, ids, weights, masks, group_bits, group_host, pointers, temps, mcg, act_limit,
            multiprocessors):
    xmoe = _XMOE
    rows, top_k = ids.shape
    experts = masks[0].shape[0] - 1
    local = ids.reshape(-1).to(torch.int64)
    local = torch.where((local < 0) | (local >= experts), experts, local)
    counts = torch.zeros(experts + 1, dtype=torch.int64, device=half.device)
    counts.scatter_add_(0, local, torch.ones_like(local))
    order = local.argsort(stable=True)
    tokens = torch.arange(rows, device=half.device, dtype=torch.int64).repeat_interleave(top_k)[order]
    route_weights = weights.reshape(-1).to(torch.float16)[order]
    flags = (mcg, not mcg) * 3

    def run(mask, bits, groups):
        count = torch.where(mask, counts, -counts)
        xmoe.exl3_moe(half, accumulator, count, tokens, route_weights, *(t[groups] for t in temps),
                      ACTIVATION_SILU, bits, bits, bits, *pointers, *flags, act_limit, -1)

    device = [(m, k) for m, k, h in zip(masks, group_bits, group_host) if not h]
    host = [(m, k) for m, k, h in zip(masks, group_bits, group_host) if h]
    if not host:
        for mask, bits in device:
            run(mask, bits, slice(None))
        return
    all_groups = temps[0].shape[0]
    host_sms = HOST_SMS_DECODE if rows <= DECODE_ROWS else HOST_SMS_PREFILL
    host_groups = host_sms // SMS_PER_EXPERT_GROUP
    device_groups = all_groups - host_groups
    main = torch.cuda.current_stream(half.device)
    side = _SIDE_STREAMS.get(half.device.index)
    if side is None:
        side = _SIDE_STREAMS[half.device.index] = torch.cuda.Stream(half.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        xmoe.xmoe_set_lock_slot(1)
        xmoe.xmoe_set_sm_budget(host_sms)
        xmoe.xmoe_set_force_group(1)
        xmoe.xmoe_set_group_width(HOST_GROUP_WIDTH)
        try:
            for mask, bits in host:
                run(mask, bits, slice(device_groups, None))
        finally:
            xmoe.xmoe_set_group_width(0)
            xmoe.xmoe_set_force_group(0)
            xmoe.xmoe_set_sm_budget(0)
            xmoe.xmoe_set_lock_slot(0)
    xmoe.xmoe_set_sm_budget(multiprocessors - host_sms)
    try:
        for mask, bits in device:
            run(mask, bits, slice(None, device_groups))
    finally:
        xmoe.xmoe_set_sm_budget(0)
    main.wait_stream(side)


class PreparedExl3RoutedExperts:
    """Routed experts with the functional call contract of PreparedRoutedExperts.

    `__call__(source, ids, weights)` returns the weighted expert sum for BF16 `source`, int32
    router IDs and FP32 route weights (which already include the routing scale). Routing
    keyword arguments that b12x experts consume are accepted and unused: routing is complete.
    """

    plan = None
    scale_plan = None
    grouped_output = False

    def __init__(self, experts: Exl3Experts, *, workspace: Exl3Workspace, act_limit: float, name: str):
        device = workspace.state_gate.device
        # The pointer tables hold raw addresses: keep the expert storage they point into alive.
        self.experts = experts
        tables = experts.pointer_tables(device)
        self.pointers = [tables[key] for key in (
            "gate_trellis", "gate_suh", "gate_svh", "up_trellis", "up_suh", "up_svh",
            "down_trellis", "down_suh", "down_svh")]
        groups = launch_groups(experts.bits, experts.host)
        self.masks = [g.mask.to(device) for g in groups]
        self.group_bits, self.group_host = [g.bits for g in groups], [g.host for g in groups]
        self.mcg = experts.codebook == "mcg"
        self.workspace, self.act_limit, self.name = workspace, float(act_limit), name

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source, ids, weights, **routing):
        del routing
        return torch.ops.hyperflare_exl3.routed_experts(
            source, ids, weights, self.masks, self.group_bits, self.group_host, self.pointers,
            self.workspace.temps(slice(None)), self.mcg, self.act_limit, self.workspace.multiprocessors)
