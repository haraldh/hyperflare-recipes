"""Captured EXL3 routed experts executed by xmoe, with host-resident experts on an auxiliary stream.

`exl3_moe` covers at most `TEMP_ROWS` rows per expert in one launch. A token selects an expert
at most once, so a launch over at most `TEMP_ROWS` tokens cannot overflow; larger calls run as
consecutive launches over fixed row slices. The slice boundaries depend only on the captured
shape, so no host synchronization decides the dispatch.

When a layer has host-resident experts, each slice issues two launches that accumulate into the
same FP32 output with atomics. Device experts run on the current stream; host experts run on an
auxiliary stream with their own lock buffer, temporary groups and SM budget, so their PCIe reads
overlap the device experts. Both grids must be co-resident because their group barriers spin;
the budgets partition the SMs between them. Expert counts are negated for the experts a launch
skips, which keeps the row offsets of the shared sorted route list.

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
    """exl3_moe temporaries shared by every layer; captured layers execute serially."""

    state_gate: torch.Tensor
    state_up: torch.Tensor
    intermediate_gate: torch.Tensor
    intermediate_up: torch.Tensor
    multiprocessors: int

    @classmethod
    def allocate(cls, xmoe, device: torch.device, *, hidden: int, intermediate: int, allocate=torch.empty):
        global _XMOE
        _XMOE = xmoe
        index = device.index if device.index is not None else torch.cuda.current_device()
        groups = int(xmoe.exl3_moe_max_concurrency(index))
        state = [allocate((groups, TEMP_ROWS, hidden), dtype=torch.float16, device=device) for _ in range(2)]
        inner = [allocate((groups, TEMP_ROWS, intermediate), dtype=torch.float16, device=device) for _ in range(2)]
        workspace = cls(*state, *inner, torch.cuda.get_device_properties(index).multi_processor_count)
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


@torch.library.custom_op("hyperflare_exl3::routed_experts", mutates_args=())
def routed_experts(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, host_mask: torch.Tensor,
                   pointers: list[torch.Tensor], temps: list[torch.Tensor], bits: int, mul1: bool,
                   act_limit: float, multiprocessors: int, split: bool) -> torch.Tensor:
    rows, hidden = source.shape
    accumulator = torch.zeros(rows, hidden, dtype=torch.float32, device=source.device)
    half = source.to(torch.float16)
    for start in range(0, rows, TEMP_ROWS):
        stop = min(start + TEMP_ROWS, rows)
        _launch(half[start:stop], accumulator[start:stop], ids[start:stop], weights[start:stop], host_mask,
                pointers, temps, bits, mul1, act_limit, multiprocessors, split)
    return accumulator.to(source.dtype)


@routed_experts.register_fake
def _(source, ids, weights, host_mask, pointers, temps, bits, mul1, act_limit, multiprocessors, split):
    return torch.empty_like(source)


def _launch(half, accumulator, ids, weights, host_mask, pointers, temps, bits, mul1, act_limit, multiprocessors,
            split):
    xmoe = _XMOE
    rows, top_k = ids.shape
    experts = host_mask.shape[0] - 1
    local = ids.reshape(-1).to(torch.int64)
    local = torch.where((local < 0) | (local >= experts), experts, local)
    counts = torch.zeros(experts + 1, dtype=torch.int64, device=half.device)
    counts.scatter_add_(0, local, torch.ones_like(local))
    order = local.argsort(stable=True)
    tokens = torch.arange(rows, device=half.device, dtype=torch.int64).repeat_interleave(top_k)[order]
    route_weights = weights.reshape(-1).to(torch.float16)[order]
    flags = (False, mul1) * 3

    def run(count, groups):
        xmoe.exl3_moe(half, accumulator, count, tokens, route_weights, *(t[groups] for t in temps),
                      ACTIVATION_SILU, bits, bits, bits, *pointers, *flags, act_limit, -1)

    if not split:
        run(counts, slice(None))
        return
    all_groups = temps[0].shape[0]
    host_sms = HOST_SMS_DECODE if rows <= DECODE_ROWS else HOST_SMS_PREFILL
    host_groups = host_sms // SMS_PER_EXPERT_GROUP
    device_groups = all_groups - host_groups
    host_count = torch.where(host_mask, counts, -counts)
    device_count = torch.where(host_mask, -counts, counts)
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
            run(host_count, slice(device_groups, None))
        finally:
            xmoe.xmoe_set_group_width(0)
            xmoe.xmoe_set_force_group(0)
            xmoe.xmoe_set_sm_budget(0)
            xmoe.xmoe_set_lock_slot(0)
    xmoe.xmoe_set_sm_budget(multiprocessors - host_sms)
    try:
        run(device_count, slice(None, device_groups))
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
        projections = experts.gate + experts.up + experts.down
        if any(p.mcg for p in projections) or not all(p.mul1 for p in projections):
            raise ValueError(f"{name}: xmoe is built for the MUL1 codebook only")
        tables = experts.pointer_tables(device)
        self.pointers = [tables[key] for key in (
            "gate_trellis", "gate_suh", "gate_svh", "up_trellis", "up_suh", "up_svh",
            "down_trellis", "down_suh", "down_svh")]
        mask = torch.zeros(len(experts.gate) + 1, dtype=torch.bool)
        mask[sorted(experts.host)] = True
        self.host_mask, self.split = mask.to(device), bool(experts.host)
        self.workspace, self.bits, self.act_limit, self.name = workspace, experts.bits, float(act_limit), name

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source, ids, weights, **routing):
        del routing
        return torch.ops.hyperflare_exl3.routed_experts(
            source, ids, weights, self.host_mask, self.pointers, self.workspace.temps(slice(None)), self.bits,
            True, self.act_limit, self.workspace.multiprocessors, self.split)
