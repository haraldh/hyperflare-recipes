"""DeepSeek V4.1 Flash EXL3 at TP2 on two 96 GB SM120 boards.

The checkpoint is the merged snapshot tools/dsv41_exl3_snapshot.py builds: the EXL3 3 bpw pack
cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000@4d8987a3 with the official FP8 Engram
shards of deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e10. Everything except the routed backbone
experts is the deepseek41 recipe; plan-blend30-dh.json keeps 4,608 of the 15,360 backbone
experts in mapped host memory.
"""

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, Speculation

from ..deepseek41 import recipe as deepseek41

HOST_PLAN = Path(__file__).with_name("assets") / "plan-blend30-dh.json"


def prepare(snapshot, plan, *, kernel_cache, **options):
    return deepseek41.prepare(snapshot, plan, kernel_cache=kernel_cache, **options,
                              exl3={"exl3_host_plan": HOST_PLAN,
                                    "exl3_kernel_cache": None if kernel_cache is None else Path(kernel_cache)})


# Per-capacity planning costs are the TP3 declaration's. The TP2 export on two RTX PRO 6000 boards
# (core gb202-tp2-202611261411) maps 83,700 and 83,560 MiB per rank, with 29,327 MiB of mapped host
# experts per rank; serving sizes KV pages from the remaining memory at load.
_COSTS = RankCosts(3_043_840, 113_920, 8 << 30)

RECIPE = replace(
    deepseek41.RECIPE, name="deepseek41_exl3", prepare=prepare,
    expert_scale_compression=None,
    checkpoints=(Checkpoint(alias="deepseek-v4.1-flash-exl3",
        repository="/srv/models/llama-cache/dsv41-1017-exl3-flare", revision="local",
        architecture="DeepseekV41ForCausalLM",
        # Byte totals of the merged snapshot's tensors: all of them, those loaded to the device
        # (non-host experts, non-routed, draft and vision weights) and the blend30 host experts.
        stored_bytes=426_035_747_160, device_bytes=161_919_448_392, draft_bytes=7_932_874_632,
        mapped_host_bytes=61_358_266_368),),
    context=524288, concurrency=4, max_concurrency=16, prefill_chunk=4096,
    speculation=Speculation(draft_tokens=5, token_capacity=24, packed_verification=True,
                            draft_prefix_selection="gpu", graph_budget=16),
    joint_tuning=False, vocabulary_parallel_world_sizes=(), row_shard_prefill_world_sizes=(),
    ranks=MappingProxyType({2: _COSTS}), plain_ranks=MappingProxyType({2: _COSTS}),
)
