"""DeepSeek V4.1 Flash with EXL3 MCG routed experts at TP2 on two 96 GB SM120 boards.

`deepseek-v4.1-flash-exl3-mcg` is ChiTako/DeepSeek-V4.1-Flash-1017-EXL3-2.0bpw-ja-calibrated@136f7b0d:
MCG K2 backbone experts with 32 experts per layer at K3, scale-calibrated against the official
experts. `deepseek-v4.1-flash-1214-exl3-mcg` encodes every backbone expert of
deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4 at MCG K2 with the same identity-Hessian trellis
search and scale refit. Both keep the official tensors everywhere else, including the FP8 Engram
shards 47 and 48. Every routed expert fits in device memory, so the recipe places none in host
memory; everything else is the deepseek41_exl3 recipe.
"""

from dataclasses import replace
from pathlib import Path

from ignition.declaration import Checkpoint

from ..deepseek41 import recipe as deepseek41
from ..deepseek41_exl3 import recipe as exl3


def prepare(snapshot, plan, *, kernel_cache, **options):
    return deepseek41.prepare(snapshot, plan, kernel_cache=kernel_cache, **options,
                              exl3={"exl3_host_plan": None,
                                    "exl3_kernel_cache": None if kernel_cache is None else Path(kernel_cache)})


RECIPE = replace(
    exl3.RECIPE, name="deepseek41_exl3_mcg", prepare=prepare,
    checkpoints=(Checkpoint(alias="deepseek-v4.1-flash-exl3-mcg",
        repository="/srv/models/llama-cache/dsv41-1017-exl3-chitako-2.08", revision="local",
        architecture="DeepseekV41ForCausalLM",
        # Byte totals of the snapshot's tensors: all of them, those loaded to the device (every
        # routed expert, non-routed, draft and vision weights) and the draft weights.
        stored_bytes=363_750_332_760, device_bytes=160_992_300_360, draft_bytes=7_932_874_632,
        mapped_host_bytes=0),
        Checkpoint(alias="deepseek-v4.1-flash-1214-exl3-mcg",
            repository="/srv/models/llama-cache/dsv41-1214-exl3-mcg", revision="local",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=358_088_022_360, device_bytes=155_014_946_120, draft_bytes=7_932_874_632,
            mapped_host_bytes=0),),
)
