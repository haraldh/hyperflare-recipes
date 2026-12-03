"""The DeepSeek V4.1 EXL3 recipe is a separate TP2 alias selected by checkpoint metadata."""

import copy
import json
from pathlib import Path

import pytest

PACK_CONFIG = {
    "quant_method": "exl3", "bits": 3, "codebook": "mul1", "mtp_experts": "source", "mtp_experts_start_layer": 40,
    "weight_block_size": [32, 32],
    "non_routed_quantization": {"quant_method": "deepseek_v4_fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                "scale_fmt": "ue8m0", "weight_block_size": [32, 32], "expert_dtype": "fp4"},
    "layer_bits": {str(i): 3 for i in range(40)},
}


def _official():
    path = Path("/srv/models/llama-cache/deepseek-v4.1-flash-1017-engram-fp8/config.json")
    if not path.is_file():
        pytest.skip("requires the official DeepSeek V4.1 config.json")
    return json.loads(path.read_text())


def test_alias_resolves_to_exl3_recipe():
    from hyperflare_recipes.recipes import aliases, recipes

    assert "deepseek-v4.1-flash-exl3" in aliases()
    recipe = next(r for r in recipes() if r.name == "deepseek41_exl3")
    assert recipe.checkpoints[0].repository == "/srv/models/llama-cache/dsv41-1017-exl3-flare"
    assert recipe.checkpoints[0].mapped_host_bytes > 0
    assert recipe.joint_tuning is False


def test_exl3_recipe_declares_only_tp2():
    from hyperflare_recipes.recipes.deepseek41_exl3.recipe import RECIPE

    assert set(RECIPE.ranks) == {2} and set(RECIPE.plain_ranks) == {2}
    assert (RECIPE.concurrency, RECIPE.speculation.draft_tokens, RECIPE.prefill_chunk, RECIPE.context) == (
        4, 5, 4096, 524288)


def test_official_recipe_unchanged():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE

    assert set(RECIPE.ranks) == {3, 4, 6}
    fields = PreparationConfig.__dataclass_fields__
    assert fields["exl3_host_plan"].default is None and fields["exl3_kernel_cache"].default is None


def test_config_reads_exl3_metadata():
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    official = _official()
    pack = copy.deepcopy(official)
    pack["quantization_config"] = PACK_CONFIG
    exl3, base = ModelConfig.from_dict(pack), ModelConfig.from_dict(official)
    assert base.exl3 is None
    assert exl3.exl3 == {"bits": (3,), "codebook": "mul1"}
    assert exl3.quantization["weight_block_size"] == [32, 32]
    assert exl3.quantization["expert_dtype"] == "fp4"


def test_config_rejects_other_exl3_non_routed_quantization():
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    pack = copy.deepcopy(_official())
    pack["quantization_config"] = copy.deepcopy(PACK_CONFIG)
    pack["quantization_config"]["non_routed_quantization"]["scale_fmt"] = "fp32"
    with pytest.raises(ValueError, match="block-32 FP8"):
        ModelConfig.from_dict(pack)


# ChiTako/DeepSeek-V4.1-Flash-1017-EXL3-2.0bpw-ja-calibrated@136f7b0d: MCG K2 backbone experts with
# 32 experts per layer re-encoded at K3, listed as "layer.expert" in expert_bits.
MCG_PACK_CONFIG = {
    "quant_method": "exl3", "bits": 2, "codebook": "mcg", "mtp_experts": "source", "mtp_experts_start_layer": 40,
    "weight_block_size": [32, 32], "non_routed_quantization": PACK_CONFIG["non_routed_quantization"],
    "expert_bits": {f"{layer}.{expert}": 3 for layer in range(40) for expert in range(32)},
}


def test_config_reads_mixed_mcg_metadata():
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    pack = copy.deepcopy(_official())
    pack["quantization_config"] = MCG_PACK_CONFIG
    assert ModelConfig.from_dict(pack).exl3 == {"bits": (2, 3), "codebook": "mcg"}


@pytest.mark.parametrize("change, message", [
    ({"codebook": "3inst"}, "codebook"),
    ({"bits": 4}, "bit widths"),
    ({"expert_bits": {"0.1": 5}}, "bit widths"),
    ({"expert_bits": {"40.1": 3}}, "expert_bits"),
    ({"expert_bits": {"0.384": 3}}, "expert_bits"),
])
def test_config_rejects_unbuilt_exl3_variants(change, message):
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    pack = copy.deepcopy(_official())
    pack["quantization_config"] = copy.deepcopy(MCG_PACK_CONFIG) | change
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_dict(pack)


def test_config_rejects_mul1_below_three_bits():
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    pack = copy.deepcopy(_official())
    pack["quantization_config"] = copy.deepcopy(PACK_CONFIG) | {"bits": 2, "layer_bits": {str(i): 2 for i in range(40)}}
    with pytest.raises(ValueError, match="bit widths"):
        ModelConfig.from_dict(pack)


def test_mcg_alias_keeps_every_expert_on_the_device(monkeypatch):
    from hyperflare_recipes.recipes import aliases, recipes
    from hyperflare_recipes.recipes.deepseek41 import recipe as deepseek41
    from hyperflare_recipes.recipes.deepseek41_exl3 import recipe as exl3
    from hyperflare_recipes.recipes.deepseek41_exl3_mcg import recipe as mcg

    assert "deepseek-v4.1-flash-exl3-mcg" in aliases()
    recipe = next(r for r in recipes() if r.name == "deepseek41_exl3_mcg")
    checkpoint = recipe.checkpoints[0]
    assert checkpoint.repository == "/srv/models/llama-cache/dsv41-1017-exl3-chitako-2.08"
    assert checkpoint.mapped_host_bytes == 0 and 0 < checkpoint.device_bytes < checkpoint.stored_bytes
    assert set(recipe.ranks) == {2} and recipe.context == exl3.RECIPE.context
    seen = {}
    monkeypatch.setattr(deepseek41, "prepare", lambda snapshot, plan, **options: seen.update(options))
    mcg.prepare("snapshot", "plan", kernel_cache="/kernels")
    assert seen["exl3"] == {"exl3_host_plan": None, "exl3_kernel_cache": Path("/kernels")}
