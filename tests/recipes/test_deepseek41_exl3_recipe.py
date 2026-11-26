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
    assert exl3.exl3 == {"bits": 3, "codebook": "mul1"}
    assert exl3.quantization["weight_block_size"] == [32, 32]
    assert exl3.quantization["expert_dtype"] == "fp4"


def test_config_rejects_other_exl3_non_routed_quantization():
    from hyperflare_recipes.recipes.deepseek41.config import ModelConfig

    pack = copy.deepcopy(_official())
    pack["quantization_config"] = copy.deepcopy(PACK_CONFIG)
    pack["quantization_config"]["non_routed_quantization"]["scale_fmt"] = "fp32"
    with pytest.raises(ValueError, match="block-32 FP8"):
        ModelConfig.from_dict(pack)
