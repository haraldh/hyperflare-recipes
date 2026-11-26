# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""YaRN RoPE extends Qwen3.8 Flash to 524,288 positions under the qwen3.8-flash-yarn alias."""

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.attention import RotaryTables
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig

ROPE = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10], "mrope_interleaved": True}


def _config(**rope):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(head_dim=256, max_position_embeddings=262144, rope_parameters={**ROPE, **rope})


def test_yarn_tables_match_transformers_beyond_the_trained_window():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding

    tables = RotaryTables.allocate(_config(), 524288, torch.device("cpu"), yarn_factor=2.0)
    reference = Qwen4ExpTextRotaryEmbedding(_config(rope_type="yarn", factor=2.0,
                                                    original_max_position_embeddings=262144))
    assert reference.attention_scaling == pytest.approx(1.0693147, abs=1e-6)
    positions = torch.tensor([[0, 0, 0], [1, 2, 3], [262143, 262143, 262143],
                              [262144, 100, 7], [400000, 399999, 3], [524287, 524287, 524287]])
    expected = reference(torch.empty(1, len(positions), 256, dtype=torch.bfloat16), positions.T[:, None])
    for got, want in zip(tables.gather(positions), expected):
        torch.testing.assert_close(got, want[0], atol=0, rtol=0)


def test_default_tables_are_unchanged_without_yarn():
    plain = RotaryTables.allocate(_config(), 1024, torch.device("cpu"))
    explicit = RotaryTables.allocate(_config(), 1024, torch.device("cpu"), yarn_factor=None)
    torch.testing.assert_close(plain.cos, explicit.cos, atol=0, rtol=0)


def test_context_beyond_trained_window_requires_yarn():
    with pytest.raises(ValueError, match="context"):
        PreparationConfig(context=524288)
    assert PreparationConfig(context=524288, rope_yarn_factor=2.0).context == 524288
    with pytest.raises(ValueError, match="context"):
        PreparationConfig(context=524288 + 64, rope_yarn_factor=2.0)
    with pytest.raises(ValueError, match="YaRN"):
        PreparationConfig(rope_yarn_factor=1.0)


def test_yarn_alias_declares_the_extended_window(monkeypatch):
    from hyperflare_recipes.recipes import aliases, recipes
    from hyperflare_recipes.recipes.qwen38 import recipe as qwen38
    from hyperflare_recipes.recipes.qwen38_yarn import recipe as yarn

    assert "qwen3.8-flash-yarn" in aliases()
    recipe = next(r for r in recipes() if r.name == "qwen38_yarn")
    assert recipe.context == 524288
    assert recipe.checkpoints[0].repository == qwen38.RECIPE.checkpoints[0].repository
    seen = {}
    monkeypatch.setattr(qwen38, "prepare", lambda snapshot, plan, **options: seen.update(options))
    yarn.prepare("snapshot", "plan", kernel_cache=None)
    assert seen["rope_yarn_factor"] == 2.0
