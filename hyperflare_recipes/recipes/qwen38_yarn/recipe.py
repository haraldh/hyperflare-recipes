"""Qwen3.8 Flash with YaRN RoPE scaling to 524,288 positions.

The checkpoint and everything prepared from it are the qwen38 recipe's. RoPE tables use YaRN with
factor 2 over the checkpoint's 262,144-position window and the Transformers defaults
(beta_fast 32, beta_slow 1, attention scale 1 + 0.1 ln 2): the rope_parameters override that the
Pennyroyal SGLang launch configuration serves the same model with.
"""

from dataclasses import replace

from ..qwen38 import recipe as qwen38

YARN_FACTOR = 2.0


def prepare(snapshot, plan, **options):
    return qwen38.prepare(snapshot, plan, **options, rope_yarn_factor=YARN_FACTOR)


RECIPE = replace(
    qwen38.RECIPE, name="qwen38_yarn", prepare=prepare, context=524288,
    checkpoints=(replace(qwen38.RECIPE.checkpoints[0], alias="qwen3.8-flash-yarn"),),
)
