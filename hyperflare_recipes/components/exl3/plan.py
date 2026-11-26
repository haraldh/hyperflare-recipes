"""Host-expert plans: which routed experts of each layer stay in mapped host memory."""

import json
from pathlib import Path


def load_host_plan(path: Path, *, layers: int, experts: int) -> tuple[frozenset[int], ...]:
    """Read the host expert IDs of backbone layers 0..layers-1 from a plan file.

    Plan files key each layer as `language_model.model.layers.{i}.ffn.experts`; entries for
    draft layers at index `layers` and above are not backbone layers and are ignored.
    """
    plan = json.loads(Path(path).read_text())
    result = []
    for layer in range(layers):
        ids = frozenset(plan.get(f"language_model.model.layers.{layer}.ffn.experts", ()))
        invalid = sorted(i for i in ids if not 0 <= i < experts)
        if invalid:
            raise ValueError(f"{path}: layer {layer} names experts {invalid} outside [0, {experts})")
        result.append(ids)
    return tuple(result)
