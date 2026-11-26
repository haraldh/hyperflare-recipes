"""The merged DeepSeek V4.1 EXL3 snapshot takes Engram tensors from the official shards without copying data."""

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

TOOL = Path(__file__).resolve().parents[2] / "tools" / "dsv41_exl3_snapshot.py"


def _tool():
    spec = importlib.util.spec_from_file_location("dsv41_exl3_snapshot", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shards(directory: Path, shards: dict[str, dict[str, torch.Tensor]]):
    directory.mkdir()
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, directory / name)
        weight_map.update(dict.fromkeys(tensors, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (directory / "config.json").write_text(json.dumps({"source": directory.name}))


@pytest.fixture
def inputs(tmp_path):
    pack, engram = tmp_path / "pack", tmp_path / "engram"
    _shards(pack, {"a": {"layers.0.ffn.experts.0.w1.trellis": torch.zeros(4, dtype=torch.int16)},
                   "b": {"layers.0.engram.q_weight": torch.ones(2), "norm.weight": torch.ones(3)}})
    (pack / "encoding").mkdir()
    (pack / "encoding" / "encoding.py").write_text("ENCODING = 1\n")
    _shards(engram, {"b": {"layers.0.engram.q_weight": torch.full((2,), 2.0),
                           "layers.0.engram.embed.weight": torch.zeros(8, dtype=torch.uint8)}})
    return pack, engram, tmp_path / "out"


def test_snapshot_takes_engram_shards_from_official(inputs):
    pack, engram, output = inputs
    _tool().build_snapshot(pack, engram, output)
    index = json.loads((output / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    # trellis int16[4] + official q_weight f32[2] + embed u8[8] + norm f32[3]
    assert index["metadata"]["total_size"] == 8 + 8 + 8 + 12
    assert weight_map["layers.0.engram.embed.weight"] == "engram-b"
    assert weight_map["layers.0.engram.q_weight"] == "engram-b"
    assert weight_map["norm.weight"] == "b"
    assert weight_map["layers.0.ffn.experts.0.w1.trellis"] == "a"
    assert os.stat(output / "engram-b").st_ino == os.stat(engram / "b").st_ino
    assert os.stat(output / "a").st_ino == os.stat(pack / "a").st_ino
    assert os.stat(output / "encoding" / "encoding.py").st_ino == os.stat(pack / "encoding" / "encoding.py").st_ino
    assert json.loads((output / "config.json").read_text())["source"] == "pack"


def test_snapshot_rejects_pack_engram_tensor_missing_from_official(inputs):
    pack, engram, output = inputs
    save_file({"layers.0.engram.extra": torch.ones(1)}, pack / "c")
    index = json.loads((pack / "model.safetensors.index.json").read_text())
    index["weight_map"]["layers.0.engram.extra"] = "c"
    (pack / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="layers.0.engram.extra"):
        _tool().build_snapshot(pack, engram, output)
