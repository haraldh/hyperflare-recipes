#!/usr/bin/env python3
"""Assemble the DeepSeek V4.1 Flash EXL3 snapshot that deepseek-v4.1-flash-exl3 prepares.

The EXL3 pack holds every tensor except the Engram tables, which the official
checkpoint stores in FP8 in its shards 47 and 48. The output directory
hardlinks the pack's files under their own names and the official shards as
`engram-<name>`, so both shards 47 survive without copying data. The index maps
every tensor whose name contains `engram` to the official files and every other
tensor to its pack file.

    tools/dsv41_exl3_snapshot.py PACK ENGRAM OUTPUT
"""

import json
import os
import struct
import sys
from pathlib import Path

INDEX = "model.safetensors.index.json"


def _header_sizes(path: Path) -> dict[str, int]:
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    return {name: entry["data_offsets"][1] - entry["data_offsets"][0]
            for name, entry in header.items() if name != "__metadata__"}


def _link_tree(source: Path, output: Path):
    for path in sorted(source.rglob("*")):
        if path.is_dir() or path.relative_to(source) == Path(INDEX):
            continue
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, target)


def build_snapshot(pack: Path, engram: Path, output: Path) -> Path:
    pack, engram, output = Path(pack), Path(engram), Path(output)
    pack_map = json.loads((pack / INDEX).read_text())["weight_map"]
    engram_map = {name: file for name, file in json.loads((engram / INDEX).read_text())["weight_map"].items()
                  if "engram" in name}
    missing = sorted(name for name in pack_map if "engram" in name and name not in engram_map)
    if missing:
        raise ValueError(f"pack Engram tensors absent from the official shards: {', '.join(missing)}")
    output.mkdir(parents=True)
    _link_tree(pack, output)
    weight_map = {name: file for name, file in pack_map.items() if "engram" not in name}
    for file in sorted(set(engram_map.values())):
        os.link(engram / file, output / f"engram-{file}")
    weight_map.update((name, f"engram-{file}") for name, file in engram_map.items())
    contents, total = {}, 0
    for name, file in weight_map.items():
        if file not in contents:
            contents[file] = _header_sizes(output / file)
        if name not in contents[file]:
            raise ValueError(f"{name} is indexed to {file}, whose header does not contain it")
        total += contents[file][name]
    (output / INDEX).write_text(json.dumps({"metadata": {"total_size": total},
                                            "weight_map": dict(sorted(weight_map.items()))}, indent=1))
    return output


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    print(build_snapshot(*map(Path, sys.argv[1:])))
