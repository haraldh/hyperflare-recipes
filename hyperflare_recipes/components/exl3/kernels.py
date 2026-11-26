"""Location and import of the xmoe extension that executes EXL3 routed experts."""

import importlib.util
import sys
from pathlib import Path


def xmoe_path(kernel_cache: Path) -> Path:
    return Path(kernel_cache) / "xmoe" / "xmoe.so"


def load_xmoe(kernel_cache: Path):
    """Import xmoe from the kernel cache; tools/build_xmoe.py builds it for this environment's PyTorch."""
    path = xmoe_path(kernel_cache)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build it with tools/build_xmoe.py --kernel-cache {kernel_cache}")
    if "xmoe" in sys.modules:
        return sys.modules["xmoe"]
    import torch  # noqa: F401  The extension links against libtorch.

    spec = importlib.util.spec_from_file_location("xmoe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["xmoe"] = module
    return module
