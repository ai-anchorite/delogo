"""Compatibility shim for launching ProPainter's inference_propainter.py.

Works around upstream ProPainter issues on modern PyTorch / ROCm builds without
modifying any files inside the cloned `app/` repository:
1. `ProPainter/model/misc.py` parses `torch.__version__` with a regex that rejects
   local build tags containing dots (e.g. `2.15.0+rocm10.2.0`), crashing with
   `IndexError: list index out of range`. We import `model.misc` with the base
   semver temporarily exposed and immediately restore `torch.__version__`.
2. PyTorch 2.6+ changed `torch.load(..., weights_only=True)` by default; we add
   a clean fallback to `weights_only=False` if a legacy checkpoint raises
   `UnpicklingError`.
"""
from __future__ import annotations

import os
import re
import runpy
import sys

import torch

_PROPAINTER_VER_RE = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)([^0-9][a-zA-Z0-9]*)?(\+git.*)?$")


def _patch_torch_load() -> None:
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        try:
            return orig_load(*args, **kwargs)
        except Exception as exc:
            if "weights_only" not in kwargs and "WeightsUnpickler" in type(exc).__name__ or "weights_only" in str(exc):
                kwargs["weights_only"] = False
                return orig_load(*args, **kwargs)
            raise

    torch.load = _compat_load


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: propainter_shim.py <path/to/inference_propainter.py> [args...]")

    script_path = os.path.abspath(sys.argv[1])
    propainter_dir = os.path.dirname(script_path)

    if propainter_dir not in sys.path:
        sys.path.insert(0, propainter_dir)

    _patch_torch_load()

    # Pre-import model.misc safely if torch.__version__ doesn't match ProPainter's regex
    orig_ver = torch.__version__
    if not _PROPAINTER_VER_RE.match(orig_ver):
        base_ver = orig_ver.split("+", 1)[0]
        torch.__version__ = base_ver
        try:
            import model.misc  # noqa: F401
        finally:
            torch.__version__ = orig_ver

    sys.argv = [script_path] + sys.argv[2:]
    runpy.run_path(script_path, run_name="__main__")


if __name__ == "__main__":
    main()
