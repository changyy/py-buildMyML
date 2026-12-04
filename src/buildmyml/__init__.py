"""buildMyML: transparent, step-by-step machine learning on your own table — every step reports what it did and why."""
from ._version import __version__

__all__ = ["__version__", "cap_mps_memory", "load"]


def load(run_dir):
    """A model saved by `buildmyml run`: `buildmyml.load("runs/titanic").predict([{"sex": "female", "age": 8}])`."""
    from .model import Model
    return Model(run_dir)


def cap_mps_memory():
    """Before torch touches MPS: stop allocating at the recommended working set (unified memory shared with the
    OS) instead of PyTorch's default 1.7x, so a too-big job raises out-of-memory rather than hanging the Mac.
    The low watermark must stay below the high one (defaults 1.4 / 1.7)."""
    import os
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
