from .som import Lattice
from .inference import predict, best_match_nodes
from .model import SOMModel, Scaler

__version__ = "1.12.0"
__author__ = "Trung Ha"

_LAZY_NPY_PARTS = ("ShardedNpyArray", "open_npy", "stitch_npy")
_LAZY_NAMES = _LAZY_NPY_PARTS + ("npy_parts",)
__all__ = [
    "Lattice",
    "predict",
    "best_match_nodes",
    "SOMModel",
    "Scaler",
    "ShardedNpyArray",
    "open_npy",
    "stitch_npy",
    "som",
    "inference",
    "model",
    "npy_parts",
]


def __getattr__(name):
    # PEP 562: load aweSOM.npy_parts on first use, so that running
    # ``python -m aweSOM.npy_parts`` does not import it twice.
    if name in _LAZY_NAMES:
        from importlib import import_module

        npy_parts = import_module(".npy_parts", __name__)
        value = npy_parts if name == "npy_parts" else getattr(npy_parts, name)
        globals()[name] = value
        return value
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))


def __dir__():
    return sorted(set(globals()) | set(_LAZY_NAMES))
