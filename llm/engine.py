"""Python side of the C engine: weight packing, quantization, calls."""
import ctypes
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
_dir = ROOT / "kernel"
_path = next((p for p in (_dir / "libengine.so", _dir / "libengine.dylib") if p.exists()), None)
if _path is None:
    raise ImportError("kernel library not built: run `make kernel`")
_lib = ctypes.CDLL(str(_path))
_p, _i = ctypes.c_void_p, ctypes.c_int
_lib.engine_new.restype = _p
_lib.engine_new.argtypes = [_p, _i, _i, _i, _i, _i]
_lib.engine_quantize.argtypes = [_p, _p, _p]
_lib.engine_free.argtypes = [_p]
_lib.engine_reset.argtypes = [_p]
_lib.engine_step.argtypes = [_p, _i, _p]
_lib.engine_step.restype = _i
_lib.engine_generate.argtypes = [_p, _p, _i, _i, _i, _p, _p]
_lib.engine_nll.argtypes = [_p, _p, _i, _p]
_lib.engine_nll.restype = ctypes.c_double
_lib.engine_profile.argtypes = [_p, _i, _p]

LINEARS = ("qkv", "proj", "fc", "out")


def _ptr(a):
    return a.ctypes.data_as(_p)


def load_model(path=None):
    """Return (config, chars, weights) saved by scripts/train.py."""
    path = pathlib.Path(path or ROOT / "results" / "model.npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    return meta["config"], meta["chars"], dict(np.load(path))


def pack(config, w):
    """Flatten the weights in the order kernel/engine.c reads them."""
    parts = [w["tok"], w["pos"]]
    for i in range(config["layers"]):
        parts += [w[f"{i}.ln1_g"], w[f"{i}.ln1_b"], w[f"{i}.qkv_w"], w[f"{i}.qkv_b"], w[f"{i}.proj_w"], w[f"{i}.proj_b"],
                  w[f"{i}.ln2_g"], w[f"{i}.ln2_b"], w[f"{i}.fc_w"], w[f"{i}.fc_b"], w[f"{i}.out_w"], w[f"{i}.out_b"]]
    parts += [w["ln_g"], w["ln_b"], np.ascontiguousarray(w["tok"].T), np.zeros(config["vocab"], np.float32)]
    return np.concatenate([np.asarray(p, np.float32).ravel() for p in parts])


def quantize_matrix(w, bits=8, per_output=True):
    """Symmetric integers for a [in, out] matrix. Returns (int8, scale[out])."""
    lim = 2 ** (bits - 1) - 1
    top = np.abs(w).max(axis=0) if per_output else np.full(w.shape[1], np.abs(w).max())
    scale = np.maximum(top, 1e-12) / lim
    return np.clip(np.round(w / scale), -lim, lim).astype(np.int8), scale.astype(np.float32)


def linear_matrices(config, w):
    """Every matrix the engine multiplies by, in engine order."""
    out = [w[f"{i}.{name}_w"] for i in range(config["layers"]) for name in LINEARS]
    return out + [np.ascontiguousarray(w["tok"].T)]
