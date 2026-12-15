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


class Engine:
    """The model in C. bits=None keeps 32-bit float weights; an integer
    stores every linear layer's weights as that many bits in an int8."""

    def __init__(self, config, weights, bits=None, per_output=True):
        self.config, self.bits = config, bits
        self._params = pack(config, weights)
        c = config
        self._h = _lib.engine_new(_ptr(self._params), c["vocab"], c["ctx"], c["dim"], c["heads"], c["layers"])
        mats = linear_matrices(config, weights)
        self.float_bytes = int(self._params.nbytes - 4 * (c["dim"] * c["vocab"] + c["vocab"]))  # tied head counted once
        self.bytes = self.float_bytes
        if bits is not None:
            qs, ss = zip(*(quantize_matrix(m, bits, per_output) for m in mats))
            self._q = np.concatenate([q.ravel() for q in qs])
            self._s = np.concatenate(ss)
            _lib.engine_quantize(self._h, _ptr(self._q), _ptr(self._s))
            block = sum(m.size for m in mats[:-1])
            self.bytes = int(self.float_bytes - 4 * block + block + self._s.nbytes + mats[-1].size)
        self._logits = np.empty(c["vocab"], np.float32)

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.engine_free(self._h)
            self._h = None

    def reset(self):
        _lib.engine_reset(self._h)

    def step(self, token):
        """Feed one token; return the logits for the next one."""
        if _lib.engine_step(self._h, int(token), _ptr(self._logits)) != 0:
            raise ValueError("context is full")
        return self._logits.copy()

    def logits(self, tokens):
        """Logits at every position of a sequence: [len, vocab]."""
        self.reset()
        return np.stack([self.step(t) for t in tokens])

    def generate(self, prompt, n_new, cache=True):
        """Greedy continuation. Returns (new tokens, seconds per token)."""
        prompt = np.ascontiguousarray(prompt, np.int32)
        n_new = min(n_new, self.config["ctx"] - len(prompt))
        out, secs = np.empty(n_new, np.int32), np.empty(n_new, np.float64)
        _lib.engine_generate(self._h, _ptr(prompt), len(prompt), n_new, int(cache), _ptr(out), _ptr(secs))
        return out, secs

    def nll(self, tokens):
        """Mean negative log-likelihood per character, in nats."""
        tokens = np.ascontiguousarray(tokens, np.int32)
        count = ctypes.c_int(0)
        total = _lib.engine_nll(self._h, _ptr(tokens), len(tokens), ctypes.byref(count))
        return total / count.value

    def profile(self, prompt, n_new):
        """Seconds spent in attention, MLP and output layer while generating."""
        out = np.zeros(3, np.float64)
        _lib.engine_profile(self._h, 1, None)
        self.generate(prompt, n_new)
        _lib.engine_profile(self._h, 0, _ptr(out))
        return {"attention": out[0], "mlp": out[1], "head": out[2]}


def sample(engine, vocab, prompt, n_new, temperature=0.8, top_k=20, seed=0):
    """Temperature and top-k sampling, driven from Python."""
    rng = np.random.default_rng(seed)
    engine.reset()
    ids = list(vocab.encode(prompt))
    for t in ids[:-1]:
        engine.step(t)
    for _ in range(n_new):
        logits = engine.step(ids[-1]).astype(np.float64) / temperature
        keep = np.argsort(logits)[-top_k:]
        p = np.exp(logits[keep] - logits[keep].max())
        ids.append(int(keep[rng.choice(len(keep), p=p / p.sum())]))
    return vocab.decode(ids)
