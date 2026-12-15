"""Run every experiment on the trained model and write results/results.json.

    python3 scripts/run_experiments.py [--only correctness,cache,pytorch,quant,profile,samples]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from llm import data, engine, model  # noqa: E402

CFG, CHARS, W = engine.load_model()
VOCAB, _, VAL = data.load()
assert VOCAB.chars == CHARS, "the standard library on this machine differs from the one the model was trained on"
PROMPT = VOCAB.encode("def main():\n    ")
META = json.loads((ROOT / "results" / "model.json").read_text())


def spread(v):
    v = [float(x) for x in v]
    return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def exp_correctness():
    """C against PyTorch on real text, and cache against recompute."""
    net = model.from_weights(CFG, W)
    e = engine.Engine(CFG, W)
    worst, agree, n = 0.0, 0, 0
    for s in range(0, 8 * CFG["ctx"], CFG["ctx"]):
        tokens = VAL[s:s + CFG["ctx"]]
        with torch.no_grad():
            ref = net(torch.from_numpy(tokens).long()[None])[0].numpy()
        got = e.logits(tokens)
        worst = max(worst, float(np.abs(got - ref).max()))
        agree += int(np.sum(got.argmax(1) == ref.argmax(1)))
        n += len(tokens)
    a, _ = e.generate(PROMPT, 240, cache=True)
    b, _ = e.generate(PROMPT, 240, cache=False)
    return {"positions": n, "max_abs_logit_diff": worst, "same_top_token": agree, "logit_scale": float(np.abs(ref).max()),
            "cache_vs_recompute_tokens": len(a), "cache_vs_recompute_mismatches": int(np.sum(a != b))}


def exp_cache(repeats=5):
    """Time per new token with and without the KV cache."""
    e = engine.Engine(CFG, W)
    n_new = CFG["ctx"] - len(PROMPT)
    runs = {True: [], False: []}
    for _ in range(repeats):
        for cache in (True, False):
            runs[cache].append(e.generate(PROMPT, n_new, cache=cache)[1])
    cached, plain = np.median(runs[True], axis=0), np.median(runs[False], axis=0)
    return {"prompt": len(PROMPT), "new_tokens": n_new, "position": list(range(len(PROMPT), CFG["ctx"])),
            "cached_ms": (1e3 * cached).tolist(), "recompute_ms": (1e3 * plain).tolist(),
            "cached_total_s": spread([r.sum() for r in runs[True]]), "recompute_total_s": spread([r.sum() for r in runs[False]]),
            "cached_tokens_per_s": spread([n_new / r.sum() for r in runs[True]])}


def exp_pytorch(repeats=3):
    """PyTorch on one thread: generation by re-running the model on the whole
    sequence for each token (it has no cache), and one pass over a full
    context."""
    torch.set_num_threads(1)
    net = model.from_weights(CFG, W)
    e = engine.Engine(CFG, W)
    n_new = CFG["ctx"] - len(PROMPT)
    gen, tokens = [], None
    with torch.no_grad():
        for _ in range(repeats):
            seq = torch.from_numpy(PROMPT).long()[None]
            t = time.perf_counter()
            for _ in range(n_new):
                seq = torch.cat([seq, net(seq)[:, -1].argmax(-1, keepdim=True)], dim=1)
            gen.append(time.perf_counter() - t)
            tokens = seq[0, len(PROMPT):].numpy()
        full = torch.from_numpy(VAL[:CFG["ctx"]]).long()[None]
        once = []
        for _ in range(20):
            t = time.perf_counter()
            net(full)
            once.append(time.perf_counter() - t)
    ours, _ = e.generate(PROMPT, n_new)
    prefill = []
    for _ in range(10):
        t = time.perf_counter()
        e.logits(VAL[:CFG["ctx"]])
        prefill.append(time.perf_counter() - t)
    c_gen = [e.generate(PROMPT, n_new)[1].sum() for _ in range(5)]
    return {"new_tokens": n_new, "pytorch_generate_s": spread(gen), "engine_generate_s": spread(c_gen),
            "same_tokens_as_engine": int(np.sum(tokens == ours)),
            "pytorch_full_context_ms": spread(1e3 * np.array(once)), "engine_full_context_ms": spread(1e3 * np.array(prefill))}


def exp_quant(chars=30000):
    """Loss, size and speed as the weights get fewer bits."""
    tokens = VAL[:chars]
    n_new = CFG["ctx"] - len(PROMPT)
    rows = []
    for bits, per_output in [(None, True), (8, True), (7, True), (6, True), (5, True), (4, True), (3, True), (8, False), (6, False), (4, False)]:
        e = engine.Engine(CFG, W, bits=bits, per_output=per_output)
        nll = e.nll(tokens)
        speed = [n_new / e.generate(PROMPT, n_new)[1].sum() for _ in range(5)] if bits in (None, 8) and per_output else None
        rows.append({"bits": bits or 32, "per_output": per_output, "nll": nll, "perplexity": float(np.exp(nll)), "bytes": e.bytes,
                     "tokens_per_s": spread(speed) if speed else None})
    return {"chars": chars, "rows": rows}


def exp_profile():
    e = engine.Engine(CFG, W)
    q = engine.Engine(CFG, W, bits=8)
    n_new = CFG["ctx"] - len(PROMPT)
    return {"float": e.profile(PROMPT, n_new), "int8": q.profile(PROMPT, n_new), "new_tokens": n_new}


def exp_samples():
    out = {"training": META["log"], "parameters": META["parameters"], "train_chars": META["train_chars"], "val_chars": META["val_chars"],
           "vocab": len(CHARS), "config": CFG}
    e, q = engine.Engine(CFG, W), engine.Engine(CFG, W, bits=8)
    start = VOCAB.encode("    def __init__(self, ")
    out["greedy"] = VOCAB.decode(np.concatenate([start, e.generate(start, 200)[0]]))
    out["greedy_int8_same_tokens"] = int(np.sum(e.generate(start, 200)[0] == q.generate(start, 200)[0]))
    out["sampled"] = [engine.sample(e, VOCAB, p, 180, seed=s) for s, p in enumerate(("class ", "import ", "    def __init__(self"))]
    return out


EXPERIMENTS = {"correctness": exp_correctness, "cache": exp_cache, "pytorch": exp_pytorch, "quant": exp_quant,
               "profile": exp_profile, "samples": exp_samples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    results = json.loads(out.read_text()) if out.exists() and args.only else {}
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only.split(","):
            continue
        t = time.time()
        results[name] = fn()
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
