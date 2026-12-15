"""Generate text with the C engine.

    python3 scripts/generate.py --prompt "class " --tokens 200 [--bits 8] [--greedy]
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from llm import data, engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="class ")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--bits", type=int, default=None, help="store weights in this many bits (default: 32-bit float)")
ap.add_argument("--greedy", action="store_true")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

config, chars, weights = engine.load_model()
vocab = data.Vocab(chars)
e = engine.Engine(config, weights, bits=args.bits)
if args.greedy:
    ids = vocab.encode(args.prompt)
    out, secs = e.generate(ids, args.tokens)
    print(vocab.decode(np.concatenate([ids, out])))
    print(f"\n[{len(out) / secs.sum():.0f} tokens per second, {e.bytes:,} bytes of weights]", file=sys.stderr)
else:
    t = time.perf_counter()
    print(engine.sample(e, vocab, args.prompt, args.tokens, args.temperature, seed=args.seed))
    print(f"\n[{args.tokens / (time.perf_counter() - t):.0f} tokens per second including Python sampling]", file=sys.stderr)
