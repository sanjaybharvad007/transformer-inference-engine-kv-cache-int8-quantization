# Experiment log

## 1. Engine and tests first

The engine was written against a small random PyTorch model. Logits matched at every position on the first run (largest difference under 1e-4), cached and recomputed generation agreed, and the engine's loss matched PyTorch's cross-entropy.

## 2. Training, first attempt

Measured 1.34 seconds per step at batch 24 and planned 1,200 steps at batch 16. The run finished in 258 seconds (0.21 s per step; the first measurement included start-up costs) with held-out loss 2.36. Too weak to be interesting.

## 3. Training, second attempt

6,000 steps, 1,273 seconds. Held-out loss by step: 2.52 (500), 1.71 (2,000), 1.37 (3,500), 1.23 (5,000), 1.31 (5,500), 1.35 (6,000). The last values are single random batches of 40 windows and are noisy.

## 4. Experiments

- Correctness on real text: largest logit difference 3.8e-5 over 2,048 positions.
- Cache: 0.038 s against 5.82 s for 240 tokens.
- PyTorch recompute: 1.135 s. Faster than the engine's recompute, slower than the engine's cache.
- Full context once: PyTorch 7.4 ms, engine 45 ms.
- Quantization: 8-bit costs 0.2% perplexity and is 1.7× faster.

## 5. Two fixes to the report

- The first cached "time for the next token" was 0.000 ms: the first new token is chosen from logits already computed while reading the prompt. The report now quotes the second.
- Greedy text after `def main():` was 200 spaces. Samples now use other prompts.

## 6. Float and 8-bit text

Greedy continuations agree for 30 of 200 tokens. Not a bug: the loss differs by 0.002 nats per character, but one near-tie resolved differently changes all later context.

## Not done

- Batched prefill for the prompt.
- Threads; several sequences at once.
- Integer activations; 4-bit packing; other quantization schemes.
- A larger model and a subword tokenizer.
- Hardware counters to confirm why 8-bit is faster.
- A GPU version.
