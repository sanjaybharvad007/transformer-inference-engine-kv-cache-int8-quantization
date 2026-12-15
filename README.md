# Transformer Inference Engine: KV Cache and INT8 Weights in C

**A language-model inference engine written from scratch in C, in the spirit of llama.cpp at small scale. It runs a GPT-style transformer one token at a time with a key-value cache, optionally with 8-bit weights, and is checked against PyTorch at every position. The model is a small character-level transformer trained here on Python source code.**

![Cost of the next token with and without the cache](results/figures/fig1_kv_cache.png)

| Question | Measured answer |
|---|---|
| Does the engine compute the same thing as PyTorch? | 2,048 positions compared: largest logit difference 3.8×10⁻⁵, same most likely token every time. |
| What does the KV cache buy? | 240 tokens in 0.038 s instead of 5.8 s: 154× on a 256-token context. |
| How does that compare with PyTorch? | 30× faster than PyTorch re-running the model for each token; 6× *slower* than PyTorch at scoring a whole context in one batched pass. |
| What do 8-bit weights cost? | Perplexity 3.119 → 3.125. |
| And buy? | Weights 3.3× smaller and generation 1.7× faster. |
| How low can the bits go? | 6 bits costs 2%; 4 bits costs 41%; 3 bits destroys the model. |

It runs on CPU, one thread. The model has 838,400 parameters; nothing here says how the engine would behave on a model a thousand times larger.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **With the cache, the next token costs almost the same anywhere in the context**: 0.149 ms at the start, 0.178 ms at the end. Without it, 2.2 ms rising to 39.5 ms. | §4.2 |
| 2 | **The cache changes nothing about the output.** Cached and recomputed generation produced the same 240 tokens. | §4.1 |
| 3 | **A token-at-a-time engine is the wrong tool for scoring existing text.** One batched PyTorch pass over 256 tokens takes 7.4 ms; 256 cached steps in C take 45 ms. | §4.2 |
| 4 | **8-bit weights were faster, not just smaller**: about 9,900 tokens per second against 5,800. The arithmetic is still floating point; what changed is that 1.0 MB of weights fits in this machine's 2 MB L2 cache and 3.4 MB does not. I did not confirm the cause with hardware counters. | §4.3 |
| 5 | **8 bits is nearly free, 4 bits is not.** Loss per character: 1.138 in float, 1.139 at 8 bits, 1.158 at 6, 1.478 at 4, 3.98 at 3. | §4.3 |
| 6 | **One scale per output beats one per matrix only when bits are scarce**: no difference at 8 bits, perplexity 4.39 against 7.07 at 4. | §4.3 |
| 7 | **Nearly identical probabilities do not mean identical text.** The 8-bit model's greedy continuation matches the float model's for 30 tokens and then diverges for good. | §4.3 |
| 8 | **The MLP takes 56% of the time, attention 43%, the output layer 1%**, at this context length. | §4.4 |

---

## 2. How it works

**One entry point.** `engine_step(token)` adds a token at the next position and returns the logits for the one after. Generation, loss evaluation and the no-cache baseline are all loops over it.

**The KV cache.** In a causal transformer a position attends only to itself and earlier positions, so the key and value vectors a layer computes for position 5 never change as the sequence grows. The engine stores them per layer. A new token computes its own query, key and value, appends the last two, and attends over the stored arrays. Without the cache, every new token recomputes every earlier position.

**Linear layers stored as `[in][out]`.** The natural loop, one dot product per output, is a single running sum that C may not vectorize without permission to reorder floating-point addition. Transposed, the loop is "for each input value, add value × row to all outputs": every output keeps its own sum in the original order, and the inner loop vectorizes.

**8-bit weights.** Each matrix becomes int8 with one float scale per output: `w[i][o] ≈ q[i][o] × scale[o]`. The engine computes `sum x[i] × float(q[i][o])` and applies the scale once. Activations stay float. This is weight-only quantization, the kind used to run language models on CPUs.

**Reference.** The same network in PyTorch (`llm/model.py`). Tests export random weights from it and require the engine's logits to agree at every position.

More detail: [`docs/DESIGN.md`](docs/DESIGN.md).

---

## 3. Setup

- **Model**: 4 layers, 4 heads, width 128, context 256, pre-norm, learned positions, output layer tied to the embedding. 838,400 parameters.
- **Data**: the source code of the Python standard library already installed on the machine (the first 3,000,000 characters of its top-level `.py` files in sorted order), split into characters; 96 distinct characters. The last 10% is held out. The text is read at run time and is not in this repository.
- **Training**: 6,000 steps of AdamW at batch 16, 21 minutes on two CPU cores. Held-out loss fell from 2.52 nats per character at step 500 to 1.31–1.35 at the end.
- **Evaluation text**: the first 30,000 held-out characters, where the float model scores 1.138 nats per character (perplexity 3.12).
- **Machine**: 2 cores of an Intel Xeon at 2.3 GHz with AVX-512, gcc 13.3 with `-O3 -march=native`. All inference timings use one thread and are medians of repeated runs.

![Training](results/figures/fig3_training.png)

What the model writes, sampled at temperature 0.8:

```
import of the refered the number instance to raise the default.
    Check to default is used.

     NotImplemented
    they mailbox.
```

It has learned indentation, docstring-like English and Python keywords. It has not learned to write Python. That is what 838,400 parameters and 21 minutes buy, and it is enough to exercise the engine.

---

## 4. Results

Full tables and more samples: [`results/tables.md`](results/tables.md).

### 4.1 Correctness

| Check | Result |
|---|---:|
| Positions compared with PyTorch (8 windows of held-out text) | 2,048 |
| Largest difference in any logit | 3.8×10⁻⁵ |
| Same most likely next token | 2,048 of 2,048 |
| Tokens generated with the cache and by recomputing | 240 |
| Of those, different | 0 |

### 4.2 The KV cache

Generating 240 tokens after a 16-token prompt, greedy, one thread:

| Method | Seconds | Relative |
|---|---:|---:|
| C engine with KV cache | 0.038 | 1× |
| PyTorch, re-running the model on the whole sequence per token | 1.135 | 30× |
| C engine, recomputing the sequence per token | 5.82 | 154× |

Milliseconds for the next token:

| | Near the start of the context | At the end |
|---|---:|---:|
| With cache | 0.149 | 0.178 |
| Recompute | 2.18 | 39.5 |

The cached cost grows by 20% across the context because attention reads more stored positions; everything else per token is constant. Recomputing grows in proportion to the length, so generating n tokens costs on the order of n² steps instead of n.

Two rows of the first table deserve a second look.

- **PyTorch without a cache beats this engine without a cache by 5×.** PyTorch processes all positions of the sequence in one batched pass through optimized matrix routines; the engine steps through them one at a time.
- **The same shows up when scoring a full context once**: PyTorch 7.4 ms, the engine 45 ms. A token-at-a-time engine wins at generation because of the cache, not because its arithmetic is faster.

### 4.3 Quantized weights

![Quantization](results/figures/fig2_quantization.png)

| Bits per weight | Scale | Loss (nats/char) | Perplexity | Change |
|---:|---|---:|---:|---:|
| 32 (float) | | 1.1376 | 3.119 | |
| 8 | per output | 1.1394 | 3.125 | +0.2% |
| 7 | per output | 1.1406 | 3.129 | +0.3% |
| 6 | per output | 1.1581 | 3.184 | +2.1% |
| 5 | per output | 1.2176 | 3.379 | +8.3% |
| 4 | per output | 1.4784 | 4.386 | +41% |
| 3 | per output | 3.9777 | 53.4 | ×17 |
| 8 | per matrix | 1.1410 | 3.130 | +0.4% |
| 6 | per matrix | 1.1800 | 3.254 | +4.3% |
| 4 | per matrix | 1.9560 | 7.071 | +127% |

| | Float | 8-bit |
|---|---:|---:|
| Bytes of weights | 3,353,600 | 1,025,408 |
| Tokens per second | 5,826 (5,124–6,407) | 9,917 (9,683–10,012) |

- **Size falls 3.3×, not 4×,** because embeddings, biases, layer-norm parameters and the scales stay in float.
- **Speed rises 1.7×.** The inner loop converts each int8 to float and does the same multiply-add as before, so the arithmetic is if anything more work. The model's float weights are 3.4 MB, larger than the 2 MB L2 cache per core; the 8-bit weights are 1.0 MB. That would explain it, and the profile agrees that both attention and MLP time halve (§4.4), but I did not measure cache misses.
- **Rows below 8 bits restrict the integer range but still store a byte,** so they show accuracy only. Their size is the 8-bit size.
- **Greedy text diverges.** From the same prompt the float and 8-bit models agree for 30 tokens and then differ: one close call goes the other way and everything after depends on it. Per-character loss barely moves; exact reproduction of output is a different and stricter requirement.

### 4.4 Where the time goes

Generating 240 tokens:

| Weights | Attention | MLP | Output layer |
|---|---:|---:|---:|
| float | 20.8 ms (43%) | 27.5 ms (56%) | 0.7 ms (1%) |
| 8-bit | 10.2 ms (40%) | 15.2 ms (59%) | 0.2 ms (1%) |

"Attention" here includes the query-key-value and projection matrices as well as the scores. The output layer is cheap because the vocabulary is 96 characters; with a real vocabulary of tens of thousands it would not be.

---

## 5. What did not work

- **The first training run barely learned.** 1,200 steps ended at 2.36 nats per character, close to what letter frequencies alone give. I had sized the run from a timing that turned out five times too pessimistic. At 6,000 steps the loss reached 1.31.
- **Greedy decoding from the first prompt I tried produced only spaces.** After `def main():` and a newline, the most likely character is a space, and after enough spaces, another space. The cache benchmark still uses that prompt (timing does not depend on which characters come out), but the samples shown use other prompts and sampling.
- **I expected 8-bit weights to be smaller and somewhat slower**, since each weight is converted to float on the way in. They are 1.7× faster (§4.3).
- **I expected the engine to beat PyTorch at everything on a model this small.** It loses by 6× at scoring a full context (§4.2).
- **I expected the 8-bit model to write the same text.** It does for 30 tokens.

---

## 6. Limitations

- **A very small model.** 838,400 parameters, 96-character vocabulary, 256-token context. Timings, the float-versus-8-bit comparison and the profile would all look different at realistic sizes; in particular the cache explanation for the 8-bit speedup depends on this model's weights being just above this machine's L2 size.
- **CPU only, one thread.** No GPU, no batching of several sequences, no threading.
- **No batched prefill.** The prompt is fed one token at a time, which is why scoring existing text is slow.
- **Weight-only quantization with float activations**, and no bit-packing below 8 bits. No comparison with other schemes.
- **No comparison with llama.cpp or any other engine**; the only baseline is PyTorch, and PyTorch here has no cache.
- **The model is weak**, and trained on one kind of text. Quantization tolerance of a well-trained large model may differ.
- **One training run, one seed.** Timing ranges are in the tables file; accuracy numbers have no error bars.
- **The trained weights depend on the Python version** whose standard library was read (3.13 here). The experiments check that the character set matches and stop if it does not.
- **Not built on macOS or ARM.**

---

## 7. Reproducing

Requirements: gcc, Python 3.10+, `pip install -r requirements.txt`.

```bash
make kernel                                   # build kernel/libengine.so
make test                                     # 10 tests on a small random model, about 1 second
python3 scripts/generate.py --prompt "class " --tokens 200
python3 scripts/generate.py --prompt "class " --tokens 200 --bits 8 --greedy
python3 scripts/run_experiments.py            # about 75 seconds, uses results/model.npz
python3 scripts/report.py
python3 scripts/train.py                      # optional: retrain, about 21 minutes on two cores
```

The trained weights are in `results/model.npz` (3.4 MB). Correctness and loss numbers should reproduce exactly from them on a machine with the same character set; timings will not.

---

## 8. Repository layout

```
kernel/
  engine.c           the engine: step, KV cache, int8 linear layers, generation, loss
llm/
  data.py            training text from the installed standard library; vocabulary
  model.py           the same network in PyTorch; weight export
  engine.py          Python bindings, weight packing, quantization, sampling
scripts/
  train.py           train and save the model
  run_experiments.py six experiments -> results/results.json
  report.py          figures and tables
  generate.py        generate text from the command line
tests/               10 tests
results/             trained weights, measurements, tables, figures
docs/
  DESIGN.md          the cache, the layouts, the quantization scheme
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

Tests use a small random model, so they do not depend on training.

- **Logits match PyTorch** at every position (to 10⁻⁴), with layer norms and biases moved off their trivial initial values.
- **Weights survive export and re-import.**
- **Cache and recompute** generate the same tokens, in float and in 8-bit.
- **Generation is greedy** and stops at the context limit; stepping past the limit raises an error.
- **The engine's loss equals PyTorch's cross-entropy** over several context windows.
- **Quantization**: error at most half a step; the 8-bit engine is close to float and smaller; 3 bits is clearly worse.
- **Sampling** is reproducible for a fixed seed.

---

## 10. References

- Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- Radford et al. *Language Models are Unsupervised Multitask Learners.* 2019. (The GPT-2 architecture this model follows.)
- Karpathy. *nanoGPT.* github.com/karpathy/nanoGPT.
- Gerganov et al. *llama.cpp.* github.com/ggerganov/llama.cpp.
- Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018.
- Pope et al. *Efficiently Scaling Transformer Inference.* MLSys 2023.

## Licence

MIT. See [LICENSE](LICENSE).
