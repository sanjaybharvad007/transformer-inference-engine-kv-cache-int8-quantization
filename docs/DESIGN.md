# Design

## One token at a time

The engine has one entry point that matters: `engine_step(token)`. It adds the token at the next position and returns the logits for the position after it. Everything else (generation, loss evaluation, the no-cache baseline) is built from it.

## The KV cache

In a causal transformer, position t attends to positions 0..t and nothing later. So the keys and values a layer computed for position 5 are the same whether the sequence has 6 tokens or 200. The engine stores them, per layer, as two `[context][width]` arrays, and a new token only has to

1. compute its own query, key and value (one matrix product),
2. append the key and value to the cache,
3. take dot products of its query with every cached key, and a weighted sum of the cached values.

Without the cache every new token repeats the work for all earlier positions. The no-cache mode in this engine does exactly that: clear the cache and step through the whole sequence again. It is the same arithmetic in the same order, which is why the two modes produce identical tokens.

## Linear layers as `[in][out]`

PyTorch stores a linear layer as `[out][in]`, and the natural loop is a dot product per output: one running sum, which a C compiler may not vectorize without permission to reorder floating-point additions. Stored as `[in][out]`, the loop becomes "for each input value, add value × row to all outputs". Every output has its own sum, accumulated in the original order, and the inner loop is a plain vector operation.

The short reductions that remain (attention scores, layer-norm statistics) carry `#pragma omp simd reduction`, which grants reordering for that loop only.

## 8-bit weights

Each matrix is stored as int8 with one float scale per output column:

    w[i][o] ≈ q[i][o] × scale[o]

The product is computed as `sum_i x[i] × float(q[i][o])` and multiplied by `scale[o]` once at the end. Activations stay in float. This is weight-only quantization, as used for running language models on CPUs: it cuts memory by nearly four and leaves the arithmetic in float.

Fewer than 8 bits are simulated by restricting the integer range (for 4 bits, −7..7) while still storing a byte, so the size column for those rows is the 8-bit size.

The output layer shares its matrix with the token embedding. When quantized, the engine keeps the float embedding for lookups and a separate int8 copy for the output product.

## Numerics

- Softmax subtracts the largest score before exponentiating.
- GELU is the exact form with `erff`, matching PyTorch's default.
- Loss is accumulated in double precision.

## Reference

`llm/model.py` is an ordinary PyTorch implementation of the same network. The tests export random weights from it, load them into the engine, and require the logits to agree at every position.
