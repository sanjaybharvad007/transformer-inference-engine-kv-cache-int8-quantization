// Inference engine for a small GPT-style transformer.
//
// The model is run one token at a time. Each layer keeps the keys and
// values of every earlier position (the KV cache), so a new token costs one
// pass through the network plus attention over what is already stored. The
// alternative, recomputing the whole sequence for every new token, is also
// provided for comparison.
//
// Linear layers are stored as [in][out] so that y += x[i] * W[i] runs over a
// contiguous row and vectorizes without reordering any sum. Weights may be
// 32-bit floats or 8-bit integers with one scale per output.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int in, out;
    const float *w;    // [in][out], or NULL when quantized
    const int8_t *q;   // [in][out]
    const float *scale;  // [out], multiplies the integer sum
    const float *b;    // [out]
} Linear;

typedef struct {
    const float *ln1_g, *ln1_b, *ln2_g, *ln2_b;
    Linear qkv, proj, fc, out;
    float *k, *v;      // cache: [ctx][dim] each
} Layer;

typedef struct {
    int vocab, ctx, dim, heads, layers;
    const float *tok, *pos, *ln_g, *ln_b;
    Linear head;       // tied to tok unless quantized separately
    Layer *layer;
    int len;           // positions currently in the cache
    float *x, *h, *qkv, *att, *mlp, *tmp;
    double t_attn, t_mlp, t_head;   // seconds spent, for profiling
    int profile;
} Engine;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void linear(const Linear *l, const float *x, float *y) {
    int n = l->out;
    if (l->w) {
        memcpy(y, l->b, sizeof(float) * n);
        for (int i = 0; i < l->in; i++) {
            float xv = x[i];
            const float *row = l->w + (size_t)i * n;
            for (int o = 0; o < n; o++) y[o] += xv * row[o];
        }
    } else {
        for (int o = 0; o < n; o++) y[o] = 0.0f;
        for (int i = 0; i < l->in; i++) {
            float xv = x[i];
            const int8_t *row = l->q + (size_t)i * n;
            for (int o = 0; o < n; o++) y[o] += xv * (float)row[o];
        }
        for (int o = 0; o < n; o++) y[o] = y[o] * l->scale[o] + l->b[o];
    }
}

static void layer_norm(const float *x, const float *g, const float *b, int n, float *y) {
    float mean = 0.0f, var = 0.0f;
#pragma omp simd reduction(+ : mean)
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
#pragma omp simd reduction(+ : var)
    for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    float inv = 1.0f / sqrtf(var / n + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
}

static inline float dot(const float *a, const float *b, int n) {
    float s = 0.0f;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

// The flat parameter array is read in a fixed order; see llm/engine.py.
static const float *take(const float **p, size_t n) {
    const float *r = *p;
    *p += n;
    return r;
}
static Linear take_linear(const float **p, int in, int out) {
    Linear l = {in, out, NULL, NULL, NULL, NULL};
    l.w = take(p, (size_t)in * out);
    l.b = take(p, out);
    return l;
}

Engine *engine_new(const float *params, int vocab, int ctx, int dim, int heads, int layers) {
    Engine *e = (Engine *)calloc(1, sizeof(Engine));
    e->vocab = vocab; e->ctx = ctx; e->dim = dim; e->heads = heads; e->layers = layers;
    const float *p = params;
    e->tok = take(&p, (size_t)vocab * dim);
    e->pos = take(&p, (size_t)ctx * dim);
    e->layer = (Layer *)calloc(layers, sizeof(Layer));
    for (int i = 0; i < layers; i++) {
        Layer *l = &e->layer[i];
        l->ln1_g = take(&p, dim); l->ln1_b = take(&p, dim);
        l->qkv = take_linear(&p, dim, 3 * dim);
        l->proj = take_linear(&p, dim, dim);
        l->ln2_g = take(&p, dim); l->ln2_b = take(&p, dim);
        l->fc = take_linear(&p, dim, 4 * dim);
        l->out = take_linear(&p, 4 * dim, dim);
        l->k = (float *)malloc(sizeof(float) * ctx * dim);
        l->v = (float *)malloc(sizeof(float) * ctx * dim);
    }
    e->ln_g = take(&p, dim); e->ln_b = take(&p, dim);
    e->head.in = dim; e->head.out = vocab;
    e->head.w = take(&p, (size_t)dim * vocab);   // tok transposed to [dim][vocab]
    e->head.b = take(&p, vocab);                 // zeros
    e->x = (float *)malloc(sizeof(float) * dim);
    e->h = (float *)malloc(sizeof(float) * dim);
    e->qkv = (float *)malloc(sizeof(float) * 3 * dim);
    e->att = (float *)malloc(sizeof(float) * ctx);
    e->mlp = (float *)malloc(sizeof(float) * 4 * dim);
    e->tmp = (float *)malloc(sizeof(float) * dim);
    return e;
}
