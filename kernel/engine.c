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

// Replace the float weights of every linear layer by 8-bit ones.
// q: all integer weights in the order qkv, proj, fc, out per layer, then head.
// scale: the matching per-output scales in the same order.
void engine_quantize(Engine *e, const int8_t *q, const float *scale) {
    for (int i = 0; i <= e->layers; i++) {
        Linear *ls[4];
        int n = 1;
        if (i < e->layers) { ls[0] = &e->layer[i].qkv; ls[1] = &e->layer[i].proj; ls[2] = &e->layer[i].fc; ls[3] = &e->layer[i].out; n = 4; }
        else ls[0] = &e->head;
        for (int j = 0; j < n; j++) {
            ls[j]->w = NULL; ls[j]->q = q; ls[j]->scale = scale;
            q += (size_t)ls[j]->in * ls[j]->out;
            scale += ls[j]->out;
        }
    }
}

void engine_free(Engine *e) {
    for (int i = 0; i < e->layers; i++) { free(e->layer[i].k); free(e->layer[i].v); }
    free(e->layer); free(e->x); free(e->h); free(e->qkv); free(e->att); free(e->mlp); free(e->tmp); free(e);
}

void engine_reset(Engine *e) { e->len = 0; }
int engine_len(const Engine *e) { return e->len; }
void engine_profile(Engine *e, int on, double *out) {
    if (out) { out[0] = e->t_attn; out[1] = e->t_mlp; out[2] = e->t_head; }
    e->profile = on; e->t_attn = e->t_mlp = e->t_head = 0;
}

// Feed one token at the next position. Writes vocab logits unless NULL.
// Returns 0, or -1 if the context is full.
int engine_step(Engine *e, int token, float *logits) {
    int d = e->dim, t = e->len, hd = d / e->heads;
    if (t >= e->ctx) return -1;
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    for (int i = 0; i < d; i++) e->x[i] = e->tok[(size_t)token * d + i] + e->pos[(size_t)t * d + i];
    for (int li = 0; li < e->layers; li++) {
        Layer *l = &e->layer[li];
        double t0 = e->profile ? now() : 0;
        layer_norm(e->x, l->ln1_g, l->ln1_b, d, e->h);
        linear(&l->qkv, e->h, e->qkv);
        memcpy(l->k + (size_t)t * d, e->qkv + d, sizeof(float) * d);
        memcpy(l->v + (size_t)t * d, e->qkv + 2 * d, sizeof(float) * d);
        for (int h = 0; h < e->heads; h++) {
            const float *q = e->qkv + h * hd;
            float top = -INFINITY, sum = 0.0f;
            for (int j = 0; j <= t; j++) {
                e->att[j] = dot(q, l->k + (size_t)j * d + h * hd, hd) * inv_sqrt;
                if (e->att[j] > top) top = e->att[j];
            }
            for (int j = 0; j <= t; j++) { e->att[j] = expf(e->att[j] - top); sum += e->att[j]; }
            float *o = e->h + h * hd;
            for (int c = 0; c < hd; c++) o[c] = 0.0f;
            for (int j = 0; j <= t; j++) {
                float a = e->att[j] / sum;
                const float *v = l->v + (size_t)j * d + h * hd;
                for (int c = 0; c < hd; c++) o[c] += a * v[c];
            }
        }
        linear(&l->proj, e->h, e->tmp);
        for (int i = 0; i < d; i++) e->x[i] += e->tmp[i];
        double t1 = e->profile ? now() : 0;
        layer_norm(e->x, l->ln2_g, l->ln2_b, d, e->h);
        linear(&l->fc, e->h, e->mlp);
        for (int i = 0; i < 4 * d; i++) e->mlp[i] = 0.5f * e->mlp[i] * (1.0f + erff(e->mlp[i] * 0.70710678f));
        linear(&l->out, e->mlp, e->tmp);
        for (int i = 0; i < d; i++) e->x[i] += e->tmp[i];
        if (e->profile) { double t2 = now(); e->t_attn += t1 - t0; e->t_mlp += t2 - t1; }
    }
    e->len = t + 1;
    if (logits) {
        double t0 = e->profile ? now() : 0;
        layer_norm(e->x, e->ln_g, e->ln_b, d, e->h);
        linear(&e->head, e->h, logits);
        if (e->profile) e->t_head += now() - t0;
    }
    return 0;
}

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

// Greedy generation. cache = 1: feed the prompt once, then one step per new
// token. cache = 0: for every new token, clear the cache and run the whole
// sequence again. Both produce the same tokens. If `seconds` is not NULL it
// receives the time spent on each new token.
void engine_generate(Engine *e, const int *prompt, int n_prompt, int n_new, int cache, int *out, double *seconds) {
    float *logits = (float *)malloc(sizeof(float) * e->vocab);
    int *seq = (int *)malloc(sizeof(int) * (n_prompt + n_new));
    memcpy(seq, prompt, sizeof(int) * n_prompt);
    int n = n_prompt;
    engine_reset(e);
    if (cache) for (int i = 0; i < n_prompt; i++) engine_step(e, seq[i], i == n_prompt - 1 ? logits : NULL);
    for (int g = 0; g < n_new && n < e->ctx; g++) {
        double t0 = now();
        if (!cache) {
            engine_reset(e);
            for (int i = 0; i < n; i++) engine_step(e, seq[i], i == n - 1 ? logits : NULL);
        } else if (g > 0) {
            engine_step(e, seq[n - 1], logits);
        }
        int tok = argmax(logits, e->vocab);
        seq[n++] = tok;
        out[g] = tok;
        if (seconds) seconds[g] = now() - t0;
    }
    free(logits); free(seq);
}

// Sum of -log p(next token) over a sequence, in windows of the context
// length. Returns the total in nats; *count receives the number of
// predictions.
double engine_nll(Engine *e, const int *tokens, int n, int *count) {
    float *logits = (float *)malloc(sizeof(float) * e->vocab);
    double total = 0;
    int c = 0;
    for (int start = 0; start + 1 < n; start += e->ctx) {
        engine_reset(e);
        for (int i = start; i < start + e->ctx && i + 1 < n; i++) {
            engine_step(e, tokens[i], logits);
            float top = logits[argmax(logits, e->vocab)];
            double z = 0;
            for (int k = 0; k < e->vocab; k++) z += exp((double)(logits[k] - top));
            total += log(z) - (double)(logits[tokens[i + 1]] - top);
            c++;
        }
    }
    free(logits);
    if (count) *count = c;
    return total;
}
