#include "model.h"
#include "gpu.h"
#include "iq_tables.h"
#include "os.h"
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define valloc vram_alloc       // glibc has a valloc of its own

// ---------------------------------------------------------------- GGUF
enum { G_F32 = 0, G_F16 = 1, G_Q8_0 = 8, G_Q4_K = 12, G_Q5_K = 13, G_Q6_K = 14, G_IQ2_XXS = 16, G_IQ2_XS = 17, G_IQ3_XXS = 18,
       G_IQ3_S = 21, G_IQ2_S = 22, G_IQ4_XS = 23, G_IQ1_M = 29, G_BF16 = 30 };
typedef struct { char name[64]; uint64_t ne[4], offset, bytes; int type; } Tensor;
typedef struct { const uint8_t *map; uint64_t size, data; Tensor *t; int n; } Gguf;

static const struct { int type, block, bytes; const char *name; } FORMATS[] = {
    {G_F32, 1, 4, "F32"}, {G_F16, 1, 2, "F16"}, {G_BF16, 1, 2, "BF16"}, {G_Q8_0, 32, 34, "Q8_0"}, {G_Q4_K, 256, 144, "Q4_K"}, {G_Q5_K, 256, 176, "Q5_K"},
    {G_Q6_K, 256, 210, "Q6_K"}, {G_IQ4_XS, 256, 136, "IQ4_XS"}, {G_IQ1_M, 256, 56, "IQ1_M"}, {G_IQ2_XXS, 256, 66, "IQ2_XXS"}, {G_IQ2_XS, 256, 74, "IQ2_XS"},
    {G_IQ2_S, 256, 82, "IQ2_S"}, {G_IQ3_XXS, 256, 98, "IQ3_XXS"}, {G_IQ3_S, 256, 110, "IQ3_S"}};
static int format_of(int type) { for (int i = 0; i < (int)(sizeof FORMATS / sizeof *FORMATS); i++) if (FORMATS[i].type == type) return i; die("weight format %d is not supported", type); return 0; }

static uint64_t rd(const uint8_t **p, int n) { uint64_t v = 0; memcpy(&v, *p, n); *p += n; return v; }
static void skip_value(const uint8_t **p, uint32_t type) {
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { uint64_t n = rd(p, 8); *p += n; }
    else if (type == 9) {
        uint32_t et = (uint32_t)rd(p, 4); uint64_t n = rd(p, 8);
        if (et == 8 || et == 9) while (n--) skip_value(p, et); else *p += n * size[et];
    } else *p += size[type];
}
static Gguf gguf_open(const char *path) {
    Gguf g = {0};
#ifdef _WIN32
    LARGE_INTEGER sz;
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", path);
    GetFileSizeEx(f, &sz); g.size = sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    g.map = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : NULL;
#else
    g.map = os_map(path, &g.size);
#endif
    if (!g.map) die("cannot map %s", path);
    const uint8_t *p = g.map; if (memcmp(p, "GGUF", 4)) die("%s is not a GGUF file", path);
    p += 8; uint64_t nt = rd(&p, 8), nk = rd(&p, 8);
    while (nk--) { uint64_t n = rd(&p, 8); p += n; uint32_t t = (uint32_t)rd(&p, 4); skip_value(&p, t); }
    g.t = calloc(nt, sizeof(Tensor)); g.n = (int)nt;
    for (Tensor *t = g.t; t < g.t + nt; t++) {
        uint64_t n = rd(&p, 8); if (n > 63) die("tensor name too long"); memcpy(t->name, p, n); p += n;
        uint32_t nd = (uint32_t)rd(&p, 4); for (int i = 0; i < 4; i++) t->ne[i] = i < (int)nd ? rd(&p, 8) : 1;
        t->type = (int)rd(&p, 4); t->offset = rd(&p, 8);
        int f = format_of(t->type);
        t->bytes = t->ne[0] / FORMATS[f].block * FORMATS[f].bytes * t->ne[1] * t->ne[2] * t->ne[3];
    }
    g.data = ((uint64_t)(p - g.map) + 31) & ~31ull;
    return g;
}
static Gguf file, grams;
static const Tensor *find(const char *name) { for (int i = 0; i < file.n; i++) if (!strcmp(file.t[i].name, name)) return &file.t[i]; die("the model has no %s", name); return NULL; }
static const Tensor *findl(int il, const char *name) { char s[96]; snprintf(s, sizeof s, "blk.%d.%s", il, name); return find(s); }
static const uint8_t *data(const Tensor *t) { return file.map + file.data + t->offset; }

// ---------------------------------------------------------------- small conversions on the CPU
static float half_f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, u; float f;
    if (e == 0) { f = (float)m * 5.9604644775390625e-8f; return s ? -f : f; }
    u = s | (e == 31 ? 0x7F800000u | (m << 13) : ((e + 112) << 23) | (m << 13)); memcpy(&f, &u, 4); return f;
}
static uint16_t f_half(float f) {
    uint32_t u; memcpy(&u, &f, 4); uint32_t s = (u >> 16) & 0x8000, a = u & 0x7FFFFFFF;
    if (a >= 0x47800000) return (uint16_t)(s | 0x7C00);
    if (a < 0x38800000) { float t; a += 0; memcpy(&t, &a, 4); return (uint16_t)(s | (uint32_t)lrintf(t * 16777216.0f)); }
    uint32_t r = a - 0x38000000 + 0xFFF + ((a >> 13) & 1); return (uint16_t)(s | (r >> 13));
}
static float bf_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static void row_f32(const Tensor *t, uint64_t row, float *y) {     // any row of a small tensor as floats
    uint64_t n = t->ne[0]; const uint8_t *p = data(t) + t->bytes / (t->ne[1] * t->ne[2] * t->ne[3]) * row;
    if (t->type == G_F32) memcpy(y, p, n * 4);
    else if (t->type == G_BF16) for (uint64_t i = 0; i < n; i++) y[i] = bf_f(((const uint16_t *)p)[i]);
    else if (t->type == G_Q4_K) for (uint64_t k = 0; k < n; k += 256, p += 144) {
        float d = half_f(*(uint16_t *)p), mn = half_f(*(uint16_t *)(p + 2)); const uint8_t *s = p + 4, *q = p + 16;
        for (int b = 0; b < 8; b++) {
            int ls = b < 4 ? s[b] & 63 : (s[b + 4] & 15) | (s[b - 4] >> 6 << 4), lm = b < 4 ? s[b + 4] & 63 : (s[b + 4] >> 4) | (s[b] >> 6 << 4);
            for (int i = 0; i < 32; i++) y[k + b * 32 + i] = d * ls * ((q[(b >> 1) * 32 + i] >> (4 * (b & 1))) & 15) - mn * lm;
        }
    } else die("%s: unexpected format", t->name);
}

// ---------------------------------------------------------------- weights in VRAM
typedef struct { gpu_kernel k[2]; void *w; size_t n; } Mat;       // kernels for steps of up to 16 tokens and for long prompts
typedef struct {
    void *attn_gamma, *ffn_gamma; Mat attn_down, attn_up, ffn_down, ffn_up;
    int sparse;                                          // 1: sparse attention, 0: linear attention
    Mat qkvz, out; gpu_kernel pair; void *ba, *conv, *dt, *a, *norm;     // linear
    void *kvi, *nq, *nk, *niq, *nik; int qsa;           // sparse; qsa: index among the layers with attention memory
    void *router; void *experts; uint64_t up, down; gpu_kernel ein[2], eout[2];
    void *shared, *shared_w; uint64_t sup, sdown; gpu_kernel sin, sout;
} Layer;
static Layer layer[LAYERS + 1];
static struct { void *gamma; Mat down, up; } head_mix[2];       // [0] trunk, [1] drafter
static struct { void *kv, *nk, *nq, *nc, *conv; } ple;
static struct { void *enorm, *hnorm; Mat eh; } mtp;
static void *stages, *tick; static uint32_t tick_base; static int ticking, ahead_groups = 12; static gpu_kernel k_ahead;     // reading ahead of a writing step, see read_ahead
static void *output, *tab, *rope, *identity;
static gpu_kernel k_scan_prep, k_scan_gram, k_scan, k_scan_post, k_post, k_gdn, k_gate, k_conv, k_save, k_prep, k_score, k_select, k_attend, k_attend_part, k_merge, k_route, k_group, k_choose, k_topk, k_head, k_f16[2], k_router[2], k_mtp_in;
// chat memory
enum { QSA_LAYERS = 11 };
static struct { void *raw; } mem[QSA_LAYERS];
static void *gstate[LAYERS], *gring[LAYERS], *gringba[LAYERS], *ple_ring, *heat;
static int n_pages; static struct { uint32_t of[SLOTS * MAXPAGES]; uint64_t at[4096]; } *page_table, *page_dev; static int pages_dirty;   // at: address of each page
static int first_layer = 0, end_layer = LAYERS + 1, cut = LAYERS;     // tests can load a part of the model
#define SKIP(il) ((il) < first_layer || (il) >= end_layer || ((il) >= cut && (il) < LAYERS))
static size_t vram_used; static double vram_budget;
static const struct { uint64_t mult[3]; } ngram = {{23703573157769ull, 20109073645365ull, 8052911324071ull}};
static const uint32_t gram_size[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
static uint64_t gram_offset[16];
static const Tensor *embd;

static void *valloc(size_t n) { n = (n + 255) & ~(size_t)255; void *p = gpu_alloc(n); if (!p) die("out of graphics memory at %.2f GiB", vram_used / 1073741824.0); vram_used += n; return p; }
size_t model_page_bytes(void) { return (size_t)QSA_LAYERS * PAGELAYER; }
static uint8_t *stage, *stage_dev; enum { STAGE = 64 << 20 };
static void put(void *dst, const void *src, size_t n) {        // through locked memory: much quicker than from a mapped file
    for (size_t o = 0; o < n; o += STAGE) { size_t c = n - o < STAGE ? n - o : STAGE; memcpy(stage, (const char *)src + o, c); gpu_upload((char *)dst + o, stage, c); }
}
static void *vcopy(const void *src, size_t n) { void *p = valloc(n); put(p, src, n); return p; }
static void *raw_tensor(const Tensor *t) { return vcopy(data(t), t->bytes); }
static void *floats(const Tensor *t) {
    uint64_t rows = t->ne[1] * t->ne[2] * t->ne[3]; float *f = malloc(rows * t->ne[0] * 4);
    for (uint64_t r = 0; r < rows; r++) row_f32(t, r, f + r * t->ne[0]);
    void *p = vcopy(f, rows * t->ne[0] * 4); free(f); return p;
}
static void *halves(const Tensor *const *ts, int n, int pad_rows) {   // stack matrices with the same columns as one half-precision matrix
    uint64_t cols = ts[0]->ne[0], rows = 0; for (int i = 0; i < n; i++) rows += ts[i]->ne[1];
    if (rows < (uint64_t)pad_rows) rows = pad_rows;
    uint16_t *h = calloc(rows * cols, 2), *o = h; float *f = malloc(cols * 4);
    for (int i = 0; i < n; i++) for (uint64_t r = 0; r < ts[i]->ne[1]; r++, o += cols) { row_f32(ts[i], r, f); for (uint64_t c = 0; c < cols; c++) o[c] = f_half(f[c]); }
    void *p = vcopy(h, rows * cols * 2); free(h); free(f); return p;
}
static gpu_kernel kfmt(const char *pat, const char *fmt, int cols, int nb) {
    char s[96]; if (nb == 4 && (cols == 2048 || cols == 4096) && strcmp(fmt, "F16")) snprintf(s, sizeof s, "wide_%s_%d", fmt, cols); else if (cols) snprintf(s, sizeof s, "%s_%s_%d_%d", pat, fmt, cols, nb); else if (nb == 2) snprintf(s, sizeof s, "expert2%s_%s", pat + 6, fmt); else snprintf(s, sizeof s, "%s_%s_%d", pat, fmt, nb);
    return gpu_find(s);
}
static Mat mat(const Tensor *t, const char *pat, int with_cols) {
    Mat m; const char *f = FORMATS[format_of(t->type)].name; int c = with_cols ? (int)t->ne[0] : 0;
    if (t->type == G_BF16) { f = "F16"; m.w = halves(&t, 1, 0); } else m.w = raw_tensor(t);
    m.n = t->type == G_BF16 ? t->ne[0] * t->ne[1] * 2 : t->bytes; m.k[0] = kfmt(pat, f, c, 1); m.k[1] = kfmt(pat, f, c, 4);
    return m;
}

static void codebooks(void) {
    static uint32_t w[5376]; uint32_t *o = w;
    #define NIBBLES(grid, n, low, mid) for (int i = 0; i < n; i++) { uint32_t e = 0; for (int j = 0; j < 8; j++) { int v = (int8_t)(grid[i] >> (8 * j)); e |= (uint32_t)(v == low ? 0 : v == mid ? 2 : 4) << (4 * j); } *o++ = e; }
    NIBBLES(iq2xxs_grid, 256, 8, 25) NIBBLES(iq2xs_grid, 512, 8, 25) NIBBLES(iq2s_grid, 1024, 8, 25) NIBBLES(iq1s_grid, 2048, -1, 0)
    for (int i = 0; i < 256 + 512; i++) { uint32_t g = i < 256 ? iq3xxs_grid[i] : iq3s_grid[i - 256]; uint16_t h[4]; for (int j = 0; j < 4; j++) h[j] = f_half((float)((g >> (8 * j)) & 255)); memcpy(o, h, 8); o += 2; }
    tab = vcopy(w, sizeof w);
    float *r = malloc(2 * 512 * 32 * 2 * 4);
    for (int part = 0; part < 2; part++) for (int p = 0; p < 512; p++) for (int d = 0; d < 32; d++) {
        double x = (part ? p : p * 512.0) * pow(1e7, -d / 32.0); float *o = r + ((part * 512 + p) * 32 + d) * 2; o[0] = (float)cos(x); o[1] = (float)sin(x);
    }
    rope = vcopy(r, 2 * 512 * 32 * 2 * 4); free(r);
    uint32_t *id = malloc(PREFILL_MAX * 4); for (int i = 0; i < PREFILL_MAX; i++) id[i] = i * 8;
    identity = vcopy(id, PREFILL_MAX * 4); free(id);
}

// Experts and chats share the card. Each expert is packed as gate | up | down. The most used ones (KEEP) stay on the card for
// good. The others all live in locked RAM, where the kernels can read them straight over PCIe (about 55 GB/s), and what is
// left of the card is cut into blocks of one chat page. A block holds a page of a chat, or copies of experts of one size.
// So giving a block to a chat costs nothing: its experts are read from RAM again. After every step the experts that were
// missed replace those that were used least lately, copied over while the next step runs.
typedef struct { int il, e; double value; } Pick;
enum { NX = (LAYERS + 1) * NEXP, MAXBLOCK = 1024, MAXFIT = 24, SWAPS = 64 };
// The driver fails (error 719) once this program locks about 8 GiB of RAM, so at least KEEP_MIN must stay on the card.
static const double KEEP = 5.5 * 1073741824.0, KEEP_MIN = 5.0 * 1073741824.0, HALF_LIFE = 64, LONG_TERM = 20;      // tokens; weight of the use in earlier runs. From tests/swap.py
typedef struct { uint8_t *at; int page, n, x[MAXFIT]; } Block;                       // page: the chat page here, or -1, or -2 while lent to prompt reading; x: the experts here, or -1
static Block block[MAXBLOCK]; static int nblocks, block_of[4096];
static size_t xsize[LAYERS + 1]; static uint64_t *addr, *addr_dev; static uint8_t *home[NX], *home_dev[NX];       // home: in RAM, NULL for those that stay on the card
static uint16_t place[NX]; enum { NOWHERE = 0xffff };   // block * MAXFIT + index
static double recent[NX], usual[NX], grow; static uint32_t *seen, before[NX];
static struct { int x, place; } coming[SWAPS]; static int ncoming; static uint64_t swapped;
static float worth[NX];     // of every expert now
static void appraise(void) { float a = (float)(1 / grow), b = (float)LONG_TERM; for (int x = 0; x < NX; x++) worth[x] = (float)recent[x] * a + (float)usual[x] * b; }
#define value(x) worth[x]
static int by_value(const void *a, const void *b) { double x = ((const Pick *)a)->value, y = ((const Pick *)b)->value; return x < y ? 1 : x > y ? -1 : 0; }
static uint8_t *cold_host, *cold_dev; static size_t cold_left;
static void *cold_alloc(size_t n, uint8_t **host, size_t layer_bytes) {      // the experts of a layer lie next to each other
    if (cold_left < n) { cold_left = layer_bytes; void *d; cold_host = gpu_host_alloc(cold_left, &d); cold_dev = d; if (!cold_host) die("the system refused to lock more RAM"); }
    *host = cold_host; void *d = cold_dev; cold_host += n; cold_dev += n; cold_left -= n; return d;
}
void model_return(void);
static void leave(int x) { block[place[x] / MAXFIT].x[place[x] % MAXFIT] = -1; place[x] = NOWHERE; addr[x] = (uint64_t)home_dev[x]; }
static void enter(int x, int at) { Block *b = &block[at / MAXFIT]; b->x[at % MAXFIT] = x; place[x] = (uint16_t)at; ncoming++; coming[ncoming - 1].x = x; coming[ncoming - 1].place = at; gpu_aside(b->at + xsize[x / NEXP] * (at % MAXFIT), home[x], xsize[x / NEXP]); }
static void arrive(void) {      // the copies of the last round are complete: use them
    if (!ncoming) return;
    gpu_aside_wait(); for (int i = 0; i < ncoming; i++) { int x = coming[i].x, at = coming[i].place; addr[x] = (uint64_t)(block[at / MAXFIT].at + xsize[x / NEXP] * (at % MAXFIT)); }
    ncoming = 0;
}
static struct { int on, block[2][MAXFIT * 2], n; uint64_t *addr, *addr_dev; gpu_event copied[LAYERS], used[LAYERS]; } lent;        // blocks lent to prompt reading, see model_borrow
static int homes[LAYERS + 1];     // how many experts of each layer have a home in RAM
static void fill(Block *b) {     // put the most valuable experts of one size that are not on the card into an empty block
    static Pick p[NX]; appraise(); int best = -1, bn = 0, n = 0; double most = 0; size_t pb = model_page_bytes();
    for (int x = 0; x < NX; x++) if (home[x] && place[x] == NOWHERE) p[n++] = (Pick){x / NEXP, x % NEXP, value(x)};
    qsort(p, n, sizeof *p, by_value);
    for (int il = 0; il <= LAYERS; il++) {
        size_t s = xsize[il]; int k = 0, fit = s ? (int)(pb / s) : 0; double v = 0; if (fit > MAXFIT) fit = MAXFIT;
        for (int i = 0; i < n && k < fit; i++) if (xsize[p[i].il] == s) v += p[i].value + 1e-9, k++;
        if (v > most) most = v, best = il, bn = fit;
    }
    b->page = -1; b->n = 0; if (best < 0) return;
    b->n = bn; for (int i = 0; i < bn; i++) b->x[i] = -1;
    for (int i = 0, k = 0; i < n && k < bn; i++) if (xsize[p[i].il] == xsize[best]) enter(p[i].il * NEXP + p[i].e, (int)(b - block) * MAXFIT + k++);
}
static void put_addr(void) { gpu_upload_async(addr_dev, addr, NX * 8); }

static void load_experts(const ModelCfg *c) {
    static uint32_t use[NX]; static Pick pick[NX]; memset(use, 0, sizeof use);
    FILE *f = c->heat ? fopen(c->heat, "rb") : NULL; if (f) { fread(use, sizeof use, 1, f); fclose(f); }
    size_t part[LAYERS + 1][3], hot = 0, cold = 0; const Tensor *t[LAYERS + 1][3]; void *d;
    addr = gpu_host_alloc(NX * 8, &d); seen = gpu_host_alloc(NX * 4, &d); memset(addr, 0, NX * 8); memset(seen, 0, NX * 4); memset(before, 0, sizeof before); addr_dev = valloc(NX * 8);
    lent.on = 0; lent.addr = gpu_host_alloc(NX * 8, &d); lent.addr_dev = valloc(NX * 8); for (int i = 0; i < LAYERS; i++) if (!lent.copied[i]) { lent.copied[i] = gpu_event_new(); lent.used[i] = gpu_event_new(); }
    memset(recent, 0, sizeof recent); grow = 1; ncoming = 0; swapped = 0;
    for (int il = 0; il <= LAYERS; il++) {
        xsize[il] = 0; if (SKIP(il)) { for (int e = 0; e < NEXP; e++) pick[il * NEXP + e] = (Pick){il, e, -1}; continue; }
        static const char *nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int k = 0; k < 3; k++) { t[il][k] = findl(il, nm[k]); part[il][k] = t[il][k]->bytes / NEXP; }
        if (t[il][0]->type != t[il][1]->type) die("gate and up experts differ in format");
        xsize[il] = (part[il][0] + part[il][1] + part[il][2] + 255) & ~(size_t)255;
        double all = 1; for (int e = 0; e < NEXP; e++) all += use[il * NEXP + e];
        for (int e = 0; e < NEXP; e++) { int x = il * NEXP + e; usual[x] = use[x] * 8 / all; pick[x] = (Pick){il, e, il == MTP ? 1e30 : (usual[x] + 1e-9 * (NEXP - e)) / xsize[il]}; }
    }
    qsort(pick, NX, sizeof *pick, by_value);
    double room = vram_budget - vram_used, keep = room - (double)n_pages * model_page_bytes(); keep = keep < KEEP_MIN ? KEEP_MIN : keep > KEEP ? KEEP : keep; static uint8_t stays[NX]; memset(stays, 0, sizeof stays);
    if (end_layer - first_layer < LAYERS) keep = room;          // tests of a few layers
    for (int i = 0; i < NX; i++) { size_t s = xsize[pick[i].il]; if (s && hot + s <= keep) { hot += s; stays[pick[i].il * NEXP + pick[i].e] = 1; } }
    memset(homes, 0, sizeof homes); int at_layer = -1; size_t todo = hot, left = 0; uint8_t *chunk = NULL, *sp = stage, *run_dst = NULL;
    for (int x = 0; x < NX; x++) {      // in file order, since this reads from the disk
        int il = x / NEXP; size_t s = xsize[il]; uint8_t *dst; place[x] = NOWHERE; home[x] = NULL; if (!s) continue;
        if (stays[x]) {
            if (left < s) {
                if (sp > stage) { gpu_upload(run_dst, stage, sp - stage); sp = stage; }
                left = todo < (1ull << 30) ? todo : (1ull << 30); chunk = valloc(left); run_dst = chunk;
            }
            if (sp + s > stage + STAGE) { gpu_upload(run_dst, stage, sp - stage); run_dst += sp - stage; sp = stage; }
            addr[x] = (uint64_t)chunk; chunk += s; left -= s; todo -= s; dst = sp; sp += s;
        } else {
            if (il != at_layer) { at_layer = il; cold_left = 0; homes[il] = 0; for (int e = x % NEXP; e < NEXP; e++) homes[il] += !stays[il * NEXP + e]; }
            home_dev[x] = cold_alloc(s, &home[x], homes[il] * s); dst = home[x]; addr[x] = (uint64_t)home_dev[x]; cold += s; }
        for (int k = 0; k < 3; k++) { memcpy(dst, data(t[il][k]) + part[il][k] * (x % NEXP), part[il][k]); dst += part[il][k]; }
    }
    if (sp > stage) gpu_upload(run_dst, stage, sp - stage);
    // the rest of the card in blocks, allocated by the GiB
    size_t pb = model_page_bytes(); double free = vram_budget - vram_used; nblocks = 0; int want = cold || n_pages ? (int)(free / pb) : 0; if (want > MAXBLOCK) want = MAXBLOCK;
    if (want < n_pages) n_pages = want; if (want < 2) die("not enough free graphics memory: close something that uses the card");
    while (nblocks < want) { int k = want - nblocks, most = (int)((1u << 30) / pb); if (k > most) k = most; uint8_t *p = valloc(k * pb); for (int i = 0; i < k; i++) block[nblocks++] = (Block){p + i * pb, -1, 0}; }
    for (int i = 0; i < 4096; i++) { block_of[i] = -1; page_table->at[i] = nblocks ? (uint64_t)block[0].at : 0; }       // kernels read (and ignore) page 0 for the unused end of a list
    for (int i = 0; i < nblocks; i++) { fill(&block[i]); arrive(); }
    for (int il = 0; il <= LAYERS; il++) {
        if (SKIP(il)) continue;
        Layer *l = &layer[il]; l->experts = (char *)(addr_dev + il * NEXP);
        l->up = part[il][0]; l->down = part[il][0] + part[il][1];
        for (int n = 0; n < 2; n++) { l->ein[n] = kfmt("expert_in", FORMATS[format_of(t[il][0]->type)].name, 0, n ? 3 : 2); l->eout[n] = kfmt("expert_out", FORMATS[format_of(t[il][2]->type)].name, 0, n ? 3 : 2); }
    }
    put_addr(); gpu_sync();
    fprintf(stderr, "experts: %.2f GiB always in VRAM, %.2f GiB in locked RAM; %d blocks (%.2f GiB) of VRAM shared by chats and the experts of the moment\n", hot / 1073741824., cold / 1073741824., nblocks, nblocks * (double)pb / 1073741824.);
}

// After a writing step (nothing on the GPU reads these experts now): learn what it used and bring in what it missed.
void model_swap(int tokens) {
    static Pick miss[SWAPS]; int n = 0, was = ncoming; arrive(); grow *= pow(2, tokens / HALF_LIFE);
    if (grow > 1e12) { for (int x = 0; x < NX; x++) recent[x] /= grow; grow = 1; }
    static uint16_t hit[NX]; int nh = 0; for (int x = 0; x < NX; x++) { hit[nh] = (uint16_t)x; nh += seen[x] != before[x]; }
    for (int i = 0; i < nh; i++) { int x = hit[i]; recent[x] += (seen[x] - before[x]) * grow; before[x] = seen[x]; }
    appraise();
    for (int h = 0; h < nh; h++) {
        int x = hit[h]; if (!home[x] || place[x] != NOWHERE) continue;
        Pick p = {x / NEXP, x % NEXP, value(x)}; int i = SWAPS - 1; if (n < SWAPS) i = n++; else if (miss[i].value >= p.value) continue;
        while (i && miss[i - 1].value < p.value) { miss[i] = miss[i - 1]; i--; } miss[i] = p;
    }
    for (int i = 0; i < nblocks; i++) if (block[i].page == -1 && !block[i].n) { if (ncoming + MAXFIT <= SWAPS) fill(&block[i]); break; }        // a chat gave this one back
    static Pick old[MAXBLOCK * MAXFIT]; static size_t done[LAYERS + 1]; int nd = 0;
    for (int i = 0; i < n; i++) {           // one size at a time: sort its places by value, the least first
        size_t s = xsize[miss[i].il]; int k = 0; while (k < nd && done[k] != s) k++; if (k < nd) continue; done[nd++] = s;
        int m = 0, o = 0, need = 0; for (int j = i; j < n; j++) need += xsize[miss[j].il] == s;
        for (int b = 0; b < nblocks; b++) if (block[b].page < 0) for (int j = 0; j < block[b].n; j++) {
            int x = block[b].x[j]; if (x >= 0 && xsize[x / NEXP] != s) break;
            if (x < 0) continue;
            Pick p = {x / NEXP, x % NEXP, value(x)}; int q; if (m < need) q = m++; else if (old[m - 1].value > p.value) q = m - 1; else continue;
            while (q && old[q - 1].value > p.value) { old[q] = old[q - 1]; q--; } old[q] = p;
        }
        for (int j = i; j < n && o < m && ncoming < SWAPS; j++) if (xsize[miss[j].il] == s) {
            int in = miss[j].il * NEXP + miss[j].e, out = old[o].il * NEXP + old[o].e, at = place[out]; if (place[in] != NOWHERE) continue;
            if (value(in) < 1.05 * value(out)) break;
            int landing = 0; for (int q = 0; q < ncoming; q++) landing |= coming[q].x == out; o++; if (landing) { j--; continue; }
            leave(out); enter(in, at); swapped++;
        }
    }
    if (was || ncoming) put_addr();
}
uint64_t model_swapped(void) { return swapped; }

// Long prompts use every expert of a layer, and waiting for those in RAM costs a fifth of the time. So while nobody is
// writing, some blocks are lent to two buffers: the experts of the next layer are copied into one while the GPU works from
// the other. Each queue waits for the other by events, not through the CPU.
void model_return(void) {
    if (!lent.on) return;
    gpu_sync(); gpu_aside_wait(); lent.on = 0; for (int b = 0; b < 2; b++) for (int i = 0; i < lent.n; i++) block[lent.block[b][i]].page = -1;
}
void model_borrow(void) {
    if (lent.on) return;
    size_t pb = model_page_bytes(); int need = 0, have = 0; for (int il = 0; il < LAYERS; il++) if (homes[il]) { int fit = (int)(pb / xsize[il]), k = (homes[il] + fit - 1) / fit; if (k > need) need = k; }
    for (int i = 0; i < nblocks; i++) have += block[i].page == -1;
    if (!need || need > MAXFIT * 2 || have < need * 2 + 8) return;
    gpu_sync(); arrive(); appraise(); lent.n = need;
    for (int k = 0; k < need * 2; k++) {
        int best = -1; double least = 1e300;
        for (int i = 0; i < nblocks; i++) if (block[i].page == -1) { double v = 0; for (int j = 0; j < block[i].n; j++) if (block[i].x[j] >= 0) v += value(block[i].x[j]); if (v < least) least = v, best = i; }
        Block *b = &block[best]; for (int j = 0; j < b->n; j++) if (b->x[j] >= 0) leave(b->x[j]);
        b->n = 0; b->page = -2; lent.block[k & 1][k >> 1] = best;
    }
    memcpy(lent.addr, addr, NX * 8);
    for (int il = 0; il < LAYERS; il++) for (int e = 0, k = 0; e < NEXP; e++) if (home[il * NEXP + e]) { int fit = (int)(pb / xsize[il]); lent.addr[il * NEXP + e] = (uint64_t)(block[lent.block[il & 1][k / fit]].at + xsize[il] * (k % fit)); k++; }
    put_addr(); gpu_upload_async(lent.addr_dev, lent.addr, NX * 8); gpu_sync(); lent.on = 1;
}
static void lend_copy(int il, int from) {      // queue the copy of this layer's experts; the buffer is free once layer il - 2 is done
    if (!homes[il]) { gpu_aside_mark(lent.copied[il]); return; }
    if (il - 2 >= from) gpu_aside_await(lent.used[il - 2]);
    int x = il * NEXP, fit = (int)(model_page_bytes() / xsize[il]); while (!home[x]) x++;
    for (int k = 0; k < homes[il]; k += fit) { int n = homes[il] - k < fit ? homes[il] - k : fit; gpu_aside(block[lent.block[il & 1][k / fit]].at, home[x] + xsize[il] * k, xsize[il] * n); }
    gpu_aside_mark(lent.copied[il]);
}
static void give_block(int page) {        // give a chat page a block: an empty one, or the one whose experts are worth least
    if (block_of[page] >= 0) return;
    gpu_sync(); arrive(); appraise(); int best = -1; double least = 1e300, spare = 0;
    for (int i = 0; i < nblocks; i++) spare += block[i].page == -1;
    if (!spare) model_return();
    for (int i = 0; i < nblocks; i++) if (block[i].page == -1) { double v = -1; if (block[i].n) { v = 0; for (int j = 0; j < block[i].n; j++) if (block[i].x[j] >= 0) v += value(block[i].x[j]); } if (v < least) least = v, best = i; }
    if (best < 0) die("no block left for a chat page");
    Block *b = &block[best]; for (int j = 0; j < b->n; j++) if (b->x[j] >= 0) leave(b->x[j]);
    b->n = 0; b->page = page; block_of[page] = best; page_table->at[page] = (uint64_t)b->at; pages_dirty = 1; put_addr(); gpu_sync();
}
void model_free_page(int page) { if (block_of[page] >= 0) { block[block_of[page]].page = -1; block[block_of[page]].n = 0; block_of[page] = -1; } }

static void load_stages(void);
void model_load(const ModelCfg *c) {
    double t0 = now_s(); vram_used = 0; cold_left = 0; first_layer = 0; end_layer = LAYERS + 1; cut = LAYERS;
    static int opened; if (!opened)
    gpu_open(c->kernels, "build/kernels.co");
    void *sd; stage = gpu_host_alloc(STAGE, &sd); stage_dev = sd; if (!stage) die("the system refused to lock 64 MB of RAM");
    if (!opened) { file = gguf_open(c->model); grams = gguf_open(c->ngram); opened = 1; }
#ifndef _WIN32
    madvise((void *)file.map, file.size, MADV_SEQUENTIAL); madvise((void *)grams.map, grams.size, MADV_RANDOM);
#endif
    if (grams.t[0].ne[0] != 128 || grams.t[0].type != G_Q8_0) die("the n-gram file must be the Q8_0 table");
    for (int i = 1; i < 16; i++) gram_offset[i] = gram_offset[i - 1] + gram_size[i - 1];
    embd = find("token_embd.weight");
    if (c->cut) cut = c->cut;
    if (c->end) first_layer = c->first, end_layer = c->end;
    double gib = c->vram_gib, others = gpu_used_by_others();
    // Measured on this PC: once all programs together pass about 13.75 GiB (this one 12.1), Windows moves whole blocks of ours
    // into normal RAM and every step waits for them. The driver adds 0.6 to what we allocate.
    if (gib <= 0) { gib = 13.75 - others - 0.6; gib = gib < 9 ? 9 : gib > 11.5 ? 11.5 : gib; }
    if (c->verbose) fprintf(stderr, "other programs hold %.2f GiB of the card, using %.2f\n", others, gib);
    vram_budget = gib * 1073741824.0;
    k_post = gpu_find("hc_post"); k_gdn = gpu_find("gdn"); k_scan_prep = gpu_find("scan_prep"); k_scan_gram = gpu_find("scan_gram"); k_scan = gpu_find("scan"); k_scan_post = gpu_find("scan_post"); k_gate = gpu_find("ple_gate"); k_conv = gpu_find("ple_conv"); k_save = gpu_find("save_rows");
    k_prep = gpu_find("qsa_prep"); k_score = gpu_find("qsa_score"); k_select = gpu_find("qsa_select"); k_attend = gpu_find("qsa_attend"); k_attend_part = gpu_find("qsa_attend_part"); k_merge = gpu_find("qsa_merge");
    k_route = gpu_find("route"); k_group = gpu_find("group"); k_choose = gpu_find("choose"); k_topk = gpu_find("topk"); k_head = gpu_find("head_1"); k_mtp_in = gpu_find("mtp_in");
    k_f16[0] = gpu_find("gemm_F16_2048_1"); k_f16[1] = gpu_find("gemm_F16_2048_4"); k_router[0] = gpu_find("router_1"); k_router[1] = gpu_find("router_4");
    codebooks();
    if (end_layer >= LAYERS) output = raw_tensor(find("output.weight"));
    head_mix[0].gamma = floats(find("output_hc_norm.weight")); head_mix[0].down = mat(find("output_hc_down.weight"), "gemm", 1); head_mix[0].up = mat(find("output_hc_up.weight"), "hc_up", 0);
    head_mix[1].gamma = floats(findl(MTP, "nextn.hc_head_norm.weight")); head_mix[1].down = mat(findl(MTP, "nextn.hc_head_down.weight"), "gemm", 1); head_mix[1].up = mat(findl(MTP, "nextn.hc_head_up.weight"), "hc_up", 0);
    mtp.enorm = floats(findl(MTP, "nextn.enorm.weight")); mtp.hnorm = floats(findl(MTP, "nextn.hnorm.weight")); mtp.eh = mat(findl(MTP, "nextn.eh_proj.weight"), "gemm", 1);
    { const Tensor *t[2] = {findl(1, "ple_key.weight"), findl(1, "ple_value.weight")}; ple.kv = halves(t, 2, 0); }
    ple.nk = floats(findl(1, "ple_norm_key.weight")); ple.nq = floats(findl(1, "ple_norm_query.weight")); ple.nc = floats(findl(1, "ple_norm_conv.weight")); ple.conv = floats(findl(1, "ple_conv1d.weight"));
    n_pages = c->pages; int nq = 0;
    for (int il = 0; il <= LAYERS; il++) {
        if (SKIP(il)) continue;
        Layer *l = &layer[il];
        l->attn_gamma = floats(findl(il, "hc_attn_norm.weight")); l->ffn_gamma = floats(findl(il, "hc_ffn_norm.weight"));
        l->attn_down = mat(findl(il, "hc_attn_down_inject.weight"), "gemm", 1); l->attn_up = mat(findl(il, "hc_attn_up.weight"), "hc_up", 0);
        l->ffn_down = mat(findl(il, "hc_ffn_down_inject.weight"), "gemm", 1); l->ffn_up = mat(findl(il, "hc_ffn_up.weight"), "hc_up", 0);
        l->sparse = il % 4 == 3 || il == MTP;
        if (l->sparse) {
            l->qkvz = mat(findl(il, "attn_q.weight"), "gemm", 1); { char nm[64]; snprintf(nm, sizeof nm, "gemm2_%s_1", FORMATS[format_of(findl(il, "attn_q.weight")->type)].name); l->pair = gpu_find(nm); } l->out = mat(findl(il, "attn_output.weight"), "gemm", 1);
            const Tensor *t[4] = {findl(il, "attn_k.weight"), findl(il, "attn_v.weight"), findl(il, "indexer.k_proj.weight"), findl(il, "indexer.q_proj.weight")};
            l->kvi = halves(t, 4, 0);
            l->nq = floats(findl(il, "attn_q_norm.weight")); l->nk = floats(findl(il, "attn_k_norm.weight")); l->niq = floats(findl(il, "indexer.q_norm.weight")); l->nik = floats(findl(il, "indexer.k_norm.weight"));
            l->qsa = nq; mem[nq].raw = valloc((size_t)SLOTS * RING * IXD * 2); nq++;
        } else {
            l->qkvz = mat(findl(il, "attn_qkv_gate.weight"), "gemm", 1); { char nm[64]; snprintf(nm, sizeof nm, "gemm2_%s_1", FORMATS[format_of(findl(il, "attn_qkv_gate.weight")->type)].name); l->pair = gpu_find(nm); } l->out = mat(findl(il, "ssm_out.weight"), "gemm", 1);
            const Tensor *t[1] = {findl(il, "ssm_beta_alpha.weight")}; l->ba = halves(t, 1, 0);
            l->conv = floats(findl(il, "ssm_conv1d.weight")); l->dt = floats(findl(il, "ssm_dt.bias")); l->a = floats(findl(il, "ssm_a")); l->norm = floats(findl(il, "ssm_norm.weight"));
            gstate[il] = valloc((size_t)SLOTS * 32 * 128 * 128 * 4); gring[il] = valloc((size_t)SLOTS * RING * QKV * 2); gringba[il] = valloc((size_t)SLOTS * RING * 64 * 2);
        }
        Tensor sg = *findl(il, "ffn_gate_inp_shexp.weight"); sg.ne[1] = 1; const Tensor *t[2] = {findl(il, "ffn_gate_inp.weight"), &sg};
        l->router = halves(t, 2, ROUTER);
        const Tensor *s[3] = {findl(il, "ffn_gate_shexp.weight"), findl(il, "ffn_up_shexp.weight"), findl(il, "ffn_down_shexp.weight")};
        l->sup = s[0]->bytes; l->sdown = l->sup + s[1]->bytes; uint8_t *w = valloc(l->sdown + s[2]->bytes);
        put(w, data(s[0]), s[0]->bytes); put(w + l->sup, data(s[1]), s[1]->bytes); put(w + l->sdown, data(s[2]), s[2]->bytes);
        uint64_t a = (uint64_t)w; l->shared_w = w; l->shared = vcopy(&a, 8);
        const char *f = FORMATS[format_of(s[0]->type)].name;
        l->sin = kfmt("expert_in", f, 0, 3); l->sout = kfmt("expert_out", f, 0, 3); if (strcmp(f, il == MTP ? "Q4_K" : "Q8_0")) die("the shared expert of layer %d is %s", il, f);
    }
    ple_ring = valloc((size_t)SLOTS * RING * HW * 2);
    heat = valloc((LAYERS + 1) * NEXP * 4); gpu_zero(heat, (LAYERS + 1) * NEXP * 4);
    void *pd; page_table = gpu_host_alloc(sizeof *page_table, &pd); memset(page_table, 0, sizeof *page_table); page_dev = valloc(sizeof *page_table); pages_dirty = 1;
    // working memory is allocated by lane_new afterwards; leave room for it
    double lanes = 420.0 * 1048576; vram_budget -= lanes;
    if (c->verbose) fprintf(stderr, "fixed weights: %.2f GiB\n", vram_used / 1073741824.);
    load_stages(); load_experts(c);
    gpu_sync();
    // hand the pages of the file back: the weights are copied, and the system can use the RAM
#ifdef _WIN32
    VirtualUnlock((void *)file.map, file.size);
#else
    madvise((void *)file.map, file.size, MADV_DONTNEED); madvise((void *)file.map, file.size, MADV_RANDOM);      // from here on only rows of the embedding are read
#endif
    if (c->verbose) fprintf(stderr, "loaded in %.1f s, %.2f GiB of VRAM\n", now_s() - t0, vram_used / 1073741824.);
}
static void load_stages(void) {
    Stage *s = calloc(STAGES, sizeof *s);
    for (int il = 0; il < LAYERS; il++) if (!SKIP(il)) {
        Layer *y = &layer[il]; Stage *a = &s[il * 2], *e = a + 1; int k = 0;
        #define AHEAD(st, p, b) do { (st)->at[k] = (uint64_t)(p); (st)->bytes[k++] = (uint32_t)(b); } while (0)
        AHEAD(a, y->attn_down.w, y->attn_down.n); AHEAD(a, y->attn_up.w, y->attn_up.n); AHEAD(a, y->qkvz.w, y->qkvz.n); if (y->sparse) AHEAD(a, y->kvi, KVI * H * 2); AHEAD(a, y->out.w, y->out.n);
        k = 0; AHEAD(e, y->ffn_down.w, y->ffn_down.n); AHEAD(e, y->ffn_up.w, y->ffn_up.n); AHEAD(e, y->router, ROUTER * H * 2); AHEAD(e, y->shared_w, y->sdown);
    }
    if (output) { Stage *o = &s[LAYERS * 2]; int k = 0; AHEAD(o, head_mix[0].down.w, head_mix[0].down.n); AHEAD(o, head_mix[0].up.w, head_mix[0].up.n); AHEAD(o, output, 40u << 20); }
    stages = vcopy(s, STAGES * sizeof *s); free(s); tick = valloc(256); gpu_zero(tick, 256); tick_base = 0; k_ahead = gpu_find("read_ahead");
    if (getenv("AHEAD")) ahead_groups = atoi(getenv("AHEAD"));
}
size_t model_vram(void) { return vram_used; }
int model_pages(void) { return n_pages; }
void model_set_page(int slot, int index, int page) { give_block(page); page_table->of[slot * MAXPAGES + index] = page; pages_dirty = 1; }
void model_heat_save(const char *path) {         // added to what earlier runs saw; halved now and then, so that old habits fade
    static uint32_t u[(LAYERS + 1) * NEXP], old[(LAYERS + 1) * NEXP]; gpu_download(u, heat, sizeof u); FILE *f = fopen(path, "rb");
    if (f) { if (fread(old, sizeof old, 1, f) == 1) for (int i = 0; i < (LAYERS + 1) * NEXP; i++) u[i] += old[i]; fclose(f); }
    uint64_t all = 0; for (int i = 0; i < NEXP; i++) all += u[i];
    if (all > 8 * 200000) for (int i = 0; i < (LAYERS + 1) * NEXP; i++) u[i] = (u[i] + 1) / 2;
    f = fopen(path, "wb"); if (f) { fwrite(u, sizeof u, 1, f); fclose(f); }
}

void model_heat(uint32_t *use) { gpu_download(use, heat, (LAYERS + 1) * NEXP * 4); }

// ---------------------------------------------------------------- profiling
int model_profile; const char *model_skip;    // tests: leave out the launches of this name
static struct { gpu_kernel k; const char *name; double ms; int n; } prof[128]; static int nprof;
static void run2(gpu_kernel k, uint32_t gx, uint32_t gy, uint32_t size, const void *a, size_t n, const char *name) {
    if (model_skip && !strcmp(name, model_skip)) return;
    if (!model_profile) { gpu_run2(k, gx, gy, size, a, n); return; }
    if (model_profile == 2) { fprintf(stderr, "%s ", name); fflush(stderr); }
    int reps = model_profile == 3 && strcmp(name, "route") && strcmp(name, "group") ? 40 : 1;       // 3: repeat each launch, so that waiting for it does not count
    gpu_sync(); double t = now_s(); for (int r = 0; r < reps; r++) gpu_run2(k, gx, gy, size, a, n); gpu_sync(); t = (now_s() - t - (reps > 1 ? 45e-6 : 0)) / reps;
    int i = 0; while (i < nprof && prof[i].name != name) i++;
    if (i == nprof) { prof[i].name = name; prof[i].ms = 0; prof[i].n = 0; nprof++; }
    prof[i].ms += t * 1e3; prof[i].n++;
}
#define RUN(k, gx, gy, size, args, name) run2(k, gx, gy, size, &(args), sizeof(args), name)
void model_profile_print(void) {
    double s = 0; for (int i = 0; i < nprof; i++) s += prof[i].ms;
    for (int i = 0; i < nprof; i++) printf("  %-14s %5d runs %9.3f ms  %5.1f%%  %7.1f us each\n", prof[i].name, prof[i].n, prof[i].ms, 100 * prof[i].ms / s, 1e3 * prof[i].ms / prof[i].n);
    printf("  total %.3f ms \n", s); nprof = 0;
}

// ---------------------------------------------------------------- a step
enum { SLICE = 64, BIGTILE = 48 };      // long prompts: rows per attention slice, tokens per expert tile
typedef struct {        // what a step needs from the CPU, copied to VRAM in one go
    Run runs[DECODE_MAX]; uint32_t rows[PREFILL_MAX][2]; Tile stiles[PREFILL_MAX / 16 + 1]; uint32_t nstiles, pad[3], from[PREFILL_MAX];
} Header;
struct Lane {
    int max, big, T, nruns, longest, maxblk, blocks; Run runs[DECODE_MAX];
    Header *hdr; void *hdr_dev; float *emb, *emb_dev; uint16_t *gram, *gram_dev;    // locked RAM
    Header *h;                                                                      // VRAM
    char *res, *xn, *lo, *x, *y1, *y2, *y3, *out, *mid, *logits8, *tok, *wgt, *cnt, *sg, *stok, *swgt, *tiles, *ntiles, *score, *list, *iq, *kv, *gv, *p, *logits, *best, *part, *gramv;
    uint32_t *ids, *ids_dev; float *vals, *vals_dev;                                // results, locked RAM
};


Lane *lane_new(int max) {
    Lane *l = calloc(1, sizeof *l); size_t T = max; void *d;
    l->max = max; l->big = max > DECODE_MAX;
    l->hdr = gpu_host_alloc(sizeof(Header), &l->hdr_dev); l->emb = gpu_host_alloc(T * H * 4, &d); l->emb_dev = d; l->gram = gpu_host_alloc(T * H * 2, &d); l->gram_dev = d;
    l->ids = gpu_host_alloc(DECODE_MAX * TOPN * 4, &d); l->ids_dev = d; l->vals = gpu_host_alloc(DECODE_MAX * TOPN * 4, &d); l->vals_dev = d;
    l->h = valloc(sizeof(Header)); size_t ntile = l->big ? 256 + T * 8 / BIGTILE : T * 8, tile = l->big ? BIGTILE : 16, rows = l->big ? SLICE : T;
    l->res = valloc(T * HW * 4); l->xn = valloc(T * HW * 2); l->lo = valloc(T * LO * 2); l->x = valloc(T * H * 2);
    l->y1 = valloc(T * QKVZ * 2); l->y2 = valloc(T * KVI * 2); l->y3 = valloc(T * 4 * 4096 * 2); l->out = valloc(T * H * 4);
    l->mid = valloc((ntile + 1) * tile * FF * 2); l->logits8 = valloc(T * ROUTER * 4); l->tok = valloc(T * 32); l->wgt = valloc(T * 32); l->stok = valloc(T * 32); l->swgt = valloc(T * 32);
    l->cnt = valloc(NEXP * 4); gpu_zero(l->cnt, NEXP * 4); l->sg = valloc(T * 4); l->tiles = valloc(ntile * sizeof(Tile)); l->ntiles = valloc(16);
    l->score = valloc(rows * MAXPAGES * PAGE * 4); l->list = valloc(rows * LISTN * 4); l->iq = valloc(T * 1024);
    // the n-gram layer runs before y1..y3 are needed, so it borrows them
    l->kv = l->y1; l->gv = l->y3; l->p = l->y3 + T * HW * 2; l->gramv = l->x;
    if (!l->big) l->part = valloc(DECODE_MAX * 2 * CELLPARTS * 2064 * 4);
    l->best = valloc(DECODE_MAX * 64 * TOPN * 8);
    l->logits = valloc((size_t)(l->big ? 1 : DECODE_MAX) * VOCAB * 4);
    return l;
}

static void embed(float *y, int32_t tok) {
    const uint16_t *b = (const uint16_t *)data(embd) + (size_t)tok * H; uint32_t *u = (uint32_t *)y;
    for (int i = 0; i < H; i++) u[i] = (uint32_t)b[i] << 16;
}
static void gram_rows(const int32_t *tok, int p, uint64_t row[16]) {
    enum { EOS = 248044 };
    int64_t c[3]; c[0] = tok[p]; int cut = 0;
    for (int s = 1; s < 3; s++) { int64_t t = cut || p - s < 0 ? EOS : tok[p - s]; if (t == EOS) cut = 1; c[s] = cut ? EOS : t; }
    uint64_t m = (uint64_t)c[0] * ngram.mult[0];
    for (int n = 0; n < 2; n++) { m ^= (uint64_t)c[n + 1] * ngram.mult[n + 1]; for (int g = 0; g < 8; g++) row[n * 8 + g] = m % gram_size[n * 8 + g] + gram_offset[n * 8 + g]; }
}
static const uint8_t *gram_at(uint64_t row) { return grams.map + grams.data + grams.t[0].offset + row * 136; }
#ifdef _WIN32
static void prefetch(const int32_t *tokens, int pos, int n) {
    enum { MAXR = 4096 }; static __declspec(thread) WIN32_MEMORY_RANGE_ENTRY r[MAXR]; int k = 0;
    for (int i = 0; i < n; i++) {
        uint64_t row[16]; gram_rows(tokens, pos + i, row);
        for (int j = 0; j < 16; j++) { r[k].VirtualAddress = (void *)gram_at(row[j]); r[k].NumberOfBytes = 136; k++; }
        if (k == MAXR || i == n - 1) { PrefetchVirtualMemory(GetCurrentProcess(), k, r, 0); k = 0; }
    }
}
// Asking Windows takes about 0.1 ms, so for a few tokens a thread of the pool does it.
typedef struct { int32_t tok[18]; int pos, n; } Ahead;
static void CALLBACK ahead(PTP_CALLBACK_INSTANCE i, void *p) { Ahead *a = p; prefetch(a->tok, a->pos, a->n); free(a); }
void model_prefetch(const int32_t *tokens, int pos, int n) {
    if (n > 16) { prefetch(tokens, pos, n); return; }
    Ahead *a = malloc(sizeof *a); int from = pos < 2 ? 0 : pos - 2; memcpy(a->tok, tokens + from, (pos + n - from) * 4); a->pos = pos - from; a->n = n;
    if (!TrySubmitThreadpoolCallback(ahead, a, NULL)) free(a);
}
#else
// madvise takes one row at a time and may wait for the disk queue, so threads of the pool do it, also for a long prompt.
enum { AHEAD_MAX = 128 };
typedef struct { int pos, n; int32_t tok[AHEAD_MAX + 2]; } Ahead;
static void ahead(void *p) {
    Ahead *a = p;
    for (int i = 0; i < a->n; i++) {
        uint64_t row[16]; gram_rows(a->tok, a->pos + i, row);
        for (int j = 0; j < 16; j++) { uintptr_t at = (uintptr_t)gram_at(row[j]), page = at & ~(uintptr_t)4095; madvise((void *)page, at + 136 - page, MADV_WILLNEED); }
    }
    free(a);
}
void model_prefetch(const int32_t *tokens, int pos, int n) {
    for (int k; n > 0; pos += k, n -= k) {
        k = n < AHEAD_MAX ? n : AHEAD_MAX; int from = pos < 2 ? 0 : pos - 2;
        Ahead *a = malloc(sizeof *a); memcpy(a->tok, tokens + from, (pos + k - from) * 4); a->pos = pos - from; a->n = k; os_task(ahead, a);
    }
}
#endif
typedef struct { const int32_t *tok; int p; uint16_t *out; float *emb; } GramJob;
static struct { GramJob *j; volatile LONG next; int n; } jobs;
static void one_job(GramJob *j) {
    uint64_t row[16]; gram_rows(j->tok, j->p, row); embed(j->emb, j->tok[j->p]);
    for (int k = 0; k < 16; k++) {
        const uint8_t *b = gram_at(row[k]);
        for (int q = 0; q < 4; q++, b += 34) { float d = half_f(*(const uint16_t *)b); for (int i = 0; i < 32; i++) j->out[k * 128 + q * 32 + i] = f_half(d * (int8_t)b[2 + i]); }
    }
}
static void gram_jobs(void *ctx) { LONG k; while ((k = InterlockedIncrement(&jobs.next) - 1) < jobs.n) one_job(&jobs.j[k]); }
#ifdef _WIN32
static void CALLBACK gram_job(PTP_CALLBACK_INSTANCE i, void *ctx, PTP_WORK w) { gram_jobs(ctx); }
static void os_together(void (*fn)(void *), void *arg, int helpers) {      // fn is always gram_jobs
    static PTP_WORK work; if (!work) work = CreateThreadpoolWork(gram_job, NULL, NULL);
    for (int i = 0; i < helpers; i++) SubmitThreadpoolWork(work);
    fn(arg); if (helpers) WaitForThreadpoolWorkCallbacks(work, FALSE);
}
#endif

static void begin(Lane *l, const Span *s, int n) {
    int T = 0; l->longest = 0; l->maxblk = 0; l->nruns = n; l->blocks = 0;
    for (int i = 0; i < n; i++) {
        l->runs[i] = (Run){s[i].slot, T, s[i].n, s[i].pos, s[i].base, s[i].commit, {l->blocks, 0}}; l->blocks += (s[i].n + 15) / 16;
        for (int k = 0; k < s[i].n; k++) { l->hdr->rows[T + k][0] = s[i].slot; l->hdr->rows[T + k][1] = s[i].pos + k; }
        T += s[i].n; if (s[i].n > l->longest) l->longest = s[i].n;
        int b = (s[i].pos + s[i].n) >> 2; if (b > l->maxblk) l->maxblk = b;
    }
    if (T > l->max || T < 1) die("step of %d tokens", T);
    l->T = T; memcpy(l->hdr->runs, l->runs, sizeof l->runs);
    int tile = l->big ? BIGTILE : 16, nt = 0; for (int i = 0; i < T; i += tile) l->hdr->stiles[nt++] = (Tile){0, i, T - i < tile ? T - i : tile};
    l->hdr->nstiles = nt;
    gpu_upload_async(l->h, l->hdr, sizeof(Header));
    if (pages_dirty) { gpu_sync(); gpu_upload(page_dev, page_table, sizeof *page_table); pages_dirty = 0; }
}
static void matmul(Lane *l, gpu_kernel const *k, void *w, void *x, void *y, int rows, int T, int xs, int ys, int waves, const char *name) {
    GemmArgs a = {w, (void *)x, y, tab, rows, T, xs, ys}; int nb = l->big ? 64 : 16;
    if (l->big && k != k_f16 && k != k_router && xs <= 4096) RUN(k[1], (rows + 127) / 128, (T + 63) / 64, 256, a, name);
    else RUN(k[l->big], (rows + 15) / 16, (T + nb - 1) / nb, waves * 32, a, name);
}
static void two(Lane *l, Layer *y, int rows, void *w2, int rows2, const char *name, const char *name2) {     // y1 = qkvz . x, y2 = w2 . x
    if (l->big) { matmul(l, y->qkvz.k, y->qkvz.w, l->x, l->y1, rows, l->T, H, rows, 8, name); matmul(l, k_f16, w2, l->x, l->y2, rows2, l->T, H, rows2, 8, name2); return; }
    Gemm2Args a = {{y->qkvz.w, (void *)l->x, l->y1, tab, rows, l->T, H, rows}, {w2, (void *)l->x, l->y2, tab, rows2, l->T, H, rows2}};
    RUN(y->pair, (rows + 15) / 16 + (rows2 + 15) / 16, 1, 256, a, name);
}
static void mix(Lane *l, Mat *down, Mat *up, int rows, int row0, int T) {   // hyper-connection: xn -> x
    int nb = l->big ? 64 : 16;
    matmul(l, down->k, down->w, l->xn + (size_t)row0 * HW * 2, l->lo + (size_t)row0 * LO * 2, rows, T, HW, LO, l->big ? 8 : 32, "hc_down");
    HcUpArgs u = {up->w, (void *)(l->lo + (size_t)row0 * LO * 2), (void *)(l->xn + (size_t)row0 * HW * 2), (void *)(l->x + (size_t)row0 * H * 2), tab, T};
    RUN(up->k[l->big], H / 16, (T + nb - 1) / nb, 128, u, "hc_up");
}
static void post(Lane *l, void *gamma, int mode, int stage) {       // stage: the half layer that comes next
    HcPostArgs a = {(void *)l->res, (void *)l->out, (void *)l->emb_dev, (void *)l->out, (void *)l->y3, (void *)l->lo, gamma, (void *)l->xn, l->T, mode, ticking ? tick : NULL, tick_base + stage}; RUN(k_post, l->T * 4, 1, 256, a, "hc_post");
}
static void save_rows(Lane *l, void *src, void *ring, int cols, int stride, int offset) {
    if (!l->big) return;
    SaveArgs a = {l->h->runs, src, ring, cols, stride, offset, RING}; RUN(k_save, (cols + 255) / 256, 16 * l->nruns, 256, a, "save");
}
static int lending;      // this lane reads a long prompt from the lent blocks
static void one_layer(Lane *l, int il) {
    Layer *y = &layer[il]; int T = l->T, big = l->big;
    void *next = il == MTP ? head_mix[1].gamma : il == LAYERS - 1 || SKIP(il + 1) ? head_mix[0].gamma : layer[il + 1].attn_gamma;
    if (il == 1) {
        GemmArgs g = {ple.kv, (void *)l->gram_dev, l->kv, tab, 10240, T, H, 10240}; RUN(k_f16[big], 640, (T + (big ? 63 : 15)) / (big ? 64 : 16), 256, g, "ple");
        PleArgs a = {l->h->runs, (void *)l->p, ple.nk, ple.nq, ple.nc, ple.conv, ple_ring, (void *)l->kv, (void *)l->res, (void *)l->gv, l->nruns, T};
        RUN(k_gate, l->longest * 4, l->nruns, 256, a, "ple"); RUN(k_conv, l->longest * 4, l->nruns, 256, a, "ple");
        save_rows(l, l->p, ple_ring, HW, HW, 0);
        post(l, y->attn_gamma, 2, il * 2);
    }
    mix(l, &y->attn_down, &y->attn_up, 260, 0, T);
    if (!y->sparse) {
        two(l, y, QKVZ, y->ba, 64, "gdn_in", "gdn_ba");
        GdnArgs a = {l->h->runs, (void *)l->y1, (void *)l->y2, gring[il], gringba[il], gstate[il], y->conv, y->dt, y->a, y->norm, (void *)l->y3, l->nruns};
        if (!big) RUN(k_gdn, 32, l->nruns, 256, a, "gdn");
        else {      // y3: the result, then k, kt, q, v; y2: the gates of every token, then decays and dot products
            size_t B = l->max / 16 + DECODE_MAX; uint16_t *w = (uint16_t *)l->y3 + (size_t)l->max * 4096; float *f = (float *)(l->y2 + (size_t)l->max * 128);
            ScanArgs s = {a.runs, a.x, a.ba, a.ring, a.ringba, a.state, a.conv, a.dt, a.a, a.norm, a.y, w, w + B * 32768, w + B * 65536, w + B * 98304, f, f + B * 1024, l->nruns};
            RUN(k_scan_prep, l->blocks, 16, 256, s, "gdn_prep"); RUN(k_scan_gram, l->blocks, 16, 32, s, "gdn_gram"); RUN(k_scan, 256, l->nruns, 32, s, "gdn"); RUN(k_scan_post, l->blocks, 16, 256, s, "gdn_post");
            save_rows(l, l->y1, gring[il], QKV, QKVZ, 0); save_rows(l, l->y2, gringba[il], 64, 64, 0);
        }
        matmul(l, y->out.k, y->out.w, l->y3, l->out, H, T, 4096, H, big ? 8 : 16, "gdn_out");
    } else {
        int store = big && il == MTP;       // of a prompt the drafter only needs its keys and values
        if (store) matmul(l, k_f16, y->kvi, l->x, l->y2, KVI, T, H, KVI, 8, "qsa_kvi"); else two(l, y, QKV, y->kvi, KVI, "qsa_q", "qsa_kvi");
        int q = y->qsa, pages = (l->maxblk + PAGE - 1) / PAGE;
        QsaArgs a = {l->h->runs, (void *)l->h->rows, page_dev->of, rope, (void *)l->y1, (void *)l->y2, page_dev->at, (uint64_t)q * PAGELAYER, mem[q].raw,
                     y->nq, y->nk, y->niq, y->nik, (void *)l->iq, (void *)l->score, (void *)l->list, (void *)l->y3, (void *)l->part, l->nruns, 0, 0, pages * PAGE, big ? 4 : 1};
        RUN(k_prep, l->longest, l->nruns, 256, a, "qsa_prep");
        save_rows(l, l->y2, mem[q].raw, IXD, KVI, 1024); if (store) return;
        int step = big ? SLICE : T;
        for (int r = 0; r < T; r += step) {
            a.row0 = r; a.nrows = T - r < step ? T - r : step;
            if (l->maxblk > TOPB) RUN(k_score, pages, (a.nrows + a.group - 1) / a.group, 256, a, "qsa_score");
            RUN(k_select, a.nrows, 1, 256, a, "qsa_select");
            if (big) RUN(k_attend, a.nrows * 2, 1, 256, a, "qsa_attend");
            else { RUN(k_attend_part, a.nrows * 2 * CELLPARTS, 1, 256, a, "qsa_attend"); RUN(k_merge, a.nrows * 16, 1, 256, a, "qsa_merge"); }
        }
        matmul(l, y->out.k, y->out.w, l->y3, l->out, H, T, 4096, H, big ? 8 : 16, "qsa_out");
    }
    post(l, y->ffn_gamma, 0, il * 2 + 1);
    mix(l, &y->ffn_down, &y->ffn_up, 260, 0, T);
    matmul(l, k_router, y->router, l->x, l->logits8, ROUTER, T, H, ROUTER, 8, "router");
    if (big) {
        RouteArgs r = {(void *)l->logits8, (void *)l->x, (void *)l->tok, (void *)l->wgt, (void *)l->cnt, (void *)l->sg, T}; RUN(k_route, T, 1, 64, r, "route");
        GroupArgs g = {(void *)l->tok, (void *)l->wgt, (void *)l->cnt, (void *)l->stok, (void *)l->swgt, (void *)l->tiles, (void *)l->ntiles, (uint32_t *)heat + il * NEXP, T, big ? BIGTILE : 16};
        RUN(k_group, 1, 1, 256, g, "group");
    } else { PickArgs c = {(void *)l->logits8, (void *)l->stok, (void *)l->swgt, (void *)l->tiles, (void *)l->ntiles, (uint32_t *)heat + il * NEXP, (void *)l->sg, T}; RUN(k_choose, 1, 1, 512, c, "choose"); }
    int tiles = big ? 256 + T * 8 / BIGTILE : T * 8 < 256 ? T * 8 : 256; if (tiles > T * 8) tiles = T * 8;
    ExpertArgs e = {y->experts, (void *)l->tiles, (void *)l->ntiles, (void *)l->stok, (void *)l->swgt, (void *)l->x, (void *)l->mid, (void *)l->y3, tab, y->up, y->down, 0};
    ExpertArgs s = {y->shared, l->h->stiles, &l->h->nstiles, identity, (void *)l->sg, (void *)l->x, (void *)(l->mid + (big ? 0 : (size_t)tiles * 16 * FF * 2)), (void *)l->out, tab, y->sup, y->sdown, 3};
    if (big) {
        int st = (T + BIGTILE - 1) / BIGTILE; if (lending && il < LAYERS) { e.expert = lent.addr_dev + il * NEXP; gpu_event_await(lent.copied[il]); }
        RUN(y->ein[1], FF / 16, tiles, 512, e, "expert_in"); RUN(y->eout[1], 32, tiles, 256, e, "expert_out");
        RUN(y->sin, FF / 16, st, 512, s, "shared_in"); RUN(y->sout, 32, st, 256, s, "shared_out");
        if (lending && il < LAYERS) gpu_event_mark(lent.used[il]);
    } else { Expert2Args b = {e, s}; RUN(y->ein[0], FF / 16, tiles + 1, 512, b, "expert_in"); RUN(y->eout[0], 32, tiles + 1, 256, b, "expert_out"); }
    post(l, next, 3, il * 2 + 2);
}

void lane_begin(Lane *l, const Span *s, int n) {
    begin(l, s, n);
    static GramJob j[PREFILL_MAX]; int t = 0;
    for (int i = 0; i < n; i++) for (int k = 0; k < s[i].n; k++, t++) j[t] = (GramJob){s[i].tokens, s[i].pos + k, l->gram + (size_t)t * H, l->emb + (size_t)t * H};
    if (t <= 4 * DECODE_MAX) for (int i = 0; i < n; i++) model_prefetch(s[i].tokens, s[i].pos, s[i].n);    // read the rows in parallel
    jobs.j = j; jobs.n = t; jobs.next = 0;
    int helpers = t > 256 ? 24 : t > 4 ? 6 : 0;
    os_together(gram_jobs, NULL, helpers);
    if (!l->big && ahead_groups) {
        tick_base += 1000; ticking = 1; AheadArgs a = {stages, tick, (uint32_t *)tick + 32, tick_base, first_layer * 2, end_layer < LAYERS ? end_layer * 2 : STAGES, ahead_groups};
        gpu_run_beside(k_ahead, ahead_groups, 64, &a, sizeof a);
    }
    post(l, layer[first_layer].attn_gamma, 1, first_layer * 2); ticking = 0;
}
void lane_layers(Lane *l, int from, int to) { ticking = !l->big && ahead_groups; 
    lending = l->big && lent.on; static int queued, first; if (from == 0) queued = first = 0;       // copies run one layer ahead
    for (int i = from; i < to; i++) if (!SKIP(i)) { if (lending) for (; queued <= i + 1 && queued < LAYERS; queued++) lend_copy(queued, first); one_layer(l, i); if (l->big) gpu_flush(); }
    ticking = lending = 0;
}

enum { PARTS = 64 };
static void head(Lane *l, int which, int row0, int rows, int vocab, int k) {
    mix(l, &head_mix[which].down, &head_mix[which].up, LOWRANK, row0, rows);
    GemmArgs a = {output, (void *)(l->x + (size_t)row0 * H * 2), l->logits, tab, vocab, rows, H, VOCAB}; RUN(k_head, (vocab + 15) / 16, 1, 256, a, "head");
    TopkArgs t = {(void *)l->logits, NULL, (void *)l->best, (void *)(l->best + DECODE_MAX * PARTS * TOPN * 4), vocab / PARTS, k, VOCAB}; RUN(k_topk, PARTS, rows, 256, t, "topk");
    TopkArgs u = {(void *)t.val, t.ids, l->ids_dev, l->vals_dev, PARTS * k, k, PARTS * k}; RUN(k_topk, 1, rows, 256, u, "topk");
}
void lane_head(Lane *l, int row0, int rows) { head(l, 0, row0, rows, VOCAB, TOPN); gpu_download_async(seen, heat, NX * 4); }
void lane_results(Lane *l, int row, const uint32_t **ids, const float **vals) { *ids = l->ids + row * TOPN; *vals = l->vals + row * TOPN; }

// ---------------------------------------------------------------- the drafter (one extra layer)
enum { DRAFT_VOCAB = 65536 };       // token ids are ordered by how early they were merged, so the common ones come first
void mtp_begin(Lane *l, const Lane *src, const uint32_t *rows, const Span *s, int n) {
    int T = 0; for (int i = 0; i < n; i++) T += s[i].n;
    for (int i = 0; i < T; i++) l->hdr->from[i] = rows ? rows[i] : i;
    begin(l, s, n);
    int t = 0; for (int i = 0; i < n; i++) for (int k = 0; k < s[i].n; k++, t++) embed(l->emb + (size_t)t * H, s[i].tokens[s[i].pos + k + 1]);
    MtpArgs a = {(void *)l->emb_dev, (void *)src->res, mtp.enorm, mtp.hnorm, (void *)l->y3, l->h->from, l->T};
    RUN(k_mtp_in, l->T, 1, 256, a, "mtp_in");
    matmul(l, mtp.eh.k, mtp.eh.w, l->y3, l->res, H, l->T * HC, 4096, H, l->big ? 8 : 16, "mtp_in");
    post(l, layer[MTP].attn_gamma, 2, 0);
    one_layer(l, MTP);
}
void mtp_run(Lane *l, int row0, int rows) { head(l, 1, row0, rows, DRAFT_VOCAB, TOPN); }

// ---------------------------------------------------------------- saving a chat's running state
enum { STATE1 = 32 * 128 * 128 * 4, RING1 = RING * QKV * 2, RBA1 = RING * 64 * 2, RAW1 = RING * IXD * 2, PLE1 = RING * HW * 2 };
size_t model_state_bytes(void) { return 30ull * (STATE1 + RING1 + RBA1) + QSA_LAYERS * RAW1 + PLE1; }
static void state_copy(int slot, char *p, int save) {
#define PART(dev, size) do { char *d = (char *)(dev) + (size_t)slot * (size); if (save) gpu_download_async(p, d, size); else gpu_upload_async(d, p, size); p += (size); } while (0)
    for (int il = 0; il < LAYERS; il++) if (!SKIP(il) && !layer[il].sparse) { PART(gstate[il], STATE1); PART(gring[il], RING1); PART(gringba[il], RBA1); }
    for (int q = 0; q < QSA_LAYERS; q++) if (mem[q].raw) PART(mem[q].raw, RAW1);
    PART(ple_ring, PLE1);
}
void model_save_state(int slot, void *dst) { state_copy(slot, dst, 1); }
void model_load_state(int slot, const void *src) { state_copy(slot, (char *)src, 0); }


// ---------------------------------------------------------------- pages of attention memory
static uint8_t *page_mem(int page) { give_block(page); return block[block_of[page]].at; }
void model_copy_page(int to, int from) { uint8_t *a = page_mem(to), *b = page_mem(from); gpu_copy(a, b, model_page_bytes()); }
void model_save_page(int page, void *h) { gpu_download_async(h, page_mem(page), model_page_bytes()); }
void model_load_page(int page, const void *h) { gpu_upload_async(page_mem(page), h, model_page_bytes()); }
void model_unload(void) { gpu_sync(); gpu_aside_wait(); gpu_free_all(); }

void lane_write_res(Lane *l, int il, const void *src) { gpu_sync(); gpu_upload(l->res, src, (size_t)l->T * HW * 4); post(l, layer[il].attn_gamma, 2, 0); gpu_sync(); }
void lane_read(Lane *l, const char *what, void *dst) {      // tests: residual, x (mixed input), out (last block's output)
    gpu_sync(); size_t T = l->T;
    if (!strcmp(what, "res")) gpu_download(dst, l->res, T * HW * 4);
    else if (!strcmp(what, "x")) gpu_download(dst, l->x, T * H * 2);
    else if (!strcmp(what, "out")) gpu_download(dst, l->out, T * H * 4);
    else if (!strcmp(what, "logits")) gpu_download(dst, l->logits, (size_t)VOCAB * 4);
    else die("lane_read %s", what);
}
int model_check_experts(void) {     // tests: every expert's bytes, where the kernels would read them now, against the file; returns how many differ
    static uint8_t got[4 << 20]; int bad = 0; static const char *nm[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}; gpu_sync();
    static uint64_t at[NX]; gpu_download(at, addr_dev, sizeof at);
    for (int x = 0; x < NX; x++) if (xsize[x / NEXP]) {
        int wrong = 0; size_t o = 0; gpu_download(got, (void *)at[x], xsize[x / NEXP]);
        for (int k = 0; k < 3; k++) { const Tensor *t = findl(x / NEXP, nm[k]); size_t n = t->bytes / NEXP; wrong |= memcmp(got + o, data(t) + n * (x % NEXP), n) != 0; o += n; }
        bad += wrong;
    }
    return bad;
}
