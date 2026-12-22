#include "tok.h"
#include "tok_unicode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include "os.h"

enum { OTHER, LETTER, MARK, NUMBER, SPACE };
enum { HASH_BITS = 19, HASH_SIZE = 1 << HASH_BITS, MAX_CONTROL = 64 };   // 248K tokens and as many merges
enum { GGUF_STRING = 8, GGUF_ARRAY = 9, TYPE_NORMAL = 1, TYPE_CONTROL = 3 };

typedef struct { const char *s; int n; } str;
typedef struct { int32_t left, right, rank, merged; } merge;   // rank -1 = empty slot

static struct {
    int      n;                       // tokens in the vocab
    str     *text;                    // id -> bytes
    uint8_t *control;                 // id -> 1 for control tokens
    int32_t  controls[MAX_CONTROL];
    int      n_controls;
    int32_t  byte_id[256];            // byte -> id of its one-byte token
    merge   *merges;                  // hash table on (left, right)
    uint8_t  cls[0x110000];           // code point -> character class
} T;

// ---- loading ----

typedef struct { const uint8_t *p, *end; int bad; } reader;

static uint64_t rd(reader *r, int size) {
    uint64_t v = 0;
    if (r->end - r->p < size) { r->bad = 1; return 0; }
    memcpy(&v, r->p, size);
    r->p += size;
    return v;
}

static str rd_str(reader *r) {
    uint64_t n = rd(r, 8);
    str s = {(const char *)r->p, (int)n};
    if (r->bad || n > (uint64_t)(r->end - r->p)) { r->bad = 1; return (str){"", 0}; }
    r->p += n;
    return s;
}

static void skip_value(reader *r, uint32_t type) {
    static const uint8_t size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == GGUF_STRING) rd_str(r);
    else if (type == GGUF_ARRAY) {
        uint32_t elem = (uint32_t)rd(r, 4);
        for (uint64_t n = rd(r, 8); n && !r->bad; n--) skip_value(r, elem);
    } else if (type < sizeof size) rd(r, size[type]);
    else r->bad = 1;
}

static uint32_t hash_str(const char *s, int n) {
    uint64_t h = 14695981039346656037u;
    for (int i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211u;
    return (uint32_t)((h * 0x9E3779B97F4A7C15u) >> (64 - HASH_BITS));
}

static uint32_t hash_pair(int32_t a, int32_t b) {
    return (uint32_t)((((uint64_t)(uint32_t)a << 32 | (uint32_t)b) * 0x9E3779B97F4A7C15u) >> (64 - HASH_BITS));
}

static int32_t find_str(const int32_t *table, const str *names, const char *s, int n) {
    for (uint32_t h = hash_str(s, n);; h = (h + 1) % HASH_SIZE) {
        int32_t id = table[h];
        if (id < 0 || (names[id].n == n && !memcmp(names[id].s, s, n))) return id;
    }
}

// The vocab spells every byte as one printable character: itself, or U+0100 and up for the unprintable ones.
static void byte_alphabet(uint8_t to_byte[512]) {
    int next = 256;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        to_byte[printable ? b : next++] = (uint8_t)b;
    }
}

static int load(reader *r) {
    str *names = NULL;
    const uint8_t *types = NULL;
    reader merges = {0};
    uint64_t n_merges = 0, n_types = 0;

    if (rd(r, 4) != 0x46554747) return -1;   // "GGUF"
    rd(r, 4); rd(r, 8);
    for (uint64_t kv = rd(r, 8); kv && !r->bad; kv--) {
        str key = rd_str(r);
        uint32_t type = (uint32_t)rd(r, 4);
        #define IS(k) (key.n == sizeof k - 1 && !memcmp(key.s, k, sizeof k - 1) && type == GGUF_ARRAY)
        if (IS("tokenizer.ggml.tokens")) {
            rd(r, 4);
            T.n = (int)rd(r, 8);
            if (T.n <= 0 || T.n >= HASH_SIZE) return -1;
            names = calloc(T.n, sizeof *names);
            for (int i = 0; i < T.n; i++) names[i] = rd_str(r);
        } else if (IS("tokenizer.ggml.token_type")) {
            rd(r, 4);
            n_types = rd(r, 8);
            types = r->p;
            for (uint64_t i = 0; i < n_types && !r->bad; i++) rd(r, 4);
        } else if (IS("tokenizer.ggml.merges")) {
            rd(r, 4);
            n_merges = rd(r, 8);
            merges = *r;
            for (uint64_t i = 0; i < n_merges && !r->bad; i++) rd_str(r);
        } else skip_value(r, type);
    }
    if (r->bad || !names || n_types != (uint64_t)T.n || !n_merges || n_merges >= HASH_SIZE) return -1;

    int32_t *by_name = malloc(HASH_SIZE * sizeof *by_name);
    memset(by_name, -1, HASH_SIZE * sizeof *by_name);
    size_t total = 0;
    for (int i = 0; i < T.n; i++) {
        uint32_t h = hash_str(names[i].s, names[i].n);
        while (by_name[h] >= 0) h = (h + 1) % HASH_SIZE;
        by_name[h] = i;
        total += names[i].n + 1;
    }

    // Ranks and results of merges
    T.merges = malloc(HASH_SIZE * sizeof *T.merges);
    memset(T.merges, -1, HASH_SIZE * sizeof *T.merges);
    for (int rank = 0; rank < (int)n_merges; rank++) {
        str m = rd_str(&merges);
        char joined[1024];
        const char *space = m.n > 1 ? memchr(m.s + 1, ' ', m.n - 1) : NULL;
        if (!space || m.n > (int)sizeof joined) return -1;
        int nl = (int)(space - m.s), nr = m.n - nl - 1;
        memcpy(joined, m.s, nl);
        memcpy(joined + nl, space + 1, nr);
        merge e = {find_str(by_name, names, m.s, nl), find_str(by_name, names, space + 1, nr), rank,
                   find_str(by_name, names, joined, nl + nr)};
        if (e.left < 0 || e.right < 0 || e.merged < 0) return -1;
        uint32_t h = hash_pair(e.left, e.right);
        while (T.merges[h].rank >= 0) h = (h + 1) % HASH_SIZE;
        T.merges[h] = e;
    }

    // The text of each token, as plain bytes
    uint8_t to_byte[512];
    byte_alphabet(to_byte);
    T.text = malloc(T.n * sizeof *T.text);
    T.control = calloc(T.n, 1);
    char *out = malloc(total);
    memset(T.byte_id, -1, sizeof T.byte_id);
    for (int i = 0; i < T.n; i++) {
        uint32_t type;
        memcpy(&type, types + 4 * (size_t)i, 4);
        T.text[i].s = out;
        if (type == TYPE_NORMAL) {
            for (const uint8_t *s = (const uint8_t *)names[i].s, *e = s + names[i].n; s < e; s++) {
                int c = *s < 0x80 ? *s : s + 1 < e ? (*s & 0x1F) << 6 | (s[1] & 0x3F) : 512;
                if (*s >= 0x80) s++;
                if (c >= 512) return -1;
                *out++ = (char)to_byte[c];
            }
        } else {
            memcpy(out, names[i].s, names[i].n);
            out += names[i].n;
        }
        T.text[i].n = (int)(out - T.text[i].s);
        *out++ = 0;
        if (type == TYPE_NORMAL && T.text[i].n == 1) T.byte_id[(uint8_t)T.text[i].s[0]] = i;
        if (type == TYPE_CONTROL) {
            if (T.n_controls == MAX_CONTROL) return -1;
            T.control[i] = 1;
            T.controls[T.n_controls++] = i;
        }
    }
    for (int b = 0; b < 256; b++) if (T.byte_id[b] < 0) return -1;

    int runs = sizeof unicode_runs / sizeof *unicode_runs;
    for (int i = 0; i < runs; i++) {
        unsigned from = unicode_runs[i] >> 3, to = i + 1 < runs ? unicode_runs[i + 1] >> 3 : 0x110000;
        memset(T.cls + from, unicode_runs[i] & 7, to - from);
    }
    free(by_name);
    free(names);
    return 0;
}

int tok_open(const char *gguf) {
    int err = -1;
#ifdef _WIN32
    HANDLE f = CreateFileA(gguf, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    HANDLE map = f == INVALID_HANDLE_VALUE ? NULL : CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    const uint8_t *p = map ? MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0) : NULL;
    LARGE_INTEGER size = {0};
    if (p) {
        GetFileSizeEx(f, &size);
        reader r = {p, p + size.QuadPart, 0};
        err = load(&r);
        UnmapViewOfFile(p);
    }
    if (map) CloseHandle(map);
    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
#else
    uint64_t size;
    const uint8_t *p = os_map(gguf, &size);
    if (p) {
        reader r = {p, p + size, 0};
        err = load(&r);
        os_unmap(p, size);
    }
#endif
    if (err) fprintf(stderr, "tok: no usable tokenizer in %s\n", gguf);
    return err;
}

// ---- splitting text into words ----

// Code point at s[i] and its length. A stray byte counts as one character of class OTHER.
static uint32_t code_point(const uint8_t *s, size_t i, size_t n, int *len) {
    uint32_t c = s[i];
    *len = 1;
    if (c < 0x80) return c;
    int k = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (!k || i + k >= n) return 0xFFFD;
    c &= 0x3F >> k;
    for (int j = 1; j <= k; j++) {
        if ((s[i + j] & 0xC0) != 0x80) return 0xFFFD;
        c = c << 6 | (s[i + j] & 0x3F);
    }
    if (c > 0x10FFFF) return 0xFFFD;
    *len = k + 1;
    return c;
}

// Class of the character at s[i], or -1 at the end of the text.
static int class_at(const uint8_t *s, size_t i, size_t n, int *len) {
    *len = 0;
    return i < n ? T.cls[code_point(s, i, n, len)] : -1;
}

// End of the word that starts at s[i]: the first match of
// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static size_t word_end(const uint8_t *s, size_t i, size_t n) {
    int len, len2;
    int cls = class_at(s, i, n, &len);

    if (s[i] == '\'' && i + 1 < n) {
        int a = s[i + 1] | 0x20, b = i + 2 < n ? s[i + 2] | 0x20 : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        if (code_point(s, i + 1, n, &len2) == 0x17F) return i + 1 + len2;   // long s
    }

    if (cls != NUMBER && s[i] != '\r' && s[i] != '\n') {
        int next = class_at(s, i + len, n, &len2);
        if (cls == LETTER || cls == MARK || next == LETTER || next == MARK) {
            i += len;
            while ((cls = class_at(s, i, n, &len)) == LETTER || cls == MARK) i += len;
            return i;
        }
    }
    if (cls == NUMBER) return i + len;

    size_t j = i + (s[i] == ' ');
    if (class_at(s, j, n, &len) == OTHER) {
        do j += len; while (class_at(s, j, n, &len) == OTHER);
        while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
        return j;
    }

    size_t last = i, after_newline = 0;   // start of the last space of the run
    for (j = i; class_at(s, j, n, &len) == SPACE; j += len) {
        last = j;
        if (s[j] == '\r' || s[j] == '\n') after_newline = j + 1;
    }
    if (after_newline) return after_newline;
    return j < n && last > i ? last : j;   // leave one space to the next word
}

// ---- merging bytes into tokens ----

typedef struct { int32_t id, prev, next; } symbol;                // id -1 = merged into its left neighbour
typedef struct { int32_t rank, left, left_id, right_id, merged; } candidate;
typedef struct {
    symbol    *sym;  size_t sym_cap;
    candidate *heap; size_t heap_cap; int heap_n;
    int32_t   *out;  size_t out_cap;  int out_n;
} encoder;

static void reserve(void **p, size_t *cap, size_t need, size_t size) {
    if (need <= *cap) return;
    *cap = need * 2;
    if (!(*p = realloc(*p, *cap * size))) { fprintf(stderr, "tok: out of memory\n"); abort(); }
}

static int before(const candidate *a, const candidate *b) {
    return a->rank != b->rank ? a->rank < b->rank : a->left < b->left;
}

static void push(encoder *e, int32_t left, int32_t right) {
    if (left < 0 || right < 0) return;
    int32_t a = e->sym[left].id, b = e->sym[right].id;
    uint32_t h = hash_pair(a, b);
    while (T.merges[h].rank >= 0 && (T.merges[h].left != a || T.merges[h].right != b)) h = (h + 1) % HASH_SIZE;
    if (T.merges[h].rank < 0) return;
    candidate c = {T.merges[h].rank, left, a, b, T.merges[h].merged};
    int i = e->heap_n++;
    for (; i && before(&c, &e->heap[(i - 1) / 2]); i = (i - 1) / 2) e->heap[i] = e->heap[(i - 1) / 2];
    e->heap[i] = c;
}

static candidate pop(encoder *e) {
    candidate top = e->heap[0], c = e->heap[--e->heap_n];
    int i = 0;
    for (int k; (k = 2 * i + 1) < e->heap_n; i = k) {
        if (k + 1 < e->heap_n && before(&e->heap[k + 1], &e->heap[k])) k++;
        if (!before(&e->heap[k], &c)) break;
        e->heap[i] = e->heap[k];
    }
    e->heap[i] = c;
    return top;
}

static void emit(encoder *e, int32_t id) {
    reserve((void **)&e->out, &e->out_cap, (size_t)e->out_n + 1, sizeof *e->out);
    e->out[e->out_n++] = id;
}

static void encode_word(encoder *e, const uint8_t *s, int n) {
    reserve((void **)&e->sym, &e->sym_cap, n, sizeof *e->sym);
    reserve((void **)&e->heap, &e->heap_cap, 3 * (size_t)n, sizeof *e->heap);   // n-1 pairs, and 2 more per merge
    for (int i = 0; i < n; i++) e->sym[i] = (symbol){T.byte_id[s[i]], i - 1, i + 1 < n ? i + 1 : -1};
    for (int i = 1; i < n; i++) push(e, i - 1, i);
    while (e->heap_n) {
        candidate c = pop(e);
        symbol *left = &e->sym[c.left];
        if (left->id != c.left_id || left->next < 0 || e->sym[left->next].id != c.right_id) continue;   // out of date
        symbol *right = &e->sym[left->next];
        left->id = c.merged;
        left->next = right->next;
        right->id = -1;
        if (left->next >= 0) e->sym[left->next].prev = c.left;
        push(e, left->prev, c.left);
        push(e, c.left, left->next);
    }
    for (int i = 0; i >= 0; i = e->sym[i].next) emit(e, e->sym[i].id);
}

static int32_t control_at(const uint8_t *s, size_t n) {
    for (int k = 0; k < T.n_controls; k++) {
        str t = T.text[T.controls[k]];
        if ((size_t)t.n <= n && !memcmp(s, t.s, t.n)) return T.controls[k];
    }
    return -1;
}

// One piece of text: all from the template (controls = 1) or all from a user or tool.
static void encode_piece(encoder *e, const uint8_t *s, size_t n, int controls) {
    size_t i = 0;
    while (i < n) {
        size_t end = i;            // words must not run into the next control token
        int32_t id = -1;
        while (end < n && !(controls && s[end] == '<' && (id = control_at(s + end, n - end)) >= 0)) end++;
        while (i < end) {
            size_t w = word_end(s, i, end);
            encode_word(e, s + i, (int)(w - i));
            i = w;
        }
        if (id >= 0) {
            emit(e, id);
            i += T.text[id].n;
        }
    }
}

int32_t *tok_encode(const char *text, size_t n, const tok_span *data, int n_data, int *count) {
    encoder e = {0};
    const uint8_t *s = (const uint8_t *)text;
    size_t at = 0;
    reserve((void **)&e.out, &e.out_cap, n / 6 + 16, sizeof *e.out);
    // Like llama.cpp's server, encode every span by itself: no word crosses from template text into data.
    for (int i = 0; i < n_data; i++) {
        encode_piece(&e, s + at, data[i].begin - at, 1);
        encode_piece(&e, s + data[i].begin, data[i].end - data[i].begin, 0);
        at = data[i].end;
    }
    encode_piece(&e, s + at, n - at, 1);
    free(e.sym);
    free(e.heap);
    *count = e.out_n;
    return e.out;
}

const char *tok_bytes(int32_t id, int *len) {
    if (id < 0 || id >= T.n) { *len = 0; return ""; }
    *len = T.text[id].n;
    return T.text[id].s;
}

int tok_is_control(int32_t id) { return id >= 0 && id < T.n && T.control[id]; }

int32_t tok_control(const char *text) {
    for (int k = 0; k < T.n_controls; k++) if (!strcmp(T.text[T.controls[k]].s, text)) return T.controls[k];
    return -1;
}

int tok_vocab_size(void) { return T.n; }
