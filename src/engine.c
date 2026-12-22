// Runs the chats. One thread owns the GPU and repeats: one shared writing step for every chat that is replying, then a slice
// of prompt reading. All replying chats share a step, so the weights are read once for all of them; a long prompt is read a
// few layers at a time between steps, so nobody freezes.
//
// Guess and check: a chat may bring guesses along (from the built-in drafter, or copied from earlier in its own text). The
// model scores them all in the same step; a guess stands if it equals the token sampled at that place, so guesses never
// change the text, only the speed. Undo is by position: see Run in args.h.
//
// Saved chats: a Snap is a stretch of tokens, its pages of attention memory (shared, counted) and its running state. A new
// request continues from the longest Snap that is a prefix of it.
#include "engine.h"
#include "model.h"
#include "gpu.h"
#include "os.h"
#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { SNAPS = 8, IDLE = 128, SHELF = 64, UNITS = 4096, PAGE_TOK = PAGE * BLK, IM_START = 248045, HASH = 1 << 15, MAXGUESS = RUNMAX - 1 };
_Static_assert((int)MAXGUESS == (int)ENG_GUESSES, "engine.h");
typedef enum { WAITING, READING, WRITING, DONE } Phase;

typedef struct Chat Chat;
struct Chat {
    Chat *next; int id; Phase phase; volatile LONG cancel;
    int slot, *tok, n, cap, prompt;             // known tokens; how many came with the request
    int pos, base;                              // tokens the model has read; tokens in the stored running state
    int page[MAXPAGES], npages, limit;
    int guess, copied, copy_len;                // guesses waiting after tok[n-1]; whether they were copied; how many to copy next time
    int mark[2];                                // positions to save on the way through the prompt
    int seen[HASH];                             // last place + 1 of each 4-token sequence
    int hashed; uint64_t rng, order;
    eng_sampling s; int32_t stop[16]; eng_cb cb; void *user; eng_stats st; double t_in, t_start, t_write;
    int run, row;                               // this step's tokens and first row
    int counted, drafts, right_at[MAXGUESS];    // prompt tokens counted as cached or read; steps with guesses; right guesses by position
};
typedef struct { int *tok, n, page[MAXPAGES], npages; char *state; uint64_t used; } Snap;
typedef struct { int *tok, n, npages, unit[MAXPAGES + 32]; uint64_t used; } Kept;      // a chat on the shelf: units of its pages, then of its running state

static eng_cfg cfg; static char *names[3];
static ModelCfg mcfg; static Lane *writer, *drafter, *reader;
static CRITICAL_SECTION lock; static CONDITION_VARIABLE wake, changed;
static Chat *chats; static int next_id = 1, want_pause, paused, closing, open_state; static HANDLE thread;
static Chat *slots[SLOTS]; static int page_refs[4096], pages_total; static Snap snaps[SNAPS]; static uint64_t tick;
static struct { Span span[DECODE_MAX]; Chat *chat[DECODE_MAX]; int n, layer, T; double t0; } rd;      // the prompt chunk in flight
static double tm[10]; static int tn[10]; static double tlast;
#define TICK(i) do { double t_ = now_s(); tm[i] += t_ - tlast; tn[i]++; tlast = t_; } while (0)
static double step_ms = 8, read_rate = 4000; static uint64_t total_out, total_in, total_steps, total_drafted, total_accepted;

// ---------------------------------------------------------------- numbers for /metrics
// This thread counts in mx and shows the others a copy (under the lock). The meaning of each number is llama.cpp's: a reply counts
// when it ends, prompt tokens when they are read, and only the first time if a chat has to be read again.
static eng_metrics mx, mx_shown; static uint64_t swaps_before; static int unseen; static double unseen_t0, seen_to;    // prompt tokens on the GPU whose time is not counted yet
static void show(void) { mx.swapped = swaps_before + model_swapped(); EnterCriticalSection(&lock); mx_shown = mx; LeaveCriticalSection(&lock); }
static void set_phase(Chat *c, Phase p) { EnterCriticalSection(&lock); c->phase = p; LeaveCriticalSection(&lock); }     // eng_status and eng_measure look at it
static int first_time(Chat *c, int upto) { int e = upto < c->prompt ? upto : c->prompt, k = e - c->counted; if (k <= 0) return 0; c->counted = e; return k; }
static void read_queued(double t0, int n) { if (n && !unseen) unseen_t0 = t0; unseen += n; }
static void read_done(void) {                   // right after gpu_sync()
    if (!unseen) return;
    double t = now_s(), from = rd.n && rd.t0 < unseen_t0 ? rd.t0 : unseen_t0; if (from < seen_to) from = seen_to;      // no moment counts twice
    mx.prompt_tokens += unseen; mx.prompt_s += t - from; seen_to = t; unseen = 0;
}
static void longest(Chat *c) { if (c->pos > (int)mx.longest) mx.longest = c->pos; }
static void pass_done(void) { mx.passes++; for (int i = 0; i < SLOTS; i++) if (slots[i]) { mx.busy++; longest(slots[i]); } show(); }

// ---------------------------------------------------------------- memory of chats
// Chats that lose their place on the card go to the shelf, one file cut into units of a page. It is marked temporary, so
// Windows keeps it in whatever RAM is free and only writes it to the SSD when that RAM is needed for something else.
#define SHELF_FILE "build/shelf.bin"
#define SHELF_LIST "build/shelf.idx"
static Kept shelf[SHELF]; static int unit_refs[UNITS], units_total, page_unit[4096]; static char *xfer;   // page_unit: where a full page is already on the shelf, or -1
static int state_units(void) { return (int)((model_state_bytes() + model_page_bytes() - 1) / model_page_bytes()); }
#ifndef _WIN32
static int shelf_file = -1;
static int shelf_io(int unit, void *p, size_t n, int write) {
    off_t at = (off_t)unit * model_page_bytes();
    for (char *c = p; n;) { ssize_t k = write ? pwrite(shelf_file, c, n, at) : pread(shelf_file, c, n, at); if (k <= 0) return 0; c += k; at += k; n -= k; }
    return 1;
}
static int shelf_file_open(uint64_t *room, uint64_t *old) {       // room: free bytes on the disk; old: bytes the file has already
    struct statvfs v; struct stat s; if (statvfs("build", &v)) return 0;
    shelf_file = open(SHELF_FILE, O_RDWR | O_CREAT | O_CLOEXEC, 0600); if (shelf_file < 0) return 0;
    if (flock(shelf_file, LOCK_EX | LOCK_NB) || fstat(shelf_file, &s)) { close(shelf_file); shelf_file = -1; return 0; }      // another engine uses it
    *room = (uint64_t)v.f_bavail * v.f_frsize; *old = s.st_blocks * 512ull; return 1;
}
#else
static HANDLE shelf_file;
static int shelf_io(int unit, void *p, size_t n, int write) {
    OVERLAPPED o = {0}; uint64_t at = (uint64_t)unit * model_page_bytes(); o.Offset = (DWORD)at; o.OffsetHigh = (DWORD)(at >> 32); DWORD k = 0;
    return (write ? WriteFile(shelf_file, p, (DWORD)n, &k, &o) : ReadFile(shelf_file, p, (DWORD)n, &k, &o)) && k == n;
}
static int shelf_file_open(uint64_t *room, uint64_t *old) {       // room: free bytes on the disk; old: bytes the file has already
    ULARGE_INTEGER r; if (!GetDiskFreeSpaceExA("build", &r, NULL, NULL)) return 0;
    LARGE_INTEGER o = {0}; shelf_file = CreateFileA(SHELF_FILE, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, NULL); if (shelf_file == INVALID_HANDLE_VALUE) return 0;
    GetFileSizeEx(shelf_file, &o); *room = r.QuadPart; *old = o.QuadPart; return 1;
}
#endif
static void unit_drop(int u) { if (!--unit_refs[u]) for (int p = 0; p < pages_total; p++) if (page_unit[p] == u) page_unit[p] = -1; }
static void kept_drop(Kept *k, int units) { for (int i = 0; i < units; i++) unit_drop(k->unit[i]); free(k->tok); k->tok = NULL; k->n = 0; }
static Kept *kept_oldest(void) { Kept *o = NULL; for (Kept *k = shelf; k < shelf + SHELF; k++) if (k->n && (!o || k->used < o->used)) o = k; return o; }
static int unit_new(void) {
    for (;;) {
        for (int i = 0; i < units_total; i++) if (!unit_refs[i]) { unit_refs[i] = 1; return i; }
        Kept *o = kept_oldest(); if (!o) return -1; kept_drop(o, o->npages + state_units()); mx.evicted++;
    }
}
static void shelf_size(void) {
    mx.stored = mx.stored_bytes = 0; for (int i = 0; i < SHELF; i++) mx.stored += shelf[i].n > 0;
    for (int i = 0; i < units_total; i++) if (unit_refs[i]) mx.stored_bytes += model_page_bytes();
}
static void shelve(Snap *s) {
    if (!units_total) return;
    for (Kept *k = shelf; k < shelf + SHELF; k++) if (k->n == s->n && !memcmp(k->tok, s->tok, s->n * 4)) { k->used = s->used; return; }
    Kept *k = NULL; for (int i = 0; i < SHELF; i++) if (!shelf[i].n) { k = &shelf[i]; break; }
    if (!k) { k = kept_oldest(); kept_drop(k, k->npages + state_units()); mx.evicted++; }
    double t0 = now_s(); uint64_t wrote = 0;
    size_t pb = model_page_bytes(), sb = model_state_bytes(); int done = 0, all = s->npages + state_units(), ok = 1; gpu_sync();
    for (; ok && done < all; done++) {
        int i = done - s->npages, whole = i < 0 && (done + 1) * PAGE_TOK <= s->n, u = whole ? page_unit[s->page[done]] : -1;
        if (u >= 0) { unit_refs[u]++; k->unit[done] = u; continue; }
        if ((u = unit_new()) < 0) break;
        k->unit[done] = u;
        if (i < 0) { model_save_page(s->page[done], xfer); gpu_sync(); ok = shelf_io(u, xfer, pb, 1); if (ok && whole) page_unit[s->page[done]] = u; }
        else ok = shelf_io(u, s->state + i * pb, sb - i * pb < pb ? sb - i * pb : pb, 1);
        wrote += i < 0 || sb - i * pb >= pb ? pb : sb - i * pb;
    }
    if (!ok || done < all) { for (int i = 0; i < done; i++) unit_drop(k->unit[i]); shelf_size(); return; }     // the disk or the shelf is full: the chat will be read again
    k->tok = malloc(s->n * 4); memcpy(k->tok, s->tok, s->n * 4); k->n = s->n; k->npages = s->npages; k->used = s->used;
    mx.saves++; mx.saved_bytes += wrote; mx.save_s += now_s() - t0; shelf_size();
}

static void page_drop(int p) { if (!--page_refs[p]) model_free_page(p); }
static void snap_free(Snap *s) { for (int i = 0; i < s->npages; i++) page_drop(s->page[i]); free(s->tok); s->tok = NULL; s->n = s->npages = 0; }
static void snap_drop(Snap *s) { shelve(s); snap_free(s); }
static Snap *snap_oldest(void) { Snap *o = NULL; for (Snap *s = snaps; s < snaps + SNAPS; s++) if (s->n && (!o || s->used < o->used)) o = s; return o; }
// Chats that are not replying may hold IDLE pages of the card. Beyond that, experts have more use for the room.
static Snap *snap_idle(void) {
    int used = 0; for (int i = 0; i < pages_total; i++) used += page_refs[i] > 0; if (used < IDLE) return NULL;
    static uint8_t busy[4096]; memset(busy, 0, sizeof busy); for (int i = 0; i < SLOTS; i++) if (slots[i]) for (int k = 0; k < slots[i]->npages; k++) busy[slots[i]->page[k]] = 1;
    Snap *o = NULL;
    for (Snap *s = snaps; s < snaps + SNAPS; s++) if (s->n && s->used != tick && (!o || s->used < o->used)) { int own = 0; for (int i = 0; i < s->npages; i++) own += !busy[s->page[i]]; if (own * 2 >= s->npages) o = s; }
    return o;
}
static int page_new(void) {
    for (;;) {
        Snap *idle = snap_idle(); if (idle) { snap_drop(idle); continue; }
        for (int i = 0; i < pages_total; i++) if (!page_refs[i]) { page_refs[i] = 1; page_unit[i] = -1; return i; }
        Snap *o = snap_oldest(); if (!o) return -1; snap_drop(o);
    }
}
static Snap *snap_slot(void) { for (int i = 0; i < SNAPS; i++) if (!snaps[i].n) return &snaps[i]; Snap *s = snap_oldest(); snap_drop(s); return s; }
static Snap *unshelve(Kept *k) {                // back onto the card; the copy on the shelf stays, so leaving again is free
    size_t pb = model_page_bytes(), sb = model_state_bytes(); int n = k->n, np = k->npages, units = np + state_units(), ok = 1, got = 0, unit[MAXPAGES + 32];
    memcpy(unit, k->unit, units * 4); for (int i = 0; i < units; i++) unit_refs[unit[i]]++;     // making room may push this entry out
    int *tok = malloc(n * 4); memcpy(tok, k->tok, n * 4); k->used = ++tick; double t0 = now_s();
    Snap *s = snap_slot(); gpu_sync();
    for (; ok && got < np; got++) {
        int p = page_new(); if (p < 0) break;
        s->page[got] = p; ok = shelf_io(unit[got], xfer, pb, 0); model_load_page(p, xfer); gpu_sync(); if (ok && (got + 1) * PAGE_TOK <= n) page_unit[p] = unit[got];
    }
    for (int i = 0; ok && got == np && i < units - np; i++) ok = shelf_io(unit[np + i], s->state + i * pb, sb - i * pb < pb ? sb - i * pb : pb, 0);
    for (int i = 0; i < units; i++) unit_drop(unit[i]);
    s->npages = got; s->tok = tok; if (!ok || got < np) { snap_free(s); return NULL; }
    s->n = n; s->used = ++tick; mx.loads++; mx.loaded_bytes += np * pb + sb; mx.load_s += now_s() - t0; return s;
}
static void chat_release(Chat *c) {
    for (int i = 0; i < c->npages; i++) page_drop(c->page[i]);
    c->npages = 0; if (c->slot >= 0) slots[c->slot] = NULL; c->slot = -1;
}
static void snap_take(Chat *c, int n) {         // the stored running state must be exactly at token n
    if (n < 32 || c->base != n) return;
    for (Snap *s = snaps; s < snaps + SNAPS; s++) if (s->n == n && !memcmp(s->tok, c->tok, n * 4)) { s->used = ++tick; return; }
    Snap *s = snap_slot();
    s->tok = malloc(n * 4); memcpy(s->tok, c->tok, n * 4); s->n = n; s->used = ++tick;
    s->npages = (n + PAGE_TOK - 1) / PAGE_TOK; for (int i = 0; i < s->npages; i++) { s->page[i] = c->page[i]; page_refs[c->page[i]]++; }
    model_save_state(c->slot, s->state);
}
static void chat_restore(Chat *c) {             // start from the longest saved prefix
    Snap *b = NULL;
    for (Snap *s = snaps; s < snaps + SNAPS; s++) if (s->n && s->n < c->n && (!b || s->n > b->n) && !memcmp(s->tok, c->tok, s->n * 4)) b = s;
    Kept *k = NULL; int have = b ? b->n : 0;
    for (Kept *x = shelf; x < shelf + SHELF; x++) if (x->n > have && x->n < c->n && (!k || x->n > k->n) && !memcmp(x->tok, c->tok, x->n * 4)) k = x;
    if (k) { if (b) b->used = ++tick; Snap *s = unshelve(k); if (s) b = s; else if (b && !b->n) b = NULL; }
    c->pos = c->base = 0; if (!b) return;
    b->used = ++tick; int whole = b->n / PAGE_TOK;      // whole pages are shared; the one still being filled is copied
    int spare = -1;
    if (b->n % PAGE_TOK) { page_refs[b->page[whole]]++; int from = b->page[whole]; spare = page_new(); if (spare < 0 || !b->n) { page_refs[from]--; if (spare >= 0) page_refs[spare]--; return; } model_copy_page(spare, from); page_refs[from]--; }
    for (int i = 0; i < whole; i++) { c->page[i] = b->page[i]; page_refs[c->page[i]]++; }
    if (spare >= 0) c->page[whole] = spare;
    c->npages = whole + (spare >= 0); for (int i = 0; i < c->npages; i++) model_set_page(c->slot, i, c->page[i]);
    model_load_state(c->slot, b->state); c->pos = c->base = b->n;
}

// ---------------------------------------------------------------- requests
static void finish(Chat *c, eng_event ev) {
    double t = now_s(); if (unseen) { gpu_sync(); read_done(); } longest(c);
    if (c->slot >= 0) { if (c->phase == WRITING && ev != ENG_ERROR) snap_take(c, c->base); chat_release(c); }
    c->st.output_tokens = c->n - c->prompt; c->st.prompt_tokens = c->prompt;
    if (c->t_write) {
        int n = c->st.output_tokens; c->st.decode_s = t - c->t_write; c->st.timed_tokens = n && ev != ENG_STOP ? n - 1 : n;     // the stop token took its time too
        mx.output_tokens += n; mx.timed_tokens += c->st.timed_tokens; mx.output_s += c->st.decode_s;
        mx.drafts += c->drafts; mx.drafted += c->st.drafted; mx.accepted += c->st.accepted; for (int i = 0; i < MAXGUESS; i++) mx.accepted_at[i] += c->right_at[i];
    }
    show(); set_phase(c, DONE); c->cb(c->user, ev, 0, &c->st);
}
static void push(Chat *c, int t) {
    if (c->n + 32 > c->cap) { c->cap = c->cap * 2 + 1024; c->tok = realloc(c->tok, c->cap * 4); }
    c->tok[c->n++] = t;
}
static void preempt(Chat *c) { mx.preempted++; mx.preempted_tokens += c->pos; longest(c); chat_release(c); set_phase(c, WAITING); c->pos = c->base = c->guess = 0; }     // back to the queue; it re-reads its text later
static int room(Chat *c, int upto) {            // pages for tokens [0, upto); 0: this chat lost its place or ended
    while (c->npages * PAGE_TOK < upto) {
        int p = page_new();
        if (p < 0) {                            // the youngest chat steps back
            Chat *y = NULL; int others = 0;
            for (int i = 0; i < SLOTS; i++) if (slots[i]) { others++; if (!y || slots[i]->order > y->order) y = slots[i]; }
            for (int i = 0; i < rd.n; i++) if (rd.chat[i] == y && y != c) y = c;     // not while its prompt chunk is on the GPU
            if (others == 1) { finish(c, ENG_LENGTH); return 0; }
            preempt(y); if (y == c) return 0; continue;
        }
        c->page[c->npages] = p; model_set_page(c->slot, c->npages++, p);
    }
    return 1;
}

// ---------------------------------------------------------------- sampling
static double rnd(Chat *c) { uint64_t x = c->rng; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; c->rng = x; return (double)((x * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0); }
static int sample(Chat *c, const uint32_t *id, const float *v) {
    int o[TOPN], n = TOPN, best = 0;
    for (int i = 1; i < TOPN; i++) if (v[i] > v[best] || (v[i] == v[best] && id[i] < id[best])) best = i;
    if (c->s.temp <= 0) return id[best];
    for (int i = 0; i < TOPN; i++) { int k = i; while (k && v[o[k - 1]] < v[i]) { o[k] = o[k - 1]; k--; } o[k] = i; }
    if (c->s.top_k > 0 && c->s.top_k < n) n = c->s.top_k;
    double p[TOPN], s = 0; for (int i = 0; i < n; i++) s += p[i] = exp(v[o[i]] - v[o[0]]);
    if (c->s.top_p < 1) { double a = 0; int k = 0; while (k < n && a < c->s.top_p * s) a += p[k++]; n = k ? k : 1; }
    if (c->s.min_p > 0) { int k = 1; while (k < n && p[k] >= c->s.min_p) k++; n = k; }
    s = 0; for (int i = 0; i < n; i++) s += p[i] = exp((v[o[i]] - v[o[0]]) / c->s.temp);
    double r = rnd(c) * s; for (int i = 0; i < n; i++) if ((r -= p[i]) < 0) return id[o[i]];
    return id[o[0]];
}

// ---------------------------------------------------------------- guesses
static uint32_t hash4(const int *t) { uint64_t h = ((uint64_t)(uint32_t)t[0] * 0x9E3779B1u) ^ ((uint64_t)(uint32_t)t[1] * 0x85EBCA77C2B2AE63ull); h ^= ((uint64_t)(uint32_t)t[2] * 0xC2B2AE3D27D4EB4Full) ^ ((uint64_t)(uint32_t)t[3] * 0x165667B19E3779F9ull); return (uint32_t)(h >> 40) & (HASH - 1); }
static int copy_guess(Chat *c, int most) {      // the text after the last earlier place with the same 4 tokens
    if (c->n < 5) return 0;
    for (; c->hashed + 4 < c->n; c->hashed++) c->seen[hash4(c->tok + c->hashed)] = c->hashed + 1;
    int at = c->seen[hash4(c->tok + c->n - 4)] - 1; if (at < 0 || memcmp(c->tok + at, c->tok + c->n - 4, 16)) return 0;
    int k = 0; at += 4; if (most > c->copy_len) most = c->copy_len;
    while (k < most && at + k < c->n) { c->tok[c->n + k] = c->tok[at + k]; k++; }
    return k;
}
static double best_guess(const uint32_t *id, const float *v, int *tok) {
    int b = 0; for (int i = 1; i < TOPN; i++) if (v[i] > v[b]) b = i;
    double s = 0; for (int i = 0; i < TOPN; i++) s += exp(v[i] - v[b]); *tok = id[b]; return 1 / s;
}

// ---------------------------------------------------------------- one shared writing step
static double enough = 0.55;                    // a drafter guess is worth trying above this chance
static int step(void) {
    Chat *in[SLOTS]; int n = 0, T = 0;
    for (int i = 0; i < SLOTS; i++) {
        Chat *c = slots[i]; if (!c) continue;
        if (c->phase == READING) { int reading = 0; for (int k = 0; k < rd.n; k++) reading |= rd.chat[k] == c; if (reading || c->n - c->pos > RUNMAX || c->mark[0] > c->pos || c->mark[1] > c->pos) continue; }
        in[n++] = c;
    }
    if (!n) return 0;
    Span s[SLOTS]; int left = DECODE_MAX - n, m = 0;
    for (int i = 0; i < n; i++) {
        Chat *c = in[i]; int want = c->phase == READING ? c->n - c->pos : 1 + c->guess, share = 1 + left / (n - i);
        if (c->phase == WRITING && c->n + want > c->limit) want = 1;
        if (want > share) want = share;
        if (!room(c, c->pos + want)) continue;
        if (c->slot < 0) continue;
        left -= want - 1; c->run = want; in[m++] = c;
    }
    n = 0; for (int i = 0; i < m; i++) if (in[i]->slot >= 0) in[n++] = in[i];      // someone may have been sent back to the queue
    if (!n) return 1;
    for (int i = 0; i < n; i++) {
        Chat *c = in[i]; c->row = T; if (c->phase == WRITING) c->guess = c->run - 1; else c->guess = 0;
        s[i] = (Span){c->slot, c->pos, c->run, c->base, c->phase == READING || c->run == 1, c->tok}; T += c->run;
    }
    double t0 = now_s(); int alone = !rd.n; tlast = t0;
    lane_begin(writer, s, n); TICK(1); lane_layers(writer, 0, LAYERS); lane_head(writer, 0, T); TICK(2); gpu_sync(); TICK(3); tm[9] += T; tn[9]++;
    if (alone) step_ms += 0.1 * ((now_s() - t0) * 1e3 - step_ms);
    total_steps++; mx.steps++; mx.step_s += tlast - t0; double t1 = tlast;
    int fresh = 0; for (int i = 0; i < n; i++) if (in[i]->phase == READING) fresh += first_time(in[i], in[i]->pos + in[i]->run);
    read_queued(t0, fresh); read_done(); pass_done();

    uint32_t from[DECODE_MAX]; Span d[SLOTS]; Chat *dc[SLOTS]; int nd = 0, rows = 0;
    for (int i = 0; i < n; i++) {
        Chat *c = in[i]; int first = c->pos, used = 0, g = c->guess; eng_event end = ENG_TOKEN;
        if (c->phase == READING) {
            used = c->run; c->base = c->pos += used;
            if (c->pos < c->n) { d[nd] = (Span){c->slot, first, used, 0, 0, c->tok}; dc[nd++] = c; for (int k = 0; k < used; k++) from[rows++] = c->row + k; continue; }
            set_phase(c, WRITING); if (!c->t_write) { c->t_write = now_s(); c->st.prompt_s = c->t_write - c->t_start; c->st.prompt_tokens = c->prompt; }     // not again after a preemption
        } else c->base = c->run == 1 ? c->pos + 1 : c->pos;
        int r = first == c->pos ? 0 : c->run - 1;           // the first row to sample from
        int guesses[RUNMAX]; for (int k = 0; k < g; k++) guesses[k] = c->tok[c->n + k];
        for (int k = 0;; k++, r++) {
            const uint32_t *id; const float *v; lane_results(writer, c->row + r, &id, &v);
            int t = sample(c, id, v);
            for (int j = 0; j < c->s.n_stop; j++) if (c->stop[j] == t) end = ENG_STOP;
            if (end == ENG_STOP) { used = r + 1; break; }
            push(c, t); used = r + 1; total_out++;
            c->st.output_tokens = c->n - c->prompt; c->st.timed_tokens = c->st.output_tokens - 1; c->st.decode_s = t1 > c->t_write ? t1 - c->t_write : 0;
            c->cb(c->user, ENG_TOKEN, t, &c->st);
            if ((c->s.max_tokens > 0 && c->n - c->prompt >= c->s.max_tokens) || c->n >= c->limit) { end = ENG_LENGTH; break; }
            if (k >= g || guesses[k] != t) break;
        }
        c->pos = first + used;
        if (g) {
            int ok = used - 1; c->st.drafted += g; c->st.accepted += ok; total_drafted += g; total_accepted += ok;
            c->drafts++; for (int k = 0; k < ok; k++) c->right_at[k]++;
            if (c->copied) c->copy_len = ok == g ? (c->copy_len * 2 > MAXGUESS ? MAXGUESS : c->copy_len * 2) : ok < 2 ? 2 : ok;
        }
        c->guess = 0;
        if (end != ENG_TOKEN) { finish(c, end); continue; }
        model_prefetch(c->tok, c->n - 1, 1);
        d[nd] = (Span){c->slot, first, used, 0, 0, c->tok}; dc[nd++] = c; for (int k = 0; k < used; k++) from[rows++] = c->row + k;
    }
    if (!nd) return 1;
    int most = DECODE_MAX / n - 1; if (most > MAXGUESS) most = MAXGUESS;
    if (!cfg.draft) { for (int i = 0; i < nd; i++) if (dc[i]->phase == WRITING) { dc[i]->guess = copy_guess(dc[i], most); dc[i]->copied = 1; } return 1; }
    // the drafter reads the new tokens too (always, to stay in step), then guesses one token at a time
    TICK(4); mtp_begin(drafter, writer, from, d, nd); gpu_flush(); TICK(5); model_swap(T); TICK(6);       // while the drafter runs: its experts never move
    int ask = 0;
    for (int i = 0; i < nd; i++) { Chat *c = dc[i]; if (c->phase != WRITING) continue; c->guess = copy_guess(c, most); c->copied = c->guess > 0; if (!c->copied && most) ask++; if (c->guess) model_prefetch(c->tok, c->n, c->guess); }
    int depth = cfg.draft < most ? cfg.draft : most;
    for (int level = 0; level < depth && ask; level++) {
        int T2 = 0; for (int i = 0; i < nd; i++) T2 += d[i].n;
        mtp_run(drafter, 0, T2); gpu_sync(); TICK(7);
        int k = 0, row = 0; Span e[SLOTS]; Chat *ec[SLOTS]; uint32_t f[SLOTS];
        for (int i = 0; i < nd; row += d[i].n, i++) {
            Chat *c = dc[i]; if (c->phase != WRITING || c->copied) continue;
            const uint32_t *id; const float *v; int t; lane_results(drafter, row + d[i].n - 1, &id, &v);
            if (best_guess(id, v, &t) < enough) continue;
            c->tok[c->n + c->guess++] = t; model_prefetch(c->tok, c->n + c->guess - 1, 1);
            f[k] = row + d[i].n - 1; ec[k] = c; e[k++] = (Span){c->slot, c->n - 1 + level, 1, 0, 0, c->tok};
        }
        if (!k || level + 1 == depth) break;
        for (int i = 0, m2 = k; i < m2; i++) if (e[i].pos >= ec[i]->npages * PAGE_TOK) k = 0;
        if (!k) break;
        mtp_begin(drafter, drafter, f, e, k); TICK(8); memcpy(d, e, sizeof e); memcpy(dc, ec, sizeof ec); nd = k;
    }
    return 1;
}

// ---------------------------------------------------------------- prompt reading
static int by_left(const void *a, const void *b) { const Chat *x = *(Chat *const *)a, *y = *(Chat *const *)b; int p = x->n - x->pos, q = y->n - y->pos; return p < q ? -1 : p > q; }
static int next_stop(Chat *c) { int e = c->n - 1; for (int i = 0; i < 2; i++) if (c->mark[i] > c->pos && c->mark[i] < e) e = c->mark[i]; return e; }
static void read_start(void) {
    Chat *r[SLOTS]; int n = 0, T = 0;
    for (int i = 0; i < SLOTS; i++) if (slots[i] && slots[i]->phase == READING && (slots[i]->n - slots[i]->pos > RUNMAX || slots[i]->mark[0] > slots[i]->pos || slots[i]->mark[1] > slots[i]->pos)) r[n++] = slots[i];
    if (!n) return;
    qsort(r, n, sizeof *r, by_left);            // short prompts first; long ones fill the rest of the chunk
    rd.n = 0;
    for (int i = 0; i < n && T < PREFILL_MAX; i++) {
        Chat *c = r[i]; int e = next_stop(c), k = e - c->pos; if (k > PREFILL_MAX - T) k = PREFILL_MAX - T;
        if (T & 3) break;                       // prompt scoring works on groups of 4 rows of one chat
        if (c->slot < 0 || !room(c, c->pos + k)) continue;
        rd.chat[rd.n] = c; rd.span[rd.n++] = (Span){c->slot, c->pos, k, c->base, 1, c->tok}; T += k;
    }
    for (int i = 0; i < rd.n; i++) if (rd.chat[i]->slot < 0) { rd.n = 0; return; }     // a chat was sent back: choose again next time
    if (!rd.n) return;
    int writing = 0; for (int i = 0; i < SLOTS; i++) writing += slots[i] && slots[i]->phase == WRITING;
    if (T >= 1024 && !writing) model_borrow();
    gpu_sync(); rd.T = T; rd.layer = 0; rd.t0 = now_s(); lane_begin(reader, rd.span, rd.n);
    for (int i = 0; i < rd.n; i++) { int e = rd.span[i].pos + rd.span[i].n, k = rd.chat[i]->n - e; model_prefetch(rd.chat[i]->tok, e, k > PREFILL_MAX ? PREFILL_MAX : k); }
}
static void read_slice(int writers) {
    if (!rd.n) read_start();
    if (!rd.n) return;
    int k = LAYERS;
    if (writers) { double layer_ms = rd.T * 1e3 / read_rate / LAYERS; k = (int)(2 * step_ms / writers / layer_ms + 0.5); if (k < 1) k = 1; }
    int to = rd.layer + k < LAYERS ? rd.layer + k : LAYERS; lane_layers(reader, rd.layer, to); rd.layer = to;
    if (to < LAYERS) { gpu_flush(); return; }
    if (cfg.draft) mtp_begin(reader, reader, NULL, rd.span, rd.n);
    int fresh = 0;
    for (int i = 0; i < rd.n; i++) {
        Chat *c = rd.chat[i]; c->pos = c->base = rd.span[i].pos + rd.span[i].n; total_in += rd.span[i].n; fresh += first_time(c, c->pos);
        if (c->pos == c->mark[0] || c->pos == c->mark[1]) snap_take(c, c->pos);
    }
    read_queued(rd.t0, fresh);
    if (!writers) { gpu_sync(); read_done(); if (rd.T > 512) read_rate += 0.3 * (rd.T / (now_s() - rd.t0) - read_rate); } else gpu_flush();
    pass_done(); rd.n = 0;
}

// ---------------------------------------------------------------- the engine's thread
static void load(void) {
    model_load(&mcfg); pages_total = model_pages(); writer = lane_new(DECODE_MAX); drafter = lane_new(DECODE_MAX); reader = lane_new(PREFILL_MAX);
    for (int i = 0; i < SNAPS; i++) { void *d; snaps[i].state = gpu_host_alloc(model_state_bytes(), &d); if (!snaps[i].state) die("the system refused to lock RAM for saved chats"); }
    void *d; xfer = gpu_host_alloc(model_page_bytes(), &d); if (!xfer) die("the system refused to lock RAM for moving chats");
    if (cfg.verbose) fprintf(stderr, "ready: %.2f GiB of VRAM, %d tokens of chat memory\n", model_vram() / 1073741824., pages_total * PAGE_TOK);
    mx.vram = model_vram(); mx.max_ctx = eng_max_ctx(); show();
}
static void shelf_open(void) {                  // the list is only on disk while the engine is not running, so a crash can never leave a wrong one
    uint64_t room, old; if (!shelf_file_open(&room, &old)) return;
    size_t pb = model_page_bytes(), sb = model_state_bytes(); for (int i = 0; i < 4096; i++) page_unit[i] = -1;
    uint64_t most = (uint64_t)(cfg.shelf_gib * 1073741824.), third = (room + old) / 3; if (most > third) most = third;
    units_total = (int)(most / pb); if (units_total > UNITS) units_total = UNITS;
    FILE *f = fopen(SHELF_LIST, "rb"); if (!f) return;
    uint64_t head[3]; if (fread(head, sizeof head, 1, f) == 1 && head[0] == 0x3276346e657771ull && head[1] == pb && head[2] == sb) for (Kept *k = shelf; k < shelf + SHELF; k++) {
        int a[2], u; if (fread(a, 4, 2, f) != 2 || a[0] < 1 || a[0] > MAXPAGES * PAGE_TOK || a[1] != (a[0] + PAGE_TOK - 1) / PAGE_TOK) break;
        u = a[1] + state_units(); int *t = malloc(a[0] * 4); int good = fread(&k->used, 8, 1, f) == 1 && fread(k->unit, 4, u, f) == (size_t)u && fread(t, 4, a[0], f) == (size_t)a[0];
        for (int i = 0; good && i < u; i++) if (k->unit[i] < 0 || k->unit[i] >= units_total) good = 0;
        if (!good) { free(t); break; }
        for (int i = 0; i < u; i++) unit_refs[k->unit[i]]++;
        k->tok = t; k->n = a[0]; k->npages = a[1]; if (k->used > tick) tick = k->used;
    }
    fclose(f); remove(SHELF_LIST);
}
static void shelf_list(void) {
    if (!units_total) return;
    FILE *f = fopen(SHELF_LIST, "wb"); if (!f) return;
    uint64_t head[3] = {0x3276346e657771ull, model_page_bytes(), model_state_bytes()}; fwrite(head, sizeof head, 1, f);
    for (Kept *k = shelf; k < shelf + SHELF; k++) if (k->n) { fwrite(&k->n, 4, 1, f); fwrite(&k->npages, 4, 1, f); fwrite(&k->used, 8, 1, f); fwrite(k->unit, 4, k->npages + state_units(), f); fwrite(k->tok, 4, k->n, f); }
    int bad = ferror(f); if (fclose(f) || bad) remove(SHELF_LIST);
}
static void tprint(void) { static const char *nm[] = {"rest", "begin", "queue", "wait step", "sample", "mtp begin 1", "swap", "mtp run+wait", "mtp begin n", "rows"}; for (int i = 0; i < 10; i++) if (tn[i]) fprintf(stderr, "%-14s %6d x %7.1f us, per step %7.1f\n", nm[i], tn[i], tm[i] / tn[i] * 1e6, tm[i] / tn[3] * 1e6); }
static void shelve_all(void) { Snap *s; while ((s = snap_oldest())) snap_drop(s); shelf_list(); }

static void admit(void) {                       // waiting chats take free places, oldest first
    for (;;) {
        int slot = 0; while (slot < SLOTS && slots[slot]) slot++;
        if (slot == SLOTS) return;
        Chat *c = NULL; EnterCriticalSection(&lock);
        for (Chat *x = chats; x; x = x->next) if (x->phase == WAITING && !x->cancel && (!c || x->order < c->order)) c = x;
        LeaveCriticalSection(&lock); if (!c) return;
        int need = (c->n + PAGE_TOK - 1) / PAGE_TOK + 1, have = 0, busy = 0;
        for (int i = 0; i < SLOTS; i++) if (slots[i]) { busy++; int left = (slots[i]->phase == READING ? (slots[i]->n + PAGE_TOK - 1) / PAGE_TOK + 1 : slots[i]->npages); have += left; }
        if (busy && have + need > pages_total) return;      // wait until the others leave enough memory
        slots[slot] = c; c->slot = slot; set_phase(c, READING); if (!c->t_start) { c->t_start = now_s(); c->st.queue_s = c->t_start - c->t_in; }
        chat_restore(c); int saved = first_time(c, c->pos); c->st.cached_tokens += saved; mx.cached_tokens += saved;
        // save on the way: after the first message (shared by chats with the same system prompt) and before the reply
        c->mark[0] = c->mark[1] = 0;
        for (int i = c->n - 1; i > c->pos; i--) if (c->tok[i] == IM_START) { c->mark[1] = i; break; }
        for (int i = 256; i < c->n; i++) if (c->tok[i] == IM_START) { if (i > c->pos) c->mark[0] = i; break; }
    }
}
static unsigned __stdcall engine_main(void *arg) {
    (void)arg; load(); shelf_open(); shelf_size(); show();
    EnterCriticalSection(&lock); open_state = 1; WakeAllConditionVariable(&changed); LeaveCriticalSection(&lock);
    for (;;) {
        EnterCriticalSection(&lock);
        for (Chat **p = &chats; *p;) if ((*p)->phase == DONE) { Chat *d = *p; *p = d->next; free(d->tok); free(d); } else p = &(*p)->next;
        while (!closing && (paused ? want_pause : !want_pause && !chats)) SleepConditionVariableCS(&wake, &lock, INFINITE);
        int stop = closing, pause = want_pause; LeaveCriticalSection(&lock);
        if (stop || (pause && !paused)) {
            if (rd.n) { gpu_sync(); rd.n = 0; }
            for (;;) {
                Chat *c; EnterCriticalSection(&lock); for (c = chats; c && c->phase == DONE; c = c->next) { } LeaveCriticalSection(&lock);
                if (!c) break; finish(c, ENG_CANCELLED);
            }
            tprint(); if (!paused) { shelve_all(); model_heat_save(mcfg.heat); model_unload(); mx.vram = 0; show(); }
            EnterCriticalSection(&lock); paused = 1; if (stop) open_state = 0; WakeAllConditionVariable(&changed); LeaveCriticalSection(&lock);
            if (stop) return 0;
            continue;
        }
        if (paused) { swaps_before += model_swapped(); load(); remove(SHELF_LIST); EnterCriticalSection(&lock); paused = 0; WakeAllConditionVariable(&changed); LeaveCriticalSection(&lock); continue; }
        for (int i = 0; i < SLOTS; i++) {
            Chat *c = slots[i]; if (!c || !c->cancel) continue;
            int reading = 0; for (int k = 0; k < rd.n; k++) reading |= rd.chat[k] == c;
            if (!reading) finish(c, ENG_CANCELLED);
        }
        for (;;) { Chat *c; EnterCriticalSection(&lock); for (c = chats; c && !(c->phase == WAITING && c->cancel); c = c->next) { } LeaveCriticalSection(&lock); if (!c) break; finish(c, ENG_CANCELLED); }
        admit();
        int writing = 0; for (int i = 0; i < SLOTS; i++) writing += slots[i] && slots[i]->phase == WRITING;
        if (writing && !rd.n) model_return();
        step();
        int writers = 0; for (int i = 0; i < SLOTS; i++) writers += slots[i] && slots[i]->phase == WRITING;
        read_slice(writers);
    }
}

// ---------------------------------------------------------------- called from other threads
int eng_open(const eng_cfg *c) {
    cfg = *c; const char *src[3] = {c->model, c->ngram, c->kernels}; for (int i = 0; i < 3; i++) names[i] = _strdup(src[i]);
    pages_total = c->ctx_pool / PAGE_TOK; if (pages_total > 4096) pages_total = 4096;
    if (cfg.draft > 4) cfg.draft = 4;
    const char *e = getenv("QWEN4_CUT"); if (getenv("QWEN4_ENOUGH")) enough = atof(getenv("QWEN4_ENOUGH"));
    mcfg = (ModelCfg){names[0], names[1], names[2], "build/heat.bin", pages_total, c->vram_gib, c->verbose, 0, 0, e ? atoi(e) : 0};
    InitializeCriticalSection(&lock); InitializeConditionVariable(&wake); InitializeConditionVariable(&changed);
    thread = (HANDLE)_beginthreadex(NULL, 0, engine_main, NULL, 0, NULL); if (!thread) return 1;
#ifdef _WIN32
    SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);      // Linux wants special rights for this
#endif
    EnterCriticalSection(&lock); while (!open_state) SleepConditionVariableCS(&changed, &lock, INFINITE); LeaveCriticalSection(&lock);
    return 0;
}
int eng_max_ctx(void) { int n = pages_total * PAGE_TOK, m = MAXPAGES * PAGE_TOK; return (n < m ? n : m) - 64; }
int eng_submit(const int32_t *tokens, int n, const eng_sampling *s, eng_cb cb, void *user) {
    if (n < 1 || n >= eng_max_ctx()) return 0;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= VOCAB) return 0;
    Chat *c = calloc(1, sizeof *c); c->cap = n + 1024; c->tok = malloc(c->cap * 4); memcpy(c->tok, tokens, n * 4);
    c->n = c->prompt = n; c->slot = -1; c->s = *s; c->limit = eng_max_ctx(); c->copy_len = 4; c->cb = cb; c->user = user; c->t_in = now_s();
    if (c->s.n_stop > 16) c->s.n_stop = 16;
    memcpy(c->stop, s->stop, c->s.n_stop * 4); c->s.stop = c->stop;
    LARGE_INTEGER q; QueryPerformanceCounter(&q); c->rng = (s->seed ? s->seed : (uint64_t)q.QuadPart) * 0x9E3779B97F4A7C15ull | 1;
    EnterCriticalSection(&lock);
    int id = 0; if (!paused && !want_pause && !closing) { id = c->id = next_id++; c->order = id; c->next = chats; chats = c; WakeAllConditionVariable(&wake); }
    LeaveCriticalSection(&lock); if (!id) { free(c->tok); free(c); }
    return id;
}
void eng_cancel(int id) { EnterCriticalSection(&lock); for (Chat *c = chats; c; c = c->next) if (c->id == id) c->cancel = 1; LeaveCriticalSection(&lock); }
static int set_pause(int on) {
    EnterCriticalSection(&lock); want_pause = on; WakeAllConditionVariable(&wake);
    while (paused != on && !closing) SleepConditionVariableCS(&changed, &lock, INFINITE);
    LeaveCriticalSection(&lock); return 0;
}
int eng_pause(void) { return set_pause(1); }
int eng_resume(void) { return set_pause(0); }
int eng_paused(void) { return paused || want_pause; }
void eng_status(char *j, int cap) {
    int w = 0, a = 0; EnterCriticalSection(&lock); for (Chat *c = chats; c; c = c->next) { w += c->phase == WAITING; a += c->phase == READING || c->phase == WRITING; } LeaveCriticalSection(&lock);
    snprintf(j, cap, "{\"paused\":%s,\"active\":%d,\"waiting\":%d,\"max_context\":%d,\"vram_gib\":%.2f,\"prompt_tokens\":%llu,\"output_tokens\":%llu,\"steps\":%llu,\"guesses\":%llu,\"guesses_right\":%llu,\"step_ms\":%.2f,\"experts_swapped\":%llu}",
             eng_paused() ? "true" : "false", a, w, eng_max_ctx(), paused ? 0.0 : model_vram() / 1073741824., (unsigned long long)total_in, (unsigned long long)total_out, (unsigned long long)total_steps, (unsigned long long)total_drafted, (unsigned long long)total_accepted, step_ms, (unsigned long long)model_swapped());
}
void eng_measure(eng_metrics *m) {
    static eng_metrics last;                    // as of the call before: the rates are for the time between two calls, as in llama.cpp
    EnterCriticalSection(&lock); *m = mx_shown; m->active = m->waiting = 0; m->paused = paused || want_pause;
    for (Chat *c = chats; c; c = c->next) { m->waiting += c->phase == WAITING; m->active += c->phase == READING || c->phase == WRITING; }
    double r = m->prompt_s - last.prompt_s, w = m->output_s - last.output_s;
    m->prompt_rate = r > 0 ? (m->prompt_tokens - last.prompt_tokens) / r : 0; m->output_rate = w > 0 ? (m->timed_tokens - last.timed_tokens) / w : 0;
    last = *m; LeaveCriticalSection(&lock);
}
void eng_close(void) {
    EnterCriticalSection(&lock); closing = 1; WakeAllConditionVariable(&wake); LeaveCriticalSection(&lock);
    WaitForSingleObject(thread, INFINITE);
}
