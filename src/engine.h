// Qwen4-35B-A3B on one RX 9070 XT. The engine owns the GPU and one thread; callers submit token lists and get tokens back.
#pragma once
#include <stdint.h>

typedef struct {
    const char *model;      // ...-00001-of-00002.gguf
    const char *ngram;      // ...-ngram-*.gguf
    const char *kernels;    // kernels.hip
    int   ctx_pool;         // tokens of attention memory shared by all chats
    float vram_gib;         // most VRAM the engine may use
    int   draft;            // most built-in drafter guesses per step
    int   verbose;
    float shelf_gib;        // most disk space for chats that left the card
} eng_cfg;

typedef struct {
    float    temp;          // 0 = greedy
    float    top_p, min_p;
    int      top_k;         // at most 64
    uint64_t seed;          // 0 = random
    int      max_tokens;    // <= 0: until the context is full
    const int32_t *stop;    // token ids that end the reply (copied)
    int      n_stop;
} eng_sampling;

typedef enum { ENG_TOKEN, ENG_STOP, ENG_LENGTH, ENG_CANCELLED, ENG_ERROR } eng_event;

typedef struct {
    int    prompt_tokens, cached_tokens, output_tokens, drafted, accepted;
    int    timed_tokens;    // sampled during decode_s: all but the first token, which comes with the end of the prompt
    double queue_s, prompt_s, decode_s;
} eng_stats;

enum { ENG_GUESSES = 11 };  // most guesses in one step
typedef struct {            // totals since the start, for /metrics
    uint64_t prompt_tokens, cached_tokens, output_tokens, timed_tokens;     // read, not read because they were saved, written, see eng_stats
    double   prompt_s, output_s;            // time with a prompt in the works (once for chats read together); sum of the replies' decode_s
    uint64_t passes, busy, longest;         // runs of the model: writing steps and prompt chunks; chats with a place, summed over them; most tokens in one chat
    uint64_t preempted, preempted_tokens;   // chats sent back to the queue for lack of chat memory, and what they have to read again
    uint64_t drafts, drafted, accepted, accepted_at[ENG_GUESSES];           // steps with guesses, guesses, right ones, the same by position
    uint64_t saves, saved_bytes, loads, loaded_bytes, evicted, stored, stored_bytes;   // chats on the shelf; the last two are what is there now
    double   save_s, load_s;
    uint64_t steps, swapped, vram; double step_s;       // writing steps and their time, experts swapped, bytes of VRAM held now
    int      max_ctx;                       // longest prompt + reply one chat may have
    double   prompt_rate, output_rate;      // tokens/s since the last eng_measure
    int      active, waiting, paused;       // chats with a place and without, now
} eng_metrics;

// Called on the engine's thread, so it must return quickly. ENG_TOKEN carries a token (stop tokens are not sent) and the
// stats so far. Every other event is the last one for that request, with the final stats.
typedef void (*eng_cb)(void *user, eng_event ev, int32_t token, const eng_stats *stats);

int  eng_open(const eng_cfg *cfg);                       // 0 = ok, message on stderr otherwise
int  eng_max_ctx(void);                                  // longest prompt + reply one chat may have
int  eng_submit(const int32_t *tokens, int n, const eng_sampling *s, eng_cb cb, void *user);  // request id > 0, or 0 if refused
void eng_cancel(int id);                                 // any thread; the request still gets its last event
int  eng_pause(void);                                    // stop replies, save chats, free the GPU and RAM (0 = ok)
int  eng_resume(void);
int  eng_paused(void);
void eng_status(char *json, int cap);                    // small JSON object for /health
void eng_measure(eng_metrics *m);                        // any thread, never waits for the GPU; starts a new period for the two rates
void eng_close(void);
