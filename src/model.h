// The model on the GPU: weights, chat memory, and the forward pass as a list of kernel launches.
#pragma once
#include "args.h"
#include <stdint.h>
#include <stddef.h>

enum { LAYERS = 40, MTP = 40, SLOTS = 6, TOPN = 64, DECODE_MAX = 16, PREFILL_MAX = 2048 };

typedef struct {        // a stretch of one chat's tokens to run
    int slot, pos, n;   // chat memory slot, position of the first token, count
    int base, commit;   // see Run in args.h
    const int32_t *tokens;      // the chat's whole token list, from position 0
} Span;

typedef struct Lane Lane;       // working memory for one step in flight

typedef struct { const char *model, *ngram, *kernels, *heat; int pages; double vram_gib; int verbose, first, end, cut; } ModelCfg;

void  model_load(const ModelCfg *c);
Lane *lane_new(int max_tokens);
void  lane_begin(Lane *l, const Span *spans, int n);            // embeddings in; the tokens' n-gram rows are read from disk here
void  lane_layers(Lane *l, int from, int to);                   // queue layers [from, to)
void  lane_head(Lane *l, int first_row, int rows);              // queue final mix, output layer and top-64 for these rows
void  lane_results(Lane *l, int row, const uint32_t **ids, const float **vals);  // after gpu_sync(): row counts from first_row
void  mtp_begin(Lane *l, const Lane *src, const uint32_t *rows, const Span *spans, int n);   // drafter: token i+1 joins the residual of row i; rows: which rows of src (NULL: all)
void  mtp_run(Lane *l, int first_row, int rows);
void  model_prefetch(const int32_t *tokens, int pos, int n);    // ask Windows to read these tokens' n-gram rows soon
int   model_pages(void);
void  model_set_page(int slot, int index, int page);            // map a chat's page to a page of the pool (applies from the next lane_begin)
void  model_save_state(int slot, void *dst);                    // recurrent state and undo rings to locked RAM (async, needs gpu_sync)
void  model_load_state(int slot, const void *src);
void  model_free_page(int page);                                // its block can hold experts again
void  model_swap(int tokens);                                   // after a writing step: bring in the experts it missed
uint64_t model_swapped(void);
void  model_borrow(void);                                      // before reading a long prompt while nobody writes: lend blocks to copy experts ahead
void  model_return(void);
int   model_check_experts(void);
size_t model_page_bytes(void);
void  model_copy_page(int to, int from);
void  model_save_page(int page, void *locked);
void  model_load_page(int page, const void *locked);
void  model_unload(void);                                       // frees all memory; model_load brings it back
size_t model_state_bytes(void);
void  model_heat_save(const char *path);
void  model_heat(uint32_t *use);                         // [layer][expert] uses since loading
size_t model_vram(void);
void  lane_write_res(Lane *l, int layer, const void *src);  // tests
void  lane_read(Lane *l, const char *what, void *dst);       // tests
extern const char *model_skip;
extern int model_profile;       // 1: time every kernel (slow), print with model_profile_print
void  model_profile_print(void);
