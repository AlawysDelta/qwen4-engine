// Shared by the C host and the GPU kernels: constants and kernel arguments.
#ifdef GPU
#define P(T) __attribute__((address_space(1))) T *
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
typedef signed char i8; typedef int i32; typedef _Float16 h16;
#else
#pragma once
#include <stdint.h>
#define P(T) T *
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef int8_t i8; typedef int32_t i32; typedef uint16_t h16;
#endif

enum {
    H = 2048, HC = 4, HW = H * HC,          // hidden size, residual streams, width of the residual
    LOWRANK = 256, LO = 272,                // hyper-connection low rank; +4 inject rows, padded to 16
    VOCAB = 248320, NEXP = 256, TOPE = 8, FF = 512,
    ROUTER = 272,                           // 256 experts + the shared expert's gate, padded to 16
    QKV = 8192, QKVZ = 12288,               // linear attention: q 16x128, k 16x128, v 32x128 | z 4096
    HEADS = 16, KVH = 2, HD = 256,          // sparse attention: query heads, key heads, head size
    IXH = 4, IXD = 128, KVI = 1664,         // indexer; KVI = rows of the merged k(512) v(512) ik(128) iq(512)
    BLK = 4, TOPB = 512,                    // the indexer picks 512 blocks of 4 tokens
    RING = 32,                              // rows of undo history kept per chat
    PAGE = 256,                             // blocks per page of attention memory (1024 tokens)
    MAXPAGES = 256,                         // pages one chat can map (256K tokens)
    PAGEK = PAGE * 4 * 512, PAGEKS = PAGE * 4 * 8, PAGEPOOL = PAGE * 256,    // bytes of a layer in a page: k (v is the same), the scales of either, the pooled keys
    PAGELAYER = 2 * PAGEK + 2 * PAGEKS + PAGEPOOL,
    RUNMAX = 12,                            // most tokens of one chat in a guess-and-check step
    CELLPARTS = 6,                          // a writing step spreads the cells of a row over this many workgroups
    LISTN = 514,                            // block list per row: count, then up to 513 entries
};

// A run is a stretch of consecutive tokens of one chat inside a step.
typedef struct {
    u32 slot, row, n, pos;      // chat memory, first row in the batch, tokens, position of the first token
    u32 base;                   // the stored recurrent state covers positions < base; rows base..pos-1 are replayed
    u32 commit;                 // 1: store the state after all n tokens; 0: store it at pos (the n tokens are guesses)
    u32 pad[2];
} Run;

typedef struct { u32 expert, first, n, pad; } Tile;

typedef struct { P(const u8) w; P(const h16) x; P(void) y; P(const h16) tab; u32 rows, T, xs, ys; } GemmArgs;
typedef struct { GemmArgs a, b; } Gemm2Args;   // xs, ys: row strides in elements
typedef struct { P(const u8) w; P(const h16) lo; P(const h16) xn; P(h16) x; P(const h16) tab; u32 T, pad; } HcUpArgs;
typedef struct { P(float) res; P(const float) out; P(const float) emb; P(const h16) shared; P(const h16) parts; P(const h16) lo; P(const float) gamma; P(h16) xn; u32 T, mode; P(u32) tick; u32 at, pad; } HcPostArgs; // mode: 0 add out, 1 start from emb, 2 norm only, 3 add the experts
typedef struct { P(const Run) runs; P(const h16) x; P(const h16) ba; P(h16) ring; P(h16) ringba; P(float) state; P(const float) conv; P(const float) dt; P(const float) a; P(const float) norm; P(h16) y; u32 nruns, pad; } GdnArgs;
typedef struct {     // the same for long runs, 16 tokens at a time; blk = Run.pad[0] + block of the run
    P(const Run) runs; P(const h16) x; P(const h16) ba; P(const h16) ring; P(const h16) ringba; P(float) state; P(const float) conv; P(const float) dt; P(const float) a; P(const float) norm; P(h16) y;
    P(h16) k; P(h16) kt; P(h16) q; P(h16) v;    // k, q: [blk][key head][token][128]; kt: [blk][key head][128][token]; v, later y: [blk][value head][128][token]
    P(float) bd; P(float) gram;                 // [blk][value head][beta, decay][token]; [blk][key head][k.k, k.q][token t][token j]
    u32 nruns, pad;
} ScanArgs;
typedef struct { P(const Run) runs; P(h16) p; P(const float) nk; P(const float) nq; P(const float) nc; P(const float) conv; P(h16) ring; P(const h16) kv; P(float) res; P(h16) gv; u32 nruns, T; } PleArgs;
typedef struct {
    P(const Run) runs; P(const u32) rows; P(const u32) pages; P(const float) rope;   // rows: [slot, position] of every batch row; rope: [2][512][32][cos,sin]: high then low part of the position
    P(h16) q; P(const h16) kvi;                                     // q is normalised and rotated in place
    P(const u64) at; u64 off; P(h16) raw;                           // at: address of every page; off: where this layer's part starts in a page: k, v, their scales, pooled indexer keys
    P(const float) nq; P(const float) nk; P(const float) niq; P(const float) nik; P(h16) iq;
    P(float) score; P(u32) list; P(h16) y; P(float) part;           // part: [row][key head][part][8 heads x 256 sums, 8 maxima, 8 weight sums]
    u32 nruns, row0, nrows, nblk, group, pad;                       // the slice of rows being attended, the score stride, rows of one chat per score group
} QsaArgs;
typedef struct { P(const float) logits; P(const h16) x; P(u32) tok; P(float) wgt; P(u32) cnt; P(float) sg; u32 T, pad; } RouteArgs;
typedef struct { P(const float) logits; P(u32) stok; P(float) swgt; P(Tile) tiles; P(u32) ntiles; P(u32) heat; P(float) sg; u32 T, pad; } PickArgs;    // route and group in one, for up to 16 tokens
typedef struct { P(const u32) tok; P(const float) wgt; P(u32) cnt; P(u32) stok; P(float) swgt; P(Tile) tiles; P(u32) ntiles; P(u32) heat; u32 T, tile; } GroupArgs;
typedef struct {
    P(const u64) expert; P(const Tile) tiles; P(const u32) ntiles; P(const u32) tok; P(const float) wgt;
    P(const h16) x; P(h16) h; P(h16) out; P(const u32) tab; u64 up, down;     // byte offsets of the up and down matrices in an expert
    u32 shift, pad;                                                          // tok holds token*8 + rank; out is indexed by tok >> shift
} ExpertArgs;
typedef struct { ExpertArgs a, b; } Expert2Args;
typedef struct { P(const float) emb; P(const float) res; P(const float) ne; P(const float) nh; P(h16) y; P(const u32) from; u32 T, pad; } MtpArgs;   // from: the row of res each row continues
typedef struct { P(const Run) runs; P(const h16) src; P(h16) ring; u32 cols, stride, offset, ringrows; } SaveArgs;   // last rows of a run into its undo ring
enum { STAGES = 81, PARTS_AHEAD = 6 };    // half layers: 2 * layer for attention, + 1 for the experts; the last is the output layer
typedef struct { u64 at[PARTS_AHEAD]; u32 bytes[PARTS_AHEAD]; } Stage;
typedef struct { P(const Stage) stages; P(const u32) tick; P(u32) sink; u32 base, first, end, groups; } AheadArgs;
typedef struct { P(const float) x; P(const u32) from; P(u32) ids; P(float) val; u32 n, k, stride, pad; } TopkArgs;    // groups: parts of n values each; from: the ids of x, or none
