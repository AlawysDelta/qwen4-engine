// GPU kernels for Qwen4-35B-A3B on RDNA4 (gfx1201, wave32). Plain clang builtins, no ROCm headers.
//
// Every matrix product uses the matrix cores (16x16x16 half-precision tiles), also when writing one token: the cost of a
// step is reading the weights once, so up to 16 tokens (several chats, guesses) ride along nearly for free.
// A wave multiplies 16 weight rows by 16 tokens over 16 columns per instruction:
//   A lane l = token l%16, columns (l/16)*8..+8;  B lane l = weight row l%16, same columns;  result lane l = row l%16, tokens (l/16)*8..+8

typedef u32 u32u __attribute__((aligned(1))); typedef u16 u16u __attribute__((aligned(1)));
typedef h16 h2 __attribute__((ext_vector_type(2))); typedef h16 h4 __attribute__((ext_vector_type(4))); typedef h16 h8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4))); typedef float f8 __attribute__((ext_vector_type(8)));
typedef u32 u2 __attribute__((ext_vector_type(2))); typedef u32 u4 __attribute__((ext_vector_type(4)));
typedef i8 i8x4 __attribute__((ext_vector_type(4)));
#define G __attribute__((address_space(1)))
#define L3 __attribute__((address_space(3)))
#define DEV static __attribute__((device)) __attribute__((always_inline))
#define KERNEL(max) extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(max,max))) void
#define LDS static __attribute__((shared))
#define UNROLL _Pragma("clang loop unroll(full)")
#define LOCAL(p) ((L3 decltype(+(p)[0]) *)(p))

DEV u32 item() { return __builtin_amdgcn_workitem_id_x(); }
DEV u32 gx() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 gy() { return __builtin_amdgcn_workgroup_id_y(); }
DEV void barrier() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); }
DEV f8 mm(h8 a, h8 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
DEV float sigmoid(float x) { return 1.0f / (1.0f + __builtin_expf(-x)); }
DEV float silu(float x) { return x / (1.0f + __builtin_expf(-x)); }
DEV float other_half(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(u32, x), 0x76543210u, 0xFEDCBA98u, false, false)); }
DEV float rsqrt(float x) { return 1.0f / __builtin_sqrtf(x); }
DEV float fmaxx(float a, float b) { return a > b ? a : b; }
DEV u32 umin(u32 a, u32 b) { return a < b ? a : b; }
template<class T> DEV T atomic_add(G T *p, T v) { return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); }
template<class T> DEV T atomic_add(T *p, T v) { return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP); }

// ---------------------------------------------------------------- weight formats
// weights8<F>(b, s, h, tab): 8 weights starting at column 16*s + 8*h of a 256-column block, times 1/rowscale<F>(b).
// Working in units of the block scale keeps the halves (nearly) exact; the scale is applied to the 32-bit sums.
enum { F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S };
template<int F> DEV constexpr u32 blockbytes() {
    return F == F16 ? 512 : F == Q8_0 ? 272 : F == Q4_K ? 144 : F == Q5_K ? 176 : F == Q6_K ? 210 : F == IQ4_XS ? 136 :
           F == IQ1_M ? 56 : F == IQ2_XXS ? 66 : F == IQ2_XS ? 74 : F == IQ2_S ? 82 : F == IQ3_XXS ? 98 : 110;
}
// tab holds the codebooks, one after another, in words. 8-wide entries: a nibble per value, twice its level (0, 1, 2).
// 4-wide entries: two words with the 4 values as halves. A workgroup copies the book it needs to local memory first:
// 32 lanes looking up 32 different places are slow through the cache and quick there.
template<int F> DEV constexpr u32 book_at() { return F == IQ2_XXS ? 0 : F == IQ2_XS ? 256 : F == IQ2_S ? 768 : F == IQ1_M ? 1792 : F == IQ3_XXS ? 3840 : 4352; }
template<int F> DEV constexpr u32 book_words() { return F == IQ2_XXS ? 256 : F == IQ2_XS ? 512 : F == IQ2_S ? 1024 : F == IQ1_M ? 2048 : F == IQ3_XXS ? 512 : F == IQ3_S ? 1024 : 1; }

DEV u32 rd32(G const u8 *p) { return *(G const u32u *)p; }
DEV u32 rd16(G const u8 *p) { return *(G const u16u *)p; }
DEV float half_at(G const u8 *p) { return (float)*(G const h16 *)p; }
DEV h8 join(h4 a, h4 b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7); }
DEV u32 parity7(u32 s) { return s | ((__builtin_popcount(s) & 1) << 7); }
DEV h4 bytes4(u32 b) { h4 r; UNROLL for (int i = 0; i < 4; i++) r[i] = (h16)(int)(i8)(b >> (8 * i)); return r; }
DEV u32 nibble_book(u32 x) {    // the 16 levels of IQ4: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113
    u32 s = x & 0x07070707u, m = ((x >> 3) & 0x01010101u) * 255u;
    return (__builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, s) & ~m) | (__builtin_amdgcn_perm(0x71594535u, 0x26190D01u, s) & m);
}

template<int F> DEV float rowscale(G const u8 *b) {
    if constexpr (F == F16) return 1.0f;
    else if constexpr (F == Q8_0) return 1.0f / 4096;
    else if constexpr (F == Q4_K || F == Q5_K) return 1.0f / 1024;
    else if constexpr (F == Q6_K) return half_at(b + 208);
    else if constexpr (F == IQ1_M) {
        G const u8 *s = b + 48;
        u32 v = (rd16(s) >> 12) | ((rd16(s + 2) >> 8) & 0xF0) | ((rd16(s + 4) >> 4) & 0xF00) | (rd16(s + 6) & 0xF000);
        return (float)__builtin_bit_cast(h16, (u16)v);
    }
    else if constexpr (F == IQ4_XS || F == IQ3_S) return half_at(b);
    else if constexpr (F == IQ3_XXS) return half_at(b) * 0.25f;
    else return half_at(b) * 0.125f;
}

template<int F> DEV h8 weights8(G const u8 *b, u32 s, u32 h) {
    u32 g = 2 * s + h, ib = s >> 1, l = (s & 1) * 2 + h;     // group of 8, block of 32, group within it
    if constexpr (F == F16) return *(G const h8 *)(b + 16 * g);
    else if constexpr (F == Q8_0) {
        G const u8 *q = b + ib * 34;
        return join(bytes4(rd32(q + 2 + 8 * l)), bytes4(rd32(q + 6 + 8 * l))) * (h16)(half_at(q) * 4096.0f);
    } else if constexpr (F == Q4_K || F == Q5_K) {
        G const u8 *sc = b + 4, *q = b + (F == Q4_K ? 16 : 48) + 32 * (ib >> 1) + 8 * l;
        u32 ls, lm;
        if (ib < 4) { ls = sc[ib] & 63; lm = sc[ib + 4] & 63; }
        else { u32 x = sc[ib + 4]; ls = (x & 15) | ((sc[ib - 4] >> 6) << 4); lm = (x >> 4) | ((sc[ib] >> 6) << 4); }
        u32 lo = (rd32(q) >> (4 * (ib & 1))) & 0x0F0F0F0Fu, hi = (rd32(q + 4) >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
        if constexpr (F == Q5_K) {
            G const u8 *t = b + 16 + 8 * l;
            lo |= ((rd32(t) >> ib) & 0x01010101u) << 4; hi |= ((rd32(t + 4) >> ib) & 0x01010101u) << 4;
        }
        float d = half_at(b) * 1024.0f * (float)ls, m = half_at(b + 2) * 1024.0f * (float)lm;
        return join(bytes4(lo), bytes4(hi)) * (h16)d - (h16)m;
    } else if constexpr (F == Q6_K) {
        u32 n = ib >> 2, k = ib & 3;
        G const u8 *q = b + 64 * n + 32 * (k & 1) + 8 * l, *t = b + 128 + 32 * n + 8 * l;
        u32 lo = ((rd32(q) >> (4 * (k >> 1))) & 0x0F0F0F0Fu) | (((rd32(t) >> (2 * k)) & 0x03030303u) << 4);
        u32 hi = ((rd32(q + 4) >> (4 * (k >> 1))) & 0x0F0F0F0Fu) | (((rd32(t + 4) >> (2 * k)) & 0x03030303u) << 4);
        h16 sc = (h16)(int)(i8)b[192 + 8 * n + 2 * k + (l >> 1)];
        return (join(bytes4(lo), bytes4(hi)) - (h16)32) * sc;
    } else if constexpr (F == IQ4_XS) {
        G const u8 *q = b + 8 + 16 * ib + 8 * h;
        int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((rd16(b + 2) >> (2 * ib)) & 3) << 4);
        u32 sh = 4 * (s & 1);
        return join(bytes4(nibble_book((rd32(q) >> sh) & 0x0F0F0F0Fu)), bytes4(nibble_book((rd32(q + 4) >> sh) & 0x0F0F0F0Fu))) * (h16)(ls - 32);
    }
}

// The IQ formats store indices into codebooks. Loads that depend on each other are slow, so a wave first fetches the indices
// of Q tiles, then the codebook entries of all of them, and only then multiplies.
struct Pick { u32 at, sign; h16 scale; };
template<int F> DEV Pick pick(G const u8 *b, u32 s, u32 h) {
    u32 g = 2 * s + h, ib = s >> 1, l = (s & 1) * 2 + h;
    if constexpr (F == IQ1_M) {
        u32 n = b[32 + (g >> 1)] >> (4 * h), sc = (rd16(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1) + 3 * (l >> 1))) & 7;
        return { (b[g] | ((n & 7) << 8)), n & 8, (h16)(int)(2 * sc + 1) };
    } else if constexpr (F == IQ2_XXS) {
        u32 x = rd32(b + 6 + 8 * ib);
        return { (u32)b[2 + 8 * ib + l], parity7((x >> (7 * l)) & 127), (h16)(int)(2 * (x >> 28) + 1) };
    } else if constexpr (F == IQ2_XS) {
        u32 q = rd16(b + 2 + 2 * g), sc = (b[66 + ib] >> (4 * (l >> 1))) & 15;
        return { (q & 511), parity7(q >> 9), (h16)(int)(2 * sc + 1) };
    } else if constexpr (F == IQ2_S) {
        u32 idx = b[2 + g] | (((u32)b[66 + ib] << (8 - 2 * l)) & 0x300), sc = (b[74 + ib] >> (4 * (l >> 1))) & 15;
        return { idx, b[34 + g], (h16)(int)(2 * sc + 1) };
    } else if constexpr (F == IQ3_XXS) {
        u32 x = rd32(b + 66 + 4 * ib);
        return { (u32)b[2 + 2 * g] | (u32)b[3 + 2 * g] << 16, parity7((x >> (7 * l)) & 127), (h16)(int)(2 * (x >> 28) + 1) };
    } else {
        u32 qh = b[66 + ib], sc = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        u32 i0 = b[2 + 2 * g] | ((qh << (8 - 2 * l)) & 256), i1 = b[3 + 2 * g] | ((qh << (7 - 2 * l)) & 256);
        return { i0 | i1 << 16, b[74 + g], (h16)(int)(2 * sc + 1) };
    }
}
template<int F, int N> DEV void open_book(u32 *lds, G const u32 *tab) {     // N: workgroup size; needs a barrier afterwards
    if constexpr (F >= IQ1_M) UNROLL for (u32 i = 0; i < book_words<F>(); i += N) if (item() + i < book_words<F>()) ((L3 u32 *)lds)[item() + i] = tab[book_at<F>() + item() + i];
}
DEV u32 signs2(u32 v, u32 s, u32 j) {   // put bits 2j and 2j+1 of s into the signs of two halves
    v = (v & ~0x8000u) | ((s << (15 - 2 * j)) & 0x8000u); return (v & ~0x80000000u) | ((s << (30 - 2 * j)) & 0x80000000u);
}
DEV u32 levels2(u32 e, u32 j, u32 hi, u32 lo) { u32 x = e >> (8 * j), t = (x & 15) | ((x & 0xF0) << 12); return __builtin_amdgcn_perm(hi, lo, t | (t << 8) | 0x01000100u); }
// out[q] = weights at column 16*(s+q) + 8*h
template<int F, int Q> DEV void tiles(G const u8 *b, u32 s, u32 h, L3 const u32 *book, h8 *out) {
    if constexpr (F < IQ1_M) { UNROLL for (int q = 0; q < Q; q++) out[q] = weights8<F>(b, s + q, h); }
    else {
        Pick p[Q]; UNROLL for (int q = 0; q < Q; q++) p[q] = pick<F>(b, s + q, h);
        u4 e[Q];
        UNROLL for (int q = 0; q < Q; q++) {
            if constexpr (F == IQ3_XXS || F == IQ3_S) { u2 x = ((L3 const u2 *)book)[p[q].at & 0xFFFF], y = ((L3 const u2 *)book)[p[q].at >> 16]; e[q] = (u4){x.x, x.y, y.x, y.y}; }
            else e[q].x = book[p[q].at];
        }
        UNROLL for (int q = 0; q < Q; q++) {
            u4 v;
            if constexpr (F == IQ1_M) {         // levels -1, 0, 1
                UNROLL for (int j = 0; j < 4; j++) v[j] = levels2(e[q].x, j, 0x00003C00u, 0x0000BC00u);
                out[q] = (__builtin_bit_cast(h8, v) + (p[q].sign ? (h16)-0.125f : (h16)0.125f)) * p[q].scale;
            } else {                            // levels 8, 25, 43
                UNROLL for (int j = 0; j < 4; j++) v[j] = signs2(F == IQ3_XXS || F == IQ3_S ? e[q][j] : levels2(e[q].x, j, 0x00005160u, 0x4E404800u), p[q].sign, j);
                out[q] = __builtin_bit_cast(h8, v) * p[q].scale;
            }
        }
    }
}
template<int NB> DEV constexpr int stage() { return NB == 1 ? 16 : 4; }      // tiles fetched together; 4 token tiles leave fewer registers

// ---------------------------------------------------------------- matrix product
// One workgroup: 16 weight rows, all columns (one wave per 256*S columns), 16*NB tokens. The waves' sums meet in local memory.
template<int NB> DEV void put(float *lds, u32 w, const f8 *c) {
    u32 l = item() & 31;
    UNROLL for (int n = 0; n < NB; n++) ((L3 f8 *)(L3 float *)lds)[(w * NB + n) * 32 + l] = c[n];
}
template<int W, int NB, class FN> DEV void one(L3 float *p, u32 v, FN out) {
    float t = 0; UNROLL for (int w = 0; w < W; w++) t += p[w * 256 * NB + v];
    u32 n = v >> 8, l = (v >> 3) & 31;
    out(l & 15, n * 16 + (l >> 4) * 8 + (v & 7), t);
}
template<int W, int NB, class FN> DEV void reduce(float *lds, FN out) {   // out(row%16, token, sum) for every result
    L3 float *p = (L3 float *)lds;
    if constexpr (W * 32 < 256 * NB) { UNROLL for (u32 v = 0; v < 256 * NB; v += W * 32) one<W, NB>(p, v + item(), out); }
    else if (item() < 256 * NB) one<W, NB>(p, item(), out);
}

// y[t][row] = W[row] . x[t]
template<int F, int W, int S, int NB, class OUT> DEV void gemm(GemmArgs a, float *lds, u32 group) {
    enum { Q = stage<NB>() };
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, row0 = group * 16, t0 = gy() * NB * 16;
    if (row0 >= a.rows || t0 >= a.T) return;
    u32 row = row0 + m < a.rows ? row0 + m : row0;
    G const u8 *b = a.w + (u64)row * (W * S * blockbytes<F>()) + w * S * blockbytes<F>();
    f8 c[NB]; UNROLL for (int n = 0; n < NB; n++) c[n] = 0;
    for (int sb = 0; sb < S; sb++, b += blockbytes<F>()) {
        f8 cc[NB]; UNROLL for (int n = 0; n < NB; n++) cc[n] = 0;
        UNROLL for (u32 s = 0; s < 16; s += Q) {
            h8 bb[Q], aa[Q][NB]; tiles<F, Q>(b, s, h, nullptr, bb);
            UNROLL for (int q = 0; q < Q; q++) UNROLL for (int n = 0; n < NB; n++) {
                u32 t = t0 + n * 16 + m; aa[q][n] = 0;
                if (t < a.T) aa[q][n] = *(G const h8 *)(a.x + (u64)t * a.xs + (w * S + sb) * 256 + (s + q) * 16 + h * 8);
            }
            UNROLL for (int q = 0; q < Q; q++) UNROLL for (int n = 0; n < NB; n++) cc[n] = mm(aa[q][n], bb[q], cc[n]);
        }
        float k = rowscale<F>(b);
        UNROLL for (int n = 0; n < NB; n++) c[n] += cc[n] * k;
    }
    put<NB>(lds, w, c); barrier();
    G OUT *y = (G OUT *)a.y;
    reduce<W, NB>(lds, [&](u32 r, u32 t, float v) __attribute__((device)) {
        if (row0 + r < a.rows && t0 + t < a.T) y[(u64)(t0 + t) * a.ys + row0 + r] = (OUT)v;
    });
}
#define GEMM(name, F, W, S, NB, OUT) KERNEL(W * 32) name(GemmArgs a) { LDS float lds[W * 256 * NB]; gemm<F, W, S, NB, OUT>(a, lds, gx()); }
#define GEMM_COLS(F) \
    GEMM(gemm_##F##_2048_1, F, 8, 1, 1, h16) \
    GEMM(gemm_##F##_4096_1, F, 16, 1, 1, float)
GEMM_COLS(IQ4_XS) GEMM_COLS(Q4_K) GEMM_COLS(Q5_K) GEMM_COLS(Q6_K)
// Two matrices times the same activations in one launch, which saves the wait between launches.
#define GEMM2(F) KERNEL(256) gemm2_##F##_1(Gemm2Args p) { LDS float lds[8 * 256]; u32 g = gx(), n = (p.a.rows + 15) / 16; if (g < n) gemm<F, 8, 1, 1, h16>(p.a, lds, g); else gemm<F16, 8, 1, 1, h16>(p.b, lds, g - n); }
GEMM2(IQ4_XS) GEMM2(Q4_K) GEMM2(Q5_K) GEMM2(Q6_K)
GEMM(gemm_F16_2048_1, F16, 8, 1, 1, h16) GEMM(gemm_F16_2048_4, F16, 8, 1, 4, h16)
GEMM(gemm_F16_8192_1, F16, 32, 1, 1, h16) GEMM(gemm_F16_8192_4, F16, 8, 4, 4, h16)
GEMM(gemm_Q8_0_8192_1, Q8_0, 32, 1, 1, h16) GEMM(gemm_Q8_0_8192_4, Q8_0, 8, 4, 4, h16)
GEMM(gemm_Q4_K_8192_1, Q4_K, 32, 1, 1, h16) GEMM(gemm_Q4_K_8192_4, Q4_K, 8, 4, 4, h16)
GEMM(router_1, F16, 8, 1, 1, float) GEMM(router_4, F16, 8, 1, 4, float)
GEMM(head_1, Q6_K, 8, 1, 1, float)

// The same product for long prompts. Each wave does all columns for its own 16 rows, so nothing has to be summed up. The 8
// waves of a group walk over the same activations side by side and share them in the CU's own cache; that matters because
// here the activations, not the weights, are the bulk of what is read.
enum { WIDE = 4 };      // tiles of 16 tokens per wave
template<int F, int S, class OUT> DEV void wide(GemmArgs a) {
    u32 i = item(), l = i & 31, m = l & 15, h = l >> 4, row0 = (gx() * 8 + (i >> 5)) * 16, t0 = gy() * WIDE * 16;
    if (row0 >= a.rows || t0 >= a.T) return;
    bool on = row0 + m < a.rows; u32 row = on ? row0 + m : row0;
    G const u8 *b = a.w + (u64)row * (S * blockbytes<F>());
    G const h16 *x[WIDE]; bool in[WIDE]; f8 c[WIDE];
    UNROLL for (int n = 0; n < WIDE; n++) { u32 t = t0 + n * 16 + m; in[n] = t < a.T; x[n] = a.x + (u64)(in[n] ? t : t0) * a.xs + h * 8; c[n] = 0; }
    for (int sb = 0; sb < S; sb++, b += blockbytes<F>()) {
        f8 cc[WIDE]; UNROLL for (int n = 0; n < WIDE; n++) cc[n] = 0;
        UNROLL for (u32 s = 0; s < 16; s++) {
            h8 bb[1]; tiles<F, 1>(b, s, h, nullptr, bb);
            UNROLL for (int n = 0; n < WIDE; n++) cc[n] = mm(*(G const h8 *)(x[n] + sb * 256 + s * 16), bb[0], cc[n]);
        }
        float k = rowscale<F>(b); UNROLL for (int n = 0; n < WIDE; n++) c[n] += cc[n] * k;
    }
    G OUT *y = (G OUT *)a.y + (u64)t0 * a.ys + row;
    if (on) UNROLL for (int n = 0; n < WIDE; n++) UNROLL for (int e = 0; e < 8; e++) { u32 t = n * 16 + h * 8 + e; if (t0 + t < a.T) y[(u64)t * a.ys] = (OUT)c[n][e]; }
}
#define WIDES(F) KERNEL(256) wide_##F##_2048(GemmArgs a) { wide<F, 8, h16>(a); } KERNEL(256) wide_##F##_4096(GemmArgs a) { wide<F, 16, float>(a); }
WIDES(IQ4_XS) WIDES(Q4_K) WIDES(Q5_K) WIDES(Q6_K)

// ---------------------------------------------------------------- hyper-connections
// x[t][d] = mean over the 4 streams of xn[t][s][d] * sigmoid(up[s][d] . silu(lo[t] / 4)). One wave per stream.
template<int F, int NB> DEV void hc_up(HcUpArgs a, float *lds) {
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, d0 = gx() * 16, t0 = gy() * NB * 16;
    if (t0 >= a.T) return;
    G const u8 *b = a.w + (u64)(w * H + d0 + m) * blockbytes<F>();
    f8 c[NB]; UNROLL for (int n = 0; n < NB; n++) c[n] = 0;
    UNROLL for (u32 s = 0; s < 16; s++) {
        h8 bb = weights8<F>(b, s, h);
        UNROLL for (int n = 0; n < NB; n++) {
            u32 t = t0 + n * 16 + m; h8 aa = 0;
            if (t < a.T) { aa = *(G const h8 *)(a.lo + (u64)t * LO + s * 16 + h * 8); UNROLL for (int k = 0; k < 8; k++) aa[k] = (h16)silu((float)aa[k] * 0.25f); }
            c[n] = mm(aa, bb, c[n]);
        }
    }
    float k = rowscale<F>(b);
    UNROLL for (int n = 0; n < NB; n++) UNROLL for (int j = 0; j < 8; j++) {
        u32 t = t0 + n * 16 + h * 8 + j;
        c[n][j] = t < a.T ? sigmoid(c[n][j] * k) * (float)a.xn[(u64)t * HW + w * H + d0 + m] * 0.25f : 0.0f;
    }
    put<NB>(lds, w, c); barrier();
    reduce<4, NB>(lds, [&](u32 r, u32 t, float v) __attribute__((device)) { if (t0 + t < a.T) a.x[(u64)(t0 + t) * H + d0 + r] = (h16)v; });
}
#define HCUP(name, F, NB) KERNEL(128) name(HcUpArgs a) { LDS float lds[4 * 256 * NB]; hc_up<F, NB>(a, lds); }
HCUP(hc_up_Q8_0_1, Q8_0, 1) HCUP(hc_up_Q8_0_4, Q8_0, 4) HCUP(hc_up_F16_1, F16, 1) HCUP(hc_up_F16_4, F16, 4) HCUP(hc_up_Q4_K_1, Q4_K, 1) HCUP(hc_up_Q4_K_4, Q4_K, 4)

DEV float sum8(L3 float *p) { f4 a = ((L3 f4 *)p)[0], b = ((L3 f4 *)p)[1]; a += b; return a.x + a.y + a.z + a.w; }
// workgroup sum of one value per item; q: local memory for 288 floats
DEV float group_sum(float v, float *q) {
    u32 i = item(); L3 float *p = (L3 float *)q;
    p[i] = v; barrier();
    if (i < 32) p[256 + i] = sum8(p + i * 8);
    barrier();
    float t = 0; UNROLL for (int k = 0; k < 4; k++) t += sum8(p + 256 + k * 8);
    return t;
}

// residual[t][s] += out[t] * 2 sigmoid(inject[s]), then xn = rms-normalised residual for the next mix. One workgroup per token
// and stream. After the experts, out is the sum of the shared expert and the 8 weighted shares.
KERNEL(256) hc_post(HcPostArgs a) {
    if (a.tick && gx() == 0 && item() == 0) __scoped_atomic_store_n(a.tick, a.at, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    LDS f4 q_[72]; L3 float *q = (L3 float *)(L3 f4 *)q_;
    u32 i = item(), t = gx() >> 2, s = gx() & 3; G float *r = a.res + (u64)t * HW + s * H + i; float v[8], ss = 0;
    float w = 2.0f * sigmoid((float)a.lo[(u64)t * LO + LOWRANK + s] * 0.25f);
    UNROLL for (int k = 0; k < 8; k++) {
        u32 d = i + 256 * k; float o = 0;
        if (a.mode == 1) v[k] = a.emb[(u64)t * H + d];
        else {
            if (a.mode == 0) o = a.out[(u64)t * H + d];
            else if (a.mode == 3) { o = a.shared[(u64)t * H + d]; UNROLL for (int e = 0; e < 8; e++) o += (float)a.parts[((u64)t * 8 + e) * H + d]; }
            v[k] = r[256 * k] + o * w;
        }
        ss += v[k] * v[k];
    }
    if (a.mode != 2) UNROLL for (int k = 0; k < 8; k++) r[256 * k] = v[k];
    q[i] = ss; barrier();
    if (i < 32) q[256 + i] = sum8(q + i * 8);
    barrier();
    float u = 0; UNROLL for (int k = 0; k < 4; k++) u += sum8(q + 256 + k * 8);
    float n = rsqrt(u * (1.0f / H) + 1e-6f);
    UNROLL for (int k = 0; k < 8; k++) a.xn[(u64)t * HW + s * H + i + 256 * k] = (h16)(v[k] * n * a.gamma[s * H + i + 256 * k]);
}

// ---------------------------------------------------------------- linear attention (gated delta net)
// One workgroup per value head, two items per row of its state, 64 floats each in registers (128 did not fit and spilled).
// x of this lane plus x of its neighbour (0 and 1, 2 and 3, ...)
DEV float both(float x) { return x + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(__builtin_bit_cast(u32, x), 1 | 0 << 3 | 3 << 6 | 2 << 9 | 5 << 12 | 4 << 15 | 7 << 18 | 6 << 21)); }
KERNEL(256) gdn(GdnArgs a) {
    LDS f4 kq_[128]; LDS float ob_[256];
    if (gy() >= a.nruns) return;
    L3 f4 *kq = (L3 f4 *)kq_; L3 float *ob = (L3 float *)ob_;
    u32 j = item() >> 1, half = item() & 1, vh = gx(), kh = vh & 15;
    Run r = a.runs[gy()];
    G float *st = a.state + ((u64)(r.slot * 32 + vh) * 128 + j) * 128 + half * 64;
    float m[64];
    if (r.base == 0) { UNROLL for (int k = 0; k < 64; k++) m[k] = 0; }
    else { UNROLL for (int k = 0; k < 16; k++) { f4 v = ((G const f4 *)st)[k]; m[4*k] = v.x; m[4*k+1] = v.y; m[4*k+2] = v.z; m[4*k+3] = v.w; } }
    G h16 *ring = a.ring + (u64)r.slot * RING * QKV; G h16 *rba = a.ringba + (u64)r.slot * RING * 64;
    G const h16 *x = a.x + (u64)r.row * QKVZ, *ba = a.ba + (u64)r.row * 64;
    u32 cq = kh * 128 + j, ck = 2048 + cq, cv = 4096 + vh * 128 + j;
    f4 wq = *(G const f4 *)(a.conv + cq * 4), wk = *(G const f4 *)(a.conv + ck * 4), wv = *(G const f4 *)(a.conv + cv * 4);
    auto raw = [&](u32 p, u32 c) __attribute__((device)) -> float {
        if ((i32)p < 0) return 0.0f;
        return p >= r.pos ? (float)x[(u64)(p - r.pos) * QKVZ + c] : (float)ring[(u64)(p & (RING - 1)) * QKV + c]; };
    float q1 = raw(r.base - 3, cq), q2 = raw(r.base - 2, cq), q3 = raw(r.base - 1, cq);
    float k1 = raw(r.base - 3, ck), k2 = raw(r.base - 2, ck), k3 = raw(r.base - 1, ck);
    float v1 = raw(r.base - 3, cv), v2 = raw(r.base - 2, cv), v3 = raw(r.base - 1, cv);
    float nw = a.norm[j], dt = a.dt[vh], aa = a.a[vh];
    u32 end = r.pos + r.n, par = 0; bool pend = false;
    auto finish = [&](u32 p, L3 float *o) __attribute__((device)) {      // norm and gate of the output of position p
        float ss = 0; UNROLL for (int k = 0; k < 16; k++) { f4 v = ((L3 f4 *)o)[half * 16 + k]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
        u32 t = p - r.pos; ss = both(ss);
        if (!half) a.y[(u64)(r.row + t) * 4096 + vh * 128 + j] = (h16)(o[j] * rsqrt(ss * (1.0f / 128) + 1e-6f) * nw * sigmoid((float)x[(u64)t * QKVZ + QKV + vh * 128 + j]));
    };
    auto store = [&]() __attribute__((device)) { UNROLL for (int k = 0; k < 16; k++) { f4 v; v.x = m[4*k]; v.y = m[4*k+1]; v.z = m[4*k+2]; v.w = m[4*k+3]; ((G f4 *)st)[k] = v; } };
    for (u32 p = r.base; p < end; p++, par ^= 1) {
        if (p == r.pos && !r.commit) store();
        float q4 = raw(p, cq), k4 = raw(p, ck), v4 = raw(p, cv);
        L3 f4 *kv = kq + par * 64; L3 float *o = ob + par * 128;
        if (half) ((L3 float *)kv)[128 + j] = silu(wq.x * q1 + wq.y * q2 + wq.z * q3 + wq.w * q4); else ((L3 float *)kv)[j] = silu(wk.x * k1 + wk.y * k2 + wk.z * k3 + wk.w * k4);
        float v = silu(wv.x * v1 + wv.y * v2 + wv.z * v3 + wv.w * v4);
        q1 = q2; q2 = q3; q3 = q4; k1 = k2; k2 = k3; k3 = k4; v1 = v2; v2 = v3; v3 = v4;
        barrier();
        if (pend) finish(p - 1, ob + (par ^ 1) * 128);
        G const h16 *g = p >= r.pos ? ba + (u64)(p - r.pos) * 64 : (G const h16 *)rba + (u64)(p & (RING - 1)) * 64;
        float beta = sigmoid((float)g[vh]), al = (float)g[32 + vh] + dt;
        float decay = __builtin_expf(__builtin_logf(1.0f + __builtin_expf(al)) * aa);
        float s = 0, kk = 0, qq = 0, y = 0;
        UNROLL for (int k = 0; k < 16; k++) {
            f4 e = kv[half * 16 + k];
            UNROLL for (int c = 0; c < 4; c++) { float z = e[c]; s += m[4*k+c] * z; kk += z * z; }
        }
        s = both(s); kk = both(kk);
        float nk = rsqrt(kk + 1e-6f), dl = (v - s * nk * decay) * beta * nk;
        UNROLL for (int k = 0; k < 16; k++) {
            f4 e = kv[half * 16 + k], f = kv[32 + half * 16 + k];
            UNROLL for (int c = 0; c < 4; c++) { float z = f[c], n = m[4*k+c] * decay + e[c] * dl; m[4*k+c] = n; y += n * z; qq += z * z; }
        }
        y = both(y); qq = both(qq);
        pend = p >= r.pos;
        if (pend && !half) o[j] = y * rsqrt(qq + 1e-6f) * 0.08838834764831845f;
    }
    if (!r.commit && r.n == 0) store();
    barrier();
    if (pend) finish(end - 1, ob + (par ^ 1) * 128);
    if (r.commit) store();
    if (half) return;
    for (u32 p = end - umin(r.n, 16); p < end; p++) {
        G h16 *d = ring + (u64)(p & (RING - 1)) * QKV; G const h16 *e = x + (u64)(p - r.pos) * QKVZ;
        if (vh < 16) { d[cq] = e[cq]; d[ck] = e[ck]; } d[cv] = e[cv];
        if (j < 2) { u32 c = vh + 32 * j; rba[(u64)(p & (RING - 1)) * 64 + c] = ba[(u64)(p - r.pos) * 64 + c]; }
    }
}

// Long runs, 16 tokens at a time. With M the state before the block, d the decays and u the updates,
//   u[t] = beta[t] (v[t] - d[t] M[t-1] k[t]),   M[t] = d[t] M[t-1] + u[t] k[t]',   y[t] = M[t] q[t],
// every product with the state splits into a product with M (a matrix product for all 16 tokens at once) and a short sum over
// the updates of this block, which only needs the dot products k[j].k[t] and k[j].q[t]. The rows of M never meet, so each
// wave runs through the whole prompt with its 16 rows and waits for nobody.
#define C4 __attribute__((address_space(4)))
#define SCAN_RUN(b) Run r; u32 b; { u32 x = gx(), z = 0; while (z + 1 < a.nruns && x >= a.runs[z + 1].pad[0]) z++; r = a.runs[z]; b = x - r.pad[0]; if (b * 16 >= r.n) return; }
DEV void sums32(L3 float *p, L3 float *part) {      // p[32][128] -> part[32][8], to be added up by the reader
    u32 i = item(); float s = 0; UNROLL for (int k = 0; k < 2; k++) s += sum8(p + (i >> 3) * 128 + (i & 7) * 16 + k * 8); part[i] = s;
}
KERNEL(256) scan_prep(ScanArgs a) {         // gx: block, gy: key head. Convolution, silu, normalisation, decays
    LDS f4 l_[1024 + 64]; L3 float *p = (L3 float *)(L3 f4 *)l_, *part = p + 4096;
    SCAN_RUN(b)
    u32 blk = gx(), kh = gy(), i = item(), j = i & 127, w = i >> 7, vh = kh + 16 * w, cq = (w ? 0 : 2048) + kh * 128 + j, cv = 4096 + vh * 128 + j;
    G const h16 *x = a.x + (u64)r.row * QKVZ, *ring = a.ring + (u64)r.slot * RING * QKV;
    float q[19], v[19];
    UNROLL for (int t = 0; t < 19; t++) {
        i32 at = (i32)(b * 16) + t - 3; q[t] = v[t] = 0;
        if (at >= 0) { if (at < (i32)r.n) { q[t] = (float)x[(u64)at * QKVZ + cq]; v[t] = (float)x[(u64)at * QKVZ + cv]; } }
        else if ((i32)r.pos + at >= 0) { G const h16 *o = ring + ((r.pos + at) & (RING - 1)) * QKV; q[t] = (float)o[cq]; v[t] = (float)o[cv]; }
    }
    f4 wq = *(G const f4 *)(a.conv + cq * 4), wv = *(G const f4 *)(a.conv + cv * 4); h16 vo[16];
    UNROLL for (int t = 0; t < 16; t++) {
        bool on = b * 16 + t < r.n;
        q[t] = on ? silu(wq.x * q[t] + wq.y * q[t + 1] + wq.z * q[t + 2] + wq.w * q[t + 3]) : 0.0f;
        vo[t] = on ? (h16)silu(wv.x * v[t] + wv.y * v[t + 1] + wv.z * v[t + 2] + wv.w * v[t + 3]) : (h16)0;
        p[(w * 16 + t) * 128 + j] = q[t] * q[t];
    }
    barrier(); sums32(p, part); barrier();
    G h16 *o = (w ? a.q : a.k) + ((u64)blk * 16 + kh) * 2048, *kt = a.kt + ((u64)blk * 16 + kh) * 2048 + j * 16, *vv = a.v + ((u64)blk * 32 + vh) * 2048 + j * 16;
    UNROLL for (int t = 0; t < 16; t++) {
        h16 e = (h16)(q[t] * rsqrt(sum8(part + (w * 16 + t) * 8) + 1e-6f));
        o[t * 128 + j] = e; if (!w) kt[t] = e; vv[t] = vo[t];
    }
    if (j < 16) {
        u32 t = b * 16 + j; float be = 0, de = 1;
        if (t < r.n) { G const h16 *g = a.ba + (u64)(r.row + t) * 64; be = sigmoid((float)g[vh]); de = __builtin_expf(__builtin_logf(1.0f + __builtin_expf((float)g[32 + vh] + a.dt[vh])) * a.a[vh]); }
        G float *bd = a.bd + ((u64)blk * 32 + vh) * 32; bd[j] = be; bd[16 + j] = de;
    }
}
KERNEL(32) scan_gram(ScanArgs a) {          // gx: block, gy: key head
    SCAN_RUN(b)
    u32 l = item(), m = l & 15, h = l >> 4; u64 at = ((u64)gx() * 16 + gy()) * 2048 + m * 128 + h * 8; h8 k[8], q[8]; f8 g = 0, c = 0;
    UNROLL for (int s = 0; s < 8; s++) { k[s] = *(G const h8 *)(a.k + at + s * 16); q[s] = *(G const h8 *)(a.q + at + s * 16); }
    UNROLL for (int s = 0; s < 8; s++) { g = mm(k[s], k[s], g); c = mm(k[s], q[s], c); }
    G float *o = a.gram + ((u64)gx() * 16 + gy()) * 512 + m * 16 + h * 8; *(G f8 *)o = g; *(G f8 *)(o + 256) = c;
}
KERNEL(32) scan(ScanArgs a) {               // gx: value head * 8 + block of 16 state rows, gy: run
    if (gy() >= a.nruns) return;
    Run r = a.runs[gy()]; u32 l = item(), m = l & 15, h = l >> 4, vh = gx() >> 3, kh = vh & 15, row = (gx() & 7) * 16 + m;
    G f8 *st = (G f8 *)(a.state + ((u64)(r.slot * 32 + vh) * 128 + row) * 128) + h; f8 M[8];
    UNROLL for (int s = 0; s < 8; s++) { M[s] = 0; if (r.pos) M[s] = st[s * 2]; }
    for (u32 b = 0; b * 16 < r.n; b++) {
        u32 blk = r.pad[0] + b; u64 at = ((u64)blk * 16 + kh) * 2048;
        G const h8 *k = (G const h8 *)(a.k + at + m * 128) + h, *q = (G const h8 *)(a.q + at + m * 128) + h, *kt = (G const h8 *)(a.kt + at + m * 16) + h;
        G h8 *vv = (G h8 *)(a.v + ((u64)blk * 32 + vh) * 2048 + row * 16);
        C4 const float *bd = (C4 const float *)(a.bd + ((u64)blk * 32 + vh) * 32), *g = (C4 const float *)(a.gram + ((u64)blk * 16 + kh) * 512);
        h8 kk[8], qq[8], tt[8]; UNROLL for (int s = 0; s < 8; s++) { kk[s] = k[s * 2]; qq[s] = q[s * 2]; tt[s] = kt[s * 16 * 2]; }
        h8 v0 = vv[0], v1 = vv[1]; f8 P = 0, R = 0;
        UNROLL for (int s = 0; s < 8; s++) { h8 mh = __builtin_convertvector(M[s], h8); P = mm(kk[s], mh, P); R = mm(qq[s], mh, R); }
        float pp[16], rr[16], c[16], y[16], D = 1;       // both lanes of a row do the same 16 steps
        UNROLL for (int e = 0; e < 8; e++) { float x = other_half(P[e]), z = other_half(R[e]); pp[e] = h ? x : P[e]; pp[e + 8] = h ? P[e] : x; rr[e] = h ? z : R[e]; rr[e + 8] = h ? R[e] : z; }
        UNROLL for (int t = 0; t < 16; t++) {
            float d = bd[16 + t], be = bd[t], s = 0, o = 0; D *= d;
            UNROLL for (int j = 0; j < t; j++) { c[j] *= d; s += c[j] * g[t * 16 + j]; }
            c[t] = be * ((float)(t < 8 ? v0[t & 7] : v1[t & 7]) - D * pp[t] - s);
            UNROLL for (int j = 0; j <= t; j++) o += c[j] * g[256 + t * 16 + j];
            y[t] = (D * rr[t] + o) * 0.08838834764831845f;
        }
        h8 u, yo; UNROLL for (int e = 0; e < 8; e++) { u[e] = (h16)(h ? c[e + 8] : c[e]); yo[e] = (h16)(h ? y[e + 8] : y[e]); }
        UNROLL for (int s = 0; s < 8; s++) M[s] = mm(tt[s], u, M[s] * D);
        vv[h] = yo;
    }
    UNROLL for (int s = 0; s < 8; s++) st[s * 2] = M[s];
}
KERNEL(256) scan_post(ScanArgs a) {         // gx: block, gy: key head. Normalise and gate the outputs
    LDS f4 l_[1024 + 64]; L3 float *p = (L3 float *)(L3 f4 *)l_, *part = p + 4096;
    SCAN_RUN(b)
    u32 i = item(), j = i & 127, w = i >> 7, vh = gy() + 16 * w; float y[16];
    G const h16 *vv = a.v + ((u64)gx() * 32 + vh) * 2048 + j * 16;
    UNROLL for (int t = 0; t < 16; t++) { y[t] = (float)vv[t]; p[(w * 16 + t) * 128 + j] = y[t] * y[t]; }
    barrier(); sums32(p, part); barrier();
    float nw = a.norm[j];
    UNROLL for (int t = 0; t < 16; t++) if (b * 16 + t < r.n) {
        u64 row = r.row + b * 16 + t; float n = rsqrt(sum8(part + (w * 16 + t) * 8) * (1.0f / 128) + 1e-6f);
        a.y[row * 4096 + vh * 128 + j] = (h16)(y[t] * n * nw * sigmoid((float)a.x[row * QKVZ + QKV + vh * 128 + j]));
    }
}

// ---------------------------------------------------------------- n-gram memory (layer 1)
KERNEL(256) ple_gate(PleArgs a) {
    LDS float q[288];
    if (gy() >= a.nruns) return;
    u32 i = item(), s = gx() & 3, t = gx() >> 2; Run r = a.runs[gy()];
    if (t >= r.n) return;
    u64 at = ((u64)(r.row + t) * HC + s) * H;
    G const h16 *kv = a.kv + (u64)(r.row + t) * 10240;
    float v[8], kk = 0, qq = 0, kq = 0, vv = 0;
    UNROLL for (int n = 0; n < 8; n++) {
        u32 d = i + 256 * n; float k = (float)kv[s * H + d], x = a.res[at + d]; v[n] = (float)kv[HW + d];
        kk += k * k; qq += x * x; vv += v[n] * v[n]; kq += k * a.nk[s * H + d] * x * a.nq[s * H + d];
    }
    kk = group_sum(kk, q); barrier(); qq = group_sum(qq, q); barrier(); vv = group_sum(vv, q); barrier(); kq = group_sum(kq, q);
    float dot = kq * rsqrt(kk * (1.0f / H) + 1e-6f) * rsqrt(qq * (1.0f / H) + 1e-6f) * 0.02209708691207961f;
    float mag = __builtin_sqrtf(fmaxx(__builtin_fabsf(dot), 1e-6f)), g = sigmoid(dot > 0 ? mag : dot < 0 ? -mag : 0.0f);
    float n1 = rsqrt(vv * g * g * (1.0f / H) + 1e-6f) * g;
    u32 p = r.pos + t;
    UNROLL for (int n = 0; n < 8; n++) {
        u32 d = i + 256 * n; h16 e = (h16)(v[n] * n1 * a.nc[s * H + d]);
        a.gv[at + d] = (h16)(v[n] * g); a.p[at + d] = e;
        if (r.n <= RUNMAX) a.ring[((u64)(r.slot * RING + (p & (RING - 1))) * HC + s) * H + d] = e;
    }
}
KERNEL(256) ple_conv(PleArgs a) {
    if (gy() >= a.nruns) return;
    u32 i = item(), s = gx() & 3, t = gx() >> 2; Run r = a.runs[gy()];
    if (t >= r.n) return;
    UNROLL for (int n = 0; n < 8; n++) {
        u32 c = s * H + i + 256 * n; float y = 0;
        UNROLL for (int k = 0; k < 4; k++) {
            i32 p = (i32)(r.pos + t) - 3 * (3 - k); float x = 0;
            if (p >= (i32)r.pos) x = (float)a.p[(u64)(r.row + p - r.pos) * HW + c];
            else if (p >= 0) x = (float)a.ring[(u64)(r.slot * RING + (p & (RING - 1))) * HW + c];
            y += (float)a.conv[c * 4 + k] * x;
        }
        u64 at = (u64)(r.row + t) * HW + c;
        a.res[at] += (float)a.gv[at] + silu(y);
    }
}
KERNEL(256) save_rows(SaveArgs a) {     // the last rows of a long run go to its undo ring
    Run r = a.runs[gy() >> 4]; u32 c = gx() * 256 + item(), k = gy() & 15;
    if (c >= a.cols || k >= umin(r.n, 16)) return;
    u32 p = r.pos + r.n - 1 - k;
    a.ring[(u64)(r.slot * RING + (p & (RING - 1))) * a.cols + c] = a.src[(u64)(r.row + p - r.pos) * a.stride + a.offset + c];
}

// ---------------------------------------------------------------- sparse attention
struct Rot { float c, s; };
DEV Rot rot(G const float *tab, u32 pos, u32 d) {   // angle addition: position = 512*hi + lo
    G const float *a = tab + ((pos >> 9) * 32 + d) * 2, *b = tab + (512 * 32 + (pos & 511) * 32 + d) * 2;
    return { a[0] * b[0] - a[1] * b[1], a[1] * b[0] + a[0] * b[1] };
}
// x: element d of the scaled vector; v: the unscaled vector in local memory. Only the first 64 dimensions turn.
DEV float rope(L3 const float *v, G const float *gam, u32 d, float x, float scale, G const float *tab, u32 pos) {
    if (d >= 64) return x;
    Rot r = rot(tab, pos, d & 31); float o = v[d ^ 32] * gam[d ^ 32] * scale;
    return d < 32 ? x * r.c - o * r.s : x * r.c + o * r.s;
}
// what a layer keeps in a page; blk and cell are numbered over all pages
DEV G i8 *page_at(const QsaArgs &a, u32 page) { return (G i8 *)a.at[page] + a.off; }
DEV G i8 *keys(G i8 *p, u32 cell, u32 h) { return p + ((cell & (PAGE * 4 - 1)) * 2 + h) * 256; }
DEV G i8 *values(G i8 *p, u32 blk, u32 h) { return p + PAGEK + ((blk & (PAGE - 1)) * 2 + h) * 1024; }
DEV G float *kscale(G i8 *p, u32 cell, u32 h) { return (G float *)(p + 2 * PAGEK) + (cell & (PAGE * 4 - 1)) * 2 + h; }
DEV G float *vscale(G i8 *p, u32 cell, u32 h) { return (G float *)(p + 2 * PAGEK + PAGEKS) + (cell & (PAGE * 4 - 1)) * 2 + h; }
DEV G h16 *pooled(G i8 *p, u32 blk) { return (G h16 *)(p + 2 * PAGEK + 2 * PAGEKS) + (blk & (PAGE - 1)) * IXD; }
DEV u32 page_of(G const u32 *pages, u32 slot, u32 block) { return pages[slot * MAXPAGES + (block >> 8)] * PAGE + (block & (PAGE - 1)); }

// One workgroup per token: normalise and rotate q, k and the indexer query, store k and v as bytes. The last token of a block of 4 pools the indexer key.
KERNEL(256) qsa_prep(QsaArgs a) {
    LDS float v_[22 * 256]; LDS float red_[24]; L3 float *v = (L3 float *)v_, *red = (L3 float *)red_;
    u32 i = item(); if (gy() >= a.nruns) return;
    Run r = a.runs[gy()]; u32 p = r.pos + gx(), b = p >> 2; if (gx() >= r.n) return;
    u32 phys = page_of(a.pages, r.slot, b); G i8 *pg = page_at(a, phys / PAGE);
    G h16 *raw = a.raw + (u64)r.slot * RING * IXD;
    {
        u32 t = r.row + p - r.pos; G h16 *q = a.q + (u64)t * QKV; G const h16 *e = a.kvi + (u64)t * KVI;
        UNROLL for (int h = 0; h < 16; h++) v[h * 256 + i] = (float)q[h * 512 + i];
        UNROLL for (int h = 0; h < 4; h++) v[(16 + h) * 256 + i] = (float)e[h * 256 + i];
        UNROLL for (int h = 0; h < 2; h++) v[(20 + h) * 256 + i] = (float)e[1152 + h * 256 + i];
        barrier();
        if (i < 24) {
            u32 h = i < 20 ? i : 20 + ((i - 20) >> 1), lo = i < 20 ? 0 : ((i - 20) & 1) * 128, hi = i < 20 ? 256 : lo + 128;
            float s = 0, mx = 0;
            for (u32 k = lo; k < hi; k += 4) {
                f4 x = *(L3 f4 *)(v + h * 256 + k); s += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                UNROLL for (int c = 0; c < 4; c++) mx = fmaxx(mx, __builtin_fabsf(x[c]));
            }
            red[i] = (i == 18 || i == 19) ? fmaxx(mx, 1e-12f) : rsqrt(s * (i < 20 ? 1.0f / 256 : 1.0f / 128) + 1e-6f);
        }
        barrier();
        UNROLL for (int h = 0; h < 16; h++) q[h * 512 + i] = (h16)rope(v + h * 256, a.nq, i, v[h * 256 + i] * red[h] * a.nq[i], red[h], a.rope, p);
        UNROLL for (int h = 0; h < 2; h++) {
            u32 d = i & 127, z = 20 + h * 2 + (i >> 7); L3 float *u = v + (20 + h) * 256 + (i & 128);
            a.iq[(u64)t * 512 + h * 256 + i] = (h16)rope(u, a.niq, d, u[d] * red[z] * a.niq[d], red[z], a.rope, p);
        }
        float kn[2];
        UNROLL for (int h = 0; h < 2; h++) kn[h] = rope(v + (16 + h) * 256, a.nk, i, v[(16 + h) * 256 + i] * red[16 + h] * a.nk[i], red[16 + h], a.rope, p);
        u32 cell = phys * 4 + (p & 3);
        UNROLL for (int h = 0; h < 2; h++) {
            values(pg, phys, h)[i * 4 + (p & 3)] = (i8)__builtin_rintf(v[(18 + h) * 256 + i] * (127.0f / red[18 + h]));
            if (i == 0) *vscale(pg, cell, h) = red[18 + h] * (1.0f / 127);
        }
        if (i < 128 && r.n <= RUNMAX) raw[(u64)(p & (RING - 1)) * IXD + i] = e[1024 + i];
        barrier();
        UNROLL for (int h = 0; h < 2; h++) v[h * 256 + i] = __builtin_fabsf(kn[h]);
        barrier();
        if (i < 2) { float mx = 1e-12f; for (u32 k = 0; k < 256; k += 4) { f4 x = *(L3 f4 *)(v + i * 256 + k); UNROLL for (int c = 0; c < 4; c++) mx = fmaxx(mx, x[c]); } red[i] = mx; }
        barrier();
        UNROLL for (int h = 0; h < 2; h++) {
            keys(pg, cell, h)[i] = (i8)__builtin_rintf(kn[h] * (127.0f / red[h]));
            if (i == 0) *kscale(pg, cell, h) = red[h] * (1.0f / 127);
        }
        barrier();
    }
    if ((p & 3) != 3) return;       // the block is complete: its key is the mean of the 4 raw keys, normalised, turned to its first position
    if (i < 128) {
        float s = 0;
        UNROLL for (u32 k = 0; k < 4; k++) { u32 o = b * 4 + k; s += o >= r.pos ? (float)a.kvi[(u64)(r.row + o - r.pos) * KVI + 1024 + i] : (float)raw[(u64)(o & (RING - 1)) * IXD + i]; }
        v[i] = s * 0.25f;
    }
    barrier();
    if (i == 0) { float s = 0; for (u32 k = 0; k < 128; k += 4) { f4 x = *(L3 f4 *)(v + k); s += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; } red[0] = rsqrt(s * (1.0f / 128) + 1e-6f); }
    barrier();
    if (i < 128) pooled(pg, phys)[i] = (h16)rope(v, a.nik, i, v[i] * red[0] * a.nik[i], red[0], a.rope, b * 4);
}

// score[row][block] = sum over the 4 indexer heads of relu(q . pooled key) / sqrt(128). One workgroup per page of 256 blocks.
KERNEL(256) qsa_score(QsaArgs a) {
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, page = gx(), g0 = gy() * a.group;
    if (g0 >= a.nrows) return;
    u32 slot = a.rows[(a.row0 + g0) * 2];
    u32 vis = (a.rows[(a.row0 + umin(g0 + a.group, a.nrows) - 1) * 2 + 1] + 1) >> 2;
    if (page * PAGE >= vis || vis <= TOPB) return;
    G i8 *pg = page_at(a, a.pages[slot * MAXPAGES + page]);
    u32 row = g0 + (m >> 2); bool on = (m >> 2) < a.group && row < a.nrows;
    G const h16 *q = a.iq + (u64)(a.row0 + (on ? row : g0)) * 512 + (m & 3) * 128 + h * 8;
    UNROLL for (int z = 0; z < 2; z++) {
        u32 blk = (w * 2 + z) * 16 + m; f8 c = 0;
        G const h16 *k = pooled(pg, blk) + h * 8;
        UNROLL for (int s = 0; s < 8; s++) { h8 aa = 0; if (on) aa = *(G const h8 *)(q + s * 16); c = mm(aa, *(G const h8 *)(k + s * 16), c); }
        UNROLL for (int e = 0; e < 2; e++) {
            u32 tr = g0 + h * 2 + e;
            if (h * 2 + e < a.group && tr < a.nrows) {
                float s = 0; UNROLL for (int n = 0; n < 4; n++) s += fmaxx(c[e * 4 + n], 0.0f);
                a.score[(u64)tr * a.nblk + page * PAGE + blk] = s * 0.08838834764831845f;
            }
        }
    }
}

// Exact top-k by three histogram passes over the sortable bits of the scores. key(i) -> u32, emit(i) for each winner.
// sh: 260 words of local memory; sh[259] is the caller's
template<class KEY, class EMIT> DEV void select(u32 n, u32 k, u32 *hist_, u32 *sh_, KEY key, EMIT emit) {
    L3 u32 *sh = (L3 u32 *)sh_, *hist = (L3 u32 *)hist_;
    u32 it = item(), prefix = 0, need = k;
    const u32 shift[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
    u32 held[16]; bool all = n <= 4096;     // few enough to keep in registers; otherwise read them 8 at a time in every pass
    if (all) UNROLL for (u32 j = 0; j < 16; j++) { held[j] = 0; if (it + j * 256 < n) held[j] = key(it + j * 256); }
    auto each = [&](auto f) __attribute__((device)) __attribute__((always_inline)) {
        if (all) { UNROLL for (u32 j = 0; j < 16; j++) if (it + j * 256 < n) f(it + j * 256, held[j]); }
        else for (u32 at = it; at < n; at += 2048) {
            u32 v[8]; UNROLL for (u32 j = 0; j < 8; j++) { v[j] = 0; if (at + j * 256 < n) v[j] = key(at + j * 256); }
            UNROLL for (u32 j = 0; j < 8; j++) if (at + j * 256 < n) f(at + j * 256, v[j]);
        }
    };
    UNROLL for (int pass = 0; pass < 3; pass++) {
        u32 nb = 1u << bits[pass], per = nb / 256;
        UNROLL for (u32 j = 0; j < 8; j++) hist[j * 256 + it] = 0;
        barrier();
        each([&](u32 i, u32 v) __attribute__((device)) { if (pass == 0 || (v >> (shift[pass] + bits[pass])) == prefix) atomic_add(hist_ + ((v >> shift[pass]) & (nb - 1)), 1u); });
        barrier();
        u32 s = 0; UNROLL for (u32 j = 0; j < per; j++) s += hist[it * per + j];
        sh[it] = s; barrier();
        if (it == 0) {                              // walk down from the largest bucket
            u32 acc = 0, c = 0, j = 0; bool found = false;
            for (int at = 240; at >= 0 && !found; at -= 16) {
                u4 x[4]; UNROLL for (int k = 0; k < 4; k++) x[k] = *(L3 u4 *)(sh + at + k * 4);
                UNROLL for (int k = 15; k >= 0; k--) if (!found) { u32 y = x[k >> 2][k & 3]; if (acc + y >= need || at + k == 0) { found = true; c = at + k; } else acc += y; }
            }
            u32 x[8]; UNROLL for (u32 k = 0; k < per; k++) x[k] = hist[c * per + k];
            found = false; UNROLL for (int k = (int)per - 1; k >= 0; k--) if (!found) { if (acc + x[k] >= need || k == 0) { found = true; j = k; } else acc += x[k]; }
            sh[256] = c * per + j; sh[257] = acc;
        }
        barrier();
        prefix = (prefix << bits[pass]) | sh[256]; need -= sh[257];
        barrier();
    }
    if (it == 0) sh[258] = 0;
    barrier();
    each([&](u32 i, u32 v) __attribute__((device)) { if (v > prefix || (v == prefix && atomic_add(sh_ + 258, 1u) < need)) emit(i); });
}

// list[row] = count, then entries physical_block*8 + visible tokens in it
KERNEL(256) qsa_select(QsaArgs a) {
    LDS u32 hist[2048]; LDS u32 sh[260];
    u32 row = gx(), it = item(); if (row >= a.nrows) return;
    u32 slot = a.rows[(a.row0 + row) * 2], pos = a.rows[(a.row0 + row) * 2 + 1], n = (pos + 1) >> 2, tail = (pos + 1) & 3;
    G u32 *out = a.list + (u64)row * LISTN;
    if (it == 0) { out[0] = umin(n, TOPB) + (tail != 0); if (tail) out[1 + umin(n, TOPB)] = page_of(a.pages, slot, n) * 8 + tail; }
    if (n <= TOPB) { for (u32 b = it; b < n; b += 256) out[1 + b] = page_of(a.pages, slot, b) * 8 + 4; return; }
    G const float *sc = a.score + (u64)row * a.nblk;
    if (it == 0) ((L3 u32 *)sh)[259] = 0;
    select(n, TOPB, hist, sh, [&](u32 i) __attribute__((device)) { return __builtin_bit_cast(u32, sc[i]) & 0x7FFFFFFFu; },
        [&](u32 b) __attribute__((device)) { out[1 + atomic_add(sh + 259, 1u)] = page_of(a.pages, slot, b) * 8 + 4; });
}

// Attention of the 8 query heads that share one key head over the listed cells. Each of 8 waves takes TILES tiles of 16 cells.
// Prompts have many rows, so one workgroup does all cells of a row. A writing step has few: there several workgroups take a
// part of the cells each, and qsa_merge joins their softmax sums.
template<int TILES, int PARTS> DEV void attend(QsaArgs a, h16 *pw_, float *acc_, float *mx_, float *sm_) {
    L3 h16 *pw = (L3 h16 *)pw_; L3 float *mx = (L3 float *)mx_;
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, part = gx() % PARTS, g = gx() / PARTS & 1, row = gx() / PARTS >> 1, t = a.row0 + row;
    if (row >= a.nrows) return;
    u32 j0 = (part * 8 + w) * TILES;
    G const u32 *list = a.list + (u64)row * LISTN; u32 cnt = list[0], nt = (cnt + 3) >> 2;
    G const h16 *q = a.q + (u64)t * QKV + (g * 8 + (m & 7)) * 512 + h * 8;
    UNROLL for (int k = 0; k < 8; k++) ((L3 float *)acc_)[i + 256 * k] = 0;
    h8 qa[16]; UNROLL for (int s = 0; s < 16; s++) { qa[s] = 0; if (m < 8) qa[s] = *(G const h8 *)(q + s * 16); }
    f8 lg[TILES]; float vsc[TILES];
    f8 best = -1e30f;
    UNROLL for (u32 z = 0; z < TILES; z++) {
        u32 j = j0 + z; lg[z] = -1e30f; vsc[z] = 0;
        if (j < nt) {
            u32 bi = j * 4 + (m >> 2), ent = bi < cnt ? list[1 + bi] : 0, c = m & 3; bool on = c < (ent & 7);
            u32 cell = (ent >> 3) * 4 + c; f8 s8 = 0; G i8 *pg = page_at(a, ent >> 11);
            G const u32 *k = (G const u32 *)(keys(pg, cell, g) + h * 8);
            UNROLL for (int s = 0; s < 16; s++) s8 = mm(qa[s], join(bytes4(k[s * 4]), bytes4(k[s * 4 + 1])), s8);
            float ks = *kscale(pg, cell, g) * (1.0f / 16);
            if (h == 0 && on) {
                vsc[z] = *vscale(pg, cell, g);
                UNROLL for (int e = 0; e < 8; e++) { float y = s8[e] * ks; lg[z][e] = y; best[e] = fmaxx(best[e], y); }
            }
        }
    }
    if (h == 0) *(L3 f8 *)(mx + (w * 16 + m) * 8) = best;
    barrier();
    if (i < 8) { UNROLL for (int k = 0; k < 16; k++) { f8 o = *(L3 f8 *)(mx + (i + k * 8) * 8); UNROLL for (int e = 0; e < 8; e++) best[e] = k ? fmaxx(best[e], o[e]) : o[e]; } }
    barrier(); if (i < 8) *(L3 f8 *)(mx + i * 8) = best; barrier();
    f8 top = -1e30f; UNROLL for (int k = 0; k < 8; k++) { f8 o = *(L3 f8 *)(mx + k * 8); UNROLL for (int e = 0; e < 8; e++) top[e] = fmaxx(top[e], o[e]); }
    f8 sum = 0;
    if (h == 0) UNROLL for (u32 z = 0; z < TILES; z++) {
        h8 pp; UNROLL for (int e = 0; e < 8; e++) { float y = lg[z][e], p = y < -1e29f ? 0.0f : __builtin_expf(y - top[e]); sum[e] += p; pp[e] = (h16)(p * vsc[z] * 64.0f); }
        *(L3 h8 *)(pw + ((w * TILES + z) * 16 + m) * 8) = pp;
    }
    barrier();
    if (h == 0) *(L3 f8 *)(mx + (w * 16 + m) * 8) = sum;
    f8 c[16]; UNROLL for (int d = 0; d < 16; d++) c[d] = 0;
    for (u32 z = 0; z < TILES; z++) {
        u32 j = j0 + z; if (j >= nt) break;
        h8 b = 0; if (m < 8) UNROLL for (int e = 0; e < 8; e++) b[e] = pw[((w * TILES + z) * 16 + h * 8 + e) * 8 + m];     // row: query head, columns: cells
        u32 bi = j * 4 + h * 2, e0 = bi < cnt ? list[1 + bi] >> 3 : 0, e1 = bi + 1 < cnt ? list[2 + bi] >> 3 : 0;
        G const u32 *v0 = (G const u32 *)values(page_at(a, e0 / PAGE), e0, g) + m, *v1 = (G const u32 *)values(page_at(a, e1 / PAGE), e1, g) + m;
        UNROLL for (int d = 0; d < 16; d++) c[d] = mm(join(bytes4(v0[d * 16]), bytes4(v1[d * 16])), b, c[d]);  // rows: value dimensions
    }
    if (m < 8) UNROLL for (int d = 0; d < 16; d++) UNROLL for (int e = 0; e < 8; e++) atomic_add(acc_ + m * 256 + d * 16 + h * 8 + e, c[d][e]);
    barrier();
    if (i < 8) { float s = 0; UNROLL for (int k = 0; k < 128; k++) s += mx[k * 8 + i]; ((L3 float *)sm_)[i] = 1.0f / (s * 64.0f); }
    if constexpr (PARTS > 1) {
        G float *o = a.part + ((u64)gx()) * 2064;
        UNROLL for (int e = 0; e < 8; e++) o[e * 256 + i] = ((L3 float *)acc_)[e * 256 + i];
        barrier(); if (i < 8) { o[2048 + i] = top[i]; float s = 0; UNROLL for (int k = 0; k < 128; k++) s += mx[k * 8 + i]; o[2056 + i] = s * 64.0f; }
        return;
    }
    barrier();
    UNROLL for (int e = 0; e < 8; e++) {
        float gate = sigmoid((float)a.q[(u64)t * QKV + (g * 8 + e) * 512 + 256 + i]);
        a.y[(u64)t * 4096 + (g * 8 + e) * 256 + i] = (h16)(((L3 float *)acc_)[e * 256 + i] * ((L3 float *)sm_)[e] * gate);
    }
}
KERNEL(256) qsa_attend(QsaArgs a) { LDS h16 pw[8 * 17 * 16 * 8]; LDS float acc[2048]; LDS float mx[128 * 8]; LDS float sm[8]; attend<17, 1>(a, pw, acc, mx, sm); }
KERNEL(256) qsa_attend_part(QsaArgs a) { LDS h16 pw[8 * 3 * 16 * 8]; LDS float acc[2048]; LDS float mx[128 * 8]; LDS float sm[8]; attend<3, CELLPARTS>(a, pw, acc, mx, sm); }
KERNEL(256) qsa_merge(QsaArgs a) {      // gx: row * 16 + query head
    u32 i = item(), hd = gx() & 15, e = hd & 7, row = gx() >> 4, t = a.row0 + row; if (row >= a.nrows) return;
    G const float *p = a.part + (u64)(row * 2 + (hd >> 3)) * CELLPARTS * 2064; float v[CELLPARTS], top[CELLPARTS], sum[CELLPARTS], mx = -1e30f, s = 0, y = 0;
    UNROLL for (int k = 0; k < CELLPARTS; k++) { v[k] = p[k * 2064 + e * 256 + i]; top[k] = p[k * 2064 + 2048 + e]; sum[k] = p[k * 2064 + 2056 + e]; }
    UNROLL for (int k = 0; k < CELLPARTS; k++) mx = fmaxx(mx, top[k]);
    UNROLL for (int k = 0; k < CELLPARTS; k++) { float w = top[k] < -1e29f ? 0.0f : __builtin_expf(top[k] - mx); s += w * sum[k]; y += w * v[k]; }
    a.y[(u64)t * 4096 + hd * 256 + i] = (h16)(y / s * sigmoid((float)a.q[(u64)t * QKV + hd * 512 + 256 + i]));
}

// ---------------------------------------------------------------- experts
KERNEL(64) route(RouteArgs a) {     // the 8 best of 256 experts per token, softmax over those 8
    LDS float v_[256]; LDS float top_[8]; L3 float *v = (L3 float *)v_, *top = (L3 float *)top_;
    u32 i = item(), t = gx(); if (t >= a.T) return;
    G const float *lg = a.logits + (u64)t * ROUTER;
    float me[4]; UNROLL for (int k = 0; k < 4; k++) v[i * 4 + k] = me[k] = lg[i * 4 + k];
    barrier();
    u32 rank[4] = {0, 0, 0, 0};
    for (u32 j = 0; j < 256; j += 4) {
        f4 o = *(L3 f4 *)(v + j);
        UNROLL for (int k = 0; k < 4; k++) UNROLL for (int c = 0; c < 4; c++) rank[k] += o[c] > me[k] || (o[c] == me[k] && j + c < i * 4 + k);
    }
    UNROLL for (int k = 0; k < 4; k++) if (rank[k] < 8) top[rank[k]] = me[k];
    barrier();
    float s = 0; UNROLL for (int k = 0; k < 8; k++) s += __builtin_expf(top[k] - top[0]);
    UNROLL for (int k = 0; k < 4; k++) if (rank[k] < 8) {
        u32 e = i * 4 + k; a.tok[t * 8 + rank[k]] = e; a.wgt[t * 8 + rank[k]] = __builtin_expf(me[k] - top[0]) / s;
        atomic_add(a.cnt + e, 1u);
    }
    if (i == 0) a.sg[t] = sigmoid(lg[256]);
}
KERNEL(256) group(GroupArgs a) {    // sort the (token, expert) pairs by expert and cut them into tiles of at most a.tile tokens
    LDS u32 off_[256]; LDS u32 n_[256]; L3 u32 *off = (L3 u32 *)off_, *n = (L3 u32 *)n_;
    u32 i = item(), me = a.cnt[i]; n[i] = me; a.cnt[i] = 0; barrier();
    u32 s = 0, ts = 0; for (u32 j = 0; j < i; j++) { s += n[j]; ts += (n[j] + a.tile - 1) / a.tile; }
    u32 mine = (me + a.tile - 1) / a.tile;
    for (u32 k = 0; k < mine; k++) { G Tile *t = a.tiles + ts + k; t->expert = i; t->first = s + k * a.tile; t->n = umin(a.tile, me - k * a.tile); }
    if (i == 255) a.ntiles[0] = ts + mine;
    barrier(); off[i] = s; barrier();
    for (u32 p = i; p < a.T * 8; p += 256) { u32 at = atomic_add(off_ + a.tok[p], 1u); a.stok[at] = p; a.swgt[at] = a.wgt[p]; }
}

// Both for a writing step of at most 16 tokens, one wave per token. Loops that wait for local memory in every turn are slow,
// so the best 8 are found by passing the maximum around inside the wave.
struct Best { float v; u32 id; };
DEV Best best_of(Best a, Best b) { return a.v > b.v || (a.v == b.v && a.id < b.id) ? a : b; }
#define PASS(x, lo, hi) (Best){ __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0, __builtin_bit_cast(u32, x.v), lo, hi, false, false)), __builtin_amdgcn_permlane16(0, x.id, lo, hi, false, false) }
KERNEL(512) choose(PickArgs a) {
    LDS f4 kk_[32]; LDS f4 first_[32]; L3 u32 *key = (L3 u32 *)(L3 f4 *)kk_, *first = (L3 u32 *)(L3 f4 *)first_;
    u32 i = item(), l = i & 31, t = i >> 5; float w = 0;
    if (t < a.T) {
        G const float *lg = a.logits + (u64)t * ROUTER; float v[8], top[8]; UNROLL for (int k = 0; k < 8; k++) v[k] = lg[l * 8 + k];
        float s = 0; u32 mine = 0;
        UNROLL for (int r = 0; r < 8; r++) {
            Best b = { v[0], l * 8 }; UNROLL for (u32 k = 1; k < 8; k++) b = best_of(b, (Best){ v[k], l * 8 + k });
            b = best_of(b, PASS(b, 0x67452301u, 0xEFCDAB89u)); b = best_of(b, PASS(b, 0x54761032u, 0xDCFE98BAu)); b = best_of(b, PASS(b, 0x32107654u, 0xBA98FEDCu)); b = best_of(b, PASS(b, 0xFEDCBA98u, 0x76543210u));
            b = best_of(b, (Best){ other_half(b.v), __builtin_amdgcn_permlanex16(0, b.id, 0x76543210u, 0xFEDCBA98u, false, false) });
            UNROLL for (u32 k = 0; k < 8; k++) if (b.id == l * 8 + k) v[k] = -__builtin_inff();
            top[r] = b.v; float e = __builtin_expf(b.v - top[0]); s += e; if (l == r) { w = e; mine = b.id; }
        }
        w /= s;
        if (l < 8) key[t * 8 + l] = mine << 8 | (t * 8 + l);
        if (l == 0) a.sg[t] = sigmoid(lg[256]);
    }
    barrier();
    // pair p = token * 8 + rank: its place when sorted by expert, and whether it starts a tile of 16
    u32 p = t * 8 + l, n = a.T * 8, me = 0, place = 0, same = 0, all = 0; bool on = l < 8 && t < a.T;
    if (on) {
        me = key[p];
        for (u32 j = 0; j < n; j += 8) {
            u4 x = *(L3 const u4 *)(key + j), y = *(L3 const u4 *)(key + j + 4);
            UNROLL for (int k = 0; k < 4; k++) { u32 e = x[k], f = y[k]; place += (e < me) + (f < me); bool q = e >> 8 == me >> 8, r = f >> 8 == me >> 8; all += q; all += r; same += q && e < me; same += r && f < me; }
        }
        first[p] = same % 16 == 0;
    }
    barrier();
    if (!on) return;
    u32 before = 0, tiles = 0;
    for (u32 j = 0; j < n; j += 8) {
        u4 x = *(L3 const u4 *)(key + j), y = *(L3 const u4 *)(key + j + 4), u = *(L3 const u4 *)(first + j), v = *(L3 const u4 *)(first + j + 4);
        UNROLL for (int k = 0; k < 4; k++) { tiles += u[k] + v[k]; before += (x[k] < me ? u[k] : 0) + (y[k] < me ? v[k] : 0); }
    }
    a.stok[place] = p; a.swgt[place] = w; atomic_add(a.heat + (me >> 8), 1u);
    if (same % 16 == 0) { G Tile *o = a.tiles + before; o->expert = me >> 8; o->first = place; o->n = umin(16, all - same); }
    if (p == 0) a.ntiles[0] = tiles;
}

// h[tile][token] = silu(gate . x) * (up . x): 8 waves multiply 16 gate rows, 8 waves the same 16 up rows
template<int F, int NB> DEV void expert_in(ExpertArgs a, float *lds, u32 *book, u32 ti) {
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, row0 = gx() * 16;
    if (ti >= a.ntiles[0]) return;
    open_book<F, 512>(book, a.tab); Tile tl = a.tiles[ti]; if (F >= IQ1_M) barrier();
    G const u8 *b = (G const u8 *)a.expert[tl.expert] + (w & 8 ? a.up : 0) + (u64)(row0 + m) * (8 * blockbytes<F>()) + (w & 7) * blockbytes<F>();
    f8 c[NB]; G const h16 *x[NB];
    UNROLL for (int n = 0; n < NB; n++) { c[n] = 0; u32 k = n * 16 + m; x[n] = a.x + (u64)(k < tl.n ? a.tok[tl.first + k] >> 3 : 0) * H + (w & 7) * 256 + h * 8; }
    enum { Q = stage<NB>() };
    UNROLL for (u32 s = 0; s < 16; s += Q) {
        h8 bb[Q], aa[Q][NB]; tiles<F, Q>(b, s, h, (L3 const u32 *)book, bb);
        UNROLL for (int q = 0; q < Q; q++) UNROLL for (int n = 0; n < NB; n++) { aa[q][n] = 0; if (n * 16 + m < tl.n) aa[q][n] = *(G const h8 *)(x[n] + (s + q) * 16); }
        UNROLL for (int n = 0; n < NB; n++) if (!n || n * 16 < tl.n) UNROLL for (int q = 0; q < Q; q++) c[n] = mm(aa[q][n], bb[q], c[n]);
    }
    float k = rowscale<F>(b); UNROLL for (int n = 0; n < NB; n++) c[n] *= k;
    put<NB>(lds, w, c); barrier();
    L3 float *p = (L3 float *)lds;
    UNROLL for (u32 v0 = 0; v0 < 256 * NB; v0 += 512) {
        u32 v = v0 + i;
        if (v < 256 * NB) {
            float g = 0, u = 0; UNROLL for (int z = 0; z < 8; z++) { g += p[z * 256 * NB + v]; u += p[(z + 8) * 256 * NB + v]; }
            u32 lane = (v >> 3) & 31, t = (v >> 8) * 16 + (lane >> 4) * 8 + (v & 7);
            if (t < tl.n) a.h[((u64)ti * (NB * 16) + t) * FF + row0 + (lane & 15)] = (h16)(silu(g) * u);
        }
    }
}
// out[pair] = weight * (down . h): 4 blocks of 16 rows per workgroup, 2 waves each. The shares of a token's 8 experts are added
// up in hc_post: atomic additions here would cost more than the products.
template<int F, int NB> DEV void expert_out(ExpertArgs a, float *lds, u32 *book, u32 ti) {
    u32 i = item(), w = i >> 5, l = i & 31, m = l & 15, h = l >> 4, row0 = (gx() * 4 + (w >> 1)) * 16;
    if (ti >= a.ntiles[0]) return;
    open_book<F, 256>(book, a.tab); Tile tl = a.tiles[ti]; if (F >= IQ1_M) barrier();
    G const u8 *b = (G const u8 *)a.expert[tl.expert] + a.down + (u64)(row0 + m) * (2 * blockbytes<F>()) + (w & 1) * blockbytes<F>();
    f8 c[NB]; UNROLL for (int n = 0; n < NB; n++) c[n] = 0;
    enum { Q = stage<NB>() };
    UNROLL for (u32 s = 0; s < 16; s += Q) {
        h8 bb[Q], aa[Q][NB]; tiles<F, Q>(b, s, h, (L3 const u32 *)book, bb);
        UNROLL for (int q = 0; q < Q; q++) UNROLL for (int n = 0; n < NB; n++) { aa[q][n] = 0; if (n * 16 + m < tl.n) aa[q][n] = *(G const h8 *)(a.h + ((u64)ti * (NB * 16) + n * 16 + m) * FF + (w & 1) * 256 + (s + q) * 16 + h * 8); }
        UNROLL for (int n = 0; n < NB; n++) if (!n || n * 16 < tl.n) UNROLL for (int q = 0; q < Q; q++) c[n] = mm(aa[q][n], bb[q], c[n]);
    }
    float k = rowscale<F>(b); UNROLL for (int n = 0; n < NB; n++) c[n] *= k;
    put<NB>(lds, w, c); barrier();
    L3 f8 *p = (L3 f8 *)(L3 float *)lds;
    UNROLL for (int n = 0; n < NB; n++) {           // the two waves of a pair split the tokens between them
        if ((n & 1) == (w & 1)) {
            f8 s = c[n] + p[((w ^ 1) * NB + n) * 32 + l];
            UNROLL for (int e = 0; e < 8; e++) { u32 t = n * 16 + h * 8 + e; if (t < tl.n) a.out[(u64)(a.tok[tl.first + t] >> a.shift) * H + row0 + m] = (h16)(s[e] * a.wgt[tl.first + t]); }
        }
    }
}
#define EXPERT(F, NB) \
    KERNEL(512) expert_in_##F##_##NB(ExpertArgs a) { LDS float lds[16 * 256 * NB]; LDS __attribute__((aligned(16))) u32 book[book_words<F>()]; expert_in<F, NB>(a, lds, book, gy()); } \
    KERNEL(256) expert_out_##F##_##NB(ExpertArgs a) { LDS float lds[8 * 256 * NB]; LDS __attribute__((aligned(16))) u32 book[book_words<F>()]; expert_out<F, NB>(a, lds, book, gy()); }
// A writing step does the shared expert (gy 0) and the chosen ones in one launch. In this file the shared expert is Q8_0, or Q4_K where the others are.
#define EXPERT2(F) \
    KERNEL(512) expert2_in_##F(Expert2Args p) { LDS float lds[16 * 256]; LDS __attribute__((aligned(16))) u32 book[book_words<F>()]; u32 g = gy(); if (g) expert_in<F, 1>(p.a, lds, book, g - 1); else expert_in<F == Q4_K ? Q4_K : Q8_0, 1>(p.b, lds, book, 0); } \
    KERNEL(256) expert2_out_##F(Expert2Args p) { LDS float lds[8 * 256]; LDS __attribute__((aligned(16))) u32 book[book_words<F>()]; u32 g = gy(); if (g) expert_out<F, 1>(p.a, lds, book, g - 1); else expert_out<F == Q4_K ? Q4_K : Q8_0, 1>(p.b, lds, book, 0); }
#define EXPERTS(F) EXPERT(F, 3) EXPERT2(F)
EXPERTS(IQ1_M) EXPERTS(IQ2_XXS) EXPERTS(IQ2_XS) EXPERTS(IQ2_S) EXPERTS(IQ3_XXS) EXPERTS(IQ3_S) EXPERTS(Q4_K) EXPERT(Q8_0, 3)

// ---------------------------------------------------------------- drafter input
// y[t][stream] = [norm(embedding of the next token) ; that stream of the residual, normalised over all four]
KERNEL(256) mtp_in(MtpArgs a) {
    LDS float q[288];
    u32 i = item(), t = gx(); float e[8], r[32], se = 0, sr = 0;
    UNROLL for (int k = 0; k < 8; k++) { e[k] = a.emb[(u64)t * H + i + 256 * k]; se += e[k] * e[k]; }
    UNROLL for (int k = 0; k < 32; k++) { r[k] = a.res[(u64)a.from[t] * HW + i + 256 * k]; sr += r[k] * r[k]; }
    se = rsqrt(group_sum(se, q) * (1.0f / H) + 1e-6f); barrier(); sr = rsqrt(group_sum(sr, q) * (1.0f / HW) + 1e-6f);
    UNROLL for (int s = 0; s < 4; s++) UNROLL for (int k = 0; k < 8; k++) {
        u32 d = i + 256 * k; G h16 *y = a.y + ((u64)t * HC + s) * 4096;
        y[d] = (h16)(e[k] * se * a.ne[d]); y[H + d] = (h16)(r[s * 8 + k] * sr * a.nh[s * H + d]);
    }
}

// ---------------------------------------------------------------- output
KERNEL(256) topk(TopkArgs a) {      // the k largest of each part (gx) of each row (gy), unordered; run on parts first, then on what those found
    LDS u32 hist[2048]; LDS u32 sh[260];
    u32 parts = __builtin_amdgcn_grid_size_x() / 256, out = (gy() * parts + gx()) * a.k, base = gx() * a.n;
    G const float *x = a.x + (u64)gy() * a.stride + base; G const u32 *from = a.from + (u64)gy() * a.stride + base;
    if (item() == 0) ((L3 u32 *)sh)[259] = 0;
    select(a.n, a.k, hist, sh, [&](u32 i) __attribute__((device)) { u32 u = __builtin_bit_cast(u32, x[i]); return u >> 31 ? ~u : u | 0x80000000u; },
        [&](u32 i) __attribute__((device)) { u32 at = out + atomic_add(sh + 259, 1u); a.ids[at] = a.from ? from[i] : base + i; a.val[at] = x[i]; });
}

// ---------------------------------------------------------------- reading ahead
// Runs on a second queue next to a writing step and reads the weights of the next half layer, so that they are in the
// card's 64 MB cache (1800 GB/s, against 600 from its memory) when the step gets there. It follows the step by the number
// that hc_post leaves in tick, skips what it is too late for, and gives up after a while, so it can never hang the card.
KERNEL(64) read_ahead(AheadArgs a) {
    u32 i = item(), g = gx(), x = 0, patience = 40000;
    for (u32 s = a.first; s < a.end; s++) {
        i32 now;
        for (;;) {
            now = (i32)(__scoped_atomic_load_n(a.tick, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) - a.base);
            now = (i32)__builtin_amdgcn_readfirstlane((u32)now);
            if (now >= (i32)s - 1 || !patience) break;
            patience--; __builtin_amdgcn_s_sleep(2);
        }
        if (!patience) return;
        if (now > (i32)s) continue;
        for (u32 p = 0; p < PARTS_AHEAD; p++) {
            G const u8 *w = (G const u8 *)a.stages[s].at[p]; u32 n = a.stages[s].bytes[p];
            for (u32 o = g * 32768; o < n; o += a.groups * 32768) { UNROLL for (u32 k = 0; k < 4; k++) x ^= *(G const volatile u32 *)(w + umin(o + k * 8192 + i * 128, n - 4)); }
        }
    }
    if (x == 0x12345678) a.sink[0] = x;
}
