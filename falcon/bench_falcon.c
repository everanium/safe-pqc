/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmark suite comparing upstream Falcon / FN-DSA
 * division and 53-bit floating-point Babai blocks against safe-pqc zero-DIV,
 * zero-FPU replacements:
 *   1. IEEE-754 fpr_div (hardware FPU double & 55-step FPEMU loop) vs
 *      safe_falcon_fpr_div (safe_pqc_ct_divmod128by64).
 *   2. FN-DSA Q32.32 inner_fxr_div (64-step loop) vs safe_fndsa_fxr_div.
 *   3. RNS scale_k / 31, scale_k % 31 (-Os integer division) vs
 *      safe_falcon_divrem31 (certified 67651 >> 21 floor-reciprocal).
 *   4. 53-bit fpr 2D Babai inner product & Babai reduction step vs normalized
 *      posit64(es=2) + quire512 Babai inner product & reduction step.
 *   5. Full Falcon-512 NTRUSolve (zero-DIV 53-bit fpr_ct vs posit64+quire512).
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "safe_falcon.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
#if !defined(_WIN32) && defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
    }
#endif
    return ((double)clock() * 1.0e9) / (double)CLOCKS_PER_SEC;
}

/* =========================================================================
 * Upstream Reference Blocks (prevented from inlining / constant-folding)
 * ========================================================================= */

SAFE_PQC_NOINLINE
static double upstream_fpu_div(double x, double y) {
    return x / y;
}

SAFE_PQC_NOINLINE
static uint64_t upstream_fpemu_fpr_div(uint64_t x, uint64_t y) {
    uint64_t xu = (x & ((UINT64_C(1) << 52) - UINT64_C(1))) | (UINT64_C(1) << 52);
    uint64_t yu = (y & ((UINT64_C(1) << 52) - UINT64_C(1))) | (UINT64_C(1) << 52);
    uint64_t q = UINT64_C(0);
    uint64_t q2;
    uint64_t w;
    uint32_t ex;
    uint32_t ey;
    int32_t e;
    uint32_t s;
    uint32_t d;
    uint32_t eu;
    uint32_t t;
    uint64_t res;
    unsigned i;
    unsigned f;

    for (i = 0U; i < 55U; i++) {
        uint64_t b = ((xu - yu) >> 63) - UINT64_C(1);
        xu -= b & yu;
        q |= b & UINT64_C(1);
        xu <<= 1;
        q <<= 1;
    }
    q |= (xu | (UINT64_C(0) - xu)) >> 63;
    q2 = (q >> 1) | (q & UINT64_C(1));
    w = q >> 55;
    q ^= (q ^ q2) & (UINT64_C(0) - w);

    ex = (uint32_t)((x >> 52) & UINT64_C(0x7FF));
    ey = (uint32_t)((y >> 52) & UINT64_C(0x7FF));
    e = (int32_t)ex - (int32_t)ey - INT32_C(55) + (int32_t)w;
    s = (uint32_t)((x ^ y) >> 63);
    d = (ex + UINT32_C(0x7FF)) >> 11;
    s &= d;
    e = (int32_t)((uint32_t)e & (UINT32_C(0) - d));
    q &= UINT64_C(0) - (uint64_t)d;

    eu = (uint32_t)(e + INT32_C(1076));
    t = eu >> 31;
    q &= (uint64_t)t - UINT64_C(1);
    t = (uint32_t)(q >> 54);
    eu &= UINT32_C(0) - t;
    res = (((uint64_t)(s & 1U) << 63) | (q >> 2)) + ((uint64_t)eu << 52);
    f = (unsigned)q & 7U;
    res += (uint64_t)((0xC8U >> f) & 1U);
    return res;
}

SAFE_PQC_NOINLINE
static uint64_t upstream_fndsa_fxr_div(uint64_t x, uint64_t y) {
    uint64_t sx = x >> 63;
    uint64_t sy = y >> 63;
    uint64_t q = UINT64_C(0);
    uint64_t num;
    uint64_t b;
    int i;

    x = (x ^ (UINT64_C(0) - sx)) + sx;
    y = (y ^ (UINT64_C(0) - sy)) + sy;
    num = x >> 31;
    for (i = 63; i >= 33; i--) {
        b = UINT64_C(1) - ((num - y) >> 63);
        q |= b << (unsigned)i;
        num -= y & (UINT64_C(0) - b);
        num <<= 1;
        num |= (x >> (unsigned)(i - 33)) & UINT64_C(1);
    }
    for (i = 32; i >= 0; i--) {
        b = UINT64_C(1) - ((num - y) >> 63);
        q |= b << (unsigned)i;
        num -= y & (UINT64_C(0) - b);
        num <<= 1;
    }
    b = UINT64_C(1) - ((num - y) >> 63);
    q += b;
    sx ^= sy;
    q = (q ^ (UINT64_C(0) - sx)) + sx;
    return q;
}

/* Reproduces the signed idiv / sdiv instruction emitted by keygen.c:3259-3260 at -Os. */
SAFE_PQC_NOINLINE
static void upstream_divrem31_idiv(int scale_k, uint32_t *q_out, uint32_t *r_out) {
    int d = (int)safe_pqc_barrier_u32(31U);
    *q_out = (uint32_t)(scale_k / d);
    *r_out = (uint32_t)(scale_k % d);
}

/* Upstream 53-bit FPEMU 2D Babai inner product d = F*adj(f) + G*adj(g) in FFT domain. */
SAFE_PQC_NOINLINE
static void upstream_fpr_add_muladj_fft(
    uint64_t *d,
    const uint64_t *F,
    const uint64_t *G,
    const uint64_t *f,
    const uint64_t *g,
    unsigned logn
) {
    size_t n = (size_t)1U << logn;
    size_t hn = n >> 1;
    size_t u;
    for (u = 0U; u < hn; u++) {
        uint64_t F_re = F[u];
        uint64_t F_im = F[u + hn];
        uint64_t G_re = G[u];
        uint64_t G_im = G[u + hn];
        uint64_t f_re = f[u];
        uint64_t f_im = f[u + hn] ^ (UINT64_C(1) << 63);
        uint64_t g_re = g[u];
        uint64_t g_im = g[u + hn] ^ (UINT64_C(1) << 63);

        uint64_t p1_re = safe_falcon_fpr_sub(
            safe_falcon_fpr_mul(F_re, f_re),
            safe_falcon_fpr_mul(F_im, f_im)
        );
        uint64_t p1_im = safe_falcon_fpr_add(
            safe_falcon_fpr_mul(F_re, f_im),
            safe_falcon_fpr_mul(F_im, f_re)
        );
        uint64_t p2_re = safe_falcon_fpr_sub(
            safe_falcon_fpr_mul(G_re, g_re),
            safe_falcon_fpr_mul(G_im, g_im)
        );
        uint64_t p2_im = safe_falcon_fpr_add(
            safe_falcon_fpr_mul(G_re, g_im),
            safe_falcon_fpr_mul(G_im, g_re)
        );
        d[u] = safe_falcon_fpr_add(p1_re, p2_re);
        d[u + hn] = safe_falcon_fpr_add(p1_im, p2_im);
    }
}


/* Upstream 53-bit FPEMU radix-2 FFT/iFFT + 2D Babai step for N = 64 (logn = 6). */
static const uint64_t BENCH_FPR_GM64[128] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000),
    UINT64_C(0x8000000000000000), UINT64_C(0x3ff0000000000000),
    UINT64_C(0x3fe6a09e667f3bcd), UINT64_C(0x3fe6a09e667f3bcd),
    UINT64_C(0xbfe6a09e667f3bcd), UINT64_C(0x3fe6a09e667f3bcd),
    UINT64_C(0x3fed906bcf328d46), UINT64_C(0x3fd87de2a6aea963),
    UINT64_C(0xbfd87de2a6aea963), UINT64_C(0x3fed906bcf328d46),
    UINT64_C(0x3fd87de2a6aea963), UINT64_C(0x3fed906bcf328d46),
    UINT64_C(0xbfed906bcf328d46), UINT64_C(0x3fd87de2a6aea963),
    UINT64_C(0x3fef6297cff75cb0), UINT64_C(0x3fc8f8b83c69a60b),
    UINT64_C(0xbfc8f8b83c69a60b), UINT64_C(0x3fef6297cff75cb0),
    UINT64_C(0x3fe1c73b39ae68c8), UINT64_C(0x3feaa6c82a52f8a3),
    UINT64_C(0xbfeaa6c82a52f8a3), UINT64_C(0x3fe1c73b39ae68c8),
    UINT64_C(0x3feaa6c82a52f8a3), UINT64_C(0x3fe1c73b39ae68c8),
    UINT64_C(0xbfe1c73b39ae68c8), UINT64_C(0x3feaa6c82a52f8a3),
    UINT64_C(0x3fc8f8b83c69a60b), UINT64_C(0x3fef6297cff75cb0),
    UINT64_C(0xbfef6297cff75cb0), UINT64_C(0x3fc8f8b83c69a60b),
    UINT64_C(0x3fefd88da3d12526), UINT64_C(0x3fb917a6bc29b42c),
    UINT64_C(0xbfb917a6bc29b42c), UINT64_C(0x3fefd88da3d12526),
    UINT64_C(0x3fe4f1b4f02ac6c6), UINT64_C(0x3fe84f35ef7589c1),
    UINT64_C(0xbfe84f35ef7589c1), UINT64_C(0x3fe4f1b4f02ac6c6),
    UINT64_C(0x3fec9f25c5bfedd9), UINT64_C(0x3fdd43b3090a638b),
    UINT64_C(0xbfdd43b3090a638b), UINT64_C(0x3fec9f25c5bfedd9),
    UINT64_C(0x3fd294062ed59f06), UINT64_C(0x3fee9f4156c62dda),
    UINT64_C(0xbfee9f4156c62dda), UINT64_C(0x3fd294062ed59f06),
    UINT64_C(0x3fee9f4156c62dda), UINT64_C(0x3fd294062ed59f06),
    UINT64_C(0xbfd294062ed59f06), UINT64_C(0x3fee9f4156c62dda),
    UINT64_C(0x3fdd43b3090a638b), UINT64_C(0x3fec9f25c5bfedd9),
    UINT64_C(0xbfec9f25c5bfedd9), UINT64_C(0x3fdd43b3090a638b),
    UINT64_C(0x3fe84f35ef7589c1), UINT64_C(0x3fe4f1b4f02ac6c6),
    UINT64_C(0xbfe4f1b4f02ac6c6), UINT64_C(0x3fe84f35ef7589c1),
    UINT64_C(0x3fb917a6bc29b42c), UINT64_C(0x3fefd88da3d12526),
    UINT64_C(0xbfefd88da3d12526), UINT64_C(0x3fb917a6bc29b42c),
    UINT64_C(0x3feff621e3796d7e), UINT64_C(0x3fa92155f7a3667e),
    UINT64_C(0xbfa92155f7a3667e), UINT64_C(0x3feff621e3796d7e),
    UINT64_C(0x3fe5ce81809e95a0), UINT64_C(0x3fe7796574c4ceaf),
    UINT64_C(0xbfe7796574c4ceaf), UINT64_C(0x3fe5ce81809e95a0),
    UINT64_C(0x3fed19c259b23903), UINT64_C(0x3fdae889598d0480),
    UINT64_C(0xbfdae889598d0480), UINT64_C(0x3fed19c259b23903),
    UINT64_C(0x3fd58f9a75ab1fdd), UINT64_C(0x3fee381a013b8385),
    UINT64_C(0xbfee381a013b8385), UINT64_C(0x3fd58f9a75ab1fdd),
    UINT64_C(0x3fef0a7efb9230d7), UINT64_C(0x3fcc828d9b06f1eb),
    UINT64_C(0xbfcc828d9b06f1eb), UINT64_C(0x3fef0a7efb9230d7),
    UINT64_C(0x3fe0185086a19b26), UINT64_C(0x3feb9468ce5a006e),
    UINT64_C(0xbfeb9468ce5a006e), UINT64_C(0x3fe0185086a19b26),
    UINT64_C(0x3fe97a6b24603881), UINT64_C(0x3fe35f926165be25),
    UINT64_C(0xbfe35f926165be25), UINT64_C(0x3fe97a6b24603881),
    UINT64_C(0x3fc291ba7591c5ea), UINT64_C(0x3fefab56908c1a77),
    UINT64_C(0xbfefab56908c1a77), UINT64_C(0x3fc291ba7591c5ea),
    UINT64_C(0x3fefab56908c1a77), UINT64_C(0x3fc291ba7591c5ea),
    UINT64_C(0xbfc291ba7591c5ea), UINT64_C(0x3fefab56908c1a77),
    UINT64_C(0x3fe35f926165be25), UINT64_C(0x3fe97a6b24603881),
    UINT64_C(0xbfe97a6b24603881), UINT64_C(0x3fe35f926165be25),
    UINT64_C(0x3feb9468ce5a006e), UINT64_C(0x3fe0185086a19b26),
    UINT64_C(0xbfe0185086a19b26), UINT64_C(0x3feb9468ce5a006e),
    UINT64_C(0x3fcc828d9b06f1eb), UINT64_C(0x3fef0a7efb9230d7),
    UINT64_C(0xbfef0a7efb9230d7), UINT64_C(0x3fcc828d9b06f1eb),
    UINT64_C(0x3fee381a013b8385), UINT64_C(0x3fd58f9a75ab1fdd),
    UINT64_C(0xbfd58f9a75ab1fdd), UINT64_C(0x3fee381a013b8385),
    UINT64_C(0x3fdae889598d0480), UINT64_C(0x3fed19c259b23903),
    UINT64_C(0xbfed19c259b23903), UINT64_C(0x3fdae889598d0480),
    UINT64_C(0x3fe7796574c4ceaf), UINT64_C(0x3fe5ce81809e95a0),
    UINT64_C(0xbfe5ce81809e95a0), UINT64_C(0x3fe7796574c4ceaf),
    UINT64_C(0x3fa92155f7a3667e), UINT64_C(0x3feff621e3796d7e),
    UINT64_C(0xbfeff621e3796d7e), UINT64_C(0x3fa92155f7a3667e)
};

static void bench_fpr_fft64(uint64_t *f) {
    size_t hn = 32U;
    size_t t = 32U;
    unsigned u;
    size_t m;
    for (u = 1U, m = 2U; u < 6U; u++, m <<= 1) {
        size_t ht = t >> 1;
        size_t hm = m >> 1;
        size_t i1, j1;
        for (i1 = 0U, j1 = 0U; i1 < hm; i1++, j1 += t) {
            uint64_t s_re = BENCH_FPR_GM64[((m + i1) << 1) + 0U];
            uint64_t s_im = BENCH_FPR_GM64[((m + i1) << 1) + 1U];
            size_t j;
            for (j = j1; j < j1 + ht; j++) {
                uint64_t x_re = f[j], x_im = f[j + hn];
                uint64_t y_re = f[j + ht], y_im = f[j + ht + hn];
                uint64_t t_re = safe_falcon_fpr_sub(safe_falcon_fpr_mul(y_re, s_re), safe_falcon_fpr_mul(y_im, s_im));
                uint64_t t_im = safe_falcon_fpr_add(safe_falcon_fpr_mul(y_re, s_im), safe_falcon_fpr_mul(y_im, s_re));
                f[j] = safe_falcon_fpr_add(x_re, t_re);
                f[j + hn] = safe_falcon_fpr_add(x_im, t_im);
                f[j + ht] = safe_falcon_fpr_sub(x_re, t_re);
                f[j + ht + hn] = safe_falcon_fpr_sub(x_im, t_im);
            }
        }
        t = ht;
    }
}

static void bench_fpr_ifft64(uint64_t *f) {
    size_t hn = 32U;
    size_t t = 1U;
    size_t m = 64U;
    unsigned u;
    for (u = 6U; u > 1U; u--) {
        size_t hm = m >> 1;
        size_t dt = t << 1;
        size_t i1, j1;
        for (i1 = 0U, j1 = 0U; j1 < hn; i1++, j1 += dt) {
            uint64_t s_re = BENCH_FPR_GM64[((hm + i1) << 1) + 0U];
            uint64_t s_im = BENCH_FPR_GM64[((hm + i1) << 1) + 1U] ^ (UINT64_C(1) << 63);
            size_t j;
            for (j = j1; j < j1 + t; j++) {
                uint64_t x_re = f[j], x_im = f[j + hn];
                uint64_t y_re = f[j + t], y_im = f[j + t + hn];
                uint64_t d_re = safe_falcon_fpr_sub(x_re, y_re);
                uint64_t d_im = safe_falcon_fpr_sub(x_im, y_im);
                f[j] = safe_falcon_fpr_add(x_re, y_re);
                f[j + hn] = safe_falcon_fpr_add(x_im, y_im);
                f[j + t] = safe_falcon_fpr_sub(safe_falcon_fpr_mul(d_re, s_re), safe_falcon_fpr_mul(d_im, s_im));
                f[j + t + hn] = safe_falcon_fpr_add(safe_falcon_fpr_mul(d_re, s_im), safe_falcon_fpr_mul(d_im, s_re));
            }
        }
        t = dt;
        m = hm;
    }
    {
        size_t k;
        for (k = 0U; k < 64U; k++) {
            f[k] = safe_falcon_fpr_mul(f[k], UINT64_C(0x3fa0000000000000)); /* 1/32 */
        }
    }
}

SAFE_PQC_NOINLINE
static void upstream_fpr_babai_step64(
    int32_t *k_out,
    const uint64_t *F_in,
    const uint64_t *G_in,
    const uint64_t *f_fft,
    const uint64_t *g_fft,
    const uint64_t *invnorm_fft,
    uint64_t *scratch_2n
) {
    uint64_t *tF = scratch_2n;
    uint64_t *tG = scratch_2n + 64U;
    size_t u;
    memcpy(tF, F_in, 64U * sizeof(uint64_t));
    memcpy(tG, G_in, 64U * sizeof(uint64_t));
    bench_fpr_fft64(tF);
    bench_fpr_fft64(tG);
    upstream_fpr_add_muladj_fft(tG, tF, tG, f_fft, g_fft, 6U);
    for (u = 0U; u < 32U; u++) {
        tG[u] = safe_falcon_fpr_mul(tG[u], invnorm_fft[u]);
        tG[u + 32U] = safe_falcon_fpr_mul(tG[u + 32U], invnorm_fft[u]);
    }
    bench_fpr_ifft64(tG);
    for (u = 0U; u < 64U; u++) {
        uint64_t xv = safe_falcon_fpr_mul(tG[u], UINT64_C(0x4030000000000000)); /* * 16.0 */
        k_out[u] = (int32_t)safe_falcon_fpr_rint(xv);
    }
}

/* Embedded Falcon-512 KAT basis for realistic NTRUSolve microbenchmarking. */
static const int8_t BENCH_F512[512] = {
       4,   -4,    0,   -6,    6,   -6,    2,    1,   -8,    0,   -2,    0,   -1,   -1,   -4,    8,
      -5,    3,   -2,    2,    0,   -5,   -2,   -1,    3,   -4,   -5,   -1,    8,    1,    1,    7,
       5,    1,    6,    2,   -1,  -13,    1,   -4,    9,   -4,   -2,    4,   -4,    0,   -1,   -1,
      -3,    2,    1,    1,    1,    3,   -3,    2,   -1,   -1,   -5,    9,    4,   -7,   -3,   -8,
      -3,   -2,   -3,   -6,   -6,   -3,   -2,   -2,    2,    1,  -10,   -2,   -2,    4,    2,    0,
      -2,   -2,    4,   -3,    5,    2,   -2,    3,    8,    1,    8,   -3,   -4,    2,    7,   -5,
      -4,   -2,   -2,   -3,    5,   -5,    0,   -3,   -5,    3,   -6,   -2,    3,    0,    3,    1,
       2,   -2,    1,    6,   -1,   -7,    0,   -5,    3,   -5,    9,    0,    1,    5,   -4,    0,
       5,   -1,    4,    3,    5,   -6,    2,    0,   -7,    1,    0,    0,    2,    4,    1,   -7,
      -3,    4,    4,   -2,   -7,   -5,    6,    3,    2,   -5,    6,   -1,   -1,   -4,    1,    2,
       1,    2,  -10,   -9,   -9,   -1,    3,   -2,   -2,   -6,    1,   -2,   -4,   -1,    2,    3,
       8,    2,    1,   -1,    8,    0,    7,    3,    1,    5,    0,   -7,    1,   -6,   -4,    4,
       2,    0,    0,   -3,    2,    0,   -3,    0,    7,   -1,   -1,   -7,    2,    5,    3,    0,
       1,    6,   -2,   -1,    2,    0,   -1,   -3,   -6,   -5,   -5,   -4,    0,    1,    7,    1,
      -3,    2,    2,   -5,    0,   -4,    3,   -4,    5,    3,    4,    7,   -2,   15,   -3,    1,
       1,    4,    5,   -9,   -3,    4,    2,   -4,   -4,   -3,   -1,   -4,    3,   -1,    1,   -8,
      -4,   -1,    0,   -3,    1,   -1,    3,    3,    3,   -3,   -6,   -7,    7,    0,   -6,    2,
      -1,    4,    7,    1,    4,    0,    1,    6,   -1,   -2,   -2,    5,    0,    6,   -3,   -2,
      -5,    3,   -1,    0,    5,   -2,    8,   -5,   -4,    1,   -3,    8,    2,   -4,    1,    6,
       0,    0,   -1,    0,   -4,   -5,   -2,    3,   -2,    5,    1,    4,    5,   -4,    4,   -1,
       4,   -5,   -2,    1,    3,   -5,    1,    2,   -2,    0,   -5,    1,    8,   -3,   -4,    3,
      -2,   -3,   -4,    4,    3,   -2,    6,   -3,   -2,    4,    0,   -2,    0,   -5,    1,   -9,
       5,    6,   -2,   -6,    1,    5,   -1,   -7,    1,    2,    5,    2,    0,   -1,    0,   -2,
      -4,   -1,   -8,    5,   -5,    9,   -4,   -4,    2,   -5,   -1,    0,    1,    4,    3,    1,
      -2,   -7,   -8,   -4,   -4,    4,    3,   -1,    4,   -1,   -1,    1,    0,    6,    1,    0,
      -6,   -2,    0,   -3,    0,   -1,   -1,    0,    3,   -5,   -2,   -5,    6,    2,   -4,   -3,
       4,   -8,    1,   -1,    4,   -3,    5,   -2,    8,    7,   -1,   -3,   -3,   -2,    0,   -4,
       4,    0,   -6,   -4,   -2,    5,    8,   -3,    3,   -1,    0,   -5,   -5,    0,    2,   -5,
      -2,   -3,    1,    6,    3,    1,   -3,    4,   -3,    0,   -7,   -1,   -3,    1,   -5,    1,
      -4,   -2,    2,    4,    0,    1,    5,    2,    2,   -3,   -5,   -8,    4,   -2,   -3,    2,
       2,    0,    8,   -5,    2,   -7,    0,    3,   -1,    0,    4,   -3,    1,   -2,   -4,   -6,
      -5,    0,   -4,    1,   -3,    9,    1,   -3,   -2,   -3,    5,   -1,   -4,   -7,    1,    1
};

static const int8_t BENCH_G512[512] = {
      -6,   -2,    4,   -8,   -4,    2,    3,    4,    1,   -1,    3,    0,    2,    3,   -3,    1,
      -7,   -5,    3,   -3,   -1,    3,   -3,    8,   -6,   -6,    0,    6,    4,    7,    3,    5,
       0,   -5,   -3,   -5,    7,    3,   -1,   -4,    3,    4,   -1,    1,    3,   -3,   -4,   -4,
       4,   -5,   -1,    3,    7,   -2,   -4,   -2,   -3,   -1,   -2,   -1,   -2,   -6,   -7,   -3,
      -6,   -3,   -6,    4,   -1,   -5,    1,    4,   -4,    3,   -1,   -6,    6,   -2,    2,   -6,
       5,   -7,    8,   -3,    0,   -2,    0,    7,    1,    3,    6,    4,   -5,    2,    2,    2,
       4,   -4,   -5,   -4,   -3,    4,   -7,    7,   -6,   -2,   -7,    1,   -2,   -2,   -3,    1,
       3,    7,    0,   -1,   -5,    4,   -8,   -8,    0,    3,    6,   -3,    2,    6,   -1,    1,
      -5,   -4,    2,   -3,    8,   -2,    2,    3,    0,    1,    6,    4,    4,   -4,   -1,   -3,
      -2,   -5,    3,    9,    0,    4,   -1,    1,   -4,    0,    3,    0,   -2,    8,    0,    1,
       0,   -1,    1,    9,   -1,   -4,   -1,    3,    5,   -2,   -2,    1,   -1,    1,   -1,    0,
       1,    0,   -6,   -2,    0,    7,   -3,   -4,   -1,   -6,   -2,    5,   -2,    0,    4,   -3,
      -5,    0,    1,   -1,   -3,    5,    5,   -4,   -4,   -5,   -1,    9,   -1,   -5,   -7,   -1,
      -2,    4,    2,    5,   -4,   -1,   -5,    8,   -3,   -6,   -2,    1,   -2,    1,    1,    4,
      -4,   -1,    4,    1,    1,    0,   -5,    1,    7,    2,   -3,    3,   -2,   -4,    1,   -6,
      -1,   -3,    7,    6,    0,   -2,    2,   -6,   -4,   -3,    2,   -7,    7,    0,  -11,   -1,
       3,    4,    0,    6,   -8,   -4,   -1,    1,    0,   -3,    7,    0,    0,   -2,   -1,   -4,
       0,   -1,   -3,    7,   -6,   -2,   -2,   -1,    0,   -2,    8,   -6,    4,    4,    6,   -2,
      -1,    0,  -13,    1,    2,    0,    5,   -7,    3,   -2,   -6,   -3,   -4,    4,   -1,    1,
       3,   -6,    1,   -5,   -8,    2,  -11,   -1,    2,   -2,    0,    0,    1,    1,   -4,   -5,
       0,    1,    0,    1,   -6,   -2,    2,    0,    7,    1,   -1,    1,   -2,    1,   -3,    1,
       2,    1,   -7,   -2,    2,   -1,    4,    1,   -2,   -2,    0,    4,   -3,   -6,    2,    3,
       1,    1,   -4,    6,   -2,   -4,   -3,    0,    4,   -5,    0,    1,    8,    2,    2,   -1,
       1,   -2,   -4,   -1,    4,    4,   -1,    7,    2,   -1,   -3,   -8,    3,    1,    1,    0,
      -1,    1,   -7,   -8,    2,    1,   -2,    1,    0,    4,    1,    1,   -2,   -1,   -5,    3,
      -4,   -1,   -1,   -8,    2,   -4,    3,    2,   -5,    0,    1,    5,    2,   -5,   -2,    3,
       7,    5,    6,    5,   -2,    1,    3,   -7,    7,   -3,   -8,   -2,    2,    3,    3,    5,
      -2,   -4,   -1,    7,   -2,    7,   -3,   -2,    0,    3,    5,    0,    0,    4,    8,   -1,
      -5,    3,   -2,   -2,   -5,   -5,   -2,    2,    5,   -8,   -1,   -2,   -4,    6,    0,    6,
      -5,   -1,   -5,   -6,    9,    5,   -2,    4,   -1,   -8,   -2,   -2,    1,   -8,   -5,    6,
      -1,    0,    5,   -6,   -3,   -3,   -2,   -6,   -2,    0,   -1,   -3,    7,   -3,   -1,    3,
       6,    3,   -2,   -4,    2,    1,   -1,   11,    3,    4,   -1,   -6,    1,    2,    3,    3
};

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    size_t iters_div = quick ? 20000U : 1000000U;
    size_t iters_divrem = quick ? 50000U : 10000000U;
    size_t iters_muladj = quick ? 100U : 5000U;
    size_t iters_babai = quick ? 20U : 1000U;
    size_t iters_ntru = quick ? 1U : 25U;

    uint64_t sink = UINT64_C(0);
    double dsink = 0.0;
    double t0;
    double t1;

    printf("=== safe-pqc Falcon / FN-DSA Head-to-Head Microbenchmarks ===\n\n");
    printf("%-46s | %12s | %12s | %10s | %s\n",
           "Building Block", "Upstream", "safe-pqc", "Ratio", "DIV / FPU Gate");
    printf("-----------------------------------------------+--------------+--------------+------------+-----------------\n");

    /* 1. Hardware FPU double div & FPEMU 55-step fpr_div vs safe_falcon_fpr_div */
    {
        uint64_t x = UINT64_C(0x40c8008000000000); /* 12289.0 */
        uint64_t y = UINT64_C(0x400921fb54442d18); /* pi */
        double dx = 12289.0;
        double dy = 3.141592653589793;
        double ns_fpu;
        double ns_fpemu;
        double ns_safe;
        size_t i;

        t0 = now_ns();
        for (i = 0U; i < iters_div; i++) {
            double q = upstream_fpu_div(dx + (double)(i & 7U), dy);
            dsink += q;
        }
        t1 = now_ns();
        ns_fpu = (t1 - t0) / (double)iters_div;

        t0 = now_ns();
        for (i = 0U; i < iters_div; i++) {
            uint64_t xi = SAFE_PQC_BARRIER_U64(x ^ (uint64_t)(i & 255U));
            uint64_t yi = SAFE_PQC_BARRIER_U64(y);
            sink ^= upstream_fpemu_fpr_div(xi, yi);
        }
        t1 = now_ns();
        ns_fpemu = (t1 - t0) / (double)iters_div;

        t0 = now_ns();
        for (i = 0U; i < iters_div; i++) {
            uint64_t xi = SAFE_PQC_BARRIER_U64(x ^ (uint64_t)(i & 255U));
            uint64_t yi = SAFE_PQC_BARRIER_U64(y);
            sink ^= safe_falcon_fpr_div(xi, yi);
        }
        t1 = now_ns();
        ns_safe = (t1 - t0) / (double)iters_div;

        printf("%-46s | %9.2f ns | %9.2f ns | %9.2fx | 1 FDIV -> 0 DIV\n",
               "fpr_div (vs hardware FPU double x/y)", ns_fpu, ns_safe, ns_safe / (ns_fpu > 0.0 ? ns_fpu : 1.0));
        printf("%-46s | %9.2f ns | %9.2f ns | %9.2fx | 0 DIV / 0 FPU\n",
               "fpr_div (vs upstream 55-step FPEMU)", ns_fpemu, ns_safe, ns_safe / (ns_fpemu > 0.0 ? ns_fpemu : 1.0));
    }

    /* 2. FN-DSA Q32.32 inner_fxr_div vs safe_fndsa_fxr_div */
    {
        uint64_t fx = UINT64_C(0x00000123456789ab);
        uint64_t fy = UINT64_C(0x00000456789abcde);
        double ns_up;
        double ns_safe;
        size_t i;

        t0 = now_ns();
        for (i = 0U; i < iters_div; i++) {
            uint64_t xi = SAFE_PQC_BARRIER_U64(fx + (uint64_t)(i & 1023U));
            uint64_t yi = SAFE_PQC_BARRIER_U64(fy);
            sink ^= upstream_fndsa_fxr_div(xi, yi);
        }
        t1 = now_ns();
        ns_up = (t1 - t0) / (double)iters_div;

        t0 = now_ns();
        for (i = 0U; i < iters_div; i++) {
            uint64_t xi = SAFE_PQC_BARRIER_U64(fx + (uint64_t)(i & 1023U));
            uint64_t yi = SAFE_PQC_BARRIER_U64(fy);
            sink ^= safe_fndsa_fxr_div(xi, yi);
        }
        t1 = now_ns();
        ns_safe = (t1 - t0) / (double)iters_div;

        printf("%-46s | %9.2f ns | %9.2f ns | %9.2fx | 0 DIV / 0 FPU\n",
               "fxr_div Q32.32 (c-fn-dsa inner_fxr_div)", ns_up, ns_safe, ns_safe / (ns_up > 0.0 ? ns_up : 1.0));
    }

    /* 3. RNS scale_k / 31, % 31 (-Os idiv/sdiv) vs safe_falcon_divrem31 (serial latency chain) */
    {
        double ns_up;
        double ns_safe;
        uint32_t chain = UINT32_C(1229);
        size_t i;

        t0 = now_ns();
        for (i = 0U; i < iters_divrem; i++) {
            uint32_t q = 0U;
            uint32_t r = 0U;
            upstream_divrem31_idiv((int)chain, &q, &r);
            chain = ((uint32_t)i + (q ^ r)) & UINT32_C(8191);
        }
        t1 = now_ns();
        sink ^= (uint64_t)chain;
        ns_up = (t1 - t0) / (double)iters_divrem;

        chain = UINT32_C(1229);
        t0 = now_ns();
        for (i = 0U; i < iters_divrem; i++) {
            uint32_t q = 0U;
            uint32_t r = 0U;
            safe_falcon_divrem31(chain, &q, &r);
            chain = ((uint32_t)i + (q ^ r)) & UINT32_C(8191);
        }
        t1 = now_ns();
        sink ^= (uint64_t)chain;
        ns_safe = (t1 - t0) / (double)iters_divrem;

        printf("%-46s | %9.2f ns | %9.2f ns | %9.2fx | 1 IDIV -> 0 DIV\n",
               "scale_k / 31, % 31 (-Os keygen.c:3259)", ns_up, ns_safe, ns_safe / (ns_up > 0.0 ? ns_up : 1.0));
    }

    /* 4. 2D Babai inner product (N = 256, logn = 8): 53-bit fpr vs posit64(es=2) + quire512 */
    {
        enum { LOGN = 8U, N = 256U };
        uint64_t fpr_F[N], fpr_G[N], fpr_f[N], fpr_g[N], fpr_d[N];
        safe_posit64_t pos_F[N], pos_G[N], pos_f[N], pos_g[N], pos_d[N];
        double us_up;
        double us_safe;
        size_t i;

        for (i = 0U; i < N; i++) {
            int64_t v1 = (int64_t)BENCH_F512[i];
            int64_t v2 = (int64_t)BENCH_G512[i];
            fpr_F[i] = safe_falcon_fpr_scaled(v1 * 17, -6);
            fpr_G[i] = safe_falcon_fpr_scaled(v2 * 19, -6);
            fpr_f[i] = safe_falcon_fpr_scaled(v1, -4);
            fpr_g[i] = safe_falcon_fpr_scaled(v2, -4);

            pos_F[i] = safe_posit64_from_scaled_i64(v1 * 17, -6, 2U);
            pos_G[i] = safe_posit64_from_scaled_i64(v2 * 19, -6, 2U);
            pos_f[i] = safe_posit64_from_scaled_i64(v1, -4, 2U);
            pos_g[i] = safe_posit64_from_scaled_i64(v2, -4, 2U);
        }

        t0 = now_ns();
        for (i = 0U; i < iters_muladj; i++) {
            fpr_F[0] = SAFE_PQC_BARRIER_U64(fpr_F[0]);
            upstream_fpr_add_muladj_fft(fpr_d, fpr_F, fpr_G, fpr_f, fpr_g, LOGN);
            sink ^= fpr_d[i & (N - 1U)];
        }
        t1 = now_ns();
        us_up = ((t1 - t0) / (double)iters_muladj) * 1.0e-3;

        t0 = now_ns();
        for (i = 0U; i < iters_muladj; i++) {
            pos_F[0] = SAFE_PQC_BARRIER_U64(pos_F[0]);
            safe_falcon_posit_add_muladj_fft(pos_d, pos_F, pos_G, pos_f, pos_g, LOGN);
            sink ^= pos_d[i & (N - 1U)];
        }
        t1 = now_ns();
        us_safe = ((t1 - t0) / (double)iters_muladj) * 1.0e-3;

        printf("%-46s | %9.2f us | %9.2f us | %9.2fx | Exact quire512\n",
               "Babai poly_add_muladj_fft (N=256)", us_up, us_safe, us_safe / (us_up > 0.0 ? us_up : 1.0));
    }

    /* 5. Babai reduction step (N = 64, logn = 6): 53-bit fpr vs posit64(es=2) + quire512 */
    {
        enum { LOGN = 6U, N = 64U };
        uint64_t fpr_F[N], fpr_G[N], fpr_f[N], fpr_g[N], fpr_inv[N / 2U], fpr_scr[2U * N];
        safe_posit64_t pos_F[N], pos_G[N], pos_f[N], pos_g[N], pos_inv[N / 2U], pos_scr[2U * N];
        int32_t k_out[N];
        double us_up;
        double us_safe;
        size_t i;

        for (i = 0U; i < N; i++) {
            fpr_F[i] = safe_falcon_fpr_scaled((int64_t)BENCH_F512[i] * 3, -5);
            fpr_G[i] = safe_falcon_fpr_scaled((int64_t)BENCH_G512[i] * 3, -5);
            fpr_f[i] = safe_falcon_fpr_scaled((int64_t)BENCH_F512[i], -4);
            fpr_g[i] = safe_falcon_fpr_scaled((int64_t)BENCH_G512[i], -4);

            pos_F[i] = safe_posit64_from_scaled_i64((int64_t)BENCH_F512[i] * 3, -5, 2U);
            pos_G[i] = safe_posit64_from_scaled_i64((int64_t)BENCH_G512[i] * 3, -5, 2U);
            pos_f[i] = safe_posit64_from_scaled_i64((int64_t)BENCH_F512[i], -4, 2U);
            pos_g[i] = safe_posit64_from_scaled_i64((int64_t)BENCH_G512[i], -4, 2U);
        }
        bench_fpr_fft64(fpr_f);
        bench_fpr_fft64(fpr_g);
        for (i = 0U; i < N / 2U; i++) {
            uint64_t an = safe_falcon_fpr_add(
                safe_falcon_fpr_mul(fpr_f[i], fpr_f[i]),
                safe_falcon_fpr_mul(fpr_f[i + 32U], fpr_f[i + 32U])
            );
            uint64_t bn = safe_falcon_fpr_add(
                safe_falcon_fpr_mul(fpr_g[i], fpr_g[i]),
                safe_falcon_fpr_mul(fpr_g[i + 32U], fpr_g[i + 32U])
            );
            fpr_inv[i] = safe_falcon_fpr_div(UINT64_C(0x3ff0000000000000), safe_falcon_fpr_add(an, bn));
        }
        safe_falcon_posit_fft(pos_f, LOGN);
        safe_falcon_posit_fft(pos_g, LOGN);
        safe_falcon_posit_invnorm2_fft(pos_inv, pos_f, pos_g, LOGN);

        t0 = now_ns();
        for (i = 0U; i < iters_babai; i++) {
            fpr_F[0] = SAFE_PQC_BARRIER_U64(fpr_F[0]);
            upstream_fpr_babai_step64(k_out, fpr_F, fpr_G, fpr_f, fpr_g, fpr_inv, fpr_scr);
            sink ^= (uint64_t)(uint32_t)k_out[i & (N - 1U)];
        }
        t1 = now_ns();
        us_up = ((t1 - t0) / (double)iters_babai) * 1.0e-3;

        t0 = now_ns();
        for (i = 0U; i < iters_babai; i++) {
            pos_F[0] = SAFE_PQC_BARRIER_U64(pos_F[0]);
            (void)safe_falcon_posit_babai_reduce_step(
                k_out, pos_F, pos_G, pos_f, pos_g, pos_inv, -4, LOGN, pos_scr
            );
            sink ^= (uint64_t)(uint32_t)k_out[i & (N - 1U)];
        }
        t1 = now_ns();
        us_safe = ((t1 - t0) / (double)iters_babai) * 1.0e-3;

        printf("%-46s | %9.2f us | %9.2f us | %9.2fx | 0 DIV + wipe\n",
               "Babai reduce step (N=64, FFT+muladj+iFFT)", us_up, us_safe, us_safe / (us_up > 0.0 ? us_up : 1.0));
    }

    {
        size_t tmp_bytes = SAFE_FALCON_NTRU_TMP_BYTES(9U);
        uint8_t *tmp = (uint8_t *)malloc(tmp_bytes);
        int8_t F_out[512], G_out[512];
        double ms_fpr;
        double ms_pos;
        size_t i;

        if (tmp == NULL) {
            return EXIT_FAILURE;
        }

        t0 = now_ns();
        for (i = 0U; i < iters_ntru; i++) {
            (void)safe_falcon_ntru_solve_fpr_ct(9U, F_out, G_out, BENCH_F512, BENCH_G512, 127, tmp, tmp_bytes, NULL);
            sink ^= (uint64_t)(uint8_t)F_out[i & 511U];
        }
        t1 = now_ns();
        ms_fpr = ((t1 - t0) / (double)iters_ntru) * 1.0e-6;

        t0 = now_ns();
        for (i = 0U; i < iters_ntru; i++) {
            (void)safe_falcon_ntru_solve_posit(9U, F_out, G_out, BENCH_F512, BENCH_G512, 127, tmp, tmp_bytes);
            sink ^= (uint64_t)(uint8_t)F_out[i & 511U];
        }
        t1 = now_ns();
        ms_pos = ((t1 - t0) / (double)iters_ntru) * 1.0e-6;

        printf("%-46s | %9.2f ms | %9.2f ms | %9.2fx | Seed 50 rescued\n",
               "Falcon-512 full NTRUSolve (53b fpr vs posit64)", ms_fpr, ms_pos, ms_pos / (ms_fpr > 0.0 ? ms_fpr : 1.0));
        free(tmp);
    }

    printf("\n(accumulator sink: 0x%016llx / %.3e)\n", (unsigned long long)sink, dsink);
    return EXIT_SUCCESS;
}
