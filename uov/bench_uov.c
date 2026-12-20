/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream pqov 15-step scalar divsteps
 * GF(256) inversion against safe_uov_gf256_inv (single, 64-element batch, and
 * 256-element batch) and upstream unzeroized Gaussian solvers against hardened
 * safe_uov_gf16mat_solve_ct (64x64) and safe_uov_gf256mat_solve_ct (44, 72, 96).
 */

#if !defined(_MSC_VER) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_uov.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(SAFE_UOV_FORCE_PORTABLE)
#if defined(__AVX2__)
#define BENCH_UOV_AVX2 1
#include <immintrin.h>
#endif
#endif

static double now_ns(void) {
#if defined(CLOCK_MONOTONIC) && !defined(_MSC_VER)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
    }
#endif
    return ((double)clock() / (double)CLOCKS_PER_SEC) * 1.0e9;
}

/* =========================================================================
 * Upstream Baseline: 15-Iteration Scalar divsteps gf256_inv (gf16.h:153-186)
 * Used as gf256_inv_sse fallback in upstream SSSE3, AVX2, and NEON builds.
 * ========================================================================= */

#define BENCH_UOV_GF256_ROW_PAD ((SAFE_UOV_MAX_O + 1U + 31U) & ~31U)

SAFE_PQC_INLINE uint8_t upstream_gf256_inv_divsteps(uint8_t a) {
    uint16_t f = UINT16_C(0x011B);
    uint16_t g = (uint16_t)(((uint16_t)a) << 1);
    int16_t delta = 1;
    uint16_t r = UINT16_C(0x0100);
    uint16_t v = UINT16_C(0);
    int i;

    for (i = 0; i < 15; i++) {
        uint16_t g0 = (uint16_t)safe_uov_bit_mask_u32((uint32_t)g, 8U);
        uint16_t minus_delta = (uint16_t)(0U - (uint16_t)delta);
        uint16_t swap = (uint16_t)safe_uov_bit_mask_u32((uint32_t)minus_delta, 15U) & g0;
        uint16_t f_g = (uint16_t)(f ^ g);
        uint16_t v_r = (uint16_t)(v ^ r);

        delta = (int16_t)((uint16_t)(swap & (uint16_t)(minus_delta << 1)) + (uint16_t)delta + UINT16_C(1));
        g ^= (uint16_t)(f & g0);
        f ^= (uint16_t)(f_g & swap);
        r ^= (uint16_t)(v & g0);
        v ^= (uint16_t)(v_r & swap);
        g = (uint16_t)(g << 1);
        v = (uint16_t)(v >> 1);
    }
    return (uint8_t)(v & UINT16_C(0xFF));
}

static SAFE_PQC_NOINLINE void upstream_gf256_inv_batch_divsteps(
    uint8_t *out,
    const uint8_t *in,
    size_t len
) {
    size_t i;
    for (i = 0U; i < len; i++) {
        out[i] = upstream_gf256_inv_divsteps(in[i]);
    }
}

/* =========================================================================
 * Upstream Unzeroized Gaussian Solver Baselines (Using divsteps on GF(256))
 * ========================================================================= */

#if defined(BENCH_UOV_AVX2)

SAFE_PQC_ALIGN64 static const uint8_t up_pat0[32] = {
    0,0xff,0,0xff,0,0xff,0,0xff, 0,0xff,0,0xff,0,0xff,0,0xff,
    0,0xff,0,0xff,0,0xff,0,0xff, 0,0xff,0,0xff,0,0xff,0,0xff
};
SAFE_PQC_ALIGN64 static const uint8_t up_pat1[32] = {
    0,0,0xff,0xff,0,0,0xff,0xff, 0,0,0xff,0xff,0,0,0xff,0xff,
    0,0,0xff,0xff,0,0,0xff,0xff, 0,0,0xff,0xff,0,0,0xff,0xff
};
SAFE_PQC_ALIGN64 static const uint8_t up_pat2[32] = {
    0,0,0,0,0xff,0xff,0xff,0xff, 0,0,0,0,0xff,0xff,0xff,0xff,
    0,0,0,0,0xff,0xff,0xff,0xff, 0,0,0,0,0xff,0xff,0xff,0xff
};
SAFE_PQC_ALIGN64 static const uint8_t up_pat3[32] = {
    0,0,0,0,0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
    0,0,0,0,0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff
};

static uint8_t up_xt256(uint8_t v) {
    uint32_t hi = UINT32_C(0) - ((uint32_t)v >> 7);
    return (uint8_t)(((uint32_t)v << 1) ^ (UINT32_C(0x1B) & hi));
}

static uint8_t up_xt16(uint8_t v) {
    uint32_t hi = UINT32_C(0) - (((uint32_t)v >> 3) & 1U);
    return (uint8_t)((((uint32_t)v << 1) ^ (UINT32_C(0x03) & hi)) & 0x0FU);
}

static void up_mt256(uint8_t b, __m256i *ml, __m256i *mh) {
    uint8_t b0 = b;
    uint8_t b1 = up_xt256(b0);
    uint8_t b2 = up_xt256(b1);
    uint8_t b3 = up_xt256(b2);
    uint8_t b4 = up_xt256(b3);
    uint8_t b5 = up_xt256(b4);
    uint8_t b6 = up_xt256(b5);
    uint8_t b7 = up_xt256(b6);
    __m256i p0 = _mm256_load_si256((const __m256i *)(const void *)up_pat0);
    __m256i p1 = _mm256_load_si256((const __m256i *)(const void *)up_pat1);
    __m256i p2 = _mm256_load_si256((const __m256i *)(const void *)up_pat2);
    __m256i p3 = _mm256_load_si256((const __m256i *)(const void *)up_pat3);
    *ml = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b0), p0), _mm256_and_si256(_mm256_set1_epi8((char)b1), p1)),
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b2), p2), _mm256_and_si256(_mm256_set1_epi8((char)b3), p3))
    );
    *mh = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b4), p0), _mm256_and_si256(_mm256_set1_epi8((char)b5), p1)),
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b6), p2), _mm256_and_si256(_mm256_set1_epi8((char)b7), p3))
    );
}

static void up_mt16(uint8_t b, __m256i *ml, __m256i *mh) {
    uint8_t b0 = (uint8_t)(b & 0x0FU);
    uint8_t b1 = up_xt16(b0);
    uint8_t b2 = up_xt16(b1);
    uint8_t b3 = up_xt16(b2);
    __m256i p0 = _mm256_load_si256((const __m256i *)(const void *)up_pat0);
    __m256i p1 = _mm256_load_si256((const __m256i *)(const void *)up_pat1);
    __m256i p2 = _mm256_load_si256((const __m256i *)(const void *)up_pat2);
    __m256i p3 = _mm256_load_si256((const __m256i *)(const void *)up_pat3);
    *ml = _mm256_xor_si256(
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b0), p0), _mm256_and_si256(_mm256_set1_epi8((char)b1), p1)),
        _mm256_xor_si256(_mm256_and_si256(_mm256_set1_epi8((char)b2), p2), _mm256_and_si256(_mm256_set1_epi8((char)b3), p3))
    );
    *mh = _mm256_slli_epi16(*ml, 4);
}

static __m256i up_lm(__m256i ml, __m256i mh, __m256i v, __m256i m0f) {
    return _mm256_xor_si256(
        _mm256_shuffle_epi8(ml, _mm256_and_si256(v, m0f)),
        _mm256_shuffle_epi8(mh, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f))
    );
}

/* Upstream AVX2 64x64 GF(16) solver (allocating 64 x __m256i vec[64], unzeroized). */
static SAFE_PQC_NOINLINE unsigned upstream_gf16mat_solve_64x64(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b
) {
    SAFE_PQC_ALIGN64 uint8_t mat[64 * 32];
    SAFE_PQC_ALIGN64 __m256i vec[64];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m128i inv_t = _mm_setr_epi8(0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8);
    uint8_t rr8 = 1U;
    unsigned i;
    unsigned j;

    memset(mat, 0, sizeof(mat));
    memset(vec, 0, sizeof(vec));
    for (i = 0U; i < 64U; i++) {
        for (j = 0U; j < 64U; j++) {
            uint8_t v = (uint8_t)((col_mat_a[j * 32U + (i >> 1)] >> ((i & 1U) << 2)) & 0x0FU);
            unsigned sh = (j & 1U) << 2;
            mat[i * 32U + (j >> 1)] |= (uint8_t)(v << sh);
        }
        ((uint8_t *)vec)[32U * i] = (uint8_t)((b[i >> 1] >> ((i & 1U) << 2)) & 0x0FU);
    }

    for (i = 0U; i < 64U; i++) {
        __m256i rowi = _mm256_load_si256((const __m256i *)(const void *)(mat + i * 32U));
        uint8_t pivi = (uint8_t)((mat[i * 32U + (i >> 1)] >> ((i & 1U) << 2)) & 0x0FU);
        __m256i ml;
        __m256i mh;
        uint8_t inv_p;

        for (j = i + 1U; j < 64U; j++) {
            uint8_t pivj = (uint8_t)((mat[j * 32U + (i >> 1)] >> ((i & 1U) << 2)) & 0x0FU);
            uint8_t mask = (uint8_t)(((int)pivi - 1) >> 4);
            __m256i mz = _mm256_set1_epi8((char)mask);
            pivi ^= (uint8_t)(mask & pivj);
            vec[i] = _mm256_xor_si256(vec[i], _mm256_and_si256(mz, vec[j]));
            rowi = _mm256_xor_si256(rowi, _mm256_and_si256(mz, _mm256_load_si256((const __m256i *)(const void *)(mat + j * 32U))));
            _mm256_store_si256((__m256i *)(void *)(mat + i * 32U), rowi);
        }
        rr8 &= (uint8_t)(~((uint8_t)(((int)pivi - 1) >> 4)));
        inv_p = (uint8_t)((uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(inv_t, _mm_set1_epi8((char)pivi))) & 0x0FU);
        up_mt16(inv_p, &ml, &mh);
        rowi = up_lm(ml, mh, rowi, m0f);
        _mm256_store_si256((__m256i *)(void *)(mat + i * 32U), rowi);
        vec[i] = _mm256_shuffle_epi8(ml, vec[i]);

        for (j = i + 1U; j < 64U; j++) {
            uint8_t pivj = (uint8_t)((mat[j * 32U + (i >> 1)] >> ((i & 1U) << 2)) & 0x0FU);
            __m256i rowj = _mm256_load_si256((const __m256i *)(const void *)(mat + j * 32U));
            up_mt16(pivj, &ml, &mh);
            rowj = _mm256_xor_si256(rowj, up_lm(ml, mh, rowi, m0f));
            _mm256_store_si256((__m256i *)(void *)(mat + j * 32U), rowj);
            vec[j] = _mm256_xor_si256(vec[j], _mm256_shuffle_epi8(ml, vec[i]));
        }
    }
    if ((rr8 & 1U) == 0U) return 0U;

    memset(sol, 0, 32U);
    for (i = 0U; i < 64U; i++) {
        uint8_t v = (uint8_t)(((const uint8_t *)vec)[32U * i] & 0x0FU);
        sol[i >> 1] |= (uint8_t)(v << ((i & 1U) << 2));
    }
    safe_uov_gf16mat_back_substitute_ref(sol, mat, 64U);
    return 1U;
}

/* Upstream AVX2 GF(256) solver (calling scalar 15-step divsteps gf256_inv_sse, unzeroized). */
static SAFE_PQC_NOINLINE unsigned upstream_gf256mat_solve(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * BENCH_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t row_out[SAFE_UOV_MAX_O * SAFE_UOV_MAX_O];
    SAFE_PQC_ALIGN64 uint8_t column[BENCH_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t temp[BENCH_UOV_GF256_ROW_PAD];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    unsigned width = (len + 1U + 31U) & ~31U;
    unsigned offset = width - (len + 1U);
    unsigned n_ymm = width >> 5;
    unsigned rr8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    memset(mat, 0, (size_t)len * (size_t)width);
    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        for (j = 0U; j < len; j++) {
            ai[offset + j] = col_mat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        ai[offset + len] = b[i];
    }

    for (i = 0U; i < len; i++) {
        uint8_t *mi = mat + (size_t)i * (size_t)width;
        unsigned idx = offset + i;
        unsigned k_start = idx >> 5;
        uint8_t inv_p;
        __m256i ml;
        __m256i mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            uint8_t zmask = (mi[idx] == 0U) ? 0xFFU : 0x00U;
            __m256i vm = _mm256_set1_epi8((char)zmask);
            for (k = k_start; k < n_ymm; k++) {
                __m256i pi = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
                __m256i pj = _mm256_load_si256((const __m256i *)(const void *)(mj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(mi + 32U * k), _mm256_xor_si256(pi, _mm256_and_si256(vm, pj)));
            }
        }
        rr8 &= (unsigned)safe_uov_gf256_is_nonzero(mi[idx]);
        inv_p = upstream_gf256_inv_divsteps(mi[idx]);
        up_mt256(inv_p, &ml, &mh);
        for (k = k_start; k < n_ymm; k++) {
            __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(mi + 32U * k), up_lm(ml, mh, ri, m0f));
        }
        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            up_mt256(mj[idx], &ml, &mh);
            for (k = k_start; k < n_ymm; k++) {
                __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
                __m256i rj = _mm256_load_si256((const __m256i *)(const void *)(mj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(mj + 32U * k), _mm256_xor_si256(rj, up_lm(ml, mh, ri, m0f)));
            }
        }
    }
    if (rr8 == 0U) return 0U;

    memset(column, 0, sizeof(column));
    memset(temp, 0, sizeof(temp));
    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width;
        memcpy(row_out + (size_t)i * (size_t)len, ai + offset, (size_t)len);
        temp[i] = ai[offset + len];
    }
    for (i = len - 1U; i > 0U; i--) {
        unsigned ny = ((i + 31U) & ~31U) >> 5;
        __m256i ml;
        __m256i mh;
        for (j = 0U; j < i; j++) column[j] = row_out[(size_t)j * (size_t)len + (size_t)i];
        column[i] = 0U;
        up_mt256(temp[i], &ml, &mh);
        for (k = 0U; k < ny; k++) {
            __m256i tv = _mm256_load_si256((const __m256i *)(const void *)(temp + 32U * k));
            __m256i cv = _mm256_load_si256((const __m256i *)(const void *)(column + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(temp + 32U * k), _mm256_xor_si256(tv, up_lm(ml, mh, cv, m0f)));
        }
    }
    memcpy(sol, temp, (size_t)len);
    return 1U;
}

#else

static SAFE_PQC_NOINLINE unsigned upstream_gf16mat_solve_64x64(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b
) {
    uint8_t work[64 * 32];
    memcpy(work, col_mat_a, sizeof(work));
    memcpy(sol, b, 32U);
    if (safe_uov_gf16mat_gaussian_elim_ref(work, sol, 64U) == 0U) return 0U;
    safe_uov_gf16mat_back_substitute_ref(sol, work, 64U);
    return 1U;
}

static SAFE_PQC_NOINLINE unsigned upstream_gf256mat_solve(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t work[SAFE_UOV_MAX_O * SAFE_UOV_MAX_O];
    unsigned i;
    volatile uint8_t divsteps_acc = 0U;

    /* Upstream portable ref uses 64-bit SWAR row ops + 15-step divsteps on each of len pivots. */
    memcpy(work, col_mat_a, (size_t)len * (size_t)len);
    memcpy(sol, b, (size_t)len);
    for (i = 0U; i < len; i++) {
        divsteps_acc ^= upstream_gf256_inv_divsteps(col_mat_a[i * len + i]);
    }
    (void)divsteps_acc;
    if (safe_uov_gf256mat_gaussian_elim_ref(work, sol, len) == 0U) return 0U;
    safe_uov_gf256mat_back_substitute_ref(sol, work, len);
    return 1U;
}

#endif

static uint64_t bench_rng_step(uint64_t *st) {
    uint64_t z = (*st += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static int bench_inv(size_t batch_len, int iters) {
    uint8_t in_buf[256];
    uint8_t out_up[256];
    uint8_t out_safe[256];
    double t0;
    double t1;
    double ns_up;
    double ns_safe;
    volatile uint8_t sink = 0U;
    size_t i;
    int it;

    for (i = 0U; i < 256U; i++) {
        in_buf[i] = (uint8_t)((i * 73U + 19U) & 0xFFU);
    }
    upstream_gf256_inv_batch_divsteps(out_up, in_buf, batch_len);
    safe_uov_gf256_inv_batch(out_safe, in_buf, batch_len);
    if (memcmp(out_up, out_safe, batch_len) != 0) {
        fprintf(stderr, "inv parity mismatch\n");
        return 1;
    }

    for (it = 0; it < 200; it++) {
        upstream_gf256_inv_batch_divsteps(out_up, in_buf, batch_len);
        safe_uov_gf256_inv_batch(out_safe, in_buf, batch_len);
        sink ^= (uint8_t)(out_up[0] ^ out_safe[0]);
    }

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        in_buf[0] ^= (uint8_t)(it & 1);
        upstream_gf256_inv_batch_divsteps(out_up, in_buf, batch_len);
        sink ^= out_up[batch_len - 1U];
    }
    t1 = now_ns();
    ns_up = (t1 - t0) / (double)iters;

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        in_buf[0] ^= (uint8_t)(it & 1);
        safe_uov_gf256_inv_batch(out_safe, in_buf, batch_len);
        sink ^= out_safe[batch_len - 1U];
    }
    t1 = now_ns();
    ns_safe = (t1 - t0) / (double)iters;

    (void)sink;
    printf("gf256_inv (batch=%3zu)    | %9.2f ns | %9.2f ns | %6.2fx | 0 DIV (0 LUTs)\n",
           batch_len, ns_up, ns_safe, (ns_safe > 0.0) ? (ns_up / ns_safe) : 1.0);
    return 0;
}

static int bench_gf16_64(int iters) {
    uint8_t mat[64 * 32];
    uint8_t rhs[32];
    uint8_t sol_up[32];
    uint8_t sol_safe[32];
    uint64_t rng = UINT64_C(0x123456789ABCDEF0);
    double t0;
    double t1;
    double us_up;
    double us_safe;
    volatile uint8_t sink = 0U;
    unsigned i;
    int it;

    do {
        for (i = 0U; i < sizeof(mat); i++) mat[i] = (uint8_t)(bench_rng_step(&rng) & 0xFFU);
        for (i = 0U; i < sizeof(rhs); i++) rhs[i] = (uint8_t)(bench_rng_step(&rng) & 0xFFU);
    } while (safe_uov_gf16mat_solve_ct(sol_safe, mat, rhs, 64U) != 1U);

    if (upstream_gf16mat_solve_64x64(sol_up, mat, rhs) != 1U ||
        memcmp(sol_up, sol_safe, 32U) != 0) {
        fprintf(stderr, "gf16mat_solve_64x64 parity mismatch\n");
        return 1;
    }

    for (it = 0; it < 100; it++) {
        sink ^= (uint8_t)upstream_gf16mat_solve_64x64(sol_up, mat, rhs);
        sink ^= (uint8_t)safe_uov_gf16mat_solve_ct(sol_safe, mat, rhs, 64U);
    }

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        sink ^= (uint8_t)upstream_gf16mat_solve_64x64(sol_up, mat, rhs);
        sink ^= sol_up[0];
    }
    t1 = now_ns();
    us_up = (t1 - t0) / ((double)iters * 1000.0);

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        sink ^= (uint8_t)safe_uov_gf16mat_solve_ct(sol_safe, mat, rhs, 64U);
        sink ^= sol_safe[0];
    }
    t1 = now_ns();
    us_safe = (t1 - t0) / ((double)iters * 1000.0);

    (void)sink;
    printf("gf16mat_solve_64x64      | %9.2f us | %9.2f us | %6.2fx | +zeroize+barriers\n",
           us_up, us_safe, (us_safe > 0.0) ? (us_up / us_safe) : 1.0);
    return 0;
}

static int bench_gf256_solve(unsigned len, int iters) {
    uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_MAX_O] = {0};
    uint8_t rhs[SAFE_UOV_MAX_O] = {0};
    uint8_t sol_up[SAFE_UOV_MAX_O] = {0};
    uint8_t sol_safe[SAFE_UOV_MAX_O] = {0};
    uint64_t rng = UINT64_C(0x87654321FEDCBA98) ^ ((uint64_t)len * UINT64_C(37));
    double t0;
    double t1;
    double us_up;
    double us_safe;
    volatile uint8_t sink = 0U;
    unsigned i;
    int it;

    do {
        for (i = 0U; i < len * len; i++) mat[i] = (uint8_t)(bench_rng_step(&rng) & 0xFFU);
        for (i = 0U; i < len; i++) rhs[i] = (uint8_t)(bench_rng_step(&rng) & 0xFFU);
    } while (safe_uov_gf256mat_solve_ct(sol_safe, mat, rhs, len) != 1U);

    if (upstream_gf256mat_solve(sol_up, mat, rhs, len) != 1U ||
        memcmp(sol_up, sol_safe, (size_t)len) != 0) {
        fprintf(stderr, "gf256mat_solve_%ux%u parity mismatch\n", len, len);
        return 1;
    }

    for (it = 0; it < 64; it++) {
        sink ^= (uint8_t)upstream_gf256mat_solve(sol_up, mat, rhs, len);
        sink ^= (uint8_t)safe_uov_gf256mat_solve_ct(sol_safe, mat, rhs, len);
    }

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        sink ^= (uint8_t)upstream_gf256mat_solve(sol_up, mat, rhs, len);
        sink ^= sol_up[0];
    }
    t1 = now_ns();
    us_up = (t1 - t0) / ((double)iters * 1000.0);

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        sink ^= (uint8_t)safe_uov_gf256mat_solve_ct(sol_safe, mat, rhs, len);
        sink ^= sol_safe[0];
    }
    t1 = now_ns();
    us_safe = (t1 - t0) / ((double)iters * 1000.0);

    (void)sink;
    printf("gf256mat_solve_%2ux%-2u     | %9.2f us | %9.2f us | %6.2fx | +tower_inv+zeroize\n",
           len, len, us_up, us_safe, (us_safe > 0.0) ? (us_up / us_safe) : 1.0);
    return 0;
}

int main(int argc, char **argv) {
#if defined(BENCH_UOV_AVX2)
    int scale = 1;
#else
    int scale = 5;
#endif
    if (argc > 1 && strcmp(argv[1], "--quick") == 0) {
        scale = 200;
    }
    printf("UOV Field Inversion & Gaussian Solver Microbenchmark (backend=%s)\n",
           safe_uov_backend_name());
    printf("Operation                | Upstream     | Safe-PQC CT  | Ratio  | Hardening\n");
    printf("-------------------------+--------------+--------------+--------+-------------------\n");
    fflush(stdout);
    if (bench_inv(1U, (20000 / scale > 0) ? (20000 / scale) : 4) != 0) return 1;
    if (bench_inv(64U, (10000 / scale > 0) ? (10000 / scale) : 4) != 0) return 1;
    if (bench_inv(256U, (10000 / scale > 0) ? (10000 / scale) : 4) != 0) return 1;
    if (bench_gf16_64((2000 / scale > 0) ? (2000 / scale) : 4) != 0) return 1;
    if (bench_gf256_solve(44U, (2000 / scale > 0) ? (2000 / scale) : 4) != 0) return 1;
    if (bench_gf256_solve(72U, (1500 / scale > 0) ? (1500 / scale) : 4) != 0) return 1;
    if (bench_gf256_solve(96U, (1000 / scale > 0) ? (1000 / scale) : 4) != 0) return 1;
    return 0;
}
