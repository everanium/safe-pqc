/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head and standalone microbenchmarks for the safe-pqc shared C99 core:
 *   - safe_pqc_ct_divmod64 and safe_pqc_ct_divmod128by64
 *   - safe_pqc_recip32_divmod (constant-divisor certified floor reciprocal)
 *   - safe_pqc_recip64_apply  (runtime-divisor certified floor reciprocal)
 *   - safe_pqc_coprime_unit64 (Theorem 2.1 oversized-prime generator, 0 GCD)
 *     vs binary Stein GCD rejection-sampling loop
 *   - safe_posit64_es2_add, safe_posit64_es2_mul, safe_posit64_es2_div,
 *     and safe_posit64_es2_sqrt
 *   - safe_quire512_add_product + safe_quire512_to_posit
 */

#if !defined(_WIN32) && !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "../include/safe_pqc.h"
#include "../include/safe_posit.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static double bench_now_ns(void) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return ((double)cnt.QuadPart * 1.0e9) / (double)freq.QuadPart;
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
#else
    return ((double)clock() * 1.0e9) / (double)CLOCKS_PER_SEC;
#endif
}

typedef struct {
    uint64_t state;
} bench_rng_t;

static uint64_t bench_rng_next(bench_rng_t *rng) {
    uint64_t z;
    rng->state += UINT64_C(0x9e3779b97f4a7c15);
    z = rng->state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/*
 * Baseline variable-time binary Stein GCD rejection sampler for coprime unit
 * generation in (Z / n_secret Z)*, used solely as a head-to-head timing
 * baseline against safe_pqc_coprime_unit64 (executes zero division operators).
 */
static uint64_t baseline_binary_gcd64(uint64_t a, uint64_t b) {
    unsigned shift = 0U;
    if (a == UINT64_C(0)) {
        return b;
    }
    if (b == UINT64_C(0)) {
        return a;
    }
    while (((a | b) & UINT64_C(1)) == UINT64_C(0)) {
        a >>= 1;
        b >>= 1;
        shift++;
    }
    while ((a & UINT64_C(1)) == UINT64_C(0)) {
        a >>= 1;
    }
    do {
        while ((b & UINT64_C(1)) == UINT64_C(0)) {
            b >>= 1;
        }
        if (a > b) {
            uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != UINT64_C(0));
    return a << shift;
}

SAFE_PQC_NOINLINE static uint64_t baseline_gcd_rejection_unit64(
    uint64_t n_secret,
    bench_rng_t *rng
) {
    for (;;) {
        uint64_t raw = bench_rng_next(rng);
        uint64_t cand = safe_pqc_ct_mod64(raw, n_secret);
        if (cand != UINT64_C(0) && baseline_binary_gcd64(cand, n_secret) == UINT64_C(1)) {
            return cand;
        }
    }
}

int main(void) {
    const size_t iters_fast = 2000000U;
    const size_t iters_med  = 200000U;
    const size_t iters_dot  = 50000U;

    bench_rng_t rng;
    volatile uint64_t sink = UINT64_C(0);
    uint64_t acc = UINT64_C(0x123456789abcdef0);
    double t0;
    double t1;
    size_t i;

    printf("%-42s %12s %12s\n", "Primitive", "Iterations", "Latency (ns)");
    printf("----------------------------------------------------------------------\n");

    /* 1. safe_pqc_recip32_divmod (constant divisor q = 3329) */
    rng.state = UINT64_C(0x1111222233334444);
    t0 = bench_now_ns();
    for (i = 0U; i < iters_fast; i++) {
        uint32_t n32 = (uint32_t)(acc ^ (uint64_t)i);
        uint32_t q32 = 0U;
        uint32_t r32 = 0U;
        safe_pqc_recip32_divmod(
            SAFE_PQC_BARRIER_U32(n32),
            3329U,
            SAFE_PQC_RECIP32_MUL(3329U),
            SAFE_PQC_RECIP32_SHIFT(3329U),
            &q32,
            &r32
        );
        acc ^= ((uint64_t)q32 << 16) ^ (uint64_t)r32;
    }
    t1 = bench_now_ns();
    printf("%-42s %12lu %12.2f\n",
           "safe_pqc_recip32_divmod (q=3329)",
           (unsigned long)iters_fast,
           (t1 - t0) / (double)iters_fast);

    /* 2. safe_pqc_recip64_apply (precomputed runtime divisor) */
    {
        safe_pqc_recip64_t rc64;
        safe_pqc_recip64_init(&rc64, UINT64_C(0x7fffffff00003329));
        t0 = bench_now_ns();
        for (i = 0U; i < iters_fast; i++) {
            uint64_t q64 = 0U;
            uint64_t r64 = 0U;
            safe_pqc_recip64_apply(SAFE_PQC_BARRIER_U64(acc + (uint64_t)i), &rc64, &q64, &r64);
            acc ^= q64 ^ r64;
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_pqc_recip64_apply (64-bit)",
               (unsigned long)iters_fast,
               (t1 - t0) / (double)iters_fast);
    }

    /* 3. safe_pqc_ct_divmod64 */
    t0 = bench_now_ns();
    for (i = 0U; i < iters_med; i++) {
        uint64_t n = bench_rng_next(&rng) ^ acc;
        uint64_t d = (bench_rng_next(&rng) | UINT64_C(1));
        uint64_t q = 0U;
        uint64_t r = 0U;
        safe_pqc_ct_divmod64(n, d, &q, &r);
        acc ^= q ^ r;
    }
    t1 = bench_now_ns();
    printf("%-42s %12lu %12.2f\n",
           "safe_pqc_ct_divmod64 (64-step CT)",
           (unsigned long)iters_med,
           (t1 - t0) / (double)iters_med);

    /* 4. safe_pqc_ct_divmod128by64 */
    t0 = bench_now_ns();
    for (i = 0U; i < iters_med; i++) {
        uint64_t d = bench_rng_next(&rng) | (UINT64_C(1) << 63);
        uint64_t hi = bench_rng_next(&rng) & UINT64_C(0x7fffffffffffffff);
        uint64_t lo = bench_rng_next(&rng) ^ acc;
        uint64_t q = 0U;
        uint64_t r = 0U;
        safe_pqc_ct_divmod128by64(hi, lo, d, &q, &r);
        acc ^= q ^ r;
    }
    t1 = bench_now_ns();
    printf("%-42s %12lu %12.2f\n",
           "safe_pqc_ct_divmod128by64 (64-step CT)",
           (unsigned long)iters_med,
           (t1 - t0) / (double)iters_med);

    /* 5. Baseline Stein GCD rejection loop vs Theorem 2.1 safe_pqc_coprime_unit64 */
    /* Composite secret modulus with small prime factors (2*3*5*7*11*13*17*19*23*29 = 6469693230) */
    {
        const uint64_t composite_mod = UINT64_C(6469693230);
        double ns_gcd;
        double ns_thm21;

        rng.state = UINT64_C(0x5555666677778888);
        t0 = bench_now_ns();
        for (i = 0U; i < iters_dot; i++) {
            acc ^= baseline_gcd_rejection_unit64(SAFE_PQC_BARRIER_U64(composite_mod), &rng);
        }
        t1 = bench_now_ns();
        ns_gcd = (t1 - t0) / (double)iters_dot;

        rng.state = UINT64_C(0x5555666677778888);
        t0 = bench_now_ns();
        for (i = 0U; i < iters_dot; i++) {
            uint64_t raw = bench_rng_next(&rng);
            acc ^= safe_pqc_coprime_unit64(
                SAFE_PQC_BARRIER_U64(composite_mod),
                (uint32_t)raw,
                (uint32_t)(raw >> 4),
                (uint32_t)(raw >> 8)
            );
        }
        t1 = bench_now_ns();
        ns_thm21 = (t1 - t0) / (double)iters_dot;

        printf("%-42s %12lu %12.2f\n",
               "baseline Stein GCD rejection unit64",
               (unsigned long)iters_dot,
               ns_gcd);
        printf("%-42s %12lu %12.2f\n",
               "safe_pqc_coprime_unit64 (Theorem 2.1 CT)",
               (unsigned long)iters_dot,
               ns_thm21);
    }

    /* 6. Posit64(es=2) add, mul, div, sqrt */
    {
        safe_posit64_t pa = safe_posit64_pi(2U);
        safe_posit64_t pb = UINT64_C(0x462dfc48da77b554);

        t0 = bench_now_ns();
        for (i = 0U; i < iters_med; i++) {
            pa = safe_posit64_es2_add(pa, pb);
            acc ^= pa;
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_posit64_es2_add",
               (unsigned long)iters_med,
               (t1 - t0) / (double)iters_med);

        pa = safe_posit64_pi(2U);
        t0 = bench_now_ns();
        for (i = 0U; i < iters_med; i++) {
            pa = safe_posit64_es2_mul(pa, SAFE_POSIT64_ONE ^ (i & 1U));
            acc ^= pa;
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_posit64_es2_mul",
               (unsigned long)iters_med,
               (t1 - t0) / (double)iters_med);

        t0 = bench_now_ns();
        for (i = 0U; i < iters_med; i++) {
            safe_posit64_t q = safe_posit64_es2_div(
                SAFE_PQC_BARRIER_U64(pa ^ (uint64_t)(i & 15U)),
                pb
            );
            acc ^= q;
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_posit64_es2_div",
               (unsigned long)iters_med,
               (t1 - t0) / (double)iters_med);

        t0 = bench_now_ns();
        for (i = 0U; i < iters_med; i++) {
            safe_posit64_t r = safe_posit64_es2_sqrt(SAFE_PQC_BARRIER_U64(pa ^ (uint64_t)(i & 15U)));
            acc ^= r;
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_posit64_es2_sqrt",
               (unsigned long)iters_med,
               (t1 - t0) / (double)iters_med);

        /* 7. Quire512 8-term FMA dot product + single RNE to_posit */
        t0 = bench_now_ns();
        for (i = 0U; i < iters_dot; i++) {
            safe_quire512_t q;
            unsigned k;
            safe_quire512_init(&q);
            for (k = 0U; k < 8U; k++) {
                safe_quire512_add_product(&q, pa ^ (uint64_t)k, pb ^ (uint64_t)k, 2U);
            }
            acc ^= safe_quire512_to_posit(&q, 2U);
            safe_quire512_wipe(&q);
        }
        t1 = bench_now_ns();
        printf("%-42s %12lu %12.2f\n",
               "safe_quire512 (8x add_product + to_posit)",
               (unsigned long)iters_dot,
               (t1 - t0) / (double)iters_dot);
    }

    sink = acc;
    (void)sink;
    return 0;
}
