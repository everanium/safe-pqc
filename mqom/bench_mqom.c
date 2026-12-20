/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks for MQOM surgical replacements:
 *   1. Upstream 8-pass bit-serial blendv / SWAR GF(256) vector multiplication
 *      (fields_avx2.h:225-248 / fields_ref.h:267-290) vs register-only 4-bit
 *      split-nibble safe_mqom_gf256_mul_vec and safe_mqom_gf256_scale_vec
 *      across 256 B and 1024 B vectors.
 *   2. Runtime hardware division / modulo by TAU (TAU in {10..36}) vs O(1)
 *      precomputed SplitRank safe_mqom_divmod_tau (0 DIV).
 */

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "safe_mqom.h"

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__AVX2__) && \
    !defined(__AVX512F__) && !defined(__AVX512VL__)
#define BENCH_MQOM_HAVE_AVX2 1
#include <immintrin.h>
#endif

static uint64_t bench_now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
#endif
    return (uint64_t)clock() * (UINT64_C(1000000000) / (uint64_t)CLOCKS_PER_SEC);
}

/* Upstream fields/fields_avx2.h:225-248 8-pass bit-serial blendv fallback */
SAFE_PQC_NOINLINE static void upstream_mqom_gf256_mul_bitserial(
    uint8_t *c,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
) {
    size_t i = 0U;
#if defined(BENCH_MQOM_HAVE_AVX2)
    const __m256i red_poly = _mm256_set1_epi8(0x1B);
    const __m256i zero = _mm256_setzero_si256();
    while (i + 32U <= len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i accu = _mm256_setzero_si256();
        unsigned j;
        for (j = 0U; j < 8U; j++) {
            __m256i mask_lsb = _mm256_slli_epi64(vb, (int)(7U - j));
            __m256i tmp;
            accu = _mm256_xor_si256(accu, _mm256_blendv_epi8(zero, va, mask_lsb));
            tmp = _mm256_add_epi8(va, va);
            va = _mm256_xor_si256(_mm256_blendv_epi8(zero, red_poly, va), tmp);
        }
        _mm256_storeu_si256((__m256i *)(void *)(c + i), accu);
        i += 32U;
    }
    _mm256_zeroupper();
#endif
    if (i < len) {
        safe_mqom_gf256_mul_vec_swar(c + i, a + i, b + i, len - i);
    }
}

/* Upstream hardware division / modulo baseline (isolated inside bench_mqom.c) */
SAFE_PQC_NOINLINE static void upstream_divmod_tau_hwdiv(
    uint32_t leaf,
    uint32_t tau,
    uint32_t *q,
    uint32_t *r
) {
    uint32_t d = SAFE_PQC_BARRIER_U32(tau);
    *q = leaf / d;
    *r = leaf % d;
}

int main(void) {
    const size_t vec_iters = 500000U;
    const size_t tau_iters = 8000000U;
    static const uint32_t taus[8] = { 10U, 12U, 17U, 19U, 22U, 26U, 35U, 36U };
    uint8_t a[1024];
    uint8_t b[1024];
    uint8_t c[1024];
    volatile uint32_t sink = 0U;
    size_t i;
    uint64_t t0, t1;
    double ns_up_256, ns_mul_256, ns_scale_256;
    double ns_up_1024, ns_mul_1024, ns_scale_1024;
    double ns_tau_hwdiv, ns_tau_safe;

    for (i = 0U; i < 1024U; i++) {
        a[i] = (uint8_t)((i * 31U + 7U) & 0xFFU);
        b[i] = (uint8_t)((i * 97U + 53U) & 0xFFU);
        c[i] = 0U;
    }

    /* 256 B vector benchmarks */
    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        upstream_mqom_gf256_mul_bitserial(c, a, b, 256U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_up_256 = (double)(t1 - t0) / (double)vec_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        safe_mqom_gf256_mul_vec(c, a, b, 256U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_mul_256 = (double)(t1 - t0) / (double)vec_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        safe_mqom_gf256_scale_vec(c, (uint8_t)(0x53U ^ (uint8_t)i), a, 256U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_scale_256 = (double)(t1 - t0) / (double)vec_iters;

    /* 1024 B vector benchmarks */
    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        upstream_mqom_gf256_mul_bitserial(c, a, b, 1024U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_up_1024 = (double)(t1 - t0) / (double)vec_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        safe_mqom_gf256_mul_vec(c, a, b, 1024U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_mul_1024 = (double)(t1 - t0) / (double)vec_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < vec_iters; i++) {
        a[0] = (uint8_t)i;
        safe_mqom_gf256_scale_vec(c, (uint8_t)(0x53U ^ (uint8_t)i), a, 1024U);
        sink ^= c[0];
    }
    t1 = bench_now_ns();
    ns_scale_1024 = (double)(t1 - t0) / (double)vec_iters;

    /* TAU divmod benchmarks */
    {
        uint32_t acc = 0x89ABCDEFU;
        t0 = bench_now_ns();
        for (i = 0U; i < tau_iters; i++) {
            uint32_t q, r;
            uint32_t tau = taus[i & 7U];
            upstream_divmod_tau_hwdiv(acc ^ (uint32_t)i, tau, &q, &r);
            acc ^= q + r;
        }
        t1 = bench_now_ns();
        sink ^= acc;
        ns_tau_hwdiv = (double)(t1 - t0) / (double)tau_iters;
    }
    {
        uint32_t acc = 0x89ABCDEFU;
        t0 = bench_now_ns();
        for (i = 0U; i < tau_iters; i++) {
            uint32_t q, r;
            uint32_t tau = taus[i & 7U];
            safe_mqom_divmod_tau(acc ^ (uint32_t)i, tau, &q, &r);
            acc ^= q + r;
        }
        t1 = bench_now_ns();
        sink ^= acc;
        ns_tau_safe = (double)(t1 - t0) / (double)tau_iters;
    }

    printf("=== MQOM Surgical Microbenchmarks (sink=%u) ===\n", (unsigned)sink);
    printf("gf256_mul 256 B  (8-pass bit-serial) : %8.2f ns/op\n", ns_up_256);
    printf("safe_mqom_gf256_mul_vec 256 B        : %8.2f ns/op (%.2fx vs bit-serial)\n",
           ns_mul_256, ns_up_256 / ns_mul_256);
    printf("safe_mqom_gf256_scale_vec 256 B      : %8.2f ns/op (%.2fx vs bit-serial)\n",
           ns_scale_256, ns_up_256 / ns_scale_256);
    printf("gf256_mul 1024 B (8-pass bit-serial) : %8.2f ns/op\n", ns_up_1024);
    printf("safe_mqom_gf256_mul_vec 1024 B       : %8.2f ns/op (%.2fx vs bit-serial)\n",
           ns_mul_1024, ns_up_1024 / ns_mul_1024);
    printf("safe_mqom_gf256_scale_vec 1024 B     : %8.2f ns/op (%.2fx vs bit-serial)\n",
           ns_scale_1024, ns_up_1024 / ns_scale_1024);
    printf("divmod_tau (runtime hardware DIV)    : %8.2f ns/op\n", ns_tau_hwdiv);
    printf("safe_mqom_divmod_tau (SplitRank 0DIV): %8.2f ns/op (%.2fx vs DIV)\n",
           ns_tau_safe, ns_tau_hwdiv / ns_tau_safe);

    return 0;
}
