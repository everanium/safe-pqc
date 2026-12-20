/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks for Round-4 BIKE building blocks:
 *   1. Upstream (l_param * idx) % R_BITS k_sqr vs safe_bike_ksqr_map_ct & permute,
 *   2. Upstream UNIFORM_SAMPLING variable-time rejection sampler vs
 *      safe_bike_sample_fisher_yates_kat and safe_bike_sample_fisher_yates_ct192,
 *   3. Upstream partial FO check (e' == H(m') only) vs safe_bike_fo_verify_ct.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "safe_bike.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
    }
#endif
    return (double)clock() * (1e9 / (double)CLOCKS_PER_SEC);
}

/* Upstream k_sqr index map (l_param * idx) % R_BITS (emits hardware div at -Os). */
SAFE_PQC_NOINLINE static uint32_t upstream_ksqr_map_l1(uint32_t l_param, uint32_t idx) {
    return (uint32_t)(((size_t)l_param * (size_t)idx) % (size_t)SAFE_BIKE_L1_R_BITS);
}

SAFE_PQC_NOINLINE static uint32_t upstream_ksqr_map_l5(uint32_t l_param, uint32_t idx) {
    return (uint32_t)(((size_t)l_param * (size_t)idx) % (size_t)SAFE_BIKE_L5_R_BITS);
}

/*
 * Upstream k_sqr portable bit-permutation with compile-time constant R_BITS
 * (strength-reduced to mul at -O2/-O3, emits hardware div at -Os and 32-bit).
 */
SAFE_PQC_NOINLINE static void upstream_ksqr_l1(
    uint8_t *c_poly,
    const uint8_t *a_poly,
    size_t l_param
) {
    size_t idx = 0U;
    size_t i, j;
    memset(c_poly, 0, SAFE_BIKE_L1_R_BYTES);
    for (i = 0U; i < SAFE_BIKE_L1_R_BYTES; i++) {
        for (j = 0U; j < 8U && idx < SAFE_BIKE_L1_R_BITS; j++, idx++) {
            size_t pos = (l_param * idx) % SAFE_BIKE_L1_R_BITS;
            uint8_t bit = (uint8_t)(((uint32_t)a_poly[pos >> 3U] >> (pos & 7U)) & 1U);
            c_poly[i] |= (uint8_t)(bit << j);
        }
    }
    c_poly[SAFE_BIKE_L1_R_BYTES - 1U] &= SAFE_BIKE_L1_LAST_BYTE_MASK;
}

SAFE_PQC_NOINLINE static void upstream_ksqr_l5(
    uint8_t *c_poly,
    const uint8_t *a_poly,
    size_t l_param
) {
    size_t idx = 0U;
    size_t i, j;
    memset(c_poly, 0, SAFE_BIKE_L5_R_BYTES);
    for (i = 0U; i < SAFE_BIKE_L5_R_BYTES; i++) {
        for (j = 0U; j < 8U && idx < SAFE_BIKE_L5_R_BITS; j++, idx++) {
            size_t pos = (l_param * idx) % SAFE_BIKE_L5_R_BITS;
            uint8_t bit = (uint8_t)(((uint32_t)a_poly[pos >> 3U] >> (pos & 7U)) & 1U);
            c_poly[i] |= (uint8_t)(bit << j);
        }
    }
    c_poly[SAFE_BIKE_L5_R_BYTES - 1U] &= SAFE_BIKE_L5_LAST_BYTE_MASK;
}

/*
 * Upstream UNIFORM_SAMPLING=1 generate_indices_mod_z (sampling.c:32-54, 90-113):
 * variable-time do/while rejection loop + data-dependent break duplicate scan.
 */
static uint32_t load_le32_bench(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8U) |
           ((uint32_t)p[2] << 16U) | ((uint32_t)p[3] << 24U);
}

SAFE_PQC_NOINLINE static void upstream_uniform_rejection_sample(
    uint32_t *out,
    size_t num_indices,
    uint32_t z,
    const uint8_t *prf_stream,
    size_t stream_len
) {
    uint32_t mask = 0U;
    uint32_t tmp = z;
    size_t ctr = 0U;
    size_t pos = 0U;

    while (tmp != 0U) {
        mask = (mask << 1U) | 1U;
        tmp >>= 1U;
    }

    while (ctr < num_indices) {
        uint32_t cand;
        int is_new = 1;
        size_t i;
        do {
            if (pos + 4U > stream_len) {
                pos = 0U;
            }
            cand = load_le32_bench(&prf_stream[pos]) & mask;
            pos += 4U;
        } while (cand >= z);

        out[ctr] = cand;
        for (i = 0U; i < ctr; i++) {
            if (out[i] == cand) {
                is_new = 0;
                break;
            }
        }
        ctr += (size_t)is_new;
    }
}

/* Upstream partial FO check: compares only (e0', e1') == H(m') (kem.c:280-281). */
SAFE_PQC_NOINLINE static uint32_t upstream_fo_partial_check(
    const uint8_t *e_dec,
    const uint8_t *e_reenc,
    size_t e_bytes
) {
    volatile uint8_t res = 0U;
    size_t i;
    for (i = 0U; i < e_bytes; i++) {
        res = (uint8_t)(res | (e_dec[i] ^ e_reenc[i]));
    }
    return (res == 0U) ? 1U : 0U;
}

int main(void) {
    uint8_t poly_a[SAFE_BIKE_MAX_R_BYTES];
    uint8_t poly_c[SAFE_BIKE_MAX_R_BYTES];
    uint8_t e_a[2U * SAFE_BIKE_MAX_R_BYTES];
    uint8_t e_b[2U * SAFE_BIKE_MAX_R_BYTES];
    uint8_t prf_buf[8192];
    uint32_t wlist[SAFE_BIKE_MAX_T];
    uint8_t seed[32];
    volatile uint32_t sink = 0U;
    const size_t iters_fast = 4000U;
    const size_t iters_med = 2000U;
    size_t i;
    double t0, t1;

    memset(seed, 0x42, sizeof(seed));
    safe_bike_shake256(poly_a, sizeof(poly_a), seed, sizeof(seed));
    poly_a[SAFE_BIKE_L1_R_BYTES - 1U] &= SAFE_BIKE_L1_LAST_BYTE_MASK;
    poly_a[SAFE_BIKE_L5_R_BYTES - 1U] &= SAFE_BIKE_L5_LAST_BYTE_MASK;
    memcpy(poly_c, poly_a, sizeof(poly_a));

    seed[0] ^= 0x11U;
    safe_bike_shake256(e_a, sizeof(e_a), seed, sizeof(seed));
    memcpy(e_b, e_a, sizeof(e_a));

    seed[0] ^= 0x22U;
    safe_bike_shake256(prf_buf, sizeof(prf_buf), seed, sizeof(seed));

    printf("=== Round-4 BIKE Head-to-Head Microbenchmarks ===\n");
    printf("%-44s | %12s | %12s | %8s\n",
           "Operation", "Upstream", "Safe-PQC", "Ratio");
    printf("---------------------------------------------+--------------+--------------+---------\n");

    /* 0. Single-index & sweep k_sqr map L1 (12323 steps) & L5 (40973 steps) */
    t0 = now_ns();
    for (i = 0U; i < iters_med; i++) {
        uint32_t idx;
        uint32_t acc = 0U;
        for (idx = 0U; idx < SAFE_BIKE_L1_R_BITS; idx += 8U) {
            acc ^= upstream_ksqr_map_l1(10650U, idx);
        }
        sink ^= acc;
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / ((double)iters_med * (double)((SAFE_BIKE_L1_R_BITS + 7U) / 8U));
        double sp_ns;
        t0 = now_ns();
        for (i = 0U; i < iters_med; i++) {
            uint32_t idx;
            uint32_t acc = 0U;
            for (idx = 0U; idx < SAFE_BIKE_L1_R_BITS; idx += 8U) {
                acc ^= safe_bike_ksqr_map_ct(10650U, idx, SAFE_BIKE_L1_R_BITS);
            }
            sink ^= acc;
        }
        t1 = now_ns();
        sp_ns = (t1 - t0) / ((double)iters_med * (double)((SAFE_BIKE_L1_R_BITS + 7U) / 8U));
        printf("%-44s | %9.2f ns | %9.2f ns | %6.2fx\n",
               "k_sqr_map_ct L1 (per index, 1->0 DIV@-Os)", up_ns, sp_ns, up_ns / sp_ns);
    }

    t0 = now_ns();
    for (i = 0U; i < iters_med; i++) {
        uint32_t idx;
        uint32_t acc = 0U;
        for (idx = 0U; idx < SAFE_BIKE_L5_R_BITS; idx += 8U) {
            acc ^= upstream_ksqr_map_l5(38760U, idx);
        }
        sink ^= acc;
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / ((double)iters_med * (double)((SAFE_BIKE_L5_R_BITS + 7U) / 8U));
        double sp_ns;
        t0 = now_ns();
        for (i = 0U; i < iters_med; i++) {
            uint32_t idx;
            uint32_t acc = 0U;
            for (idx = 0U; idx < SAFE_BIKE_L5_R_BITS; idx += 8U) {
                acc ^= safe_bike_ksqr_map_ct(38760U, idx, SAFE_BIKE_L5_R_BITS);
            }
            sink ^= acc;
        }
        t1 = now_ns();
        sp_ns = (t1 - t0) / ((double)iters_med * (double)((SAFE_BIKE_L5_R_BITS + 7U) / 8U));
        printf("%-44s | %9.2f ns | %9.2f ns | %6.2fx\n",
               "k_sqr_map_ct L5 (per index, 1->0 DIV@-Os)", up_ns, sp_ns, up_ns / sp_ns);
    }

    /* 1. k_sqr L1 (r = 12323) */
    t0 = now_ns();
    for (i = 0U; i < iters_med; i++) {
        upstream_ksqr_l1(poly_c, poly_a, 10650U);
        sink ^= poly_c[i & 31U];
    }
    t1 = now_ns();
    {
        double up_us = (t1 - t0) / ((double)iters_med * 1000.0);
        double sp_us;
        t0 = now_ns();
        for (i = 0U; i < iters_med; i++) {
            (void)safe_bike_ksqr_permute(poly_c, poly_a, 10650U, SAFE_BIKE_L1_R_BITS);
            sink ^= poly_c[i & 31U];
        }
        t1 = now_ns();
        sp_us = (t1 - t0) / ((double)iters_med * 1000.0);
        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "k_sqr permute L1 (r=12323, 0 DIV)", up_us, sp_us, up_us / sp_us);
    }

    /* 2. k_sqr L5 (r = 40973) */
    t0 = now_ns();
    for (i = 0U; i < iters_med; i++) {
        upstream_ksqr_l5(poly_c, poly_a, 38760U);
        sink ^= poly_c[i & 31U];
    }
    t1 = now_ns();
    {
        double up_us = (t1 - t0) / ((double)iters_med * 1000.0);
        double sp_us;
        t0 = now_ns();
        for (i = 0U; i < iters_med; i++) {
            (void)safe_bike_ksqr_permute(poly_c, poly_a, 38760U, SAFE_BIKE_L5_R_BITS);
            sink ^= poly_c[i & 31U];
        }
        t1 = now_ns();
        sp_us = (t1 - t0) / ((double)iters_med * 1000.0);
        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "k_sqr permute L5 (r=40973, 0 DIV)", up_us, sp_us, up_us / sp_us);
    }

    /* 3. Index sampler L1 (T = 134, N = 24646) */
    t0 = now_ns();
    for (i = 0U; i < iters_fast; i++) {
        upstream_uniform_rejection_sample(
            wlist, SAFE_BIKE_L1_T, 2U * SAFE_BIKE_L1_R_BITS, prf_buf, sizeof(prf_buf)
        );
        sink ^= wlist[0];
    }
    t1 = now_ns();
    {
        double up_us = (t1 - t0) / ((double)iters_fast * 1000.0);
        double kat_us, ct192_us;

        t0 = now_ns();
        for (i = 0U; i < iters_fast; i++) {
            (void)safe_bike_sample_fisher_yates_kat(
                wlist, SAFE_BIKE_L1_T, 2U * SAFE_BIKE_L1_R_BITS, prf_buf, sizeof(prf_buf)
            );
            sink ^= wlist[0];
        }
        t1 = now_ns();
        kat_us = (t1 - t0) / ((double)iters_fast * 1000.0);

        t0 = now_ns();
        for (i = 0U; i < iters_fast; i++) {
            (void)safe_bike_sample_fisher_yates_ct192(
                wlist, SAFE_BIKE_L1_T, 2U * SAFE_BIKE_L1_R_BITS, prf_buf, sizeof(prf_buf)
            );
            sink ^= wlist[0];
        }
        t1 = now_ns();
        ct192_us = (t1 - t0) / ((double)iters_fast * 1000.0);

        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "Sampler L1 (T=134): UNIFORM vs FY-KAT", up_us, kat_us, up_us / kat_us);
        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "Sampler L1 (T=134): UNIFORM vs FY-CT192", up_us, ct192_us, up_us / ct192_us);
    }

    /* 4. Index sampler L5 (T = 264, N = 81946) */
    t0 = now_ns();
    for (i = 0U; i < iters_fast; i++) {
        upstream_uniform_rejection_sample(
            wlist, SAFE_BIKE_L5_T, 2U * SAFE_BIKE_L5_R_BITS, prf_buf, sizeof(prf_buf)
        );
        sink ^= wlist[0];
    }
    t1 = now_ns();
    {
        double up_us = (t1 - t0) / ((double)iters_fast * 1000.0);
        double kat_us, ct192_us;

        t0 = now_ns();
        for (i = 0U; i < iters_fast; i++) {
            (void)safe_bike_sample_fisher_yates_kat(
                wlist, SAFE_BIKE_L5_T, 2U * SAFE_BIKE_L5_R_BITS, prf_buf, sizeof(prf_buf)
            );
            sink ^= wlist[0];
        }
        t1 = now_ns();
        kat_us = (t1 - t0) / ((double)iters_fast * 1000.0);

        t0 = now_ns();
        for (i = 0U; i < iters_fast; i++) {
            (void)safe_bike_sample_fisher_yates_ct192(
                wlist, SAFE_BIKE_L5_T, 2U * SAFE_BIKE_L5_R_BITS, prf_buf, sizeof(prf_buf)
            );
            sink ^= wlist[0];
        }
        t1 = now_ns();
        ct192_us = (t1 - t0) / ((double)iters_fast * 1000.0);

        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "Sampler L5 (T=264): UNIFORM vs FY-KAT", up_us, kat_us, up_us / kat_us);
        printf("%-44s | %9.2f us | %9.2f us | %6.2fx\n",
               "Sampler L5 (T=264): UNIFORM vs FY-CT192", up_us, ct192_us, up_us / ct192_us);
    }

    /* 5. FO verification L1 & L5 */
    memcpy(poly_c, poly_a, SAFE_BIKE_L5_R_BYTES);
    t0 = now_ns();
    for (i = 0U; i < iters_fast * 4U; i++) {
        sink ^= upstream_fo_partial_check(e_a, e_b, 2U * SAFE_BIKE_L1_R_BYTES);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)(iters_fast * 4U);
        double sp_ns;
        t0 = now_ns();
        for (i = 0U; i < iters_fast * 4U; i++) {
            sink ^= safe_bike_fo_verify_ct(
                poly_a, poly_c, SAFE_BIKE_L1_R_BITS,
                e_a, e_b, 2U * SAFE_BIKE_L1_R_BYTES
            );
        }
        t1 = now_ns();
        sp_ns = (t1 - t0) / (double)(iters_fast * 4U);
        printf("%-44s | %9.1f ns | %9.1f ns | %6.2fx\n",
               "FO verify L1 (partial e vs full c0+canon+e)", up_ns, sp_ns, up_ns / sp_ns);
    }

    t0 = now_ns();
    for (i = 0U; i < iters_fast * 4U; i++) {
        sink ^= upstream_fo_partial_check(e_a, e_b, 2U * SAFE_BIKE_L5_R_BYTES);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)(iters_fast * 4U);
        double sp_ns;
        t0 = now_ns();
        for (i = 0U; i < iters_fast * 4U; i++) {
            sink ^= safe_bike_fo_verify_ct(
                poly_a, poly_c, SAFE_BIKE_L5_R_BITS,
                e_a, e_b, 2U * SAFE_BIKE_L5_R_BYTES
            );
        }
        t1 = now_ns();
        sp_ns = (t1 - t0) / (double)(iters_fast * 4U);
        printf("%-44s | %9.1f ns | %9.1f ns | %6.2fx\n",
               "FO verify L5 (partial e vs full c0+canon+e)", up_ns, sp_ns, up_ns / sp_ns);
    }

    (void)sink;
    return 0;
}
