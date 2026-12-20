/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream OpenSSH sntrup761
 * runtime-division recursive Rq_decode and Rounded_decode against iterative
 * VLA-free SplitRank reciprocal replacements.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_sntrup761.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t bench_now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
#else
    return (uint64_t)clock() * (UINT64_C(1000000000) / (uint64_t)CLOCKS_PER_SEC);
#endif
}

/* Upstream OpenSSH sntrup761.c Decode (v = 0x80000000 / m) */

static void upstream_divmod_u14(uint32_t *Q, uint16_t *r, uint32_t x, uint16_t m) {
    uint32_t qpart;
    uint32_t mask;
    uint32_t v = UINT32_C(0x80000000) / (uint32_t)m;

    qpart = (uint32_t)(((uint64_t)x * (uint64_t)v) >> 31);
    x -= qpart * (uint32_t)m;
    *Q = qpart;

    qpart = (uint32_t)(((uint64_t)x * (uint64_t)v) >> 31);
    x -= qpart * (uint32_t)m;
    *Q += qpart;

    x -= (uint32_t)m;
    *Q += 1U;
    mask = UINT32_C(0) - (x >> 31);
    x += mask & (uint32_t)m;
    *Q += mask;
    *r = (uint16_t)x;
}

static uint16_t upstream_mod_u14(uint32_t x, uint16_t m) {
    uint32_t Q;
    uint16_t r;
    upstream_divmod_u14(&Q, &r, x, m);
    return r;
}

static void upstream_decode(uint16_t *out, const uint8_t *S, const uint16_t *M, size_t len) {
    if (len == 1U) {
        if (M[0] == 1U) {
            *out = 0U;
        } else if (M[0] <= 256U) {
            *out = upstream_mod_u14((uint32_t)S[0], M[0]);
        } else {
            *out = upstream_mod_u14((uint32_t)S[0] + ((uint32_t)S[1] << 8), M[0]);
        }
        return;
    }
    if (len > 1U) {
        uint16_t R2[381];
        uint16_t M2[381];
        uint16_t bottomr[380];
        uint32_t bottomt[380];
        size_t i;

        for (i = 0U; i + 1U < len; i += 2U) {
            uint32_t m = (uint32_t)M[i] * (uint32_t)M[i + 1U];
            if (m > 256U * 16383U) {
                bottomt[i / 2U] = 256U * 256U;
                bottomr[i / 2U] = (uint16_t)((uint32_t)S[0] + 256U * (uint32_t)S[1]);
                S += 2;
                M2[i / 2U] = (uint16_t)((((m + 255U) >> 8) + 255U) >> 8);
            } else if (m >= 16384U) {
                bottomt[i / 2U] = 256U;
                bottomr[i / 2U] = (uint16_t)S[0];
                S += 1;
                M2[i / 2U] = (uint16_t)((m + 255U) >> 8);
            } else {
                bottomt[i / 2U] = 1U;
                bottomr[i / 2U] = 0U;
                M2[i / 2U] = (uint16_t)m;
            }
        }
        if (i < len) {
            M2[i / 2U] = M[i];
        }
        upstream_decode(R2, S, M2, (len + 1U) / 2U);
        for (i = 0U; i + 1U < len; i += 2U) {
            uint32_t r1;
            uint32_t r = (uint32_t)bottomr[i / 2U] + bottomt[i / 2U] * (uint32_t)R2[i / 2U];
            uint16_t r0;
            upstream_divmod_u14(&r1, &r0, r, M[i]);
            r1 = (uint32_t)upstream_mod_u14(r1, M[i + 1U]);
            *out++ = r0;
            *out++ = (uint16_t)r1;
        }
        if (i < len) {
            *out++ = R2[i / 2U];
        }
    }
}

SAFE_PQC_NOINLINE static void upstream_rq_decode(int16_t r[761], const uint8_t s[1158]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        M[i] = 4591U;
    }
    upstream_decode(R, s, M, 761U);
    for (i = 0U; i < 761U; i++) {
        r[i] = (int16_t)((int32_t)R[i] - 2295);
    }
}

SAFE_PQC_NOINLINE static void upstream_rounded_decode(int16_t r[761], const uint8_t s[1007]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        M[i] = 1531U;
    }
    upstream_decode(R, s, M, 761U);
    for (i = 0U; i < 761U; i++) {
        r[i] = (int16_t)((int32_t)R[i] * 3 - 2295);
    }
}

int main(void) {
    uint8_t rq_wire[SAFE_SNTRUP761_RQ_BYTES];
    uint8_t rd_wire[SAFE_SNTRUP761_ROUNDED_BYTES];
    int16_t out[SAFE_SNTRUP761_P];
    volatile int32_t sink = 0;
    const size_t iters = 100000U;
    size_t i;
    uint64_t t0, t1;
    double up_rq, sf_rq, up_rd, sf_rd;

    for (i = 0U; i < sizeof(rq_wire); i++) {
        rq_wire[i] = (uint8_t)(i * 37U + 11U);
    }
    for (i = 0U; i < sizeof(rd_wire); i++) {
        rd_wire[i] = (uint8_t)(i * 53U + 23U);
    }

    printf("%-40s %12s %12s %10s %12s\n",
           "sntrup761 Building Block", "Upstream(ns)", "Safe-PQC(ns)", "Speedup", "Dynamic DIVs");
    printf("------------------------------------------------------------------------------------------\n");

    t0 = bench_now_ns();
    for (i = 0U; i < iters; i++) {
        rq_wire[0] ^= (uint8_t)(i & 3U);
        upstream_rq_decode(out, rq_wire);
        sink ^= out[0] ^ out[760];
    }
    t1 = bench_now_ns();
    up_rq = (double)(t1 - t0) / (double)iters;

    t0 = bench_now_ns();
    for (i = 0U; i < iters; i++) {
        rq_wire[0] ^= (uint8_t)(i & 3U);
        safe_sntrup761_rq_decode(out, rq_wire);
        sink ^= out[0] ^ out[760];
    }
    t1 = bench_now_ns();
    sf_rq = (double)(t1 - t0) / (double)iters;

    printf("%-40s %12.1f %12.1f %9.2fx %12s\n",
           "Rq_decode (1158 B -> 761 Fq)", up_rq, sf_rq, up_rq / sf_rq, "~1521 -> 0");

    t0 = bench_now_ns();
    for (i = 0U; i < iters; i++) {
        rd_wire[0] ^= (uint8_t)(i & 3U);
        upstream_rounded_decode(out, rd_wire);
        sink ^= out[0] ^ out[760];
    }
    t1 = bench_now_ns();
    up_rd = (double)(t1 - t0) / (double)iters;

    t0 = bench_now_ns();
    for (i = 0U; i < iters; i++) {
        rd_wire[0] ^= (uint8_t)(i & 3U);
        safe_sntrup761_rounded_decode(out, rd_wire);
        sink ^= out[0] ^ out[760];
    }
    t1 = bench_now_ns();
    sf_rd = (double)(t1 - t0) / (double)iters;

    printf("%-40s %12.1f %12.1f %9.2fx %12s\n",
           "Rounded_decode (1007 B -> 761 Fq)", up_rd, sf_rd, up_rd / sf_rd, "~1521 -> 0");

    if (sink == 0x77777777) {
        printf("sink=%d\n", (int)sink);
    }
    return 0;
}
