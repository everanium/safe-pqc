/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream QR-UOV Round-3 reference
 * blocks (C % QRUOV_q reduction, 256-byte secret-indexed gf_inv_table,
 * branching rejection sampler, and row-pointer-swapping linsys solver) against
 * constant-time zero-DIV safe_qruov replacements across GF(7), GF(31), and
 * GF(127).
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_qruov.h"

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

/* =========================================================================
 * Exact Upstream Compile-Time Constant-% Baselines (src/gf.h & src/linsys.c)
 * ========================================================================= */

static const uint8_t up_inv_7[256] = {0, 1, 4, 5, 2, 3, 6};

static const uint8_t up_inv_31[256] = {
    0, 1, 16, 21, 8, 25, 26, 9, 4, 7, 28, 17, 13, 12, 20, 29,
    2, 11, 19, 18, 14, 3, 24, 27, 22, 5, 6, 23, 10, 15, 30
};

static const uint8_t up_inv_127[256] = {
    0, 1, 64, 85, 32, 51, 106, 109, 16, 113, 89, 104, 53, 88, 118, 17,
    8, 15, 120, 107, 108, 121, 52, 116, 90, 61, 44, 80, 59, 92, 72, 41,
    4, 77, 71, 98, 60, 103, 117, 114, 54, 31, 124, 65, 26, 48, 58, 100,
    45, 70, 94, 5, 22, 12, 40, 97, 93, 78, 46, 28, 36, 25, 84, 125,
    2, 43, 102, 91, 99, 81, 49, 34, 30, 87, 115, 105, 122, 33, 57, 82,
    27, 69, 79, 101, 62, 3, 96, 73, 13, 10, 24, 67, 29, 56, 50, 123,
    86, 55, 35, 68, 47, 83, 66, 37, 11, 75, 6, 19, 20, 7, 112, 119,
    110, 9, 39, 74, 23, 38, 14, 111, 18, 21, 76, 95, 42, 63, 126
};

SAFE_PQC_NOINLINE static uint32_t upstream_field_op_127(const uint32_t *xs, const uint8_t *as, size_t n) {
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < n; i++) {
        uint8_t r = (uint8_t)(xs[i] % 127U);
        uint8_t inv = up_inv_127[as[i]];
        acc += (uint32_t)r ^ (uint32_t)inv;
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t safe_field_op_127(
    const uint32_t *xs,
    const uint8_t *as,
    uint8_t *inv_out,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    safe_qruov_gf_inv_batch(inv_out, as, n, 127U);
    for (i = 0U; i < n; i++) {
        uint8_t r = safe_qruov_gf_reduce_127(xs[i]);
        acc += (uint32_t)r ^ (uint32_t)inv_out[i];
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t upstream_field_op_31(const uint32_t *xs, const uint8_t *as, size_t n) {
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < n; i++) {
        uint8_t r = (uint8_t)(xs[i] % 31U);
        uint8_t inv = up_inv_31[as[i]];
        acc += (uint32_t)r ^ (uint32_t)inv;
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t safe_field_op_31(
    const uint32_t *xs,
    const uint8_t *as,
    uint8_t *inv_out,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    safe_qruov_gf_inv_batch(inv_out, as, n, 31U);
    for (i = 0U; i < n; i++) {
        uint8_t r = safe_qruov_gf_reduce_31(xs[i]);
        acc += (uint32_t)r ^ (uint32_t)inv_out[i];
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t upstream_field_op_7(const uint32_t *xs, const uint8_t *as, size_t n) {
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < n; i++) {
        uint8_t r = (uint8_t)(xs[i] % 7U);
        uint8_t inv = up_inv_7[as[i]];
        acc += (uint32_t)r ^ (uint32_t)inv;
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t safe_field_op_7(
    const uint32_t *xs,
    const uint8_t *as,
    uint8_t *inv_out,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    safe_qruov_gf_inv_batch(inv_out, as, n, 7U);
    for (i = 0U; i < n; i++) {
        uint8_t r = safe_qruov_gf_reduce_7(xs[i]);
        acc += (uint32_t)r ^ (uint32_t)inv_out[i];
    }
    return acc;
}

SAFE_PQC_NOINLINE static void upstream_rejection_sample(
    uint8_t *dst,
    size_t tau,
    size_t length,
    uint8_t q
) {
    size_t i;
    const uint8_t *aux;
    const uint8_t *aux_end;
    for (i = 0U; i < tau; i++) {
        dst[i] &= q;
    }
    aux = dst + length;
    aux_end = dst + tau;
    while (aux < aux_end && *aux == q) {
        aux++;
    }
    for (i = 0U; i < length; i++) {
        if (dst[i] == q) {
            if (aux < aux_end) {
                dst[i] = *aux++;
                while (aux < aux_end && *aux == q) {
                    aux++;
                }
            } else {
                dst[i] = 0U;
            }
        }
    }
}

/* Upstream pointer-swapping linsys specialized to compile-time constant Q = 127, M = 54. */
#define UP_M127 54
#define UP_Q127 127U

typedef struct {
    uint8_t *col;
    uint8_t original_row_id;
} up_row_t;

typedef struct {
    up_row_t row[UP_M127];
    up_row_t *eqn[UP_M127];
    uint8_t index[UP_M127];
    int rank;
} up_ech127_t;

#define UP_EQN(E, I, J) ((E)->eqn[(I)]->col[(J)])

SAFE_PQC_NOINLINE static int upstream_linsys_solve_1q127L3(
    uint8_t *x_out,
    const uint8_t *mat_in,
    const uint8_t *b,
    const uint8_t *free_x
) {
    uint8_t mat[UP_M127 * UP_M127];
    uint8_t b2[UP_M127];
    up_ech127_t ech;
    int i;
    int c = -1;
    int pivot_idx;
    int free_pos = 0;
    int col;

    memcpy(mat, mat_in, sizeof(mat));
    for (i = 0; i < UP_M127; i++) {
        ech.row[i].col = &mat[i * UP_M127];
        ech.row[i].original_row_id = (uint8_t)i;
        ech.eqn[i] = &ech.row[i];
        ech.index[i] = UINT8_C(0xff);
    }
    ech.rank = 0;

    for (i = 0; i < UP_M127; i++) {
        int j;
        int k;
        int r;
        uint8_t pivot;
        uint8_t inv;
        c++;
        if (c >= UP_M127) {
            break;
        }
        j = i;
        while (UP_EQN(&ech, j, c) == 0U) {
            j++;
            if (j >= UP_M127) {
                c++;
                if (c >= UP_M127) {
                    goto lu_done;
                }
                j = i;
            }
        }
        {
            up_row_t *tmp = ech.eqn[i];
            ech.eqn[i] = ech.eqn[j];
            ech.eqn[j] = tmp;
        }
        ech.index[ech.rank++] = (uint8_t)c;
        pivot = UP_EQN(&ech, i, c);
        inv = up_inv_127[pivot];
        UP_EQN(&ech, i, i) = pivot;
        for (k = c + 1; k < UP_M127; k++) {
            UP_EQN(&ech, i, k) = (uint8_t)(((uint32_t)inv * UP_EQN(&ech, i, k)) % UP_Q127);
        }
        for (r = i + 1; r < UP_M127; r++) {
            uint8_t mul = UP_EQN(&ech, r, c);
            uint8_t m_mul = (uint8_t)(mul ^ UP_Q127);
            int t;
            UP_EQN(&ech, r, i) = mul;
            for (t = c + 1; t < UP_M127; t++) {
                UP_EQN(&ech, r, t) = (uint8_t)(
                    ((uint32_t)UP_EQN(&ech, r, t) + (uint32_t)m_mul * UP_EQN(&ech, i, t)) % UP_Q127
                );
            }
        }
    }
lu_done:
    if (ech.rank < UP_M127 - 2) {
        return -1;
    }

    memset(b2, 0, sizeof(b2));
    for (i = 0; i < ech.rank; i++) {
        uint8_t rhs = b[ech.eqn[i]->original_row_id];
        uint32_t sum = 0U;
        int k;
        uint8_t dp;
        uint8_t tmp;
        for (k = 0; k < i; k++) {
            sum += (uint32_t)UP_EQN(&ech, i, k) * b2[k];
        }
        dp = (uint8_t)(sum % UP_Q127);
        tmp = (uint8_t)(((uint32_t)rhs + UP_Q127 - dp) % UP_Q127);
        b2[i] = (uint8_t)(((uint32_t)tmp * up_inv_127[UP_EQN(&ech, i, i)]) % UP_Q127);
    }

    pivot_idx = ech.rank - 1;
    for (col = UP_M127 - 1; col >= 0; col--) {
        if (pivot_idx >= 0 && col == (int)ech.index[pivot_idx]) {
            uint32_t sum = 0U;
            int k;
            uint8_t dp;
            for (k = col + 1; k < UP_M127; k++) {
                sum += (uint32_t)UP_EQN(&ech, pivot_idx, k) * x_out[k];
            }
            dp = (uint8_t)(sum % UP_Q127);
            x_out[col] = (uint8_t)(((uint32_t)b2[pivot_idx] + UP_Q127 - dp) % UP_Q127);
            pivot_idx--;
        } else {
            x_out[col] = free_x[free_pos++];
        }
    }
    return 0;
}

int main(void) {
    enum { FIELD_N = 1024, FIELD_ITERS = 4000, SAMPLE_ITERS = 10000, LINSYS_ITERS = 2000 };
    static uint32_t xs[FIELD_N];
    static uint8_t as7[FIELD_N];
    static uint8_t as31[FIELD_N];
    static uint8_t as127[FIELD_N];
    static uint8_t inv_buf[FIELD_N];
    static uint8_t sample_raw[226];
    static uint8_t sample_work[226];
    static uint8_t splitrank_raw[156 * 16];
    static uint8_t mat54[UP_M127 * UP_M127];
    static uint8_t rhs54[UP_M127];
    static uint8_t free54[UP_M127];
    static uint8_t sol_up[UP_M127];
    static uint8_t sol_ct[UP_M127];
    bench_rng_t rng = {UINT64_C(0x7152756f7642656e)};
    volatile uint64_t sink = 0U;
    size_t i;
    int it;
    double t0;
    double t1;

    for (i = 0U; i < FIELD_N; i++) {
        uint64_t r = bench_rng_next(&rng);
        xs[i] = (uint32_t)(r & UINT64_C(0xffff));
        as7[i] = (uint8_t)(r % 7U);
        as31[i] = (uint8_t)(r % 31U);
        as127[i] = (uint8_t)(r % 127U);
    }
    for (i = 0U; i < sizeof(sample_raw); i++) {
        sample_raw[i] = (uint8_t)(bench_rng_next(&rng) & 0xffU);
    }
    for (i = 0U; i < sizeof(splitrank_raw); i++) {
        splitrank_raw[i] = (uint8_t)(bench_rng_next(&rng) & 0xffU);
    }
    for (i = 0U; i < sizeof(mat54); i++) {
        mat54[i] = (uint8_t)(bench_rng_next(&rng) % UP_Q127);
    }
    for (i = 0U; i < UP_M127; i++) {
        mat54[i * UP_M127 + i] = (uint8_t)(1U + (i % 126U));
        rhs54[i] = (uint8_t)(bench_rng_next(&rng) % UP_Q127);
        free54[i] = (uint8_t)(bench_rng_next(&rng) % UP_Q127);
    }

    printf("QR-UOV Head-to-Head Microbenchmarks (Upstream Reference vs safe-pqc)\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("%-42s | %10s | %10s | %8s\n", "Block / Operation", "Upstream", "safe-pqc", "Ratio");
    printf("--------------------------------------------------------------------------------\n");

    /* 1. Field reduce + inverse x1024 across q in {7, 31, 127}. */
    t0 = now_ns();
    for (it = 0; it < FIELD_ITERS; it++) {
        sink += upstream_field_op_7(xs, as7, FIELD_N);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)FIELD_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < FIELD_ITERS; it++) {
            sink += safe_field_op_7(xs, as7, inv_buf, FIELD_N);
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)FIELD_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "GF(7) reduce + inv batch (N=1024)", up_ns, ct_ns, up_ns / ct_ns);
    }

    t0 = now_ns();
    for (it = 0; it < FIELD_ITERS; it++) {
        sink += upstream_field_op_31(xs, as31, FIELD_N);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)FIELD_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < FIELD_ITERS; it++) {
            sink += safe_field_op_31(xs, as31, inv_buf, FIELD_N);
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)FIELD_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "GF(31) reduce + inv batch (N=1024)", up_ns, ct_ns, up_ns / ct_ns);
    }

    t0 = now_ns();
    for (it = 0; it < FIELD_ITERS; it++) {
        sink += upstream_field_op_127(xs, as127, FIELD_N);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)FIELD_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < FIELD_ITERS; it++) {
            sink += safe_field_op_127(xs, as127, inv_buf, FIELD_N);
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)FIELD_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "GF(127) reduce + inv batch (N=1024)", up_ns, ct_ns, up_ns / ct_ns);
    }

    /* 2. Vinegar rejection sampler (1q127L3: tau=192, v=156). */
    t0 = now_ns();
    for (it = 0; it < SAMPLE_ITERS; it++) {
        memcpy(sample_work, sample_raw, 192U);
        sample_work[0] ^= (uint8_t)it;
        upstream_rejection_sample(sample_work, 192U, 156U, 127U);
        sink += sample_work[0];
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)SAMPLE_ITERS;
        double ct_ns;
        double sr_ns;
        t0 = now_ns();
        for (it = 0; it < SAMPLE_ITERS; it++) {
            memcpy(sample_work, sample_raw, 192U);
            sample_work[0] ^= (uint8_t)it;
            (void)safe_qruov_sample_fq_ct(sample_work, 192U, 156U, 127U);
            sink += sample_work[0];
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)SAMPLE_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "Sample F_127 KAT-exact (tau=192, v=156)", up_ns, ct_ns, up_ns / ct_ns);

        t0 = now_ns();
        for (it = 0; it < SAMPLE_ITERS; it++) {
            (void)safe_qruov_sample_fq_splitrank_ct(sample_work, 156U, splitrank_raw, 127U);
            sink += sample_work[0];
        }
        t1 = now_ns();
        sr_ns = (t1 - t0) / (double)SAMPLE_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "Sample F_127 128b SplitRank (v=156, 0-rej)", up_ns, sr_ns, up_ns / sr_ns);
    }

    /* 3. Linear solver 54x54 over GF(127) (1q127L3). */
    (void)upstream_linsys_solve_1q127L3(sol_up, mat54, rhs54, free54);
    (void)safe_qruov_linsys_solve_ct(sol_ct, NULL, mat54, rhs54, free54, UP_M127, UP_Q127, 2U, 0);
    if (memcmp(sol_up, sol_ct, UP_M127) != 0) {
        fprintf(stderr, "BENCH PARITY ERROR: linsys mismatch\n");
        return 1;
    }

    t0 = now_ns();
    for (it = 0; it < LINSYS_ITERS; it++) {
        (void)upstream_linsys_solve_1q127L3(sol_up, mat54, rhs54, free54);
        sink += sol_up[0];
    }
    t1 = now_ns();
    {
        double up_us = ((t1 - t0) / (double)LINSYS_ITERS) / 1000.0;
        double ct_us;
        t0 = now_ns();
        for (it = 0; it < LINSYS_ITERS; it++) {
            (void)safe_qruov_linsys_solve_ct(
                sol_ct, NULL, mat54, rhs54, free54, UP_M127, UP_Q127, 2U, 0
            );
            sink += sol_ct[0];
        }
        t1 = now_ns();
        ct_us = ((t1 - t0) / (double)LINSYS_ITERS) / 1000.0;
        printf("%-42s | %8.2f us | %8.2f us | %7.2fx\n",
               "LU Solve 54x54 GF(127) (1q127L3)", up_us, ct_us, up_us / ct_us);
    }

    printf("--------------------------------------------------------------------------------\n");
    (void)sink;
    return 0;
}
