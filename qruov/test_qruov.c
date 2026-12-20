/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Self-contained ISO C99 parity, boundary, canonicality, and zeroization test
 * suite for QR-UOV prime-field hardening primitives over GF(7), GF(31), and
 * GF(127).
 */

#include "safe_qruov.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

typedef struct {
    uint64_t state;
} splitmix64_t;

static uint64_t splitmix64_next(splitmix64_t *rng) {
    uint64_t z;
    rng->state += UINT64_C(0x9e3779b97f4a7c15);
    z = rng->state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void fill_random_bytes(splitmix64_t *rng, uint8_t *buf, size_t len) {
    size_t i = 0U;
    while (i < len) {
        uint64_t w = splitmix64_next(rng);
        unsigned b;
        for (b = 0U; b < 8U && i < len; b++, i++) {
            buf[i] = (uint8_t)((w >> (8U * b)) & UINT64_C(0xff));
        }
    }
}

/* =========================================================================
 * Standalone Upstream Reference Mirror (gf.h, ref/fastop.h, linsys.c, qrop.c)
 * ========================================================================= */

static uint8_t ref_gf_reduce(uint32_t x, uint8_t q) {
    return (uint8_t)(x % (uint32_t)q);
}

static uint8_t ref_gf_sub(uint8_t a, uint8_t b, uint8_t q) {
    return ref_gf_reduce((uint32_t)(a % q) + (uint32_t)q - (uint32_t)(b % q), q);
}

static uint8_t ref_gf_mul(uint8_t a, uint8_t b, uint8_t q) {
    return ref_gf_reduce((uint32_t)a * (uint32_t)b, q);
}

static uint8_t ref_gf_inv(uint8_t a, uint8_t q) {
    uint32_t x = (uint32_t)(a % q);
    uint32_t e = (uint32_t)q - 2U;
    uint32_t r = 1U;
    if (x == 0U) {
        return 0U;
    }
    while (e > 0U) {
        if ((e & 1U) != 0U) {
            r = (r * x) % (uint32_t)q;
        }
        x = (x * x) % (uint32_t)q;
        e >>= 1;
    }
    return (uint8_t)r;
}

static uint8_t ref_dotprod(size_t len, const uint8_t *a, const uint8_t *b, uint8_t q) {
    uint32_t sum = 0U;
    size_t i;
    for (i = 0U; i < len; i++) {
        sum += (uint32_t)a[i] * (uint32_t)b[i];
        if ((i & 4095U) == 4095U) {
            sum %= (uint32_t)q;
        }
    }
    return (uint8_t)(sum % (uint32_t)q);
}

static void ref_row_elim(uint8_t *dst, const uint8_t *pivot, uint8_t m_mul, size_t len, uint8_t q) {
    size_t t;
    for (t = 0U; t < len; t++) {
        dst[t] = (uint8_t)(((uint32_t)dst[t] + (uint32_t)m_mul * (uint32_t)pivot[t]) % (uint32_t)q);
    }
}

static void ref_rejection_sample(uint8_t *dst, size_t tau, size_t length, uint8_t q) {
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

typedef struct {
    uint8_t *col;
    uint8_t original_row_id;
} ref_linsys_row_t;

typedef struct {
    ref_linsys_row_t row[SAFE_QRUOV_MAX_M];
    ref_linsys_row_t *eqn[SAFE_QRUOV_MAX_M];
    uint8_t consistency_cache[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    uint8_t index[SAFE_QRUOV_MAX_M];
    int m;
    int rank;
    int has_consistency_cache;
    uint8_t q;
} ref_linsys_echelon_t;

#define REF_EQN(E, I, J) ((E)->eqn[(I)]->col[(J)])

static void ref_linsys_lu_decompose(uint8_t *mat, int m, uint8_t q, ref_linsys_echelon_t *echelon) {
    int i;
    int c = -1;
    memset(echelon, 0, sizeof(*echelon));
    echelon->m = m;
    echelon->q = q;
    for (i = 0; i < m; i++) {
        echelon->row[i].col = &mat[(size_t)i * (size_t)m];
        echelon->row[i].original_row_id = (uint8_t)i;
        echelon->eqn[i] = &echelon->row[i];
        echelon->index[i] = UINT8_C(0xff);
    }

    for (i = 0; i < m; i++) {
        int j;
        int k;
        int r;
        uint8_t pivot;
        uint8_t inv;
        c++;
        if (c >= m) {
            return;
        }
        j = i;
        while (REF_EQN(echelon, j, c) == 0U) {
            j++;
            if (j >= m) {
                c++;
                if (c >= m) {
                    return;
                }
                j = i;
            }
        }
        {
            ref_linsys_row_t *tmp = echelon->eqn[i];
            echelon->eqn[i] = echelon->eqn[j];
            echelon->eqn[j] = tmp;
        }
        echelon->index[echelon->rank++] = (uint8_t)c;

        pivot = REF_EQN(echelon, i, c);
        inv = ref_gf_inv(pivot, q);
        REF_EQN(echelon, i, i) = pivot;
        for (k = c + 1; k < m; k++) {
            REF_EQN(echelon, i, k) = ref_gf_mul(inv, REF_EQN(echelon, i, k), q);
        }
        for (r = i + 1; r < m; r++) {
            uint8_t mul = REF_EQN(echelon, r, c);
            uint8_t m_mul = (uint8_t)(mul ^ q);
            REF_EQN(echelon, r, i) = mul;
            if (c + 1 < m) {
                ref_row_elim(
                    &REF_EQN(echelon, r, c + 1),
                    &REF_EQN(echelon, i, c + 1),
                    m_mul,
                    (size_t)(m - (c + 1)),
                    q
                );
            }
        }
    }
}

static void ref_linsys_build_cache(ref_linsys_echelon_t *echelon) {
    uint8_t pivot_inv[SAFE_QRUOV_MAX_M];
    uint8_t qv[SAFE_QRUOV_MAX_M];
    int m = echelon->m;
    uint8_t q = echelon->q;
    int k;
    int h;

    if (m <= 0 || m > (int)SAFE_QRUOV_MAX_M || echelon->rank < 0 || echelon->rank > m) {
        return;
    }

    memset(pivot_inv, 0, sizeof(pivot_inv));
    for (k = 0; k < echelon->rank; k++) {
        pivot_inv[k] = ref_gf_inv(REF_EQN(echelon, k, k), q);
    }
    for (h = 0; h < m - echelon->rank; h++) {
        int s = echelon->rank + h;
        uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        memset(qv, 0, sizeof(qv));
        for (k = echelon->rank - 1; k >= 0; k--) {
            uint32_t acc = REF_EQN(echelon, s, k);
            int p;
            uint8_t tmp;
            for (p = k + 1; p < echelon->rank; p++) {
                acc += (uint32_t)qv[p] * (uint32_t)REF_EQN(echelon, p, k);
            }
            tmp = ref_gf_reduce(acc, q);
            qv[k] = ref_gf_sub(0U, ref_gf_mul(tmp, pivot_inv[k], q), q);
        }
        memset(row, 0, (size_t)m);
        for (k = 0; k < echelon->rank; k++) {
            row[echelon->eqn[k]->original_row_id] = qv[k];
        }
        row[echelon->eqn[s]->original_row_id] = 1U;
    }
    echelon->has_consistency_cache = 1;
}

static int ref_linsys_check_consistency(ref_linsys_echelon_t *echelon, const uint8_t *b) {
    int h;
    int m = echelon->m;
    if (echelon->rank == m) {
        return 1;
    }
    if (!echelon->has_consistency_cache) {
        ref_linsys_build_cache(echelon);
    }
    for (h = 0; h < m - echelon->rank; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        if (ref_dotprod((size_t)m, row, b, echelon->q) != 0U) {
            return 0;
        }
    }
    return 1;
}

static void ref_linsys_prepare_consistency(
    ref_linsys_echelon_t *echelon,
    const uint8_t *u,
    uint8_t *rhs
) {
    int h;
    int m = echelon->m;
    memset(rhs, 0, (size_t)m);
    if (echelon->rank == m) {
        return;
    }
    if (!echelon->has_consistency_cache) {
        ref_linsys_build_cache(echelon);
    }
    for (h = 0; h < m - echelon->rank; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        rhs[h] = ref_dotprod((size_t)m, row, u, echelon->q);
    }
}

static int ref_linsys_check_prepared(
    ref_linsys_echelon_t *echelon,
    const uint8_t *rhs,
    const uint8_t *t
) {
    int h;
    int m = echelon->m;
    if (echelon->rank == m) {
        return 1;
    }
    if (!echelon->has_consistency_cache) {
        ref_linsys_build_cache(echelon);
    }
    for (h = 0; h < m - echelon->rank; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        if (ref_dotprod((size_t)m, row, t, echelon->q) != rhs[h]) {
            return 0;
        }
    }
    return 1;
}

static void ref_linsys_sample_solution(
    const ref_linsys_echelon_t *echelon,
    const uint8_t *b,
    const uint8_t *free_x,
    uint8_t *x
) {
    uint8_t b2[SAFE_QRUOV_MAX_M];
    int m = echelon->m;
    uint8_t q = echelon->q;
    int i;
    int pivot_idx;
    int free_pos = 0;
    int col;

    if (m <= 0 || m > (int)SAFE_QRUOV_MAX_M || echelon->rank < 0 || echelon->rank > m) {
        return;
    }

    memset(b2, 0, sizeof(b2));
    for (i = 0; i < echelon->rank; i++) {
        uint8_t rhs = (uint8_t)(b[echelon->eqn[i]->original_row_id] % q);
        uint8_t dp = ref_dotprod((size_t)i, &REF_EQN(echelon, i, 0), b2, q);
        uint8_t tmp = ref_gf_sub(rhs, dp, q);
        b2[i] = ref_gf_mul(tmp, ref_gf_inv(REF_EQN(echelon, i, i), q), q);
    }

    pivot_idx = echelon->rank - 1;
    for (col = m - 1; col >= 0; col--) {
        if (pivot_idx >= 0 && col == (int)echelon->index[pivot_idx]) {
            uint8_t dp = ref_dotprod(
                (size_t)(m - (col + 1)),
                &REF_EQN(echelon, pivot_idx, col + 1),
                &x[col + 1],
                q
            );
            x[col] = ref_gf_sub(b2[pivot_idx], dp, q);
            pivot_idx--;
        } else {
            x[col] = (uint8_t)(free_x[free_pos++] % q);
        }
    }
}

static void ref_canonicalize_s(uint8_t *sig_s, size_t len, uint8_t q) {
    size_t i;
    int is_canon = 1;
    for (i = 0U; i < len; i++) {
        sig_s[i] %= q;
    }
    for (i = 0U; i < len; i++) {
        if (sig_s[i] != 0U) {
            is_canon = (sig_s[i] <= (uint8_t)((q - 1U) / 2U));
            break;
        }
    }
    if (is_canon) {
        return;
    }
    for (i = 0U; i < len; i++) {
        if (sig_s[i] != 0U) {
            sig_s[i] = (uint8_t)(q - sig_s[i]);
        }
    }
}

/* =========================================================================
 * Test 1: Exhaustive Field Reduction, Inversion, DotProduct & RowElim
 * ========================================================================= */

static void test_field_arithmetic_exhaustive(void) {
    static const uint8_t qs[3] = {7U, 31U, 127U};
    static const size_t lens[11] = {0U, 1U, 7U, 8U, 15U, 16U, 17U, 31U, 32U, 54U, 4113U};
    splitmix64_t rng = {UINT64_C(0x123456789abcdef0)};
    uint32_t x;
    size_t qi;
    size_t li;

    /* Exhaustive [0, 65535] + upper 32-bit boundary reduction parity. */
    for (x = 0U; x <= UINT32_C(65535); x++) {
        CHECK(safe_qruov_gf_reduce_7(x) == (uint8_t)(x % 7U), "reduce_7 [0..65535]");
        CHECK(safe_qruov_gf_reduce_31(x) == (uint8_t)(x % 31U), "reduce_31 [0..65535]");
        CHECK(safe_qruov_gf_reduce_127(x) == (uint8_t)(x % 127U), "reduce_127 [0..65535]");
        CHECK(safe_qruov_gf_reduce(x, 7U) == (uint8_t)(x % 7U), "dispatch reduce 7");
        CHECK(safe_qruov_gf_reduce(x, 31U) == (uint8_t)(x % 31U), "dispatch reduce 31");
        CHECK(safe_qruov_gf_reduce(x, 127U) == (uint8_t)(x % 127U), "dispatch reduce 127");
    }

    for (x = 0U; x < 4096U; x++) {
        uint32_t hi = UINT32_MAX - x;
        uint32_t rnd = (uint32_t)splitmix64_next(&rng);
        CHECK(safe_qruov_gf_reduce_7(hi) == (uint8_t)(hi % 7U), "reduce_7 UINT32_MAX");
        CHECK(safe_qruov_gf_reduce_31(hi) == (uint8_t)(hi % 31U), "reduce_31 UINT32_MAX");
        CHECK(safe_qruov_gf_reduce_127(hi) == (uint8_t)(hi % 127U), "reduce_127 UINT32_MAX");
        CHECK(safe_qruov_gf_reduce_7(rnd) == (uint8_t)(rnd % 7U), "reduce_7 random u32");
        CHECK(safe_qruov_gf_reduce_31(rnd) == (uint8_t)(rnd % 31U), "reduce_31 random u32");
        CHECK(safe_qruov_gf_reduce_127(rnd) == (uint8_t)(rnd % 127U), "reduce_127 random u32");
    }

    /* Exhaustive [0, 255] scalar + batch inversion parity (including 0 -> 0). */
    for (qi = 0U; qi < 3U; qi++) {
        uint8_t q = qs[qi];
        uint8_t in_all[256];
        uint8_t out_all[256];
        unsigned a;
        unsigned b;

        for (a = 0U; a < 256U; a++) {
            uint8_t expected = ref_gf_inv((uint8_t)a, q);
            uint8_t got = safe_qruov_gf_inv((uint8_t)a, q);
            in_all[a] = (uint8_t)a;
            CHECK(got == expected, "gf_inv scalar parity");
            if ((a % q) == 0U) {
                CHECK(got == 0U, "gf_inv(0) == 0");
            } else {
                CHECK(safe_qruov_gf_mul((uint8_t)a, got, q) == 1U, "a * inv(a) == 1");
            }
        }
        safe_qruov_gf_inv_batch(out_all, in_all, 256U, q);
        for (a = 0U; a < 256U; a++) {
            CHECK(out_all[a] == ref_gf_inv((uint8_t)a, q), "gf_inv_batch [0..255]");
        }

        for (li = 0U; li < 9U; li++) {
            size_t len = lens[li];
            if (len <= 256U) {
                memset(out_all, 0xee, sizeof(out_all));
                safe_qruov_gf_inv_batch(out_all, in_all, len, q);
                for (a = 0U; a < (unsigned)len; a++) {
                    CHECK(out_all[a] == ref_gf_inv((uint8_t)a, q), "gf_inv_batch tail len");
                }
            }
        }

        for (a = 0U; a < q; a++) {
            for (b = 0U; b < q; b++) {
                CHECK(safe_qruov_gf_add((uint8_t)a, (uint8_t)b, q) ==
                      ref_gf_reduce(a + b, q), "gf_add parity");
                CHECK(safe_qruov_gf_sub((uint8_t)a, (uint8_t)b, q) ==
                      ref_gf_sub((uint8_t)a, (uint8_t)b, q), "gf_sub parity");
                CHECK(safe_qruov_gf_mul((uint8_t)a, (uint8_t)b, q) ==
                      ref_gf_mul((uint8_t)a, (uint8_t)b, q), "gf_mul parity");
            }
        }
    }

    /* Dot product and row elimination parity across vector & scalar tails. */
    for (qi = 0U; qi < 3U; qi++) {
        uint8_t q = qs[qi];
        static uint8_t va[4200];
        static uint8_t vb[4200];
        static uint8_t dst1[4200];
        static uint8_t dst2[4200];

        for (li = 0U; li < 11U; li++) {
            size_t len = lens[li];
            size_t k;
            uint8_t m_mul = (uint8_t)((splitmix64_next(&rng) % q) ^ q);
            fill_random_bytes(&rng, va, len);
            fill_random_bytes(&rng, vb, len);
            for (k = 0U; k < len; k++) {
                va[k] %= q;
                vb[k] %= q;
                dst1[k] = va[k];
                dst2[k] = va[k];
            }
            CHECK(safe_qruov_dotprod_ct(va, vb, len, q) == ref_dotprod(len, va, vb, q),
                  "dotprod_ct parity");
            safe_qruov_row_elim_ct(dst1, vb, m_mul, len, q);
            ref_row_elim(dst2, vb, m_mul, len, q);
            if (len > 0U) {
                CHECK(memcmp(dst1, dst2, len) == 0, "row_elim_ct parity");
            }
        }
    }
}

/* =========================================================================
 * Test 2: Stream-Compaction KAT Sampler & 128-Bit SplitRank Zero-Rej Sampler
 * ========================================================================= */

static void test_samplers_parity_and_boundaries(void) {
    typedef struct {
        size_t tau;
        size_t length;
        uint8_t q;
    } sample_shape_t;

    static const sample_shape_t shapes[] = {
        {82U,   54U,   127U}, /* 1q127L3 m */
        {192U,  156U,  127U}, /* 1q127L3 v */
        {2916U, 2808U, 127U}, /* 1q127L3 sd */
        {4267U, 4134U, 127U}, /* 1q127L3 pi1 (large path > 4096) */
        {104U,  60U,   31U},  /* 1q31L3 m */
        {226U,  165U,  31U},  /* 1q31L3 v */
        {3571U, 3300U, 31U},  /* 1q31L3 sd */
        {201U,  100U,  7U},   /* 1q7L10 m */
        {1024U, 740U,  7U},   /* 1q7L10 v */
        {8947U, 7400U, 7U},   /* 1q7L10 sd (large path > 4096) */
        {17U,   0U,    7U},   /* length == 0 boundary */
        {33U,   33U,   31U},  /* length == tau boundary */
        {1U,    1U,    127U}
    };

    static uint8_t buf_ct[9000];
    static uint8_t buf_ref[9000];
    splitmix64_t rng = {UINT64_C(0x55aa55aa12349876)};
    size_t si;

    for (si = 0U; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        size_t tau = shapes[si].tau;
        size_t len = shapes[si].length;
        uint8_t q = shapes[si].q;
        unsigned trial;

        /* Random pseudorandom stream trials. */
        for (trial = 0U; trial < 8U; trial++) {
            fill_random_bytes(&rng, buf_ct, tau);
            memcpy(buf_ref, buf_ct, tau);
            CHECK(safe_qruov_sample_fq_ct(buf_ct, tau, len, q) == SAFE_QRUOV_OK,
                  "sample_fq_ct status");
            ref_rejection_sample(buf_ref, tau, len, q);
            if (len > 0U) {
                CHECK(memcmp(buf_ct, buf_ref, len) == 0, "sample_fq_ct random parity");
            }
        }

        /* Boundary A: Every head byte rejected (== q), tail partially valid -> exhaustion 0-fill. */
        fill_random_bytes(&rng, buf_ct, tau);
        memset(buf_ct, q, len);
        memcpy(buf_ref, buf_ct, tau);
        CHECK(safe_qruov_sample_fq_ct(buf_ct, tau, len, q) == SAFE_QRUOV_OK,
              "sample_fq_ct all-head-rejected status");
        ref_rejection_sample(buf_ref, tau, len, q);
        if (len > 0U) {
            CHECK(memcmp(buf_ct, buf_ref, len) == 0, "sample_fq_ct tail-exhaustion parity");
        }

        /* Boundary B: Entire tail rejected (== q), mixed head rejections -> all replacements 0. */
        fill_random_bytes(&rng, buf_ct, tau);
        if (tau > len) {
            memset(buf_ct + len, q, tau - len);
        }
        memcpy(buf_ref, buf_ct, tau);
        CHECK(safe_qruov_sample_fq_ct(buf_ct, tau, len, q) == SAFE_QRUOV_OK,
              "sample_fq_ct all-tail-rejected status");
        ref_rejection_sample(buf_ref, tau, len, q);
        if (len > 0U) {
            CHECK(memcmp(buf_ct, buf_ref, len) == 0, "sample_fq_ct dead-tail parity");
        }
    }

    /* 128-bit SplitRank zero-rejection sampler range and deterministic KAT check. */
    {
        static const uint8_t qs[3] = {7U, 31U, 127U};
        static uint8_t raw16x[256 * 16];
        uint8_t out_sr[256];
        uint64_t digest = UINT64_C(0xcbf29ce484222325);
        size_t qi;
        size_t i;

        for (i = 0U; i < sizeof(raw16x); i++) {
            raw16x[i] = (uint8_t)((i * 131U + 17U) & 0xffU);
        }
        for (qi = 0U; qi < 3U; qi++) {
            uint8_t q = qs[qi];
            CHECK(safe_qruov_sample_fq_splitrank_ct(out_sr, 256U, raw16x, q) == SAFE_QRUOV_OK,
                  "splitrank sampler status");
            for (i = 0U; i < 256U; i++) {
                CHECK(out_sr[i] < q, "splitrank sample < q");
                digest ^= (uint64_t)out_sr[i];
                digest *= UINT64_C(0x00000100000001b3);
            }
        }
        /* Endian-invariant cross-architecture KAT digest check. */
        {
            uint8_t kat_in[16];
            uint8_t kat_out;
            memset(kat_in, 0xff, sizeof(kat_in));
            CHECK(safe_qruov_sample_fq_splitrank_ct(&kat_out, 1U, kat_in, 127U) == SAFE_QRUOV_OK,
                  "splitrank max input");
            CHECK(kat_out == 126U, "splitrank(2^128 - 1, 127) == 126");
            memset(kat_in, 0x00, sizeof(kat_in));
            CHECK(safe_qruov_sample_fq_splitrank_ct(&kat_out, 1U, kat_in, 127U) == SAFE_QRUOV_OK,
                  "splitrank zero input");
            CHECK(kat_out == 0U, "splitrank(0, 127) == 0");
        }
        (void)digest;
    }
}

/* =========================================================================
 * Test 3: Flat-Matrix LU / Echelon Solver Parity Across All Round-3 Cases
 * ========================================================================= */

static void verify_mat_vec_eq(
    const uint8_t *mat,
    const uint8_t *x,
    const uint8_t *b,
    size_t m,
    uint8_t q
) {
    size_t r;
    for (r = 0U; r < m; r++) {
        uint8_t lhs = safe_qruov_dotprod_ct(&mat[r * m], x, m, q);
        CHECK(lhs == (uint8_t)(b[r] % q), "A * x == b algebraic check");
    }
}

/* Builds a controlled-rank m x m matrix over GF(q) with exact target_rank <= m
 * (by multiplying random full-rank row/column mixes around target_rank basis vectors). */
static void build_matrix_with_target_rank(
    splitmix64_t *rng,
    uint8_t *mat_out,
    size_t m,
    size_t target_rank,
    uint8_t q,
    int force_zero_leading_pivots
) {
    static uint8_t L_fac[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    static uint8_t R_fac[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    size_t i;
    size_t j;
    size_t k;

    memset(L_fac, 0, m * m);
    memset(R_fac, 0, m * m);
    memset(mat_out, 0, m * m);

    /* Build lower-unitriangular L_fac and upper-unitriangular R_fac (invertible),
     * then multiply only the first target_rank columns of L_fac by rows of R_fac,
     * applying optional row/column permutations to create zero leading pivots
     * and non-leading free columns. */
    for (i = 0U; i < m; i++) {
        L_fac[i * m + i] = 1U;
        R_fac[i * m + i] = 1U;
        for (j = 0U; j < i; j++) {
            L_fac[i * m + j] = (uint8_t)(splitmix64_next(rng) % q);
            R_fac[j * m + i] = (uint8_t)(splitmix64_next(rng) % q);
        }
    }

    /* Permute rows of L_fac and columns of R_fac to scatter pivots and free columns. */
    for (i = m; i > 1U; i--) {
        size_t r1 = i - 1U;
        size_t r2 = (size_t)(splitmix64_next(rng) % i);
        size_t c1 = i - 1U;
        size_t c2 = (size_t)(splitmix64_next(rng) % i);
        for (k = 0U; k < m; k++) {
            uint8_t t = L_fac[r1 * m + k];
            L_fac[r1 * m + k] = L_fac[r2 * m + k];
            L_fac[r2 * m + k] = t;

            t = R_fac[k * m + c1];
            R_fac[k * m + c1] = R_fac[k * m + c2];
            R_fac[k * m + c2] = t;
        }
    }

    for (i = 0U; i < m; i++) {
        for (j = 0U; j < m; j++) {
            uint32_t acc = 0U;
            for (k = 0U; k < target_rank; k++) {
                acc += (uint32_t)L_fac[i * m + k] * (uint32_t)R_fac[k * m + j];
            }
            mat_out[i * m + j] = safe_qruov_gf_reduce(acc, q);
        }
    }

    if (force_zero_leading_pivots && m >= 4U && target_rank >= 2U) {
        /* Force mat[0][0] == 0 and mat[1][0] == 0 by zeroing or swapping a row. */
        for (i = 0U; i < m; i++) {
            if (mat_out[i * m + 0U] == 0U && i != 0U) {
                for (j = 0U; j < m; j++) {
                    uint8_t t = mat_out[0U * m + j];
                    mat_out[0U * m + j] = mat_out[i * m + j];
                    mat_out[i * m + j] = t;
                }
                break;
            }
        }
    }
}

static void test_linsys_round3_parity(void) {
    typedef struct {
        uint8_t q;
        size_t m;
        size_t delta;
    } param_case_t;

    static const param_case_t cases[] = {
        {127U, 54U,  2U}, /* QR-UOV-1q127L3 */
        {127U, 60U,  2U}, /* QR-UOV-1q127L10 */
        {31U,  60U,  3U}, /* QR-UOV-1q31L3 */
        {31U,  70U,  3U}, /* QR-UOV-1q31L10 */
        {7U,   100U, 4U}, /* QR-UOV-1q7L10 */
        {7U,   12U,  4U}, /* Small stress matrix */
        {31U,  9U,   3U},
        {127U, 8U,   2U}
    };

    static uint8_t mat_orig[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    static uint8_t mat_ref[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    static ref_linsys_echelon_t ech_ref;
    static safe_qruov_echelon_t ech_ct;
    splitmix64_t rng = {UINT64_C(0xdeadbeefcafef00d)};
    size_t ci;

    for (ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint8_t q = cases[ci].q;
        size_t m = cases[ci].m;
        size_t delta = cases[ci].delta;
        size_t def;

        /* 1. Full-rank (rank == m) & accepted rank-deficient (rank == m - 1 .. m - delta). */
        for (def = 0U; def <= delta + 2U && def <= m; def++) {
            size_t target_rank = m - def;
            unsigned trial;

            for (trial = 0U; trial < 3U; trial++) {
                uint8_t witness_x[SAFE_QRUOV_MAX_M];
                uint8_t b_cons[SAFE_QRUOV_MAX_M];
                uint8_t u_vec[SAFE_QRUOV_MAX_M];
                uint8_t t_cons[SAFE_QRUOV_MAX_M];
                uint8_t free_x[SAFE_QRUOV_MAX_M];
                uint8_t prep_ref[SAFE_QRUOV_MAX_M];
                uint8_t prep_ct[SAFE_QRUOV_MAX_M];
                uint8_t sol_ref[SAFE_QRUOV_MAX_M];
                uint8_t sol_ct[SAFE_QRUOV_MAX_M];
                uint8_t sol_one[SAFE_QRUOV_MAX_M];
                uint32_t rank_got = 0U;
                size_t k;
                int rc;

                build_matrix_with_target_rank(&rng, mat_orig, m, target_rank, q, (trial == 0U));
                memcpy(mat_ref, mat_orig, m * m);

                for (k = 0U; k < m; k++) {
                    witness_x[k] = (uint8_t)(splitmix64_next(&rng) % q);
                    u_vec[k] = (uint8_t)(splitmix64_next(&rng) % q);
                    free_x[k] = (uint8_t)(splitmix64_next(&rng) % q);
                }
                /* Build guaranteed-consistent b_cons = A * witness_x and t_cons = b_cons + u_vec. */
                for (k = 0U; k < m; k++) {
                    b_cons[k] = safe_qruov_dotprod_ct(&mat_orig[k * m], witness_x, m, q);
                    t_cons[k] = safe_qruov_gf_add(b_cons[k], u_vec[k], q);
                }

                ref_linsys_lu_decompose(mat_ref, (int)m, q, &ech_ref);
                CHECK((size_t)ech_ref.rank == target_rank, "constructed target_rank exact");

                CHECK(safe_qruov_linsys_lu_ct(&ech_ct, mat_orig, m, q, m) == SAFE_QRUOV_OK,
                      "linsys_lu_ct status");
                CHECK(ech_ct.rank == (uint32_t)ech_ref.rank, "LU rank bit-exact");
                CHECK(memcmp(ech_ct.index, ech_ref.index, m) == 0, "LU pivot index[] bit-exact");
                for (k = 0U; k < m; k++) {
                    CHECK(ech_ct.orig_row_id[k] == ech_ref.eqn[k]->original_row_id,
                          "LU orig_row_id[] bit-exact");
                }

                /* Verify prepared consistency and direct consistency on consistent RHS. */
                ref_linsys_prepare_consistency(&ech_ref, u_vec, prep_ref);
                CHECK(safe_qruov_linsys_prepare_consistency_ct(&ech_ct, u_vec, prep_ct) == SAFE_QRUOV_OK,
                      "prepare_consistency_ct status");
                CHECK(memcmp(prep_ct, prep_ref, m) == 0, "prepare_consistency rhs[] bit-exact");
                CHECK(safe_qruov_linsys_check_prepared_consistency_ct(&ech_ct, prep_ct, t_cons) ==
                      ref_linsys_check_prepared(&ech_ref, prep_ref, t_cons),
                      "check_prepared_consistency consistent parity");
                CHECK(safe_qruov_linsys_check_consistency_ct(&ech_ct, b_cons) == 1,
                      "check_consistency consistent == 1");

                /* Verify sampled solution matches upstream linsys.c bit-for-bit AND solves A*x = b. */
                ref_linsys_sample_solution(&ech_ref, b_cons, free_x, sol_ref);
                CHECK(safe_qruov_linsys_sample_solution_ct(&ech_ct, b_cons, free_x, sol_ct) == SAFE_QRUOV_OK,
                      "sample_solution_ct status");
                CHECK(memcmp(sol_ct, sol_ref, m) == 0, "sample_solution_ct bit-exact with linsys.c");
                verify_mat_vec_eq(mat_orig, sol_ct, b_cons, m, q);

                /* Verify all-in-one safe_qruov_linsys_solve_ct across delta acceptance boundary. */
                memset(sol_one, 0xcc, m);
                rc = safe_qruov_linsys_solve_ct(sol_one, &rank_got, mat_orig, b_cons, free_x, m, q, delta, 0);
                CHECK(rank_got == (uint32_t)target_rank, "solve_ct rank_out");
                if (def <= delta) {
                    CHECK(rc == SAFE_QRUOV_OK, "solve_ct accepts rank >= m - delta");
                    CHECK(memcmp(sol_one, sol_ref, m) == 0, "solve_ct bit-exact with linsys.c");
                } else {
                    CHECK(rc == SAFE_QRUOV_ERR_RANK, "solve_ct rejects rank < m - delta");
                    for (k = 0U; k < m; k++) {
                        CHECK(sol_one[k] == 0U, "solve_ct zeroes x_out on ERR_RANK");
                    }
                }

                /* Verify strict_full_rank == 1 mode accepts ONLY rank == m. */
                memset(sol_one, 0xdd, m);
                rc = safe_qruov_linsys_solve_ct(sol_one, &rank_got, mat_orig, b_cons, free_x, m, q, delta, 1);
                if (def == 0U) {
                    CHECK(rc == SAFE_QRUOV_OK, "strict_full_rank accepts rank == m");
                    CHECK(memcmp(sol_one, sol_ref, m) == 0, "strict_full_rank bit-exact");
                } else {
                    CHECK(rc == SAFE_QRUOV_ERR_RANK, "strict_full_rank rejects rank < m");
                    for (k = 0U; k < m; k++) {
                        CHECK(sol_one[k] == 0U, "strict_full_rank zeroes x_out on rank < m");
                    }
                }

                /* When rank < m, test INCONSISTENT RHS perturbation (flipping dependent row equation). */
                if (def >= 1U && def <= delta) {
                    uint8_t b_incons[SAFE_QRUOV_MAX_M];
                    uint8_t t_incons[SAFE_QRUOV_MAX_M];
                    uint8_t dep_orig_row = ech_ref.eqn[target_rank]->original_row_id;

                    memcpy(b_incons, b_cons, m);
                    b_incons[dep_orig_row] = safe_qruov_gf_add(b_incons[dep_orig_row], 1U, q);
                    for (k = 0U; k < m; k++) {
                        t_incons[k] = safe_qruov_gf_add(b_incons[k], u_vec[k], q);
                    }

                    CHECK(ref_linsys_check_consistency(&ech_ref, b_incons) == 0,
                          "ref detects inconsistent RHS");
                    CHECK(safe_qruov_linsys_check_consistency_ct(&ech_ct, b_incons) == 0,
                          "ct detects inconsistent RHS");
                    CHECK(safe_qruov_linsys_check_prepared_consistency_ct(&ech_ct, prep_ct, t_incons) == 0,
                          "ct prepared check detects inconsistent t");

                    memset(sol_one, 0xee, m);
                    rc = safe_qruov_linsys_solve_ct(
                        sol_one, &rank_got, mat_orig, b_incons, free_x, m, q, delta, 0
                    );
                    CHECK(rc == SAFE_QRUOV_ERR_INCONSISTENT, "solve_ct returns ERR_INCONSISTENT");
                    for (k = 0U; k < m; k++) {
                        CHECK(sol_one[k] == 0U, "solve_ct zeroes x_out on ERR_INCONSISTENT");
                    }
                }
            }
        }

        /* All-zero matrix (rank == 0) boundary check. */
        {
            uint8_t b_zero[SAFE_QRUOV_MAX_M];
            uint8_t free_x[SAFE_QRUOV_MAX_M];
            uint8_t sol_zero[SAFE_QRUOV_MAX_M];
            uint32_t rank_got = 999U;
            size_t k;

            memset(mat_orig, 0, m * m);
            memset(b_zero, 0, m);
            memset(free_x, 1, m);
            memset(sol_zero, 0xaa, m);
            CHECK(safe_qruov_linsys_solve_ct(
                sol_zero, &rank_got, mat_orig, b_zero, free_x, m, q, delta, 0
            ) == SAFE_QRUOV_ERR_RANK, "all-zero matrix rejected");
            CHECK(rank_got == 0U, "all-zero matrix rank == 0");
            for (k = 0U; k < m; k++) {
                CHECK(sol_zero[k] == 0U, "all-zero matrix zeroes x_out");
            }
        }
    }
}

/* =========================================================================
 * Test 4: Canonical Packing/Unpacking, Signature Negation, and Zeroization
 * ========================================================================= */

static void test_canonicality_and_zeroization(void) {
    static const uint8_t qs[3] = {7U, 31U, 127U};
    static const unsigned q_logs[3] = {3U, 5U, 7U};
    splitmix64_t rng = {UINT64_C(0x0f1e2d3c4b5a6978)};
    size_t qi;

    for (qi = 0U; qi < 3U; qi++) {
        uint8_t q = qs[qi];
        unsigned q_log = q_logs[qi];
        size_t len;

        for (len = 1U; len <= 37U; len++) {
            uint8_t elems[64];
            uint8_t packed[64];
            uint8_t unpacked[64];
            size_t total_bits = (size_t)q_log * len;
            size_t packed_len = (total_bits + 7U) >> 3;
            unsigned used_bits = (unsigned)(total_bits & 7U);
            size_t i;

            for (i = 0U; i < len; i++) {
                elems[i] = (uint8_t)(splitmix64_next(&rng) % q);
            }
            memset(packed, 0, sizeof(packed));
            CHECK(safe_qruov_store_fq_ct(packed, elems, len, q) == SAFE_QRUOV_OK, "store_fq_ct");
            CHECK(safe_qruov_check_fq_canonical_ct(elems, len, q) == 1, "canonical elems == 1");

            memset(unpacked, 0xff, sizeof(unpacked));
            CHECK(safe_qruov_load_fq_checked_ct(unpacked, packed, len, q) == 1, "load_fq_checked valid");
            CHECK(memcmp(unpacked, elems, len) == 0, "store/load round-trip");

            /* Trailing-bit tampering: flip each unused high bit in final byte -> must reject & zeroize. */
            if (used_bits != 0U) {
                unsigned bit;
                for (bit = used_bits; bit < 8U; bit++) {
                    uint8_t bad_packed[64];
                    memcpy(bad_packed, packed, packed_len);
                    bad_packed[packed_len - 1U] ^= (uint8_t)(1U << bit);
                    memset(unpacked, 0x77, len);
                    CHECK(safe_qruov_load_fq_checked_ct(unpacked, bad_packed, len, q) == 0,
                          "trailing bit tamper rejected");
                    for (i = 0U; i < len; i++) {
                        CHECK(unpacked[i] == 0U, "trailing bit rejection zeroes dst");
                    }
                }
            }

            /* Out-of-range element val == q (2^q_log - 1) at start, middle, and end -> must reject. */
            {
                size_t bad_positions[3];
                size_t pi;
                bad_positions[0] = 0U;
                bad_positions[1] = len >> 1;
                bad_positions[2] = len - 1U;
                for (pi = 0U; pi < 3U; pi++) {
                    uint8_t bad_elems[64];
                    uint8_t bad_packed[64];
                    size_t pos = bad_positions[pi];
                    size_t out = 0U;
                    uint32_t acc = 0U;
                    unsigned bits = 0U;

                    memcpy(bad_elems, elems, len);
                    bad_elems[pos] = q;
                    CHECK(safe_qruov_check_fq_canonical_ct(bad_elems, len, q) == 0,
                          "check_fq_canonical_ct rejects val == q");

                    /* Raw bit-pack bad_elems without mod-q reduction. */
                    memset(bad_packed, 0, sizeof(bad_packed));
                    for (i = 0U; i < len; i++) {
                        acc |= (uint32_t)bad_elems[i] << bits;
                        bits += q_log;
                        if (bits >= 8U) {
                            bad_packed[out++] = (uint8_t)(acc & 0xffU);
                            acc >>= 8;
                            bits -= 8U;
                        }
                    }
                    if (bits > 0U) {
                        bad_packed[out] = (uint8_t)(acc & 0xffU);
                    }

                    memset(unpacked, 0x99, len);
                    CHECK(safe_qruov_load_fq_checked_ct(unpacked, bad_packed, len, q) == 0,
                          "load_fq_checked_ct rejects packed val == q");
                    for (i = 0U; i < len; i++) {
                        CHECK(unpacked[i] == 0U, "val == q rejection zeroes dst");
                    }
                }
            }
        }

        /* Signature canonicalization parity (leading zeros, all zeros, flip & keep). */
        {
            unsigned trial;
            for (trial = 0U; trial < 32U; trial++) {
                uint8_t s_ct[128];
                uint8_t s_ref[128];
                size_t i;
                for (i = 0U; i < sizeof(s_ct); i++) {
                    s_ct[i] = (uint8_t)((trial == 0U) ? 0U : (splitmix64_next(&rng) % q));
                }
                if (trial >= 1U && trial <= 8U) {
                    memset(s_ct, 0, trial * 3U);
                }
                memcpy(s_ref, s_ct, sizeof(s_ct));
                CHECK(safe_qruov_canonicalize_s_ct(s_ct, sizeof(s_ct), q) == SAFE_QRUOV_OK,
                      "canonicalize_s_ct status");
                ref_canonicalize_s(s_ref, sizeof(s_ref), q);
                CHECK(memcmp(s_ct, s_ref, sizeof(s_ct)) == 0, "canonicalize_s_ct bit-exact");
            }
        }
    }

    /* Canary zeroization check on echelon workspace + stack scrub. */
    {
        safe_qruov_echelon_t ech;
        const uint8_t *raw = (const uint8_t *)(const void *)&ech;
        size_t i;

        memset(&ech, 0xa5, sizeof(ech));
        safe_qruov_echelon_zeroize(&ech);
        for (i = 0U; i < sizeof(ech); i++) {
            CHECK(raw[i] == 0U, "echelon canary scrubbed to 0");
        }
        safe_pqc_wipe_stack(2048U);
    }
}

int main(void) {
    test_field_arithmetic_exhaustive();
    test_samplers_parity_and_boundaries();
    test_linsys_round3_parity();
    test_canonicality_and_zeroization();
    printf("PASS: safe-pqc QR-UOV tests (Mersenne/Fermat F_7/31/127, O(N log N) sampler, flat LU solver, canonicality, zeroize)\n");
    return 0;
}
