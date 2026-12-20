/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Self-contained ISO C99 parity, boundary, canonicality, and zeroization test
 * suite for SNOVA hardening primitives across GF(16) and all 7 Table 6
 * odd primes q in {11, 13, 17, 19, 23, 29, 31}.
 */

#include "safe_snova.h"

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
 * Standalone Upstream snova_ref.c Mirror (GF(16) & Prime GF(q), Gauss, ABQ)
 * ========================================================================= */

typedef struct {
    uint8_t q;
    uint8_t pack_gf;
    uint8_t pack_bytes;
    uint8_t q_a;
    uint8_t q_b;
    uint8_t q_c;
    uint8_t multtab[32 * 32];
    uint8_t addtab[32 * 32];
    uint8_t invtab[32];
} ref_snova_ctx_t;

static void ref_snova_init(ref_snova_ctx_t *ctx, uint8_t q) {
    unsigned i;
    unsigned j;
    memset(ctx, 0, sizeof(*ctx));
    ctx->q = q;

    if (q == 11U) {
        ctx->pack_gf = 16U; ctx->pack_bytes = 7U; ctx->q_a = 0U; ctx->q_b = 3U; ctx->q_c = 6U;
    } else if (q == 13U) {
        ctx->pack_gf = 15U; ctx->pack_bytes = 7U; ctx->q_a = 2U; ctx->q_b = 11U; ctx->q_c = 3U;
    } else if (q == 16U) {
        ctx->pack_gf = 2U;  ctx->pack_bytes = 1U;
    } else if (q == 17U) {
        ctx->pack_gf = 15U; ctx->pack_bytes = 8U; ctx->q_a = 1U; ctx->q_b = 11U; ctx->q_c = 10U;
    } else if (q == 19U) {
        ctx->pack_gf = 15U; ctx->pack_bytes = 8U; ctx->q_a = 1U; ctx->q_b = 3U; ctx->q_c = 15U;
    } else if (q == 23U) {
        ctx->pack_gf = 7U;  ctx->pack_bytes = 4U; ctx->q_a = 1U; ctx->q_b = 11U; ctx->q_c = 22U;
    } else if (q == 29U) {
        ctx->pack_gf = 13U; ctx->pack_bytes = 8U; ctx->q_a = 3U; ctx->q_b = 12U; ctx->q_c = 11U;
    } else if (q == 31U) {
        ctx->pack_gf = 8U;  ctx->pack_bytes = 5U; ctx->q_a = 2U; ctx->q_b = 5U; ctx->q_c = 8U;
    }

    if (q == 16U) {
        static const uint8_t F_star[15] = {1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9};
        for (i = 0U; i < 15U; i++) {
            for (j = 0U; j < 15U; j++) {
                ctx->multtab[F_star[i] * 16U + F_star[j]] = F_star[(i + j) % 15U];
            }
        }
        for (i = 0U; i < 16U; i++) {
            for (j = 0U; j < 16U; j++) {
                ctx->addtab[i * 16U + j] = (uint8_t)(i ^ j);
            }
        }
    } else {
        for (i = 0U; i < q; i++) {
            for (j = 0U; j < q; j++) {
                ctx->multtab[i * q + j] = (uint8_t)((i * j) % q);
                ctx->addtab[i * q + j] = (uint8_t)((i + j) % q);
            }
        }
    }

    for (i = 0U; i < q; i++) {
        uint8_t val = (uint8_t)i;
        for (j = 3U; j < q; j++) {
            val = ctx->multtab[(unsigned)val * q + i];
        }
        ctx->invtab[i] = val;
    }
}

static uint8_t ref_add(const ref_snova_ctx_t *ctx, uint8_t a, uint8_t b) {
    uint8_t q = ctx->q;
    return ctx->addtab[(unsigned)(a % q) * q + (unsigned)(b % q)];
}

static uint8_t ref_sub(const ref_snova_ctx_t *ctx, uint8_t a, uint8_t b) {
    uint8_t q = ctx->q;
    if (q == 16U) {
        return ctx->addtab[(unsigned)(a & 0x0fU) * 16U + (unsigned)(b & 0x0fU)];
    }
    return ctx->addtab[(unsigned)(a % q) * q + (unsigned)((q - (b % q)) % q)];
}

static uint8_t ref_mul(const ref_snova_ctx_t *ctx, uint8_t a, uint8_t b) {
    uint8_t q = ctx->q;
    return ctx->multtab[(unsigned)(a % q) * q + (unsigned)(b % q)];
}

static uint8_t ref_inv(const ref_snova_ctx_t *ctx, uint8_t a) {
    return ctx->invtab[a % ctx->q];
}

static void ref_set_S(const ref_snova_ctx_t *ctx, uint8_t *S, size_t l) {
    size_t i;
    size_t j;
    if (l == 0U || l > 5U) {
        return;
    }
    if (ctx->q == 16U) {
        for (i = 0U; i < l; i++) {
            for (j = 0U; j < l; j++) {
                S[i * l + j] = (uint8_t)(8U - (unsigned)(i + j));
            }
        }
        if (l == 5U) {
            S[24] = 9U;
        }
    } else {
        for (i = 0U; i < l; i++) {
            for (j = 0U; j < l; j++) {
                S[i * l + j] = (uint8_t)(((unsigned)ctx->q_a + (unsigned)(i + j)) & (unsigned)ctx->q_b);
            }
        }
        S[l * l - 1U] = ctx->q_c;
    }
}

static uint8_t ref_mat_det(const ref_snova_ctx_t *ctx, const uint8_t *a, size_t l) {
    uint8_t det = 0U;
    if (l == 1U) {
        return (uint8_t)(a[0] % ctx->q);
    }
    if (l == 2U) {
        return ref_sub(ctx, ref_mul(ctx, a[0], a[3]), ref_mul(ctx, a[1], a[2]));
    }
    if (l == 3U) {
        det = ref_mul(ctx, a[0], ref_sub(ctx, ref_mul(ctx, a[4], a[8]), ref_mul(ctx, a[5], a[7])));
        det = ref_add(ctx, det, ref_mul(ctx, a[1], ref_sub(ctx, ref_mul(ctx, a[5], a[6]), ref_mul(ctx, a[3], a[8]))));
        det = ref_add(ctx, det, ref_mul(ctx, a[2], ref_sub(ctx, ref_mul(ctx, a[3], a[7]), ref_mul(ctx, a[4], a[6]))));
        return det;
    }
    if (l == 4U) {
        static const uint8_t p4[6][4] = {
            {0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2},
            {1, 2, 0, 3}, {1, 3, 2, 0}, {2, 3, 0, 1}
        };
        size_t i;
        for (i = 0U; i < 6U; i++) {
            uint8_t dl = ref_sub(ctx,
                ref_mul(ctx, a[p4[i][0]], a[4U + p4[i][1]]),
                ref_mul(ctx, a[p4[i][1]], a[4U + p4[i][0]]));
            uint8_t dr = ref_sub(ctx,
                ref_mul(ctx, a[8U + p4[i][2]], a[12U + p4[i][3]]),
                ref_mul(ctx, a[8U + p4[i][3]], a[12U + p4[i][2]]));
            det = ref_add(ctx, det, ref_mul(ctx, dl, dr));
        }
        return det;
    }
    {
        static const uint8_t p5[10][5] = {
            {0, 1, 2, 3, 4}, {0, 2, 3, 1, 4}, {0, 3, 1, 2, 4}, {0, 4, 1, 3, 2},
            {1, 2, 0, 3, 4}, {1, 3, 2, 0, 4}, {1, 4, 2, 3, 0},
            {2, 3, 0, 1, 4}, {2, 4, 0, 3, 1}, {3, 4, 2, 0, 1}
        };
        size_t i;
        for (i = 0U; i < 10U; i++) {
            uint8_t x1 = p5[i][0], y1 = p5[i][1], x2 = p5[i][2], y2 = p5[i][3], z2 = p5[i][4];
            uint8_t dl = ref_sub(ctx, ref_mul(ctx, a[x1], a[5U + y1]), ref_mul(ctx, a[y1], a[5U + x1]));
            uint8_t r0 = ref_mul(ctx, ref_sub(ctx, ref_mul(ctx, a[10U + x2], a[15U + y2]), ref_mul(ctx, a[10U + y2], a[15U + x2])), a[20U + z2]);
            uint8_t r1 = ref_mul(ctx, ref_sub(ctx, ref_mul(ctx, a[10U + y2], a[15U + z2]), ref_mul(ctx, a[10U + z2], a[15U + y2])), a[20U + x2]);
            uint8_t r2 = ref_mul(ctx, ref_sub(ctx, ref_mul(ctx, a[10U + z2], a[15U + x2]), ref_mul(ctx, a[10U + x2], a[15U + z2])), a[20U + y2]);
            uint8_t dr = ref_add(ctx, r0, ref_add(ctx, r1, r2));
            det = ref_add(ctx, det, ref_mul(ctx, dl, dr));
        }
        return det;
    }
}

static void ref_be_invertible_by_add_aS(
    const ref_snova_ctx_t *ctx,
    uint8_t *mat,
    const uint8_t *orig,
    size_t l
) {
    uint8_t S[25];
    size_t i;
    uint8_t f1;
    if (l == 0U || l > 5U) {
        return;
    }
    ref_set_S(ctx, S, l);
    for (i = 0U; i < l * l; i++) {
        mat[i] = (uint8_t)(orig[i] % ctx->q);
    }
    if (ref_mat_det(ctx, mat, l) == 0U) {
        for (f1 = 1U; f1 < ctx->q; f1++) {
            if (l > 1U) {
                for (i = 0U; i < l * l; i++) {
                    mat[i] = ref_add(ctx, mat[i], ref_mul(ctx, f1, S[i]));
                }
            } else {
                mat[0] = 1U;
            }
            if (ref_mat_det(ctx, mat, l) != 0U) {
                break;
            }
        }
    }
}

static int ref_gauss_solve(
    const ref_snova_ctx_t *ctx,
    uint8_t *aug,
    size_t dim,
    uint8_t *solution
) {
    size_t stride = dim + 1U;
    size_t i;
    size_t j;
    size_t k;

    for (i = 0U; i < dim * stride; i++) {
        aug[i] %= ctx->q;
    }

    for (i = 0U; i < dim; i++) {
        uint8_t inv;
        if (aug[i * stride + i] == 0U) {
            for (j = i + 1U; j < dim; j++) {
                if (aug[j * stride + i] != 0U) {
                    for (k = i; k < stride; k++) {
                        uint8_t t = aug[i * stride + k];
                        aug[i * stride + k] = aug[j * stride + k];
                        aug[j * stride + k] = t;
                    }
                    break;
                }
            }
        }
        if (aug[i * stride + i] == 0U) {
            return -1;
        }
        inv = ref_inv(ctx, aug[i * stride + i]);
        for (k = i; k < stride; k++) {
            aug[i * stride + k] = ref_mul(ctx, aug[i * stride + k], inv);
        }
        for (j = i + 1U; j < dim; j++) {
            if (aug[j * stride + i] != 0U) {
                uint8_t gji = aug[j * stride + i];
                for (k = i; k < stride; k++) {
                    aug[j * stride + k] = ref_sub(
                        ctx,
                        aug[j * stride + k],
                        ref_mul(ctx, aug[i * stride + k], gji)
                    );
                }
            }
        }
    }

    memset(solution, 0, dim);
    for (i = dim; i > 0U; i--) {
        size_t ri = i - 1U;
        uint8_t sum = 0U;
        for (k = ri + 1U; k < dim; k++) {
            sum = ref_add(ctx, sum, ref_mul(ctx, aug[ri * stride + k], solution[k]));
        }
        solution[ri] = ref_sub(ctx, aug[ri * stride + dim], sum);
    }
    return 0;
}

static size_t ref_bytes_gf(const ref_snova_ctx_t *ctx, size_t num) {
    return ((size_t)ctx->pack_bytes * num + (size_t)ctx->pack_gf - 1U) / (size_t)ctx->pack_gf;
}

static void ref_compress_gf(
    const ref_snova_ctx_t *ctx,
    uint8_t *byte_array,
    const uint8_t *gf_array,
    size_t num
) {
    size_t idx = 0U;
    size_t out_idx = 0U;
    size_t num_bytes = ref_bytes_gf(ctx, num);
    if (num == 0U) {
        return;
    }
    do {
        uint64_t val = 0U;
        uint64_t fact = 1U;
        unsigned i1 = 0U;
        unsigned j1 = 0U;
        while (i1 < ctx->pack_gf && idx < num) {
            val += fact * (uint64_t)(gf_array[idx] % ctx->q);
            idx++;
            i1++;
            fact *= ctx->q;
        }
        while (j1 < ctx->pack_bytes && out_idx < num_bytes) {
            byte_array[out_idx] = (uint8_t)(val & 0xffU);
            out_idx++;
            val >>= 8;
            j1++;
        }
    } while (idx < num);
}

static int ref_expand_gf(
    const ref_snova_ctx_t *ctx,
    uint8_t *gf_array,
    const uint8_t *byte_array,
    size_t num
) {
    size_t num_bytes = ref_bytes_gf(ctx, num);
    size_t idx = 0U;
    size_t out_idx = 0U;
    uint64_t res = 0U;
    if (num == 0U) {
        return 0;
    }
    do {
        uint64_t val = 0U;
        unsigned i1 = 0U;
        unsigned j1 = 0U;
        while (i1 < ctx->pack_bytes && idx < num_bytes) {
            val ^= ((uint64_t)byte_array[idx]) << (8U * i1);
            idx++;
            i1++;
        }
        while (j1 < ctx->pack_gf && out_idx < num) {
            gf_array[out_idx] = (uint8_t)(val % ctx->q);
            val /= ctx->q;
            out_idx++;
            j1++;
        }
        res |= val;
    } while (out_idx < num);

    if (ctx->q == 16U && (num & 1U) != 0U) {
        if ((byte_array[num / 2U] & 0xf0U) != 0U) {
            return -1;
        }
    }
    return (res == 0U) ? 0 : -1;
}

/* =========================================================================
 * Test 1: Exhaustive [0, 65535] Reduction, DivMod, Inverse & TINYMEM Helpers
 * ========================================================================= */

static void test_exhaustive_primes_and_tinymem(void) {
    static const uint8_t all_qs[8] = {11U, 13U, 16U, 17U, 19U, 23U, 29U, 31U};
    static const uint8_t odd_qs[7] = {11U, 13U, 17U, 19U, 23U, 29U, 31U};
    splitmix64_t rng = {UINT64_C(0x9876543210fedcba)};
    uint32_t x;
    size_t qi;

    /* Exhaustive [0, 65535] reduction + 32/64-bit divmod across all 7 odd primes. */
    for (x = 0U; x <= UINT32_C(65535); x++) {
        CHECK(safe_snova_mod_11(x) == (uint8_t)(x % 11U), "mod_11 [0..65535]");
        CHECK(safe_snova_mod_13(x) == (uint8_t)(x % 13U), "mod_13 [0..65535]");
        CHECK(safe_snova_mod_17(x) == (uint8_t)(x % 17U), "mod_17 [0..65535]");
        CHECK(safe_snova_mod_19(x) == (uint8_t)(x % 19U), "mod_19 [0..65535]");
        CHECK(safe_snova_mod_23(x) == (uint8_t)(x % 23U), "mod_23 [0..65535]");
        CHECK(safe_snova_mod_29(x) == (uint8_t)(x % 29U), "mod_29 [0..65535]");
        CHECK(safe_snova_mod_31(x) == (uint8_t)(x % 31U), "mod_31 [0..65535]");

        for (qi = 0U; qi < 7U; qi++) {
            uint8_t q = odd_qs[qi];
            uint32_t q32 = 0U, r32 = 0U;
            uint64_t q64 = 0U, r64 = 0U;
            CHECK(safe_snova_mod_q(x, q) == (uint8_t)(x % q), "mod_q [0..65535]");
            safe_snova_divmod_q32(x, q, &q32, &r32);
            CHECK(q32 == x / q && r32 == x % q, "divmod_q32 [0..65535]");
            safe_snova_divmod_q64((uint64_t)x, q, &q64, &r64);
            CHECK(q64 == (uint64_t)(x / q) && r64 == (uint64_t)(x % q), "divmod_q64 [0..65535]");
        }
    }

    /* Exhaustive [0, 65535] batch mod_u16 parity across all 8 fields. */
    {
        static uint16_t all_u16[65536];
        static uint8_t batch_out[65536];
        for (x = 0U; x <= UINT32_C(65535); x++) {
            all_u16[x] = (uint16_t)x;
        }
        for (qi = 0U; qi < 8U; qi++) {
            uint8_t q = all_qs[qi];
            safe_snova_mod_batch_u16(batch_out, all_u16, 65536U, q);
            for (x = 0U; x <= UINT32_C(65535); x++) {
                uint8_t exp = (uint8_t)((q == 16U) ? (x & 0x0fU) : (x % q));
                CHECK(batch_out[x] == exp, "safe_snova_mod_batch_u16 [0..65535]");
            }
        }
    }

    /* Upper 32-bit and 64-bit boundaries (UINT32_MAX, UINT64_MAX). */
    for (qi = 0U; qi < 7U; qi++) {
        uint8_t q = odd_qs[qi];
        unsigned k;
        for (k = 0U; k < 512U; k++) {
            uint32_t hi32 = UINT32_MAX - k;
            uint64_t hi64 = UINT64_MAX - (uint64_t)k;
            uint64_t rnd64 = splitmix64_next(&rng);
            uint32_t q32, r32;
            uint64_t q64, r64;

            CHECK(safe_snova_mod_q(hi32, q) == (uint8_t)(hi32 % q), "mod_q UINT32_MAX");
            safe_snova_divmod_q32(hi32, q, &q32, &r32);
            CHECK(q32 == hi32 / q && r32 == hi32 % q, "divmod_q32 UINT32_MAX");

            safe_snova_divmod_q64(hi64, q, &q64, &r64);
            CHECK(q64 == hi64 / q && r64 == hi64 % q, "divmod_q64 UINT64_MAX");

            safe_snova_divmod_q64(rnd64, q, &q64, &r64);
            CHECK(q64 == rnd64 / q && r64 == rnd64 % q, "divmod_q64 random u64");
        }
    }

    /* Field add, sub, mul, scalar inv, and batch inv across all 8 fields (including GF(16)). */
    for (qi = 0U; qi < 8U; qi++) {
        uint8_t q = all_qs[qi];
        ref_snova_ctx_t ctx;
        uint8_t in_all[256];
        uint8_t out_all[256];
        unsigned a;
        unsigned b;

        ref_snova_init(&ctx, q);
        for (a = 0U; a < 256U; a++) {
            uint8_t exp_inv = ref_inv(&ctx, (uint8_t)a);
            uint8_t got_inv = safe_snova_gf_inv((uint8_t)a, q);
            in_all[a] = (uint8_t)a;
            CHECK(got_inv == exp_inv, "safe_snova_gf_inv parity");
            if ((a % q) == 0U) {
                CHECK(got_inv == 0U, "safe_snova_gf_inv(0) == 0");
            } else {
                CHECK(safe_snova_gf_mul((uint8_t)(a % q), got_inv, q) == 1U, "a * inv(a) == 1");
            }
        }

        safe_snova_gf_inv_batch(out_all, in_all, 256U, q);
        for (a = 0U; a < 256U; a++) {
            CHECK(out_all[a] == ref_inv(&ctx, (uint8_t)a), "safe_snova_gf_inv_batch [0..255]");
        }
        /* Unaligned batch length check (len = 19). */
        memset(out_all, 0x7f, sizeof(out_all));
        safe_snova_gf_inv_batch(out_all, in_all, 19U, q);
        for (a = 0U; a < 19U; a++) {
            CHECK(out_all[a] == ref_inv(&ctx, (uint8_t)a), "safe_snova_gf_inv_batch len=19");
        }

        for (a = 0U; a < q; a++) {
            for (b = 0U; b < q; b++) {
                CHECK(safe_snova_gf_add((uint8_t)a, (uint8_t)b, q) ==
                      ref_add(&ctx, (uint8_t)a, (uint8_t)b), "gf_add parity");
                CHECK(safe_snova_gf_sub((uint8_t)a, (uint8_t)b, q) ==
                      ref_sub(&ctx, (uint8_t)a, (uint8_t)b), "gf_sub parity");
                CHECK(safe_snova_gf_mul((uint8_t)a, (uint8_t)b, q) ==
                      ref_mul(&ctx, (uint8_t)a, (uint8_t)b), "gf_mul parity");
            }
        }
    }

    /* TINYMEM -Os zero-DIV index helpers parity against upstream C formulas. */
    {
        uint32_t i;
        uint32_t m1;
        for (i = 0U; i <= 140U; i++) {
            int si = (int)i;
            int ref_tri = si * 33 - (((si - 1) * (si - 1)) / 4);
            CHECK(safe_snova_tri_offset(i, 33U) == (uint32_t)ref_tri, "tri_offset parity");
        }
        for (m1 = 5U; m1 <= 33U; m1 += 4U) {
            uint32_t mi;
            uint32_t alpha;
            for (mi = 0U; mi < m1; mi++) {
                for (alpha = 0U; alpha < 24U; alpha++) {
                    uint32_t ip = (alpha + mi) % m1;
                    CHECK(safe_snova_i_prime(mi, alpha, m1) == ip, "i_prime parity");
                    CHECK(safe_snova_mi_from_prime(ip, alpha, m1) == mi, "mi_from_prime parity");
                }
            }
        }
        for (i = 0U; i < 2048U; i++) {
            uint32_t blk, pos;
            safe_snova_pkx_divmod(i, 168U, &blk, &pos);
            CHECK(blk == i / 336U && pos == i % 336U, "pkx_divmod 336 parity");
        }
    }
}

/* =========================================================================
 * Test 2: Gauss Parity (GF(16) & Table 6 Odd Primes, Full-Rank & Singular)
 * ========================================================================= */

static void test_gauss_parity(void) {
    static const uint8_t test_qs[6] = {16U, 11U, 13U, 19U, 23U, 31U};
    static const size_t test_dims[5] = {8U, 20U, 28U, 36U, 48U};
    static uint8_t aug_orig[SAFE_SNOVA_MAX_DIM * (SAFE_SNOVA_MAX_DIM + 1U)];
    static uint8_t aug_ref[SAFE_SNOVA_MAX_DIM * (SAFE_SNOVA_MAX_DIM + 1U)];
    static uint8_t aug_ct[SAFE_SNOVA_MAX_DIM * (SAFE_SNOVA_MAX_DIM + 1U)];
    splitmix64_t rng = {UINT64_C(0x13579bdf2468ace0)};
    size_t qi;
    size_t di;

    for (qi = 0U; qi < 6U; qi++) {
        uint8_t q = test_qs[qi];
        ref_snova_ctx_t ctx;
        ref_snova_init(&ctx, q);

        for (di = 0U; di < 5U; di++) {
            size_t dim = test_dims[di];
            size_t stride = dim + 1U;
            unsigned trial;

            for (trial = 0U; trial < 5U; trial++) {
                uint8_t sol_ref[SAFE_SNOVA_MAX_DIM];
                uint8_t sol_ct[SAFE_SNOVA_MAX_DIM];
                size_t r;
                size_t c;
                int rc_ref;
                int rc_ct;

                fill_random_bytes(&rng, aug_orig, dim * stride);
                for (r = 0U; r < dim * stride; r++) {
                    aug_orig[r] %= q;
                }

                if (trial == 0U) {
                    /* Force leading zero pivots aug[0][0] == 0, aug[1][0] == 0 to test swap latch. */
                    aug_orig[0U * stride + 0U] = 0U;
                    aug_orig[1U * stride + 0U] = 0U;
                    aug_orig[2U * stride + 0U] = (uint8_t)(1U + (trial % (q - 1U)));
                } else if (trial == 3U) {
                    /* Force singular matrix: make row dim-1 equal to row 0 + row 1. */
                    for (c = 0U; c < dim; c++) {
                        aug_orig[(dim - 1U) * stride + c] = ref_add(
                            &ctx,
                            aug_orig[0U * stride + c],
                            aug_orig[1U * stride + c]
                        );
                    }
                } else if (trial == 4U) {
                    /* Force rank-deficient middle zero column. */
                    size_t bad_col = dim >> 1;
                    for (r = 0U; r < dim; r++) {
                        aug_orig[r * stride + bad_col] = 0U;
                    }
                }

                memcpy(aug_ref, aug_orig, dim * stride);
                memcpy(aug_ct, aug_orig, dim * stride);
                memset(sol_ref, 0xaa, dim);
                memset(sol_ct, 0xbb, dim);

                rc_ref = ref_gauss_solve(&ctx, aug_ref, dim, sol_ref);
                rc_ct = safe_snova_gauss_prime_ct(aug_ct, dim, q, sol_ct);

                if (rc_ref == 0) {
                    CHECK(rc_ct == SAFE_SNOVA_OK, "gauss_prime_ct full-rank status");
                    CHECK(memcmp(sol_ct, sol_ref, dim) == 0, "gauss_prime_ct solution bit-exact");
                    CHECK(memcmp(aug_ct, aug_ref, dim * stride) == 0, "gauss_prime_ct eliminated matrix bit-exact");

                    /* Verify algebraic A * sol_ct == rhs over GF(q). */
                    for (r = 0U; r < dim; r++) {
                        uint8_t acc = 0U;
                        for (c = 0U; c < dim; c++) {
                            acc = safe_snova_gf_add(
                                acc,
                                safe_snova_gf_mul(aug_orig[r * stride + c], sol_ct[c], q),
                                q
                            );
                        }
                        CHECK(acc == aug_orig[r * stride + dim], "A * sol_ct == rhs");
                    }
                } else {
                    CHECK(rc_ct == SAFE_SNOVA_ERR_SINGULAR, "gauss_prime_ct singular status");
                    for (r = 0U; r < dim; r++) {
                        CHECK(sol_ct[r] == 0U, "gauss_prime_ct zeroes sol_out when singular");
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * Test 3: Algorithm 6 (be_invertible_by_add_aS) & Determinant Parity
 * ========================================================================= */

static void test_make_invertible_and_det(void) {
    static const uint8_t all_qs[8] = {16U, 11U, 13U, 17U, 19U, 23U, 29U, 31U};
    splitmix64_t rng = {UINT64_C(0xa1b2c3d4e5f60718)};
    size_t qi;
    size_t l;

    for (qi = 0U; qi < 8U; qi++) {
        uint8_t q = all_qs[qi];
        ref_snova_ctx_t ctx;
        ref_snova_init(&ctx, q);

        for (l = 1U; l <= 5U; l++) {
            uint8_t S_ref[25];
            uint8_t S_ct[25];
            unsigned trial;

            ref_set_S(&ctx, S_ref, l);
            CHECK(safe_snova_set_S(S_ct, l, q) == SAFE_SNOVA_OK, "set_S status");
            CHECK(memcmp(S_ref, S_ct, l * l) == 0, "set_S bit-exact");

            for (trial = 0U; trial < 24U; trial++) {
                uint8_t orig[25];
                uint8_t out_ref[25];
                uint8_t out_ct[25];
                size_t k;

                memset(orig, 0, sizeof(orig));
                memset(out_ref, 0, sizeof(out_ref));
                memset(out_ct, 0, sizeof(out_ct));

                if (trial == 0U) {
                    /* All-zero singular matrix. */
                    memset(orig, 0, l * l);
                } else if (trial == 1U && l >= 2U) {
                    /* Singular matrix: duplicate row 0 into row 1. */
                    fill_random_bytes(&rng, orig, l * l);
                    for (k = 0U; k < l * l; k++) {
                        orig[k] %= q;
                    }
                    memcpy(&orig[l], &orig[0], l);
                } else if (trial == 2U && l >= 2U) {
                    /* Crafted singular matrix equal to -(1*S) so f1=1 lands on 0 and f1>=2 must fire! */
                    for (k = 0U; k < l * l; k++) {
                        orig[k] = ref_sub(&ctx, 0U, S_ref[k]);
                    }
                    /* Zero row 0 of (orig + 1*S) is guaranteed since orig + S == 0; check orig itself:
                     * if det(-S) != 0, instead set orig to 0 except make orig + 1*S singular! */
                    if (ref_mat_det(&ctx, orig, l) != 0U) {
                        memset(orig, 0, l * l);
                    }
                } else {
                    fill_random_bytes(&rng, orig, l * l);
                    for (k = 0U; k < l * l; k++) {
                        orig[k] %= q;
                    }
                }

                CHECK(safe_snova_mat_det_ct(orig, l, q) == ref_mat_det(&ctx, orig, l),
                      "mat_det_ct bit-exact");

                ref_be_invertible_by_add_aS(&ctx, out_ref, orig, l);
                CHECK(safe_snova_make_invertible_ct(out_ct, orig, NULL, l, q) == SAFE_SNOVA_OK,
                      "make_invertible_ct status");
                CHECK(memcmp(out_ct, out_ref, l * l) == 0,
                      "make_invertible_ct bit-exact with snova_ref.c");
                CHECK(safe_snova_mat_det_ct(out_ct, l, q) != 0U,
                      "make_invertible_ct output det != 0");

                if (ref_mat_det(&ctx, orig, l) != 0U) {
                    CHECK(memcmp(out_ct, orig, l * l) == 0,
                          "already-invertible matrix left unchanged");
                }
            }
        }
    }
}

/* =========================================================================
 * Test 4: Base-q Codecs, Odd-Prime Sampler, GF(16) 0xF0 Gate, and Scrubbing
 * ========================================================================= */

static void test_codecs_sampler_and_zeroization(void) {
    static const uint8_t all_qs[8] = {11U, 13U, 16U, 17U, 19U, 23U, 29U, 31U};
    static const size_t test_nums[9] = {0U, 1U, 2U, 7U, 8U, 13U, 15U, 16U, 47U};
    splitmix64_t rng = {UINT64_C(0x2468ace13579bdf0)};
    size_t qi;
    size_t ni;

    /* Base-q compress_gf / expand_gf round-trips & non-canonical rejection. */
    for (qi = 0U; qi < 8U; qi++) {
        uint8_t q = all_qs[qi];
        ref_snova_ctx_t ctx;
        ref_snova_init(&ctx, q);

        for (ni = 0U; ni < 9U; ni++) {
            size_t num = test_nums[ni];
            uint8_t gf_in[64];
            uint8_t bytes_ref[64];
            uint8_t bytes_ct[64];
            uint8_t gf_out[64];
            size_t nbytes = safe_snova_bytes_gf(num, q);
            size_t i;

            if (num > 0U) {
                CHECK(nbytes == ref_bytes_gf(&ctx, num), "bytes_gf parity");
            }
            memset(gf_in, 0, sizeof(gf_in));
            for (i = 0U; i < num; i++) {
                gf_in[i] = (uint8_t)(splitmix64_next(&rng) % q);
            }
            memset(bytes_ref, 0, sizeof(bytes_ref));
            memset(bytes_ct, 0, sizeof(bytes_ct));

            ref_compress_gf(&ctx, bytes_ref, gf_in, num);
            CHECK(safe_snova_compress_gf_ct(bytes_ct, gf_in, num, q) == SAFE_SNOVA_OK,
                  "compress_gf_ct status");
            if (nbytes > 0U) {
                CHECK(memcmp(bytes_ct, bytes_ref, nbytes) == 0, "compress_gf_ct bit-exact");
            }

            memset(gf_out, 0xee, sizeof(gf_out));
            CHECK(safe_snova_expand_gf_ct(gf_out, bytes_ct, num, q) == SAFE_SNOVA_OK,
                  "expand_gf_ct valid");
            if (num > 0U) {
                CHECK(memcmp(gf_out, gf_in, num) == 0, "compress/expand round-trip");
            }

            /* Out-of-range all-0xFF packed block must be rejected for odd primes (q^PACK_GF < 2^(8*PACK_BYTES)). */
            if (q != 16U && num > 0U && nbytes > 0U) {
                uint8_t bad_bytes[64];
                memset(bad_bytes, 0xff, sizeof(bad_bytes));
                memset(gf_out, 0x55, num);
                CHECK(ref_expand_gf(&ctx, gf_in, bad_bytes, num) != 0,
                      "ref rejects 0xFF non-canonical base-q");
                CHECK(safe_snova_expand_gf_ct(gf_out, bad_bytes, num, q) == SAFE_SNOVA_ERR_CANONICAL,
                      "expand_gf_ct rejects 0xFF non-canonical base-q");
                for (i = 0U; i < num; i++) {
                    CHECK(gf_out[i] == 0U, "expand_gf_ct zeroes output on non-canonical rejection");
                }
            }
        }

        /* Odd-prime stream-compaction rejection sampler parity against snova_ref.c expand_T12. */
        if (q != 16U) {
            uint8_t raw[256];
            uint8_t exp_out[128];
            uint8_t got_out[128];
            uint8_t rej_lim = (uint8_t)((256U / q) * q);
            size_t exp_cnt = 0U;
            size_t got_cnt;
            size_t i;

            fill_random_bytes(&rng, raw, sizeof(raw));
            /* Force explicit boundary bytes around rej_lim - 1, rej_lim, 255. */
            raw[0] = (uint8_t)(rej_lim - 1U);
            raw[1] = rej_lim;
            raw[2] = 255U;
            raw[3] = 0U;

            memset(exp_out, 0, sizeof(exp_out));
            for (i = 0U; i < sizeof(raw) && exp_cnt < sizeof(exp_out); i++) {
                if (raw[i] < rej_lim) {
                    exp_out[exp_cnt++] = (uint8_t)(raw[i] % q);
                }
            }

            memset(got_out, 0xaa, sizeof(got_out));
            got_cnt = safe_snova_sample_fq_ct(got_out, sizeof(got_out), raw, sizeof(raw), q);
            CHECK(got_cnt == exp_cnt, "sample_fq_ct accepted count parity");
            CHECK(memcmp(got_out, exp_out, sizeof(got_out)) == 0, "sample_fq_ct elements bit-exact");
        }
    }

    /* Unified odd-count GF(16) 0xF0 high-nibble canonicality check. */
    {
        static const size_t odd_lens[4] = {1U, 3U, 15U, 33U};
        static const size_t even_lens[3] = {2U, 16U, 32U};
        size_t li;

        for (li = 0U; li < 4U; li++) {
            size_t num = odd_lens[li];
            uint8_t gf_in[40];
            uint8_t packed[24];
            uint8_t unpacked[40];
            unsigned hi_nib;
            size_t i;

            memset(gf_in, 0, sizeof(gf_in));
            memset(packed, 0, sizeof(packed));
            for (i = 0U; i < num; i++) {
                gf_in[i] = (uint8_t)(i & 0x0fU);
            }
            CHECK(safe_snova_pack_gf16_ct(packed, gf_in, num) == SAFE_SNOVA_OK, "pack_gf16 odd");
            CHECK((packed[num >> 1] & 0xf0U) == 0U, "pack_gf16 odd high nibble == 0");
            CHECK(safe_snova_unpack_gf16_canonical(unpacked, packed, num) == SAFE_SNOVA_OK,
                  "unpack_gf16_canonical odd valid");
            CHECK(memcmp(unpacked, gf_in, num) == 0, "unpack_gf16_canonical odd round-trip");

            /* Every non-zero upper nibble 0x10..0xF0 MUST be rejected and zero gf_out! */
            for (hi_nib = 1U; hi_nib <= 15U; hi_nib++) {
                uint8_t tampered[24];
                memcpy(tampered, packed, (num + 1U) >> 1);
                tampered[num >> 1] = (uint8_t)((tampered[num >> 1] & 0x0fU) | (hi_nib << 4));
                memset(unpacked, 0x99, num);
                CHECK(safe_snova_unpack_gf16_canonical(unpacked, tampered, num) ==
                      SAFE_SNOVA_ERR_CANONICAL, "odd GF(16) non-zero 0xF0 rejected");
                for (i = 0U; i < num; i++) {
                    CHECK(unpacked[i] == 0U, "odd GF(16) 0xF0 rejection zeroes gf_out");
                }
            }
        }

        for (li = 0U; li < 3U; li++) {
            size_t num = even_lens[li];
            uint8_t packed[20];
            uint8_t unpacked[40];
            memset(packed, 0xf5, num >> 1);
            CHECK(safe_snova_unpack_gf16_canonical(unpacked, packed, num) == SAFE_SNOVA_OK,
                  "even GF(16) high nibble 0xF0 is valid payload");
            CHECK(unpacked[num - 2U] == 0x05U && unpacked[num - 1U] == 0x0fU,
                  "even GF(16) nibble order lo/hi");
        }
    }

    /* Frame scrub & secret buffer canary zeroization check. */
    {
        uint8_t secret_frame[256];
        size_t i;
        for (i = 0U; i < sizeof(secret_frame); i++) {
            secret_frame[i] = (uint8_t)(0xa5U ^ (uint8_t)i);
        }
        safe_snova_scrub_frame(secret_frame, sizeof(secret_frame), 2048U);
        for (i = 0U; i < sizeof(secret_frame); i++) {
            CHECK(secret_frame[i] == 0U, "safe_snova_scrub_frame canary == 0");
        }
    }
}

int main(void) {
    test_exhaustive_primes_and_tinymem();
    test_gauss_parity();
    test_make_invertible_and_det();
    test_codecs_sampler_and_zeroization();
    printf("PASS: safe-pqc SNOVA tests (SplitRank primes 11..31, CT Gauss, Alg 6 M+aS, 0xF0 canonicality, zeroize)\n");
    return 0;
}
