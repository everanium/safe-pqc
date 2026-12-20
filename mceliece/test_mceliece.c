/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Differential PQClean KAT parity, 4-condition boundary stream verification,
 * 192-bit zero-rejection Floyd invariance, zero-IDIV Benes controlbits parity,
 * and workspace zeroization canary test suite across all 5 Classic McEliece
 * parameter sets: (3488,64), (4608,96), (6688,128), (6960,119), (8192,128).
 */

#include "safe_mceliece.h"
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

static size_t popcount_bytes(const uint8_t *buf, size_t len) {
    size_t total = 0U;
    size_t i;
    for (i = 0U; i < len; i++) {
        uint8_t b = buf[i];
        while (b != 0U) {
            total += (size_t)(b & 1U);
            b = (uint8_t)(b >> 1U);
        }
    }
    return total;
}

static void assert_all_zero(const void *ptr, size_t len, const char *label) {
    const uint8_t *p = (const uint8_t *)ptr;
    size_t i;
    for (i = 0U; i < len; i++) {
        if (p[i] != 0U) {
            fprintf(stderr, "FAIL: non-zero residue at byte %lu in %s (0x%02X)\n",
                    (unsigned long)i, label, (unsigned)p[i]);
            exit(1);
        }
    }
}

static void store_le16(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

static uint16_t load_le16(const uint8_t *src) {
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8U));
}

/* =========================================================================
 * Deterministic Stream RNG Harness
 * ========================================================================= */

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    size_t calls;
} mem_rng_t;

static int mem_rng_read(uint8_t *dst, size_t req, void *ctx) {
    mem_rng_t *r = (mem_rng_t *)ctx;
    if (r->pos + req > r->len) {
        return -1;
    }
    memcpy(dst, &r->buf[r->pos], req);
    r->pos += req;
    r->calls++;
    return 0;
}

/* =========================================================================
 * Reference PQClean gen_e (clean/encrypt.c:46-108)
 * ========================================================================= */

static uint8_t ref_same_mask(uint16_t x, uint16_t y) {
    uint32_t mask = (uint32_t)(x ^ y);
    mask -= 1U;
    mask >>= 31U;
    mask = 0U - mask;
    return (uint8_t)(mask & 0xFFU);
}

static int pqclean_ref_gen_e(
    uint8_t *e,
    uint32_t sys_n,
    uint32_t sys_t,
    uint16_t gfmask,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    size_t *retries_out
) {
    uint8_t bytes[SAFE_MCELIECE_MAX_BATCH * 2U];
    uint16_t nums[SAFE_MCELIECE_MAX_BATCH];
    uint16_t ind[SAFE_MCELIECE_MAX_T];
    uint8_t val[SAFE_MCELIECE_MAX_T];
    size_t retries = 0U;
    uint32_t i, j;

    for (;;) {
        uint32_t count = 0U;
        int eq = 0;

        if (rng_fn(bytes, (size_t)sys_t * 4U, rng_ctx) != 0) {
            return -1;
        }
        for (i = 0U; i < sys_t * 2U; i++) {
            nums[i] = (uint16_t)(load_le16(&bytes[i * 2U]) & gfmask);
        }
        for (i = 0U; i < sys_t * 2U && count < sys_t; i++) {
            if (nums[i] < (uint16_t)sys_n) {
                ind[count++] = nums[i];
            }
        }
        if (count < sys_t) {
            retries++;
            continue;
        }
        for (i = 1U; i < sys_t; i++) {
            for (j = 0U; j < i; j++) {
                if (ind[i] == ind[j]) {
                    eq = 1;
                }
            }
        }
        if (eq == 0) {
            break;
        }
        retries++;
    }

    for (j = 0U; j < sys_t; j++) {
        val[j] = (uint8_t)(1U << (ind[j] & 7U));
    }
    for (i = 0U; i < sys_n / 8U; i++) {
        e[i] = 0U;
        for (j = 0U; j < sys_t; j++) {
            uint8_t mask = ref_same_mask((uint16_t)i, (uint16_t)(ind[j] >> 3U));
            e[i] |= (uint8_t)(val[j] & mask);
        }
    }
    if (retries_out != NULL) {
        *retries_out = retries;
    }
    return 0;
}

/* =========================================================================
 * Reference PQClean controlbits (clean/controlbits.c:22-247, n >= 16)
 * ========================================================================= */

static int32_t ref_int32_min(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

static void ref_int32_sort(int32_t *x, long long n) {
    long long top = 1, p, q, r, i;
    if (n < 2) {
        return;
    }
    while (top < n - top) {
        top += top;
    }
    for (p = top; p > 0; p >>= 1) {
        for (i = 0; i < n - p; ++i) {
            if (!(i & p)) {
                if (x[i] > x[i + p]) {
                    int32_t t = x[i];
                    x[i] = x[i + p];
                    x[i + p] = t;
                }
            }
        }
        i = 0;
        for (q = top; q > p; q >>= 1) {
            for (; i < n - q; ++i) {
                if (!(i & p)) {
                    int32_t a = x[i + p];
                    for (r = q; r > p; r >>= 1) {
                        if (a > x[i + r]) {
                            int32_t t = a;
                            a = x[i + r];
                            x[i + r] = t;
                        }
                    }
                    x[i + p] = a;
                }
            }
        }
    }
}

static void ref_cbrecursion(
    uint8_t *out,
    long long pos,
    long long step,
    const int16_t *pi,
    long long w,
    long long n,
    int32_t *temp,
    int16_t *q_base
) {
    int32_t *A = temp;
    int32_t *B = temp + n;
    int16_t *q = q_base + n;
    long long x, y, i, j, k;

    if (w == 1) {
        out[pos >> 3] ^= (uint8_t)((pi[0] & 1) << (pos & 7));
        return;
    }

    for (x = 0; x < n; ++x) {
        A[x] = (int32_t)((((uint32_t)(uint16_t)pi[x] ^ 1U) << 16U) |
                         (uint32_t)(uint16_t)pi[x ^ 1]);
    }
    ref_int32_sort(A, n);

    for (x = 0; x < n; ++x) {
        int32_t Ax = A[x];
        int32_t px = Ax & 0xffff;
        int32_t cx = ref_int32_min(px, (int32_t)x);
        B[x] = (int32_t)(((uint32_t)px << 16U) | (uint32_t)cx);
    }
    for (x = 0; x < n; ++x) {
        A[x] = (int32_t)((((uint32_t)A[x]) << 16U) | (uint32_t)x);
    }
    ref_int32_sort(A, n);

    for (x = 0; x < n; ++x) {
        A[x] = (int32_t)((((uint32_t)A[x]) << 16U) + (((uint32_t)B[x]) >> 16U));
    }
    ref_int32_sort(A, n);

    if (w <= 10) {
        for (x = 0; x < n; ++x) {
            B[x] = (int32_t)((((uint32_t)A[x] & 0xffffU) << 10U) |
                             ((uint32_t)B[x] & 0x3ffU));
        }
        for (i = 1; i < w - 1; ++i) {
            for (x = 0; x < n; ++x) {
                A[x] = (int32_t)((((uint32_t)B[x] & ~0x3ffU) << 6U) | (uint32_t)x);
            }
            ref_int32_sort(A, n);
            for (x = 0; x < n; ++x) {
                A[x] = (int32_t)(((uint32_t)A[x] << 20U) | (uint32_t)B[x]);
            }
            ref_int32_sort(A, n);
            for (x = 0; x < n; ++x) {
                int32_t ppcpx = (int32_t)((uint32_t)A[x] & 0xfffffU);
                int32_t ppcx = (int32_t)(((uint32_t)A[x] & 0xffc00U) |
                                         ((uint32_t)B[x] & 0x3ffU));
                B[x] = ref_int32_min(ppcx, ppcpx);
            }
        }
        for (x = 0; x < n; ++x) {
            B[x] &= 0x3ff;
        }
    } else {
        for (x = 0; x < n; ++x) {
            B[x] = (int32_t)((((uint32_t)A[x]) << 16U) | ((uint32_t)B[x] & 0xffffU));
        }
        for (i = 1; i < w - 1; ++i) {
            for (x = 0; x < n; ++x) {
                A[x] = (int32_t)(((uint32_t)B[x] & ~0xffffU) | (uint32_t)x);
            }
            ref_int32_sort(A, n);
            for (x = 0; x < n; ++x) {
                A[x] = (int32_t)((((uint32_t)A[x]) << 16U) | ((uint32_t)B[x] & 0xffffU));
            }
            if (i < w - 2) {
                for (x = 0; x < n; ++x) {
                    B[x] = (int32_t)(((uint32_t)A[x] & ~0xffffU) |
                                     (((uint32_t)B[x]) >> 16U));
                }
                ref_int32_sort(B, n);
                for (x = 0; x < n; ++x) {
                    B[x] = (int32_t)((((uint32_t)B[x]) << 16U) |
                                     ((uint32_t)A[x] & 0xffffU));
                }
            }
            ref_int32_sort(A, n);
            for (x = 0; x < n; ++x) {
                int32_t cpx = (int32_t)(((uint32_t)B[x] & ~0xffffU) |
                                        ((uint32_t)A[x] & 0xffffU));
                B[x] = ref_int32_min(B[x], cpx);
            }
        }
        for (x = 0; x < n; ++x) {
            B[x] &= 0xffff;
        }
    }

    for (x = 0; x < n; ++x) {
        A[x] = (int32_t)((((uint32_t)(uint16_t)pi[x]) << 16U) + (uint32_t)x);
    }
    ref_int32_sort(A, n);

    for (j = 0; j < n / 2; ++j) {
        x = 2 * j;
        {
            int32_t fj = B[x] & 1;
            uint32_t Fx = (uint32_t)(x + fj);
            uint32_t Fx1 = Fx ^ 1U;
            out[pos >> 3] ^= (uint8_t)(fj << (pos & 7));
            pos += step;
            B[x] = (int32_t)(((uint32_t)A[x] << 16U) | Fx);
            B[x + 1] = (int32_t)(((uint32_t)A[x + 1] << 16U) | Fx1);
        }
    }
    ref_int32_sort(B, n);
    pos += (2 * w - 3) * step * (n / 2);

    for (k = 0; k < n / 2; ++k) {
        y = 2 * k;
        {
            int32_t lk = B[y] & 1;
            uint32_t Ly = (uint32_t)(y + lk);
            uint32_t Ly1 = Ly ^ 1U;
            out[pos >> 3] ^= (uint8_t)(lk << (pos & 7));
            pos += step;
            A[y] = (int32_t)((Ly << 16U) | ((uint32_t)B[y] & 0xffffU));
            A[y + 1] = (int32_t)((Ly1 << 16U) | ((uint32_t)B[y + 1] & 0xffffU));
        }
    }
    ref_int32_sort(A, n);
    pos -= (2 * w - 2) * step * (n / 2);

    for (j = 0; j < n / 2; ++j) {
        q[j] = (int16_t)(((uint32_t)A[2 * j] & 0xffffU) >> 1U);
        q[j + n / 2] = (int16_t)(((uint32_t)A[2 * j + 1] & 0xffffU) >> 1U);
    }

    ref_cbrecursion(out, pos, step * 2, q, w - 1, n / 2, temp, q_base);
    ref_cbrecursion(out, pos + step, step * 2, q + n / 2, w - 1, n / 2, temp, q_base);
}

/* =========================================================================
 * 1. Differential & Boundary Verification Across All 5 Parameter Sets
 * ========================================================================= */

typedef struct {
    uint32_t sys_n;
    uint32_t sys_t;
    uint16_t gfmask;
} mce_param_t;

static const mce_param_t g_mce_params[5] = {
    { SAFE_MCELIECE_348864_N,  SAFE_MCELIECE_348864_T,  0x0FFFU },
    { SAFE_MCELIECE_460896_N,  SAFE_MCELIECE_460896_T,  0x1FFFU },
    { SAFE_MCELIECE_6688128_N, SAFE_MCELIECE_6688128_T, 0x1FFFU },
    { SAFE_MCELIECE_6960119_N, SAFE_MCELIECE_6960119_T, 0x1FFFU },
    { SAFE_MCELIECE_8192128_N, SAFE_MCELIECE_8192128_T, 0x1FFFU }
};

static void test_gen_e_kat_differential_and_boundaries(void) {
    uint8_t *stream_buf;
    const size_t stream_cap = 32768U;
    uint8_t e_ref[SAFE_MCELIECE_MAX_EBYTES];
    uint8_t e_got[SAFE_MCELIECE_MAX_EBYTES];
    safe_mceliece_gen_e_ws_t ws;
    size_t p, trial;

    stream_buf = (uint8_t *)malloc(stream_cap);
    CHECK(stream_buf != NULL, "malloc stream_buf");

    for (p = 0U; p < 5U; p++) {
        uint32_t sys_n = g_mce_params[p].sys_n;
        uint32_t sys_t = g_mce_params[p].sys_t;
        uint16_t gfmask = g_mce_params[p].gfmask;
        size_t e_bytes = (size_t)(sys_n / 8U);
        size_t batch_bytes = (size_t)sys_t * 4U;
        size_t seen_multi_retry = 0U;
        uint32_t i;

        /*
         * A. 128 SHAKE256 random DRBG streams per parameter set (640 total):
         *    asserts 100% bit-for-bit e[] parity, identical retry count,
         *    identical DRBG byte offset, and full workspace canary zeroization!
         */
        for (trial = 0U; trial < 128U; trial++) {
            uint8_t seed[8];
            mem_rng_t rng_ref, rng_got;
            size_t ret_ref = 0U, ret_got = 0U;

            seed[0] = (uint8_t)p;
            seed[1] = (uint8_t)(trial & 0xFFU);
            seed[2] = (uint8_t)((trial >> 8U) & 0xFFU);
            seed[3] = 0x4DU;
            seed[4] = 0x43U;
            seed[5] = 0x45U;
            seed[6] = 0xAAU;
            seed[7] = 0x55U;
            safe_mceliece_shake256(stream_buf, stream_cap, seed, sizeof(seed));

            rng_ref.buf = stream_buf;
            rng_ref.len = stream_cap;
            rng_ref.pos = 0U;
            rng_ref.calls = 0U;

            rng_got = rng_ref;

            memset(e_ref, 0xCC, sizeof(e_ref));
            memset(e_got, 0x33, sizeof(e_got));
            memset(&ws, 0xA5, sizeof(ws));

            CHECK(pqclean_ref_gen_e(
                      e_ref, sys_n, sys_t, gfmask, mem_rng_read, &rng_ref, &ret_ref) == 0,
                  "pqclean_ref_gen_e rc == 0");
            CHECK(safe_mceliece_gen_e_kat_ct_ws(
                      e_got, sys_n, sys_t, mem_rng_read, &rng_got, &ret_got, &ws) == 0,
                  "safe_mceliece_gen_e_kat_ct_ws rc == 0");

            CHECK(ret_got == ret_ref, "retry count identical to PQClean");
            CHECK(rng_got.pos == rng_ref.pos && rng_got.calls == rng_ref.calls,
                  "DRBG byte consumption identical to PQClean");
            CHECK(memcmp(e_got, e_ref, e_bytes) == 0,
                  "error vector e bit-for-bit identical to PQClean");
            CHECK(popcount_bytes(e_got, e_bytes) == (size_t)sys_t,
                  "error vector Hamming weight == SYS_T");
            /* Sentinel byte beyond e_bytes untouched. */
            if (e_bytes < sizeof(e_got)) {
                CHECK(e_got[e_bytes] == 0x33U, "no write past SYS_N/8");
            }

            /* Canary zeroization verification on all workspace fields. */
            assert_all_zero(ws.comp_keys, (size_t)sys_t * 2U * sizeof(uint32_t), "ws.comp_keys");
            assert_all_zero(ws.ind, (size_t)sys_t * sizeof(uint32_t), "ws.ind");
            assert_all_zero(ws.pos_qw, (size_t)sys_t * sizeof(uint32_t), "ws.pos_qw");
            assert_all_zero(ws.pos_bit, (size_t)sys_t * sizeof(uint64_t), "ws.pos_bit");
            assert_all_zero(ws.raw_buf, batch_bytes, "ws.raw_buf");

            if (ret_got >= 2U) {
                seen_multi_retry++;
            }
        }
        CHECK(seen_multi_retry > 0U, "observed natural multi-retry DRBG streams");

        /*
         * Boundary Condition (a): Deterministic 1st-batch immediate success
         *   with boundary values 0 and SYS_N - 1 included.
         */
        {
            mem_rng_t rng_ref, rng_got;
            size_t ret_ref = 99U, ret_got = 99U;

            memset(stream_buf, 0, 2U * batch_bytes);
            store_le16(&stream_buf[0], 0U);
            store_le16(&stream_buf[2], (uint16_t)(sys_n - 1U));
            for (i = 2U; i < sys_t; i++) {
                store_le16(&stream_buf[i * 2U], (uint16_t)(i * 17U));
            }
            for (i = sys_t; i < 2U * sys_t; i++) {
                store_le16(&stream_buf[i * 2U], 0xFFFFU);
            }

            rng_ref.buf = stream_buf;
            rng_ref.len = batch_bytes;
            rng_ref.pos = 0U;
            rng_ref.calls = 0U;
            rng_got = rng_ref;

            CHECK(pqclean_ref_gen_e(
                      e_ref, sys_n, sys_t, gfmask, mem_rng_read, &rng_ref, &ret_ref) == 0,
                  "boundary (a) ref");
            CHECK(safe_mceliece_gen_e_kat_ct(
                      e_got, sys_n, sys_t, mem_rng_read, &rng_got, &ret_got) == 0,
                  "boundary (a) got");
            CHECK(ret_got == 0U && ret_ref == 0U, "boundary (a) 1st-batch success");
            CHECK(memcmp(e_got, e_ref, e_bytes) == 0, "boundary (a) e parity");
            CHECK((e_got[0] & 0x01U) != 0U, "boundary value 0 bit set");
            CHECK((e_got[e_bytes - 1U] & 0x80U) != 0U, "boundary value SYS_N-1 bit set");
        }

        /*
         * Boundary Condition (b): Exactly count == SYS_T - 1 in-range candidates
         *   in batch 0 (with remaining draws == SYS_N and 0xFFFF), forcing retry
         *   to batch 1! (Applies to all 4 sets where SYS_N <= GFMASK.)
         */
        if (sys_n <= (uint32_t)gfmask) {
            mem_rng_t rng_ref, rng_got;
            size_t ret_ref = 0U, ret_got = 0U;

            memset(stream_buf, 0, 2U * batch_bytes);
            /* Batch 0: sys_t - 1 valid draws at scattered positions, rest out-of-range. */
            for (i = 0U; i < 2U * sys_t; i++) {
                uint16_t out_val = ((i & 1U) == 0U) ? (uint16_t)sys_n : 0xFFFFU;
                store_le16(&stream_buf[i * 2U], out_val);
            }
            for (i = 0U; i < sys_t - 1U; i++) {
                store_le16(&stream_buf[(i * 2U + 1U) * 2U], (uint16_t)(i * 13U + 1U));
            }
            /* Batch 1: sys_t distinct valid draws. */
            for (i = 0U; i < sys_t; i++) {
                store_le16(&stream_buf[batch_bytes + i * 2U], (uint16_t)(i * 19U + 3U));
            }

            rng_ref.buf = stream_buf;
            rng_ref.len = 2U * batch_bytes;
            rng_ref.pos = 0U;
            rng_ref.calls = 0U;
            rng_got = rng_ref;

            CHECK(pqclean_ref_gen_e(
                      e_ref, sys_n, sys_t, gfmask, mem_rng_read, &rng_ref, &ret_ref) == 0,
                  "boundary (b) ref");
            CHECK(safe_mceliece_gen_e_kat_ct(
                      e_got, sys_n, sys_t, mem_rng_read, &rng_got, &ret_got) == 0,
                  "boundary (b) got");
            CHECK(ret_got == 1U && ret_ref == 1U,
                  "boundary (b) count == SYS_T - 1 triggers exact 1 retry");
            CHECK(memcmp(e_got, e_ref, e_bytes) == 0,
                  "boundary (b) e parity after underflow retry");
        }

        /*
         * Boundary Condition (c) & (d): Duplicate among first SYS_T valid indices
         *   (ind[5] == ind[17]), while candidate SYS_T (the (SYS_T+1)-th valid
         *   draw in batch 0!) IS valid and distinct! Also places boundary values
         *   0, SYS_N - 1, SYS_N, and 0xFFFF in the stream.
         *   Both PQClean and safe_mceliece_gen_e_kat_ct MUST reject batch 0
         *   (retries == 1) rather than pulling in candidate SYS_T + 1!
         */
        {
            mem_rng_t rng_ref, rng_got;
            size_t ret_ref = 0U, ret_got = 0U;

            memset(stream_buf, 0, 2U * batch_bytes);
            for (i = 0U; i < sys_t; i++) {
                store_le16(&stream_buf[i * 2U], (uint16_t)(i + 10U));
            }
            /* Force exact collision inside the first sys_t valid candidates. */
            store_le16(&stream_buf[17U * 2U], 15U); /* collides with i=5 (5+10=15) */
            /* Candidate at slot sys_t is completely valid and distinct! */
            store_le16(&stream_buf[sys_t * 2U], (uint16_t)(sys_t + 500U));
            for (i = sys_t + 1U; i < 2U * sys_t; i++) {
                store_le16(&stream_buf[i * 2U], (uint16_t)sys_n);
            }

            /* Batch 1: valid distinct set including 0, SYS_N - 1, and high-bit unmasked bytes. */
            store_le16(&stream_buf[batch_bytes + 0U], 0xE000U | 0U);
            store_le16(&stream_buf[batch_bytes + 2U], (uint16_t)(0xE000U | (sys_n - 1U)));
            for (i = 2U; i < sys_t; i++) {
                store_le16(&stream_buf[batch_bytes + i * 2U], (uint16_t)(i * 23U));
            }
            if (sys_n == SAFE_MCELIECE_8192128_N) {
                /* For 8192, 0xFFFF & 0x1FFF == 8191 == SYS_N - 1! Place 0xFFFF at slot 1! */
                store_le16(&stream_buf[batch_bytes + 2U], 0xFFFFU);
            } else {
                /* Place invalid SYS_N and 0xFFFF BEFORE slot sys_t to exercise compaction! */
                store_le16(&stream_buf[batch_bytes + 4U], (uint16_t)sys_n);
                store_le16(&stream_buf[batch_bytes + 6U], 0xFFFFU);
                store_le16(&stream_buf[batch_bytes + sys_t * 2U], (uint16_t)(2U * 23U));
                store_le16(&stream_buf[batch_bytes + (sys_t + 1U) * 2U], (uint16_t)(3U * 23U));
            }

            rng_ref.buf = stream_buf;
            rng_ref.len = 2U * batch_bytes;
            rng_ref.pos = 0U;
            rng_ref.calls = 0U;
            rng_got = rng_ref;

            CHECK(pqclean_ref_gen_e(
                      e_ref, sys_n, sys_t, gfmask, mem_rng_read, &rng_ref, &ret_ref) == 0,
                  "boundary (c)+(d) ref");
            CHECK(safe_mceliece_gen_e_kat_ct(
                      e_got, sys_n, sys_t, mem_rng_read, &rng_got, &ret_got) == 0,
                  "boundary (c)+(d) got");
            CHECK(ret_got == 1U && ret_ref == 1U,
                  "boundary (c) duplicate in first SYS_T rejects batch even when SYS_T+1 is valid");
            CHECK(memcmp(e_got, e_ref, e_bytes) == 0,
                  "boundary (c)+(d) exact bit-for-bit parity");
            CHECK(popcount_bytes(e_got, e_bytes) == (size_t)sys_t,
                  "boundary (c)+(d) exact Hamming weight SYS_T");
        }
    }

    free(stream_buf);
}

/* =========================================================================
 * 2. Zero-Rejection 192-Bit Floyd gen_e Test Across All 5 Parameter Sets
 * ========================================================================= */

static void test_gen_e_floyd192_zero_rejection_and_zeroization(void) {
    uint8_t stream_buf[24U * SAFE_MCELIECE_MAX_T];
    uint8_t e_out[SAFE_MCELIECE_MAX_EBYTES];
    safe_mceliece_gen_e_ws_t ws;
    size_t p, trial;

    for (p = 0U; p < 5U; p++) {
        uint32_t sys_n = g_mce_params[p].sys_n;
        uint32_t sys_t = g_mce_params[p].sys_t;
        size_t e_bytes = (size_t)(sys_n / 8U);
        size_t req_bytes = 24U * (size_t)sys_t;

        for (trial = 0U; trial < 32U; trial++) {
            uint8_t seed[4];
            mem_rng_t rng;

            seed[0] = (uint8_t)(0x80U + p);
            seed[1] = (uint8_t)trial;
            seed[2] = 0xF1U;
            seed[3] = 0x92U;
            safe_mceliece_shake256(stream_buf, req_bytes, seed, sizeof(seed));

            rng.buf = stream_buf;
            rng.len = req_bytes;
            rng.pos = 0U;
            rng.calls = 0U;

            memset(e_out, 0xEE, sizeof(e_out));
            memset(&ws, 0x5A, sizeof(ws));

            CHECK(safe_mceliece_gen_e_floyd192_ct_ws(
                      e_out, sys_n, sys_t, mem_rng_read, &rng, &ws) == 0,
                  "floyd192 rc == 0");
            CHECK(rng.calls == 1U && rng.pos == req_bytes,
                  "floyd192 executes in 1 pass with 0 rejections");
            CHECK(popcount_bytes(e_out, e_bytes) == (size_t)sys_t,
                  "floyd192 exact Hamming weight == SYS_T");
            if (e_bytes < sizeof(e_out)) {
                CHECK(e_out[e_bytes] == 0xEEU, "floyd192 no write past SYS_N/8");
            }

            assert_all_zero(ws.ind, (size_t)sys_t * sizeof(uint32_t), "floyd192 ws.ind");
            assert_all_zero(ws.pos_qw, (size_t)sys_t * sizeof(uint32_t), "floyd192 ws.pos_qw");
            assert_all_zero(ws.pos_bit, (size_t)sys_t * sizeof(uint64_t), "floyd192 ws.pos_bit");
            assert_all_zero(ws.raw_buf, req_bytes, "floyd192 ws.raw_buf");
        }

        /* Force extreme all-0x00 and all-0xFF 192-bit streams (100% collision path in Floyd). */
        {
            mem_rng_t rng;
            memset(stream_buf, 0x00, req_bytes);
            rng.buf = stream_buf;
            rng.len = req_bytes;
            rng.pos = 0U;
            rng.calls = 0U;
            CHECK(safe_mceliece_gen_e_floyd192_ct(
                      e_out, sys_n, sys_t, mem_rng_read, &rng) == 0,
                  "floyd192 all-zero stream");
            CHECK(popcount_bytes(e_out, e_bytes) == (size_t)sys_t,
                  "floyd192 all-zero stream exact weight SYS_T");

            memset(stream_buf, 0xFF, req_bytes);
            rng.buf = stream_buf;
            rng.len = req_bytes;
            rng.pos = 0U;
            rng.calls = 0U;
            CHECK(safe_mceliece_gen_e_floyd192_ct(
                      e_out, sys_n, sys_t, mem_rng_read, &rng) == 0,
                  "floyd192 all-0xFF stream");
            CHECK(popcount_bytes(e_out, e_bytes) == (size_t)sys_t,
                  "floyd192 all-0xFF stream exact weight SYS_T");
        }
    }
}

/* =========================================================================
 * 3. Zero-IDIV Benes controlbits Parity & Canary Zeroization Test
 * ========================================================================= */

static void test_controlbits_nodiv_parity_and_zeroization(void) {
    static const uint32_t widths[] = { 1U, 2U, 3U, 4U, 8U, 10U, 11U, 12U, 13U };
    int16_t *pi;
    int32_t *ref_temp;
    int16_t *ref_q;
    uint8_t *cb_got;
    uint8_t *cb_ref;
    safe_mceliece_cb_ws_t *ws;
    size_t k;

    pi = (int16_t *)malloc(SAFE_MCELIECE_MAX_BENES * sizeof(int16_t));
    ref_temp = (int32_t *)malloc(2U * SAFE_MCELIECE_MAX_BENES * sizeof(int32_t));
    ref_q = (int16_t *)malloc(2U * SAFE_MCELIECE_MAX_BENES * sizeof(int16_t));
    cb_got = (uint8_t *)malloc(16384U);
    cb_ref = (uint8_t *)malloc(16384U);
    ws = (safe_mceliece_cb_ws_t *)malloc(sizeof(safe_mceliece_cb_ws_t));
    CHECK(pi && ref_temp && ref_q && cb_got && cb_ref && ws, "malloc controlbits test");

    for (k = 0U; k < sizeof(widths) / sizeof(widths[0]); k++) {
        uint32_t w = widths[k];
        uint32_t n = 1U << w;
        safe_mceliece_cb_step_t step_info;
        uint8_t prf[4U * SAFE_MCELIECE_MAX_BENES];
        uint8_t seed[4];
        uint32_t i;

        safe_mceliece_cbrecursion_index_nodiv(&step_info, 0U, 1U, w, (size_t)n);
        CHECK(step_info.half_n == (size_t)(n / 2U), "half_n == n / 2");
        CHECK(step_info.quarter_n == (size_t)(n / 4U), "quarter_n == n / 4");
        CHECK(step_info.total_cb_bytes == (size_t)((((2U * w - 1U) * (n / 2U)) + 7U) / 8U),
              "total_cb_bytes exact");

        /* Generate deterministic pseudorandom permutation pi of 0 .. n - 1. */
        seed[0] = (uint8_t)w;
        seed[1] = 0xCBU;
        seed[2] = 0x13U;
        seed[3] = 0x37U;
        safe_mceliece_shake256(prf, (size_t)n * 4U, seed, sizeof(seed));
        for (i = 0U; i < n; i++) {
            pi[i] = (int16_t)i;
        }
        for (i = n; i-- > 1U;) {
            uint32_t r32 = (uint32_t)prf[i * 4U] |
                           ((uint32_t)prf[i * 4U + 1U] << 8U) |
                           ((uint32_t)prf[i * 4U + 2U] << 16U) |
                           ((uint32_t)prf[i * 4U + 3U] << 24U);
            uint32_t j = (uint32_t)(((uint64_t)r32 * (uint64_t)(i + 1U)) >> 32U);
            int16_t t = pi[i];
            pi[i] = pi[j];
            pi[j] = t;
        }

        memset(ws, 0xA5, sizeof(*ws));
        CHECK(safe_mceliece_controlbits_ct_ws(cb_got, pi, w, n, ws) == 0,
              "safe_mceliece_controlbits_ct_ws rc == 0");

        /* Verify full 2*n*sizeof(int32_t), 2*n*sizeof(int16_t), n*sizeof(int16_t) zeroization! */
        assert_all_zero(ws->temp, (size_t)n * 2U * sizeof(int32_t), "cb ws->temp");
        assert_all_zero(ws->q_buf, (size_t)n * 2U * sizeof(int16_t), "cb ws->q_buf");
        assert_all_zero(ws->pi_test, (size_t)n * sizeof(int16_t), "cb ws->pi_test");

        memset(cb_ref, 0, step_info.total_cb_bytes);
        memset(ref_temp, 0, (size_t)n * 2U * sizeof(int32_t));
        memset(ref_q, 0, (size_t)n * 2U * sizeof(int16_t));
        ref_cbrecursion(cb_ref, 0, 1, pi, (long long)w, (long long)n, ref_temp, ref_q);
        CHECK(memcmp(cb_got, cb_ref, step_info.total_cb_bytes) == 0,
              "safe_mceliece_controlbits_ct bit-for-bit identical to PQClean cbrecursion");
    }

    /* Non-permutation rejection check (pi[0] == pi[1]) must return -1 and zeroize out. */
    pi[0] = 0;
    pi[1] = 0;
    pi[2] = 2;
    pi[3] = 3;
    cb_got[0] = 0xFFU;
    CHECK(safe_mceliece_controlbits_ct_ws(cb_got, pi, 2U, 4U, ws) == -1,
          "non-bijection pi rejected cleanly");
    CHECK(cb_got[0] == 0U, "failed controlbits zeroizes output");

    free(ws);
    free(cb_ref);
    free(cb_got);
    free(ref_q);
    free(ref_temp);
    free(pi);
}

int main(void) {
    test_gen_e_kat_differential_and_boundaries();
    test_gen_e_floyd192_zero_rejection_and_zeroization();
    test_controlbits_nodiv_parity_and_zeroization();
    printf("PASS: safe_mceliece (5/5 PQClean gen_e KAT parity, 4 boundary conditions, floyd192, 0-IDIV controlbits, zeroize)\n");
    return 0;
}
