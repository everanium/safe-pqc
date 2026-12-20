/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Verification suite for MQOM surgical constant-time replacements:
 *   1. Exhaustive 256 x 256 = 65,536 GF(256) (modulus 0x11B) pair parity
 *      across elementwise mul_vec, mad_vec, SWAR, and scalar-by-vector
 *      scale_vec / scale_mad_vec.
 *   2. Exact ASan-tight heap buffer checks across odd/unaligned tail lengths
 *      {1, 7, 15, 16, 31, 32, 33, 63, 64, 129, 256, 1024} and in-place aliasing.
 *   3. Exact GF(16) -> GF(256) subfield lift parity on [0..15] plus high-bit
 *      masking boundary checks on all out-of-range inputs [16..255].
 *   4. Exhaustive TAU in {10..36} SplitRank reciprocal parity across
 *      [0, 1000000] and UINT32_MAX boundaries (verified with 0 DIV).
 *   5. DSE-resistant cipher-context and bitslice state zeroization checks.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "safe_mqom.h"

/* Reference MQOM GF(256) polynomial x^8 + x^4 + x^3 + x + 1 (0x11B) oracle */
static uint8_t ref_gf256_mul_0x11b(uint8_t a, uint8_t b) {
    uint32_t p = 0U;
    uint32_t ca = (uint32_t)a;
    uint32_t cb = (uint32_t)b;
    unsigned i;
    for (i = 0U; i < 8U; i++) {
        if ((cb & 1U) != 0U) {
            p ^= ca;
        }
        ca = (ca << 1) ^ (((ca & 0x80U) != 0U) ? 0x11BU : 0U);
        cb >>= 1;
    }
    return (uint8_t)(p & 0xFFU);
}

/* Reference MQOM fields_ref.h:778-786 subfield lift oracle on valid [0..15] */
static uint8_t ref_gf16_lift_valid(uint8_t a_gf16_low4) {
    uint8_t x = (uint8_t)(a_gf16_low4 & 0x0FU);
    uint8_t r = 0U;
    if ((x & 1U) != 0U) {
        r ^= 0x01U;
    }
    if ((x & 2U) != 0U) {
        r ^= 0xE0U;
    }
    if ((x & 4U) != 0U) {
        r ^= 0x5DU;
    }
    if ((x & 8U) != 0U) {
        r ^= 0xB0U;
    }
    return r;
}

/* Zero-DIV Euclidean division certificate: q == n / d and r == n % d. */
static int check_divrem_u32(uint32_t n, uint32_t d, uint32_t q, uint32_t r) {
    uint64_t hi = 0U;
    uint64_t lo = 0U;
    if (d == 0U) {
        return (q == 0U && r == 0U) ? 1 : 0;
    }
    if (r >= d || r > n) {
        return 0;
    }
    safe_pqc_mul64_u128((uint64_t)q, (uint64_t)d, &hi, &lo);
    if (hi != 0U) {
        return 0;
    }
    return (lo == (uint64_t)(n - r)) ? 1 : 0;
}

static int test_exhaustive_gf256_65536(void) {
    static uint8_t a_all[65536];
    static uint8_t b_all[65536];
    static uint8_t exp_all[65536];
    static uint8_t got_vec[65536];
    static uint8_t got_swar[65536];
    static uint8_t got_mad[65536];
    size_t idx = 0U;
    unsigned a;
    unsigned b;

    for (a = 0U; a < 256U; a++) {
        for (b = 0U; b < 256U; b++) {
            uint8_t ref = ref_gf256_mul_0x11b((uint8_t)a, (uint8_t)b);
            if (safe_mqom_gf256_mul_ct((uint8_t)a, (uint8_t)b) != ref) {
                fprintf(stderr, "FAIL: scalar gf256_mul_ct(%u, %u) mismatch\n", a, b);
                return 1;
            }
            a_all[idx] = (uint8_t)a;
            b_all[idx] = (uint8_t)b;
            exp_all[idx] = ref;
            idx++;
        }
    }

    safe_mqom_gf256_mul_vec(got_vec, a_all, b_all, 65536U);
    safe_mqom_gf256_mul_vec_swar(got_swar, a_all, b_all, 65536U);
    if (memcmp(got_vec, exp_all, 65536U) != 0) {
        fprintf(stderr, "FAIL: exhaustive 65,536 safe_mqom_gf256_mul_vec mismatch\n");
        return 1;
    }
    if (memcmp(got_swar, exp_all, 65536U) != 0) {
        fprintf(stderr, "FAIL: exhaustive 65,536 safe_mqom_gf256_mul_vec_swar mismatch\n");
        return 1;
    }

    for (idx = 0U; idx < 65536U; idx++) {
        got_mad[idx] = (uint8_t)(0xA5U ^ (uint8_t)idx);
        got_swar[idx] = got_mad[idx];
    }
    safe_mqom_gf256_mad_vec(got_mad, a_all, b_all, 65536U);
    safe_mqom_gf256_mad_vec_swar(got_swar, a_all, b_all, 65536U);
    for (idx = 0U; idx < 65536U; idx++) {
        uint8_t want = (uint8_t)((0xA5U ^ (uint8_t)idx) ^ exp_all[idx]);
        if (got_mad[idx] != want || got_swar[idx] != want) {
            fprintf(stderr, "FAIL: exhaustive 65,536 mad_vec mismatch at idx=%zu\n", idx);
            return 1;
        }
    }

    /* Exhaustive 256 scalars x 256 elements for scale_vec & scale_mad_vec */
    {
        uint8_t vec256[256];
        uint8_t out_s[256];
        uint8_t acc_s[256];
        for (a = 0U; a < 256U; a++) {
            vec256[a] = (uint8_t)a;
        }
        for (b = 0U; b < 256U; b++) {
            safe_mqom_gf256_scale_vec(out_s, (uint8_t)b, vec256, 256U);
            for (a = 0U; a < 256U; a++) {
                acc_s[a] = (uint8_t)(0x3CU ^ (uint8_t)a);
            }
            safe_mqom_gf256_scale_mad_vec(acc_s, (uint8_t)b, vec256, 256U);
            for (a = 0U; a < 256U; a++) {
                uint8_t ref = ref_gf256_mul_0x11b((uint8_t)a, (uint8_t)b);
                if (out_s[a] != ref || acc_s[a] != (uint8_t)((0x3CU ^ (uint8_t)a) ^ ref)) {
                    fprintf(stderr, "FAIL: scale_vec(b=%u, a=%u) mismatch\n", b, a);
                    return 1;
                }
            }
        }
    }

    printf("[OK] Exhaustive 65,536 GF(256) (0x11B) mul_vec, mad_vec, SWAR, and scale_vec parity\n");
    return 0;
}

static int test_asan_tails_and_unaligned_buffers(void) {
    static const size_t lengths[] = {
        1U, 7U, 15U, 16U, 31U, 32U, 33U, 63U, 64U, 129U, 256U, 1024U
    };
    size_t li;

    /* 1. Exact malloc(len) heap allocations to catch any 1-byte ASan OOB access */
    for (li = 0U; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
        size_t len = lengths[li];
        uint8_t *a = (uint8_t *)malloc(len);
        uint8_t *b = (uint8_t *)malloc(len);
        uint8_t *c = (uint8_t *)malloc(len);
        uint8_t *d = (uint8_t *)malloc(len);
        size_t i;

        if (a == NULL || b == NULL || c == NULL || d == NULL) {
            free(a); free(b); free(c); free(d);
            return 1;
        }
        for (i = 0U; i < len; i++) {
            a[i] = (uint8_t)((i * 37U + 11U) & 0xFFU);
            b[i] = (uint8_t)((i * 53U + 199U) & 0xFFU);
            c[i] = 0U;
            d[i] = (uint8_t)(0x77U ^ (uint8_t)i);
        }

        safe_mqom_gf256_mul_vec(c, a, b, len);
        safe_mqom_gf256_mad_vec(d, a, b, len);
        for (i = 0U; i < len; i++) {
            uint8_t ref = ref_gf256_mul_0x11b(a[i], b[i]);
            if (c[i] != ref || d[i] != (uint8_t)((0x77U ^ (uint8_t)i) ^ ref)) {
                fprintf(stderr, "FAIL: ASan tight tail mismatch at len=%zu idx=%zu\n", len, i);
                free(a); free(b); free(c); free(d);
                return 1;
            }
        }

        /* In-place aliasing check: c == a and scale_vec in-place */
        memcpy(c, a, len);
        safe_mqom_gf256_mul_vec(c, c, b, len);
        for (i = 0U; i < len; i++) {
            if (c[i] != ref_gf256_mul_0x11b(a[i], b[i])) {
                fprintf(stderr, "FAIL: in-place mul_vec mismatch at len=%zu\n", len);
                free(a); free(b); free(c); free(d);
                return 1;
            }
        }

        memcpy(c, a, len);
        safe_mqom_gf256_scale_vec(c, 0xE7U, c, len);
        for (i = 0U; i < len; i++) {
            if (c[i] != ref_gf256_mul_0x11b(a[i], 0xE7U)) {
                fprintf(stderr, "FAIL: in-place scale_vec mismatch at len=%zu\n", len);
                free(a); free(b); free(c); free(d);
                return 1;
            }
        }

        free(a);
        free(b);
        free(c);
        free(d);
    }

    /* 2. Deliberately unaligned offsets (+1, +3, +5) with canary guard bytes */
    {
        uint8_t raw_a[200];
        uint8_t raw_b[200];
        uint8_t raw_c[200];
        size_t off;
        for (off = 1U; off <= 7U; off += 2U) {
            size_t len = 129U;
            size_t i;
            memset(raw_c, 0xCC, sizeof(raw_c));
            for (i = 0U; i < len; i++) {
                raw_a[off + i] = (uint8_t)(i * 19U + 3U);
                raw_b[off + 1U + i] = (uint8_t)(251U - i);
            }
            safe_mqom_gf256_mul_vec(raw_c + off + 2U, raw_a + off, raw_b + off + 1U, len);
            if (raw_c[off + 1U] != 0xCCU || raw_c[off + 2U + len] != 0xCCU) {
                fprintf(stderr, "FAIL: unaligned canary clobbered at off=%zu\n", off);
                return 1;
            }
            for (i = 0U; i < len; i++) {
                uint8_t ref = ref_gf256_mul_0x11b(raw_a[off + i], raw_b[off + 1U + i]);
                if (raw_c[off + 2U + i] != ref) {
                    fprintf(stderr, "FAIL: unaligned value mismatch at off=%zu i=%zu\n", off, i);
                    return 1;
                }
            }
        }
    }

    printf("[OK] Multi-size ASan-tight odd tail lengths & unaligned/aliased buffers\n");
    return 0;
}

static int test_gf16_lift_and_high_bit_boundary(void) {
    unsigned v;
    uint8_t packed[9];
    uint8_t lifted[17];
    size_t i;

    /* Valid domain [0..15] parity against fields_ref.h */
    for (v = 0U; v < 16U; v++) {
        uint8_t got = safe_mqom_gf16_lift_ct((uint8_t)v);
        uint8_t exp = ref_gf16_lift_valid((uint8_t)v);
        if (got != exp) {
            fprintf(stderr, "FAIL: gf16_lift_ct(%u) = 0x%02x, expected 0x%02x\n", v, got, exp);
            return 1;
        }
    }

    /* Out-of-range high-bit boundary [16..255]: upper nibble MUST NOT bleed into bit 3 mask */
    for (v = 16U; v < 256U; v++) {
        uint8_t got = safe_mqom_gf16_lift_ct((uint8_t)v);
        uint8_t exp = ref_gf16_lift_valid((uint8_t)(v & 0x0FU));
        if (got != exp) {
            fprintf(stderr, "FAIL: high-bit bleed in gf16_lift_ct(0x%02x) = 0x%02x vs 0x%02x\n", v, got, exp);
            return 1;
        }
    }

    /* Vectorized unpack + lift across odd count num_elems = 17 */
    for (i = 0U; i < 9U; i++) {
        packed[i] = (uint8_t)((2U * i) | (((2U * i + 1U) & 0x0FU) << 4));
    }
    safe_mqom_gf16_vect_lift_ct(lifted, packed, 17U);
    for (i = 0U; i < 17U; i++) {
        if (lifted[i] != ref_gf16_lift_valid((uint8_t)(i & 0x0FU))) {
            fprintf(stderr, "FAIL: gf16_vect_lift_ct mismatch at i=%zu\n", i);
            return 1;
        }
    }

    /* Verify subfield homomorphism: lift(a ^ b) == lift(a) ^ lift(b), and lift(1) == 1 */
    if (safe_mqom_gf16_lift_ct(1U) != 1U) {
        fprintf(stderr, "FAIL: gf16_lift_ct(1) != 1\n");
        return 1;
    }
    for (v = 0U; v < 16U; v++) {
        unsigned w;
        for (w = 0U; w < 16U; w++) {
            uint8_t lhs = safe_mqom_gf16_lift_ct((uint8_t)(v ^ w));
            uint8_t rhs = (uint8_t)(safe_mqom_gf16_lift_ct((uint8_t)v) ^ safe_mqom_gf16_lift_ct((uint8_t)w));
            if (lhs != rhs) {
                fprintf(stderr, "FAIL: gf16_lift_ct additive homomorphism violated\n");
                return 1;
            }
        }
    }

    printf("[OK] safe_mqom_gf16_lift_ct parity [0..15] + out-of-range [16..255] boundary check\n");
    return 0;
}

static int test_exhaustive_tau_reciprocals(void) {
    uint32_t tau;
    uint32_t q = 99U;
    uint32_t r = 99U;

    safe_mqom_divmod_tau(42U, 0U, &q, &r);
    if (q != 0U || r != 0U) {
        fprintf(stderr, "FAIL: divmod_tau(tau=0) guard failed\n");
        return 1;
    }

    /* Exhaustive [0, 1000000] + UINT32_MAX boundaries across ALL TAU in {10..36} */
    for (tau = 10U; tau <= 36U; tau++) {
        uint32_t leaf;
        uint32_t q_max = 0U;
        uint32_t r_max = 0U;
        uint32_t top_mult;
        uint32_t edge[8];
        size_t ei;

        for (leaf = 0U; leaf <= 1000000U; leaf++) {
            safe_mqom_divmod_tau(leaf, tau, &q, &r);
            if (!check_divrem_u32(leaf, tau, q, r)) {
                fprintf(stderr, "FAIL: divmod_tau(leaf=%u, tau=%u) -> q=%u r=%u\n", leaf, tau, q, r);
                return 1;
            }
        }

        safe_mqom_divmod_tau(UINT32_MAX, tau, &q_max, &r_max);
        if (!check_divrem_u32(UINT32_MAX, tau, q_max, r_max)) {
            fprintf(stderr, "FAIL: divmod_tau(UINT32_MAX, tau=%u)\n", tau);
            return 1;
        }
        top_mult = UINT32_MAX - r_max;
        edge[0] = 0x7FFFFFFFU;
        edge[1] = 0x80000000U;
        edge[2] = top_mult - 1U;
        edge[3] = top_mult;
        edge[4] = (top_mult < UINT32_MAX) ? (top_mult + 1U) : UINT32_MAX;
        edge[5] = UINT32_MAX - 1U;
        edge[6] = UINT32_MAX;
        edge[7] = tau * 65537U;

        for (ei = 0U; ei < 8U; ei++) {
            safe_mqom_divmod_tau(edge[ei], tau, &q, &r);
            if (!check_divrem_u32(edge[ei], tau, q, r)) {
                fprintf(stderr, "FAIL: divmod_tau edge leaf=%u tau=%u\n", edge[ei], tau);
                return 1;
            }
        }
    }

    /* Also check tau in {1..9, 37..64, 97, 257, 65537, UINT32_MAX} */
    {
        static const uint32_t extra_taus[] = { 1U, 2U, 3U, 7U, 9U, 37U, 63U, 64U, 97U, 257U, 65537U, UINT32_MAX };
        size_t ti;
        for (ti = 0U; ti < sizeof(extra_taus) / sizeof(extra_taus[0]); ti++) {
            uint32_t t = extra_taus[ti];
            uint32_t samples[5];
            size_t si;
            samples[0] = 0U;
            samples[1] = t - 1U;
            samples[2] = t;
            samples[3] = 0x80000000U;
            samples[4] = UINT32_MAX;
            for (si = 0U; si < 5U; si++) {
                safe_mqom_divmod_tau(samples[si], t, &q, &r);
                if (!check_divrem_u32(samples[si], t, q, r)) {
                    fprintf(stderr, "FAIL: extra divmod_tau leaf=%u tau=%u\n", samples[si], t);
                    return 1;
                }
            }
        }
    }

    printf("[OK] Exhaustive TAU in {10..36} x [0, 1000000] + UINT32_MAX SplitRank reciprocals\n");
    return 0;
}

static int test_mqom_zeroization(void) {
    uint8_t fake_enc_ctx[240];
    uint64_t q[8];
    uint8_t scratch[128];
    size_t i;

    for (i = 0U; i < sizeof(fake_enc_ctx); i++) {
        fake_enc_ctx[i] = (uint8_t)(0xA5U ^ (uint8_t)i);
    }
    for (i = 0U; i < 8U; i++) {
        q[i] = UINT64_C(0xDEADBEEFCAFEBABE) ^ (uint64_t)i;
    }
    for (i = 0U; i < sizeof(scratch); i++) {
        scratch[i] = (uint8_t)(0x5AU ^ (uint8_t)i);
    }

    safe_mqom_clean_ctx(fake_enc_ctx, sizeof(fake_enc_ctx));
    safe_mqom_clean_bitslice(q, scratch, sizeof(scratch));

    for (i = 0U; i < sizeof(fake_enc_ctx); i++) {
        if (SAFE_PQC_BARRIER_U32(fake_enc_ctx[i]) != 0U) {
            fprintf(stderr, "FAIL: fake_enc_ctx byte %zu not zeroized\n", i);
            return 1;
        }
    }
    for (i = 0U; i < 8U; i++) {
        if (SAFE_PQC_BARRIER_U64(q[i]) != 0U) {
            fprintf(stderr, "FAIL: bitslice q[%zu] not zeroized\n", i);
            return 1;
        }
    }
    for (i = 0U; i < sizeof(scratch); i++) {
        if (SAFE_PQC_BARRIER_U32(scratch[i]) != 0U) {
            fprintf(stderr, "FAIL: scratch byte %zu not zeroized\n", i);
            return 1;
        }
    }

    printf("[OK] Mandatory DSE-resistant enc_ctx and bitslice state zeroization\n");
    return 0;
}

int main(void) {
    if (test_exhaustive_gf256_65536() != 0) {
        return 1;
    }
    if (test_asan_tails_and_unaligned_buffers() != 0) {
        return 1;
    }
    if (test_gf16_lift_and_high_bit_boundary() != 0) {
        return 1;
    }
    if (test_exhaustive_tau_reciprocals() != 0) {
        return 1;
    }
    if (test_mqom_zeroization() != 0) {
        return 1;
    }
    printf("ALL MQOM TESTS PASSED\n");
    return 0;
}
