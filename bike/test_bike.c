/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Regression, official Round-4 KAT parity, endianness, canonicality, FO
 * implicit-rejection, zero-division k_sqr, unsigned borrow comparison,
 * CPUID/XGETBV safety, and workspace zeroization test suite for Round-4 BIKE.
 */

#include "safe_bike.h"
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

/* Upstream x86 signed setl defect reproduction (utilities.h:138, 172). */
static uint32_t upstream_buggy_x86_signed_lt_mask(uint32_t a, uint32_t b) {
    int32_t sa = (int32_t)a;
    int32_t sb = (int32_t)b;
    return (sa < sb) ? UINT32_C(0xFFFFFFFF) : UINT32_C(0);
}

/* Reference portable k_sqr using (l_param * idx) % r_bits. */
static void ref_ksqr_port(
    uint8_t *c_poly,
    const uint8_t *a_poly,
    uint32_t l_param,
    uint32_t r_bits
) {
    size_t r_bytes = (size_t)((r_bits + 7U) / 8U);
    unsigned rem = (unsigned)(r_bits % 8U);
    uint8_t last_mask = (uint8_t)((rem == 0U) ? 0xFFU : ((1U << rem) - 1U));
    uint32_t idx;

    memset(c_poly, 0, r_bytes);
    for (idx = 0U; idx < r_bits; idx++) {
        uint32_t pos = (uint32_t)(((uint64_t)l_param * (uint64_t)idx) % (uint64_t)r_bits);
        uint8_t bit = (uint8_t)(((uint32_t)a_poly[pos >> 3U] >> (pos & 7U)) & 1U);
        c_poly[idx >> 3U] |= (uint8_t)(bit << (idx & 7U));
    }
    c_poly[r_bytes - 1U] &= last_mask;
}

/* =========================================================================
 * 1. Exact Parity of safe_bike_ksqr_map_ct & safe_bike_ksqr_permute
 * ========================================================================= */

static void test_ksqr_all_itoh_tsujii_steps(void) {
    /* Exact EXP0_L and non-zero EXP1_L values from gf2x_inv.c for L1, L3, L5. */
    static const uint32_t l1_steps[] = {
        6162U, 3081U, 3851U, 5632U, 22U, 484U, 119U, 1838U,
        1742U, 3106U, 10650U, 1608U, 10157U, 8816U, 242U, 5717U
    };
    static const uint32_t l3_steps[] = {
        12330U, 6165U, 7706U, 3564U, 2711U, 1139U, 15053U, 1258U,
        4388U, 20524U, 9538U, 6393U, 10486U, 1715U, 6804U,
        13685U, 23678U, 19056U
    };
    static const uint32_t l5_steps[] = {
        20487U, 30730U, 28169U, 9443U, 13001U, 12376U, 8302U, 6618U,
        38760U, 21582U, 1660U, 10409U, 14669U, 30338U, 17745U, 7520U,
        15365U, 6302U, 10058U
    };

    struct {
        uint32_t r_bits;
        uint32_t padded_bits;
        const uint32_t *steps;
        size_t num_steps;
    } suites[3];

    uint8_t poly_in[SAFE_BIKE_MAX_R_BYTES];
    uint8_t poly_ref[SAFE_BIKE_MAX_R_BYTES];
    uint8_t poly_got[SAFE_BIKE_MAX_R_BYTES];
    uint32_t *map_buf;
    size_t s, k;
    uint32_t idx;

    suites[0].r_bits = SAFE_BIKE_L1_R_BITS;
    suites[0].padded_bits = 16384U;
    suites[0].steps = l1_steps;
    suites[0].num_steps = sizeof(l1_steps) / sizeof(l1_steps[0]);

    suites[1].r_bits = SAFE_BIKE_L3_R_BITS;
    suites[1].padded_bits = 32768U;
    suites[1].steps = l3_steps;
    suites[1].num_steps = sizeof(l3_steps) / sizeof(l3_steps[0]);

    suites[2].r_bits = SAFE_BIKE_L5_R_BITS;
    suites[2].padded_bits = 65536U;
    suites[2].steps = l5_steps;
    suites[2].num_steps = sizeof(l5_steps) / sizeof(l5_steps[0]);

    map_buf = (uint32_t *)malloc(65536U * sizeof(uint32_t));
    CHECK(map_buf != NULL, "malloc map_buf");

    for (s = 0U; s < 3U; s++) {
        uint32_t r_bits = suites[s].r_bits;
        size_t r_bytes = (size_t)((r_bits + 7U) >> 3U);
        uint8_t seed[32];

        memset(seed, (int)(0x31U + s), sizeof(seed));
        safe_bike_shake256(poly_in, r_bytes, seed, sizeof(seed));
        /* Intentionally leave dirty upper bits in poly_in[r_bytes - 1] to verify masking. */
        poly_in[r_bytes - 1U] |= 0xFFU;

        for (k = 0U; k < suites[s].num_steps; k++) {
            uint32_t l_param = suites[s].steps[k];

            safe_bike_ksqr_generate_map_ct(map_buf, suites[s].padded_bits, l_param, r_bits);

            for (idx = 0U; idx < suites[s].padded_bits; idx++) {
                uint32_t expected = (uint32_t)(((uint64_t)l_param * (uint64_t)idx) % (uint64_t)r_bits);
                uint32_t got = safe_bike_ksqr_map_ct(l_param, idx, r_bits);
                CHECK(got == expected, "safe_bike_ksqr_map_ct matches (l * idx) % r_bits");
                CHECK(map_buf[idx] == expected, "safe_bike_ksqr_generate_map_ct matches");
            }

            /* Extreme 32-bit boundary indices (> 2^31 and UINT32_MAX). */
            {
                static const uint32_t extreme_idx[] = {
                    UINT32_C(0x7FFFFFFF), UINT32_C(0x80000000), UINT32_C(0xFFFFFFFF)
                };
                size_t e;
                for (e = 0U; e < 3U; e++) {
                    uint32_t ei = extreme_idx[e];
                    uint32_t exp_e = (uint32_t)(((uint64_t)l_param * (uint64_t)ei) % (uint64_t)r_bits);
                    CHECK(safe_bike_ksqr_map_ct(l_param, ei, r_bits) == exp_e,
                          "ksqr_map_ct extreme u32 parity");
                }
            }

            ref_ksqr_port(poly_ref, poly_in, l_param, r_bits);
            CHECK(safe_bike_ksqr_permute(poly_got, poly_in, l_param, r_bits) == 0,
                  "safe_bike_ksqr_permute rc == 0");
            CHECK(memcmp(poly_got, poly_ref, r_bytes) == 0,
                  "safe_bike_ksqr_permute bit-exact parity");
            CHECK(safe_bike_check_pk_canonical(poly_got, r_bits) == UINT32_C(0xFFFFFFFF),
                  "safe_bike_ksqr_permute output canonical");
        }

        /* Verify in-place permutation safety (c_poly == a_poly). */
        memcpy(poly_got, poly_in, r_bytes);
        ref_ksqr_port(poly_ref, poly_in, suites[s].steps[0], r_bits);
        CHECK(safe_bike_ksqr_permute(poly_got, poly_got, suites[s].steps[0], r_bits) == 0,
              "in-place ksqr_permute rc == 0");
        CHECK(memcmp(poly_got, poly_ref, r_bytes) == 0,
              "in-place ksqr_permute parity");
    }

    free(map_buf);
}

/* =========================================================================
 * 2. Unsigned safe_bike_u32_lt_mask vs Signed setl Regression Test
 * ========================================================================= */

static void test_u32_lt_mask_unsigned_boundaries(void) {
    static const uint32_t r_vals[3] = {
        SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L3_R_BITS, SAFE_BIKE_L5_R_BITS
    };
    static const uint32_t vals[] = {
        0U, 1U, 24645U, 24646U, 49317U, 49318U, 81945U, 81946U,
        UINT32_C(0x7FFFFFFE), UINT32_C(0x7FFFFFFF),
        UINT32_C(0x80000000), UINT32_C(0x80000001),
        UINT32_C(0xFFFFFFFE), SAFE_BIKE_IDX_INVALID
    };
    size_t i, j;

    /* 1. Prove upstream signed setl fails on IDX_INVALID_VAL and 0x80000000U vs 2*R_BITS. */
    for (i = 0U; i < 3U; i++) {
        uint32_t two_r = 2U * r_vals[i];
        CHECK(upstream_buggy_x86_signed_lt_mask(SAFE_BIKE_IDX_INVALID, two_r) == UINT32_C(0xFFFFFFFF),
              "upstream signed setl falsely accepts IDX_INVALID_VAL < 2*R_BITS");
        CHECK(upstream_buggy_x86_signed_lt_mask(UINT32_C(0x80000000), two_r) == UINT32_C(0xFFFFFFFF),
              "upstream signed setl falsely accepts 0x80000000 < 2*R_BITS");

        CHECK(safe_bike_u32_lt_mask(SAFE_BIKE_IDX_INVALID, two_r) == UINT32_C(0),
              "safe_bike_u32_lt_mask rejects IDX_INVALID_VAL < 2*R_BITS");
        CHECK(safe_bike_u32_lt_mask(UINT32_C(0x80000000), two_r) == UINT32_C(0),
              "safe_bike_u32_lt_mask rejects 0x80000000 < 2*R_BITS");
        CHECK(safe_bike_u32_lt_mask(two_r - 1U, two_r) == UINT32_C(0xFFFFFFFF),
              "safe_bike_u32_lt_mask accepts (2*R_BITS - 1) < 2*R_BITS");
        CHECK(safe_bike_u32_lt_mask(two_r, two_r) == UINT32_C(0),
              "safe_bike_u32_lt_mask rejects 2*R_BITS < 2*R_BITS");
    }

    /* 2. Full Cartesian matrix across all unsigned 32-bit boundary values. */
    for (i = 0U; i < sizeof(vals) / sizeof(vals[0]); i++) {
        for (j = 0U; j < sizeof(vals) / sizeof(vals[0]); j++) {
            uint32_t expected = (vals[i] < vals[j]) ? UINT32_C(0xFFFFFFFF) : UINT32_C(0);
            uint32_t got = safe_bike_u32_lt_mask(vals[i], vals[j]);
            CHECK(got == expected, "safe_bike_u32_lt_mask Cartesian unsigned boundary");
        }
    }
}

/* =========================================================================
 * 3. FO Implicit-Rejection & Trailing-Bit Canonicality Regression Test
 * ========================================================================= */

static void test_fo_implicit_rejection_and_canonicality(void) {
    static const struct {
        uint32_t r_bits;
        size_t r_bytes;
        uint8_t valid_mask;
        unsigned unused_bits;
    } params[3] = {
        { SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_R_BYTES, SAFE_BIKE_L1_LAST_BYTE_MASK, 5U },
        { SAFE_BIKE_L3_R_BITS, SAFE_BIKE_L3_R_BYTES, SAFE_BIKE_L3_LAST_BYTE_MASK, 5U },
        { SAFE_BIKE_L5_R_BITS, SAFE_BIKE_L5_R_BYTES, SAFE_BIKE_L5_LAST_BYTE_MASK, 3U }
    };

    uint8_t pk[SAFE_BIKE_MAX_R_BYTES];
    uint8_t c0_honest[SAFE_BIKE_MAX_R_BYTES];
    uint8_t c0_wire[SAFE_BIKE_MAX_R_BYTES];
    uint8_t c0_masked[SAFE_BIKE_MAX_R_BYTES];
    uint8_t e_honest[2U * SAFE_BIKE_MAX_R_BYTES];
    uint8_t e_tamper[2U * SAFE_BIKE_MAX_R_BYTES];
    uint8_t m_prime[SAFE_BIKE_M_BYTES];
    uint8_t sigma[SAFE_BIKE_M_BYTES];
    uint8_t m_selected[SAFE_BIKE_M_BYTES];
    size_t p;

    for (p = 0U; p < 3U; p++) {
        uint32_t r_bits = params[p].r_bits;
        size_t r_bytes = params[p].r_bytes;
        size_t e_bytes = 2U * r_bytes;
        uint8_t valid_mask = params[p].valid_mask;
        unsigned valid_bits = 8U - params[p].unused_bits;
        uint32_t b_val;
        unsigned j;
        uint8_t seed[32];

        memset(seed, (int)(0x50U + p), sizeof(seed));
        safe_bike_shake256(pk, r_bytes, seed, sizeof(seed));
        pk[r_bytes - 1U] &= valid_mask;

        /* Exhaustive check of all 256 last-byte patterns on pk. */
        for (b_val = 0U; b_val < 256U; b_val++) {
            uint32_t expected = ((b_val & (~(uint32_t)valid_mask & 0xFFU)) == 0U)
                                ? UINT32_C(0xFFFFFFFF)
                                : UINT32_C(0);
            pk[r_bytes - 1U] = (uint8_t)b_val;
            CHECK(safe_bike_check_pk_canonical(pk, r_bits) == expected,
                  "safe_bike_check_pk_canonical exhaustive last byte");
        }

        /* Prepare honest c0, e = (e0, e1), m', and implicit-rejection sigma. */
        seed[0] ^= 0xA5U;
        safe_bike_shake256(c0_honest, r_bytes, seed, sizeof(seed));
        safe_bike_mask_r_poly(c0_honest, r_bits);
        CHECK(safe_bike_check_pk_canonical(c0_honest, r_bits) == UINT32_C(0xFFFFFFFF),
              "masked honest c0 is canonical");

        seed[0] ^= 0x3CU;
        safe_bike_shake256(e_honest, e_bytes, seed, sizeof(seed));
        safe_bike_mask_r_poly(e_honest, r_bits);
        safe_bike_mask_r_poly(e_honest + r_bytes, r_bits);

        for (j = 0U; j < SAFE_BIKE_M_BYTES; j++) {
            m_prime[j] = (uint8_t)(0x11U + j + p);
            sigma[j] = (uint8_t)(0xE0U ^ j ^ p);
        }

        /* Positive test: honest canonical (c0, e) must accept and select m_prime. */
        {
            uint32_t ok = safe_bike_fo_verify_ct(
                c0_honest, c0_honest, r_bits, e_honest, e_honest, e_bytes
            );
            CHECK(ok == UINT32_C(0xFFFFFFFF), "honest FO verify accepts");
            safe_bike_fo_select_message(m_selected, m_prime, sigma, SAFE_BIKE_M_BYTES, ok);
            CHECK(memcmp(m_selected, m_prime, SAFE_BIKE_M_BYTES) == 0,
                  "honest FO select picks m_prime");
        }

        /*
         * Negative Test A: Ring-equivalent non-canonical FO bypass mutation
         *   c0' = c0 ^ X^j ^ X^(r + j) for every j in 0 .. unused_bits - 1.
         * Upstream BGF decoder recovers the identical e_dec == e_honest (200/200
         * bypass!). safe_bike_fo_verify_ct must trigger implicit rejection 100%!
         */
        for (j = 0U; j < params[p].unused_bits; j++) {
            uint32_t ok;
            memcpy(c0_wire, c0_honest, r_bytes);
            c0_wire[0] ^= (uint8_t)(1U << j);
            c0_wire[r_bytes - 1U] ^= (uint8_t)(1U << (valid_bits + j));

            /* Verify safe_bike_mask_r_poly strips the dirty high bit for syndrome input. */
            memcpy(c0_masked, c0_wire, r_bytes);
            safe_bike_mask_r_poly(c0_masked, r_bits);
            CHECK(safe_bike_check_pk_canonical(c0_masked, r_bits) == UINT32_C(0xFFFFFFFF),
                  "safe_bike_mask_r_poly strips dirty high bit");

            /* Even with e_dec == e_honest, FO verification rejects c0_wire! */
            ok = safe_bike_fo_verify_ct(
                c0_wire, c0_honest, r_bits, e_honest, e_honest, e_bytes
            );
            CHECK(ok == UINT32_C(0), "ring-equivalent X^j ^ X^(r+j) rejected 100%");
            safe_bike_fo_select_message(m_selected, m_prime, sigma, SAFE_BIKE_M_BYTES, ok);
            CHECK(memcmp(m_selected, sigma, SAFE_BIKE_M_BYTES) == 0,
                  "ring-equivalent mutation triggers implicit rejection sigma");
        }

        /*
         * Negative Test B: Every non-zero dirty high-bit combination in last byte
         * (0x08..0xF8 for L1/L3, 0x20..0xE0 for L5) even when low bits match c0_honest!
         */
        for (b_val = 1U; b_val < (1U << params[p].unused_bits); b_val++) {
            uint32_t ok;
            memcpy(c0_wire, c0_honest, r_bytes);
            c0_wire[r_bytes - 1U] ^= (uint8_t)(b_val << valid_bits);
            ok = safe_bike_fo_verify_ct(
                c0_wire, c0_honest, r_bits, e_honest, e_honest, e_bytes
            );
            CHECK(ok == UINT32_C(0), "dirty trailing high bits rejected 100%");
            safe_bike_fo_select_message(m_selected, m_prime, sigma, SAFE_BIKE_M_BYTES, ok);
            CHECK(memcmp(m_selected, sigma, SAFE_BIKE_M_BYTES) == 0,
                  "dirty trailing high bits select sigma");
        }

        /* Negative Test C: Canonical in-range c0 bit flip with matching e. */
        memcpy(c0_wire, c0_honest, r_bytes);
        c0_wire[r_bytes >> 1U] ^= 0x01U;
        CHECK(safe_bike_fo_verify_ct(
                  c0_wire, c0_honest, r_bits, e_honest, e_honest, e_bytes) == UINT32_C(0),
              "in-range c0 mismatch rejected");

        /* Negative Test D: Matching c0 with 1-bit mismatch in decoded error vector e. */
        memcpy(e_tamper, e_honest, e_bytes);
        e_tamper[e_bytes - 2U] ^= 0x04U;
        CHECK(safe_bike_fo_verify_ct(
                  c0_honest, c0_honest, r_bits, e_tamper, e_honest, e_bytes) == UINT32_C(0),
              "e_dec != H(m') mismatch rejected");
    }
}

/* =========================================================================
 * 4. Official Round-4 BIKE KAT Parity (LE + Big-Endian s390x), ct192 Weight &
 *    Bounds Invariance, and Full D*4 / T*4 / Scatter-Scratch Canary Zeroization
 * ========================================================================= */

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

static void assert_distinct_and_bounded(
    const uint32_t *wlist,
    size_t count,
    uint32_t bound
) {
    size_t i, j;
    for (i = 0U; i < count; i++) {
        CHECK(wlist[i] < bound, "sampled index < bound");
        for (j = i + 1U; j < count; j++) {
            CHECK(wlist[i] != wlist[j], "sampled indices strictly distinct");
        }
    }
}

static void test_fisher_yates_kats_ct192_and_zeroization(void) {
    /*
     * Official Round-4 BIKE_L1.kat, BIKE_L3.kat, and BIKE_L5.kat count = 0
     * derived seeds (sk seed[0] and encaps m = seed[0]) and reference
     * index/polynomial digests.
     */
    static const uint8_t kat_sk_seed0[32] = {
        0x7C, 0x99, 0x35, 0xA0, 0xB0, 0x76, 0x94, 0xAA,
        0x0C, 0x6D, 0x10, 0xE4, 0xDB, 0x6B, 0x1A, 0xDD,
        0x2F, 0xD8, 0x1A, 0x25, 0xCC, 0xB1, 0x48, 0x03,
        0x2D, 0xCD, 0x73, 0x99, 0x36, 0x73, 0x7F, 0x2D
    };
    static const uint8_t kat_m_seed[32] = {
        0xEB, 0x4A, 0x7C, 0x66, 0xEF, 0x4E, 0xBA, 0x2D,
        0xDB, 0x38, 0xC8, 0x8D, 0x8B, 0xC7, 0x06, 0xB1,
        0xD6, 0x39, 0x00, 0x21, 0x98, 0x17, 0x2A, 0x7B,
        0x19, 0x42, 0xEC, 0xA8, 0xF6, 0xC0, 0x01, 0xBA
    };

    static const struct {
        uint32_t r_bits;
        size_t r_bytes;
        uint32_t d;
        uint32_t t;
        uint32_t w0_head[4];
        uint32_t w0_tail[4];
        uint32_t w1_head[4];
        uint32_t w1_tail[4];
        uint8_t h_shake16[16];
        uint8_t e_shake16[16];
    } kats[3] = {
        {
            SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_R_BYTES, SAFE_BIKE_L1_D, SAFE_BIKE_L1_T,
            { 105U, 2323U, 8563U, 10527U }, { 2733U, 6739U, 3084U, 925U },
            { 9181U, 1648U, 885U, 4681U },  { 6627U, 11781U, 7249U, 6431U },
            { 0x0A, 0xC6, 0x8E, 0xCB, 0x83, 0x6B, 0x38, 0x97,
              0x71, 0x76, 0xAA, 0x83, 0x40, 0x6F, 0xA0, 0xDB },
            { 0x8C, 0xE9, 0xDE, 0x4D, 0xD5, 0xE2, 0xE1, 0xCF,
              0x14, 0x47, 0x0A, 0x80, 0xAD, 0x0D, 0x55, 0xA6 }
        },
        {
            SAFE_BIKE_L3_R_BITS, SAFE_BIKE_L3_R_BYTES, SAFE_BIKE_L3_D, SAFE_BIKE_L3_T,
            { 23569U, 24629U, 20261U, 3057U }, { 5441U, 13470U, 6144U, 1817U },
            { 10661U, 21363U, 7818U, 21864U }, { 2245U, 7207U, 23287U, 5330U },
            { 0xE3, 0x88, 0xB1, 0x56, 0x7F, 0x7C, 0x7A, 0x55,
              0xE7, 0xF3, 0x2D, 0x1F, 0xDA, 0x41, 0x20, 0x1B },
            { 0xA8, 0x7D, 0x03, 0x7C, 0xC2, 0x87, 0xC0, 0x75,
              0xEE, 0x4D, 0x27, 0x1D, 0x20, 0xFF, 0xEB, 0xD9 }
        },
        {
            SAFE_BIKE_L5_R_BITS, SAFE_BIKE_L5_R_BYTES, SAFE_BIKE_L5_D, SAFE_BIKE_L5_T,
            { 37366U, 17343U, 12206U, 21586U }, { 9017U, 22367U, 10184U, 2988U },
            { 38159U, 35453U, 29865U, 37043U }, { 5591U, 3062U, 15643U, 38256U },
            { 0x41, 0x74, 0x48, 0xFC, 0x1C, 0xCD, 0x71, 0x3D,
              0x96, 0xCD, 0x88, 0x78, 0xEA, 0xA9, 0x78, 0xB9 },
            { 0x1B, 0x8A, 0xF9, 0xF7, 0x66, 0xC9, 0x70, 0xBA,
              0xF2, 0x61, 0xAE, 0x7E, 0x3D, 0x84, 0x22, 0xFD }
        }
    };

    uint8_t pair_poly[2U * SAFE_BIKE_MAX_R_BYTES];
    uint32_t w0[SAFE_BIKE_MAX_D];
    uint32_t w1[SAFE_BIKE_MAX_D];
    uint8_t digest16[16];
    safe_bike_sample_ws_t ws;
    size_t k, i;

    for (k = 0U; k < 3U; k++) {
        uint32_t r_bits = kats[k].r_bits;
        size_t r_bytes = kats[k].r_bytes;
        uint32_t d = kats[k].d;
        uint32_t t = kats[k].t;

        /*
         * A. Official Round-4 KAT verification + canary zeroization check for SK.
         * Pre-fill workspace with 0xA5 canary bytes to verify all D*4 bytes of
         * ws.wlist (not merely sizeof(*wlist) == 4!), pos_qw, pos_bit,
         * shake_state, and prf_stream are wiped!
         */
        memset(&ws, 0xA5, sizeof(ws));
        CHECK(safe_bike_generate_sk_kat_ws(
                  pair_poly, pair_poly + r_bytes, w0, w1,
                  r_bits, d, kat_sk_seed0, &ws) == 0,
              "safe_bike_generate_sk_kat_ws rc == 0");

        for (i = 0U; i < 4U; i++) {
            CHECK(w0[i] == kats[k].w0_head[i], "official KAT w0 head match");
            CHECK(w0[d - 4U + i] == kats[k].w0_tail[i], "official KAT w0 tail match");
            CHECK(w1[i] == kats[k].w1_head[i], "official KAT w1 head match");
            CHECK(w1[d - 4U + i] == kats[k].w1_tail[i], "official KAT w1 tail match");
        }
        assert_distinct_and_bounded(w0, d, r_bits);
        assert_distinct_and_bounded(w1, d, r_bits);
        CHECK(popcount_bytes(pair_poly, r_bytes) == (size_t)d, "h0 weight == D");
        CHECK(popcount_bytes(pair_poly + r_bytes, r_bytes) == (size_t)d, "h1 weight == D");

        safe_bike_shake256(digest16, sizeof(digest16), pair_poly, 2U * r_bytes);
        CHECK(memcmp(digest16, kats[k].h_shake16, sizeof(digest16)) == 0,
              "official Round-4 BIKE h0||h1 KAT digest match (LE & BE s390x)");

        assert_all_zero(ws.wlist, (size_t)d * sizeof(uint32_t), "sk kat ws.wlist D*4");
        assert_all_zero(ws.pos_qw, (size_t)d * sizeof(uint32_t), "sk kat ws.pos_qw");
        assert_all_zero(ws.pos_bit, (size_t)d * sizeof(uint64_t), "sk kat ws.pos_bit");
        assert_all_zero(ws.shake_state, sizeof(ws.shake_state), "sk kat ws.shake_state");
        assert_all_zero(ws.prf_stream, (size_t)d * 8U, "sk kat ws.prf_stream");

        /*
         * B. Official Round-4 KAT verification + canary zeroization check for
         *    ephemeral error vector e = (e0, e1) = H(m), verifying all T*4 bytes
         *    of ws.wlist are wiped!
         */
        memset(&ws, 0x5A, sizeof(ws));
        CHECK(safe_bike_generate_error_vector_kat_ws(
                  pair_poly, pair_poly + r_bytes, r_bits, t, kat_m_seed, &ws) == 0,
              "safe_bike_generate_error_vector_kat_ws rc == 0");

        CHECK(safe_bike_check_pk_canonical(pair_poly, r_bits) == UINT32_C(0xFFFFFFFF),
              "e0 canonical trailing bits");
        CHECK(safe_bike_check_pk_canonical(pair_poly + r_bytes, r_bits) == UINT32_C(0xFFFFFFFF),
              "e1 canonical trailing bits");
        CHECK(popcount_bytes(pair_poly, 2U * r_bytes) == (size_t)t,
              "joint error weight popcount(e0) + popcount(e1) == T");

        safe_bike_shake256(digest16, sizeof(digest16), pair_poly, 2U * r_bytes);
        CHECK(memcmp(digest16, kats[k].e_shake16, sizeof(digest16)) == 0,
              "official Round-4 BIKE e0||e1 KAT digest match (LE & BE s390x)");

        assert_all_zero(ws.wlist, (size_t)t * sizeof(uint32_t), "err kat ws.wlist T*4");
        assert_all_zero(ws.pos_qw, (size_t)t * sizeof(uint32_t), "err kat ws.pos_qw");
        assert_all_zero(ws.pos_bit, (size_t)t * sizeof(uint64_t), "err kat ws.pos_bit");
        assert_all_zero(ws.shake_state, sizeof(ws.shake_state), "err kat ws.shake_state");
        assert_all_zero(ws.prf_stream, (size_t)t * 4U, "err kat ws.prf_stream");

        /*
         * C. 192-bit zero-bias, zero-rejection constant-time Fisher-Yates (ct192)
         *    across multiple seeds: verify exact weights D and T, bounds,
         *    canonicality, and full D*4 / T*4 zeroization.
         */
        for (i = 0U; i < 16U; i++) {
            uint8_t trial_seed[32];
            memset(trial_seed, (int)(0x90U + k * 16U + i), sizeof(trial_seed));

            memset(&ws, 0xCC, sizeof(ws));
            CHECK(safe_bike_generate_sk_ct192_ws(
                      pair_poly, pair_poly + r_bytes, w0, w1,
                      r_bits, d, trial_seed, &ws) == 0,
                  "safe_bike_generate_sk_ct192_ws rc == 0");
            assert_distinct_and_bounded(w0, d, r_bits);
            assert_distinct_and_bounded(w1, d, r_bits);
            CHECK(popcount_bytes(pair_poly, r_bytes) == (size_t)d, "ct192 h0 weight == D");
            CHECK(popcount_bytes(pair_poly + r_bytes, r_bytes) == (size_t)d, "ct192 h1 weight == D");
            assert_all_zero(ws.wlist, (size_t)d * sizeof(uint32_t), "sk ct192 ws.wlist D*4");
            assert_all_zero(ws.pos_qw, (size_t)d * sizeof(uint32_t), "sk ct192 ws.pos_qw");
            assert_all_zero(ws.pos_bit, (size_t)d * sizeof(uint64_t), "sk ct192 ws.pos_bit");
            assert_all_zero(ws.prf_stream, 48U * (size_t)d, "sk ct192 ws.prf_stream");

            memset(&ws, 0x33, sizeof(ws));
            CHECK(safe_bike_generate_error_vector_ct192_ws(
                      pair_poly, pair_poly + r_bytes, r_bits, t, trial_seed, &ws) == 0,
                  "safe_bike_generate_error_vector_ct192_ws rc == 0");
            CHECK(safe_bike_check_pk_canonical(pair_poly, r_bits) == UINT32_C(0xFFFFFFFF),
                  "ct192 e0 canonical");
            CHECK(safe_bike_check_pk_canonical(pair_poly + r_bytes, r_bits) == UINT32_C(0xFFFFFFFF),
                  "ct192 e1 canonical");
            CHECK(popcount_bytes(pair_poly, 2U * r_bytes) == (size_t)t,
                  "ct192 joint error weight == T");
            assert_all_zero(ws.wlist, (size_t)t * sizeof(uint32_t), "err ct192 ws.wlist T*4");
            assert_all_zero(ws.pos_qw, (size_t)t * sizeof(uint32_t), "err ct192 ws.pos_qw");
            assert_all_zero(ws.pos_bit, (size_t)t * sizeof(uint64_t), "err ct192 ws.pos_bit");
            assert_all_zero(ws.prf_stream, 24U * (size_t)t, "err ct192 ws.prf_stream");
        }
    }

    /* Also exercise non-ws stack-allocated wrappers directly. */
    CHECK(safe_bike_generate_sk_kat(
              pair_poly, pair_poly + SAFE_BIKE_L1_R_BYTES, w0, w1,
              SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_D, kat_sk_seed0) == 0,
          "safe_bike_generate_sk_kat wrapper");
    CHECK(safe_bike_generate_error_vector_kat(
              pair_poly, pair_poly + SAFE_BIKE_L1_R_BYTES,
              SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_T, kat_m_seed) == 0,
          "safe_bike_generate_error_vector_kat wrapper");
    CHECK(safe_bike_generate_sk_ct192(
              pair_poly, pair_poly + SAFE_BIKE_L1_R_BYTES, w0, w1,
              SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_D, kat_sk_seed0) == 0,
          "safe_bike_generate_sk_ct192 wrapper");
    CHECK(safe_bike_generate_error_vector_ct192(
              pair_poly, pair_poly + SAFE_BIKE_L1_R_BYTES,
              SAFE_BIKE_L1_R_BITS, SAFE_BIKE_L1_T, kat_m_seed) == 0,
          "safe_bike_generate_error_vector_ct192 wrapper");
}

/* =========================================================================
 * 5. Safe OSXSAVE + XGETBV + AVX-512BW/DQ CPUID Detector Verification
 * ========================================================================= */

static void test_cpuid_osxsave_and_avx512_safety(void) {
    const uint32_t l1_full = (UINT32_C(1) << 1U) |   /* PCLMULQDQ */
                             (UINT32_C(1) << 19U) |  /* SSE4.1 */
                             (UINT32_C(1) << 27U) |  /* OSXSAVE */
                             (UINT32_C(1) << 28U);   /* AVX */
    const uint32_t l7_knl = (UINT32_C(1) << 5U) |    /* AVX2 */
                            (UINT32_C(1) << 16U);    /* AVX512F only (Knights Landing!) */
    const uint32_t l7_full = (UINT32_C(1) << 5U) |   /* AVX2 */
                             (UINT32_C(1) << 16U) |  /* AVX512F */
                             (UINT32_C(1) << 17U) |  /* AVX512DQ */
                             (UINT32_C(1) << 30U) |  /* AVX512BW */
                             (UINT32_C(1) << 31U);   /* AVX512VL */
    const uint32_t l7_ecx_vpclmul = (UINT32_C(1) << 10U);

    uint32_t live0 = safe_bike_detect_isa();
    uint32_t live1 = safe_bike_detect_isa();
    CHECK((live0 & SAFE_BIKE_ISA_PORTABLE) != 0U, "PORTABLE always set");
    CHECK(live0 == live1, "safe_bike_detect_isa idempotent");

    /* 1. Knights Landing (AVX512F=1, BW/DQ=0) must NOT enable AVX-512! */
    CHECK((safe_bike_eval_x86_isa_leaves(7U, l1_full, UINT64_C(0xE7), l7_knl, l7_ecx_vpclmul) &
           (SAFE_BIKE_ISA_AVX512 | SAFE_BIKE_ISA_VPCLMUL)) == 0U,
          "Knights Landing without AVX512BW/DQ disables AVX512");

    /* 2. Hypervisor with AVX-512 masked out of XCR0 (XCR0 = 0x06) enables AVX2, NOT AVX512! */
    {
        uint32_t hv = safe_bike_eval_x86_isa_leaves(
            7U, l1_full, UINT64_C(0x06), l7_full, l7_ecx_vpclmul
        );
        CHECK((hv & SAFE_BIKE_ISA_AVX2) != 0U, "hypervisor XCR0=0x06 keeps AVX2");
        CHECK((hv & (SAFE_BIKE_ISA_AVX512 | SAFE_BIKE_ISA_VPCLMUL)) == 0U,
              "hypervisor XCR0=0x06 disables AVX512 & VPCLMUL");
    }

    /* 3. OSXSAVE = 0 disables both AVX2 and AVX512 even if leaf 7 bits are set! */
    {
        uint32_t no_osx = safe_bike_eval_x86_isa_leaves(
            7U, l1_full & ~(UINT32_C(1) << 27U), UINT64_C(0xE7), l7_full, l7_ecx_vpclmul
        );
        CHECK((no_osx & (SAFE_BIKE_ISA_AVX2 | SAFE_BIKE_ISA_AVX512 | SAFE_BIKE_ISA_VPCLMUL)) == 0U,
              "OSXSAVE=0 disables AVX2/AVX512");
        CHECK((no_osx & SAFE_BIKE_ISA_PCLMUL) != 0U, "OSXSAVE=0 keeps SSE4.1+PCLMUL");
    }

    /* 4. Full Ice Lake / Zen 4 leaf set enables all tiers. */
    {
        uint32_t full = safe_bike_eval_x86_isa_leaves(
            7U, l1_full, UINT64_C(0xE7), l7_full, l7_ecx_vpclmul
        );
        CHECK((full & SAFE_BIKE_ISA_AVX512) != 0U &&
              (full & SAFE_BIKE_ISA_VPCLMUL) != 0U &&
              (full & SAFE_BIKE_ISA_AVX2) != 0U,
              "full AVX-512F/DQ/BW/VL + XCR0=0xE7 enables AVX512 + VPCLMUL");
    }
}

int main(void) {
    test_ksqr_all_itoh_tsujii_steps();
    test_u32_lt_mask_unsigned_boundaries();
    test_fo_implicit_rejection_and_canonicality();
    test_fisher_yates_kats_ct192_and_zeroization();
    test_cpuid_osxsave_and_avx512_safety();
    printf("PASS: safe_bike (k_sqr 0-DIV, u32_lt unsigned borrow, FO canonicality, Round-4 KATs, ct192, zeroize, CPUID)\n");
    return 0;
}
