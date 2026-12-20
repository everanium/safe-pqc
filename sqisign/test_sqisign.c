/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Self-contained ISO C99 Known Answer Test (KAT), algebraic invariant, signed
 * rounding boundary, Cornacchia prime decomposition, Theorem 2.1 quaternion
 * norm coprimality, and stack-zeroization verification suite for safe_sqisign.
 */

#include "safe_sqisign.h"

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

static int ibz_eq(const safe_sqisign_ibz_t *a, const safe_sqisign_ibz_t *b) {
    return safe_sqisign_ibz_cmp_ct(a, b) == 0;
}

static void rand_ibz_nonneg(splitmix64_t *rng, safe_sqisign_ibz_t *out, int mag_bits) {
    int b = mag_bits;
    int nwords;
    int i;
    uint64_t raw[SAFE_SQISIGN_NLIMBS];

    if (b <= 0) {
        safe_sqisign_ibz_init(out);
        return;
    }
    if (b >= SAFE_SQISIGN_MAX_BITS) {
        b = SAFE_SQISIGN_MAX_BITS - 1;
    }
    nwords = (int)(((unsigned)b + 63U) >> 6U);
    for (i = 0; i < nwords; i++) {
        raw[i] = splitmix64_next(rng);
    }
    {
        int top_bits = b - 64 * (nwords - 1);
        if (top_bits < 64) {
            raw[nwords - 1] &= (UINT64_C(1) << (unsigned)top_bits) - UINT64_C(1);
        }
    }
    safe_sqisign_ibz_copy_bits_ct(out, raw, b);
}

static void rand_ibz_signed(splitmix64_t *rng, safe_sqisign_ibz_t *out, int bitlen) {
    int b = (bitlen < 2) ? 2 : bitlen;
    if (b > SAFE_SQISIGN_MAX_BITS) {
        b = SAFE_SQISIGN_MAX_BITS;
    }
    rand_ibz_nonneg(rng, out, b - 1);
    safe_sqisign_ibz_set_bound_ct(out, b);
    if ((splitmix64_next(rng) & UINT64_C(1)) != UINT64_C(0)) {
        safe_sqisign_ibz_neg_ct(out, out);
    }
}

static void rand_ibz_odd_positive(splitmix64_t *rng, safe_sqisign_ibz_t *out, int mag_bits) {
    int b = (mag_bits < 2) ? 2 : mag_bits;
    rand_ibz_nonneg(rng, out, b);
    out->limbs[0] |= UINT64_C(1);
}

/* Overflow-safe binary double-and-add (a * b) mod m matching mp_test_utils.c. */
static void ibz_mulmod_ref(
    safe_sqisign_ibz_t *res,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b,
    const safe_sqisign_ibz_t *m
) {
    safe_sqisign_ibz_t aa;
    safe_sqisign_ibz_t bb;
    safe_sqisign_ibz_t r;
    int bits;
    int i;

    safe_sqisign_ibz_mod_ct(&aa, a, m);
    safe_sqisign_ibz_mod_ct(&bb, b, m);
    safe_sqisign_ibz_init(&r);
    safe_sqisign_ibz_set_bound_ct(&r, m->bitlen);
    bits = safe_sqisign_ibz_bitsize_ct(&bb);

    for (i = bits - 1; i >= 0; i--) {
        int word = i >> 6;
        uint32_t bitpos = (uint32_t)i & 63U;
        safe_sqisign_ibz_add_ct(&r, &r, &r);
        if (safe_sqisign_ibz_cmp_ct(&r, m) >= 0) {
            safe_sqisign_ibz_sub_ct(&r, &r, m);
        }
        safe_sqisign_ibz_set_bound_ct(&r, m->bitlen);

        if (((bb.limbs[word] >> bitpos) & UINT64_C(1)) != UINT64_C(0)) {
            safe_sqisign_ibz_add_ct(&r, &r, &aa);
            if (safe_sqisign_ibz_cmp_ct(&r, m) >= 0) {
                safe_sqisign_ibz_sub_ct(&r, &r, m);
            }
            safe_sqisign_ibz_set_bound_ct(&r, m->bitlen);
        }
    }
    safe_sqisign_ibz_copy(res, &r);
}

/* Upstream test primes from src/mp/ref/lvlx/test/mp_test_utils.c (RADIX=64). */
static const safe_sqisign_ibz_t test_p10 = {
    11, { UINT64_C(0x377) }
};
static const safe_sqisign_ibz_t test_p60 = {
    61, { UINT64_C(0x0b362a443c0a9ae3) }
};
static const safe_sqisign_ibz_t test_p110 = {
    111, { UINT64_C(0x089c5148979187c9), UINT64_C(0x00002ba671f04d8b) }
};
static const safe_sqisign_ibz_t test_p260 = {
    261,
    {
        UINT64_C(0xf1d2add14913cc21),
        UINT64_C(0xc6a72aeaa3fb81eb),
        UINT64_C(0xc9d0a74b20c0361a),
        UINT64_C(0x0a1d5ef8f808ae9c),
        UINT64_C(0x0000000000000008)
    }
};
static const safe_sqisign_ibz_t test_p390 = {
    391,
    {
        UINT64_C(0x90c8418c1c184d2d),
        UINT64_C(0xc0f3dcf2912bb38f),
        UINT64_C(0x135a46106baa9a7e),
        UINT64_C(0x1bc59a07acd3ae70),
        UINT64_C(0xb4a4e34edbd15e9d),
        UINT64_C(0x2af33cde8ec2d65c),
        UINT64_C(0x000000000000003b)
    }
};
static const safe_sqisign_ibz_t test_p520 = {
    521,
    {
        UINT64_C(0xac0d2453db4ed99f),
        UINT64_C(0x9048300efd14b337),
        UINT64_C(0xf892f56ea03bd914),
        UINT64_C(0x27166e06c04a8f21),
        UINT64_C(0xe58c2dca07e16e1d),
        UINT64_C(0xa5e4d27ceddbe963),
        UINT64_C(0x4c20fa061736ce49),
        UINT64_C(0xb1c0beadee04fc16),
        UINT64_C(0x00000000000000af)
    }
};
static const safe_sqisign_ibz_t test_p957 = {
    958,
    {
        UINT64_C(0xb9b491d583ef419d), UINT64_C(0x8bf5d8c53535a511),
        UINT64_C(0x6f4ba765d3a816cd), UINT64_C(0x10a19e0fc0969c6b),
        UINT64_C(0x25b21afafc1865aa), UINT64_C(0x77a65575ed9a11ea),
        UINT64_C(0x6e40b111839718d8), UINT64_C(0x5c479c648b5c0a32),
        UINT64_C(0x37dfecc0b988d366), UINT64_C(0xb34f811572e1cd10),
        UINT64_C(0x60348d257a12f75f), UINT64_C(0x431bb154075e9d48),
        UINT64_C(0xc2758fe3f4fba1eb), UINT64_C(0x23b1bacca1e28148),
        UINT64_C(0x1f8ca92c7f4d186e)
    }
};

static const safe_sqisign_ibz_t *const upstream_test_primes[7] = {
    &test_p10, &test_p60, &test_p110, &test_p260, &test_p390, &test_p520, &test_p957
};

/* =========================================================================
 * 1. Foundational Helpers, Shifts, Two-Adic, Bitsize, To-Digits, Regressions
 * ========================================================================= */

static void test_foundational_and_regressions(void) {
    splitmix64_t rng = { UINT64_C(0x243f6a8885a308d3) };
    unsigned i;

    for (i = 0U; i < 200U; i++) {
        int32_t v = (int32_t)(splitmix64_next(&rng) & UINT64_C(0xffffff)) - ((1 << 23) - 1);
        int bitlen = 2 + (int)((i * (unsigned)(SAFE_SQISIGN_MAX_BITS - 12)) >> 8U);
        safe_sqisign_ibz_t a;
        safe_sqisign_ibz_t b;
        safe_sqisign_ibz_t pre_a;
        safe_sqisign_ibz_t pre_b;

        safe_sqisign_ibz_set(&a, v, 24);
        CHECK(safe_sqisign_ibz_cmp_int32_ct(&a, v) == 0, "ibz_set/cmp_int32");
        CHECK(safe_sqisign_ibz_get(&a) == v, "ibz_get(v)");

        rand_ibz_signed(&rng, &a, bitlen);
        safe_sqisign_ibz_copy(&b, &a);
        CHECK(ibz_eq(&a, &b), "ibz_copy");

        safe_sqisign_ibz_set_bound_ct(&b, bitlen + 10);
        CHECK(ibz_eq(&a, &b), "set_bound_ct grow");
        safe_sqisign_ibz_set_bound_ct(&b, bitlen);
        CHECK(ibz_eq(&a, &b), "set_bound_ct shrink");

        a.limbs[0] ^= UINT64_C(1);
        CHECK(!ibz_eq(&a, &b), "ibz_copy no alias");
        safe_sqisign_ibz_copy(&pre_a, &a);
        safe_sqisign_ibz_copy(&pre_b, &b);
        safe_sqisign_ibz_swap(&a, &b);
        CHECK(ibz_eq(&a, &pre_b) && ibz_eq(&b, &pre_a), "ibz_swap");
    }

    /* Shifts, mod2exp, and two-adic valuation across multi-limb bounds. */
    for (i = 0U; i < 128U; i++) {
        int bitlen = 4 + (int)(i * 8U);
        uint32_t e = (uint32_t)(splitmix64_next(&rng) & UINT64_C(127));
        safe_sqisign_ibz_t a;
        safe_sqisign_ibz_t ov_a;
        safe_sqisign_ibz_t sh;
        safe_sqisign_ibz_t back;
        safe_sqisign_ibz_t hi;
        safe_sqisign_ibz_t recon;
        safe_sqisign_ibz_t m2e;

        if (bitlen + 130 >= SAFE_SQISIGN_MAX_BITS) {
            bitlen = SAFE_SQISIGN_MAX_BITS - 135;
        }
        rand_ibz_nonneg(&rng, &a, bitlen);
        safe_sqisign_ibz_copy(&ov_a, &a);
        safe_sqisign_ibz_set_bound_ct(&ov_a, SAFE_SQISIGN_MAX_BITS);

        safe_sqisign_ibz_mul_2exp_ct(&sh, &a, e);
        safe_sqisign_ibz_div_2exp_ct(&back, &sh, e);
        CHECK(ibz_eq(&back, &a), "(a << e) >> e == a");

        safe_sqisign_ibz_mul_2exp_ct(&back, &ov_a, e);
        CHECK(ibz_eq(&back, &sh), "overflow bound mul_2exp");

        safe_sqisign_ibz_div_2exp_ct(&hi, &a, e);
        safe_sqisign_ibz_mul_2exp_ct(&hi, &hi, e);
        safe_sqisign_ibz_sub_ct(&recon, &a, &hi);
        safe_sqisign_ibz_mod2exp_ct(&m2e, &a, e);
        CHECK(ibz_eq(&recon, &m2e), "mod2exp == a - ((a >> e) << e)");

        a.limbs[0] |= UINT64_C(1);
        safe_sqisign_ibz_mul_2exp_ct(&sh, &a, e);
        CHECK(safe_sqisign_ibz_two_adic_ct(&sh) == (int)e, "two_adic_ct(odd << e) == e");
    }

    CHECK(safe_sqisign_ibz_two_adic_ct(&safe_sqisign_ibz_const_zero) == 0, "two_adic_ct(0) == 0");
    CHECK(safe_sqisign_ibz_bitsize_ct(&safe_sqisign_ibz_const_zero) == 0, "bitsize_ct(0) == 0");
    CHECK(safe_sqisign_ibz_bitsize_ct(&safe_sqisign_ibz_const_one) == 1, "bitsize_ct(1) == 1");
    {
        safe_sqisign_ibz_t neg1;
        safe_sqisign_ibz_t neg2;
        safe_sqisign_ibz_set(&neg1, -1, 4);
        safe_sqisign_ibz_set(&neg2, -2, 4);
        CHECK(safe_sqisign_ibz_bitsize_ct(&neg1) == 1, "bitsize_ct(-1) == 1");
        CHECK(safe_sqisign_ibz_bitsize_ct(&neg2) == 2, "bitsize_ct(-2) == 2");
        CHECK(safe_sqisign_ibz_cmp_int32_ct(&neg1, INT32_MIN) > 0, "cmp_int32(-1, INT32_MIN)");
    }

    /* Upstream test_ibz_regressions + constant-time ibz_to_digits_bounded_ct. */
    {
        safe_sqisign_ibz_t t;
        safe_sqisign_ibz_t five;
        safe_sqisign_digit_t src[2];
        safe_sqisign_digit_t dst[4];

        memset(t.limbs, 0xff, sizeof(t.limbs));
        t.bitlen = SAFE_SQISIGN_MAX_BITS;
        src[0] = UINT64_C(5);
        src[1] = UINT64_C(0);
        safe_sqisign_ibz_copy_bits_ct(&t, src, 64);
        safe_sqisign_ibz_set(&five, 5, 4);
        CHECK(ibz_eq(&t, &five) && safe_sqisign_ibz_is_positive_ct(&t) != 0, "dirty target copy_bits_ct(64)");

        src[0] = UINT64_C(5) | (UINT64_C(1) << 63);
        safe_sqisign_ibz_copy_bits_ct(&t, src, 63);
        CHECK(ibz_eq(&t, &five) && safe_sqisign_ibz_is_positive_ct(&t) != 0, "unaligned sign-bit copy_bits_ct(63)");

        safe_sqisign_ibz_set_bound_ct(&t, SAFE_SQISIGN_MAX_BITS);
        memset(dst, 0xaa, sizeof(dst));
        SAFE_SQISIGN_IBZ_TO_DIGIT_ARRAY_CT(dst, &t);
        CHECK(dst[0] == UINT64_C(5) && dst[1] == UINT64_C(0) &&
              dst[2] == UINT64_C(0) && dst[3] == UINT64_C(0), "to_digit_array_ct under full bound");

        safe_sqisign_ibz_set(&t, 123, 32);
        safe_sqisign_ibz_div_2exp_ct(&five, &t, (uint32_t)SAFE_SQISIGN_MAX_BITS);
        CHECK(safe_sqisign_ibz_is_zero_ct(&five) != 0, "div_2exp by capacity == 0");
        safe_sqisign_ibz_mul_2exp_ct(&five, &t, (uint32_t)SAFE_SQISIGN_MAX_BITS);
        CHECK(safe_sqisign_ibz_is_zero_ct(&five) != 0, "mul_2exp by capacity == 0");

        /* Full 64-bit signed ibz_set + unconditional public bitlen preservation. */
        {
            safe_sqisign_ibz_t s64;
            safe_sqisign_ibz_t ref64;

            safe_sqisign_ibz_set(&s64, -8, 4);
            CHECK(safe_sqisign_ibz_is_zero_ct(&s64) != 0 && s64.bitlen == 4,
                  "ibz_set(-2^3, 4) folds to 0 with unconditional bitlen 4");

            safe_sqisign_ibz_set(&s64, INT64_MIN, 64);
            CHECK(safe_sqisign_ibz_is_zero_ct(&s64) != 0 && s64.bitlen == 64,
                  "ibz_set(INT64_MIN, 64) folds to 0 with bitlen 64");

            safe_sqisign_ibz_set(&s64, INT64_MAX, 64);
            safe_sqisign_ibz_set_u64(&ref64, (uint64_t)INT64_MAX, 65);
            CHECK(ibz_eq(&s64, &ref64) && s64.bitlen == 64, "ibz_set(INT64_MAX, 64)");

            safe_sqisign_ibz_set(&s64, INT64_MIN, 65);
            safe_sqisign_ibz_set_u64(&ref64, UINT64_C(1) << 63, 65);
            safe_sqisign_ibz_neg_ct(&ref64, &ref64);
            CHECK(ibz_eq(&s64, &ref64) && s64.bitlen == 65, "ibz_set(INT64_MIN, 65)");

            safe_sqisign_ibz_set(&s64, INT64_C(-0x123456789abcdef0), 192);
            safe_sqisign_ibz_set_u64(&ref64, UINT64_C(0x123456789abcdef0), 192);
            safe_sqisign_ibz_neg_ct(&ref64, &ref64);
            CHECK(ibz_eq(&s64, &ref64) && s64.bitlen == 192, "ibz_set(neg64, 192)");
        }
    }
}

/* =========================================================================
 * 2. Block 1: Rounded Division (All 28 Upstream Vectors + Halfway Ties),
 *    Truncated/Floored Euclidean Division, ModUI, and SplitRank Sieve
 * ========================================================================= */

typedef struct {
    int32_t a;
    int     a_bits;
    int32_t b;
    int     b_bits;
    int32_t expected_q;
} rounded_div_vec_t;

static void test_rounded_div_28_upstream_and_ties(void) {
    /*
     * Exact 26 distinct (a, b) value vectors + 2 aliasing vectors = 28 tests
     * from upstream src/quaternion/ref/lvlx/test/integers.c:38-160, followed
     * by exact halfway .5 tie-toward-zero corner cases across all 4 sign pairs.
     */
    static const rounded_div_vec_t vecs[] = {
        /* Upstream basic tests (4) */
        {   15, 5,   3, 3,   5 },
        {   16, 6,   3, 3,   5 },
        {   17, 6,   3, 3,   6 },
        {   37, 7,   5, 4,   7 },
        /* Upstream sign combinations (8) */
        {  149, 9,  12, 5,  12 },
        {  149, 9, -12, 5, -12 },
        { -149, 9, -12, 5,  12 },
        { -149, 9,  12, 5, -12 },
        {  151, 9,  12, 5,  13 },
        { -151, 9, -12, 5,  13 },
        {  151, 9, -12, 5, -13 },
        { -151, 9,  12, 5, -13 },
        /* Upstream exact divisibles with sign (4) */
        {  144, 9,  12, 5,  12 },
        { -144, 9, -12, 5,  12 },
        {  144, 9, -12, 5, -12 },
        { -144, 9,  12, 5, -12 },
        /* Upstream close-to-zero tests (8) */
        {  -12, 5, -25, 6,   0 },
        {   12, 5,  25, 6,   0 },
        {  -12, 5,  25, 6,   0 },
        {   12, 5, -25, 6,   0 },
        {  -12, 5, -23, 6,   1 },
        {   12, 5,  23, 6,   1 },
        {  -12, 5,  23, 6,  -1 },
        {   12, 5, -23, 6,  -1 },
        /* Exact halfway .5 ties toward zero + zero dividend (10 extra) */
        {    6, 5,  12, 5,   0 },
        {   -6, 5,  12, 5,   0 },
        {    6, 5, -12, 5,   0 },
        {   -6, 5, -12, 5,   0 },
        {  150, 9,  12, 5,  12 },
        { -150, 9,  12, 5, -12 },
        {  150, 9, -12, 5, -12 },
        { -150, 9, -12, 5,  12 },
        {    0, 1,  12, 5,   0 },
        {    0, 1, -12, 5,   0 }
    };
    size_t i;
    safe_sqisign_ibz_t a;
    safe_sqisign_ibz_t b;
    safe_sqisign_ibz_t q;

    for (i = 0U; i < sizeof(vecs) / sizeof(vecs[0]); i++) {
        safe_sqisign_ibz_set(&a, vecs[i].a, vecs[i].a_bits);
        safe_sqisign_ibz_set(&b, vecs[i].b, vecs[i].b_bits);
        safe_sqisign_ibz_rounded_div_ct(&q, &a, &b);
        CHECK(safe_sqisign_ibz_get(&q) == vecs[i].expected_q, "ibz_rounded_div_ct vector");
    }

    /* Upstream aliasing tests 27 & 28: q == a and q == b. */
    safe_sqisign_ibz_set(&a, -151, 9);
    safe_sqisign_ibz_set(&b, 12, 5);
    safe_sqisign_ibz_rounded_div_ct(&a, &a, &b);
    CHECK(safe_sqisign_ibz_get(&a) == -13, "ibz_rounded_div_ct alias q==a");

    safe_sqisign_ibz_set(&a, -151, 9);
    safe_sqisign_ibz_set(&b, 12, 5);
    safe_sqisign_ibz_rounded_div_ct(&b, &a, &b);
    CHECK(safe_sqisign_ibz_get(&b) == -13, "ibz_rounded_div_ct alias q==b");
}

static void test_div_mod_floored_and_splitrank_sieve(void) {
    splitmix64_t rng = { UINT64_C(0x6a09e667f3bcc908) };
    int maxbitlen = (SAFE_SQISIGN_MAX_BITS >> 1) - 2;
    unsigned i;

    /* Corner cases: ±0 / ±b, power-of-two limb boundaries, signed quadrants. */
    {
        int k;
        for (k = 1; k <= 256; k += 63) {
            safe_sqisign_ibz_t p2;
            safe_sqisign_ibz_t d;
            safe_sqisign_ibz_t q;
            safe_sqisign_ibz_t r;
            safe_sqisign_ibz_t recon;

            safe_sqisign_ibz_mul_2exp_ct(&p2, &safe_sqisign_ibz_const_one, (uint32_t)k);
            safe_sqisign_ibz_sub_ct(&p2, &p2, &safe_sqisign_ibz_const_one);
            safe_sqisign_ibz_set(&d, -37, 8);

            safe_sqisign_ibz_divmod_ct(&q, &r, &p2, &d);
            safe_sqisign_ibz_mul_ct(&recon, &q, &d);
            safe_sqisign_ibz_add_ct(&recon, &recon, &r);
            CHECK(ibz_eq(&recon, &p2), "boundary 2^k - 1 divmod");

            safe_sqisign_ibz_divmod_ct(&q, &r, &safe_sqisign_ibz_const_zero, &d);
            CHECK(safe_sqisign_ibz_is_zero_ct(&q) != 0 && safe_sqisign_ibz_is_zero_ct(&r) != 0, "0 / -37 == 0");
        }
    }

    for (i = 0U; i < 200U; i++) {
        int bitlen = 2 + (int)((i * (unsigned)maxbitlen) / 200U);
        safe_sqisign_ibz_t a;
        safe_sqisign_ibz_t b;
        safe_sqisign_ibz_t q;
        safe_sqisign_ibz_t r;
        safe_sqisign_ibz_t qf;
        safe_sqisign_ibz_t rf;
        safe_sqisign_ibz_t recon;
        safe_sqisign_ibz_t absr;
        safe_sqisign_ibz_t absb;
        safe_sqisign_ibz_t diff;
        unsigned long dd;
        unsigned long rr;

        rand_ibz_signed(&rng, &a, bitlen);
        do {
            rand_ibz_signed(&rng, &b, (i & 1U) ? bitlen : (2 + (bitlen >> 1)));
        } while (safe_sqisign_ibz_is_zero_ct(&b) != 0);

        /* Truncated Euclidean division. */
        safe_sqisign_ibz_divmod_ct(&q, &r, &a, &b);
        safe_sqisign_ibz_mul_ct(&recon, &q, &b);
        safe_sqisign_ibz_add_ct(&recon, &recon, &r);
        CHECK(ibz_eq(&recon, &a), "q * b + r == a");

        safe_sqisign_ibz_abs_ct(&absr, &r);
        safe_sqisign_ibz_abs_ct(&absb, &b);
        CHECK(safe_sqisign_ibz_cmp_ct(&absr, &absb) < 0, "|r| < |b|");
        if (safe_sqisign_ibz_is_zero_ct(&r) == 0) {
            CHECK(safe_sqisign_ibz_is_positive_ct(&r) == safe_sqisign_ibz_is_positive_ct(&a), "sgn(r) == sgn(a)");
        }

        /* Floored Euclidean division: qf = floor(a / b), rf same sign as b (or 0). */
        safe_sqisign_ibz_floored_divmod_ct(&qf, &rf, &a, &b);
        safe_sqisign_ibz_mul_ct(&recon, &qf, &b);
        safe_sqisign_ibz_add_ct(&recon, &recon, &rf);
        CHECK(ibz_eq(&recon, &a), "floored qf * b + rf == a");
        safe_sqisign_ibz_abs_ct(&absr, &rf);
        CHECK(safe_sqisign_ibz_cmp_ct(&absr, &absb) < 0, "floored |rf| < |b|");
        if (safe_sqisign_ibz_is_zero_ct(&rf) == 0) {
            CHECK(safe_sqisign_ibz_is_positive_ct(&rf) == safe_sqisign_ibz_is_positive_ct(&b), "sgn(rf) == sgn(b)");
        }

        /* Non-negative modulo ibz_mod_ct & ibz_divides_ct. */
        safe_sqisign_ibz_mod_ct(&r, &a, &b);
        CHECK(safe_sqisign_ibz_is_positive_ct(&r) != 0 && safe_sqisign_ibz_cmp_ct(&r, &absb) < 0, "0 <= mod < |b|");
        safe_sqisign_ibz_sub_ct(&diff, &a, &r);
        CHECK(safe_sqisign_ibz_divides_ct(&diff, &b) != 0, "b | (a - (a mod b))");

        /* Single-word ibz_mod_ui_ct. */
        dd = (unsigned long)(3U + (uint32_t)(splitmix64_next(&rng) & UINT64_C(0xfff)));
        rr = safe_sqisign_ibz_mod_ui_ct(&a, dd);
        CHECK(rr < dd, "mod_ui < d");
        {
            safe_sqisign_ibz_t dz;
            safe_sqisign_ibz_t rz;
            safe_sqisign_ibz_set_u64(&dz, (uint64_t)dd, 65);
            safe_sqisign_ibz_set_u64(&rz, (uint64_t)rr, 65);
            safe_sqisign_ibz_sub_ct(&diff, &a, &rz);
            CHECK(safe_sqisign_ibz_divides_ct(&diff, &dz) != 0, "d | (a - mod_ui(a, d))");
        }
    }

    /* SplitRank 171-prime reciprocal table parity against ct_divmod128by64 + sieve test. */
    {
        unsigned pi;
        safe_sqisign_ibz_t big_n;
        rand_ibz_nonneg(&rng, &big_n, SAFE_SQISIGN_MAX_BITS - 4);
        for (pi = 0U; pi < 171U; pi++) {
            uint32_t r_recip = safe_sqisign_mod_sieve_prime_ct(&big_n, pi);
            /* Recover prime p_pi by testing (p_pi mod p_pi == 0) via known table endpoints or mod_u64. */
            safe_sqisign_ibz_t sub;
            safe_sqisign_ibz_t r_ibz;
            safe_sqisign_ibz_set_u64(&r_ibz, (uint64_t)r_recip, 65);
            safe_sqisign_ibz_sub_ct(&sub, &big_n, &r_ibz);
            CHECK(safe_sqisign_mod_sieve_prime_ct(&sub, pi) == 0U, "SplitRank sieve prime exactness");
        }

        for (pi = 0U; pi < 7U; pi++) {
            CHECK(safe_sqisign_sieve_small_primes_ct(upstream_test_primes[pi], 1021U) == 1,
                  "sieve passes known prime");
        }
        {
            safe_sqisign_ibz_t comp;
            safe_sqisign_ibz_set(&comp, 1019 * 1021, 32);
            CHECK(safe_sqisign_sieve_small_primes_ct(&comp, 1021U) == 0, "sieve rejects 1019*1021");
            safe_sqisign_ibz_set(&comp, 509, 16);
            CHECK(safe_sqisign_sieve_small_primes_ct(&comp, 1021U) == 1, "sieve keeps small prime 509 itself");
        }
    }
}

/* =========================================================================
 * 3. Block 2: Constant-Time ibz_sqrt_floor_ct and 4D Bounding Parallelogram
 * ========================================================================= */

static void check_sqrt_floor_one(const safe_sqisign_ibz_t *a, const char *label) {
    safe_sqisign_ibz_t s;
    safe_sqisign_ibz_t sq;
    safe_sqisign_ibz_t r;
    safe_sqisign_ibz_t aliased;

    (void)label;
    safe_sqisign_ibz_sqrt_floor_ct(&s, a);
    safe_sqisign_ibz_mul_ct(&sq, &s, &s);
    safe_sqisign_ibz_sub_ct(&r, a, &sq);
    CHECK(safe_sqisign_ibz_cmp_ct(&r, &safe_sqisign_ibz_const_zero) >= 0, "s^2 <= a");
    safe_sqisign_ibz_sub_ct(&r, &r, &s);
    safe_sqisign_ibz_sub_ct(&r, &r, &s);
    CHECK(safe_sqisign_ibz_cmp_ct(&r, &safe_sqisign_ibz_const_zero) <= 0, "a - s^2 <= 2*s");

    safe_sqisign_ibz_copy(&aliased, a);
    safe_sqisign_ibz_sqrt_floor_ct(&aliased, &aliased);
    CHECK(ibz_eq(&aliased, &s), "sqrt_floor_ct aliasing");
}

static void mock_dual_reduce_p324(
    safe_sqisign_quat_lattice_t *reduced,
    safe_sqisign_ibz_t gram_diag[4],
    safe_sqisign_mat_4x4_t *ainv,
    const safe_sqisign_quat_lattice_t *lat,
    const safe_sqisign_quat_alg_t *alg
) {
    int i;
    int j;
    safe_sqisign_ibz_copy(&reduced->denom, &lat->denom);
    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            safe_sqisign_ibz_copy(&reduced->basis.m[i][j], &lat->basis.m[i][j]);
            safe_sqisign_ibz_set(&ainv->m[i][j], (int64_t)(10 * (i + 1) + (j + 1)), 16);
        }
    }
    /* Set gram_diag[i] = (i + 1)^2 * lat_m00 * p_infty so box->v[i] = (i + 1) * floor(sqrt(radius)). */
    for (i = 0; i < 4; i++) {
        safe_sqisign_ibz_t scale;
        safe_sqisign_ibz_set(&scale, (int64_t)((i + 1) * (i + 1)), 16);
        safe_sqisign_ibz_mul_ct(&gram_diag[i], &lat->basis.m[0][0], &alg->p);
        safe_sqisign_ibz_mul_ct(&gram_diag[i], &gram_diag[i], &scale);
    }
}

static void test_sqrt_floor_and_lattice_box(void) {
    static const int expected_small[18] = {
        0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4
    };
    splitmix64_t rng = { UINT64_C(0xbb67ae8584caa73b) };
    int v;
    int k;
    unsigned i;

    for (v = 0; v < 18; v++) {
        safe_sqisign_ibz_t a;
        safe_sqisign_ibz_t s;
        safe_sqisign_ibz_t e;
        safe_sqisign_ibz_set(&a, v, 32);
        safe_sqisign_ibz_set(&e, expected_small[v], 32);
        safe_sqisign_ibz_sqrt_floor_ct(&s, &a);
        CHECK(ibz_eq(&s, &e), "sqrt_floor_ct(0..17) tight");
        safe_sqisign_ibz_set_bound_ct(&a, SAFE_SQISIGN_MAX_BITS);
        safe_sqisign_ibz_sqrt_floor_ct(&s, &a);
        CHECK(ibz_eq(&s, &e), "sqrt_floor_ct(0..17) full-capacity loose bound");
    }

    /* Limb boundaries 2^(64k)-1, 2^(64k), 2^(64k)+1 and neighbors across container width. */
    for (k = 1; k <= SAFE_SQISIGN_MAX_BITS - 3; k += ((k < 130) ? 1 : 31)) {
        safe_sqisign_ibz_t p2;
        safe_sqisign_ibz_t q;
        safe_sqisign_ibz_mul_2exp_ct(&p2, &safe_sqisign_ibz_const_one, (uint32_t)k);
        check_sqrt_floor_one(&p2, "2^k");
        safe_sqisign_ibz_sub_ct(&q, &p2, &safe_sqisign_ibz_const_one);
        check_sqrt_floor_one(&q, "2^k - 1");
        safe_sqisign_ibz_add_ct(&q, &p2, &safe_sqisign_ibz_const_one);
        check_sqrt_floor_one(&q, "2^k + 1");
    }
    for (k = 64; k <= SAFE_SQISIGN_MAX_BITS - 64; k += 64) {
        safe_sqisign_ibz_t p2;
        safe_sqisign_ibz_t q;
        safe_sqisign_ibz_mul_2exp_ct(&p2, &safe_sqisign_ibz_const_one, (uint32_t)k);
        check_sqrt_floor_one(&p2, "2^(64k)");
        safe_sqisign_ibz_sub_ct(&q, &p2, &safe_sqisign_ibz_const_one);
        check_sqrt_floor_one(&q, "2^(64k) - 1");
    }

    /* Perfect squares x^2, x^2 - 1, x^2 + 1, x^2 + x and full-width random inputs. */
    for (i = 0U; i < 120U; i++) {
        int bits = 2 + (int)((i * (unsigned)((SAFE_SQISIGN_MAX_BITS >> 1) - 3)) / 120U);
        safe_sqisign_ibz_t x;
        safe_sqisign_ibz_t xm1;
        safe_sqisign_ibz_t sq;
        safe_sqisign_ibz_t t;
        safe_sqisign_ibz_t s;

        rand_ibz_nonneg(&rng, &x, bits);
        if (safe_sqisign_ibz_is_zero_ct(&x) != 0) {
            safe_sqisign_ibz_copy(&x, &safe_sqisign_ibz_const_one);
        }
        safe_sqisign_ibz_sub_ct(&xm1, &x, &safe_sqisign_ibz_const_one);
        safe_sqisign_ibz_mul_ct(&sq, &x, &x);

        safe_sqisign_ibz_sqrt_floor_ct(&s, &sq);
        CHECK(ibz_eq(&s, &x), "sqrt_floor(x^2) == x");
        safe_sqisign_ibz_sub_ct(&t, &sq, &safe_sqisign_ibz_const_one);
        safe_sqisign_ibz_sqrt_floor_ct(&s, &t);
        CHECK(ibz_eq(&s, &xm1), "sqrt_floor(x^2 - 1) == x - 1");
        safe_sqisign_ibz_add_ct(&t, &sq, &safe_sqisign_ibz_const_one);
        safe_sqisign_ibz_sqrt_floor_ct(&s, &t);
        CHECK(ibz_eq(&s, &x), "sqrt_floor(x^2 + 1) == x");
        safe_sqisign_ibz_add_ct(&t, &sq, &x);
        safe_sqisign_ibz_sqrt_floor_ct(&s, &t);
        CHECK(ibz_eq(&s, &x), "sqrt_floor(x^2 + x) == x");
    }

    for (i = 0U; i < 60U; i++) {
        int bits = 2 + (int)((i * (unsigned)(SAFE_SQISIGN_MAX_BITS - 3)) / 60U);
        safe_sqisign_ibz_t a;
        rand_ibz_nonneg(&rng, &a, bits);
        check_sqrt_floor_one(&a, "full width tight");
        safe_sqisign_ibz_set_bound_ct(&a, SAFE_SQISIGN_MAX_BITS);
        check_sqrt_floor_one(&a, "full width loose");
    }

    /* 4D lattice bounding parallelogram test (closing ct-lattice-known.supp). */
    {
        safe_sqisign_quat_lattice_t lat;
        safe_sqisign_vec_4_t box;
        safe_sqisign_mat_4x4_t u_mat;
        safe_sqisign_ibz_t radius;
        int r_idx;
        int c_idx;
        int ok;

        safe_sqisign_ibz_set(&lat.denom, 2, 3);
        for (r_idx = 0; r_idx < 4; r_idx++) {
            for (c_idx = 0; c_idx < 4; c_idx++) {
                safe_sqisign_ibz_set(&lat.basis.m[r_idx][c_idx], (r_idx == c_idx) ? 2 : 0, 4);
            }
        }
        /* m[0][0] = 2 * norm (196-bit ideal norm). */
        rand_ibz_odd_positive(&rng, &lat.basis.m[0][0], 196);
        safe_sqisign_ibz_mul_2exp_ct(&lat.basis.m[0][0], &lat.basis.m[0][0], 1U);

        safe_sqisign_ibz_set(&radius, 49, 8);
        ok = safe_sqisign_quat_lattice_bound_parallelogram_ct(
            &box,
            &u_mat,
            &lat,
            &radius,
            &safe_sqisign_pinfty_p324_3,
            mock_dual_reduce_p324
        );
        CHECK(ok == 1, "quat_lattice_bound_parallelogram_ct non-trivial");
        for (r_idx = 0; r_idx < 4; r_idx++) {
            CHECK(safe_sqisign_ibz_get(&box.v[r_idx]) == 7 * (r_idx + 1), "box->v[i] exact");
            for (c_idx = 0; c_idx < 4; c_idx++) {
                CHECK(safe_sqisign_ibz_get(&u_mat.m[r_idx][c_idx]) == 10 * (c_idx + 1) + (r_idx + 1),
                      "U == Ainv^T");
            }
        }

        safe_sqisign_ibz_set(&radius, 0, 1);
        ok = safe_sqisign_quat_lattice_bound_parallelogram_ct(
            &box,
            &u_mat,
            &lat,
            &radius,
            &safe_sqisign_pinfty_p324_3,
            mock_dual_reduce_p324
        );
        CHECK(ok == 0, "quat_lattice_bound_parallelogram_ct trivial radius=0");
    }
}

/* =========================================================================
 * 4. Block 3: Bernstein-Yang GCD, Canonical Minimal-Bezout XGCD, InvMod,
 *    Hensel InvMod2e / InvMat2e, CRT, and Legendre / Kronecker Reciprocity
 * ========================================================================= */

/* Reference Euclidean XGCD oracle using divmod_ct to verify minimal Bezout parity. */
static void ref_euclid_xgcd(
    safe_sqisign_ibz_t *g_out,
    safe_sqisign_ibz_t *u_out,
    safe_sqisign_ibz_t *v_out,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t r0;
    safe_sqisign_ibz_t r1;
    safe_sqisign_ibz_t s0;
    safe_sqisign_ibz_t s1;
    safe_sqisign_ibz_t t0;
    safe_sqisign_ibz_t t1;
    uint64_t a_neg = (safe_sqisign_ibz_is_positive_ct(a) == 0) ? UINT64_MAX : UINT64_C(0);
    uint64_t b_neg = (safe_sqisign_ibz_is_positive_ct(b) == 0) ? UINT64_MAX : UINT64_C(0);

    safe_sqisign_ibz_abs_ct(&r0, a);
    safe_sqisign_ibz_abs_ct(&r1, b);
    if (safe_sqisign_ibz_cmp_ct(&r0, &r1) >= 0) {
        safe_sqisign_ibz_set(&s0, 1, 2);
        safe_sqisign_ibz_set(&t0, 0, 2);
        safe_sqisign_ibz_set(&s1, 0, 2);
        safe_sqisign_ibz_set(&t1, 1, 2);
    } else {
        safe_sqisign_ibz_swap(&r0, &r1);
        safe_sqisign_ibz_set(&s0, 0, 2);
        safe_sqisign_ibz_set(&t0, 1, 2);
        safe_sqisign_ibz_set(&s1, 1, 2);
        safe_sqisign_ibz_set(&t1, 0, 2);
    }

    while (safe_sqisign_ibz_is_zero_ct(&r1) == 0) {
        safe_sqisign_ibz_t q;
        safe_sqisign_ibz_t r2;
        safe_sqisign_ibz_t prod;
        safe_sqisign_ibz_t s2;
        safe_sqisign_ibz_t t2;

        safe_sqisign_ibz_divmod_ct(&q, &r2, &r0, &r1);
        safe_sqisign_ibz_mul_ct(&prod, &q, &s1);
        safe_sqisign_ibz_sub_ct(&s2, &s0, &prod);
        safe_sqisign_ibz_mul_ct(&prod, &q, &t1);
        safe_sqisign_ibz_sub_ct(&t2, &t0, &prod);

        safe_sqisign_ibz_copy(&r0, &r1);
        safe_sqisign_ibz_copy(&r1, &r2);
        safe_sqisign_ibz_copy(&s0, &s1);
        safe_sqisign_ibz_copy(&s1, &s2);
        safe_sqisign_ibz_copy(&t0, &t1);
        safe_sqisign_ibz_copy(&t1, &t2);
    }

    safe_sqisign_ibz_copy(g_out, &r0);
    safe_sqisign_ibz_cneg_ct(u_out, &s0, a_neg);
    safe_sqisign_ibz_cneg_ct(v_out, &t0, b_neg);
}

static void test_gcd_xgcd_invmod_crt_legendre(void) {
    splitmix64_t rng = { UINT64_C(0x3c6ef372fe94f82b) };
    int half_max = (SAFE_SQISIGN_MAX_BITS >> 1) - 4;
    unsigned i;
    size_t pi;

    /* Corner cases of gcd and xgcd: (0,0), (±a,0), (0,±b), (±a,±a), (±2,±5), aliasing. */
    {
        static const int32_t pairs[][2] = {
            { 0, 0 }, { 15, 0 }, { -15, 0 }, { 0, 15 }, { 0, -15 },
            { 7, 7 }, { -7, 7 }, { 7, -7 }, { -7, -7 },
            { 12, 4 }, { -12, 4 }, { 4, -12 }, { 2, 3 }, { 3, 2 },
            { 2, 5 }, { 5, 2 }, { -3, 5 }, { 5, -3 }, { -35, -49 }
        };
        size_t k;
        for (k = 0U; k < sizeof(pairs) / sizeof(pairs[0]); k++) {
            safe_sqisign_ibz_t a;
            safe_sqisign_ibz_t b;
            safe_sqisign_ibz_t g;
            safe_sqisign_ibz_t u;
            safe_sqisign_ibz_t v;
            safe_sqisign_ibz_t gr;
            safe_sqisign_ibz_t ur;
            safe_sqisign_ibz_t vr;

            safe_sqisign_ibz_set(&a, pairs[k][0], 16);
            safe_sqisign_ibz_set(&b, pairs[k][1], 16);
            safe_sqisign_ibz_xgcd_ct(&g, &u, &v, &a, &b);
            ref_euclid_xgcd(&gr, &ur, &vr, &a, &b);
            CHECK(ibz_eq(&g, &gr) && ibz_eq(&u, &ur) && ibz_eq(&v, &vr), "xgcd corner cofactor parity");
        }

        /* Upstream negative aliasing regressions: gcd aliases negative a or b. */
        {
            safe_sqisign_ibz_t x;
            safe_sqisign_ibz_t b;
            safe_sqisign_ibz_t u;
            safe_sqisign_ibz_t v;
            safe_sqisign_ibz_set(&x, -3, 32);
            safe_sqisign_ibz_set(&b, 5, 32);
            safe_sqisign_ibz_xgcd_ct(&x, &u, &v, &x, &b);
            CHECK(safe_sqisign_ibz_is_one_ct(&x) != 0 &&
                  safe_sqisign_ibz_get(&u) == -2 && safe_sqisign_ibz_get(&v) == -1,
                  "xgcd alias gcd == negative a");

            safe_sqisign_ibz_set(&b, 5, 32);
            safe_sqisign_ibz_set(&x, -3, 32);
            safe_sqisign_ibz_xgcd_ct(&x, &u, &v, &b, &x);
            CHECK(safe_sqisign_ibz_is_one_ct(&x) != 0 &&
                  safe_sqisign_ibz_get(&u) == -1 && safe_sqisign_ibz_get(&v) == -2,
                  "xgcd alias gcd == negative b");
        }
    }

    /* Randomized multi-limb signed XGCD + exact Euclidean cofactor parity. */
    for (i = 0U; i < 120U; i++) {
        int bitlen = 3 + (int)((i * (unsigned)half_max) / 120U);
        safe_sqisign_ibz_t a;
        safe_sqisign_ibz_t b;
        safe_sqisign_ibz_t g;
        safe_sqisign_ibz_t u;
        safe_sqisign_ibz_t v;
        safe_sqisign_ibz_t gr;
        safe_sqisign_ibz_t ur;
        safe_sqisign_ibz_t vr;
        safe_sqisign_ibz_t ua;
        safe_sqisign_ibz_t vb;
        safe_sqisign_ibz_t bez;

        rand_ibz_signed(&rng, &a, bitlen);
        rand_ibz_signed(&rng, &b, bitlen);
        if ((i & 3U) == 0U) {
            /* Inject non-trivial shared factor. */
            safe_sqisign_ibz_t cf;
            rand_ibz_signed(&rng, &cf, 12);
            if (safe_sqisign_ibz_is_zero_ct(&cf) == 0) {
                safe_sqisign_ibz_t a2;
                safe_sqisign_ibz_t b2;
                safe_sqisign_ibz_set_bound_ct(&a, half_max - 16);
                safe_sqisign_ibz_set_bound_ct(&b, half_max - 16);
                safe_sqisign_ibz_mul_ct(&a2, &a, &cf);
                safe_sqisign_ibz_mul_ct(&b2, &b, &cf);
                safe_sqisign_ibz_copy(&a, &a2);
                safe_sqisign_ibz_copy(&b, &b2);
            }
        }

        safe_sqisign_ibz_xgcd_ct(&g, &u, &v, &a, &b);
        safe_sqisign_ibz_mul_ct(&ua, &u, &a);
        safe_sqisign_ibz_mul_ct(&vb, &v, &b);
        safe_sqisign_ibz_add_ct(&bez, &ua, &vb);
        CHECK(ibz_eq(&bez, &g), "u*a + v*b == gcd");

        ref_euclid_xgcd(&gr, &ur, &vr, &a, &b);
        CHECK(ibz_eq(&g, &gr) && ibz_eq(&u, &ur) && ibz_eq(&v, &vr),
              "multi-limb xgcd canonical cofactor parity");
    }

    /* InvMod across upstream test primes + non-invertible + even composite moduli. */
    for (pi = 0U; pi < 7U; pi++) {
        const safe_sqisign_ibz_t *m = upstream_test_primes[pi];
        safe_sqisign_ibz_t inv;
        for (i = 0U; i < 16U; i++) {
            safe_sqisign_ibz_t a;
            safe_sqisign_ibz_t prod;
            rand_ibz_nonneg(&rng, &a, m->bitlen - 2);
            if (safe_sqisign_ibz_is_zero_ct(&a) != 0) {
                continue;
            }
            CHECK(safe_sqisign_ibz_invmod_ct(&inv, &a, m) != 0, "invmod prime exists");
            ibz_mulmod_ref(&prod, &a, &inv, m);
            CHECK(safe_sqisign_ibz_is_one_ct(&prod) != 0, "a * inv == 1 mod p");
        }
        CHECK(safe_sqisign_ibz_invmod_ct(&inv, m, m) == 0, "invmod(p, p) == 0");
        CHECK(safe_sqisign_ibz_is_zero_ct(&inv) != 0, "invmod(p, p) zeroes inv");
    }
    {
        safe_sqisign_ibz_t a_edge;
        safe_sqisign_ibz_t neg_mod;
        safe_sqisign_ibz_t inv_edge;

        safe_sqisign_ibz_set(&a_edge, 7, 16);
        safe_sqisign_ibz_set(&neg_mod, -11, 16);
        CHECK(safe_sqisign_ibz_invmod_ct(&inv_edge, &a_edge, &safe_sqisign_ibz_const_zero) == 0 &&
              safe_sqisign_ibz_is_zero_ct(&inv_edge) != 0, "invmod(a, 0) == 0");
        CHECK(safe_sqisign_ibz_invmod_ct(&inv_edge, &a_edge, &neg_mod) == 0 &&
              safe_sqisign_ibz_is_zero_ct(&inv_edge) != 0, "invmod(a, -11) == 0");
        CHECK(safe_sqisign_ibz_invmod_ct(&inv_edge, &a_edge, &safe_sqisign_ibz_const_one) == -1 &&
              safe_sqisign_ibz_is_zero_ct(&inv_edge) != 0, "invmod(a, 1) exists with inv = 0");
    }

    /* Hensel invmod_2e_ct, invmat_2e_ct (with overflow bounds regression), and mixed 2^k * M_odd. */
    {
        static const int exp_list[] = { 0, 1, 2, 7, 31, 63, 64, 65, 128, 196, 302, 400 };
        size_t ei;
        for (ei = 0U; ei < sizeof(exp_list) / sizeof(exp_list[0]); ei++) {
            int e = exp_list[ei];
            safe_sqisign_ibz_t a;
            safe_sqisign_ibz_t inv;
            safe_sqisign_ibz_t prod;

            rand_ibz_odd_positive(&rng, &a, (e > 4) ? e : 16);
            CHECK(safe_sqisign_ibz_invmod_2e_ct(&inv, &a, e) != 0, "invmod_2e odd exists");
            if (e > 0) {
                safe_sqisign_ibz_mul_ct(&prod, &a, &inv);
                safe_sqisign_ibz_mod2exp_ct(&prod, &prod, (uint32_t)e);
                CHECK(safe_sqisign_ibz_is_one_ct(&prod) != 0, "a * invmod_2e == 1 mod 2^e");
            }
            a.limbs[0] &= ~UINT64_C(1);
            if (e > 0) {
                CHECK(safe_sqisign_ibz_invmod_2e_ct(&inv, &a, e) == 0, "invmod_2e even fails");
            }
        }

        /* Mixed even composite modulus mod = 2^40 * p110 via general ibz_invmod_ct. */
        {
            safe_sqisign_ibz_t mod_even;
            safe_sqisign_ibz_t a;
            safe_sqisign_ibz_t inv;
            safe_sqisign_ibz_t prod;

            safe_sqisign_ibz_mul_2exp_ct(&mod_even, &test_p110, 40U);
            rand_ibz_odd_positive(&rng, &a, 140);
            CHECK(safe_sqisign_ibz_invmod_ct(&inv, &a, &mod_even) != 0, "invmod(a, 2^40 * p110)");
            ibz_mulmod_ref(&prod, &a, &inv, &mod_even);
            CHECK(safe_sqisign_ibz_is_one_ct(&prod) != 0, "a * inv == 1 mod (2^40 * p110)");
        }

        /* 2x2 matrix inversion modulo 2^e + full-capacity bound regression. */
        for (i = 1U; i <= 40U; i += 7U) {
            int e = (int)(i * 8U);
            safe_sqisign_ibz_t r1, r2, s1, s2;
            safe_sqisign_ibz_t or1, or2, os1, os2;
            safe_sqisign_ibz_t c11, c12, c21, c22, t1, t2;

            safe_sqisign_ibz_set(&r1, 1, 2);
            safe_sqisign_ibz_set(&s2, 1, 2);
            rand_ibz_nonneg(&rng, &s1, e - 1);
            rand_ibz_nonneg(&rng, &r2, e - 1);
            r2.limbs[0] &= ~UINT64_C(1);

            safe_sqisign_ibz_copy(&or1, &r1);
            safe_sqisign_ibz_copy(&or2, &r2);
            safe_sqisign_ibz_copy(&os1, &s1);
            safe_sqisign_ibz_copy(&os2, &s2);

            CHECK(safe_sqisign_ibz_invmat_2e_ct(&r1, &r2, &s1, &s2, e) != 0, "invmat_2e exists");

            safe_sqisign_ibz_mul_ct(&t1, &or1, &r1);
            safe_sqisign_ibz_mul_ct(&t2, &or2, &s1);
            safe_sqisign_ibz_add_ct(&c11, &t1, &t2);
            safe_sqisign_ibz_mul_ct(&t1, &or1, &r2);
            safe_sqisign_ibz_mul_ct(&t2, &or2, &s2);
            safe_sqisign_ibz_add_ct(&c12, &t1, &t2);
            safe_sqisign_ibz_mul_ct(&t1, &os1, &r1);
            safe_sqisign_ibz_mul_ct(&t2, &os2, &s1);
            safe_sqisign_ibz_add_ct(&c21, &t1, &t2);
            safe_sqisign_ibz_mul_ct(&t1, &os1, &r2);
            safe_sqisign_ibz_mul_ct(&t2, &os2, &s2);
            safe_sqisign_ibz_add_ct(&c22, &t1, &t2);

            safe_sqisign_ibz_mod2exp_ct(&c11, &c11, (uint32_t)e);
            safe_sqisign_ibz_mod2exp_ct(&c12, &c12, (uint32_t)e);
            safe_sqisign_ibz_mod2exp_ct(&c21, &c21, (uint32_t)e);
            safe_sqisign_ibz_mod2exp_ct(&c22, &c22, (uint32_t)e);
            CHECK(safe_sqisign_ibz_is_one_ct(&c11) != 0 &&
                  safe_sqisign_ibz_is_zero_ct(&c12) != 0 &&
                  safe_sqisign_ibz_is_zero_ct(&c21) != 0 &&
                  safe_sqisign_ibz_is_one_ct(&c22) != 0, "M * M^-1 == I mod 2^e");

            safe_sqisign_ibz_set_bound_ct(&or1, SAFE_SQISIGN_MAX_BITS);
            safe_sqisign_ibz_set_bound_ct(&or2, SAFE_SQISIGN_MAX_BITS);
            safe_sqisign_ibz_set_bound_ct(&os1, SAFE_SQISIGN_MAX_BITS);
            safe_sqisign_ibz_set_bound_ct(&os2, SAFE_SQISIGN_MAX_BITS);
            CHECK(safe_sqisign_ibz_invmat_2e_ct(&or1, &or2, &os1, &os2, e) != 0, "invmat_2e full bound");
            CHECK(ibz_eq(&r1, &or1) && ibz_eq(&r2, &or2) && ibz_eq(&s1, &os1) && ibz_eq(&s2, &os2),
                  "invmat_2e overflow bound parity");
            CHECK(r1.bitlen == e + 1 && or1.bitlen == e + 1, "invmat_2e output bitlen == e + 1");
        }
    }

    /* CRT test. */
    for (i = 0U; i < 60U; i++) {
        int bitlen = 8 + (int)((i * 300U) / 60U);
        safe_sqisign_ibz_t m1, m2, g, a1, a2, x, mod, xm, am;

        rand_ibz_odd_positive(&rng, &m1, bitlen);
        rand_ibz_odd_positive(&rng, &m2, bitlen);
        safe_sqisign_ibz_gcd_ct(&g, &m1, &m2);
        if (safe_sqisign_ibz_is_one_ct(&g) == 0) {
            continue;
        }
        rand_ibz_signed(&rng, &a1, bitlen);
        rand_ibz_signed(&rng, &a2, bitlen);
        safe_sqisign_ibz_crt_ct(&x, &a1, &a2, &m1, &m2);
        safe_sqisign_ibz_mul_ct(&mod, &m1, &m2);
        CHECK(safe_sqisign_ibz_is_positive_ct(&x) != 0 && safe_sqisign_ibz_cmp_ct(&x, &mod) < 0,
              "0 <= crt < m1*m2");
        safe_sqisign_ibz_mod_ct(&xm, &x, &m1);
        safe_sqisign_ibz_mod_ct(&am, &a1, &m1);
        CHECK(ibz_eq(&xm, &am), "crt == a1 mod m1");
        safe_sqisign_ibz_mod_ct(&xm, &x, &m2);
        safe_sqisign_ibz_mod_ct(&am, &a2, &m2);
        CHECK(ibz_eq(&xm, &am), "crt == a2 mod m2");
    }

    /* Legendre / Jacobi multiplicativity + Quadratic Reciprocity on prime & composite odd moduli. */
    for (pi = 0U; pi < 7U; pi++) {
        const safe_sqisign_ibz_t *pz = upstream_test_primes[pi];
        CHECK(safe_sqisign_ibz_legendre_ct(&safe_sqisign_ibz_const_zero, pz) == 0, "(0/p) == 0");
        for (i = 0U; i < 16U; i++) {
            safe_sqisign_ibz_t a, b, ab, sq;
            int la, lb, lab;
            rand_ibz_nonneg(&rng, &a, pz->bitlen - 2);
            rand_ibz_nonneg(&rng, &b, pz->bitlen - 2);
            ibz_mulmod_ref(&ab, &a, &b, pz);
            la = safe_sqisign_ibz_legendre_ct(&a, pz);
            lb = safe_sqisign_ibz_legendre_ct(&b, pz);
            lab = safe_sqisign_ibz_legendre_ct(&ab, pz);
            CHECK(la * lb == lab, "Legendre multiplicative");
            ibz_mulmod_ref(&sq, &a, &a, pz);
            if (safe_sqisign_ibz_is_zero_ct(&a) == 0) {
                CHECK(safe_sqisign_ibz_legendre_ct(&sq, pz) == 1, "(a^2 / p) == 1");
            }
        }
    }

    for (i = 0U; i < 80U; i++) {
        safe_sqisign_ibz_t m, n, g;
        int jmn, jnm, sign_rec;
        rand_ibz_odd_positive(&rng, &m, 180);
        rand_ibz_odd_positive(&rng, &n, 180);
        if (safe_sqisign_ibz_is_one_ct(&m) != 0 || safe_sqisign_ibz_is_one_ct(&n) != 0) {
            continue;
        }
        safe_sqisign_ibz_gcd_ct(&g, &m, &n);
        jmn = safe_sqisign_ibz_legendre_ct(&m, &n);
        jnm = safe_sqisign_ibz_legendre_ct(&n, &m);
        if (safe_sqisign_ibz_is_one_ct(&g) == 0) {
            CHECK(jmn == 0 && jnm == 0, "Jacobi(non-coprime composite) == 0");
        } else {
            sign_rec = (((m.limbs[0] & n.limbs[0]) & UINT64_C(3)) == UINT64_C(3)) ? -1 : 1;
            CHECK(jmn * jnm == sign_rec, "Jacobi quadratic reciprocity on odd composites");
        }
    }
}

/* =========================================================================
 * 5. Block 4: Constant-Time Cornacchia Prime KATs (Small Boundaries + Live
 *    Round-3 NIST KAT Primes at 248, 260, 342, and 519 Bits) & Theorem 2.1
 * ========================================================================= */

typedef struct {
    int      p_bitlen;
    uint64_t p_limbs[9];
    uint64_t x_limbs[5];
    uint64_t y_limbs[5];
} cornacchia_kat_t;

static void test_cornacchia_kats_and_boundaries(void) {
    /*
     * Five large primes p == 1 (mod 4) extracted directly from SQIsign Round-3
     * PQCsignKAT_270_SQIsign_p324_3.rsp, PQCsignKAT_417_SQIsign_p500_27.rsp
     * (including loose bitlen = 534 bounds), and upstream mp_test_utils.c.
     */
    static const cornacchia_kat_t kats[5] = {
        /* 1. 248-bit prime from PQCsignKAT_417_SQIsign_p500_27 Hit 0 (loose bitlen = 534) */
        {
            534,
            {
                UINT64_C(0x6771ee9fc03c4d39), UINT64_C(0x959663308c71199a),
                UINT64_C(0x893d4f34187d2c21), UINT64_C(0x00c27e2165fde51e),
                0, 0, 0, 0, 0
            },
            {
                UINT64_C(0xe76235370f5dfcd5), UINT64_C(0x03222dfd76ba9f0f), 0, 0, 0
            },
            {
                UINT64_C(0x6d8374684ad33520), UINT64_C(0x0d96e7b97b2a571a), 0, 0, 0
            }
        },
        /* 2. 248-bit prime from PQCsignKAT_417_SQIsign_p500_27 Hit 1 (loose bitlen = 534) */
        {
            534,
            {
                UINT64_C(0x7bf6341d2ab8c645), UINT64_C(0x062607bd8266ff51),
                UINT64_C(0xe673ffa5bbdc4161), UINT64_C(0x00996dd1b36ccd81),
                0, 0, 0, 0, 0
            },
            {
                UINT64_C(0xc957c7749103520a), UINT64_C(0x04f4b2ad0245116a), 0, 0, 0
            },
            {
                UINT64_C(0xfdcbfe1c6f637671), UINT64_C(0x0b5a1e71defb5841), 0, 0, 0
            }
        },
        /* 3. 260-bit prime p260 from upstream mp_test_utils.c */
        {
            261,
            {
                UINT64_C(0xf1d2add14913cc21), UINT64_C(0xc6a72aeaa3fb81eb),
                UINT64_C(0xc9d0a74b20c0361a), UINT64_C(0x0a1d5ef8f808ae9c),
                UINT64_C(0x0000000000000008), 0, 0, 0, 0
            },
            {
                UINT64_C(0x2c96507e54f60aa9), UINT64_C(0xb35adfbcd03b81a3),
                UINT64_C(0x0000000000000001), 0, 0
            },
            {
                UINT64_C(0x6a2af94ea900370c), UINT64_C(0x44d00e673dae5072),
                UINT64_C(0x0000000000000002), 0, 0
            }
        },
        /* 4. 342-bit prime from PQCsignKAT_270_SQIsign_p324_3 Hit 0 */
        {
            344,
            {
                UINT64_C(0xb5a20247a76c0fe5), UINT64_C(0x7fc9a3769235bf8a),
                UINT64_C(0x92b317b1df8f5627), UINT64_C(0xef9928028782060d),
                UINT64_C(0xabc6ef929aa47e7b), UINT64_C(0x0000000000202679),
                0, 0, 0
            },
            {
                UINT64_C(0x282ac97929bb5691), UINT64_C(0x611925482e8a61ef),
                UINT64_C(0x0000036bd88481c5), 0, 0
            },
            {
                UINT64_C(0xea592fbcc65a1dce), UINT64_C(0x7e37327f07986cc2),
                UINT64_C(0x0000048589e89b74), 0, 0
            }
        },
        /* 5. 519-bit prime from PQCsignKAT_417_SQIsign_p500_27 Hit 2 */
        {
            524,
            {
                UINT64_C(0x66bf410537713f89), UINT64_C(0xc80b87dab6f97ede),
                UINT64_C(0x427539056552d8e7), UINT64_C(0xbac491b042ed24dc),
                UINT64_C(0xdd8165bde723ada6), UINT64_C(0xdbd39022de5c9c92),
                UINT64_C(0xf51ee379deb123c6), UINT64_C(0x6d53bb3ec39312b2),
                UINT64_C(0x0000000000000043)
            },
            {
                UINT64_C(0x0d4c57127a2bbeb5), UINT64_C(0xd3b0b30ee84344c7),
                UINT64_C(0x76078c03d110f009), UINT64_C(0x50de772462c733ce),
                0
            },
            {
                UINT64_C(0x3ee9d86f873d6354), UINT64_C(0x90253d38705651d7),
                UINT64_C(0x30ed381eb4bae611), UINT64_C(0x348fd30e9c37e177),
                UINT64_C(0x0000000000000008)
            }
        }
    };

    safe_sqisign_ibz_t p, x, y, x_exp, y_exp, x2, y2, sum;
    size_t i;

    /* Small boundary cases: p = 1, 2, 5, 13, 41 (valid) and p = 3, 7, 21, 45, 4, -5 (invalid). */
    safe_sqisign_ibz_set(&p, 1, 2);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1 &&
          safe_sqisign_ibz_get(&x) == 0 && safe_sqisign_ibz_get(&y) == 1, "cornacchia(1)");

    safe_sqisign_ibz_set(&p, 2, 3);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1 &&
          safe_sqisign_ibz_get(&x) == 1 && safe_sqisign_ibz_get(&y) == 1, "cornacchia(2)");

    safe_sqisign_ibz_set(&p, 5, 4);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1 &&
          safe_sqisign_ibz_get(&x) == 1 && safe_sqisign_ibz_get(&y) == 2, "cornacchia(5)");

    safe_sqisign_ibz_set(&p, 13, 5);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1 &&
          safe_sqisign_ibz_get(&x) == 2 && safe_sqisign_ibz_get(&y) == 3, "cornacchia(13)");

    safe_sqisign_ibz_set(&p, 41, 7);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1 &&
          safe_sqisign_ibz_get(&x) == 4 && safe_sqisign_ibz_get(&y) == 5, "cornacchia(41)");

    safe_sqisign_ibz_set(&p, 3, 3);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(3) rejected");
    safe_sqisign_ibz_set(&p, 7, 4);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(7) rejected");
    safe_sqisign_ibz_set(&p, 21, 6);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(21) composite rejected");
    safe_sqisign_ibz_set(&p, 45, 7);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(45) composite rejected");
    safe_sqisign_ibz_set(&p, 4, 4);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(4) even rejected");
    safe_sqisign_ibz_set(&p, -5, 4);
    CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 0, "cornacchia(-5) negative rejected");

    /* Large Round-3 NIST KAT primes (248-bit, 260-bit, 342-bit, 519-bit). */
    for (i = 0U; i < 5U; i++) {
        safe_sqisign_ibz_init(&p);
        memcpy(p.limbs, kats[i].p_limbs, sizeof(kats[i].p_limbs));
        p.bitlen = kats[i].p_bitlen;

        CHECK(safe_sqisign_ibz_cornacchia_prime_ct(&x, &y, &p) == 1, "cornacchia NIST KAT prime");
        CHECK(safe_sqisign_ibz_is_positive_ct(&x) != 0 && safe_sqisign_ibz_is_zero_ct(&x) == 0, "x > 0");
        CHECK(safe_sqisign_ibz_cmp_ct(&x, &y) <= 0, "x <= y");

        safe_sqisign_ibz_mul_ct(&x2, &x, &x);
        safe_sqisign_ibz_mul_ct(&y2, &y, &y);
        safe_sqisign_ibz_add_ct(&sum, &x2, &y2);
        CHECK(ibz_eq(&sum, &p), "x^2 + y^2 == p on NIST KAT prime");

        safe_sqisign_ibz_copy_digits_ct(&x_exp, kats[i].x_limbs, 5);
        safe_sqisign_ibz_copy_digits_ct(&y_exp, kats[i].y_limbs, 5);
        CHECK(ibz_eq(&x, &x_exp) && ibz_eq(&y, &y_exp), "exact KAT (x, y) limb match");
    }
}

static void test_theorem21_quaternion_rerand_1000(void) {
    splitmix64_t rng = { UINT64_C(0x510e527fade682d1) };
    unsigned i;

    for (i = 0U; i < 1000U; i++) {
        /*
         * Construct odd composite norms N up to 320 bits containing dense small
         * prime factors (3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * random_odd), where
         * naive random quaternion rejection sampling rejects frequently.
         */
        int rand_bits = 16 + (int)((i * 270U) / 1000U);
        safe_sqisign_ibz_t small_prod;
        safe_sqisign_ibz_t odd_tail;
        safe_sqisign_ibz_t norm;
        safe_sqisign_quat_alg_elem_t gamma;
        safe_sqisign_ibz_t nrd;
        safe_sqisign_ibz_t g;
        uint32_t idx0 = (uint32_t)splitmix64_next(&rng);
        uint32_t idx1 = (uint32_t)splitmix64_next(&rng);
        uint32_t idx2 = (uint32_t)splitmix64_next(&rng);
        int nz_coords = 0;
        int c;

        safe_sqisign_ibz_set_u64(&small_prod, UINT64_C(111546435), 65); /* 3*5*7*11*13*17*19*23 */
        rand_ibz_odd_positive(&rng, &odd_tail, rand_bits);
        safe_sqisign_ibz_mul_ct(&norm, &small_prod, &odd_tail);

        CHECK(safe_sqisign_coprime_rerand_ct(
            &gamma,
            &norm,
            &safe_sqisign_pinfty_p324_3,
            idx0,
            idx1,
            idx2,
            NULL
        ) == 1, "coprime_rerand_ct ok");

        for (c = 0; c < 4; c++) {
            CHECK(safe_sqisign_ibz_is_positive_ct(&gamma.coord.v[c]) != 0 &&
                  safe_sqisign_ibz_cmp_ct(&gamma.coord.v[c], &norm) < 0,
                  "gamma coord reduced in [0, norm)");
            if (safe_sqisign_ibz_is_zero_ct(&gamma.coord.v[c]) == 0) {
                nz_coords++;
            }
        }
        CHECK(nz_coords > 0, "gamma != 0");

        safe_sqisign_quat_alg_norm_int_ct(&nrd, &gamma, &safe_sqisign_pinfty_p324_3);
        safe_sqisign_ibz_gcd_ct(&g, &nrd, &norm);
        CHECK(safe_sqisign_ibz_is_one_ct(&g) != 0, "Theorem 2.1 gcd(Nrd(gamma), N) == 1");
    }
}

/* =========================================================================
 * 6. DSE-Resistant Stack Temporary Zeroization Canary Verification
 * ========================================================================= */

#define SECRET_CANARY_WORD UINT64_C(0xdeadbeefcafef00d)

SAFE_PQC_NOINLINE static size_t count_canary_words_noinline(
    const uint64_t *words,
    size_t word_len
) {
    const volatile uint64_t *p = (const volatile uint64_t *)words;
    size_t hits = 0U;
    size_t i;
    for (i = 0U; i < word_len; i++) {
        uint64_t w = p[i];
        if (w == SECRET_CANARY_WORD || w == (uint64_t)(~SECRET_CANARY_WORD)) {
            hits++;
        }
    }
    return hits;
}

SAFE_PQC_NOINLINE static size_t count_nonzero_bytes_noinline(
    const void *buf,
    size_t byte_len
) {
    const volatile uint8_t *p = (const volatile uint8_t *)buf;
    size_t nz = 0U;
    size_t i;
    for (i = 0U; i < byte_len; i++) {
        if (p[i] != 0U) {
            nz++;
        }
    }
    return nz;
}

SAFE_PQC_NOINLINE static void test_stack_zeroization(void) {
    safe_sqisign_ibz_t secret_a;
    safe_sqisign_ibz_t mod_m;
    safe_sqisign_ibz_t out_inv;
    safe_sqisign_ibz_t out_q;
    safe_sqisign_ibz_t out_r;
    safe_sqisign_ibz_t out_s;
    safe_sqisign_quat_alg_elem_t secret_elem;
    int i;

    safe_sqisign_ibz_init(&secret_a);
    for (i = 0; i < 4; i++) {
        secret_a.limbs[i] = SECRET_CANARY_WORD;
    }
    secret_a.bitlen = 257;
    mod_m = test_p260;

    CHECK(count_canary_words_noinline(secret_a.limbs, SAFE_SQISIGN_NLIMBS) >= 4U,
          "canary seeded in secret ibz_t before zeroization");

    safe_sqisign_ibz_divmod_ct(&out_q, &out_r, &secret_a, &mod_m);
    safe_sqisign_ibz_sqrt_floor_ct(&out_s, &secret_a);
    (void)safe_sqisign_ibz_invmod_ct(&out_inv, &secret_a, &mod_m);
    (void)safe_sqisign_coprime_rerand_ct(
        &secret_elem, &mod_m, &safe_sqisign_pinfty_p324_3, 3U, 9U, 14U, NULL
    );

    safe_sqisign_ibz_zeroize(&secret_a);
    safe_sqisign_ibz_zeroize(&out_inv);
    safe_sqisign_ibz_zeroize(&out_q);
    safe_sqisign_ibz_zeroize(&out_r);
    safe_sqisign_ibz_zeroize(&out_s);
    safe_pqc_zeroize(&secret_elem, sizeof(secret_elem));
    safe_pqc_wipe_stack(4096U);

    CHECK(count_canary_words_noinline(secret_a.limbs, SAFE_SQISIGN_NLIMBS) == 0U,
          "zero secret canary words remaining after ibz_zeroize");
    CHECK(secret_a.bitlen == 1 &&
          count_nonzero_bytes_noinline(secret_a.limbs, sizeof(secret_a.limbs)) == 0U,
          "secret_a limbs completely zeroed and bitlen reset to 1");
    CHECK(out_inv.bitlen == 1 &&
          count_nonzero_bytes_noinline(out_inv.limbs, sizeof(out_inv.limbs)) == 0U,
          "out_inv limbs completely zeroed");
    CHECK(out_q.bitlen == 1 &&
          count_nonzero_bytes_noinline(out_q.limbs, sizeof(out_q.limbs)) == 0U,
          "out_q limbs completely zeroed");
    CHECK(out_r.bitlen == 1 &&
          count_nonzero_bytes_noinline(out_r.limbs, sizeof(out_r.limbs)) == 0U,
          "out_r limbs completely zeroed");
    CHECK(out_s.bitlen == 1 &&
          count_nonzero_bytes_noinline(out_s.limbs, sizeof(out_s.limbs)) == 0U,
          "out_s limbs completely zeroed");
    CHECK(count_nonzero_bytes_noinline(&secret_elem, sizeof(secret_elem)) == 0U,
          "secret_elem completely zeroed");
}

int main(void) {
    printf("[sqisign] 1/6 foundational helpers, shifts, two-adic, bitsize, to_digits...\n");
    test_foundational_and_regressions();

    printf("[sqisign] 2/6 ibz_rounded_div (28 upstream vectors + ties), divmod, SplitRank sieve...\n");
    test_rounded_div_28_upstream_and_ties();
    test_div_mod_floored_and_splitrank_sieve();

    printf("[sqisign] 3/6 ibz_sqrt_floor_ct & quat_lattice_bound_parallelogram_ct...\n");
    test_sqrt_floor_and_lattice_box();

    printf("[sqisign] 4/6 Bernstein-Yang gcd, minimal-Bezout xgcd, invmod, invmod_2e, crt, legendre...\n");
    test_gcd_xgcd_invmod_crt_legendre();

    printf("[sqisign] 5/6 Cornacchia prime KATs (small + Round-3 248/260/342/519-bit) & Theorem 2.1 (1000 norms)...\n");
    test_cornacchia_kats_and_boundaries();
    test_theorem21_quaternion_rerand_1000();

    printf("[sqisign] 6/6 DSE-resistant stack temporary zeroization canary...\n");
    test_stack_zeroization();

    printf("ALL SQISIGN TESTS PASSED (IBZ_NLIMBS=%d, MAX_BITS=%d).\n",
           SAFE_SQISIGN_NLIMBS, SAFE_SQISIGN_MAX_BITS);
    return 0;
}
