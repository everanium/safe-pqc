/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Self-contained ISO C99 verification suite for constant-time masks, opaque
 * register barriers, zero-DIV integer division, certified floor-reciprocal
 * reduction, Theorem 2.1 oversized-prime coprime unit generation, memory and
 * stack zeroization, 64-bit Gustafson Posit arithmetic (es in {1, 2, 3}), and
 * 512-bit fixed-point quire accumulation.
 */

#include "../include/safe_pqc.h"
#include "../include/safe_posit.h"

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

static uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
    unsigned i;
    for (i = 0U; i < 8U; i++) {
        h ^= (v >> (8U * i)) & UINT64_C(0xff);
        h *= UINT64_C(0x00000100000001b3);
    }
    return h;
}

/* Shift-only binary Stein GCD (executes zero division or modulo operators). */
static uint64_t binary_gcd64(uint64_t a, uint64_t b) {
    unsigned shift = 0U;
    if (a == UINT64_C(0)) {
        return b;
    }
    if (b == UINT64_C(0)) {
        return a;
    }
    while (((a | b) & UINT64_C(1)) == UINT64_C(0)) {
        a >>= 1;
        b >>= 1;
        shift++;
    }
    while ((a & UINT64_C(1)) == UINT64_C(0)) {
        a >>= 1;
    }
    do {
        while ((b & UINT64_C(1)) == UINT64_C(0)) {
            b >>= 1;
        }
        if (a > b) {
            uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != UINT64_C(0));
    return a << shift;
}

static void test_ct_masks_shifts_and_mul128(void) {
    uint8_t buf_a[16];
    uint8_t buf_b[16];
    uint64_t hi;
    uint64_t lo;
    int64_t shi;
    unsigned i;

    CHECK(safe_pqc_ct_is_zero_u32(0U) == UINT32_C(0xffffffff), "ct_is_zero_u32(0)");
    CHECK(safe_pqc_ct_is_zero_u32(1U) == UINT32_C(0), "ct_is_zero_u32(1)");
    CHECK(safe_pqc_ct_is_zero_u32(UINT32_MAX) == UINT32_C(0), "ct_is_zero_u32(MAX)");

    CHECK(safe_pqc_ct_is_zero_u64(UINT64_C(0)) == UINT64_MAX, "ct_is_zero_u64(0)");
    CHECK(safe_pqc_ct_is_zero_u64(UINT64_C(1)) == UINT64_C(0), "ct_is_zero_u64(1)");
    CHECK(safe_pqc_ct_is_zero_u64(UINT64_C(1) << 63) == UINT64_C(0), "ct_is_zero_u64(2^63)");
    CHECK(safe_pqc_ct_is_zero_u64(UINT64_MAX) == UINT64_C(0), "ct_is_zero_u64(MAX)");

    CHECK(safe_pqc_ct_lt_u32(0U, 1U) == UINT32_MAX, "ct_lt_u32(0,1)");
    CHECK(safe_pqc_ct_lt_u32(1U, 1U) == 0U, "ct_lt_u32(1,1)");
    CHECK(safe_pqc_ct_lt_u32(0x7fffffffU, 0x80000000U) == UINT32_MAX, "ct_lt_u32(sign boundary)");
    CHECK(safe_pqc_ct_le_u64(UINT64_MAX, UINT64_MAX) == UINT64_MAX, "ct_le_u64(MAX,MAX)");
    CHECK(safe_pqc_ct_lt_u64(UINT64_MAX - 1U, UINT64_MAX) == UINT64_MAX, "ct_lt_u64(MAX-1,MAX)");

    CHECK(safe_pqc_ct_lt_i32(INT32_MIN, -1) == UINT32_MAX, "ct_lt_i32(MIN,-1)");
    CHECK(safe_pqc_ct_lt_i32(-1, 0) == UINT32_MAX, "ct_lt_i32(-1,0)");
    CHECK(safe_pqc_ct_lt_i32(0, -1) == 0U, "ct_lt_i32(0,-1)");
    CHECK(safe_pqc_ct_lt_i64(INT64_MIN, INT64_MAX) == UINT64_MAX, "ct_lt_i64(MIN,MAX)");

    CHECK(safe_pqc_ct_select_u32(UINT32_MAX, 0x12345678U, 0x9abcdef0U) == 0x12345678U, "select_u32(T)");
    CHECK(safe_pqc_ct_select_u32(0U, 0x12345678U, 0x9abcdef0U) == 0x9abcdef0U, "select_u32(F)");
    CHECK(safe_pqc_ct_select_u64(UINT64_MAX, UINT64_C(0x1122334455667788), UINT64_C(0x99)) ==
          UINT64_C(0x1122334455667788), "select_u64(T)");
    CHECK(safe_pqc_ct_select_u64(UINT64_C(0), UINT64_C(0x1122334455667788), UINT64_C(0x99)) ==
          UINT64_C(0x99), "select_u64(F)");

    for (i = 0U; i < 16U; i++) {
        buf_a[i] = (uint8_t)(i + 1U);
        buf_b[i] = (uint8_t)(0xa0U + i);
    }
    safe_pqc_ct_cswap_bytes(buf_a, buf_b, 16U, UINT64_C(0));
    CHECK(buf_a[0] == 0x01U && buf_b[0] == 0xa0U, "cswap(0)");
    safe_pqc_ct_cswap_bytes(buf_a, buf_b, 16U, UINT64_C(1));
    CHECK(buf_a[0] == 0xa0U && buf_b[0] == 0x01U, "cswap(1)");
    safe_pqc_ct_cmov_bytes(buf_a, buf_b, 16U, UINT64_C(0));
    CHECK(buf_a[0] == 0xa0U, "cmov(0)");
    safe_pqc_ct_cmov_bytes(buf_a, buf_b, 16U, UINT64_MAX);
    CHECK(safe_pqc_ct_memeq(buf_a, buf_b, 16U) == 1, "cmov(1)+memeq");

    CHECK(safe_pqc_ct_clz32(0U) == 32U, "clz32(0)");
    CHECK(safe_pqc_ct_clz32(1U) == 31U, "clz32(1)");
    CHECK(safe_pqc_ct_clz32(0x80000000U) == 0U, "clz32(msb)");
    CHECK(safe_pqc_ct_clz64(UINT64_C(0)) == 64U, "clz64(0)");
    CHECK(safe_pqc_ct_clz64(UINT64_C(1)) == 63U, "clz64(1)");
    CHECK(safe_pqc_ct_clz64(UINT64_C(1) << 63) == 0U, "clz64(msb)");

    CHECK(safe_pqc_ct_shl64(UINT64_C(0xdeadbeef), 64U) == UINT64_C(0), "shl64(64)");
    CHECK(safe_pqc_ct_shr64(UINT64_C(0xdeadbeef), 64U) == UINT64_C(0), "shr64(64)");
    CHECK(safe_pqc_ct_shl32(UINT32_C(0xdeadbeef), 32U) == UINT32_C(0), "shl32(32)");
    CHECK(safe_pqc_ct_shr32(UINT32_C(0xdeadbeef), 32U) == UINT32_C(0), "shr32(32)");

    safe_pqc_mul64_u128(UINT64_MAX, UINT64_MAX, &hi, &lo);
    CHECK(hi == UINT64_MAX - UINT64_C(1) && lo == UINT64_C(1), "mul64_u128(MAX,MAX)");

    safe_pqc_mul64_i128(-1, -1, &shi, &lo);
    CHECK(shi == 0 && lo == UINT64_C(1), "mul64_i128(-1,-1)");
    safe_pqc_mul64_i128(INT64_MIN, INT64_MIN, &shi, &lo);
    CHECK(shi == INT64_C(0x4000000000000000) && lo == UINT64_C(0), "mul64_i128(MIN,MIN)");
    safe_pqc_mul64_i128(-1, 5, &shi, &lo);
    CHECK(shi == -1 && lo == UINT64_MAX - UINT64_C(4), "mul64_i128(-1,5)");

    CHECK(safe_pqc_check_trailing_bits(0x00U, 0U) == UINT32_MAX, "trailing(0,0)");
    CHECK(safe_pqc_check_trailing_bits(0x01U, 0U) == 0U, "trailing(1,0)");
    CHECK(safe_pqc_check_trailing_bits(0x07U, 3U) == UINT32_MAX, "trailing(7,3)");
    CHECK(safe_pqc_check_trailing_bits(0x08U, 3U) == 0U, "trailing(8,3)");
    CHECK(safe_pqc_check_trailing_bits(0xffU, 8U) == UINT32_MAX, "trailing(ff,8)");
}

static void verify_divmod64_algebraic(uint64_t n, uint64_t d) {
    uint64_t q = 0U;
    uint64_t r = 0U;
    uint64_t p_hi = 0U;
    uint64_t p_lo = 0U;
    uint64_t c = 0U;
    uint64_t sum;

    safe_pqc_ct_divmod64(n, d, &q, &r);
    CHECK(r < d, "divmod64 remainder < d");
    CHECK(safe_pqc_ct_div64(n, d) == q, "div64 matches divmod64");
    CHECK(safe_pqc_ct_mod64(n, d) == r, "mod64 matches divmod64");
    safe_pqc_mul64_u128(q, d, &p_hi, &p_lo);
    sum = safe_pqc_add64_carry(p_lo, r, UINT64_C(0), &c);
    CHECK(p_hi == UINT64_C(0) && c == UINT64_C(0) && sum == n, "divmod64 q*d + r == n");
}

static void verify_divmod128_algebraic(uint64_t hi, uint64_t lo, uint64_t d) {
    uint64_t q = 0U;
    uint64_t r = 0U;
    uint64_t p_hi = 0U;
    uint64_t p_lo = 0U;
    uint64_t c = 0U;
    uint64_t sum_lo;

    safe_pqc_ct_divmod128by64(hi, lo, d, &q, &r);
    CHECK(r < d, "divmod128 remainder < d");
    safe_pqc_mul64_u128(q, d, &p_hi, &p_lo);
    sum_lo = safe_pqc_add64_carry(p_lo, r, UINT64_C(0), &c);
    CHECK(sum_lo == lo && (p_hi + c) == hi, "divmod128 q*d + r == (hi,lo)");
}

static void test_ct_divmod_recip_and_coprime(void) {
    static const uint64_t divisors[] = {
        UINT64_C(1), UINT64_C(2), UINT64_C(3), UINT64_C(7), UINT64_C(16),
        UINT64_C(255), UINT64_C(257), UINT64_C(3329), UINT64_C(12289),
        UINT64_C(65537), UINT64_C(8380417), UINT64_C(601080390),
        UINT64_C(0xffffffff), UINT64_C(0x100000000), UINT64_C(0x100000001),
        UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000000),
        UINT64_C(0x8000000000000001), UINT64_MAX - UINT64_C(1), UINT64_MAX
    };
    static const uint64_t numerators[] = {
        UINT64_C(0), UINT64_C(1), UINT64_C(2), UINT64_C(3328), UINT64_C(3329),
        UINT64_C(3330), UINT64_C(0xffffffff), UINT64_C(0x8000000000000000),
        UINT64_MAX - UINT64_C(1), UINT64_MAX
    };
    splitmix64_t rng;
    size_t i;
    size_t j;
    uint64_t qz = 0U;
    uint64_t rz = 0U;

    /* Saturated deterministic behavior when d == 0: q = UINT64_MAX, r = n. */
    safe_pqc_ct_divmod64(UINT64_C(0x123456789abcdef0), UINT64_C(0), &qz, &rz);
    CHECK(qz == UINT64_MAX && rz == UINT64_C(0x123456789abcdef0), "divmod64(d=0) saturation");
    {
        safe_pqc_recip64_t rcz64;
        safe_pqc_recip32_t rcz32;
        uint32_t qz32 = 0U;
        uint32_t rz32 = 0U;
        safe_pqc_recip64_init(&rcz64, UINT64_C(0));
        safe_pqc_recip64_apply(UINT64_C(0x123456789abcdef0), &rcz64, &qz, &rz);
        CHECK(qz == UINT64_MAX && rz == UINT64_C(0x123456789abcdef0), "recip64(d=0) saturation");
        safe_pqc_recip32_init(&rcz32, 0U);
        safe_pqc_recip32_apply(0x9abcdef0U, &rcz32, &qz32, &rz32);
        CHECK(qz32 == UINT32_MAX && rz32 == 0x9abcdef0U, "recip32(d=0) saturation");
    }

    for (i = 0U; i < sizeof(divisors) / sizeof(divisors[0]); i++) {
        uint64_t d = divisors[i];
        safe_pqc_recip64_t rc64;
        safe_pqc_recip64_init(&rc64, d);

        for (j = 0U; j < sizeof(numerators) / sizeof(numerators[0]); j++) {
            uint64_t n = numerators[j];
            uint64_t rq = 0U;
            uint64_t rr = 0U;
            uint64_t cq = 0U;
            uint64_t cr = 0U;

            verify_divmod64_algebraic(n, d);
            safe_pqc_ct_divmod64(n, d, &cq, &cr);
            safe_pqc_recip64_apply(n, &rc64, &rq, &rr);
            CHECK(rq == cq && rr == cr, "recip64 matches ct_divmod64");

            verify_divmod128_algebraic(UINT64_C(0), n, d);
            verify_divmod128_algebraic(d - UINT64_C(1), n, d);
            if (d >= UINT64_C(2)) {
                verify_divmod128_algebraic(d >> 1, n, d);
            }
        }

        if (d <= UINT64_C(0xffffffff)) {
            safe_pqc_recip32_t rc32;
            safe_pqc_recip32_init(&rc32, (uint32_t)d);
            for (j = 0U; j < 6U; j++) {
                uint32_t n32 = (uint32_t)numerators[j];
                uint32_t rq32 = 0U;
                uint32_t rr32 = 0U;
                uint64_t cq64 = 0U;
                uint64_t cr64 = 0U;
                safe_pqc_ct_divmod64((uint64_t)n32, d, &cq64, &cr64);
                safe_pqc_recip32_apply(n32, &rc32, &rq32, &rr32);
                CHECK(rq32 == (uint32_t)cq64 && rr32 == (uint32_t)cr64, "recip32 matches ct_divmod64");
            }
        }
    }

    /* Compile-time constant macro verification for ML-KEM q=3329 and Falcon q=12289 */
    {
        uint32_t q32 = 0U;
        uint32_t r32 = 0U;
        safe_pqc_recip32_divmod(
            UINT32_MAX,
            3329U,
            SAFE_PQC_RECIP32_MUL(3329U),
            SAFE_PQC_RECIP32_SHIFT(3329U),
            &q32,
            &r32
        );
        CHECK(q32 == 1290167U && r32 == 1352U, "compile-time recip32(3329)");

        safe_pqc_recip32_divmod(
            UINT32_MAX,
            12289U,
            SAFE_PQC_RECIP32_MUL(12289U),
            SAFE_PQC_RECIP32_SHIFT(12289U),
            &q32,
            &r32
        );
        CHECK(q32 == 349496U && r32 == 10951U, "compile-time recip32(12289)");

        safe_pqc_recip32_divmod(
            UINT32_MAX,
            2U,
            SAFE_PQC_RECIP32_MUL(2U),
            SAFE_PQC_RECIP32_SHIFT(2U),
            &q32,
            &r32
        );
        CHECK(q32 == 0x7fffffffU && r32 == 1U, "compile-time recip32(2)");

        safe_pqc_recip32_divmod(
            UINT32_MAX,
            0x80000001U,
            SAFE_PQC_RECIP32_MUL(0x80000001U),
            SAFE_PQC_RECIP32_SHIFT(0x80000001U),
            &q32,
            &r32
        );
        CHECK(q32 == 1U && r32 == 0x7ffffffeU, "compile-time recip32(2^31+1)");

        safe_pqc_recip32_divmod(
            UINT32_MAX,
            UINT32_MAX,
            SAFE_PQC_RECIP32_MUL(UINT32_MAX),
            SAFE_PQC_RECIP32_SHIFT(UINT32_MAX),
            &q32,
            &r32
        );
        CHECK(q32 == 1U && r32 == 0U, "compile-time recip32(UINT32_MAX)");
    }

    rng.state = UINT64_C(0x7465737464697631);
    for (i = 0U; i < 4000U; i++) {
        uint64_t n = splitmix64_next(&rng);
        uint64_t d = splitmix64_next(&rng);
        uint64_t hi;
        if ((i & 1U) != 0U) {
            d |= UINT64_C(1) << 63;
        } else if (d == UINT64_C(0)) {
            d = UINT64_C(1);
        }
        verify_divmod64_algebraic(n, d);
        hi = safe_pqc_ct_mod64(splitmix64_next(&rng), d);
        verify_divmod128_algebraic(hi, n, d);
    }

    /* StepLinear cyclic check */
    {
        uint64_t idx = UINT64_C(0);
        for (i = 0U; i < 365U; i++) {
            idx = safe_pqc_step_linear(idx, UINT64_C(365));
        }
        CHECK(idx == UINT64_C(0), "step_linear full period wrap");
    }

    /* Theorem 2.1 oversized-prime coprime unit check (0 GCD inside generator) */
    for (i = 0U; i < 1000U; i++) {
        uint64_t raw = splitmix64_next(&rng);
        uint64_t n_sec = (raw & UINT64_C(0x7fffffffffffffff)) + UINT64_C(2);
        uint32_t i0 = (uint32_t)splitmix64_next(&rng);
        uint32_t i1 = (uint32_t)splitmix64_next(&rng);
        uint32_t i2 = (uint32_t)splitmix64_next(&rng);
        uint64_t u = safe_pqc_coprime_unit64(n_sec, i0, i1, i2);
        CHECK(u >= UINT64_C(1) && u < n_sec, "coprime_unit64 range [1, n_sec)");
        CHECK(binary_gcd64(u, n_sec) == UINT64_C(1), "coprime_unit64 gcd == 1");
    }
}

static void verify_isqrt128_algebraic(uint64_t x_hi, uint64_t x_lo) {
    uint64_t sticky = UINT64_C(0);
    uint64_t r = safe_posit64_isqrt128(x_hi, x_lo, &sticky);
    uint64_t sq_hi = UINT64_C(0);
    uint64_t sq_lo = UINT64_C(0);
    uint64_t want_sticky;

    safe_pqc_mul64_u128(r, r, &sq_hi, &sq_lo);
    CHECK(sq_hi < x_hi || (sq_hi == x_hi && sq_lo <= x_lo), "isqrt128 r^2 <= x");
    want_sticky = (sq_hi != x_hi || sq_lo != x_lo) ? UINT64_C(1) : UINT64_C(0);
    CHECK(sticky == want_sticky, "isqrt128 sticky exactness");

    if (r < UINT64_MAX) {
        uint64_t n_hi = UINT64_C(0);
        uint64_t n_lo = UINT64_C(0);
        safe_pqc_mul64_u128(r + UINT64_C(1), r + UINT64_C(1), &n_hi, &n_lo);
        CHECK(n_hi > x_hi || (n_hi == x_hi && n_lo > x_lo), "isqrt128 (r+1)^2 > x");
    }
}

typedef struct {
    unsigned       es;
    safe_posit64_t a;
    safe_posit64_t b;
    safe_posit64_t add_ab;
    safe_posit64_t sub_ab;
    safe_posit64_t mul_ab;
    safe_posit64_t div_ab;
    safe_posit64_t sqrt_a;
    safe_posit64_t quire_dot;
} posit_kat_vec_t;

static const posit_kat_vec_t posit_golden_kats[] = {
    { 1U, UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x5000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000) },
    { 1U, UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4000000000000000), UINT64_C(0x56487ed5110b4612), UINT64_C(0x3921fb54442d1846), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4561069631a101d6), UINT64_C(0x5fc8cbb1a2b349cb) },
    { 1U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x4000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x7fffffffffffffff) },
    { 1U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0xc000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x7fffffffffffffff) },
    { 1U, UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000002), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001), UINT64_C(0x4000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000001) },
    { 1U, UINT64_C(0x0000000000000001), UINT64_C(0xffffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000002), UINT64_C(0xffffffffffffffff), UINT64_C(0xc000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000001) },
    { 1U, UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x5000000000000000) },
    { 1U, UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0xc000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0xc000000000000000) },
    { 1U, UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0xc000000000000000) },
    { 1U, UINT64_C(0x3fffffffffffffff), UINT64_C(0x4000000000000001), UINT64_C(0x5000000000000000), UINT64_C(0xfffffffec0000000), UINT64_C(0x4000000000000000), UINT64_C(0x3ffffffffffffffd), UINT64_C(0x3fffffffffffffff), UINT64_C(0x3ffffffffffffff9) },
    { 1U, UINT64_C(0x5999c327a9c26320), UINT64_C(0x4800000000000000), UINT64_C(0x616670c9ea7098c8), UINT64_C(0x4b33864f5384c640), UINT64_C(0x6199a92edfa8e52c), UINT64_C(0x51112cc51bd6ecc0), UINT64_C(0x4c9f3d00922b3b8e), UINT64_C(0x6b30ca475a919e4c) },
    { 1U, UINT64_C(0x867ff80000000000), UINT64_C(0x7740400000000000), UINT64_C(0x8940200000000000), UINT64_C(0x8557f40000000000), UINT64_C(0x80da7b97f8000000), UINT64_C(0xb11b45ae2621fed4), UINT64_C(0x8000000000000000), UINT64_C(0x7f46d7edfa000000) },
    { 1U, UINT64_C(0x7fffc00000000000), UINT64_C(0x8000500000000000), UINT64_C(0x7fff800000000000), UINT64_C(0x7fffcc0000000000), UINT64_C(0x8000000050000000), UINT64_C(0xbaaaaaaaaaaaaaab), UINT64_C(0x7fc0000000000000), UINT64_C(0x7fffffff98000000) },
    { 1U, UINT64_C(0x6eed773319a4b2c5), UINT64_C(0xb41298ef77123409), UINT64_C(0x6d2ea0c21115d606), UINT64_C(0x702b1369088ce3e1), UINT64_C(0x8d7c724f00cf7067), UINT64_C(0x9772a0010dcc653e), UINT64_C(0x5ee8b45b3bad2c4d), UINT64_C(0x7baadb5b422ac4f4) },
    { 2U, UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4800000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000) },
    { 2U, UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4000000000000000), UINT64_C(0x50487ed5110b4612), UINT64_C(0x4890fdaa22168c23), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x462dfc48da77b554), UINT64_C(0x5c02ddcf67a89235) },
    { 2U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x4000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x7fffffffffffffff) },
    { 2U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0xc000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x7fffffffffffffff) },
    { 2U, UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001), UINT64_C(0x4000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000001) },
    { 2U, UINT64_C(0x0000000000000001), UINT64_C(0xffffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001), UINT64_C(0xffffffffffffffff), UINT64_C(0xc000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000001) },
    { 2U, UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4800000000000000) },
    { 2U, UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0xc000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0xc000000000000000) },
    { 2U, UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0xc000000000000000) },
    { 2U, UINT64_C(0x3fffffffffffffff), UINT64_C(0x4000000000000001), UINT64_C(0x4800000000000000), UINT64_C(0xffff500000000000), UINT64_C(0x4000000000000000), UINT64_C(0x3ffffffffffffffd), UINT64_C(0x3fffffffffffffff), UINT64_C(0x3ffffffffffffff9) },
    { 2U, UINT64_C(0x5999c327a9c26320), UINT64_C(0x4800000000000000), UINT64_C(0x5b99c327a9c26320), UINT64_C(0x5733864f5384c640), UINT64_C(0x60cce193d4e13190), UINT64_C(0x5199c327a9c26320), UINT64_C(0x4c64da4cd9cae73d), UINT64_C(0x6a1c5d6cbc7ca793) },
    { 2U, UINT64_C(0x867ff80000000000), UINT64_C(0x7740400000000000), UINT64_C(0x86e8000000000000), UINT64_C(0x8617f00000000000), UINT64_C(0x80d8fc2ff0000000), UINT64_C(0xb13be7b3199b9192), UINT64_C(0x8000000000000000), UINT64_C(0x7f615c57fc000000) },
    { 2U, UINT64_C(0x7fffc00000000000), UINT64_C(0x8000500000000000), UINT64_C(0x7fffb00000000000), UINT64_C(0x7fffc40000000000), UINT64_C(0x8000000050000000), UINT64_C(0xb800000000000000), UINT64_C(0x7fc0000000000000), UINT64_C(0x7fffffffb8000000) },
    { 2U, UINT64_C(0x6eed773319a4b2c5), UINT64_C(0xb41298ef77123409), UINT64_C(0x6ed59c64f892d72d), UINT64_C(0x6f0552013ab68e5d), UINT64_C(0x8d6af9fbb0acad2d), UINT64_C(0x975a7d0c4d6c5605), UINT64_C(0x5ee39771ea00303b), UINT64_C(0x7b819877f6e72818) },
    { 3U, UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4400000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000) },
    { 3U, UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4000000000000000), UINT64_C(0x4d10fdaa22168c23), UINT64_C(0x4c10fdaa22168c23), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x4c90fdaa22168c23), UINT64_C(0x460b49298c7e0e79), UINT64_C(0x59b8a2a038745dab) },
    { 3U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x7fffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x4000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x0000000000000000) },
    { 3U, UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0x0000000000000000), UINT64_C(0x7fffffffffffffff), UINT64_C(0x8000000000000001), UINT64_C(0xc000000000000000), UINT64_C(0x7fffffff80000000), UINT64_C(0x0000000000000000) },
    { 3U, UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000001), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001), UINT64_C(0x4000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000000) },
    { 3U, UINT64_C(0x0000000000000001), UINT64_C(0xffffffffffffffff), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000001), UINT64_C(0xffffffffffffffff), UINT64_C(0xc000000000000000), UINT64_C(0x0000000080000000), UINT64_C(0x0000000000000000) },
    { 3U, UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4400000000000000) },
    { 3U, UINT64_C(0x0000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0xc000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0x0000000000000000), UINT64_C(0xc000000000000000) },
    { 3U, UINT64_C(0x8000000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0xc000000000000000) },
    { 3U, UINT64_C(0x3fffffffffffffff), UINT64_C(0x4000000000000001), UINT64_C(0x4400000000000000), UINT64_C(0xff8c000000000000), UINT64_C(0x4000000000000000), UINT64_C(0x3ffffffffffffffd), UINT64_C(0x3fffffffffffffff), UINT64_C(0x3ffffffffffffff9) },
    { 3U, UINT64_C(0x5999c327a9c26320), UINT64_C(0x4800000000000000), UINT64_C(0x59d9c327a9c26320), UINT64_C(0x5959c327a9c26320), UINT64_C(0x60cce193d4e13190), UINT64_C(0x5199c327a9c26320), UINT64_C(0x4cbbae85fd876016), UINT64_C(0x69f4f2d329522467) },
    { 3U, UINT64_C(0x867ff80000000000), UINT64_C(0x7740400000000000), UINT64_C(0x8693f40000000000), UINT64_C(0x8675f60000000000), UINT64_C(0x80dbfabfc0000000), UINT64_C(0xb19a7ab442592160), UINT64_C(0x8000000000000000), UINT64_C(0x7f5fd1ec19ffc000) },
    { 3U, UINT64_C(0x7fffc00000000000), UINT64_C(0x8000500000000000), UINT64_C(0x7fffbc0000000000), UINT64_C(0x7fffc10000000000), UINT64_C(0x8000000050000000), UINT64_C(0xb800000000000000), UINT64_C(0x7fc0000000000000), UINT64_C(0x8000000060000000) },
    { 3U, UINT64_C(0x6eed773319a4b2c5), UINT64_C(0xb41298ef77123409), UINT64_C(0x6eed577d7d628f0e), UINT64_C(0x6eed96e8b5e6d67c), UINT64_C(0x8d8cab8849fdfa0a), UINT64_C(0x970baa91e8082f78), UINT64_C(0x5ed816715c89b8d4), UINT64_C(0x7b8922e6a73e980a) }
};

static void test_posit64_and_quire512_kats(void) {
    static const uint64_t secret_w[8] = {
        UINT64_C(0x9182736455463728), UINT64_C(0xa293847566574839),
        UINT64_C(0xb3a495867768594a), UINT64_C(0xc4b5a69788796a5b),
        UINT64_C(0xd5c6b7a8998a7b6c), UINT64_C(0xe6d7c8b9aa9b8c7d),
        UINT64_C(0xf7e8d9cabbad9d8e), UINT64_C(0x08f9eadbccbeae9f)
    };
    size_t i;
    unsigned secret_es = 0U;
    safe_posit64_t secret_pi;
    splitmix64_t rng;
    uint64_t digest;
    uint32_t es_idx;

    /* 1. Explicit Golden KAT table */
    for (i = 0U; i < sizeof(posit_golden_kats) / sizeof(posit_golden_kats[0]); i++) {
        const posit_kat_vec_t *v = &posit_golden_kats[i];
        safe_quire512_t q;
        CHECK(safe_posit64_add(v->a, v->b, v->es) == v->add_ab, "golden posit64_add");
        CHECK(safe_posit64_sub(v->a, v->b, v->es) == v->sub_ab, "golden posit64_sub");
        CHECK(safe_posit64_mul(v->a, v->b, v->es) == v->mul_ab, "golden posit64_mul");
        CHECK(safe_posit64_div(v->a, v->b, v->es) == v->div_ab, "golden posit64_div");
        CHECK(safe_posit64_sqrt(v->a, v->es) == v->sqrt_a, "golden posit64_sqrt");

        safe_quire512_init(&q);
        safe_quire512_add_product(&q, v->a, v->a, v->es);
        safe_quire512_sub_product(&q, v->b, v->b, v->es);
        safe_quire512_add_posit(&q, v->a, v->es);
        CHECK(safe_quire512_to_posit(&q, v->es) == v->quire_dot, "golden quire512_to_posit");
        safe_quire512_wipe(&q);
    }

    /* 2. Pi, Gauss Circle Floor, and Secret Pi Cross-Arch KATs */
    CHECK(safe_posit64_pi(1U) == UINT64_C(0x5921fb54442d1847), "posit64_pi(1)");
    CHECK(safe_posit64_pi(2U) == UINT64_C(0x4c90fdaa22168c23), "posit64_pi(2)");
    CHECK(safe_posit64_pi(3U) == UINT64_C(0x46487ed5110b4612), "posit64_pi(3)");

    CHECK(safe_posit64_gauss_circle_floor(3 * 183) == 350, "gauss_circle_floor(512b)");
    CHECK(safe_posit64_gauss_circle_floor(3 * 365) == 698, "gauss_circle_floor(1024b)");
    CHECK(safe_posit64_gauss_circle_floor(3 * 730) == 1395, "gauss_circle_floor(2048b)");

    secret_pi = safe_posit64_derive_secret_pi(secret_w, &secret_es);
    CHECK(secret_pi == UINT64_C(0x5999c327a9c26320) && secret_es == 1U, "derive_secret_pi KAT");

    /* 3. Signed Floor, Trunc, and Round-to-Nearest-Even tie-breaks */
    {
        safe_posit64_t half = safe_posit64_from_scaled_i64(1, -1, 2U);      /* +0.5 */
        safe_posit64_t mhalf = safe_posit64_from_scaled_i64(-1, -1, 2U);    /* -0.5 */
        safe_posit64_t three_h = safe_posit64_from_scaled_i64(3, -1, 2U);   /* +1.5 */
        safe_posit64_t mthree_h = safe_posit64_from_scaled_i64(-3, -1, 2U); /* -1.5 */
        safe_posit64_t five_h = safe_posit64_from_scaled_i64(5, -1, 2U);    /* +2.5 */
        safe_posit64_t mfive_h = safe_posit64_from_scaled_i64(-5, -1, 2U);  /* -2.5 */

        CHECK(safe_posit64_es2_floor_i64(half) == 0, "floor(+0.5)");
        CHECK(safe_posit64_es2_floor_i64(mhalf) == -1, "floor(-0.5)");
        CHECK(safe_posit64_es2_trunc_i64(mhalf) == 0, "trunc(-0.5)");
        CHECK(safe_posit64_es2_round_even_i64(half) == 0, "rne(+0.5) -> 0");
        CHECK(safe_posit64_es2_round_even_i64(mhalf) == 0, "rne(-0.5) -> 0");
        CHECK(safe_posit64_es2_round_even_i64(three_h) == 2, "rne(+1.5) -> 2");
        CHECK(safe_posit64_es2_round_even_i64(mthree_h) == -2, "rne(-1.5) -> -2");
        CHECK(safe_posit64_es2_round_even_i64(five_h) == 2, "rne(+2.5) -> 2");
        CHECK(safe_posit64_es2_round_even_i64(mfive_h) == -2, "rne(-2.5) -> -2");

        /* Extreme scale_offset and INT64_MIN / NaR signed-conversion boundaries */
        CHECK(safe_posit64_from_scaled_i64(0, INT32_MIN, 2U) == SAFE_POSIT64_ZERO,
              "from_scaled_i64(0, INT32_MIN)");
        CHECK(safe_posit64_from_scaled_i64(2, INT32_MAX, 2U) == SAFE_POSIT64_MAX,
              "from_scaled_i64(2, INT32_MAX)");
        CHECK(safe_posit64_from_scaled_i64(-2, INT32_MAX, 2U) == safe_posit64_neg(SAFE_POSIT64_MAX),
              "from_scaled_i64(-2, INT32_MAX)");
        CHECK(safe_posit64_from_scaled_i64(1, INT32_MIN, 2U) == SAFE_POSIT64_MIN,
              "from_scaled_i64(1, INT32_MIN)");
        CHECK(safe_posit64_es2_floor_i64(safe_posit64_es2_from_i64(INT64_MIN)) == INT64_MIN,
              "floor_i64(INT64_MIN)");
        CHECK(safe_posit64_es2_trunc_i64(safe_posit64_es2_from_i64(INT64_MIN)) == INT64_MIN,
              "trunc_i64(INT64_MIN)");
        CHECK(safe_posit64_es2_round_even_i64(safe_posit64_es2_from_i64(INT64_MIN)) == INT64_MIN,
              "round_even_i64(INT64_MIN)");
        CHECK(safe_posit64_es2_floor_i64(SAFE_POSIT64_NAR) == INT64_MIN,
              "floor_i64(NaR)");
        CHECK(safe_posit64_eq(SAFE_POSIT64_NAR, SAFE_POSIT64_NAR) == UINT64_C(0),
              "posit64_eq(NaR, NaR) == false");
        CHECK(safe_posit64_lt(SAFE_POSIT64_NAR, SAFE_POSIT64_ONE) == UINT64_C(0),
              "posit64_lt(NaR, 1) == false");
        CHECK(safe_posit64_le(SAFE_POSIT64_ONE, SAFE_POSIT64_NAR) == UINT64_C(0),
              "posit64_le(1, NaR) == false");
    }

    /* 4. Full-domain 128-bit integer square root boundary & PRNG verification */
    verify_isqrt128_algebraic(UINT64_C(0), UINT64_C(0));
    verify_isqrt128_algebraic(UINT64_C(0), UINT64_C(1));
    verify_isqrt128_algebraic(UINT64_C(0), UINT64_C(2));
    verify_isqrt128_algebraic(UINT64_C(0), UINT64_MAX);
    verify_isqrt128_algebraic(UINT64_MAX - UINT64_C(1), UINT64_C(1));
    verify_isqrt128_algebraic(UINT64_MAX - UINT64_C(1), UINT64_C(2));
    verify_isqrt128_algebraic(UINT64_MAX, UINT64_MAX);

    rng.state = UINT64_C(0x6973717274313238);
    for (i = 0U; i < 3000U; i++) {
        uint64_t xh = splitmix64_next(&rng);
        uint64_t xl = splitmix64_next(&rng);
        if ((i & 1U) == 0U) {
            xh = safe_pqc_ct_shr64(xh, (uint32_t)(i & 63U));
        }
        verify_isqrt128_algebraic(xh, xl);
    }

    /* 5. Quire512 240-bit dynamic-range exact cancellation */
    for (es_idx = 1U; es_idx <= 3U; es_idx++) {
        safe_quire512_t q;
        safe_posit64_t big_p = safe_posit64_encode(0U, 120, UINT64_C(1) << 63, UINT64_C(0), es_idx);
        safe_posit64_t tiny_p = safe_posit64_encode(0U, -120, UINT64_C(0xc000000000000000), UINT64_C(0), es_idx);
        safe_quire512_init(&q);
        safe_quire512_add_product(&q, big_p, SAFE_POSIT64_ONE, es_idx);
        safe_quire512_sub_posit(&q, tiny_p, es_idx);
        safe_quire512_sub_product(&q, big_p, SAFE_POSIT64_ONE, es_idx);
        CHECK(safe_quire512_to_posit(&q, es_idx) == safe_posit64_neg(tiny_p), "quire512 240-bit cancellation");
    }

    /* 6. 4,096-round SplitMix64 Cross-KAT Digest Check */
    rng.state = UINT64_C(0x5341464550514331);
    digest = UINT64_C(0xcbf29ce484222325);
    es_idx = 0U;
    for (i = 0U; i < 4096U; i++) {
        unsigned es = (unsigned)(es_idx + 1U);
        safe_posit64_t a = (safe_posit64_t)splitmix64_next(&rng);
        safe_posit64_t b = (safe_posit64_t)splitmix64_next(&rng);
        safe_posit64_t c;
        safe_posit64_t d;
        safe_quire512_t q;
        uint64_t div_d;
        uint64_t dq = 0U;
        uint64_t dr = 0U;
        uint64_t hi128;
        uint64_t q128 = 0U;
        uint64_t r128 = 0U;

        es_idx = safe_pqc_step_linear32(es_idx, 3U);

        digest = fnv1a_mix_u64(digest, safe_posit64_add(a, b, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_sub(a, b, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_mul(a, b, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_div(a, b, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_sqrt(a, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_floor_u64(a, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_from_i64((int64_t)a, es));
        digest = fnv1a_mix_u64(digest, safe_posit64_from_u64((uint64_t)b, es));
        digest = fnv1a_mix_u64(digest, (uint64_t)safe_posit64_floor_i64(a, es));
        digest = fnv1a_mix_u64(digest, (uint64_t)safe_posit64_trunc_i64(a, es));
        digest = fnv1a_mix_u64(digest, (uint64_t)safe_posit64_round_even_i64(a, es));

        safe_quire512_init(&q);
        safe_quire512_add_product(&q, a, b, es);
        c = (safe_posit64_t)splitmix64_next(&rng);
        d = (safe_posit64_t)splitmix64_next(&rng);
        safe_quire512_sub_product(&q, c, d, es);
        safe_quire512_add_posit(&q, a, es);
        digest = fnv1a_mix_u64(digest, safe_quire512_to_posit(&q, es));

        div_d = safe_pqc_ct_select_u64(safe_pqc_ct_is_zero_u64(d), UINT64_C(1), d);
        safe_pqc_ct_divmod64(a, div_d, &dq, &dr);
        digest = fnv1a_mix_u64(digest, dq);
        digest = fnv1a_mix_u64(digest, dr);

        hi128 = safe_pqc_ct_mod64(b, div_d);
        safe_pqc_ct_divmod128by64(hi128, c, div_d, &q128, &r128);
        digest = fnv1a_mix_u64(digest, q128);
        digest = fnv1a_mix_u64(digest, r128);
    }

    CHECK(digest == UINT64_C(0xf40c65d9c86429f3), "4096-round Cross-KAT digest mismatch");
}

static void test_zeroize_and_stack_wipe(void) {
    uint8_t secret[64];
    size_t i;
    for (i = 0U; i < sizeof(secret); i++) {
        secret[i] = (uint8_t)(0x5aU ^ (uint8_t)i);
    }
    safe_pqc_zeroize(secret, sizeof(secret));
    for (i = 0U; i < sizeof(secret); i++) {
        CHECK(secret[i] == 0U, "safe_pqc_zeroize byte == 0");
    }
    safe_pqc_zeroize(NULL, 0U);
    safe_pqc_wipe_stack(0U);
    safe_pqc_wipe_stack(2048U);
}

int main(void) {
    test_ct_masks_shifts_and_mul128();
    test_ct_divmod_recip_and_coprime();
    test_posit64_and_quire512_kats();
    test_zeroize_and_stack_wipe();
    printf("PASS: safe-pqc common core tests (ct, zero-DIV, posit64, quire512, zeroize)\n");
    return 0;
}
