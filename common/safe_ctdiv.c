/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time branchless 64-bit and 128-by-64-bit unsigned integer division,
 * certified floor-reciprocal setup and reduction, and Theorem 2.1 oversized
 * prime coprime unit generation without hardware division instructions.
 */

#include "../include/safe_pqc.h"

/*
 * 16 largest 64-bit primes below 2^64, cache-line aligned. Every entry exceeds
 * SAFE_PQC_OVERSIZED_PRIME64_MIN = 2^64 - 843 = 0xfffffffffffffcb5ULL.
 */
SAFE_PQC_ALIGN64 const uint64_t safe_pqc_oversized_primes64[16] = {
    UINT64_C(0xfffffffffffffcb5),
    UINT64_C(0xfffffffffffffcc7),
    UINT64_C(0xfffffffffffffd19),
    UINT64_C(0xfffffffffffffe09),
    UINT64_C(0xfffffffffffffe3b),
    UINT64_C(0xfffffffffffffe57),
    UINT64_C(0xfffffffffffffe95),
    UINT64_C(0xfffffffffffffe9f),
    UINT64_C(0xfffffffffffffebd),
    UINT64_C(0xfffffffffffffee9),
    UINT64_C(0xfffffffffffffeff),
    UINT64_C(0xffffffffffffff43),
    UINT64_C(0xffffffffffffff4d),
    UINT64_C(0xffffffffffffffa1),
    UINT64_C(0xffffffffffffffad),
    UINT64_C(0xffffffffffffffc5)
};

void safe_pqc_ct_divmod64(uint64_t n, uint64_t d, uint64_t *q_out, uint64_t *r_out) {
    uint64_t rem = UINT64_C(0);
    uint64_t q = UINT64_C(0);
    uint64_t cur = n;
    unsigned step;

    for (step = 0U; step < 64U; step++) {
        uint64_t carry = rem >> 63;
        uint64_t next_bit = cur >> 63;
        uint64_t borrow = UINT64_C(0);
        uint64_t diff;
        uint64_t take;
        uint64_t mask;

        cur <<= 1;
        rem = (rem << 1) | next_bit;
        diff = safe_pqc_sub64_borrow(rem, d, UINT64_C(0), &borrow);
        take = carry | (borrow ^ UINT64_C(1));
        mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
        rem ^= (rem ^ diff) & mask;
        q = (q << 1) | take;
    }

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = rem;
    }
}

uint64_t safe_pqc_ct_div64(uint64_t n, uint64_t d) {
    uint64_t q;
    uint64_t r;
    safe_pqc_ct_divmod64(n, d, &q, &r);
    (void)r;
    return q;
}

uint64_t safe_pqc_ct_mod64(uint64_t n, uint64_t d) {
    uint64_t rem = UINT64_C(0);
    uint64_t cur = n;
    unsigned step;

    for (step = 0U; step < 64U; step++) {
        uint64_t carry = rem >> 63;
        uint64_t next_bit = cur >> 63;
        uint64_t borrow = UINT64_C(0);
        uint64_t diff;
        uint64_t take;
        uint64_t mask;

        cur <<= 1;
        rem = (rem << 1) | next_bit;
        diff = safe_pqc_sub64_borrow(rem, d, UINT64_C(0), &borrow);
        take = carry | (borrow ^ UINT64_C(1));
        mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
        rem ^= (rem ^ diff) & mask;
    }

    return rem;
}

void safe_pqc_ct_divmod128by64(
    uint64_t hi,
    uint64_t lo,
    uint64_t d,
    uint64_t *q_out,
    uint64_t *r_out
) {
    uint64_t rem = hi;
    uint64_t q = UINT64_C(0);
    uint64_t cur = lo;
    unsigned step;

    for (step = 0U; step < 64U; step++) {
        uint64_t carry = rem >> 63;
        uint64_t next_bit = cur >> 63;
        uint64_t borrow = UINT64_C(0);
        uint64_t diff;
        uint64_t take;
        uint64_t mask;

        cur <<= 1;
        rem = (rem << 1) | next_bit;
        diff = safe_pqc_sub64_borrow(rem, d, UINT64_C(0), &borrow);
        take = carry | (borrow ^ UINT64_C(1));
        mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
        rem ^= (rem ^ diff) & mask;
        q = (q << 1) | take;
    }

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = rem;
    }
}

void safe_pqc_recip32_init(safe_pqc_recip32_t *rc, uint32_t d) {
    uint32_t is_zero = safe_pqc_ct_is_zero_u32(d);
    uint32_t is_one = safe_pqc_ct_eq_u32(d, UINT32_C(1));
    uint32_t safe_d = safe_pqc_ct_select_u32(is_zero | is_one, UINT32_C(2), d);
    unsigned lz = safe_pqc_ct_clz32(safe_d - UINT32_C(1));
    unsigned s = 31U - lz;
    uint64_t num = safe_pqc_ct_shl64(UINT64_C(1), (uint32_t)(32U + s));
    uint64_t q64 = safe_pqc_ct_div64(num, (uint64_t)safe_d);

    rc->d = d;
    rc->recip = (uint32_t)q64;
    rc->shift = s;
    rc->is_one_mask = is_one;
}

void safe_pqc_recip32_apply(
    uint32_t n,
    const safe_pqc_recip32_t *rc,
    uint32_t *q_out,
    uint32_t *r_out
) {
    uint32_t q = 0U;
    uint32_t r = 0U;
    uint32_t is_zero_mask = safe_pqc_ct_is_zero_u32(rc->d);
    uint32_t safe_d = safe_pqc_ct_select_u32(is_zero_mask | rc->is_one_mask, UINT32_C(2), rc->d);

    safe_pqc_recip32_divmod(n, safe_d, rc->recip, rc->shift, &q, &r);
    q = safe_pqc_ct_select_u32(rc->is_one_mask, n, q);
    r = safe_pqc_ct_select_u32(rc->is_one_mask, UINT32_C(0), r);
    q = safe_pqc_ct_select_u32(is_zero_mask, UINT32_MAX, q);
    r = safe_pqc_ct_select_u32(is_zero_mask, n, r);

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = r;
    }
}

void safe_pqc_recip64_init(safe_pqc_recip64_t *rc, uint64_t d) {
    uint64_t is_zero = safe_pqc_ct_is_zero_u64(d);
    uint64_t is_one = safe_pqc_ct_eq_u64(d, UINT64_C(1));
    uint64_t safe_d = safe_pqc_ct_select_u64(is_zero | is_one, UINT64_C(2), d);
    unsigned lz = safe_pqc_ct_clz64(safe_d - UINT64_C(1));
    unsigned s = 63U - lz;
    uint64_t hi = safe_pqc_ct_shl64(UINT64_C(1), (uint32_t)s);
    uint64_t q64 = UINT64_C(0);
    uint64_t r64 = UINT64_C(0);

    safe_pqc_ct_divmod128by64(hi, UINT64_C(0), safe_d, &q64, &r64);
    (void)r64;

    rc->d = d;
    rc->recip = q64;
    rc->shift = s;
    rc->is_one_mask = is_one;
}

void safe_pqc_recip64_apply(
    uint64_t n,
    const safe_pqc_recip64_t *rc,
    uint64_t *q_out,
    uint64_t *r_out
) {
    uint64_t q = UINT64_C(0);
    uint64_t r = UINT64_C(0);
    uint64_t is_zero_mask = safe_pqc_ct_is_zero_u64(rc->d);
    uint64_t safe_d = safe_pqc_ct_select_u64(is_zero_mask | rc->is_one_mask, UINT64_C(2), rc->d);

    safe_pqc_recip64_divmod(n, safe_d, rc->recip, rc->shift, &q, &r);
    q = safe_pqc_ct_select_u64(rc->is_one_mask, n, q);
    r = safe_pqc_ct_select_u64(rc->is_one_mask, UINT64_C(0), r);
    q = safe_pqc_ct_select_u64(is_zero_mask, UINT64_MAX, q);
    r = safe_pqc_ct_select_u64(is_zero_mask, n, r);

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = r;
    }
}

static uint64_t safe_pqc_mulmod64_ct(uint64_t a_lt_m, uint64_t b_lt_m, uint64_t m) {
    uint64_t hi;
    uint64_t lo;
    uint64_t q_unused;
    uint64_t rem;
    safe_pqc_mul64_u128(a_lt_m, b_lt_m, &hi, &lo);
    safe_pqc_ct_divmod128by64(hi, lo, m, &q_unused, &rem);
    (void)q_unused;
    return rem;
}

uint64_t safe_pqc_coprime_unit64_custom(
    uint64_t n_secret,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2,
    const uint64_t q_table[16]
) {
    uint32_t s0 = idx0 & UINT32_C(15);
    uint32_t s1 = idx1 & UINT32_C(15);
    uint32_t s2 = idx2 & UINT32_C(15);
    uint64_t q0 = UINT64_C(0);
    uint64_t q1 = UINT64_C(0);
    uint64_t q2 = UINT64_C(0);
    uint32_t i;

    for (i = 0U; i < 16U; i++) {
        uint64_t entry = q_table[i];
        uint64_t m0 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(i, s0));
        uint64_t m1 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(i, s1));
        uint64_t m2 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(i, s2));
        q0 = safe_pqc_ct_select_u64(m0, entry, q0);
        q1 = safe_pqc_ct_select_u64(m1, entry, q1);
        q2 = safe_pqc_ct_select_u64(m2, entry, q2);
    }

    {
        uint64_t is_zero = safe_pqc_ct_is_zero_u64(n_secret);
        uint64_t safe_n = safe_pqc_ct_select_u64(is_zero, UINT64_C(1), n_secret);
        uint64_t r0 = safe_pqc_ct_mod64(q0, safe_n);
        uint64_t r1 = safe_pqc_ct_mod64(q1, safe_n);
        uint64_t r2 = safe_pqc_ct_mod64(q2, safe_n);
        uint64_t r01 = safe_pqc_mulmod64_ct(r0, r1, safe_n);
        uint64_t u = safe_pqc_mulmod64_ct(r01, r2, safe_n);
        return safe_pqc_ct_select_u64(is_zero, UINT64_C(0), u);
    }
}

uint64_t safe_pqc_coprime_unit64(
    uint64_t n_secret,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2
) {
    return safe_pqc_coprime_unit64_custom(
        n_secret,
        idx0,
        idx1,
        idx2,
        safe_pqc_oversized_primes64
    );
}
