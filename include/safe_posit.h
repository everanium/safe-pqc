/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-DIV, zero-FPU ISO C99 64-bit Gustafson Posit arithmetic
 * parameterized by exponent width es in {1, 2, 3} (plus es = 0) and 512-bit
 * two's-complement fixed-point quire accumulator with single final
 * Round-to-Nearest-Even rounding.
 */

#ifndef SAFE_POSIT_H
#define SAFE_POSIT_H

#include "safe_pqc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t safe_posit64_t;

#define SAFE_POSIT64_ZERO UINT64_C(0x0000000000000000)
#define SAFE_POSIT64_NAR  UINT64_C(0x8000000000000000)
#define SAFE_POSIT64_MAX  UINT64_C(0x7fffffffffffffff)
#define SAFE_POSIT64_MIN  UINT64_C(0x0000000000000001)
#define SAFE_POSIT64_ONE  UINT64_C(0x4000000000000000)

/*
 * 512-bit two's-complement fixed-point accumulator (8 little-endian 64-bit
 * limbs) with binary point at bit 256 (bit 0 of w[4] has weight 2^0 = 1).
 */
typedef struct {
    uint64_t w[8];
} safe_quire512_t;

#define SAFE_QUIRE512_FRAC_BITS 256

typedef struct {
    uint32_t sign;
    int32_t  k;
    uint32_t e;
    int32_t  scale;
    uint64_t norm_m;
} safe_posit64_decoded_t;

extern const safe_quire512_t safe_quire512_pi;
extern const uint64_t safe_posit64_pi_deep_frac[4];

/* =========================================================================
 * Posit64 Unary Helpers and Constant-Time Predicates
 * ========================================================================= */

SAFE_PQC_INLINE safe_posit64_t safe_posit64_neg(safe_posit64_t a) {
    return (safe_posit64_t)(UINT64_C(0) - (uint64_t)a);
}

SAFE_PQC_INLINE uint64_t safe_posit64_is_nar(safe_posit64_t a) {
    return safe_pqc_ct_eq_u64((uint64_t)a, SAFE_POSIT64_NAR);
}

SAFE_PQC_INLINE uint64_t safe_posit64_is_zero(safe_posit64_t a) {
    return safe_pqc_ct_is_zero_u64((uint64_t)a);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_abs(safe_posit64_t a) {
    uint64_t neg_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((uint64_t)a >> 63));
    return safe_pqc_ct_select_u64(neg_mask, safe_posit64_neg(a), a);
}

/*
 * Constant-time posit64 relational predicates. Any comparison involving NaR
 * evaluates to 0 (false); non-NaR posit64 values follow signed two's-complement
 * ordering identically across all es values.
 */
SAFE_PQC_INLINE uint64_t safe_posit64_eq(safe_posit64_t a, safe_posit64_t b) {
    uint64_t any_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    return safe_pqc_ct_eq_u64(a, b) & ~any_nar;
}

SAFE_PQC_INLINE uint64_t safe_posit64_lt(safe_posit64_t a, safe_posit64_t b) {
    uint64_t any_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    uint64_t ua = (uint64_t)a ^ UINT64_C(0x8000000000000000);
    uint64_t ub = (uint64_t)b ^ UINT64_C(0x8000000000000000);
    return safe_pqc_ct_lt_u64(ua, ub) & ~any_nar;
}

SAFE_PQC_INLINE uint64_t safe_posit64_le(safe_posit64_t a, safe_posit64_t b) {
    uint64_t any_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    uint64_t ua = (uint64_t)a ^ UINT64_C(0x8000000000000000);
    uint64_t ub = (uint64_t)b ^ UINT64_C(0x8000000000000000);
    return safe_pqc_ct_le_u64(ua, ub) & ~any_nar;
}

/* =========================================================================
 * Decode, Encode, Conversions, and Core Arithmetic (common/safe_posit.c)
 * ========================================================================= */

void safe_posit64_decode(safe_posit64_t u, unsigned es, safe_posit64_decoded_t *out);
safe_posit64_t safe_posit64_encode(
    uint32_t sign,
    int32_t scale,
    uint64_t norm_m,
    uint64_t sticky,
    unsigned es
);

safe_posit64_t safe_posit64_from_u64(uint64_t v, unsigned es);
safe_posit64_t safe_posit64_from_i64(int64_t v, unsigned es);
safe_posit64_t safe_posit64_from_scaled_i64(int64_t v, int32_t scale_offset, unsigned es);

uint64_t safe_posit64_floor_u64(safe_posit64_t u, unsigned es);
int64_t  safe_posit64_floor_i64(safe_posit64_t u, unsigned es);
int64_t  safe_posit64_trunc_i64(safe_posit64_t u, unsigned es);
int64_t  safe_posit64_round_even_i64(safe_posit64_t u, unsigned es);

safe_posit64_t safe_posit64_add(safe_posit64_t a, safe_posit64_t b, unsigned es);
safe_posit64_t safe_posit64_sub(safe_posit64_t a, safe_posit64_t b, unsigned es);
safe_posit64_t safe_posit64_mul(safe_posit64_t a, safe_posit64_t b, unsigned es);
safe_posit64_t safe_posit64_div(safe_posit64_t a, safe_posit64_t b, unsigned es);
safe_posit64_t safe_posit64_sqrt(safe_posit64_t a, unsigned es);

/*
 * Computes floor(sqrt(x_hi * 2^64 + x_lo)) across the full 128-bit unsigned
 * domain [0, 2^128 - 1] in 64 fixed restoring iterations without hardware
 * division or multiplications. Stores 1 in *sticky_out when the input is not
 * an exact square and 0 otherwise (when sticky_out != NULL).
 */
uint64_t safe_posit64_isqrt128(uint64_t x_hi, uint64_t x_lo, uint64_t *sticky_out);

safe_posit64_t safe_posit64_pi(unsigned es);
int32_t safe_posit64_gauss_circle_floor(int32_t three_min_px);
safe_posit64_t safe_posit64_derive_secret_pi(const uint64_t w[8], unsigned *es_out);

/* =========================================================================
 * 512-Bit Quire Accumulator Operations (common/safe_posit.c)
 * ========================================================================= */

void safe_quire512_init(safe_quire512_t *q);
void safe_quire512_wipe(safe_quire512_t *q);
void safe_quire512_neg(safe_quire512_t *q);
void safe_quire512_add_posit(safe_quire512_t *q, safe_posit64_t a, unsigned es);
void safe_quire512_sub_posit(safe_quire512_t *q, safe_posit64_t a, unsigned es);
void safe_quire512_add_product(
    safe_quire512_t *q,
    safe_posit64_t a,
    safe_posit64_t b,
    unsigned es
);
void safe_quire512_sub_product(
    safe_quire512_t *q,
    safe_posit64_t a,
    safe_posit64_t b,
    unsigned es
);
safe_posit64_t safe_quire512_to_posit(const safe_quire512_t *q, unsigned es);

/* =========================================================================
 * Canonical es = 2 Inline Wrappers (Standard Posit64 Profile)
 * ========================================================================= */

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_from_u64(uint64_t v) {
    return safe_posit64_from_u64(v, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_from_i64(int64_t v) {
    return safe_posit64_from_i64(v, 2U);
}

SAFE_PQC_INLINE int64_t safe_posit64_es2_floor_i64(safe_posit64_t u) {
    return safe_posit64_floor_i64(u, 2U);
}

SAFE_PQC_INLINE int64_t safe_posit64_es2_trunc_i64(safe_posit64_t u) {
    return safe_posit64_trunc_i64(u, 2U);
}

SAFE_PQC_INLINE int64_t safe_posit64_es2_round_even_i64(safe_posit64_t u) {
    return safe_posit64_round_even_i64(u, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_add(safe_posit64_t a, safe_posit64_t b) {
    return safe_posit64_add(a, b, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_sub(safe_posit64_t a, safe_posit64_t b) {
    return safe_posit64_sub(a, b, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_mul(safe_posit64_t a, safe_posit64_t b) {
    return safe_posit64_mul(a, b, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_div(safe_posit64_t a, safe_posit64_t b) {
    return safe_posit64_div(a, b, 2U);
}

SAFE_PQC_INLINE safe_posit64_t safe_posit64_es2_sqrt(safe_posit64_t a) {
    return safe_posit64_sqrt(a, 2U);
}

#ifdef __cplusplus
}
#endif

#endif /* SAFE_POSIT_H */
