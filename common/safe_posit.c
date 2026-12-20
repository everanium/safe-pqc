/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-DIV, zero-FPU 64-bit Gustafson Posit arithmetic
 * parameterized by es in {1, 2, 3} (plus es = 0) and 512-bit two's-complement
 * fixed-point quire accumulator.
 */

#include "../include/safe_posit.h"

/*
 * Exact 256-bit fractional expansion of pi in quire512 representation:
 * pi = 3 + 0x243f6a8885a308d3_13198a2e03707344_a4093822299f31d0_082efa98ec4e6c89 * 2^-256
 */
const safe_quire512_t safe_quire512_pi = {{
    UINT64_C(0x082efa98ec4e6c89),
    UINT64_C(0xa4093822299f31d0),
    UINT64_C(0x13198a2e03707344),
    UINT64_C(0x243f6a8885a308d3),
    UINT64_C(0x0000000000000003),
    UINT64_C(0x0000000000000000),
    UINT64_C(0x0000000000000000),
    UINT64_C(0x0000000000000000)
}};

/* Bits -512..-257 of pi - 3. */
const uint64_t safe_posit64_pi_deep_frac[4] = {
    UINT64_C(0x3f84d5b5b5470917),
    UINT64_C(0xc0ac29b7c97c50dd),
    UINT64_C(0xbe5466cf34e90c6c),
    UINT64_C(0x452821e638d01377)
};

/* Arithmetic floor right shift of signed int32_t by s in [0, 31] without UB. */
static int32_t safe_posit_ashr_i32(int32_t v, unsigned s) {
    uint32_t uv = (uint32_t)v;
    uint32_t is_neg = uv >> 31;
    uint32_t neg_mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - is_neg);
    uint32_t mag = uv ^ neg_mask;
    uint32_t shifted = safe_pqc_ct_shr32(mag, (uint32_t)s);
    int32_t pos_res = (int32_t)shifted;
    int32_t neg_res = -1 - (int32_t)shifted;
    return (int32_t)safe_pqc_ct_select_u32(neg_mask, (uint32_t)neg_res, (uint32_t)pos_res);
}

static uint64_t safe_posit_rotl64(uint64_t x, unsigned r) {
    unsigned s = r & 63U;
    return (x << s) | (x >> ((64U - s) & 63U));
}

void safe_posit64_decode(safe_posit64_t u, unsigned es, safe_posit64_decoded_t *out) {
    uint64_t is_zero = safe_posit64_is_zero(u);
    uint64_t is_nar = safe_posit64_is_nar(u);
    uint64_t special = is_zero | is_nar;
    uint32_t special32 = (uint32_t)special;
    uint32_t raw_sign = (uint32_t)((uint64_t)u >> 63);
    uint32_t es_c = safe_pqc_ct_select_u32(
        safe_pqc_ct_le_u32((uint32_t)es, 4U),
        (uint32_t)es,
        4U
    );

    uint64_t safe_u = safe_pqc_ct_select_u64(special, SAFE_POSIT64_ONE, (uint64_t)u);
    uint64_t sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (safe_u >> 63));
    uint64_t p = safe_pqc_ct_select_u64(sign_mask, UINT64_C(0) - safe_u, safe_u);

    uint64_t r0 = (p >> 62) & UINT64_C(1);
    uint64_t r0_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - r0);
    uint32_t r0_mask32 = (uint32_t)r0_mask;

    unsigned m_one = safe_pqc_ct_clz64(~(p << 1));
    unsigned m_zero = safe_pqc_ct_clz64(p << 1);
    uint32_t m = safe_pqc_ct_select_u32(r0_mask32, (uint32_t)m_one, (uint32_t)m_zero);

    int32_t k_one = (int32_t)m_one - 1;
    int32_t k_zero = -(int32_t)m_zero;
    int32_t k = (int32_t)safe_pqc_ct_select_u32(r0_mask32, (uint32_t)k_one, (uint32_t)k_zero);

    /* When m >= 62, m + 2 >= 64 and safe_pqc_ct_shl64 returns 0. */
    uint64_t rem = safe_pqc_ct_shl64(p, m + UINT32_C(2));
    uint32_t e = (uint32_t)safe_pqc_ct_shr64(rem, 64U - es_c);
    uint64_t frac_aligned = safe_pqc_ct_shl64(rem, es_c);
    uint64_t norm_m = (UINT64_C(1) << 63) | (frac_aligned >> 1);
    int32_t scale = k * (int32_t)safe_pqc_ct_shl32(UINT32_C(1), es_c) + (int32_t)e;

    out->sign = raw_sign;
    out->k = (int32_t)safe_pqc_ct_select_u32(special32, UINT32_C(0), (uint32_t)k);
    out->e = safe_pqc_ct_select_u32(special32, UINT32_C(0), e);
    out->scale = (int32_t)safe_pqc_ct_select_u32(special32, UINT32_C(0), (uint32_t)scale);
    out->norm_m = safe_pqc_ct_select_u64(special, UINT64_C(0), norm_m);
}

safe_posit64_t safe_posit64_encode(
    uint32_t sign,
    int32_t scale,
    uint64_t norm_m,
    uint64_t sticky,
    unsigned es
) {
    uint64_t is_zero = safe_pqc_ct_is_zero_u64(norm_m);
    uint64_t sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)(sign & UINT32_C(1)));
    uint32_t es_c = safe_pqc_ct_select_u32(
        safe_pqc_ct_le_u32((uint32_t)es, 4U),
        (uint32_t)es,
        4U
    );

    int32_t max_scale = (int32_t)safe_pqc_ct_shl32(UINT32_C(62), es_c);
    uint32_t over_mask32 = safe_pqc_ct_le_i32(max_scale, scale);
    uint32_t under_mask32 = safe_pqc_ct_lt_i32(scale, -max_scale);
    uint64_t over_mask64 = safe_pqc_ct_mask64_from_u32(over_mask32);
    uint64_t under_mask64 = safe_pqc_ct_mask64_from_u32(under_mask32);

    /* Clamp scale to [-max_scale, max_scale - 1] so m stays strictly in [1, 62]. */
    uint32_t clamped_u = safe_pqc_ct_select_u32(over_mask32, (uint32_t)(max_scale - 1), (uint32_t)scale);
    clamped_u = safe_pqc_ct_select_u32(under_mask32, (uint32_t)(-max_scale), clamped_u);

    {
        uint32_t is_neg = clamped_u >> 31;
        uint32_t neg_mask32 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - is_neg);
        uint64_t neg_mask64 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)is_neg);
        uint32_t mag = clamped_u ^ neg_mask32;
        uint32_t shifted = safe_pqc_ct_shr32(mag, es_c);
        uint32_t m = shifted + UINT32_C(1); /* always in [1, 62] */
        uint64_t e = (uint64_t)clamped_u & (safe_pqc_ct_shl64(UINT64_C(1), es_c) - UINT64_C(1));

        uint64_t reg_pos = safe_pqc_ct_shl64(
            safe_pqc_ct_shl64(UINT64_C(1), m) - UINT64_C(1),
            63U - m
        );
        uint64_t reg_neg = safe_pqc_ct_shl64(UINT64_C(1), 62U - m);
        uint64_t reg_pattern = safe_pqc_ct_select_u64(neg_mask64, reg_neg, reg_pos);

        uint64_t frac63 = norm_m << 1;
        uint64_t exp_frac_hi = safe_pqc_ct_shl64(e, 64U - es_c) |
                               safe_pqc_ct_shr64(frac63, es_c);
        uint64_t exp_frac_lo = safe_pqc_ct_shl64(frac63, 64U - es_c) | sticky;

        uint32_t shift = m + UINT32_C(2); /* in [3, 64] */
        uint64_t p = reg_pattern | safe_pqc_ct_shr64(exp_frac_hi, shift);
        uint64_t guard = safe_pqc_ct_shr64(exp_frac_hi, shift - UINT32_C(1)) & UINT64_C(1);
        uint64_t rem_mask = safe_pqc_ct_shl64(UINT64_C(1), shift - UINT32_C(1)) - UINT64_C(1);
        uint64_t rem_sticky = (exp_frac_hi & rem_mask) | exp_frac_lo;

        uint64_t has_sticky = (~safe_pqc_ct_is_zero_u64(rem_sticky)) & UINT64_C(1);
        uint64_t round_up = guard & (has_sticky | (p & UINT64_C(1)));
        p += round_up;

        p = safe_pqc_ct_select_u64(over_mask64, SAFE_POSIT64_MAX, p);
        p = safe_pqc_ct_select_u64(under_mask64, SAFE_POSIT64_MIN, p);
        p = safe_pqc_ct_select_u64(sign_mask, UINT64_C(0) - p, p);
        p = safe_pqc_ct_select_u64(is_zero, SAFE_POSIT64_ZERO, p);
        return (safe_posit64_t)p;
    }
}

safe_posit64_t safe_posit64_from_u64(uint64_t v, unsigned es) {
    uint64_t is_zero = safe_pqc_ct_is_zero_u64(v);
    unsigned lz = safe_pqc_ct_clz64(v);
    int32_t scale = 63 - (int32_t)lz;
    uint64_t norm_m = safe_pqc_ct_shl64(v, (uint32_t)lz);
    norm_m = safe_pqc_ct_select_u64(is_zero, UINT64_C(0), norm_m);
    return safe_posit64_encode(0U, scale, norm_m, UINT64_C(0), es);
}

safe_posit64_t safe_posit64_from_scaled_i64(int64_t v, int32_t scale_offset, unsigned es) {
    uint64_t uv = (uint64_t)v;
    uint64_t is_zero = safe_pqc_ct_is_zero_u64(uv);
    uint32_t sign = (uint32_t)(uv >> 63);
    uint64_t sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)sign);
    uint64_t mag = safe_pqc_ct_select_u64(sign_mask, UINT64_C(0) - uv, uv);
    unsigned lz = safe_pqc_ct_clz64(mag);
    int64_t scale64 = (int64_t)(63 - (int32_t)lz) + (int64_t)scale_offset;
    uint32_t hi_clamp = (uint32_t)safe_pqc_ct_lt_i64(INT64_C(4096), scale64);
    uint32_t lo_clamp = (uint32_t)safe_pqc_ct_lt_i64(scale64, INT64_C(-4096));
    uint32_t scale_u = safe_pqc_ct_select_u32(hi_clamp, UINT32_C(4096), (uint32_t)(uint64_t)scale64);
    int32_t scale;
    uint64_t norm_m;

    scale_u = safe_pqc_ct_select_u32(lo_clamp, (uint32_t)(-4096), scale_u);
    scale = (int32_t)scale_u;
    norm_m = safe_pqc_ct_shl64(mag, (uint32_t)lz);
    norm_m = safe_pqc_ct_select_u64(is_zero, UINT64_C(0), norm_m);
    return safe_posit64_encode(sign, scale, norm_m, UINT64_C(0), es);
}

safe_posit64_t safe_posit64_from_i64(int64_t v, unsigned es) {
    return safe_posit64_from_scaled_i64(v, 0, es);
}

uint64_t safe_posit64_floor_u64(safe_posit64_t u, unsigned es) {
    uint64_t is_zero = safe_posit64_is_zero(u);
    uint64_t is_nar = safe_posit64_is_nar(u);
    uint64_t is_neg = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((uint64_t)u >> 63));
    uint64_t zero_out = is_zero | is_nar | is_neg;

    safe_posit64_decoded_t dec;
    uint32_t neg_scale32;
    uint32_t over_scale32;
    uint64_t neg_scale64;
    uint64_t over_scale64;
    uint32_t shift;
    uint64_t res;

    safe_posit64_decode(u, es, &dec);
    neg_scale32 = safe_pqc_ct_lt_i32(dec.scale, 0);
    over_scale32 = safe_pqc_ct_le_i32(64, dec.scale);
    neg_scale64 = safe_pqc_ct_mask64_from_u32(neg_scale32);
    over_scale64 = safe_pqc_ct_mask64_from_u32(over_scale32);

    shift = (uint32_t)(63 - (int32_t)safe_pqc_ct_select_u32(
        neg_scale32 | over_scale32,
        UINT32_C(0),
        (uint32_t)dec.scale
    ));
    res = safe_pqc_ct_shr64(dec.norm_m, shift);
    res = safe_pqc_ct_select_u64(over_scale64, UINT64_MAX, res);
    res = safe_pqc_ct_select_u64(neg_scale64 | zero_out, UINT64_C(0), res);
    safe_pqc_zeroize(&dec, sizeof(dec));
    return res;
}

int64_t safe_posit64_trunc_i64(safe_posit64_t u, unsigned es) {
    uint64_t is_zero = safe_posit64_is_zero(u);
    uint64_t is_nar = safe_posit64_is_nar(u);
    safe_posit64_decoded_t dec;
    uint64_t sign_mask;
    uint32_t lt0_32;
    uint32_t ge63_32;
    uint64_t lt0_64;
    uint64_t ge63_64;
    uint32_t clamped_scale;
    uint64_t int_mag;
    uint64_t pos_val;
    uint64_t neg_val;
    uint64_t res;

    safe_posit64_decode(u, es, &dec);
    sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)(dec.sign & UINT32_C(1)));
    lt0_32 = safe_pqc_ct_lt_i32(dec.scale, 0);
    ge63_32 = safe_pqc_ct_le_i32(63, dec.scale);
    lt0_64 = safe_pqc_ct_mask64_from_u32(lt0_32);
    ge63_64 = safe_pqc_ct_mask64_from_u32(ge63_32);

    clamped_scale = safe_pqc_ct_select_u32(lt0_32 | ge63_32, UINT32_C(0), (uint32_t)dec.scale);
    int_mag = safe_pqc_ct_shr64(dec.norm_m, 63U - clamped_scale);

    pos_val = safe_pqc_ct_select_u64(ge63_64, UINT64_C(0x7fffffffffffffff), int_mag);
    neg_val = safe_pqc_ct_select_u64(ge63_64, UINT64_C(0x8000000000000000), UINT64_C(0) - int_mag);

    res = safe_pqc_ct_select_u64(sign_mask, neg_val, pos_val);
    res = safe_pqc_ct_select_u64(lt0_64 | is_zero, UINT64_C(0), res);
    res = safe_pqc_ct_select_u64(is_nar, UINT64_C(0x8000000000000000), res);
    safe_pqc_zeroize(&dec, sizeof(dec));
    return (int64_t)res;
}

int64_t safe_posit64_floor_i64(safe_posit64_t u, unsigned es) {
    uint64_t is_zero = safe_posit64_is_zero(u);
    uint64_t is_nar = safe_posit64_is_nar(u);
    safe_posit64_decoded_t dec;
    uint64_t sign_mask;
    uint32_t lt0_32;
    uint32_t ge63_32;
    uint64_t lt0_64;
    uint64_t ge63_64;
    uint32_t clamped_scale;
    uint64_t int_mag;
    uint64_t frac_bits;
    uint64_t has_frac;
    uint64_t pos_val;
    uint64_t neg_mag;
    uint64_t neg_val;
    uint64_t res;

    safe_posit64_decode(u, es, &dec);
    sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)(dec.sign & UINT32_C(1)));
    lt0_32 = safe_pqc_ct_lt_i32(dec.scale, 0);
    ge63_32 = safe_pqc_ct_le_i32(63, dec.scale);
    lt0_64 = safe_pqc_ct_mask64_from_u32(lt0_32);
    ge63_64 = safe_pqc_ct_mask64_from_u32(ge63_32);

    clamped_scale = safe_pqc_ct_select_u32(lt0_32 | ge63_32, UINT32_C(0), (uint32_t)dec.scale);
    int_mag = safe_pqc_ct_shr64(dec.norm_m, 63U - clamped_scale);
    frac_bits = safe_pqc_ct_shl64(dec.norm_m, clamped_scale + UINT32_C(1));
    has_frac = (~safe_pqc_ct_is_zero_u64(frac_bits)) & UINT64_C(1);

    pos_val = safe_pqc_ct_select_u64(ge63_64, UINT64_C(0x7fffffffffffffff), int_mag);
    pos_val = safe_pqc_ct_select_u64(lt0_64, UINT64_C(0), pos_val);

    neg_mag = int_mag + has_frac;
    neg_val = UINT64_C(0) - neg_mag;
    neg_val = safe_pqc_ct_select_u64(ge63_64, UINT64_C(0x8000000000000000), neg_val);
    neg_val = safe_pqc_ct_select_u64(lt0_64, UINT64_C(0xffffffffffffffff), neg_val);

    res = safe_pqc_ct_select_u64(sign_mask, neg_val, pos_val);
    res = safe_pqc_ct_select_u64(is_zero, UINT64_C(0), res);
    res = safe_pqc_ct_select_u64(is_nar, UINT64_C(0x8000000000000000), res);
    safe_pqc_zeroize(&dec, sizeof(dec));
    return (int64_t)res;
}

int64_t safe_posit64_round_even_i64(safe_posit64_t u, unsigned es) {
    uint64_t is_zero = safe_posit64_is_zero(u);
    uint64_t is_nar = safe_posit64_is_nar(u);
    safe_posit64_decoded_t dec;
    uint64_t sign_mask;
    uint32_t lt_m1_32;
    uint32_t eq_m1_32;
    uint32_t ge63_32;
    uint64_t lt_m1_64;
    uint64_t eq_m1_64;
    uint64_t ge63_64;
    uint32_t clamped_scale;
    uint64_t int_mag;
    uint64_t guard;
    uint64_t sticky;
    uint64_t has_sticky;
    uint64_t round_up;
    uint64_t rounded_mag;
    uint64_t m1_gt_half;
    uint64_t pos_over;
    uint64_t pos_val;
    uint64_t neg_val;
    uint64_t res;

    safe_posit64_decode(u, es, &dec);
    sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)(dec.sign & UINT32_C(1)));

    lt_m1_32 = safe_pqc_ct_lt_i32(dec.scale, -1);
    eq_m1_32 = safe_pqc_ct_eq_u32((uint32_t)dec.scale, (uint32_t)(-1));
    ge63_32 = safe_pqc_ct_le_i32(63, dec.scale);

    lt_m1_64 = safe_pqc_ct_mask64_from_u32(lt_m1_32);
    eq_m1_64 = safe_pqc_ct_mask64_from_u32(eq_m1_32);
    ge63_64 = safe_pqc_ct_mask64_from_u32(ge63_32);

    /* Case 0 <= scale <= 62 */
    clamped_scale = safe_pqc_ct_select_u32(
        lt_m1_32 | eq_m1_32 | ge63_32,
        UINT32_C(0),
        (uint32_t)dec.scale
    );
    int_mag = safe_pqc_ct_shr64(dec.norm_m, 63U - clamped_scale);
    guard = safe_pqc_ct_shr64(dec.norm_m, 62U - clamped_scale) & UINT64_C(1);
    sticky = safe_pqc_ct_shl64(dec.norm_m, clamped_scale + UINT32_C(2));
    has_sticky = (~safe_pqc_ct_is_zero_u64(sticky)) & UINT64_C(1);
    round_up = guard & (has_sticky | (int_mag & UINT64_C(1)));
    rounded_mag = int_mag + round_up;

    /* Case scale == -1: |u| in [0.5, 1.0); exact 0.5 rounds to even (0), > 0.5 rounds to 1. */
    m1_gt_half = (~safe_pqc_ct_is_zero_u64(dec.norm_m << 1)) & UINT64_C(1);
    rounded_mag = safe_pqc_ct_select_u64(eq_m1_64, m1_gt_half, rounded_mag);
    rounded_mag = safe_pqc_ct_select_u64(lt_m1_64, UINT64_C(0), rounded_mag);

    pos_over = ge63_64 | safe_pqc_ct_le_u64(UINT64_C(0x8000000000000000), rounded_mag);
    pos_val = safe_pqc_ct_select_u64(pos_over, UINT64_C(0x7fffffffffffffff), rounded_mag);
    neg_val = safe_pqc_ct_select_u64(ge63_64, UINT64_C(0x8000000000000000), UINT64_C(0) - rounded_mag);

    res = safe_pqc_ct_select_u64(sign_mask, neg_val, pos_val);
    res = safe_pqc_ct_select_u64(is_zero, UINT64_C(0), res);
    res = safe_pqc_ct_select_u64(is_nar, UINT64_C(0x8000000000000000), res);
    safe_pqc_zeroize(&dec, sizeof(dec));
    return (int64_t)res;
}

safe_posit64_t safe_posit64_add(safe_posit64_t a, safe_posit64_t b, unsigned es) {
    uint64_t any_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    uint64_t a_zero = safe_posit64_is_zero(a);
    uint64_t b_zero = safe_posit64_is_zero(b);
    uint64_t cancel = safe_pqc_ct_eq_u64(a, safe_posit64_neg(b));

    safe_posit64_decoded_t da;
    safe_posit64_decoded_t db;
    uint32_t sa;
    uint32_t sb;
    int32_t scale_a;
    int32_t scale_b;
    uint64_t ma;
    uint64_t mb;

    safe_posit64_decode(a, es, &da);
    safe_posit64_decode(b, es, &db);

    sa = da.sign;
    sb = db.sign;
    scale_a = da.scale;
    scale_b = db.scale;
    ma = da.norm_m;
    mb = db.norm_m;

    /* Swap so (scale_a, ma) >= (scale_b, mb) in magnitude. */
    {
        uint32_t sc_lt = safe_pqc_ct_lt_i32(scale_a, scale_b);
        uint32_t sc_eq = safe_pqc_ct_eq_u32((uint32_t)scale_a, (uint32_t)scale_b);
        uint32_t m_lt = (uint32_t)safe_pqc_ct_lt_u64(ma, mb);
        uint32_t swap32 = sc_lt | (sc_eq & m_lt);
        uint64_t swap64 = safe_pqc_ct_mask64_from_u32(swap32);

        uint32_t n_sa = safe_pqc_ct_select_u32(swap32, sb, sa);
        uint32_t n_sb = safe_pqc_ct_select_u32(swap32, sa, sb);
        int32_t n_sca = (int32_t)safe_pqc_ct_select_u32(swap32, (uint32_t)scale_b, (uint32_t)scale_a);
        int32_t n_scb = (int32_t)safe_pqc_ct_select_u32(swap32, (uint32_t)scale_a, (uint32_t)scale_b);
        uint64_t n_ma = safe_pqc_ct_select_u64(swap64, mb, ma);
        uint64_t n_mb = safe_pqc_ct_select_u64(swap64, ma, mb);

        sa = n_sa;
        sb = n_sb;
        scale_a = n_sca;
        scale_b = n_scb;
        ma = n_ma;
        mb = n_mb;
    }

    {
        uint32_t diff = (uint32_t)(scale_a - scale_b);
        uint32_t ge64_32 = safe_pqc_ct_le_u32(64U, diff);
        uint32_t ge128_32 = safe_pqc_ct_le_u32(128U, diff);
        uint64_t ge64 = safe_pqc_ct_mask64_from_u32(ge64_32);
        uint64_t ge128 = safe_pqc_ct_mask64_from_u32(ge128_32);

        uint64_t b_hi = safe_pqc_ct_shr64(mb, diff);

        uint64_t b_lo_lt64 = safe_pqc_ct_shl64(mb, 64U - diff);
        uint64_t b_lo_ge64 = safe_pqc_ct_shr64(mb, diff - 64U);
        uint64_t b_lo = safe_pqc_ct_select_u64(ge64, b_lo_ge64, b_lo_lt64);

        uint64_t st_mid = safe_pqc_ct_shl64(mb, 128U - diff);
        uint64_t sticky = safe_pqc_ct_select_u64(ge64, st_mid, UINT64_C(0));
        sticky = safe_pqc_ct_select_u64(ge128, mb, sticky);

        /* Branch 1: same sign addition */
        uint64_t add_carry = UINT64_C(0);
        uint64_t add_hi = safe_pqc_add64_carry(ma, b_hi, UINT64_C(0), &add_carry);
        uint64_t add_lo = b_lo;
        uint64_t add_st = sticky;
        uint64_t c_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - add_carry);
        uint32_t c_mask32 = (uint32_t)c_mask;

        uint64_t add_st_c = add_st | (add_lo & UINT64_C(1));
        uint64_t add_lo_c = (add_lo >> 1) | (add_hi << 63);
        uint64_t add_hi_c = (UINT64_C(1) << 63) | (add_hi >> 1);
        int32_t add_scale = (int32_t)safe_pqc_ct_select_u32(
            c_mask32,
            (uint32_t)(scale_a + 1),
            (uint32_t)scale_a
        );
        uint64_t add_norm_m = safe_pqc_ct_select_u64(c_mask, add_hi_c, add_hi);
        uint64_t add_out_st = safe_pqc_ct_select_u64(c_mask, add_lo_c | add_st_c, add_lo | add_st);

        /* Branch 2: opposite sign subtraction */
        uint64_t sub_sticky = (~safe_pqc_ct_is_zero_u64(sticky)) & UINT64_C(1);
        uint64_t sub_borrow = sub_sticky;
        uint64_t sub_lo = safe_pqc_sub64_borrow(UINT64_C(0), b_lo, sub_borrow, &sub_borrow);
        uint64_t sub_borrow_hi = UINT64_C(0);
        uint64_t sub_hi = safe_pqc_sub64_borrow(ma, b_hi, sub_borrow, &sub_borrow_hi);
        uint64_t sub_all_zero = safe_pqc_ct_is_zero_u64(sub_hi | sub_lo | sub_sticky);

        uint64_t hi_is_zero = safe_pqc_ct_is_zero_u64(sub_hi);
        uint32_t hi_is_zero32 = (uint32_t)hi_is_zero;

        /* Sub-case hi != 0 */
        unsigned lz_hi = safe_pqc_ct_clz64(sub_hi);
        uint64_t lz_pos_mask = ~safe_pqc_ct_is_zero_u64((uint64_t)lz_hi);
        int32_t sc_hi = scale_a - (int32_t)lz_hi;
        uint64_t norm_hi_shifted = safe_pqc_ct_shl64(sub_hi, (uint32_t)lz_hi) |
                                   safe_pqc_ct_shr64(sub_lo, 64U - (uint32_t)lz_hi);
        uint64_t lo_hi_shifted = safe_pqc_ct_shl64(sub_lo, (uint32_t)lz_hi) |
                                 safe_pqc_ct_shl64(sub_sticky, (uint32_t)lz_hi - UINT32_C(1));
        uint64_t norm_hi = safe_pqc_ct_select_u64(lz_pos_mask, norm_hi_shifted, sub_hi);
        uint64_t st_hi = safe_pqc_ct_select_u64(lz_pos_mask, lo_hi_shifted, sub_lo | sub_sticky);

        /* Sub-case hi == 0 */
        unsigned lz_lo = safe_pqc_ct_clz64(sub_lo);
        int32_t sc_lo = scale_a - 64 - (int32_t)lz_lo;
        uint64_t norm_lo = safe_pqc_ct_shl64(sub_lo, (uint32_t)lz_lo);
        uint64_t st_lo = sub_sticky;

        int32_t sub_scale = (int32_t)safe_pqc_ct_select_u32(
            hi_is_zero32,
            (uint32_t)sc_lo,
            (uint32_t)sc_hi
        );
        uint64_t sub_norm_m = safe_pqc_ct_select_u64(hi_is_zero, norm_lo, norm_hi);
        uint64_t sub_out_st = safe_pqc_ct_select_u64(hi_is_zero, st_lo, st_hi);
        sub_norm_m = safe_pqc_ct_select_u64(sub_all_zero, UINT64_C(0), sub_norm_m);

        /* Select same-sign vs opposite-sign before single positEncode64 */
        {
            uint32_t same_sign32 = safe_pqc_ct_eq_u32(sa, sb);
            uint64_t same_sign64 = safe_pqc_ct_mask64_from_u32(same_sign32);
            int32_t final_scale = (int32_t)safe_pqc_ct_select_u32(
                same_sign32,
                (uint32_t)add_scale,
                (uint32_t)sub_scale
            );
            uint64_t final_norm_m = safe_pqc_ct_select_u64(same_sign64, add_norm_m, sub_norm_m);
            uint64_t final_sticky = safe_pqc_ct_select_u64(same_sign64, add_out_st, sub_out_st);

            safe_posit64_t res = safe_posit64_encode(sa, final_scale, final_norm_m, final_sticky, es);
            res = safe_pqc_ct_select_u64(cancel, SAFE_POSIT64_ZERO, res);
            res = safe_pqc_ct_select_u64(b_zero, a, res);
            res = safe_pqc_ct_select_u64(a_zero, b, res);
            res = safe_pqc_ct_select_u64(any_nar, SAFE_POSIT64_NAR, res);
            safe_pqc_zeroize(&da, sizeof(da));
            safe_pqc_zeroize(&db, sizeof(db));
            return res;
        }
    }
}

safe_posit64_t safe_posit64_sub(safe_posit64_t a, safe_posit64_t b, unsigned es) {
    return safe_posit64_add(a, safe_posit64_neg(b), es);
}

safe_posit64_t safe_posit64_mul(safe_posit64_t a, safe_posit64_t b, unsigned es) {
    uint64_t any_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    uint64_t any_zero = safe_posit64_is_zero(a) | safe_posit64_is_zero(b);

    safe_posit64_decoded_t da;
    safe_posit64_decoded_t db;
    uint32_t sign;
    uint64_t hi;
    uint64_t lo;
    int32_t scale;
    uint64_t hi_msb;
    uint64_t hi_mask;
    uint64_t norm_m;
    uint64_t sticky;
    safe_posit64_t res;

    safe_posit64_decode(a, es, &da);
    safe_posit64_decode(b, es, &db);

    sign = da.sign ^ db.sign;
    safe_pqc_mul64_u128(da.norm_m, db.norm_m, &hi, &lo);
    scale = da.scale + db.scale;

    hi_msb = hi >> 63;
    hi_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - hi_msb);
    scale += (int32_t)hi_msb;
    norm_m = safe_pqc_ct_select_u64(hi_mask, hi, (hi << 1) | (lo >> 63));
    sticky = safe_pqc_ct_select_u64(hi_mask, lo, lo << 1);

    res = safe_posit64_encode(sign, scale, norm_m, sticky, es);
    res = safe_pqc_ct_select_u64(any_zero, SAFE_POSIT64_ZERO, res);
    res = safe_pqc_ct_select_u64(any_nar, SAFE_POSIT64_NAR, res);
    safe_pqc_zeroize(&da, sizeof(da));
    safe_pqc_zeroize(&db, sizeof(db));
    return res;
}

safe_posit64_t safe_posit64_div(safe_posit64_t a, safe_posit64_t b, unsigned es) {
    uint64_t out_nar = safe_posit64_is_nar(a) | safe_posit64_is_nar(b) | safe_posit64_is_zero(b);
    uint64_t out_zero = safe_posit64_is_zero(a);
    uint64_t special = out_nar | out_zero;

    safe_posit64_decoded_t da;
    safe_posit64_decoded_t db;
    uint32_t sign;
    int32_t scale;
    uint64_t ma;
    uint64_t mb;
    uint64_t borrow = UINT64_C(0);
    uint64_t mask;
    uint64_t hi;
    uint64_t lo;
    uint64_t q;
    uint64_t rem;
    safe_posit64_t res;

    safe_posit64_decode(a, es, &da);
    safe_posit64_decode(b, es, &db);

    sign = da.sign ^ db.sign;
    scale = da.scale - db.scale;
    ma = safe_pqc_ct_select_u64(special, UINT64_C(1) << 63, da.norm_m);
    mb = safe_pqc_ct_select_u64(special, UINT64_C(1) << 63, db.norm_m);

    (void)safe_pqc_sub64_borrow(ma, mb, UINT64_C(0), &borrow);
    scale -= (int32_t)borrow;
    mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - borrow);
    hi = ((ma >> 1) & ~mask) | (ma & mask);
    lo = (ma << 63) & ~mask;

    safe_pqc_ct_divmod128by64(hi, lo, mb, &q, &rem);
    res = safe_posit64_encode(sign, scale, q, rem, es);
    res = safe_pqc_ct_select_u64(out_zero, SAFE_POSIT64_ZERO, res);
    res = safe_pqc_ct_select_u64(out_nar, SAFE_POSIT64_NAR, res);
    safe_pqc_zeroize(&da, sizeof(da));
    safe_pqc_zeroize(&db, sizeof(db));
    return res;
}

uint64_t safe_posit64_isqrt128(uint64_t x_hi, uint64_t x_lo, uint64_t *sticky_out) {
    uint64_t cur_hi = x_hi;
    uint64_t cur_lo = x_lo;
    uint64_t rem_hi = UINT64_C(0);
    uint64_t rem_lo = UINT64_C(0);
    uint64_t root = UINT64_C(0);
    unsigned step;

    for (step = 0U; step < 64U; step++) {
        uint64_t pair = cur_hi >> 62;
        uint64_t t_hi;
        uint64_t t_lo;
        uint64_t b0 = UINT64_C(0);
        uint64_t b1 = UINT64_C(0);
        uint64_t d_lo;
        uint64_t d_hi;
        uint64_t take;
        uint64_t mask;

        cur_hi = (cur_hi << 2) | (cur_lo >> 62);
        cur_lo <<= 2;

        rem_hi = (rem_hi << 2) | (rem_lo >> 62);
        rem_lo = (rem_lo << 2) | pair;

        t_hi = root >> 62;
        t_lo = (root << 2) | UINT64_C(1);

        d_lo = safe_pqc_sub64_borrow(rem_lo, t_lo, UINT64_C(0), &b0);
        d_hi = safe_pqc_sub64_borrow(rem_hi, t_hi, b0, &b1);

        take = b1 ^ UINT64_C(1);
        mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - take);
        rem_lo = safe_pqc_ct_select_u64(mask, d_lo, rem_lo);
        rem_hi = safe_pqc_ct_select_u64(mask, d_hi, rem_hi);
        root = (root << 1) | take;
    }

    if (sticky_out != NULL) {
        *sticky_out = (~safe_pqc_ct_is_zero_u64(rem_hi | rem_lo)) & UINT64_C(1);
    }
    return root;
}

safe_posit64_t safe_posit64_sqrt(safe_posit64_t a, unsigned es) {
    uint64_t is_neg = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((uint64_t)a >> 63));
    uint64_t is_neg_or_nar = safe_posit64_is_nar(a) | is_neg;
    uint64_t is_zero = safe_posit64_is_zero(a);

    safe_posit64_decoded_t da;
    uint32_t odd;
    uint64_t odd_mask;
    int32_t scale_out;
    uint64_t x_hi;
    uint64_t x_lo;
    uint64_t root;
    uint64_t sticky = UINT64_C(0);
    safe_posit64_t res;

    safe_posit64_decode(a, es, &da);
    odd = (uint32_t)da.scale & UINT32_C(1);
    odd_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)odd);
    scale_out = safe_posit_ashr_i32(da.scale, 1U);

    x_hi = safe_pqc_ct_select_u64(odd_mask, da.norm_m, da.norm_m >> 1);
    x_lo = safe_pqc_ct_select_u64(odd_mask, UINT64_C(0), da.norm_m << 63);

    root = safe_posit64_isqrt128(x_hi, x_lo, &sticky);
    res = safe_posit64_encode(0U, scale_out, root, sticky, es);
    res = safe_pqc_ct_select_u64(is_zero, SAFE_POSIT64_ZERO, res);
    res = safe_pqc_ct_select_u64(is_neg_or_nar, SAFE_POSIT64_NAR, res);
    safe_pqc_zeroize(&da, sizeof(da));
    return res;
}

void safe_quire512_init(safe_quire512_t *q) {
    unsigned i;
    for (i = 0U; i < 8U; i++) {
        q->w[i] = UINT64_C(0);
    }
}

void safe_quire512_wipe(safe_quire512_t *q) {
    safe_pqc_zeroize(q, sizeof(*q));
}

void safe_quire512_neg(safe_quire512_t *q) {
    uint64_t carry = UINT64_C(1);
    unsigned i;
    for (i = 0U; i < 8U; i++) {
        q->w[i] = safe_pqc_add64_carry(~q->w[i], UINT64_C(0), carry, &carry);
    }
}

static void safe_quire512_add_signed_shifted128(
    safe_quire512_t *q,
    uint32_t sign,
    uint64_t hi,
    uint64_t lo,
    int32_t bit_pos
) {
    uint64_t term0[8];
    uint64_t term1[8];
    uint64_t mag[8];
    int32_t bp0 = bit_pos;
    int32_t bp1 = bit_pos + 64;
    int32_t wp0 = safe_posit_ashr_i32(bp0, 6U);
    int32_t wp1 = safe_posit_ashr_i32(bp1, 6U);
    uint32_t sh0 = (uint32_t)bp0 & UINT32_C(63);
    uint32_t sh1 = (uint32_t)bp1 & UINT32_C(63);

    uint64_t lo0 = safe_pqc_ct_shl64(lo, sh0);
    uint64_t hi0 = safe_pqc_ct_shr64(lo, 64U - sh0);
    uint64_t lo1 = safe_pqc_ct_shl64(hi, sh1);
    uint64_t hi1 = safe_pqc_ct_shr64(hi, 64U - sh1);

    uint64_t carry = UINT64_C(0);
    uint64_t add_c = UINT64_C(0);
    uint64_t sub_b = UINT64_C(0);
    uint64_t sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)(sign & UINT32_C(1)));
    unsigned j;

    for (j = 0U; j < 8U; j++) {
        uint64_t m0_eq  = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32((uint32_t)wp0, (uint32_t)j));
        uint64_t m0_eq1 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32((uint32_t)(wp0 + 1), (uint32_t)j));
        uint64_t m1_eq  = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32((uint32_t)wp1, (uint32_t)j));
        uint64_t m1_eq1 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32((uint32_t)(wp1 + 1), (uint32_t)j));

        term0[j] = (lo0 & m0_eq) | (hi0 & m0_eq1);
        term1[j] = (lo1 & m1_eq) | (hi1 & m1_eq1);
        mag[j] = safe_pqc_add64_carry(term0[j], term1[j], carry, &carry);
    }

    for (j = 0U; j < 8U; j++) {
        uint64_t added = safe_pqc_add64_carry(q->w[j], mag[j], add_c, &add_c);
        uint64_t subbed = safe_pqc_sub64_borrow(q->w[j], mag[j], sub_b, &sub_b);
        q->w[j] = safe_pqc_ct_select_u64(sign_mask, subbed, added);
    }

    safe_pqc_zeroize(term0, sizeof(term0));
    safe_pqc_zeroize(term1, sizeof(term1));
    safe_pqc_zeroize(mag, sizeof(mag));
}

void safe_quire512_add_posit(safe_quire512_t *q, safe_posit64_t a, unsigned es) {
    uint64_t skip = safe_posit64_is_zero(a) | safe_posit64_is_nar(a);
    safe_posit64_decoded_t da;
    uint64_t ma;

    safe_posit64_decode(a, es, &da);
    ma = safe_pqc_ct_select_u64(skip, UINT64_C(0), da.norm_m);
    safe_quire512_add_signed_shifted128(
        q,
        da.sign,
        UINT64_C(0),
        ma,
        SAFE_QUIRE512_FRAC_BITS + da.scale - 63
    );
    safe_pqc_zeroize(&da, sizeof(da));
}

void safe_quire512_sub_posit(safe_quire512_t *q, safe_posit64_t a, unsigned es) {
    safe_quire512_add_posit(q, safe_posit64_neg(a), es);
}

void safe_quire512_add_product(
    safe_quire512_t *q,
    safe_posit64_t a,
    safe_posit64_t b,
    unsigned es
) {
    uint64_t skip = safe_posit64_is_zero(a) | safe_posit64_is_zero(b) |
                    safe_posit64_is_nar(a) | safe_posit64_is_nar(b);
    safe_posit64_decoded_t da;
    safe_posit64_decoded_t db;
    uint64_t hi;
    uint64_t lo;

    safe_posit64_decode(a, es, &da);
    safe_posit64_decode(b, es, &db);
    safe_pqc_mul64_u128(da.norm_m, db.norm_m, &hi, &lo);
    hi = safe_pqc_ct_select_u64(skip, UINT64_C(0), hi);
    lo = safe_pqc_ct_select_u64(skip, UINT64_C(0), lo);

    safe_quire512_add_signed_shifted128(
        q,
        da.sign ^ db.sign,
        hi,
        lo,
        SAFE_QUIRE512_FRAC_BITS + da.scale + db.scale - 126
    );
    safe_pqc_zeroize(&da, sizeof(da));
    safe_pqc_zeroize(&db, sizeof(db));
}

void safe_quire512_sub_product(
    safe_quire512_t *q,
    safe_posit64_t a,
    safe_posit64_t b,
    unsigned es
) {
    safe_quire512_add_product(q, a, safe_posit64_neg(b), es);
}

safe_posit64_t safe_quire512_to_posit(const safe_quire512_t *q, unsigned es) {
    uint32_t sign = (uint32_t)(q->w[7] >> 63);
    uint64_t sign_mask = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (uint64_t)sign);
    uint64_t neg_w[8];
    uint64_t mag[8];
    uint64_t carry = UINT64_C(1);

    uint32_t top_idx = 0U;
    uint64_t top_word = UINT64_C(0);
    uint64_t next_word = UINT64_C(0);
    uint64_t tail_sticky = UINT64_C(0);
    uint64_t prev_word = UINT64_C(0);
    uint64_t prev_prefix_or = UINT64_C(0);
    uint64_t any_nonzero = UINT64_C(0);
    unsigned i;

    for (i = 0U; i < 8U; i++) {
        neg_w[i] = safe_pqc_add64_carry(~q->w[i], UINT64_C(0), carry, &carry);
        mag[i] = safe_pqc_ct_select_u64(sign_mask, neg_w[i], q->w[i]);
    }

    for (i = 0U; i < 8U; i++) {
        uint64_t wi = mag[i];
        uint64_t nz = ~safe_pqc_ct_is_zero_u64(wi);
        any_nonzero |= wi;
        top_idx = safe_pqc_ct_select_u32((uint32_t)nz, (uint32_t)i, top_idx);
        top_word = safe_pqc_ct_select_u64(nz, wi, top_word);
        next_word = safe_pqc_ct_select_u64(nz, prev_word, next_word);
        tail_sticky = safe_pqc_ct_select_u64(nz, prev_prefix_or, tail_sticky);

        prev_prefix_or |= prev_word;
        prev_word = wi;
    }

    {
        uint64_t all_zero = safe_pqc_ct_is_zero_u64(any_nonzero);
        unsigned lz = safe_pqc_ct_clz64(top_word);
        int32_t msb_pos = (int32_t)(top_idx * 64U + (63U - (uint32_t)lz));
        int32_t scale = msb_pos - SAFE_QUIRE512_FRAC_BITS;
        uint64_t norm_m = safe_pqc_ct_shl64(top_word, (uint32_t)lz) |
                          safe_pqc_ct_shr64(next_word, 64U - (uint32_t)lz);
        uint64_t sticky = safe_pqc_ct_shl64(next_word, (uint32_t)lz) | tail_sticky;
        safe_posit64_t res;

        norm_m = safe_pqc_ct_select_u64(all_zero, UINT64_C(0), norm_m);
        res = safe_posit64_encode(sign, scale, norm_m, sticky, es);

        safe_pqc_zeroize(neg_w, sizeof(neg_w));
        safe_pqc_zeroize(mag, sizeof(mag));
        return res;
    }
}

safe_posit64_t safe_posit64_pi(unsigned es) {
    return safe_quire512_to_posit(&safe_quire512_pi, es);
}

int32_t safe_posit64_gauss_circle_floor(int32_t three_min_px) {
    uint32_t le_zero = safe_pqc_ct_le_i32(three_min_px, 0);
    uint32_t safe_px = safe_pqc_ct_select_u32(le_zero, UINT32_C(1), (uint32_t)three_min_px);
    safe_posit64_t num = safe_posit64_from_u64((uint64_t)safe_px * UINT64_C(2), 2U);
    safe_posit64_t pi = safe_posit64_pi(2U);
    safe_posit64_t q = safe_posit64_div(num, pi, 2U);
    uint32_t computed = (uint32_t)safe_posit64_floor_u64(q, 2U) + UINT32_C(1);
    return (int32_t)safe_pqc_ct_select_u32(le_zero, UINT32_C(1), computed);
}

safe_posit64_t safe_posit64_derive_secret_pi(const uint64_t w[8], unsigned *es_out) {
    unsigned es = 1U + (unsigned)safe_pqc_ct_mod64(w[0] >> 40, UINT64_C(3));
    safe_quire512_t q = safe_quire512_pi;
    uint64_t delta[4];
    uint64_t top_mix;
    uint64_t carry = UINT64_C(0);
    safe_posit64_t pi_k;
    unsigned i;

    delta[0] = (w[4] >> 16) ^ safe_posit_rotl64(w[5], 19U) ^ safe_posit64_pi_deep_frac[0];
    delta[1] = (w[5] >> 16) ^ safe_posit_rotl64(w[6], 29U) ^ safe_posit64_pi_deep_frac[1];
    delta[2] = (w[6] >> 16) ^ safe_posit_rotl64(w[7], 37U) ^ safe_posit64_pi_deep_frac[2];

    top_mix = ((w[2] >> 16) << 8) ^
              ((w[3] >> 16) << 9) ^
              ((w[4] >> 16) << 10) ^
              ((w[5] >> 16) << 11) ^
              ((w[6] >> 16) << 12) ^
              ((w[7] >> 16) << 12) ^
              (safe_posit64_pi_deep_frac[3] >> 4);
    delta[3] = top_mix & UINT64_C(0x0fffffffffffffff);

    for (i = 0U; i < 4U; i++) {
        q.w[i] = safe_pqc_add64_carry(q.w[i], delta[i], carry, &carry);
    }
    for (i = 4U; i < 8U; i++) {
        q.w[i] = safe_pqc_add64_carry(q.w[i], UINT64_C(0), carry, &carry);
    }

    pi_k = safe_quire512_to_posit(&q, es);
    top_mix = SAFE_PQC_BARRIER_U64(UINT64_C(0));
    (void)top_mix;
    safe_pqc_zeroize(delta, sizeof(delta));
    safe_quire512_wipe(&q);
    if (es_out != NULL) {
        *es_out = es;
    }
    return pi_k;
}
