/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division, and register-only split-nibble SIMD surgical
 * replacements for MQOM over GF(256) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1).
 */

#include "safe_mqom.h"
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#if defined(__AVX2__)
#define SAFE_MQOM_HAVE_AVX2 1
#include <immintrin.h>
#elif defined(__SSSE3__)
#define SAFE_MQOM_HAVE_SSSE3 1
#include <emmintrin.h>
#include <tmmintrin.h>
#endif
#if defined(__GFNI__) && defined(__SSE2__)
#define SAFE_MQOM_HAVE_GFNI 1
#include <immintrin.h>
#endif
#endif

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__aarch64__)
#define SAFE_MQOM_HAVE_NEON 1
#include <arm_neon.h>
#endif

/* =========================================================================
 * Block 1: Endian-Invariant 64-Bit SWAR & Scalar GF(256) (Modulus 0x11B)
 * ========================================================================= */

SAFE_PQC_INLINE uint8_t safe_mqom_xtime_u8_ct(uint8_t v) {
    uint32_t hi = ((uint32_t)v >> 7) & UINT32_C(1);
    uint32_t mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - hi);
    return (uint8_t)(((uint32_t)v << 1) ^ (mask & UINT32_C(0x1B)));
}

uint8_t safe_mqom_gf256_mul_ct(uint8_t a, uint8_t b) {
    uint32_t acc = 0U;
    uint8_t cur = a;
    unsigned i;

    for (i = 0U; i < 8U; i++) {
        uint32_t bit = ((uint32_t)b >> i) & UINT32_C(1);
        uint32_t mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - bit);
        acc ^= (uint32_t)cur & mask;
        cur = safe_mqom_xtime_u8_ct(cur);
    }
    return (uint8_t)acc;
}

SAFE_PQC_INLINE uint64_t safe_mqom_expand_lsb_mask64(uint64_t lsb_per_byte) {
    uint64_t m = lsb_per_byte | (lsb_per_byte << 1);
    m |= (m << 2);
    m |= (m << 4);
    return SAFE_PQC_BARRIER_U64(m);
}

SAFE_PQC_INLINE uint64_t safe_mqom_gf256_xtime8_swar(uint64_t a) {
    uint64_t hi = (a >> 7) & UINT64_C(0x0101010101010101);
    uint64_t rmask = safe_mqom_expand_lsb_mask64(hi);
    uint64_t shifted = (a & UINT64_C(0x7F7F7F7F7F7F7F7F)) << 1;
    return shifted ^ (rmask & UINT64_C(0x1B1B1B1B1B1B1B1B));
}

SAFE_PQC_INLINE uint64_t safe_mqom_gf256_mul8_swar(uint64_t a, uint64_t b) {
    uint64_t acc = UINT64_C(0);
    unsigned i;

    for (i = 0U; i < 8U; i++) {
        uint64_t bit = (b >> i) & UINT64_C(0x0101010101010101);
        uint64_t mask = safe_mqom_expand_lsb_mask64(bit);
        acc ^= a & mask;
        a = safe_mqom_gf256_xtime8_swar(a);
    }
    return acc;
}

void safe_mqom_gf256_mul_vec_swar(
    uint8_t *c,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
) {
    size_t i = 0U;
    if (len == 0U || c == NULL || a == NULL || b == NULL) {
        return;
    }
    while (i + 8U <= len) {
        uint64_t a64;
        uint64_t b64;
        uint64_t p64;
        memcpy(&a64, a + i, 8U);
        memcpy(&b64, b + i, 8U);
        p64 = safe_mqom_gf256_mul8_swar(a64, b64);
        memcpy(c + i, &p64, 8U);
        i += 8U;
    }
    for (; i < len; i++) {
        c[i] = safe_mqom_gf256_mul_ct(a[i], b[i]);
    }
}

void safe_mqom_gf256_mad_vec_swar(
    uint8_t *acc,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
) {
    size_t i = 0U;
    if (len == 0U || acc == NULL || a == NULL || b == NULL) {
        return;
    }
    while (i + 8U <= len) {
        uint64_t a64;
        uint64_t b64;
        uint64_t c64;
        uint64_t p64;
        memcpy(&a64, a + i, 8U);
        memcpy(&b64, b + i, 8U);
        memcpy(&c64, acc + i, 8U);
        p64 = c64 ^ safe_mqom_gf256_mul8_swar(a64, b64);
        memcpy(acc + i, &p64, 8U);
        i += 8U;
    }
    for (; i < len; i++) {
        acc[i] = (uint8_t)(acc[i] ^ safe_mqom_gf256_mul_ct(a[i], b[i]));
    }
}

/* =========================================================================
 * Register-Only 4-Bit Split-Nibble Tower-Field SIMD Tables (16 B per reg)
 *
 * Isomorphism GF(2)[x]/(x^8 + x^4 + x^3 + x + 1) <-> GF(16)[Y]/(Y^2 + Y + 8)
 * over GF(16) = GF(2)[z]/(z^4 + z + 1), evaluated strictly inside vector
 * registers via VPSHUFB / PSHUFB / NEON TBL with zero memory lookups.
 * ========================================================================= */

#if (defined(SAFE_MQOM_HAVE_AVX2) || defined(SAFE_MQOM_HAVE_SSSE3) || defined(SAFE_MQOM_HAVE_NEON)) && \
    !defined(SAFE_MQOM_HAVE_GFNI)

static const uint8_t safe_mqom_iso_lo[16] = {
    0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67,
    0x4C, 0x4D, 0x6C, 0x6D, 0x0A, 0x0B, 0x2A, 0x2B
};

static const uint8_t safe_mqom_iso_hi[16] = {
    0x00, 0x3C, 0xD5, 0xE9, 0x34, 0x08, 0xE1, 0xDD,
    0xE5, 0xD9, 0x30, 0x0C, 0xD1, 0xED, 0x04, 0x38
};

static const uint8_t safe_mqom_inv_lo[16] = {
    0x00, 0x01, 0x5C, 0x5D, 0xE0, 0xE1, 0xBC, 0xBD,
    0x50, 0x51, 0x0C, 0x0D, 0xB0, 0xB1, 0xEC, 0xED
};

static const uint8_t safe_mqom_inv_hi[16] = {
    0x00, 0xA2, 0x02, 0xA0, 0xB8, 0x1A, 0xBA, 0x18,
    0xDB, 0x79, 0xD9, 0x7B, 0x63, 0xC1, 0x61, 0xC3
};

static const uint8_t safe_mqom_gf16_log[16] = {
    0xFF, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0A,
    0x03, 0x0E, 0x09, 0x07, 0x06, 0x0D, 0x0B, 0x0C
};

static const uint8_t safe_mqom_gf16_exp[16] = {
    0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0C, 0x0B,
    0x05, 0x0A, 0x07, 0x0E, 0x0F, 0x0D, 0x09, 0x00
};

static const uint8_t safe_mqom_gf16_mul8[16] = {
    0x00, 0x08, 0x03, 0x0B, 0x06, 0x0E, 0x05, 0x0D,
    0x0C, 0x04, 0x0F, 0x07, 0x0A, 0x02, 0x09, 0x01
};

#endif

#if defined(SAFE_MQOM_HAVE_AVX2) && !defined(SAFE_MQOM_HAVE_GFNI)

SAFE_PQC_INLINE __m256i safe_mqom_gf16_mul_ymm(
    __m256i u,
    __m256i v,
    __m256i t_log,
    __m256i t_exp,
    __m256i v_14,
    __m256i v_15
) {
    __m256i lu = _mm256_shuffle_epi8(t_log, u);
    __m256i lv = _mm256_shuffle_epi8(t_log, v);
    __m256i s = _mm256_adds_epu8(lu, lv);
    __m256i gt = _mm256_cmpgt_epi8(s, v_14);
    s = _mm256_sub_epi8(s, _mm256_and_si256(gt, v_15));
    return _mm256_shuffle_epi8(t_exp, s);
}

SAFE_PQC_INLINE __m256i safe_mqom_gf256_mul_ymm(
    __m256i a,
    __m256i b,
    __m256i t_iso_lo,
    __m256i t_iso_hi,
    __m256i t_inv_lo,
    __m256i t_inv_hi,
    __m256i t_log,
    __m256i t_exp,
    __m256i t_mul8
) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v14 = _mm256_set1_epi8(14);
    const __m256i v15 = _mm256_set1_epi8(15);

    __m256i a_lo = _mm256_and_si256(a, m0f);
    __m256i a_hi = _mm256_and_si256(_mm256_srli_epi16(a, 4), m0f);
    __m256i b_lo = _mm256_and_si256(b, m0f);
    __m256i b_hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m0f);

    __m256i at = _mm256_xor_si256(_mm256_shuffle_epi8(t_iso_lo, a_lo), _mm256_shuffle_epi8(t_iso_hi, a_hi));
    __m256i bt = _mm256_xor_si256(_mm256_shuffle_epi8(t_iso_lo, b_lo), _mm256_shuffle_epi8(t_iso_hi, b_hi));

    __m256i al = _mm256_and_si256(at, m0f);
    __m256i ah = _mm256_and_si256(_mm256_srli_epi16(at, 4), m0f);
    __m256i bl = _mm256_and_si256(bt, m0f);
    __m256i bh = _mm256_and_si256(_mm256_srli_epi16(bt, 4), m0f);

    __m256i p0 = safe_mqom_gf16_mul_ymm(al, bl, t_log, t_exp, v14, v15);
    __m256i p1 = safe_mqom_gf16_mul_ymm(ah, bh, t_log, t_exp, v14, v15);
    __m256i pm = safe_mqom_gf16_mul_ymm(_mm256_xor_si256(al, ah), _mm256_xor_si256(bl, bh), t_log, t_exp, v14, v15);

    __m256i rl = _mm256_xor_si256(p0, _mm256_shuffle_epi8(t_mul8, p1));
    __m256i rh = _mm256_xor_si256(pm, p0);

    return _mm256_xor_si256(_mm256_shuffle_epi8(t_inv_lo, rl), _mm256_shuffle_epi8(t_inv_hi, rh));
}

#endif

#if (defined(SAFE_MQOM_HAVE_AVX2) || defined(SAFE_MQOM_HAVE_SSSE3)) && !defined(SAFE_MQOM_HAVE_GFNI)

SAFE_PQC_INLINE __m128i safe_mqom_gf16_mul_xmm(
    __m128i u,
    __m128i v,
    __m128i t_log,
    __m128i t_exp,
    __m128i v_14,
    __m128i v_15
) {
    __m128i lu = _mm_shuffle_epi8(t_log, u);
    __m128i lv = _mm_shuffle_epi8(t_log, v);
    __m128i s = _mm_adds_epu8(lu, lv);
    __m128i gt = _mm_cmpgt_epi8(s, v_14);
    s = _mm_sub_epi8(s, _mm_and_si128(gt, v_15));
    return _mm_shuffle_epi8(t_exp, s);
}

SAFE_PQC_INLINE __m128i safe_mqom_gf256_mul_xmm(
    __m128i a,
    __m128i b,
    __m128i t_iso_lo,
    __m128i t_iso_hi,
    __m128i t_inv_lo,
    __m128i t_inv_hi,
    __m128i t_log,
    __m128i t_exp,
    __m128i t_mul8
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v14 = _mm_set1_epi8(14);
    const __m128i v15 = _mm_set1_epi8(15);

    __m128i a_lo = _mm_and_si128(a, m0f);
    __m128i a_hi = _mm_and_si128(_mm_srli_epi16(a, 4), m0f);
    __m128i b_lo = _mm_and_si128(b, m0f);
    __m128i b_hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);

    __m128i at = _mm_xor_si128(_mm_shuffle_epi8(t_iso_lo, a_lo), _mm_shuffle_epi8(t_iso_hi, a_hi));
    __m128i bt = _mm_xor_si128(_mm_shuffle_epi8(t_iso_lo, b_lo), _mm_shuffle_epi8(t_iso_hi, b_hi));

    __m128i al = _mm_and_si128(at, m0f);
    __m128i ah = _mm_and_si128(_mm_srli_epi16(at, 4), m0f);
    __m128i bl = _mm_and_si128(bt, m0f);
    __m128i bh = _mm_and_si128(_mm_srli_epi16(bt, 4), m0f);

    __m128i p0 = safe_mqom_gf16_mul_xmm(al, bl, t_log, t_exp, v14, v15);
    __m128i p1 = safe_mqom_gf16_mul_xmm(ah, bh, t_log, t_exp, v14, v15);
    __m128i pm = safe_mqom_gf16_mul_xmm(_mm_xor_si128(al, ah), _mm_xor_si128(bl, bh), t_log, t_exp, v14, v15);

    __m128i rl = _mm_xor_si128(p0, _mm_shuffle_epi8(t_mul8, p1));
    __m128i rh = _mm_xor_si128(pm, p0);

    return _mm_xor_si128(_mm_shuffle_epi8(t_inv_lo, rl), _mm_shuffle_epi8(t_inv_hi, rh));
}

#endif

#if defined(SAFE_MQOM_HAVE_NEON)

SAFE_PQC_INLINE uint8x16_t safe_mqom_gf16_mul_neon(
    uint8x16_t u,
    uint8x16_t v,
    uint8x16_t t_log,
    uint8x16_t t_exp,
    int8x16_t v_14,
    uint8x16_t v_15
) {
    uint8x16_t lu = vqtbl1q_u8(t_log, u);
    uint8x16_t lv = vqtbl1q_u8(t_log, v);
    uint8x16_t s = vqaddq_u8(lu, lv);
    uint8x16_t gt = vcgtq_s8(vreinterpretq_s8_u8(s), v_14);
    s = vsubq_u8(s, vandq_u8(gt, v_15));
    return vqtbl1q_u8(t_exp, s);
}

SAFE_PQC_INLINE uint8x16_t safe_mqom_gf256_mul_neon(
    uint8x16_t a,
    uint8x16_t b,
    uint8x16_t t_iso_lo,
    uint8x16_t t_iso_hi,
    uint8x16_t t_inv_lo,
    uint8x16_t t_inv_hi,
    uint8x16_t t_log,
    uint8x16_t t_exp,
    uint8x16_t t_mul8
) {
    uint8x16_t m0f = vdupq_n_u8(0x0FU);
    int8x16_t v14 = vdupq_n_s8(14);
    uint8x16_t v15 = vdupq_n_u8(15U);

    uint8x16_t a_lo = vandq_u8(a, m0f);
    uint8x16_t a_hi = vshrq_n_u8(a, 4);
    uint8x16_t b_lo = vandq_u8(b, m0f);
    uint8x16_t b_hi = vshrq_n_u8(b, 4);

    uint8x16_t at = veorq_u8(vqtbl1q_u8(t_iso_lo, a_lo), vqtbl1q_u8(t_iso_hi, a_hi));
    uint8x16_t bt = veorq_u8(vqtbl1q_u8(t_iso_lo, b_lo), vqtbl1q_u8(t_iso_hi, b_hi));

    uint8x16_t al = vandq_u8(at, m0f);
    uint8x16_t ah = vshrq_n_u8(at, 4);
    uint8x16_t bl = vandq_u8(bt, m0f);
    uint8x16_t bh = vshrq_n_u8(bt, 4);

    uint8x16_t p0 = safe_mqom_gf16_mul_neon(al, bl, t_log, t_exp, v14, v15);
    uint8x16_t p1 = safe_mqom_gf16_mul_neon(ah, bh, t_log, t_exp, v14, v15);
    uint8x16_t pm = safe_mqom_gf16_mul_neon(veorq_u8(al, ah), veorq_u8(bl, bh), t_log, t_exp, v14, v15);

    uint8x16_t rl = veorq_u8(p0, vqtbl1q_u8(t_mul8, p1));
    uint8x16_t rh = veorq_u8(pm, p0);

    return veorq_u8(vqtbl1q_u8(t_inv_lo, rl), vqtbl1q_u8(t_inv_hi, rh));
}

#endif

static void safe_mqom_gf256_vec_op_impl(
    uint8_t *dst,
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    int accumulate
) {
    size_t i = 0U;

    if (len == 0U || dst == NULL || a == NULL || b == NULL) {
        return;
    }

#if defined(SAFE_MQOM_HAVE_GFNI) && defined(SAFE_MQOM_HAVE_AVX2)
    while (i + 32U <= len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i vp = _mm256_gf2p8mul_epi8(va, vb);
        if (accumulate) {
            __m256i vc = _mm256_loadu_si256((const __m256i *)(const void *)(dst + i));
            vp = _mm256_xor_si256(vc, vp);
        }
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), vp);
        i += 32U;
    }
    while (i + 16U <= len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m128i vp = _mm_gf2p8mul_epi8(va, vb);
        if (accumulate) {
            __m128i vc = _mm_loadu_si128((const __m128i *)(const void *)(dst + i));
            vp = _mm_xor_si128(vc, vp);
        }
        _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
        i += 16U;
    }
    _mm256_zeroupper();
#elif defined(SAFE_MQOM_HAVE_GFNI)
    while (i + 16U <= len) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m128i vp = _mm_gf2p8mul_epi8(va, vb);
        if (accumulate) {
            __m128i vc = _mm_loadu_si128((const __m128i *)(const void *)(dst + i));
            vp = _mm_xor_si128(vc, vp);
        }
        _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
        i += 16U;
    }
#elif defined(SAFE_MQOM_HAVE_AVX2)
    {
        __m128i x_iso_lo = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_iso_lo);
        __m128i x_iso_hi = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_iso_hi);
        __m128i x_inv_lo = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_inv_lo);
        __m128i x_inv_hi = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_inv_hi);
        __m128i x_log    = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_log);
        __m128i x_exp    = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_exp);
        __m128i x_mul8   = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_mul8);

        if (i + 32U <= len) {
            __m256i y_iso_lo = _mm256_broadcastsi128_si256(x_iso_lo);
            __m256i y_iso_hi = _mm256_broadcastsi128_si256(x_iso_hi);
            __m256i y_inv_lo = _mm256_broadcastsi128_si256(x_inv_lo);
            __m256i y_inv_hi = _mm256_broadcastsi128_si256(x_inv_hi);
            __m256i y_log    = _mm256_broadcastsi128_si256(x_log);
            __m256i y_exp    = _mm256_broadcastsi128_si256(x_exp);
            __m256i y_mul8   = _mm256_broadcastsi128_si256(x_mul8);

            while (i + 32U <= len) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
                __m256i vp = safe_mqom_gf256_mul_ymm(
                    va, vb, y_iso_lo, y_iso_hi, y_inv_lo, y_inv_hi, y_log, y_exp, y_mul8
                );
                if (accumulate) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(const void *)(dst + i));
                    vp = _mm256_xor_si256(vc, vp);
                }
                _mm256_storeu_si256((__m256i *)(void *)(dst + i), vp);
                i += 32U;
            }
        }

        while (i + 16U <= len) {
            __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
            __m128i vp = safe_mqom_gf256_mul_xmm(
                va, vb, x_iso_lo, x_iso_hi, x_inv_lo, x_inv_hi, x_log, x_exp, x_mul8
            );
            if (accumulate) {
                __m128i vc = _mm_loadu_si128((const __m128i *)(const void *)(dst + i));
                vp = _mm_xor_si128(vc, vp);
            }
            _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
            i += 16U;
        }
        _mm256_zeroupper();
    }
#elif defined(SAFE_MQOM_HAVE_SSSE3)
    {
        __m128i x_iso_lo = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_iso_lo);
        __m128i x_iso_hi = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_iso_hi);
        __m128i x_inv_lo = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_inv_lo);
        __m128i x_inv_hi = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_inv_hi);
        __m128i x_log    = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_log);
        __m128i x_exp    = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_exp);
        __m128i x_mul8   = _mm_loadu_si128((const __m128i *)(const void *)safe_mqom_gf16_mul8);

        while (i + 16U <= len) {
            __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
            __m128i vp = safe_mqom_gf256_mul_xmm(
                va, vb, x_iso_lo, x_iso_hi, x_inv_lo, x_inv_hi, x_log, x_exp, x_mul8
            );
            if (accumulate) {
                __m128i vc = _mm_loadu_si128((const __m128i *)(const void *)(dst + i));
                vp = _mm_xor_si128(vc, vp);
            }
            _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
            i += 16U;
        }
    }
#elif defined(SAFE_MQOM_HAVE_NEON)
    {
        uint8x16_t n_iso_lo = vld1q_u8(safe_mqom_iso_lo);
        uint8x16_t n_iso_hi = vld1q_u8(safe_mqom_iso_hi);
        uint8x16_t n_inv_lo = vld1q_u8(safe_mqom_inv_lo);
        uint8x16_t n_inv_hi = vld1q_u8(safe_mqom_inv_hi);
        uint8x16_t n_log    = vld1q_u8(safe_mqom_gf16_log);
        uint8x16_t n_exp    = vld1q_u8(safe_mqom_gf16_exp);
        uint8x16_t n_mul8   = vld1q_u8(safe_mqom_gf16_mul8);

        while (i + 16U <= len) {
            uint8x16_t va = vld1q_u8(a + i);
            uint8x16_t vb = vld1q_u8(b + i);
            uint8x16_t vp = safe_mqom_gf256_mul_neon(
                va, vb, n_iso_lo, n_iso_hi, n_inv_lo, n_inv_hi, n_log, n_exp, n_mul8
            );
            if (accumulate) {
                vp = veorq_u8(vld1q_u8(dst + i), vp);
            }
            vst1q_u8(dst + i, vp);
            i += 16U;
        }
    }
#endif

    if (i < len) {
        if (accumulate) {
            safe_mqom_gf256_mad_vec_swar(dst + i, a + i, b + i, len - i);
        } else {
            safe_mqom_gf256_mul_vec_swar(dst + i, a + i, b + i, len - i);
        }
    }
}

void safe_mqom_gf256_mul_vec(
    uint8_t *c,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
) {
    safe_mqom_gf256_vec_op_impl(c, a, b, len, 0);
}

void safe_mqom_gf256_mad_vec(
    uint8_t *acc,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
) {
    safe_mqom_gf256_vec_op_impl(acc, a, b, len, 1);
}

/* =========================================================================
 * Constant-by-Vector 2-Table Split-Nibble Register Shuffle Multiplication
 * ========================================================================= */

static void safe_mqom_gf256_scale_op_impl(
    uint8_t *dst,
    uint8_t scalar_b,
    const uint8_t *a,
    size_t len,
    int accumulate
) {
    size_t i = 0U;

    if (len == 0U || dst == NULL || a == NULL) {
        return;
    }

#if defined(SAFE_MQOM_HAVE_GFNI) && defined(SAFE_MQOM_HAVE_AVX2)
    {
        __m256i y_b = _mm256_set1_epi8((char)scalar_b);
        __m128i x_b = _mm_set1_epi8((char)scalar_b);
        while (i + 32U <= len) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
            __m256i vp = _mm256_gf2p8mul_epi8(va, y_b);
            if (accumulate) {
                vp = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(dst + i)), vp);
            }
            _mm256_storeu_si256((__m256i *)(void *)(dst + i), vp);
            i += 32U;
        }
        while (i + 16U <= len) {
            __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            __m128i vp = _mm_gf2p8mul_epi8(va, x_b);
            if (accumulate) {
                vp = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(const void *)(dst + i)), vp);
            }
            _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
            i += 16U;
        }
        _mm256_zeroupper();
    }
#elif defined(SAFE_MQOM_HAVE_AVX2) || defined(SAFE_MQOM_HAVE_SSSE3)
    {
        static const uint8_t mb0_bytes[16] = {
            0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF
        };
        static const uint8_t mb1_bytes[16] = {
            0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF
        };
        static const uint8_t mb2_bytes[16] = {
            0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF
        };
        static const uint8_t mb3_bytes[16] = {
            0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
        };
        uint8_t b0 = scalar_b;
        uint8_t b1 = safe_mqom_xtime_u8_ct(b0);
        uint8_t b2 = safe_mqom_xtime_u8_ct(b1);
        uint8_t b3 = safe_mqom_xtime_u8_ct(b2);
        uint8_t b4 = safe_mqom_xtime_u8_ct(b3);
        uint8_t b5 = safe_mqom_xtime_u8_ct(b4);
        uint8_t b6 = safe_mqom_xtime_u8_ct(b5);
        uint8_t b7 = safe_mqom_xtime_u8_ct(b6);

        __m128i mb0 = _mm_loadu_si128((const __m128i *)(const void *)mb0_bytes);
        __m128i mb1 = _mm_loadu_si128((const __m128i *)(const void *)mb1_bytes);
        __m128i mb2 = _mm_loadu_si128((const __m128i *)(const void *)mb2_bytes);
        __m128i mb3 = _mm_loadu_si128((const __m128i *)(const void *)mb3_bytes);
        __m128i x0f = _mm_set1_epi8(0x0F);

        __m128i t_lo = _mm_xor_si128(
            _mm_xor_si128(_mm_and_si128(_mm_set1_epi8((char)b0), mb0),
                          _mm_and_si128(_mm_set1_epi8((char)b1), mb1)),
            _mm_xor_si128(_mm_and_si128(_mm_set1_epi8((char)b2), mb2),
                          _mm_and_si128(_mm_set1_epi8((char)b3), mb3))
        );
        __m128i t_hi = _mm_xor_si128(
            _mm_xor_si128(_mm_and_si128(_mm_set1_epi8((char)b4), mb0),
                          _mm_and_si128(_mm_set1_epi8((char)b5), mb1)),
            _mm_xor_si128(_mm_and_si128(_mm_set1_epi8((char)b6), mb2),
                          _mm_and_si128(_mm_set1_epi8((char)b7), mb3))
        );

#if defined(SAFE_MQOM_HAVE_AVX2)
        if (i + 32U <= len) {
            __m256i y_lo = _mm256_broadcastsi128_si256(t_lo);
            __m256i y_hi = _mm256_broadcastsi128_si256(t_hi);
            __m256i y0f = _mm256_set1_epi8(0x0F);
            while (i + 32U <= len) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
                __m256i alo = _mm256_and_si256(va, y0f);
                __m256i ahi = _mm256_and_si256(_mm256_srli_epi16(va, 4), y0f);
                __m256i vp = _mm256_xor_si256(_mm256_shuffle_epi8(y_lo, alo),
                                              _mm256_shuffle_epi8(y_hi, ahi));
                if (accumulate) {
                    vp = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(dst + i)), vp);
                }
                _mm256_storeu_si256((__m256i *)(void *)(dst + i), vp);
                i += 32U;
            }
        }
#endif
        while (i + 16U <= len) {
            __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            __m128i alo = _mm_and_si128(va, x0f);
            __m128i ahi = _mm_and_si128(_mm_srli_epi16(va, 4), x0f);
            __m128i vp = _mm_xor_si128(_mm_shuffle_epi8(t_lo, alo),
                                       _mm_shuffle_epi8(t_hi, ahi));
            if (accumulate) {
                vp = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(const void *)(dst + i)), vp);
            }
            _mm_storeu_si128((__m128i *)(void *)(dst + i), vp);
            i += 16U;
        }
#if defined(SAFE_MQOM_HAVE_AVX2)
        _mm256_zeroupper();
#endif
    }
#elif defined(SAFE_MQOM_HAVE_NEON)
    {
        static const uint8_t mb0_bytes[16] = {
            0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF
        };
        static const uint8_t mb1_bytes[16] = {
            0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF,0x00,0x00,0xFF,0xFF
        };
        static const uint8_t mb2_bytes[16] = {
            0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF
        };
        static const uint8_t mb3_bytes[16] = {
            0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
        };
        uint8_t b0 = scalar_b;
        uint8_t b1 = safe_mqom_xtime_u8_ct(b0);
        uint8_t b2 = safe_mqom_xtime_u8_ct(b1);
        uint8_t b3 = safe_mqom_xtime_u8_ct(b2);
        uint8_t b4 = safe_mqom_xtime_u8_ct(b3);
        uint8_t b5 = safe_mqom_xtime_u8_ct(b4);
        uint8_t b6 = safe_mqom_xtime_u8_ct(b5);
        uint8_t b7 = safe_mqom_xtime_u8_ct(b6);

        uint8x16_t mb0 = vld1q_u8(mb0_bytes);
        uint8x16_t mb1 = vld1q_u8(mb1_bytes);
        uint8x16_t mb2 = vld1q_u8(mb2_bytes);
        uint8x16_t mb3 = vld1q_u8(mb3_bytes);
        uint8x16_t m0f = vdupq_n_u8(0x0FU);

        uint8x16_t t_lo = veorq_u8(
            veorq_u8(vandq_u8(vdupq_n_u8(b0), mb0), vandq_u8(vdupq_n_u8(b1), mb1)),
            veorq_u8(vandq_u8(vdupq_n_u8(b2), mb2), vandq_u8(vdupq_n_u8(b3), mb3))
        );
        uint8x16_t t_hi = veorq_u8(
            veorq_u8(vandq_u8(vdupq_n_u8(b4), mb0), vandq_u8(vdupq_n_u8(b5), mb1)),
            veorq_u8(vandq_u8(vdupq_n_u8(b6), mb2), vandq_u8(vdupq_n_u8(b7), mb3))
        );

        while (i + 16U <= len) {
            uint8x16_t va = vld1q_u8(a + i);
            uint8x16_t vp = veorq_u8(vqtbl1q_u8(t_lo, vandq_u8(va, m0f)),
                                     vqtbl1q_u8(t_hi, vshrq_n_u8(va, 4)));
            if (accumulate) {
                vp = veorq_u8(vld1q_u8(dst + i), vp);
            }
            vst1q_u8(dst + i, vp);
            i += 16U;
        }
    }
#endif

    if (i < len) {
        uint64_t b64 = (uint64_t)scalar_b;
        b64 |= b64 << 8;
        b64 |= b64 << 16;
        b64 |= b64 << 32;

        while (i + 8U <= len) {
            uint64_t a64;
            uint64_t p64;
            memcpy(&a64, a + i, 8U);
            p64 = safe_mqom_gf256_mul8_swar(a64, b64);
            if (accumulate) {
                uint64_t c64;
                memcpy(&c64, dst + i, 8U);
                p64 ^= c64;
            }
            memcpy(dst + i, &p64, 8U);
            i += 8U;
        }
        for (; i < len; i++) {
            uint8_t p = safe_mqom_gf256_mul_ct(a[i], scalar_b);
            dst[i] = accumulate ? (uint8_t)(dst[i] ^ p) : p;
        }
    }
}

void safe_mqom_gf256_scale_vec(
    uint8_t *c,
    uint8_t scalar_b,
    const uint8_t *a,
    size_t len
) {
    safe_mqom_gf256_scale_op_impl(c, scalar_b, a, len, 0);
}

void safe_mqom_gf256_scale_mad_vec(
    uint8_t *acc,
    uint8_t scalar_b,
    const uint8_t *a,
    size_t len
) {
    safe_mqom_gf256_scale_op_impl(acc, scalar_b, a, len, 1);
}

/* =========================================================================
 * Block 2: Precomputed SplitRank TAU Reciprocals, gf16_lift, and Zeroization
 * ========================================================================= */

typedef struct {
    uint32_t recip;
    uint8_t shift;
} safe_mqom_recip_entry_t;

#define MQOM_RE(d) { SAFE_PQC_RECIP32_MUL(d), (uint8_t)SAFE_PQC_RECIP32_SHIFT(d) }
#define MQOM_RE8(b) \
    MQOM_RE((b) + 0U), MQOM_RE((b) + 1U), MQOM_RE((b) + 2U), MQOM_RE((b) + 3U), \
    MQOM_RE((b) + 4U), MQOM_RE((b) + 5U), MQOM_RE((b) + 6U), MQOM_RE((b) + 7U)

static const safe_mqom_recip_entry_t safe_mqom_tau_recip_tab[65] = {
    { 0U, 0U },
    { 0U, 0U },
    MQOM_RE(2U), MQOM_RE(3U), MQOM_RE(4U), MQOM_RE(5U), MQOM_RE(6U), MQOM_RE(7U),
    MQOM_RE8(8U),
    MQOM_RE8(16U),
    MQOM_RE8(24U),
    MQOM_RE8(32U),
    MQOM_RE8(40U),
    MQOM_RE8(48U),
    MQOM_RE8(56U),
    MQOM_RE(64U)
};

#undef MQOM_RE8
#undef MQOM_RE

void safe_mqom_divmod_tau(
    uint32_t leaf,
    uint32_t tau,
    uint32_t *q,
    uint32_t *r
) {
    uint32_t qv = 0U;
    uint32_t rv = 0U;

    if (tau == 0U) {
        if (q != NULL) {
            *q = 0U;
        }
        if (r != NULL) {
            *r = 0U;
        }
        return;
    }

    if (tau == 1U) {
        qv = leaf;
        rv = 0U;
    } else if (tau <= 64U) {
        const safe_mqom_recip_entry_t rc = safe_mqom_tau_recip_tab[tau];
        uint32_t hi = (uint32_t)(((uint64_t)leaf * (uint64_t)rc.recip) >> 32);
        uint32_t q_hat = hi >> rc.shift;
        uint32_t rem = leaf - q_hat * tau;
        uint32_t corr = safe_pqc_ct_le_u32(tau, rem);
        qv = q_hat + (corr & UINT32_C(1));
        rv = rem - (tau & corr);
    } else {
        uint64_t q64 = 0U;
        uint64_t r64 = 0U;
        safe_pqc_ct_divmod64((uint64_t)leaf, (uint64_t)tau, &q64, &r64);
        qv = (uint32_t)q64;
        rv = (uint32_t)r64;
    }

    if (q != NULL) {
        *q = qv;
    }
    if (r != NULL) {
        *r = rv;
    }
}

uint8_t safe_mqom_gf16_lift_ct(uint8_t a_gf16) {
    uint32_t x = (uint32_t)a_gf16 & UINT32_C(0x0F);
    uint32_t m0 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (x & UINT32_C(1)));
    uint32_t m1 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((x >> 1) & UINT32_C(1)));
    uint32_t m2 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((x >> 2) & UINT32_C(1)));
    uint32_t m3 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((x >> 3) & UINT32_C(1)));
    uint32_t lifted = (m0 & UINT32_C(0x01)) ^
                      (m1 & UINT32_C(0xE0)) ^
                      (m2 & UINT32_C(0x5D)) ^
                      (m3 & UINT32_C(0xB0));
    return (uint8_t)lifted;
}

void safe_mqom_gf16_vect_lift_ct(
    uint8_t *dst_gf256,
    const uint8_t *src_packed_gf16,
    size_t num_elems
) {
    size_t i;
    if (num_elems == 0U || dst_gf256 == NULL || src_packed_gf16 == NULL) {
        return;
    }
    for (i = 0U; i < num_elems; i++) {
        uint8_t packed = src_packed_gf16[i >> 1];
        uint8_t nib = (uint8_t)(((uint32_t)packed >> (4U * (i & 1U))) & 0x0FU);
        dst_gf256[i] = safe_mqom_gf16_lift_ct(nib);
    }
}

void safe_mqom_clean_ctx(void *ctx, size_t ctx_bytes) {
    safe_pqc_zeroize(ctx, ctx_bytes);
    safe_pqc_wipe_stack(256U);
}

void safe_mqom_clean_bitslice(uint64_t q[8], void *scratch, size_t scratch_bytes) {
    if (q != NULL) {
        safe_pqc_zeroize(q, 8U * sizeof(uint64_t));
    }
    if (scratch != NULL && scratch_bytes != 0U) {
        safe_pqc_zeroize(scratch, scratch_bytes);
    }
    safe_pqc_wipe_stack(256U);
}
