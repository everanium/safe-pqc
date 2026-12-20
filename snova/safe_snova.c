/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time zero-DIV prime-field and GF(16) arithmetic, base-q canonical
 * codecs, stream-compaction rejection sampling, full-sweep Gaussian
 * elimination, Algorithm 6 invertible matrix projection, odd-nibble 0xF0
 * canonicality checks, and DSE/LTO-resistant frame scrubbing for SNOVA.
 */

#include "safe_snova.h"
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__AVX2__) && \
    !defined(__AVX512F__) && !defined(__AVX512VL__)
#include <immintrin.h>
#define SAFE_SNOVA_HAVE_AVX2 1
#endif

#if !defined(SAFE_PQC_FORCE_PURE_C99) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    defined(SAFE_PQC_ARCH_AARCH64)
#include <arm_neon.h>
#define SAFE_SNOVA_HAVE_NEON 1
#endif

typedef struct {
    uint8_t q;
    uint8_t shift;
    uint16_t recip16;
    uint32_t recip32;
    uint64_t recip64;
    uint8_t pack_gf;
    uint8_t pack_bytes;
    uint8_t rej_limit;
    uint8_t q_a;
    uint8_t q_b;
    uint8_t q_c;
    uint8_t inv_tbl[32];
} safe_snova_qinfo_t;

static const safe_snova_qinfo_t safe_snova_qtable[8] = {
    {
        11U, 3U, UINT16_C(0xba2e), UINT32_C(0xba2e8ba2), UINT64_C(0xba2e8ba2e8ba2e8b),
        16U, 7U, 253U, 0U, 3U, 6U,
        {0, 1, 6, 4, 3, 9, 2, 8, 7, 5, 10, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        13U, 3U, UINT16_C(0x9d89), UINT32_C(0x9d89d89d), UINT64_C(0x9d89d89d89d89d89),
        15U, 7U, 247U, 2U, 11U, 3U,
        {0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        16U, 3U, UINT16_C(0x8000), UINT32_C(0x80000000), UINT64_C(0x8000000000000000),
        2U, 1U, 0U, 0U, 0U, 0U,
        {0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        17U, 4U, UINT16_C(0xf0f0), UINT32_C(0xf0f0f0f0), UINT64_C(0xf0f0f0f0f0f0f0f0),
        15U, 8U, 255U, 1U, 11U, 10U,
        {0, 1, 9, 6, 13, 7, 3, 5, 15, 2, 12, 14, 10, 4, 11, 8,
         16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        19U, 4U, UINT16_C(0xd794), UINT32_C(0xd79435e5), UINT64_C(0xd79435e50d79435e),
        15U, 8U, 247U, 1U, 3U, 15U,
        {0, 1, 10, 13, 5, 4, 16, 11, 12, 17, 2, 7, 8, 3, 15, 14,
         6, 9, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        23U, 4U, UINT16_C(0xb216), UINT32_C(0xb21642c8), UINT64_C(0xb21642c8590b2164),
        7U, 4U, 253U, 1U, 11U, 22U,
        {0, 1, 12, 8, 6, 14, 4, 10, 3, 18, 7, 21, 2, 16, 5, 20,
         13, 19, 9, 17, 15, 11, 22, 0, 0, 0, 0, 0, 0, 0, 0, 0}
    },
    {
        29U, 4U, UINT16_C(0x8d3d), UINT32_C(0x8d3dcb08), UINT64_C(0x8d3dcb08d3dcb08d),
        13U, 8U, 232U, 3U, 12U, 11U,
        {0, 1, 15, 10, 22, 6, 5, 25, 11, 13, 3, 8, 17, 9, 27, 2,
         20, 12, 21, 26, 16, 18, 4, 24, 23, 7, 19, 14, 28, 0, 0, 0}
    },
    {
        31U, 4U, UINT16_C(0x8421), UINT32_C(0x84210842), UINT64_C(0x8421084210842108),
        8U, 5U, 248U, 2U, 5U, 8U,
        {0, 1, 16, 21, 8, 25, 26, 9, 4, 7, 28, 17, 13, 12, 20, 29,
         2, 11, 19, 18, 14, 3, 24, 27, 22, 5, 6, 23, 10, 15, 30, 0}
    }
};

static const safe_snova_qinfo_t *safe_snova_get_qinfo(uint8_t q) {
    size_t i;
    for (i = 0U; i < 8U; i++) {
        if (safe_snova_qtable[i].q == q) {
            return &safe_snova_qtable[i];
        }
    }
    return NULL;
}

static void safe_snova_simd_cleanup(void) {
#if defined(SAFE_SNOVA_HAVE_AVX2)
    _mm256_zeroupper();
#endif
}

/* =========================================================================
 * Block 1: Certified SplitRank Zero-DIV Arithmetic, Codecs, and Samplers
 * ========================================================================= */

uint8_t safe_snova_mod_q(uint32_t x, uint8_t q) {
    if (q == 16U) {
        return (uint8_t)(x & UINT32_C(0x0f));
    }
    if (q == 11U) {
        return safe_snova_mod_11(x);
    }
    if (q == 13U) {
        return safe_snova_mod_13(x);
    }
    if (q == 17U) {
        return safe_snova_mod_17(x);
    }
    if (q == 19U) {
        return safe_snova_mod_19(x);
    }
    if (q == 23U) {
        return safe_snova_mod_23(x);
    }
    if (q == 29U) {
        return safe_snova_mod_29(x);
    }
    if (q == 31U) {
        return safe_snova_mod_31(x);
    }
    return 0U;
}

void safe_snova_divmod_q32(
    uint32_t val,
    uint8_t q,
    uint32_t *quo_out,
    uint32_t *rem_out
) {
    const safe_snova_qinfo_t *qi;
    uint32_t quo = 0U;
    uint32_t rem = 0U;

    if (q == 16U) {
        quo = val >> 4;
        rem = val & UINT32_C(0x0f);
    } else {
        qi = safe_snova_get_qinfo(q);
        if (qi != NULL) {
            safe_pqc_recip32_divmod(val, (uint32_t)q, qi->recip32, (unsigned)qi->shift, &quo, &rem);
        }
    }
    if (quo_out != NULL) {
        *quo_out = quo;
    }
    if (rem_out != NULL) {
        *rem_out = rem;
    }
}

void safe_snova_divmod_q64(
    uint64_t val,
    uint8_t q,
    uint64_t *quo_out,
    uint64_t *rem_out
) {
    const safe_snova_qinfo_t *qi;
    uint64_t quo = 0U;
    uint64_t rem = 0U;

    if (q == 16U) {
        quo = val >> 4;
        rem = val & UINT64_C(0x0f);
    } else {
        qi = safe_snova_get_qinfo(q);
        if (qi != NULL) {
            uint64_t hi = safe_pqc_mulhi64(val, qi->recip64);
            uint64_t qh = (qi->shift == 3U) ? (hi >> 3) : (hi >> 4);
            uint64_t r = val - qh * (uint64_t)q;
            uint64_t cm = safe_pqc_ct_le_u64((uint64_t)q, r);
            quo = qh + (cm & UINT64_C(1));
            rem = r - ((uint64_t)q & cm);
        }
    }
    if (quo_out != NULL) {
        *quo_out = quo;
    }
    if (rem_out != NULL) {
        *rem_out = rem;
    }
}

uint32_t safe_snova_i_prime(uint32_t mi, uint32_t alpha, uint32_t m1) {
    safe_pqc_recip32_t rc;
    uint32_t quo;
    uint32_t alpha_mod;
    uint32_t mi_mod;
    uint64_t sum;
    if (m1 == 0U) {
        return 0U;
    }
    safe_pqc_recip32_init(&rc, m1);
    safe_pqc_recip32_apply(alpha, &rc, &quo, &alpha_mod);
    safe_pqc_recip32_apply(mi, &rc, &quo, &mi_mod);
    (void)quo;
    sum = (uint64_t)alpha_mod + (uint64_t)mi_mod;
    return (uint32_t)(sum - ((uint64_t)m1 & safe_pqc_ct_le_u64((uint64_t)m1, sum)));
}

uint32_t safe_snova_mi_from_prime(uint32_t mi_prime, uint32_t alpha, uint32_t m1) {
    safe_pqc_recip32_t rc;
    uint32_t quo;
    uint32_t alpha_mod;
    uint64_t sum;
    if (m1 == 0U) {
        return 0U;
    }
    safe_pqc_recip32_init(&rc, m1);
    safe_pqc_recip32_apply(alpha, &rc, &quo, &alpha_mod);
    safe_pqc_recip32_apply(mi_prime, &rc, &quo, &mi_prime);
    (void)quo;
    sum = (uint64_t)mi_prime + (uint64_t)m1 - (uint64_t)alpha_mod;
    return (uint32_t)(sum - ((uint64_t)m1 & safe_pqc_ct_le_u64((uint64_t)m1, sum)));
}

void safe_snova_pkx_divmod(
    uint32_t index,
    uint32_t pkx_block_bytes,
    uint32_t *block_out,
    uint32_t *pos_out
) {
    safe_pqc_recip32_t rc;
    uint32_t d = pkx_block_bytes << 1;
    uint32_t quo = 0U;
    uint32_t rem = 0U;
    if (d > 0U) {
        safe_pqc_recip32_init(&rc, d);
        safe_pqc_recip32_apply(index, &rc, &quo, &rem);
    }
    if (block_out != NULL) {
        *block_out = quo;
    }
    if (pos_out != NULL) {
        *pos_out = rem;
    }
}

/* Constant-time GF(16) = GF(2)[x]/(x^4 + x + 1) multiplication without LUTs. */
SAFE_PQC_INLINE uint8_t safe_snova_gf16_mul_ct(uint8_t a, uint8_t b) {
    uint32_t ua = (uint32_t)a & UINT32_C(0x0f);
    uint32_t ub = (uint32_t)b & UINT32_C(0x0f);
    uint32_t m0 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (ua & 1U));
    uint32_t m1 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 1) & 1U));
    uint32_t m2 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 2) & 1U));
    uint32_t m3 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 3) & 1U));
    uint32_t r8 = (ub & m0) ^ ((ub << 1) & m1) ^ ((ub << 2) & m2) ^ ((ub << 3) & m3);
    uint32_t hi = r8 >> 4;
    uint32_t h0 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (hi & 1U));
    uint32_t h1 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((hi >> 1) & 1U));
    uint32_t h2 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((hi >> 2) & 1U));
    uint32_t red = (UINT32_C(0x03) & h0) ^ (UINT32_C(0x06) & h1) ^ (UINT32_C(0x0c) & h2);
    return (uint8_t)((r8 ^ red) & UINT32_C(0x0f));
}

uint8_t safe_snova_gf_add(uint8_t a, uint8_t b, uint8_t q) {
    if (q == 16U) {
        return (uint8_t)((a ^ b) & UINT8_C(0x0f));
    }
    return safe_snova_mod_q((uint32_t)a + (uint32_t)b, q);
}

uint8_t safe_snova_gf_sub(uint8_t a, uint8_t b, uint8_t q) {
    uint32_t ar;
    uint32_t br;
    if (q == 16U) {
        return (uint8_t)((a ^ b) & UINT8_C(0x0f));
    }
    ar = (uint32_t)safe_snova_mod_q((uint32_t)a, q);
    br = (uint32_t)safe_snova_mod_q((uint32_t)b, q);
    return safe_snova_mod_q(ar + (uint32_t)q - br, q);
}

uint8_t safe_snova_gf_mul(uint8_t a, uint8_t b, uint8_t q) {
    if (q == 16U) {
        return safe_snova_gf16_mul_ct(a, b);
    }
    return safe_snova_mod_q((uint32_t)a * (uint32_t)b, q);
}

/* Portable C99 5-step constant-time Fermat a^(q - 2) inversion (0 -> 0). */
static uint8_t safe_snova_gf_inv_fermat(uint8_t a, uint8_t q) {
    uint32_t e = (uint32_t)q - 2U;
    uint8_t base = safe_snova_mod_q((uint32_t)a, q);
    uint8_t acc = 1U;
    unsigned bit;

    for (bit = 0U; bit < 5U; bit++) {
        uint32_t mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((e >> bit) & UINT32_C(1)));
        uint8_t prod = safe_snova_gf_mul(acc, base, q);
        acc = (uint8_t)safe_pqc_ct_select_u32(mask, (uint32_t)prod, (uint32_t)acc);
        base = safe_snova_gf_mul(base, base, q);
    }
    return acc;
}

uint8_t safe_snova_gf_inv(uint8_t a, uint8_t q) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    uint8_t r;
    if (qi == NULL) {
        return 0U;
    }
    r = safe_snova_mod_q((uint32_t)a, q);

#if defined(SAFE_SNOVA_HAVE_AVX2)
    {
        __m128i tbl_lo = _mm_loadu_si128((const __m128i *)(const void *)&qi->inv_tbl[0]);
        __m128i tbl_hi = _mm_loadu_si128((const __m128i *)(const void *)&qi->inv_tbl[16]);
        __m128i vr = _mm_set1_epi8((char)r);
        __m128i is_hi = _mm_cmpeq_epi8(_mm_and_si128(vr, _mm_set1_epi8(0x10)), _mm_set1_epi8(0x10));
        __m128i low4 = _mm_and_si128(vr, _mm_set1_epi8(0x0f));
        __m128i hi_dis = _mm_andnot_si128(is_hi, _mm_set1_epi8((char)0x80));
        __m128i out = _mm_or_si128(
            _mm_shuffle_epi8(tbl_lo, _mm_or_si128(low4, is_hi)),
            _mm_shuffle_epi8(tbl_hi, _mm_or_si128(low4, hi_dis))
        );
        return (uint8_t)((uint32_t)_mm_cvtsi128_si32(out) & UINT32_C(0xff));
    }
#elif defined(SAFE_SNOVA_HAVE_NEON)
    {
        uint8x16x2_t tbl;
        uint8x16_t out;
        tbl.val[0] = vld1q_u8(&qi->inv_tbl[0]);
        tbl.val[1] = vld1q_u8(&qi->inv_tbl[16]);
        out = vqtbl2q_u8(tbl, vdupq_n_u8(r));
        return vgetq_lane_u8(out, 0);
    }
#else
    return safe_snova_gf_inv_fermat(r, q);
#endif
}

#if defined(SAFE_SNOVA_HAVE_AVX2)
SAFE_PQC_INLINE __m256i safe_snova_avx2_mod_u16(
    __m256i x,
    uint16_t q,
    uint16_t recip16,
    unsigned shift
) {
    const __m256i vrec = _mm256_set1_epi16((short)recip16);
    const __m256i vq = _mm256_set1_epi16((short)q);
    __m256i qh = _mm256_mulhi_epu16(x, vrec);
    __m256i rem;
    __m256i ge;
    qh = (shift == 3U) ? _mm256_srli_epi16(qh, 3) : _mm256_srli_epi16(qh, 4);
    rem = _mm256_sub_epi16(x, _mm256_mullo_epi16(qh, vq));
    ge = _mm256_cmpgt_epi16(rem, _mm256_set1_epi16((short)(q - 1U)));
    return _mm256_sub_epi16(rem, _mm256_and_si256(vq, ge));
}
#endif

#if defined(SAFE_SNOVA_HAVE_NEON)
SAFE_PQC_INLINE uint16x8_t safe_snova_neon_mod_u16(
    uint16x8_t x,
    uint16_t q,
    uint16_t recip16,
    unsigned shift
) {
    const uint16x4_t vrec = vdup_n_u16(recip16);
    const uint16x8_t vq = vdupq_n_u16(q);
    uint32x4_t p_lo = vmull_u16(vget_low_u16(x), vrec);
    uint32x4_t p_hi = vmull_u16(vget_high_u16(x), vrec);
    uint16x8_t hi = vcombine_u16(vshrn_n_u32(p_lo, 16), vshrn_n_u32(p_hi, 16));
    uint16x8_t qh = (shift == 3U) ? vshrq_n_u16(hi, 3) : vshrq_n_u16(hi, 4);
    uint16x8_t rem = vmlsq_u16(x, qh, vq);
    uint16x8_t ge = vcgeq_u16(rem, vq);
    return vsubq_u16(rem, vandq_u16(vq, ge));
}
#endif

void safe_snova_gf_inv_batch(
    uint8_t *dst,
    const uint8_t *src,
    size_t len,
    uint8_t q
) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    size_t i = 0U;
    if (dst == NULL || (src == NULL && len > 0U) || qi == NULL) {
        return;
    }

#if defined(SAFE_SNOVA_HAVE_AVX2)
    {
        const __m128i tbl_lo = _mm_loadu_si128((const __m128i *)(const void *)&qi->inv_tbl[0]);
        const __m128i tbl_hi = _mm_loadu_si128((const __m128i *)(const void *)&qi->inv_tbl[16]);
        const __m128i m_0f = _mm_set1_epi8(0x0f);
        const __m128i m_10 = _mm_set1_epi8(0x10);
        const __m128i m_80 = _mm_set1_epi8((char)0x80);
        for (; i + 16U <= len; i += 16U) {
            __m128i in8 = _mm_loadu_si128((const __m128i *)(const void *)&src[i]);
            __m128i r8;
            if (q == 16U) {
                r8 = _mm_and_si128(in8, m_0f);
            } else {
                __m256i r16 = safe_snova_avx2_mod_u16(
                    _mm256_cvtepu8_epi16(in8),
                    (uint16_t)q,
                    qi->recip16,
                    (unsigned)qi->shift
                );
                r8 = _mm_packus_epi16(
                    _mm256_castsi256_si128(r16),
                    _mm256_extracti128_si256(r16, 1)
                );
            }
            {
                __m128i is_hi = _mm_cmpeq_epi8(_mm_and_si128(r8, m_10), m_10);
                __m128i low4 = _mm_and_si128(r8, m_0f);
                __m128i hi_dis = _mm_andnot_si128(is_hi, m_80);
                __m128i out8 = _mm_or_si128(
                    _mm_shuffle_epi8(tbl_lo, _mm_or_si128(low4, is_hi)),
                    _mm_shuffle_epi8(tbl_hi, _mm_or_si128(low4, hi_dis))
                );
                _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
            }
        }
    }
    safe_snova_simd_cleanup();
#elif defined(SAFE_SNOVA_HAVE_NEON)
    {
        uint8x16x2_t tbl;
        tbl.val[0] = vld1q_u8(&qi->inv_tbl[0]);
        tbl.val[1] = vld1q_u8(&qi->inv_tbl[16]);
        for (; i + 16U <= len; i += 16U) {
            uint8x16_t in8 = vld1q_u8(&src[i]);
            uint8x16_t idx;
            if (q == 16U) {
                idx = vandq_u8(in8, vdupq_n_u8(0x0fU));
            } else {
                uint16x8_t lo16 = safe_snova_neon_mod_u16(
                    vmovl_u8(vget_low_u8(in8)),
                    (uint16_t)q,
                    qi->recip16,
                    (unsigned)qi->shift
                );
                uint16x8_t hi16 = safe_snova_neon_mod_u16(
                    vmovl_u8(vget_high_u8(in8)),
                    (uint16_t)q,
                    qi->recip16,
                    (unsigned)qi->shift
                );
                idx = vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16));
            }
            vst1q_u8(&dst[i], vqtbl2q_u8(tbl, idx));
        }
    }
#endif

    for (; i < len; i++) {
        dst[i] = safe_snova_gf_inv_fermat(src[i], q);
    }
}

void safe_snova_mod_batch_u16(
    uint8_t *dst,
    const uint16_t *src,
    size_t len,
    uint8_t q
) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    size_t i = 0U;
    if (dst == NULL || (src == NULL && len > 0U) || qi == NULL) {
        return;
    }

#if defined(SAFE_SNOVA_HAVE_AVX2)
    if (q == 16U) {
        const __m256i m0f = _mm256_set1_epi16(0x000f);
        for (; i + 16U <= len; i += 16U) {
            __m256i v = _mm256_and_si256(
                _mm256_loadu_si256((const __m256i *)(const void *)&src[i]),
                m0f
            );
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(v),
                _mm256_extracti128_si256(v, 1)
            );
            _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
        }
    } else {
        for (; i + 16U <= len; i += 16U) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)&src[i]);
            __m256i red = safe_snova_avx2_mod_u16(v, (uint16_t)q, qi->recip16, (unsigned)qi->shift);
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(red),
                _mm256_extracti128_si256(red, 1)
            );
            _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
        }
    }
    safe_snova_simd_cleanup();
#elif defined(SAFE_SNOVA_HAVE_NEON)
    if (q == 16U) {
        const uint16x8_t m0f = vdupq_n_u16(0x000fU);
        for (; i + 8U <= len; i += 8U) {
            uint16x8_t v = vandq_u16(vld1q_u16(&src[i]), m0f);
            vst1_u8(&dst[i], vmovn_u16(v));
        }
    } else {
        for (; i + 8U <= len; i += 8U) {
            uint16x8_t v = vld1q_u16(&src[i]);
            uint16x8_t red = safe_snova_neon_mod_u16(v, (uint16_t)q, qi->recip16, (unsigned)qi->shift);
            vst1_u8(&dst[i], vmovn_u16(red));
        }
    }
#endif

    for (; i < len; i++) {
        dst[i] = safe_snova_mod_q((uint32_t)src[i], q);
    }
}

/* Zero-DIV computation of BYTES_GF(num_gf) = (PACK_BYTES * num_gf + PACK_GF - 1) / PACK_GF. */
size_t safe_snova_bytes_gf(size_t num_gf, uint8_t q) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    uint64_t num;
    uint64_t quo = 0U;
    uint64_t rem = 0U;
    if (qi == NULL || num_gf == 0U) {
        return 0U;
    }
    num = (uint64_t)qi->pack_bytes * (uint64_t)num_gf + (uint64_t)qi->pack_gf - UINT64_C(1);
    if (qi->pack_gf == 2U) {
        return (size_t)(num >> 1);
    }
    if (qi->pack_gf == 8U) {
        return (size_t)(num >> 3);
    }
    if (qi->pack_gf == 16U) {
        return (size_t)(num >> 4);
    }
    if (qi->pack_gf == 7U) {
        safe_pqc_recip64_divmod(num, UINT64_C(7), UINT64_C(0x9249249249249249), 2U, &quo, &rem);
    } else if (qi->pack_gf == 13U) {
        safe_pqc_recip64_divmod(num, UINT64_C(13), UINT64_C(0x9d89d89d89d89d89), 3U, &quo, &rem);
    } else {
        /* pack_gf == 15 */
        safe_pqc_recip64_divmod(num, UINT64_C(15), UINT64_C(0x8888888888888888), 3U, &quo, &rem);
    }
    (void)rem;
    return (size_t)quo;
}

int safe_snova_compress_gf_ct(
    uint8_t *bytes_out,
    const uint8_t *gf_in,
    size_t num_gf,
    uint8_t q
) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    size_t num_bytes;
    size_t idx = 0U;
    size_t out_idx = 0U;

    if (qi == NULL) {
        return SAFE_SNOVA_ERR_PARAM;
    }
    if ((bytes_out == NULL || gf_in == NULL) && num_gf > 0U) {
        return SAFE_SNOVA_ERR_PARAM;
    }
    if (num_gf == 0U) {
        return SAFE_SNOVA_OK;
    }
    if (q == 16U) {
        return safe_snova_pack_gf16_ct(bytes_out, gf_in, num_gf);
    }

    num_bytes = safe_snova_bytes_gf(num_gf, q);
    while (idx < num_gf) {
        uint64_t val = 0U;
        uint64_t fact = 1U;
        unsigned i1 = 0U;
        unsigned j1 = 0U;

        while (i1 < (unsigned)qi->pack_gf && idx < num_gf) {
            uint8_t elem = safe_snova_mod_q((uint32_t)gf_in[idx], q);
            val += fact * (uint64_t)elem;
            fact *= (uint64_t)q;
            idx++;
            i1++;
        }
        while (j1 < (unsigned)qi->pack_bytes && out_idx < num_bytes) {
            bytes_out[out_idx] = (uint8_t)(val & UINT64_C(0xff));
            val >>= 8;
            out_idx++;
            j1++;
        }
        safe_pqc_zeroize(&val, sizeof(val));
    }

    return SAFE_SNOVA_OK;
}

int safe_snova_expand_gf_ct(
    uint8_t *gf_out,
    const uint8_t *bytes_in,
    size_t num_gf,
    uint8_t q
) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    size_t num_bytes;
    size_t idx = 0U;
    size_t out_idx = 0U;
    uint64_t excess_acc = 0U;
    uint32_t canon_mask;
    size_t i;

    if (qi == NULL) {
        return SAFE_SNOVA_ERR_PARAM;
    }
    if ((gf_out == NULL || bytes_in == NULL) && num_gf > 0U) {
        return SAFE_SNOVA_ERR_PARAM;
    }
    if (num_gf == 0U) {
        return SAFE_SNOVA_OK;
    }
    if (q == 16U) {
        return safe_snova_unpack_gf16_canonical(gf_out, bytes_in, num_gf);
    }

    num_bytes = safe_snova_bytes_gf(num_gf, q);
    while (out_idx < num_gf) {
        uint64_t val = 0U;
        unsigned i1 = 0U;
        unsigned j1 = 0U;

        while (i1 < (unsigned)qi->pack_bytes && idx < num_bytes) {
            val |= ((uint64_t)bytes_in[idx]) << (8U * i1);
            idx++;
            i1++;
        }
        while (j1 < (unsigned)qi->pack_gf && out_idx < num_gf) {
            uint64_t hi = safe_pqc_mulhi64(val, qi->recip64);
            uint64_t quo = (qi->shift == 3U) ? (hi >> 3) : (hi >> 4);
            uint64_t rem = val - quo * (uint64_t)q;
            uint64_t cm = safe_pqc_ct_le_u64((uint64_t)q, rem);
            quo += cm & UINT64_C(1);
            rem -= (uint64_t)q & cm;
            gf_out[out_idx] = (uint8_t)rem;
            val = quo;
            out_idx++;
            j1++;
        }
        excess_acc |= val;
        safe_pqc_zeroize(&val, sizeof(val));
    }

    canon_mask = (uint32_t)safe_pqc_ct_is_zero_u64(excess_acc);
    safe_pqc_zeroize(&excess_acc, sizeof(excess_acc));
    for (i = 0U; i < num_gf; i++) {
        gf_out[i] = (uint8_t)(gf_out[i] & (uint8_t)canon_mask);
    }
    return (int)safe_pqc_ct_select_u32(canon_mask, (uint32_t)SAFE_SNOVA_OK, (uint32_t)SAFE_SNOVA_ERR_CANONICAL);
}

static void safe_snova_compact_left_u32(uint32_t *w, size_t n) {
    size_t step;
    if (n <= 1U) {
        return;
    }
    for (step = 1U; step < n; step <<= 1) {
        const uint32_t act_bit = UINT32_C(0x100);
        const uint32_t step_bit = (uint32_t)step << 9;
        const uint32_t both_bits = act_bit | step_bit;
        size_t limit = n - step;
        size_t j = 0U;

#if defined(SAFE_SNOVA_HAVE_AVX2)
        {
            const __m256i v_act = _mm256_set1_epi32((int)act_bit);
            const __m256i v_both = _mm256_set1_epi32((int)both_bits);
            for (; j + 8U <= limit; j += 8U) {
                __m256i wj = _mm256_loadu_si256((const __m256i *)(const void *)&w[j]);
                __m256i wk = _mm256_loadu_si256((const __m256i *)(const void *)&w[j + step]);
                __m256i stay = _mm256_cmpeq_epi32(_mm256_and_si256(wj, v_both), v_act);
                __m256i move = _mm256_cmpeq_epi32(_mm256_and_si256(wk, v_both), v_both);
                __m256i res = _mm256_or_si256(_mm256_and_si256(wj, stay), _mm256_and_si256(wk, move));
                _mm256_storeu_si256((__m256i *)(void *)&w[j], res);
            }
        }
#elif defined(SAFE_SNOVA_HAVE_NEON)
        {
            const uint32x4_t v_act = vdupq_n_u32(act_bit);
            const uint32x4_t v_both = vdupq_n_u32(both_bits);
            for (; j + 4U <= limit; j += 4U) {
                uint32x4_t wj = vld1q_u32(&w[j]);
                uint32x4_t wk = vld1q_u32(&w[j + step]);
                uint32x4_t stay = vceqq_u32(vandq_u32(wj, v_both), v_act);
                uint32x4_t move = vceqq_u32(vandq_u32(wk, v_both), v_both);
                uint32x4_t res = vorrq_u32(vandq_u32(wj, stay), vandq_u32(wk, move));
                vst1q_u32(&w[j], res);
            }
        }
#endif

        for (; j < limit; j++) {
            uint32_t wj = w[j];
            uint32_t wk = w[j + step];
            uint32_t stay = safe_pqc_ct_eq_u32(wj & both_bits, act_bit);
            uint32_t move = safe_pqc_ct_eq_u32(wk & both_bits, both_bits);
            w[j] = (wj & stay) | (wk & move);
        }
        for (; j < n; j++) {
            uint32_t wj = w[j];
            uint32_t stay = safe_pqc_ct_eq_u32(wj & both_bits, act_bit);
            w[j] = wj & stay;
        }
    }
}

size_t safe_snova_sample_fq_ct(
    uint8_t *gf_out,
    size_t max_out,
    const uint8_t *raw_in,
    size_t raw_len,
    uint8_t q
) {
    uint32_t work[SAFE_SNOVA_SAMPLE_MAX];
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    uint32_t holes = 0U;
    uint32_t accepted = 0U;
    size_t i;

    if (qi == NULL || (gf_out == NULL && max_out > 0U) ||
        (raw_in == NULL && raw_len > 0U)) {
        return 0U;
    }

    if (q == 16U) {
        size_t out_pos = 0U;
        for (i = 0U; i < raw_len && out_pos < max_out; i++) {
            gf_out[out_pos++] = (uint8_t)(raw_in[i] & UINT8_C(0x0f));
            if (out_pos < max_out) {
                gf_out[out_pos++] = (uint8_t)(raw_in[i] >> 4);
            }
        }
        for (i = out_pos; i < max_out; i++) {
            gf_out[i] = 0U;
        }
        return out_pos;
    }

    if (raw_len > SAFE_SNOVA_SAMPLE_MAX) {
        raw_len = SAFE_SNOVA_SAMPLE_MAX;
    }

    for (i = 0U; i < raw_len; i++) {
        uint32_t b = (uint32_t)raw_in[i];
        uint32_t valid = safe_pqc_ct_lt_u32(b, (uint32_t)qi->rej_limit);
        uint32_t r = (uint32_t)safe_snova_mod_q(b, q);
        work[i] = (r | UINT32_C(0x100) | (holes << 9)) & valid;
        holes += (~valid) & UINT32_C(1);
        accepted += valid & UINT32_C(1);
    }

    safe_snova_compact_left_u32(work, raw_len);

    for (i = 0U; i < max_out; i++) {
        uint32_t w = (i < raw_len) ? work[i] : 0U;
        gf_out[i] = (uint8_t)(w & UINT32_C(0xff));
    }

    safe_pqc_zeroize(work, raw_len * sizeof(uint32_t));
    safe_snova_simd_cleanup();

    {
        uint32_t max_u32 = (uint32_t)max_out;
        uint32_t cap_mask = safe_pqc_ct_lt_u32(max_u32, accepted);
        return (size_t)safe_pqc_ct_select_u32(cap_mask, max_u32, accepted);
    }
}

/* =========================================================================
 * Block 2: Constant-Time Prime-Field Gauss and M + a*S Invertible Latch
 * ========================================================================= */

int safe_snova_set_S(uint8_t *S_out, size_t l, uint8_t q) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    size_t i;
    size_t j;

    if (S_out == NULL || qi == NULL || l == 0U || l > SAFE_SNOVA_MAX_L) {
        return SAFE_SNOVA_ERR_PARAM;
    }

    if (q == 16U) {
        for (i = 0U; i < l; i++) {
            for (j = 0U; j < l; j++) {
                S_out[i * l + j] = (uint8_t)(8U - (unsigned)(i + j));
            }
        }
        if (l == 5U) {
            S_out[24] = 9U;
        }
    } else {
        for (i = 0U; i < l; i++) {
            for (j = 0U; j < l; j++) {
                S_out[i * l + j] = (uint8_t)(((unsigned)qi->q_a + (unsigned)(i + j)) & (unsigned)qi->q_b);
            }
        }
        S_out[l * l - 1U] = qi->q_c;
    }

    return SAFE_SNOVA_OK;
}

SAFE_PQC_INLINE uint8_t safe_snova_det2x2(
    uint8_t a00,
    uint8_t a01,
    uint8_t a10,
    uint8_t a11,
    uint8_t q
) {
    return safe_snova_gf_sub(
        safe_snova_gf_mul(a00, a11, q),
        safe_snova_gf_mul(a01, a10, q),
        q
    );
}

uint8_t safe_snova_mat_det_ct(const uint8_t *a, size_t l, uint8_t q) {
    if (a == NULL || safe_snova_get_qinfo(q) == NULL || l == 0U || l > SAFE_SNOVA_MAX_L) {
        return 0U;
    }

    if (l == 1U) {
        return safe_snova_mod_q((uint32_t)a[0], q);
    }
    if (l == 2U) {
        return safe_snova_det2x2(a[0], a[1], a[2], a[3], q);
    }
    if (l == 3U) {
        uint8_t t0 = safe_snova_gf_mul(a[0], safe_snova_det2x2(a[4], a[5], a[7], a[8], q), q);
        uint8_t t1 = safe_snova_gf_mul(a[1], safe_snova_det2x2(a[5], a[3], a[8], a[6], q), q);
        uint8_t t2 = safe_snova_gf_mul(a[2], safe_snova_det2x2(a[3], a[4], a[6], a[7], q), q);
        return safe_snova_gf_add(safe_snova_gf_add(t0, t1, q), t2, q);
    }
    if (l == 4U) {
        static const uint8_t p4[6][4] = {
            {0, 1, 2, 3},
            {0, 2, 3, 1},
            {0, 3, 1, 2},
            {1, 2, 0, 3},
            {1, 3, 2, 0},
            {2, 3, 0, 1}
        };
        uint8_t det = 0U;
        size_t i;
        for (i = 0U; i < 6U; i++) {
            uint8_t x1 = p4[i][0];
            uint8_t y1 = p4[i][1];
            uint8_t x2 = p4[i][2];
            uint8_t y2 = p4[i][3];
            uint8_t dl = safe_snova_det2x2(a[x1], a[y1], a[4U + x1], a[4U + y1], q);
            uint8_t dr = safe_snova_det2x2(a[8U + x2], a[8U + y2], a[12U + x2], a[12U + y2], q);
            det = safe_snova_gf_add(det, safe_snova_gf_mul(dl, dr, q), q);
        }
        return det;
    }
    {
        static const uint8_t p5[10][5] = {
            {0, 1, 2, 3, 4},
            {0, 2, 3, 1, 4},
            {0, 3, 1, 2, 4},
            {0, 4, 1, 3, 2},
            {1, 2, 0, 3, 4},
            {1, 3, 2, 0, 4},
            {1, 4, 2, 3, 0},
            {2, 3, 0, 1, 4},
            {2, 4, 0, 3, 1},
            {3, 4, 2, 0, 1}
        };
        uint8_t det = 0U;
        size_t i;
        for (i = 0U; i < 10U; i++) {
            uint8_t x1 = p5[i][0];
            uint8_t y1 = p5[i][1];
            uint8_t x2 = p5[i][2];
            uint8_t y2 = p5[i][3];
            uint8_t z2 = p5[i][4];
            uint8_t dl = safe_snova_det2x2(a[x1], a[y1], a[5U + x1], a[5U + y1], q);
            uint8_t r0 = safe_snova_gf_mul(
                safe_snova_det2x2(a[10U + x2], a[10U + y2], a[15U + x2], a[15U + y2], q),
                a[20U + z2],
                q
            );
            uint8_t r1 = safe_snova_gf_mul(
                safe_snova_det2x2(a[10U + y2], a[10U + z2], a[15U + y2], a[15U + z2], q),
                a[20U + x2],
                q
            );
            uint8_t r2 = safe_snova_gf_mul(
                safe_snova_det2x2(a[10U + z2], a[10U + x2], a[15U + z2], a[15U + x2], q),
                a[20U + y2],
                q
            );
            uint8_t dr = safe_snova_gf_add(r0, safe_snova_gf_add(r1, r2, q), q);
            det = safe_snova_gf_add(det, safe_snova_gf_mul(dl, dr, q), q);
        }
        return det;
    }
}

int safe_snova_make_invertible_ct(
    uint8_t *mat_out,
    const uint8_t *orig,
    const uint8_t *S_opt,
    size_t l,
    uint8_t q
) {
    uint8_t S_local[SAFE_SNOVA_MAX_L * SAFE_SNOVA_MAX_L];
    uint8_t cur[SAFE_SNOVA_MAX_L * SAFE_SNOVA_MAX_L];
    uint8_t best[SAFE_SNOVA_MAX_L * SAFE_SNOVA_MAX_L];
    const uint8_t *S_mat;
    size_t l2;
    uint32_t found;
    uint8_t d0;
    uint8_t f1;
    size_t k;

    if (mat_out == NULL || orig == NULL || safe_snova_get_qinfo(q) == NULL ||
        l == 0U || l > SAFE_SNOVA_MAX_L) {
        return SAFE_SNOVA_ERR_PARAM;
    }

    l2 = l * l;
    if (S_opt != NULL) {
        S_mat = S_opt;
    } else {
        (void)safe_snova_set_S(S_local, l, q);
        S_mat = S_local;
    }

    for (k = 0U; k < l2; k++) {
        uint8_t v = safe_snova_mod_q((uint32_t)orig[k], q);
        cur[k] = v;
        best[k] = v;
    }

    d0 = safe_snova_mat_det_ct(cur, l, q);
    found = ~safe_pqc_ct_is_zero_u32((uint32_t)d0);

    for (f1 = 1U; f1 < q; f1++) {
        uint8_t d;
        uint32_t nz;
        uint32_t take;

        if (l > 1U) {
            for (k = 0U; k < l2; k++) {
                cur[k] = safe_snova_gf_add(cur[k], safe_snova_gf_mul(f1, S_mat[k], q), q);
            }
        } else {
            cur[0] = 1U;
        }

        d = safe_snova_mat_det_ct(cur, l, q);
        nz = ~safe_pqc_ct_is_zero_u32((uint32_t)d);
        take = nz & (~found);
        safe_pqc_ct_cmov_bytes(best, cur, l2, (uint64_t)(take & UINT32_C(1)));
        found |= nz;
    }

    memcpy(mat_out, best, l2);
    safe_pqc_zeroize(S_local, sizeof(S_local));
    safe_pqc_zeroize(cur, sizeof(cur));
    safe_pqc_zeroize(best, sizeof(best));

    return (int)safe_pqc_ct_select_u32(found, (uint32_t)SAFE_SNOVA_OK, (uint32_t)SAFE_SNOVA_ERR_SINGULAR);
}

static void safe_snova_row_elim_ct(
    uint8_t *dst,
    const uint8_t *piv,
    uint8_t gji,
    size_t len,
    const safe_snova_qinfo_t *qi
) {
    uint8_t q = qi->q;
    size_t k = 0U;

    if (q == 16U) {
#if defined(SAFE_SNOVA_HAVE_AVX2)
        uint8_t g1 = gji & UINT8_C(0x0f);
        uint8_t g2 = safe_snova_gf16_mul_ct(g1, 2U);
        uint8_t g4 = safe_snova_gf16_mul_ct(g1, 4U);
        uint8_t g8 = safe_snova_gf16_mul_ct(g1, 8U);
        const __m128i idx_seq = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m128i m0 = _mm_cmpeq_epi8(_mm_and_si128(idx_seq, _mm_set1_epi8(1)), _mm_set1_epi8(1));
        __m128i m1 = _mm_cmpeq_epi8(_mm_and_si128(idx_seq, _mm_set1_epi8(2)), _mm_set1_epi8(2));
        __m128i m2 = _mm_cmpeq_epi8(_mm_and_si128(idx_seq, _mm_set1_epi8(4)), _mm_set1_epi8(4));
        __m128i m3 = _mm_cmpeq_epi8(_mm_and_si128(idx_seq, _mm_set1_epi8(8)), _mm_set1_epi8(8));
        __m128i tbl128 = _mm_xor_si128(
            _mm_xor_si128(_mm_and_si128(m0, _mm_set1_epi8((char)g1)),
                          _mm_and_si128(m1, _mm_set1_epi8((char)g2))),
            _mm_xor_si128(_mm_and_si128(m2, _mm_set1_epi8((char)g4)),
                          _mm_and_si128(m3, _mm_set1_epi8((char)g8)))
        );
        for (; k + 16U <= len; k += 16U) {
            __m128i vd = _mm_loadu_si128((const __m128i *)(const void *)&dst[k]);
            __m128i vp = _mm_loadu_si128((const __m128i *)(const void *)&piv[k]);
            __m128i prod = _mm_shuffle_epi8(tbl128, _mm_and_si128(vp, _mm_set1_epi8(0x0f)));
            _mm_storeu_si128((__m128i *)(void *)&dst[k], _mm_xor_si128(vd, prod));
        }
#elif defined(SAFE_SNOVA_HAVE_NEON)
        static const uint8_t seq16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        uint8_t g1 = gji & UINT8_C(0x0f);
        uint8_t g2 = safe_snova_gf16_mul_ct(g1, 2U);
        uint8_t g4 = safe_snova_gf16_mul_ct(g1, 4U);
        uint8_t g8 = safe_snova_gf16_mul_ct(g1, 8U);
        uint8x16_t vseq = vld1q_u8(seq16);
        uint8x16_t t0 = vandq_u8(vtstq_u8(vseq, vdupq_n_u8(1U)), vdupq_n_u8(g1));
        uint8x16_t t1 = vandq_u8(vtstq_u8(vseq, vdupq_n_u8(2U)), vdupq_n_u8(g2));
        uint8x16_t t2 = vandq_u8(vtstq_u8(vseq, vdupq_n_u8(4U)), vdupq_n_u8(g4));
        uint8x16_t t3 = vandq_u8(vtstq_u8(vseq, vdupq_n_u8(8U)), vdupq_n_u8(g8));
        uint8x16_t tbl = veorq_u8(veorq_u8(t0, t1), veorq_u8(t2, t3));
        for (; k + 16U <= len; k += 16U) {
            uint8x16_t vd = vld1q_u8(&dst[k]);
            uint8x16_t vp = vandq_u8(vld1q_u8(&piv[k]), vdupq_n_u8(0x0fU));
            vst1q_u8(&dst[k], veorq_u8(vd, vqtbl1q_u8(tbl, vp)));
        }
#endif
        for (; k < len; k++) {
            dst[k] = (uint8_t)((dst[k] ^ safe_snova_gf16_mul_ct(piv[k], gji)) & UINT8_C(0x0f));
        }
        return;
    }

    /* Odd-prime row elimination: dst[k] = (dst[k] + (q - gji) * piv[k]) mod q. */
    {
        uint16_t neg_mul = (uint16_t)((uint16_t)q - (uint16_t)safe_snova_mod_q((uint32_t)gji, q));
#if defined(SAFE_SNOVA_HAVE_AVX2)
        const __m256i vmul = _mm256_set1_epi16((short)neg_mul);
        for (; k + 16U <= len; k += 16U) {
            __m128i d8 = _mm_loadu_si128((const __m128i *)(const void *)&dst[k]);
            __m128i p8 = _mm_loadu_si128((const __m128i *)(const void *)&piv[k]);
            __m256i d16 = _mm256_cvtepu8_epi16(d8);
            __m256i p16 = _mm256_cvtepu8_epi16(p8);
            __m256i acc = _mm256_add_epi16(d16, _mm256_mullo_epi16(vmul, p16));
            __m256i red = safe_snova_avx2_mod_u16(acc, (uint16_t)q, qi->recip16, (unsigned)qi->shift);
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(red),
                _mm256_extracti128_si256(red, 1)
            );
            _mm_storeu_si128((__m128i *)(void *)&dst[k], out8);
        }
        if (k + 8U <= len) {
            __m128i d8 = _mm_loadl_epi64((const __m128i *)(const void *)&dst[k]);
            __m128i p8 = _mm_loadl_epi64((const __m128i *)(const void *)&piv[k]);
            __m256i d16 = _mm256_cvtepu8_epi16(d8);
            __m256i p16 = _mm256_cvtepu8_epi16(p8);
            __m256i acc = _mm256_add_epi16(d16, _mm256_mullo_epi16(vmul, p16));
            __m256i red = safe_snova_avx2_mod_u16(acc, (uint16_t)q, qi->recip16, (unsigned)qi->shift);
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(red),
                _mm_setzero_si128()
            );
            _mm_storel_epi64((__m128i *)(void *)&dst[k], out8);
            k += 8U;
        }
#elif defined(SAFE_SNOVA_HAVE_NEON)
        const uint8x8_t vmul8 = vdup_n_u8((uint8_t)neg_mul);
        for (; k + 8U <= len; k += 8U) {
            uint8x8_t d8 = vld1_u8(&dst[k]);
            uint8x8_t p8 = vld1_u8(&piv[k]);
            uint16x8_t acc = vmlal_u8(vmovl_u8(d8), p8, vmul8);
            uint16x8_t red = safe_snova_neon_mod_u16(acc, (uint16_t)q, qi->recip16, (unsigned)qi->shift);
            vst1_u8(&dst[k], vmovn_u16(red));
        }
#endif
        for (; k < len; k++) {
            uint32_t acc = (uint32_t)dst[k] + (uint32_t)neg_mul * (uint32_t)piv[k];
            dst[k] = safe_snova_mod_q(acc, q);
        }
    }
}

int safe_snova_gauss_prime_ct(
    uint8_t *aug,
    size_t dim,
    uint8_t q,
    uint8_t *sol_out
) {
    const safe_snova_qinfo_t *qi = safe_snova_get_qinfo(q);
    uint8_t sol[SAFE_SNOVA_MAX_DIM];
    size_t stride;
    uint32_t all_nonsingular = UINT32_C(0xffffffff);
    size_t i;
    size_t j;
    size_t k;

    if (aug == NULL || sol_out == NULL || qi == NULL ||
        dim == 0U || dim > SAFE_SNOVA_MAX_DIM) {
        if (sol_out != NULL && dim > 0U && dim <= SAFE_SNOVA_MAX_DIM) {
            safe_pqc_zeroize(sol_out, dim);
        }
        return SAFE_SNOVA_ERR_PARAM;
    }

    stride = dim + 1U;
    memset(sol, 0, sizeof(sol));

    /* Normalize entries modulo q upfront so neg_mul = q leaves 0-factor rows invariant. */
    for (i = 0U; i < dim * stride; i++) {
        aug[i] = safe_snova_mod_q((uint32_t)aug[i], q);
    }

    for (i = 0U; i < dim; i++) {
        uint8_t *row_i = &aug[i * stride];
        uint32_t piv_nz = ~safe_pqc_ct_is_zero_u32((uint32_t)row_i[i]);
        uint8_t inv;

        /* Barriered pivot latch: swaps row i with the first nonzero row j > i iff row_i[i] == 0. */
        for (j = i + 1U; j < dim; j++) {
            uint8_t *row_j = &aug[j * stride];
            uint32_t j_nz = ~safe_pqc_ct_is_zero_u32((uint32_t)row_j[i]);
            uint32_t do_swap = j_nz & (~piv_nz);
            safe_pqc_ct_cswap_bytes(&row_i[i], &row_j[i], stride - i, (uint64_t)(do_swap & UINT32_C(1)));
            piv_nz |= j_nz;
        }

        all_nonsingular &= piv_nz;

        inv = safe_snova_gf_inv(row_i[i], q);
        for (k = i; k < stride; k++) {
            row_i[k] = safe_snova_gf_mul(row_i[k], inv, q);
        }

        for (j = i + 1U; j < dim; j++) {
            uint8_t *row_j = &aug[j * stride];
            uint8_t gji = row_j[i];
            safe_snova_row_elim_ct(&row_j[i], &row_i[i], gji, stride - i, qi);
        }
    }

    /* Constant-time back-substitution across all dim equations. */
    for (i = dim; i > 0U; i--) {
        size_t ri = i - 1U;
        const uint8_t *row_i = &aug[ri * stride];
        uint8_t sum;
        if (q == 16U) {
            sum = 0U;
            for (k = ri + 1U; k < dim; k++) {
                sum ^= safe_snova_gf16_mul_ct(row_i[k], sol[k]);
            }
            sol[ri] = (uint8_t)((row_i[dim] ^ sum) & UINT8_C(0x0f));
        } else {
            uint32_t acc = 0U;
            for (k = ri + 1U; k < dim; k++) {
                acc += (uint32_t)row_i[k] * (uint32_t)sol[k];
            }
            sum = safe_snova_mod_q(acc, q);
            sol[ri] = safe_snova_gf_sub(row_i[dim], sum, q);
        }
    }

    for (i = 0U; i < dim; i++) {
        sol_out[i] = (uint8_t)(sol[i] & (uint8_t)all_nonsingular);
    }

    safe_pqc_zeroize(sol, dim);
    safe_snova_simd_cleanup();

    return (int)safe_pqc_ct_select_u32(
        all_nonsingular,
        (uint32_t)SAFE_SNOVA_OK,
        (uint32_t)SAFE_SNOVA_ERR_SINGULAR
    );
}

/* =========================================================================
 * Block 3: Unified Odd-Nibble 0xF0 Canonicality and -flto-Safe Frame Scrub
 * ========================================================================= */

int safe_snova_pack_gf16_ct(
    uint8_t *bytes_out,
    const uint8_t *gf_in,
    size_t num_gf
) {
    size_t pairs = num_gf >> 1;
    size_t idx;

    if ((bytes_out == NULL || gf_in == NULL) && num_gf > 0U) {
        return SAFE_SNOVA_ERR_PARAM;
    }

    for (idx = 0U; idx < pairs; idx++) {
        uint8_t lo = (uint8_t)(gf_in[2U * idx] & UINT8_C(0x0f));
        uint8_t hi = (uint8_t)((gf_in[2U * idx + 1U] & UINT8_C(0x0f)) << 4);
        bytes_out[idx] = (uint8_t)(lo | hi);
    }
    if ((num_gf & 1U) != 0U) {
        bytes_out[pairs] = (uint8_t)(gf_in[num_gf - 1U] & UINT8_C(0x0f));
    }
    return SAFE_SNOVA_OK;
}

int safe_snova_unpack_gf16_canonical(
    uint8_t *gf_out,
    const uint8_t *bytes_in,
    size_t num_gf
) {
    size_t pairs = num_gf >> 1;
    uint32_t canon_mask = UINT32_C(0xffffffff);
    size_t idx;

    if ((gf_out == NULL || bytes_in == NULL) && num_gf > 0U) {
        return SAFE_SNOVA_ERR_PARAM;
    }
    if (num_gf == 0U) {
        return SAFE_SNOVA_OK;
    }

    for (idx = 0U; idx < pairs; idx++) {
        uint8_t b = bytes_in[idx];
        gf_out[2U * idx] = (uint8_t)(b & UINT8_C(0x0f));
        gf_out[2U * idx + 1U] = (uint8_t)(b >> 4);
    }
    if ((num_gf & 1U) != 0U) {
        uint8_t tail = bytes_in[pairs];
        gf_out[num_gf - 1U] = (uint8_t)(tail & UINT8_C(0x0f));
        canon_mask = safe_pqc_check_trailing_bits(tail, 4U);
    }

    for (idx = 0U; idx < num_gf; idx++) {
        gf_out[idx] = (uint8_t)(gf_out[idx] & (uint8_t)canon_mask);
    }

    return (int)safe_pqc_ct_select_u32(
        canon_mask,
        (uint32_t)SAFE_SNOVA_OK,
        (uint32_t)SAFE_SNOVA_ERR_CANONICAL
    );
}

SAFE_PQC_NOINLINE void safe_snova_scrub_frame(
    void *secret_buf,
    size_t secret_len,
    size_t stack_wipe_bytes
) {
    if (secret_buf != NULL && secret_len > 0U) {
        safe_pqc_zeroize(secret_buf, secret_len);
    }
    safe_snova_simd_cleanup();
    if (stack_wipe_bytes > 0U) {
        safe_pqc_wipe_stack(stack_wipe_bytes);
    }
    SAFE_PQC_COMPILER_BARRIER();
}
