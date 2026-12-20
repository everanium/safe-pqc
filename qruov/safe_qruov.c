/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time zero-DIV prime-field arithmetic, stream-compaction rejection
 * sampling, 128-bit SplitRank bias-free sampling, flat-matrix branchless LU /
 * echelon linear solver, and packed-element canonicality checks for QR-UOV.
 */

#include "safe_qruov.h"
#include <stdlib.h>
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__AVX2__) && \
    !defined(__AVX512F__) && !defined(__AVX512VL__)
#include <immintrin.h>
#define SAFE_QRUOV_HAVE_AVX2 1
#endif

#if !defined(SAFE_PQC_FORCE_PURE_C99) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    defined(SAFE_PQC_ARCH_AARCH64)
#include <arm_neon.h>
#define SAFE_QRUOV_HAVE_NEON 1
#endif

static int safe_qruov_valid_q(uint8_t q) {
    return (q == 7U) || (q == 31U) || (q == 127U);
}

static unsigned safe_qruov_q_log(uint8_t q) {
    if (q == 7U) {
        return 3U;
    }
    if (q == 31U) {
        return 5U;
    }
    return 7U;
}

static void safe_qruov_simd_cleanup(void) {
#if defined(SAFE_QRUOV_HAVE_AVX2)
    _mm256_zeroupper();
#endif
}

/* =========================================================================
 * Block 1: Zero-DIV Mersenne Reduction, Constant-Time Inversion, Dot/Elim
 * ========================================================================= */

uint8_t safe_qruov_gf_reduce(uint32_t x, uint8_t q) {
    if (q == 127U) {
        return safe_qruov_gf_reduce_127(x);
    }
    if (q == 31U) {
        return safe_qruov_gf_reduce_31(x);
    }
    if (q == 7U) {
        return safe_qruov_gf_reduce_7(x);
    }
    return 0U;
}

/* Fermat a^5 mod 7 (3 modular multiplications, 0 -> 0, 0 RAM tables). */
uint8_t safe_qruov_gf_inv_7(uint8_t a) {
    uint8_t x = safe_qruov_gf_reduce_7((uint32_t)a);
    uint8_t x2 = safe_qruov_gf_reduce_7((uint32_t)x * (uint32_t)x);
    uint8_t x4 = safe_qruov_gf_reduce_7((uint32_t)x2 * (uint32_t)x2);
    return safe_qruov_gf_reduce_7((uint32_t)x4 * (uint32_t)x);
}

/* Fermat a^29 mod 31 (7 modular multiplications, 0 -> 0, 0 RAM tables). */
uint8_t safe_qruov_gf_inv_31(uint8_t a) {
    uint8_t x = safe_qruov_gf_reduce_31((uint32_t)a);
    uint8_t x2 = safe_qruov_gf_reduce_31((uint32_t)x * (uint32_t)x);
    uint8_t x3 = safe_qruov_gf_reduce_31((uint32_t)x2 * (uint32_t)x);
    uint8_t x5 = safe_qruov_gf_reduce_31((uint32_t)x3 * (uint32_t)x2);
    uint8_t x7 = safe_qruov_gf_reduce_31((uint32_t)x5 * (uint32_t)x2);
    uint8_t x14 = safe_qruov_gf_reduce_31((uint32_t)x7 * (uint32_t)x7);
    uint8_t x28 = safe_qruov_gf_reduce_31((uint32_t)x14 * (uint32_t)x14);
    return safe_qruov_gf_reduce_31((uint32_t)x28 * (uint32_t)x);
}

/* Fermat a^125 mod 127 (9 modular multiplications, 0 -> 0, 0 RAM tables). */
uint8_t safe_qruov_gf_inv_127(uint8_t a) {
    uint8_t x = safe_qruov_gf_reduce_127((uint32_t)a);
    uint8_t x2 = safe_qruov_gf_reduce_127((uint32_t)x * (uint32_t)x);
    uint8_t x3 = safe_qruov_gf_reduce_127((uint32_t)x2 * (uint32_t)x);
    uint8_t x5 = safe_qruov_gf_reduce_127((uint32_t)x3 * (uint32_t)x2);
    uint8_t x10 = safe_qruov_gf_reduce_127((uint32_t)x5 * (uint32_t)x5);
    uint8_t x15 = safe_qruov_gf_reduce_127((uint32_t)x10 * (uint32_t)x5);
    uint8_t x30 = safe_qruov_gf_reduce_127((uint32_t)x15 * (uint32_t)x15);
    uint8_t x60 = safe_qruov_gf_reduce_127((uint32_t)x30 * (uint32_t)x30);
    uint8_t x120 = safe_qruov_gf_reduce_127((uint32_t)x60 * (uint32_t)x60);
    return safe_qruov_gf_reduce_127((uint32_t)x120 * (uint32_t)x5);
}

uint8_t safe_qruov_gf_inv(uint8_t a, uint8_t q) {
    if (q == 127U) {
        return safe_qruov_gf_inv_127(a);
    }
    if (q == 31U) {
        return safe_qruov_gf_inv_31(a);
    }
    if (q == 7U) {
        return safe_qruov_gf_inv_7(a);
    }
    return 0U;
}

#if defined(SAFE_QRUOV_HAVE_AVX2)
SAFE_PQC_INLINE __m256i safe_qruov_avx2_mod_u15(__m256i x, uint8_t q) {
    if (q == 127U) {
        const __m256i m7 = _mm256_set1_epi16(127);
        const __m256i one = _mm256_set1_epi16(1);
        x = _mm256_add_epi16(_mm256_and_si256(x, m7), _mm256_srli_epi16(x, 7));
        x = _mm256_add_epi16(_mm256_and_si256(x, m7), _mm256_srli_epi16(x, 7));
        return _mm256_and_si256(
            _mm256_add_epi16(x, _mm256_srli_epi16(_mm256_add_epi16(x, one), 7)),
            m7
        );
    }
    if (q == 31U) {
        const __m256i m10 = _mm256_set1_epi16(1023);
        const __m256i m5 = _mm256_set1_epi16(31);
        const __m256i one = _mm256_set1_epi16(1);
        x = _mm256_add_epi16(_mm256_and_si256(x, m10), _mm256_srli_epi16(x, 10));
        x = _mm256_add_epi16(_mm256_and_si256(x, m5), _mm256_srli_epi16(x, 5));
        x = _mm256_add_epi16(_mm256_and_si256(x, m5), _mm256_srli_epi16(x, 5));
        return _mm256_and_si256(
            _mm256_add_epi16(x, _mm256_srli_epi16(_mm256_add_epi16(x, one), 5)),
            m5
        );
    }
    {
        const __m256i m9 = _mm256_set1_epi16(511);
        const __m256i m6 = _mm256_set1_epi16(63);
        const __m256i m3 = _mm256_set1_epi16(7);
        const __m256i one = _mm256_set1_epi16(1);
        x = _mm256_add_epi16(_mm256_and_si256(x, m9), _mm256_srli_epi16(x, 9));
        x = _mm256_add_epi16(_mm256_and_si256(x, m6), _mm256_srli_epi16(x, 6));
        x = _mm256_add_epi16(_mm256_and_si256(x, m3), _mm256_srli_epi16(x, 3));
        x = _mm256_add_epi16(_mm256_and_si256(x, m3), _mm256_srli_epi16(x, 3));
        return _mm256_and_si256(
            _mm256_add_epi16(x, _mm256_srli_epi16(_mm256_add_epi16(x, one), 3)),
            m3
        );
    }
}
#endif

#if defined(SAFE_QRUOV_HAVE_NEON)
SAFE_PQC_INLINE uint16x8_t safe_qruov_neon_mod_u15(uint16x8_t x, uint8_t q) {
    if (q == 127U) {
        const uint16x8_t m7 = vdupq_n_u16(127U);
        const uint16x8_t one = vdupq_n_u16(1U);
        x = vaddq_u16(vandq_u16(x, m7), vshrq_n_u16(x, 7));
        x = vaddq_u16(vandq_u16(x, m7), vshrq_n_u16(x, 7));
        return vandq_u16(vaddq_u16(x, vshrq_n_u16(vaddq_u16(x, one), 7)), m7);
    }
    if (q == 31U) {
        const uint16x8_t m10 = vdupq_n_u16(1023U);
        const uint16x8_t m5 = vdupq_n_u16(31U);
        const uint16x8_t one = vdupq_n_u16(1U);
        x = vaddq_u16(vandq_u16(x, m10), vshrq_n_u16(x, 10));
        x = vaddq_u16(vandq_u16(x, m5), vshrq_n_u16(x, 5));
        x = vaddq_u16(vandq_u16(x, m5), vshrq_n_u16(x, 5));
        return vandq_u16(vaddq_u16(x, vshrq_n_u16(vaddq_u16(x, one), 5)), m5);
    }
    {
        const uint16x8_t m9 = vdupq_n_u16(511U);
        const uint16x8_t m6 = vdupq_n_u16(63U);
        const uint16x8_t m3 = vdupq_n_u16(7U);
        const uint16x8_t one = vdupq_n_u16(1U);
        x = vaddq_u16(vandq_u16(x, m9), vshrq_n_u16(x, 9));
        x = vaddq_u16(vandq_u16(x, m6), vshrq_n_u16(x, 6));
        x = vaddq_u16(vandq_u16(x, m3), vshrq_n_u16(x, 3));
        x = vaddq_u16(vandq_u16(x, m3), vshrq_n_u16(x, 3));
        return vandq_u16(vaddq_u16(x, vshrq_n_u16(vaddq_u16(x, one), 3)), m3);
    }
}
#endif

void safe_qruov_gf_inv_batch(
    uint8_t *dst,
    const uint8_t *src,
    size_t len,
    uint8_t q
) {
    size_t i = 0U;
    if (dst == NULL || (src == NULL && len > 0U) || !safe_qruov_valid_q(q)) {
        return;
    }

#if defined(SAFE_QRUOV_HAVE_AVX2)
    if (q == 7U) {
        const __m256i tbl = _mm256_setr_epi8(
            0, 1, 4, 5, 2, 3, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 4, 5, 2, 3, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0
        );
        for (; i + 16U <= len; i += 16U) {
            __m128i in8 = _mm_loadu_si128((const __m128i *)(const void *)&src[i]);
            __m256i w16 = _mm256_cvtepu8_epi16(in8);
            __m256i r16 = safe_qruov_avx2_mod_u15(w16, 7U);
            __m128i idx = _mm_packus_epi16(
                _mm256_castsi256_si128(r16),
                _mm256_extracti128_si256(r16, 1)
            );
            __m128i out8 = _mm_shuffle_epi8(_mm256_castsi256_si128(tbl), idx);
            _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
        }
    } else if (q == 31U) {
        const __m128i tbl_lo = _mm_setr_epi8(
            0, 1, 16, 21, 8, 25, 26, 9, 4, 7, 28, 17, 13, 12, 20, 29
        );
        const __m128i tbl_hi = _mm_setr_epi8(
            2, 11, 19, 18, 14, 3, 24, 27, 22, 5, 6, 23, 10, 15, 30, 0
        );
        const __m128i mask_0f = _mm_set1_epi8(0x0f);
        const __m128i mask_10 = _mm_set1_epi8(0x10);
        for (; i + 16U <= len; i += 16U) {
            __m128i in8 = _mm_loadu_si128((const __m128i *)(const void *)&src[i]);
            __m256i w16 = _mm256_cvtepu8_epi16(in8);
            __m256i r16 = safe_qruov_avx2_mod_u15(w16, 31U);
            __m128i r8 = _mm_packus_epi16(
                _mm256_castsi256_si128(r16),
                _mm256_extracti128_si256(r16, 1)
            );
            __m128i is_hi = _mm_cmpeq_epi8(_mm_and_si128(r8, mask_10), mask_10);
            __m128i low4 = _mm_and_si128(r8, mask_0f);
            __m128i idx_lo = _mm_or_si128(low4, is_hi);
            __m128i hi_dis = _mm_andnot_si128(is_hi, _mm_set1_epi8((char)0x80));
            __m128i out8 = _mm_or_si128(
                _mm_shuffle_epi8(tbl_lo, idx_lo),
                _mm_shuffle_epi8(tbl_hi, _mm_or_si128(low4, hi_dis))
            );
            _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
        }
    } else if (q == 127U) {
        const __m256i t0 = _mm256_setr_epi8(
            0, 1, 64, 85, 32, 51, 106, 109, 16, 113, 89, 104, 53, 88, 118, 17,
            0, 1, 64, 85, 32, 51, 106, 109, 16, 113, 89, 104, 53, 88, 118, 17
        );
        const __m256i t1 = _mm256_setr_epi8(
            8, 15, 120, 107, 108, 121, 52, 116, 90, 61, 44, 80, 59, 92, 72, 41,
            8, 15, 120, 107, 108, 121, 52, 116, 90, 61, 44, 80, 59, 92, 72, 41
        );
        const __m256i t2 = _mm256_setr_epi8(
            4, 77, 71, 98, 60, 103, 117, 114, 54, 31, 124, 65, 26, 48, 58, 100,
            4, 77, 71, 98, 60, 103, 117, 114, 54, 31, 124, 65, 26, 48, 58, 100
        );
        const __m256i t3 = _mm256_setr_epi8(
            45, 70, 94, 5, 22, 12, 40, 97, 93, 78, 46, 28, 36, 25, 84, 125,
            45, 70, 94, 5, 22, 12, 40, 97, 93, 78, 46, 28, 36, 25, 84, 125
        );
        const __m256i t4 = _mm256_setr_epi8(
            2, 43, 102, 91, 99, 81, 49, 34, 30, 87, 115, 105, 122, 33, 57, 82,
            2, 43, 102, 91, 99, 81, 49, 34, 30, 87, 115, 105, 122, 33, 57, 82
        );
        const __m256i t5 = _mm256_setr_epi8(
            27, 69, 79, 101, 62, 3, 96, 73, 13, 10, 24, 67, 29, 56, 50, 123,
            27, 69, 79, 101, 62, 3, 96, 73, 13, 10, 24, 67, 29, 56, 50, 123
        );
        const __m256i t6 = _mm256_setr_epi8(
            86, 55, 35, 68, 47, 83, 66, 37, 11, 75, 6, 19, 20, 7, 112, 119,
            86, 55, 35, 68, 47, 83, 66, 37, 11, 75, 6, 19, 20, 7, 112, 119
        );
        const __m256i t7 = _mm256_setr_epi8(
            110, 9, 39, 74, 23, 38, 14, 111, 18, 21, 76, 95, 42, 63, 126, 0,
            110, 9, 39, 74, 23, 38, 14, 111, 18, 21, 76, 95, 42, 63, 126, 0
        );
        const __m256i m_low = _mm256_set1_epi8(0x0f);
        const __m256i m_hi = _mm256_set1_epi8(0x70);
        const __m256i m_80 = _mm256_set1_epi8((char)0x80);
        for (; i + 16U <= len; i += 16U) {
            __m128i in8 = _mm_loadu_si128((const __m128i *)(const void *)&src[i]);
            __m256i r16 = safe_qruov_avx2_mod_u15(_mm256_cvtepu8_epi16(in8), 127U);
            __m128i r8_128 = _mm_packus_epi16(
                _mm256_castsi256_si128(r16),
                _mm256_extracti128_si256(r16, 1)
            );
            __m256i r8 = _mm256_broadcastsi128_si256(r8_128);
            __m256i lo = _mm256_and_si256(r8, m_low);
            __m256i hi = _mm256_and_si256(r8, m_hi);
            __m256i res = _mm256_setzero_si256();
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t0, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x00)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t1, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x10)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t2, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x20)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t3, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x30)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t4, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x40)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t5, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x50)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t6, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x60)), m_80))));
            res = _mm256_or_si256(res, _mm256_shuffle_epi8(t7, _mm256_or_si256(lo, _mm256_andnot_si256(_mm256_cmpeq_epi8(hi, _mm256_set1_epi8(0x70)), m_80))));
            _mm_storeu_si128((__m128i *)(void *)&dst[i], _mm256_castsi256_si128(res));
        }
    }
    safe_qruov_simd_cleanup();
#elif defined(SAFE_QRUOV_HAVE_NEON)
    if (q == 7U) {
        static const uint8_t inv7_bytes[16] = {
            0, 1, 4, 5, 2, 3, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0
        };
        uint8x16_t tbl = vld1q_u8(inv7_bytes);
        for (; i + 16U <= len; i += 16U) {
            uint8x16_t in8 = vld1q_u8(&src[i]);
            uint16x8_t lo16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_low_u8(in8)), 7U);
            uint16x8_t hi16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_high_u8(in8)), 7U);
            uint8x16_t idx = vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16));
            vst1q_u8(&dst[i], vqtbl1q_u8(tbl, idx));
        }
    } else if (q == 31U) {
        static const uint8_t inv31_bytes[32] = {
            0, 1, 16, 21, 8, 25, 26, 9, 4, 7, 28, 17, 13, 12, 20, 29,
            2, 11, 19, 18, 14, 3, 24, 27, 22, 5, 6, 23, 10, 15, 30, 0
        };
        uint8x16x2_t tbl;
        tbl.val[0] = vld1q_u8(&inv31_bytes[0]);
        tbl.val[1] = vld1q_u8(&inv31_bytes[16]);
        for (; i + 16U <= len; i += 16U) {
            uint8x16_t in8 = vld1q_u8(&src[i]);
            uint16x8_t lo16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_low_u8(in8)), 31U);
            uint16x8_t hi16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_high_u8(in8)), 31U);
            uint8x16_t idx = vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16));
            vst1q_u8(&dst[i], vqtbl2q_u8(tbl, idx));
        }
    } else if (q == 127U) {
        static const uint8_t inv127_bytes[128] = {
            0, 1, 64, 85, 32, 51, 106, 109, 16, 113, 89, 104, 53, 88, 118, 17,
            8, 15, 120, 107, 108, 121, 52, 116, 90, 61, 44, 80, 59, 92, 72, 41,
            4, 77, 71, 98, 60, 103, 117, 114, 54, 31, 124, 65, 26, 48, 58, 100,
            45, 70, 94, 5, 22, 12, 40, 97, 93, 78, 46, 28, 36, 25, 84, 125,
            2, 43, 102, 91, 99, 81, 49, 34, 30, 87, 115, 105, 122, 33, 57, 82,
            27, 69, 79, 101, 62, 3, 96, 73, 13, 10, 24, 67, 29, 56, 50, 123,
            86, 55, 35, 68, 47, 83, 66, 37, 11, 75, 6, 19, 20, 7, 112, 119,
            110, 9, 39, 74, 23, 38, 14, 111, 18, 21, 76, 95, 42, 63, 126, 0
        };
        uint8x16x4_t tbl_lo;
        uint8x16x4_t tbl_hi;
        tbl_lo.val[0] = vld1q_u8(&inv127_bytes[0]);
        tbl_lo.val[1] = vld1q_u8(&inv127_bytes[16]);
        tbl_lo.val[2] = vld1q_u8(&inv127_bytes[32]);
        tbl_lo.val[3] = vld1q_u8(&inv127_bytes[48]);
        tbl_hi.val[0] = vld1q_u8(&inv127_bytes[64]);
        tbl_hi.val[1] = vld1q_u8(&inv127_bytes[80]);
        tbl_hi.val[2] = vld1q_u8(&inv127_bytes[96]);
        tbl_hi.val[3] = vld1q_u8(&inv127_bytes[112]);
        for (; i + 16U <= len; i += 16U) {
            uint8x16_t in8 = vld1q_u8(&src[i]);
            uint16x8_t lo16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_low_u8(in8)), 127U);
            uint16x8_t hi16 = safe_qruov_neon_mod_u15(vmovl_u8(vget_high_u8(in8)), 127U);
            uint8x16_t idx = vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16));
            uint8x16_t r_lo = vqtbl4q_u8(tbl_lo, idx);
            uint8x16_t r_hi = vqtbl4q_u8(tbl_hi, vsubq_u8(idx, vdupq_n_u8(64U)));
            vst1q_u8(&dst[i], vorrq_u8(r_lo, r_hi));
        }
    }
#endif

    for (; i < len; i++) {
        dst[i] = safe_qruov_gf_inv(src[i], q);
    }
}

SAFE_PQC_INLINE uint8_t safe_qruov_dotprod_noup(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint8_t q
) {
    uint32_t acc = 0U;
    size_t offset = 0U;

    while (offset < len) {
        size_t chunk = len - offset;
        size_t i = 0U;
        uint32_t sum = 0U;
        if (chunk > 4096U) {
            chunk = 4096U;
        }

#if defined(SAFE_QRUOV_HAVE_AVX2)
        {
            __m256i vacc = _mm256_setzero_si256();
            for (; i + 16U <= chunk; i += 16U) {
                __m128i va8 = _mm_loadu_si128((const __m128i *)(const void *)&a[offset + i]);
                __m128i vb8 = _mm_loadu_si128((const __m128i *)(const void *)&b[offset + i]);
                __m256i va16 = _mm256_cvtepu8_epi16(va8);
                __m256i vb16 = _mm256_cvtepu8_epi16(vb8);
                vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(va16, vb16));
            }
            {
                __m128i s128 = _mm_add_epi32(
                    _mm256_castsi256_si128(vacc),
                    _mm256_extracti128_si256(vacc, 1)
                );
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
                sum += (uint32_t)_mm_cvtsi128_si32(s128);
            }
        }
#elif defined(SAFE_QRUOV_HAVE_NEON)
        {
            uint32x4_t vacc = vdupq_n_u32(0U);
            for (; i + 16U <= chunk; i += 16U) {
                uint8x16_t va = vld1q_u8(&a[offset + i]);
                uint8x16_t vb = vld1q_u8(&b[offset + i]);
                uint16x8_t p_lo = vmull_u8(vget_low_u8(va), vget_low_u8(vb));
                uint16x8_t p_hi = vmull_u8(vget_high_u8(va), vget_high_u8(vb));
                vacc = vpadalq_u16(vacc, p_lo);
                vacc = vpadalq_u16(vacc, p_hi);
            }
            sum += vaddvq_u32(vacc);
        }
#endif

        for (; i < chunk; i++) {
            sum += (uint32_t)a[offset + i] * (uint32_t)b[offset + i];
        }
        acc = (uint32_t)safe_qruov_gf_reduce(acc + sum, q);
        offset += chunk;
    }
    return (uint8_t)acc;
}

uint8_t safe_qruov_dotprod_ct(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint8_t q
) {
    uint8_t res;
    if ((a == NULL || b == NULL) && len > 0U) {
        return 0U;
    }
    if (!safe_qruov_valid_q(q)) {
        return 0U;
    }
    res = safe_qruov_dotprod_noup(a, b, len, q);
    safe_qruov_simd_cleanup();
    return res;
}

SAFE_PQC_INLINE void safe_qruov_row_elim_noup(
    uint8_t *dst,
    const uint8_t *pivot,
    uint8_t m_mul,
    size_t len,
    uint8_t q
) {
    size_t i = 0U;

#if defined(SAFE_QRUOV_HAVE_AVX2)
    {
        const __m256i vmul = _mm256_set1_epi16((short)(uint16_t)m_mul);
        for (; i + 16U <= len; i += 16U) {
            __m128i d8 = _mm_loadu_si128((const __m128i *)(const void *)&dst[i]);
            __m128i p8 = _mm_loadu_si128((const __m128i *)(const void *)&pivot[i]);
            __m256i d16 = _mm256_cvtepu8_epi16(d8);
            __m256i p16 = _mm256_cvtepu8_epi16(p8);
            __m256i acc = _mm256_add_epi16(d16, _mm256_mullo_epi16(vmul, p16));
            __m256i red = safe_qruov_avx2_mod_u15(acc, q);
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(red),
                _mm256_extracti128_si256(red, 1)
            );
            _mm_storeu_si128((__m128i *)(void *)&dst[i], out8);
        }
        if (i + 8U <= len) {
            __m128i d8 = _mm_loadl_epi64((const __m128i *)(const void *)&dst[i]);
            __m128i p8 = _mm_loadl_epi64((const __m128i *)(const void *)&pivot[i]);
            __m256i d16 = _mm256_cvtepu8_epi16(d8);
            __m256i p16 = _mm256_cvtepu8_epi16(p8);
            __m256i acc = _mm256_add_epi16(d16, _mm256_mullo_epi16(vmul, p16));
            __m256i red = safe_qruov_avx2_mod_u15(acc, q);
            __m128i out8 = _mm_packus_epi16(
                _mm256_castsi256_si128(red),
                _mm_setzero_si128()
            );
            _mm_storel_epi64((__m128i *)(void *)&dst[i], out8);
            i += 8U;
        }
    }
#elif defined(SAFE_QRUOV_HAVE_NEON)
    {
        const uint8x8_t vmul8 = vdup_n_u8(m_mul);
        for (; i + 8U <= len; i += 8U) {
            uint8x8_t d8 = vld1_u8(&dst[i]);
            uint8x8_t p8 = vld1_u8(&pivot[i]);
            uint16x8_t acc = vmlal_u8(vmovl_u8(d8), p8, vmul8);
            uint16x8_t red = safe_qruov_neon_mod_u15(acc, q);
            vst1_u8(&dst[i], vmovn_u16(red));
        }
    }
#endif

    for (; i < len; i++) {
        uint32_t acc = (uint32_t)dst[i] + (uint32_t)m_mul * (uint32_t)pivot[i];
        dst[i] = safe_qruov_gf_reduce(acc, q);
    }
}

void safe_qruov_row_elim_ct(
    uint8_t *dst,
    const uint8_t *pivot,
    uint8_t m_mul,
    size_t len,
    uint8_t q
) {
    if ((dst == NULL || pivot == NULL) && len > 0U) {
        return;
    }
    if (!safe_qruov_valid_q(q)) {
        return;
    }
    safe_qruov_row_elim_noup(dst, pivot, m_mul, len, q);
    safe_qruov_simd_cleanup();
}

/* =========================================================================
 * Block 2: Constant-Time O(N log N) Compaction-Expansion & SplitRank Samplers
 *
 * Packed 32-bit lane format:
 *   bits 0..7  : 8-bit field element val in [0, q)
 *   bit  8     : active flag (1 if slot holds a live element, 0 if empty)
 *   bits 9..31 : 23-bit monotonic shift distance d (or e)
 * ========================================================================= */

static void safe_qruov_compact_left_u32(uint32_t *w, size_t n) {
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

#if defined(SAFE_QRUOV_HAVE_AVX2)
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
#elif defined(SAFE_QRUOV_HAVE_NEON)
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

static void safe_qruov_expand_right_u32(uint32_t *w, size_t n) {
    size_t max_step = 1U;
    if (n <= 1U) {
        return;
    }
    while ((max_step << 1) < n) {
        max_step <<= 1;
    }

    for (;;) {
        const uint32_t act_bit = UINT32_C(0x100);
        const uint32_t step_bit = (uint32_t)max_step << 9;
        const uint32_t both_bits = act_bit | step_bit;
        size_t j = n;

#if defined(SAFE_QRUOV_HAVE_AVX2)
        {
            const __m256i v_act = _mm256_set1_epi32((int)act_bit);
            const __m256i v_both = _mm256_set1_epi32((int)both_bits);
            while (j >= max_step + 8U) {
                j -= 8U;
                {
                    __m256i wj = _mm256_loadu_si256((const __m256i *)(const void *)&w[j]);
                    __m256i wk = _mm256_loadu_si256((const __m256i *)(const void *)&w[j - max_step]);
                    __m256i stay = _mm256_cmpeq_epi32(_mm256_and_si256(wj, v_both), v_act);
                    __m256i move = _mm256_cmpeq_epi32(_mm256_and_si256(wk, v_both), v_both);
                    __m256i res = _mm256_or_si256(
                        _mm256_and_si256(wj, stay),
                        _mm256_and_si256(wk, move)
                    );
                    _mm256_storeu_si256((__m256i *)(void *)&w[j], res);
                }
            }
        }
#elif defined(SAFE_QRUOV_HAVE_NEON)
        {
            const uint32x4_t v_act = vdupq_n_u32(act_bit);
            const uint32x4_t v_both = vdupq_n_u32(both_bits);
            while (j >= max_step + 4U) {
                j -= 4U;
                {
                    uint32x4_t wj = vld1q_u32(&w[j]);
                    uint32x4_t wk = vld1q_u32(&w[j - max_step]);
                    uint32x4_t stay = vceqq_u32(vandq_u32(wj, v_both), v_act);
                    uint32x4_t move = vceqq_u32(vandq_u32(wk, v_both), v_both);
                    uint32x4_t res = vorrq_u32(vandq_u32(wj, stay), vandq_u32(wk, move));
                    vst1q_u32(&w[j], res);
                }
            }
        }
#endif

        while (j > max_step) {
            j--;
            {
                uint32_t wj = w[j];
                uint32_t wk = w[j - max_step];
                uint32_t stay = safe_pqc_ct_eq_u32(wj & both_bits, act_bit);
                uint32_t move = safe_pqc_ct_eq_u32(wk & both_bits, both_bits);
                w[j] = (wj & stay) | (wk & move);
            }
        }
        while (j > 0U) {
            j--;
            {
                uint32_t wj = w[j];
                uint32_t stay = safe_pqc_ct_eq_u32(wj & both_bits, act_bit);
                w[j] = wj & stay;
            }
        }

        if (max_step == 1U) {
            break;
        }
        max_step >>= 1;
    }
}

static void safe_qruov_sample_with_ws(
    uint8_t *dst,
    size_t tau,
    size_t length,
    uint8_t q,
    uint32_t *aux_ws,
    uint32_t *head_ws
) {
    size_t tail_len = tau - length;
    uint32_t holes = 0U;
    uint32_t non_rej = 0U;
    size_t i;

    /* Pass 1: Compact valid (< q) elements from auxiliary tail dst[length..tau-1]. */
    for (i = 0U; i < tail_len; i++) {
        uint32_t v = (uint32_t)(dst[length + i] & q);
        uint32_t is_rej = safe_pqc_ct_eq_u32(v, (uint32_t)q);
        uint32_t valid_mask = ~is_rej;
        dst[length + i] = (uint8_t)v;
        aux_ws[i] = (v | UINT32_C(0x100) | (holes << 9)) & valid_mask;
        holes += is_rej & UINT32_C(1);
    }
    safe_qruov_compact_left_u32(aux_ws, tail_len);

    /* Pass 2: Record right-shift distances e_r = i_r - r for rejected head slots. */
    for (i = 0U; i < length; i++) {
        uint32_t v = (uint32_t)(dst[i] & q);
        uint32_t is_rej = safe_pqc_ct_eq_u32(v, (uint32_t)q);
        dst[i] = (uint8_t)v;
        head_ws[i] = (UINT32_C(0x100) | (non_rej << 9)) & is_rej;
        non_rej += (~is_rej) & UINT32_C(1);
    }
    safe_qruov_compact_left_u32(head_ws, length);

    /* Pass 3: Pair each compacted head rejection r with aux_ws[r] (or 0) and expand. */
    for (i = 0U; i < length; i++) {
        uint32_t hw = head_ws[i];
        uint32_t act_mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((hw >> 8) & UINT32_C(1)));
        uint32_t aux_val = (i < tail_len) ? (aux_ws[i] & UINT32_C(0xff)) : UINT32_C(0);
        head_ws[i] = ((hw & ~UINT32_C(0xff)) | aux_val) & act_mask;
    }
    safe_qruov_expand_right_u32(head_ws, length);

    /* Final constant-time blend into dst[0..length-1]. */
    for (i = 0U; i < length; i++) {
        uint32_t v = (uint32_t)dst[i];
        uint32_t is_rej = safe_pqc_ct_eq_u32(v, (uint32_t)q);
        uint32_t repl = head_ws[i] & UINT32_C(0xff);
        dst[i] = (uint8_t)safe_pqc_ct_select_u32(is_rej, repl, v);
    }

    safe_qruov_simd_cleanup();
}

SAFE_PQC_NOINLINE static int safe_qruov_sample_fq_large_ct(
    uint8_t *dst,
    size_t tau,
    size_t length,
    uint8_t q
) {
    static const size_t max_n = SAFE_QRUOV_SAMPLE_MAX;
    size_t tail_len = tau - length;
    size_t ws_bytes;
    uint32_t *ws;
    uint32_t *head_ws;
    uint32_t *aux_ws;

    if (length > max_n || tail_len > max_n || tau > max_n) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    ws_bytes = (tau + 1U) * sizeof(uint32_t);
    ws = (uint32_t *)malloc(ws_bytes);
    if (ws == NULL) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    head_ws = ws;
    aux_ws = ws + length;
    safe_qruov_sample_with_ws(dst, tau, length, q, aux_ws, head_ws);
    safe_pqc_zeroize(ws, ws_bytes);
    free(ws);
    return SAFE_QRUOV_OK;
}

int safe_qruov_sample_fq_ct(
    uint8_t *dst,
    size_t tau,
    size_t length,
    uint8_t q
) {
    uint32_t head_ws[SAFE_QRUOV_SAMPLE_FAST];
    uint32_t aux_ws[SAFE_QRUOV_SAMPLE_FAST];
    size_t tail_len;

    if (!safe_qruov_valid_q(q) || length > tau || tau > SAFE_QRUOV_SAMPLE_MAX) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    if (dst == NULL && tau > 0U) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    if (tau == 0U) {
        return SAFE_QRUOV_OK;
    }

    tail_len = tau - length;
    if (length > SAFE_QRUOV_SAMPLE_FAST || tail_len > SAFE_QRUOV_SAMPLE_FAST) {
        return safe_qruov_sample_fq_large_ct(dst, tau, length, q);
    }

    safe_qruov_sample_with_ws(dst, tau, length, q, aux_ws, head_ws);
    safe_pqc_zeroize(aux_ws, tail_len * sizeof(uint32_t));
    safe_pqc_zeroize(head_ws, length * sizeof(uint32_t));
    return SAFE_QRUOV_OK;
}

static uint64_t safe_qruov_load_le64(const uint8_t s[8]) {
    return ((uint64_t)s[0]) |
           ((uint64_t)s[1] << 8) |
           ((uint64_t)s[2] << 16) |
           ((uint64_t)s[3] << 24) |
           ((uint64_t)s[4] << 32) |
           ((uint64_t)s[5] << 40) |
           ((uint64_t)s[6] << 48) |
           ((uint64_t)s[7] << 56);
}

int safe_qruov_sample_fq_splitrank_ct(
    uint8_t *dst,
    size_t length,
    const uint8_t *uniform_bytes16x,
    uint8_t q
) {
    uint64_t tmp_words[6];
    size_t i;

    if (!safe_qruov_valid_q(q)) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    if ((dst == NULL || uniform_bytes16x == NULL) && length > 0U) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    for (i = 0U; i < length; i++) {
        const uint8_t *blk = &uniform_bytes16x[i * 16U];
        uint64_t u_lo = safe_qruov_load_le64(&blk[0]);
        uint64_t u_hi = safe_qruov_load_le64(&blk[8]);
        uint64_t p0_hi;
        uint64_t p0_lo;
        uint64_t p1_hi;
        uint64_t p1_lo;
        uint64_t carry;

        safe_pqc_mul64_u128(u_lo, (uint64_t)q, &p0_hi, &p0_lo);
        safe_pqc_mul64_u128(u_hi, (uint64_t)q, &p1_hi, &p1_lo);
        (void)p0_lo;
        (void)safe_pqc_add64_carry(p1_lo, p0_hi, UINT64_C(0), &carry);

        tmp_words[0] = u_lo;
        tmp_words[1] = u_hi;
        tmp_words[2] = p0_hi;
        tmp_words[3] = p1_lo;
        tmp_words[4] = p1_hi;
        tmp_words[5] = carry;

        dst[i] = (uint8_t)(p1_hi + carry);
    }

    safe_pqc_zeroize(tmp_words, sizeof(tmp_words));
    return SAFE_QRUOV_OK;
}

/* =========================================================================
 * Block 3: Flat-Matrix Branchless LU / Echelon Linear Solver & Canonicality
 * ========================================================================= */

void safe_qruov_echelon_zeroize(safe_qruov_echelon_t *echelon) {
    if (echelon == NULL) {
        return;
    }
    safe_pqc_zeroize(echelon, sizeof(*echelon));
}

int safe_qruov_linsys_lu_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *mat,
    size_t m,
    uint8_t q,
    size_t max_deficiency
) {
    uint8_t L_raw[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    uint8_t row_i_M[SAFE_QRUOV_MAX_M];
    uint8_t row_j_M[SAFE_QRUOV_MAX_M];
    uint8_t row_i_L[SAFE_QRUOV_MAX_M];
    uint8_t row_j_L[SAFE_QRUOV_MAX_M];
    uint8_t col_is_piv[SAFE_QRUOV_MAX_M];
    uint32_t d_col[SAFE_QRUOV_MAX_M];
    uint32_t rank_cur = 0U;
    size_t r;
    size_t c;

    if (echelon == NULL || mat == NULL || !safe_qruov_valid_q(q) ||
        m == 0U || m > SAFE_QRUOV_MAX_M) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    memset(L_raw, 0, m * m);
    memset(col_is_piv, 0, m);

    echelon->m = (uint32_t)m;
    echelon->q = q;
    echelon->rank = 0U;
    echelon->max_deficiency = (max_deficiency > m) ? (uint32_t)m : (uint32_t)max_deficiency;
    echelon->has_consistency_cache = 0U;

    for (r = 0U; r < m; r++) {
        echelon->orig_row_id[r] = (uint8_t)r;
        echelon->index[r] = UINT8_C(0xff);
        for (c = 0U; c < m; c++) {
            echelon->mat[r * m + c] = safe_qruov_gf_reduce((uint32_t)mat[r * m + c], q);
        }
    }

    for (c = 0U; c < m; c++) {
        uint32_t found = 0U;
        uint32_t j_idx = 0U;
        uint8_t orig_i = 0U;
        uint8_t orig_j = 0U;
        uint8_t pivot;
        uint8_t inv;
        size_t k;

        memset(row_i_M, 0, m);
        memset(row_j_M, 0, m);
        memset(row_i_L, 0, m);
        memset(row_j_L, 0, m);

        /* Full-sweep barriered pivot search: latches first nonzero row r >= rank_cur. */
        for (r = 0U; r < m; r++) {
            uint8_t *mr = &echelon->mat[r * m];
            uint8_t *lr = &L_raw[r * m];
            uint32_t is_i = safe_pqc_ct_eq_u32((uint32_t)r, rank_cur);
            uint32_t eligible = safe_pqc_ct_le_u32(rank_cur, (uint32_t)r);
            uint32_t nz = (~safe_pqc_ct_is_zero_u32((uint32_t)mr[c])) & eligible;
            uint32_t first_nz = nz & (~found);
            uint8_t mi = (uint8_t)is_i;
            uint8_t mj = (uint8_t)first_nz;

            orig_i |= (uint8_t)(echelon->orig_row_id[r] & mi);
            orig_j |= (uint8_t)(echelon->orig_row_id[r] & mj);
            j_idx = safe_pqc_ct_select_u32(first_nz, (uint32_t)r, j_idx);

            for (k = 0U; k < c; k++) {
                row_i_L[k] |= (uint8_t)(lr[k] & mi);
                row_j_L[k] |= (uint8_t)(lr[k] & mj);
            }
            for (k = c; k < m; k++) {
                row_i_M[k] |= (uint8_t)(mr[k] & mi);
                row_j_M[k] |= (uint8_t)(mr[k] & mj);
            }

            found |= nz;
        }

        /* Normalize pivot row candidate row_j_M. */
        pivot = (uint8_t)(row_j_M[c] & (uint8_t)found);
        inv = safe_qruov_gf_inv(pivot, q);
        row_j_L[c] = pivot;
        for (k = c + 1U; k < m; k++) {
            uint8_t scaled = safe_qruov_gf_mul(inv, row_j_M[k], q);
            row_j_M[k] = (uint8_t)safe_pqc_ct_select_u32(found, (uint32_t)scaled, (uint32_t)row_j_M[k]);
        }

        col_is_piv[c] = (uint8_t)found;
        for (k = 0U; k < m; k++) {
            uint32_t wr = found & safe_pqc_ct_eq_u32((uint32_t)k, rank_cur);
            echelon->index[k] = (uint8_t)safe_pqc_ct_select_u32(
                wr,
                (uint32_t)c,
                (uint32_t)echelon->index[k]
            );
        }

        /* Constant-time masked 2-row swap + unconditional forward elimination. */
        for (r = 0U; r < m; r++) {
            uint8_t *mr = &echelon->mat[r * m];
            uint8_t *lr = &L_raw[r * m];
            uint32_t is_i = safe_pqc_ct_eq_u32((uint32_t)r, rank_cur) & found;
            uint32_t is_j_other = safe_pqc_ct_eq_u32((uint32_t)r, j_idx) & (~is_i) & found;
            uint32_t elim = found & safe_pqc_ct_lt_u32(rank_cur, (uint32_t)r);

            uint8_t mi = (uint8_t)is_i;
            uint8_t mj = (uint8_t)is_j_other;
            uint8_t keep = (uint8_t)~(uint32_t)(mi | mj);

            echelon->orig_row_id[r] = (uint8_t)(
                (echelon->orig_row_id[r] & keep) | (orig_j & mi) | (orig_i & mj)
            );

            for (k = 0U; k < c; k++) {
                lr[k] = (uint8_t)((lr[k] & keep) | (row_j_L[k] & mi) | (row_i_L[k] & mj));
            }
            for (k = c; k < m; k++) {
                mr[k] = (uint8_t)((mr[k] & keep) | (row_j_M[k] & mi) | (row_i_M[k] & mj));
            }

            lr[c] = (uint8_t)safe_pqc_ct_select_u32(is_i, (uint32_t)pivot, (uint32_t)lr[c]);

            {
                uint8_t mul = mr[c];
                uint8_t eff_mul = (uint8_t)(mul & (uint8_t)elim);
                uint8_t m_mul = (uint8_t)(eff_mul ^ q);
                lr[c] = (uint8_t)safe_pqc_ct_select_u32(elim, (uint32_t)mul, (uint32_t)lr[c]);
                if (c + 1U < m) {
                    safe_qruov_row_elim_noup(&mr[c + 1U], &row_j_M[c + 1U], m_mul, m - (c + 1U), q);
                }
            }
        }

        rank_cur += found & UINT32_C(1);
    }

    echelon->rank = rank_cur;

    /* Compress active pivot columns of L_raw left into columns 0..rank-1. */
    {
        uint32_t holes = 0U;
        size_t step;
        for (c = 0U; c < m; c++) {
            uint32_t act = safe_pqc_ct_eq_u32((uint32_t)col_is_piv[c], UINT32_C(0xff));
            d_col[c] = holes & act;
            holes += (~act) & UINT32_C(1);
        }
        for (step = 1U; step < m; step <<= 1) {
            uint32_t step_u32 = (uint32_t)step;
            for (c = 0U; c < m; c++) {
                uint32_t act_c = safe_pqc_ct_eq_u32((uint32_t)col_is_piv[c], UINT32_C(0xff));
                uint32_t stay = act_c & safe_pqc_ct_is_zero_u32(d_col[c] & step_u32);
                uint32_t move = 0U;
                uint32_t d_move = 0U;
                if (c + step < m) {
                    uint32_t act_k = safe_pqc_ct_eq_u32((uint32_t)col_is_piv[c + step], UINT32_C(0xff));
                    move = act_k & (~safe_pqc_ct_is_zero_u32(d_col[c + step] & step_u32));
                    d_move = d_col[c + step];
                }
                for (r = 0U; r < m; r++) {
                    uint8_t vc = L_raw[r * m + c];
                    uint8_t vk = (c + step < m) ? L_raw[r * m + c + step] : 0U;
                    L_raw[r * m + c] = (uint8_t)((vc & (uint8_t)stay) | (vk & (uint8_t)move));
                }
                d_col[c] = (d_col[c] & stay) | (d_move & move);
                col_is_piv[c] = (uint8_t)(stay | move);
            }
        }

        /* Store L into lower-triangular slots (c < rank && c <= r), leaving U intact. */
        for (r = 0U; r < m; r++) {
            for (c = 0U; c <= r; c++) {
                uint32_t write_l = safe_pqc_ct_lt_u32((uint32_t)c, rank_cur);
                echelon->mat[r * m + c] = (uint8_t)safe_pqc_ct_select_u32(
                    write_l,
                    (uint32_t)L_raw[r * m + c],
                    (uint32_t)echelon->mat[r * m + c]
                );
            }
        }
    }

    safe_pqc_zeroize(L_raw, m * m);
    safe_pqc_zeroize(row_i_M, sizeof(row_i_M));
    safe_pqc_zeroize(row_j_M, sizeof(row_j_M));
    safe_pqc_zeroize(row_i_L, sizeof(row_i_L));
    safe_pqc_zeroize(row_j_L, sizeof(row_j_L));
    safe_pqc_zeroize(col_is_piv, sizeof(col_is_piv));
    safe_pqc_zeroize(d_col, sizeof(d_col));
    safe_qruov_simd_cleanup();
    return SAFE_QRUOV_OK;
}

static void safe_qruov_build_consistency_cache_ct(safe_qruov_echelon_t *echelon) {
    uint8_t diag[SAFE_QRUOV_MAX_M];
    uint8_t pivot_inv[SAFE_QRUOV_MAX_M];
    uint8_t s_L[SAFE_QRUOV_MAX_M];
    uint8_t qv[SAFE_QRUOV_MAX_M];
    uint8_t qv_full[SAFE_QRUOV_MAX_M];
    uint32_t m = echelon->m;
    uint32_t rank = echelon->rank;
    uint32_t limit = echelon->max_deficiency;
    uint8_t q = echelon->q;
    uint32_t h;
    uint32_t k;
    uint32_t r;

    memset(diag, 0, sizeof(diag));
    memset(pivot_inv, 0, sizeof(pivot_inv));
    if (limit > m) {
        limit = m;
    }
    memset(echelon->consistency_cache, 0, (size_t)limit * (size_t)m);

    for (k = 0U; k < m; k++) {
        uint32_t is_piv = safe_pqc_ct_lt_u32(k, rank);
        diag[k] = (uint8_t)safe_pqc_ct_select_u32(is_piv, (uint32_t)echelon->mat[k * m + k], 1U);
    }
    safe_qruov_gf_inv_batch(pivot_inv, diag, (size_t)m, q);

    for (h = 0U; h < limit; h++) {
        uint32_t s_target = rank + h;
        uint32_t row_active = safe_pqc_ct_lt_u32(s_target, m);
        uint8_t *cache_row = &echelon->consistency_cache[(size_t)h * (size_t)m];

        memset(s_L, 0, (size_t)m);
        memset(qv, 0, (size_t)m);

        for (r = 0U; r < m; r++) {
            uint32_t match_s = row_active & safe_pqc_ct_eq_u32(r, s_target);
            uint8_t ms = (uint8_t)match_s;
            const uint8_t *mr = &echelon->mat[(size_t)r * (size_t)m];
            for (k = 0U; k < m; k++) {
                s_L[k] |= (uint8_t)(mr[k] & ms);
            }
        }

        for (k = m; k > 0U; k--) {
            uint32_t ki = k - 1U;
            uint32_t k_active = row_active & safe_pqc_ct_lt_u32(ki, rank);
            uint32_t acc = (uint32_t)s_L[ki];
            uint32_t p;
            uint8_t tmp;
            uint8_t val;

            for (p = ki + 1U; p < m; p++) {
                acc += (uint32_t)qv[p] * (uint32_t)echelon->mat[(size_t)p * (size_t)m + (size_t)ki];
            }
            tmp = safe_qruov_gf_reduce(acc, q);
            val = safe_qruov_gf_sub(0U, safe_qruov_gf_mul(tmp, pivot_inv[ki], q), q);
            qv[ki] = (uint8_t)(val & (uint8_t)k_active);
        }

        for (k = 0U; k < m; k++) {
            uint32_t is_s = row_active & safe_pqc_ct_eq_u32(k, s_target);
            qv_full[k] = (uint8_t)safe_pqc_ct_select_u32(is_s, 1U, (uint32_t)qv[k]);
        }

        /* Constant-time permutation scatter row[orig_row_id[k]] = qv_full[k]. */
        for (r = 0U; r < m; r++) {
            uint32_t out_r = 0U;
            for (k = 0U; k < m; k++) {
                uint32_t hit = safe_pqc_ct_eq_u32((uint32_t)echelon->orig_row_id[k], r);
                out_r |= (uint32_t)qv_full[k] & hit;
            }
            cache_row[r] = (uint8_t)out_r;
        }
    }

    safe_pqc_zeroize(diag, sizeof(diag));
    safe_pqc_zeroize(pivot_inv, sizeof(pivot_inv));
    safe_pqc_zeroize(s_L, sizeof(s_L));
    safe_pqc_zeroize(qv, sizeof(qv));
    safe_pqc_zeroize(qv_full, sizeof(qv_full));
    echelon->has_consistency_cache = 1U;
}

int safe_qruov_linsys_check_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *b
) {
    uint32_t m;
    uint32_t def;
    uint32_t limit;
    uint32_t diff = 0U;
    uint32_t h;

    if (echelon == NULL || b == NULL || echelon->m == 0U ||
        echelon->m > SAFE_QRUOV_MAX_M || !safe_qruov_valid_q(echelon->q)) {
        return 0;
    }

    m = echelon->m;
    limit = echelon->max_deficiency;
    if (limit > m) {
        limit = m;
    }
    if (!echelon->has_consistency_cache) {
        safe_qruov_build_consistency_cache_ct(echelon);
    }

    def = m - echelon->rank;
    for (h = 0U; h < limit; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        uint8_t dp = safe_qruov_dotprod_ct(row, b, (size_t)m, echelon->q);
        uint32_t active = safe_pqc_ct_lt_u32(h, def);
        diff |= (uint32_t)dp & active;
    }

    /* If actual deficiency exceeds configured max_deficiency, fail closed. */
    diff |= ~safe_pqc_ct_le_u32(def, limit);
    return (int)(safe_pqc_ct_is_zero_u32(diff) & UINT32_C(1));
}

int safe_qruov_linsys_prepare_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *u,
    uint8_t *rhs_out
) {
    uint32_t m;
    uint32_t def;
    uint32_t limit;
    uint32_t h;

    if (echelon == NULL || u == NULL || rhs_out == NULL || echelon->m == 0U ||
        echelon->m > SAFE_QRUOV_MAX_M || !safe_qruov_valid_q(echelon->q)) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    m = echelon->m;
    limit = echelon->max_deficiency;
    if (limit > m) {
        limit = m;
    }
    if (!echelon->has_consistency_cache) {
        safe_qruov_build_consistency_cache_ct(echelon);
    }

    memset(rhs_out, 0, (size_t)m);
    def = m - echelon->rank;
    for (h = 0U; h < limit; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        uint8_t dp = safe_qruov_dotprod_ct(row, u, (size_t)m, echelon->q);
        uint32_t active = safe_pqc_ct_lt_u32(h, def);
        rhs_out[h] = (uint8_t)(dp & (uint8_t)active);
    }
    return SAFE_QRUOV_OK;
}

int safe_qruov_linsys_check_prepared_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *rhs,
    const uint8_t *t
) {
    uint32_t m;
    uint32_t def;
    uint32_t limit;
    uint32_t diff = 0U;
    uint32_t h;

    if (echelon == NULL || rhs == NULL || t == NULL || echelon->m == 0U ||
        echelon->m > SAFE_QRUOV_MAX_M || !safe_qruov_valid_q(echelon->q)) {
        return 0;
    }

    m = echelon->m;
    limit = echelon->max_deficiency;
    if (limit > m) {
        limit = m;
    }
    if (!echelon->has_consistency_cache) {
        safe_qruov_build_consistency_cache_ct(echelon);
    }

    def = m - echelon->rank;
    for (h = 0U; h < limit; h++) {
        const uint8_t *row = &echelon->consistency_cache[(size_t)h * (size_t)m];
        uint8_t dp = safe_qruov_dotprod_ct(row, t, (size_t)m, echelon->q);
        uint32_t active = safe_pqc_ct_lt_u32(h, def);
        diff |= ((uint32_t)dp ^ (uint32_t)rhs[h]) & active;
    }

    diff |= ~safe_pqc_ct_le_u32(def, limit);
    return (int)(safe_pqc_ct_is_zero_u32(diff) & UINT32_C(1));
}

int safe_qruov_linsys_sample_solution_ct(
    const safe_qruov_echelon_t *echelon,
    const uint8_t *b,
    const uint8_t *free_x,
    uint8_t *x_out
) {
    uint8_t rhs_perm[SAFE_QRUOV_MAX_M];
    uint8_t diag[SAFE_QRUOV_MAX_M];
    uint8_t diag_inv[SAFE_QRUOV_MAX_M];
    uint8_t b2[SAFE_QRUOV_MAX_M];
    uint8_t u_row[SAFE_QRUOV_MAX_M];
    uint32_t m;
    uint32_t rank;
    uint32_t free_pos = 0U;
    uint8_t q;
    uint32_t i;
    uint32_t r;
    uint32_t col_rev;

    if (echelon == NULL || b == NULL || free_x == NULL || x_out == NULL ||
        echelon->m == 0U || echelon->m > SAFE_QRUOV_MAX_M ||
        !safe_qruov_valid_q(echelon->q)) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    m = echelon->m;
    rank = echelon->rank;
    q = echelon->q;
    memset(rhs_perm, 0, sizeof(rhs_perm));
    memset(diag, 0, sizeof(diag));
    memset(diag_inv, 0, sizeof(diag_inv));
    memset(b2, 0, sizeof(b2));
    memset(u_row, 0, sizeof(u_row));
    memset(x_out, 0, (size_t)m);

    /* Constant-time gather rhs_perm[i] = b[orig_row_id[i]]. */
    for (i = 0U; i < m; i++) {
        uint32_t val = 0U;
        uint32_t is_piv = safe_pqc_ct_lt_u32(i, rank);
        for (r = 0U; r < m; r++) {
            uint32_t hit = safe_pqc_ct_eq_u32((uint32_t)echelon->orig_row_id[i], r);
            val |= (uint32_t)b[r] & hit;
        }
        rhs_perm[i] = (uint8_t)safe_qruov_gf_reduce(val, q);
        diag[i] = (uint8_t)safe_pqc_ct_select_u32(is_piv, (uint32_t)echelon->mat[i * m + i], 1U);
    }
    safe_qruov_gf_inv_batch(diag_inv, diag, (size_t)m, q);

    /* Forward substitution L * b2 = P * b with public loop bounds. */
    for (i = 0U; i < m; i++) {
        uint32_t active = safe_pqc_ct_lt_u32(i, rank);
        uint8_t dp = safe_qruov_dotprod_noup(
            &echelon->mat[(size_t)i * (size_t)m],
            b2,
            (size_t)i,
            q
        );
        uint8_t tmp = safe_qruov_gf_sub(rhs_perm[i], dp, q);
        uint8_t val = safe_qruov_gf_mul(tmp, diag_inv[i], q);
        b2[i] = (uint8_t)(val & (uint8_t)active);
    }

    /* Back-substitution + descending free-variable assignment matching linsys.c. */
    for (col_rev = m; col_rev > 0U; col_rev--) {
        uint32_t col = col_rev - 1U;
        uint32_t tail_len = m - (col + 1U);
        uint32_t is_piv = 0U;
        uint32_t b2_val = 0U;
        uint32_t free_val = 0U;
        uint32_t p;
        uint8_t dp;
        uint8_t piv_sol;

        memset(&u_row[col + 1U], 0, (size_t)tail_len);
        for (p = 0U; p < m; p++) {
            uint32_t match_p = safe_pqc_ct_lt_u32(p, rank) &
                               safe_pqc_ct_eq_u32((uint32_t)echelon->index[p], col);
            uint8_t mp = (uint8_t)match_p;
            const uint8_t *mr = &echelon->mat[(size_t)p * (size_t)m];
            uint32_t k;

            is_piv |= match_p;
            b2_val |= (uint32_t)b2[p] & match_p;
            for (k = col + 1U; k < m; k++) {
                u_row[k] |= (uint8_t)(mr[k] & mp);
            }
        }

        for (p = 0U; p < m; p++) {
            uint32_t match_f = safe_pqc_ct_eq_u32(p, free_pos);
            free_val |= (uint32_t)free_x[p] & match_f;
        }
        free_val = (uint32_t)safe_qruov_gf_reduce(free_val, q);

        dp = safe_qruov_dotprod_noup(&u_row[col + 1U], &x_out[col + 1U], (size_t)tail_len, q);
        piv_sol = safe_qruov_gf_sub((uint8_t)b2_val, dp, q);

        x_out[col] = (uint8_t)safe_pqc_ct_select_u32(is_piv, (uint32_t)piv_sol, free_val);
        free_pos += (~is_piv) & UINT32_C(1);
    }

    safe_pqc_zeroize(rhs_perm, sizeof(rhs_perm));
    safe_pqc_zeroize(diag, sizeof(diag));
    safe_pqc_zeroize(diag_inv, sizeof(diag_inv));
    safe_pqc_zeroize(b2, sizeof(b2));
    safe_pqc_zeroize(u_row, sizeof(u_row));
    safe_qruov_simd_cleanup();
    return SAFE_QRUOV_OK;
}

int safe_qruov_linsys_solve_ct(
    uint8_t *x_out,
    uint32_t *rank_out,
    const uint8_t *mat,
    const uint8_t *b,
    const uint8_t *free_x,
    size_t m,
    uint8_t q,
    size_t delta,
    int strict_full_rank
) {
    safe_qruov_echelon_t echelon;
    uint8_t zero_free[SAFE_QRUOV_MAX_M];
    const uint8_t *eff_free;
    size_t eff_delta;
    uint32_t min_rank;
    uint32_t rank_ok_mask;
    uint32_t cons_ok_mask;
    uint32_t success_mask;
    int rc;
    size_t i;

    if (x_out == NULL || mat == NULL || b == NULL || !safe_qruov_valid_q(q) ||
        m == 0U || m > SAFE_QRUOV_MAX_M || delta > m) {
        if (x_out != NULL && m > 0U && m <= SAFE_QRUOV_MAX_M) {
            safe_pqc_zeroize(x_out, m);
        }
        return SAFE_QRUOV_ERR_PARAM;
    }

    memset(zero_free, 0, sizeof(zero_free));
    eff_free = (free_x != NULL) ? free_x : zero_free;
    eff_delta = (strict_full_rank != 0) ? 0U : delta;

    rc = safe_qruov_linsys_lu_ct(&echelon, mat, m, q, eff_delta);
    if (rc != SAFE_QRUOV_OK) {
        safe_qruov_echelon_zeroize(&echelon);
        safe_pqc_zeroize(x_out, m);
        return rc;
    }

    if (rank_out != NULL) {
        *rank_out = echelon.rank;
    }

    min_rank = (uint32_t)(m - eff_delta);
    rank_ok_mask = safe_pqc_ct_le_u32(min_rank, echelon.rank);
    cons_ok_mask = (eff_delta == 0U)
        ? rank_ok_mask
        : SAFE_PQC_BARRIER_U32(
              UINT32_C(0) - (uint32_t)safe_qruov_linsys_check_consistency_ct(&echelon, b)
          );

    (void)safe_qruov_linsys_sample_solution_ct(&echelon, b, eff_free, x_out);

    success_mask = rank_ok_mask & cons_ok_mask;
    for (i = 0U; i < m; i++) {
        x_out[i] = (uint8_t)(x_out[i] & (uint8_t)success_mask);
    }

    safe_qruov_echelon_zeroize(&echelon);
    safe_pqc_zeroize(zero_free, m);

    /* Map (rank_ok, cons_ok) branchlessly to 0, ERR_RANK (-1), or ERR_INCONSISTENT (-2). */
    {
        int err_code = (int)safe_pqc_ct_select_u32(
            rank_ok_mask,
            (uint32_t)SAFE_QRUOV_ERR_INCONSISTENT,
            (uint32_t)SAFE_QRUOV_ERR_RANK
        );
        return (int)safe_pqc_ct_select_u32(success_mask, 0U, (uint32_t)err_code);
    }
}

int safe_qruov_check_fq_canonical_ct(
    const uint8_t *elems,
    size_t len,
    uint8_t q
) {
    uint32_t ok_mask = UINT32_C(0xffffffff);
    size_t i;

    if (!safe_qruov_valid_q(q)) {
        return 0;
    }
    if (elems == NULL && len > 0U) {
        return 0;
    }

    for (i = 0U; i < len; i++) {
        ok_mask &= safe_pqc_ct_lt_u32((uint32_t)elems[i], (uint32_t)q);
    }
    return (int)(ok_mask & UINT32_C(1));
}

int safe_qruov_store_fq_ct(
    uint8_t *dst,
    const uint8_t *src,
    size_t src_len,
    uint8_t q
) {
    unsigned q_log;
    size_t out = 0U;
    uint32_t acc = 0U;
    unsigned bits = 0U;
    size_t i;

    if (!safe_qruov_valid_q(q)) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    if ((dst == NULL || src == NULL) && src_len > 0U) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    q_log = safe_qruov_q_log(q);
    for (i = 0U; i < src_len; i++) {
        uint8_t v = safe_qruov_gf_reduce((uint32_t)src[i], q);
        acc |= (uint32_t)v << bits;
        bits += q_log;
        if (bits >= 8U) {
            dst[out++] = (uint8_t)(acc & UINT32_C(0xff));
            acc >>= 8;
            bits -= 8U;
        }
    }
    if (bits > 0U) {
        dst[out] = (uint8_t)(acc & UINT32_C(0xff));
    }
    safe_pqc_zeroize(&acc, sizeof(acc));
    return SAFE_QRUOV_OK;
}

int safe_qruov_load_fq_checked_ct(
    uint8_t *dst,
    const uint8_t *src,
    size_t dst_len,
    uint8_t q
) {
    unsigned q_log;
    size_t total_bits;
    size_t src_len;
    unsigned used_bits;
    unsigned valid_bits;
    uint32_t trail_ok;
    uint32_t elems_ok;
    uint32_t all_ok;
    size_t in = 0U;
    uint32_t acc = 0U;
    unsigned bits = 0U;
    uint32_t mask;
    size_t i;

    if (!safe_qruov_valid_q(q)) {
        return 0;
    }
    if ((dst == NULL || src == NULL) && dst_len > 0U) {
        return 0;
    }
    if (dst_len == 0U) {
        return 1;
    }

    q_log = safe_qruov_q_log(q);
    total_bits = (size_t)q_log * dst_len;
    src_len = (total_bits + 7U) >> 3;
    used_bits = (unsigned)(total_bits & 7U);
    valid_bits = (used_bits == 0U) ? 8U : used_bits;
    trail_ok = safe_pqc_check_trailing_bits(src[src_len - 1U], valid_bits);

    mask = (UINT32_C(1) << q_log) - UINT32_C(1);
    for (i = 0U; i < dst_len; i++) {
        if (bits < q_log) {
            acc |= (uint32_t)src[in++] << bits;
            bits += 8U;
        }
        dst[i] = (uint8_t)(acc & mask);
        acc >>= q_log;
        bits -= q_log;
    }

    safe_pqc_zeroize(&acc, sizeof(acc));

    elems_ok = SAFE_PQC_BARRIER_U32(
        UINT32_C(0) - (uint32_t)safe_qruov_check_fq_canonical_ct(dst, dst_len, q)
    );
    all_ok = trail_ok & elems_ok;

    for (i = 0U; i < dst_len; i++) {
        dst[i] = (uint8_t)(dst[i] & (uint8_t)all_ok);
    }
    return (int)(all_ok & UINT32_C(1));
}

int safe_qruov_canonicalize_s_ct(
    uint8_t *sig_s,
    size_t len,
    uint8_t q
) {
    uint32_t seen = 0U;
    uint32_t first_val = 0U;
    uint32_t half_q;
    uint32_t negate_mask;
    size_t i;

    if (!safe_qruov_valid_q(q)) {
        return SAFE_QRUOV_ERR_PARAM;
    }
    if (sig_s == NULL && len > 0U) {
        return SAFE_QRUOV_ERR_PARAM;
    }

    for (i = 0U; i < len; i++) {
        uint32_t v = (uint32_t)safe_qruov_gf_reduce((uint32_t)sig_s[i], q);
        uint32_t nz = ~safe_pqc_ct_is_zero_u32(v);
        uint32_t first = nz & (~seen);
        sig_s[i] = (uint8_t)v;
        first_val = safe_pqc_ct_select_u32(first, v, first_val);
        seen |= nz;
    }

    half_q = ((uint32_t)q - UINT32_C(1)) >> 1;
    negate_mask = ~safe_pqc_ct_le_u32(first_val, half_q);

    for (i = 0U; i < len; i++) {
        uint32_t v = (uint32_t)sig_s[i];
        uint32_t nz = ~safe_pqc_ct_is_zero_u32(v);
        uint32_t neg = (uint32_t)q - v;
        sig_s[i] = (uint8_t)safe_pqc_ct_select_u32(negate_mask & nz, neg, v);
    }

    return SAFE_QRUOV_OK;
}
