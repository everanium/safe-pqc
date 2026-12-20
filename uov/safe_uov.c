/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time barrier-hardened GF(16) and GF(256) field arithmetic,
 * register-only tower-field GF(256) inversion, zero-initialized tail-safe
 * partial vector helpers, table-free fixsliced AES-128 key schedules, and
 * DSE-resistant zeroized Gaussian elimination and back-substitution for UOV.
 */

#include "safe_uov.h"
#include <stdlib.h>
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(SAFE_UOV_FORCE_PORTABLE)
#if defined(__GFNI__) && defined(__AVX2__) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_UOV_HAVE_GFNI  1
#define SAFE_UOV_HAVE_AVX2  1
#define SAFE_UOV_HAVE_SSSE3 1
#include <immintrin.h>
#elif defined(__AVX2__) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_UOV_HAVE_AVX2  1
#define SAFE_UOV_HAVE_SSSE3 1
#include <immintrin.h>
#elif defined(__GFNI__) && defined(__SSSE3__) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_UOV_HAVE_GFNI_SSE 1
#define SAFE_UOV_HAVE_SSSE3    1
#include <immintrin.h>
#elif defined(__SSSE3__) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_UOV_HAVE_SSSE3 1
#include <tmmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SAFE_UOV_HAVE_NEON 1
#include <arm_neon.h>
#endif
#endif

const char *safe_uov_backend_name(void) {
#if defined(SAFE_UOV_HAVE_GFNI) || defined(SAFE_UOV_HAVE_GFNI_SSE)
    return "gfni";
#elif defined(SAFE_UOV_HAVE_AVX2)
    return "avx2";
#elif defined(SAFE_UOV_HAVE_SSSE3)
    return "ssse3";
#elif defined(SAFE_UOV_HAVE_NEON)
    return "neon";
#else
    return "portable";
#endif
}

/* =========================================================================
 * Fix U1: DSE-Resistant Memory, Heap Key, and Stack Zeroization Wrappers
 * ========================================================================= */

void safe_uov_zeroize(void *ptr, size_t len) {
    safe_pqc_zeroize(ptr, len);
}

void safe_uov_secure_free(void *ptr, size_t len) {
    if (ptr != NULL) {
        safe_pqc_zeroize(ptr, len);
        free(ptr);
    }
}

void safe_uov_wipe_stack(size_t bytes) {
    safe_pqc_wipe_stack(bytes);
}

/* =========================================================================
 * Fix U2: Zero-Initialized Tail-Safe Partial Vector Load/Store Helpers
 * ========================================================================= */

void safe_uov_load_tail16(uint8_t dst16[16], const uint8_t *src, size_t num_bytes) {
    size_t n = (num_bytes > 16U) ? 16U : num_bytes;
    size_t i;
    memset(dst16, 0, 16U);
    if (src != NULL) {
        for (i = 0U; i < n; i++) {
            dst16[i] = src[i];
        }
    }
}

void safe_uov_store_tail16(uint8_t *dst, size_t num_bytes, const uint8_t src16[16]) {
    size_t n = (num_bytes > 16U) ? 16U : num_bytes;
    size_t i;
    if (dst != NULL && src16 != NULL) {
        for (i = 0U; i < n; i++) {
            dst[i] = src16[i];
        }
    }
}

void safe_uov_load_tail32(uint8_t dst32[32], const uint8_t *src, size_t num_bytes) {
    size_t n = (num_bytes > 32U) ? 32U : num_bytes;
    size_t i;
    memset(dst32, 0, 32U);
    if (src != NULL) {
        for (i = 0U; i < n; i++) {
            dst32[i] = src[i];
        }
    }
}

void safe_uov_store_tail32(uint8_t *dst, size_t num_bytes, const uint8_t src32[32]) {
    size_t n = (num_bytes > 32U) ? 32U : num_bytes;
    size_t i;
    if (dst != NULL && src32 != NULL) {
        for (i = 0U; i < n; i++) {
            dst[i] = src32[i];
        }
    }
}

#if defined(SAFE_UOV_HAVE_SSSE3)
SAFE_PQC_INLINE __m128i safe_uov_load_xmm_tail(const uint8_t *a, size_t num_bytes) {
    SAFE_PQC_ALIGN64 uint8_t temp[16] = {0};
    __m128i v;
    safe_uov_load_tail16(temp, a, num_bytes);
    v = _mm_load_si128((const __m128i *)(const void *)temp);
    safe_pqc_zeroize(temp, sizeof(temp));
    return v;
}

SAFE_PQC_INLINE void safe_uov_store_xmm_tail(uint8_t *a, size_t num_bytes, __m128i data) {
    SAFE_PQC_ALIGN64 uint8_t temp[16] = {0};
    _mm_store_si128((__m128i *)(void *)temp, data);
    safe_uov_store_tail16(a, num_bytes, temp);
    safe_pqc_zeroize(temp, sizeof(temp));
}
#endif

#if defined(SAFE_UOV_HAVE_AVX2)
SAFE_PQC_INLINE __m256i safe_uov_load_ymm_tail(const uint8_t *a, size_t num_bytes) {
    SAFE_PQC_ALIGN64 uint8_t temp[32] = {0};
    __m256i v;
    safe_uov_load_tail32(temp, a, num_bytes);
    v = _mm256_load_si256((const __m256i *)(const void *)temp);
    safe_pqc_zeroize(temp, sizeof(temp));
    return v;
}

SAFE_PQC_INLINE void safe_uov_store_ymm_tail(uint8_t *a, size_t num_bytes, __m256i data) {
    SAFE_PQC_ALIGN64 uint8_t temp[32] = {0};
    _mm256_store_si256((__m256i *)(void *)temp, data);
    safe_uov_store_tail32(a, num_bytes, temp);
    safe_pqc_zeroize(temp, sizeof(temp));
}
#endif

#if defined(SAFE_UOV_HAVE_NEON)
SAFE_PQC_INLINE uint8x16_t safe_uov_load_neon_tail(const uint8_t *a, size_t num_bytes) {
    SAFE_PQC_ALIGN64 uint8_t temp[16] = {0};
    uint8x16_t v;
    safe_uov_load_tail16(temp, a, num_bytes);
    v = vld1q_u8(temp);
    safe_pqc_zeroize(temp, sizeof(temp));
    return v;
}

SAFE_PQC_INLINE void safe_uov_store_neon_tail(uint8_t *a, size_t num_bytes, uint8x16_t data) {
    SAFE_PQC_ALIGN64 uint8_t temp[16] = {0};
    vst1q_u8(temp, data);
    safe_uov_store_tail16(a, num_bytes, temp);
    safe_pqc_zeroize(temp, sizeof(temp));
}
#endif

/* =========================================================================
 * Fix U4-A: Register-Only GF(256) Inversion (Algebraic C99 & Tower SIMD)
 *
 * Tower field: GF(16) = GF(2)[u] / (u^4 + u + 1), quadratic extension
 * GF(16)[Y] / (Y^2 + Y + u^3), isomorphic to AES GF(256) = GF(2)[x] / (0x11B)
 * via root g = 0x20. Every table fits inside a single 16-byte vector lane.
 * ========================================================================= */

uint8_t safe_uov_gf256_inv_ct(uint8_t a) {
    /* Fermat addition chain a^254 = a^2 * (a^127)^2: 7 squarings + 4 multiplies, 0 LUTs. */
    uint8_t a2   = safe_uov_gf256_squ(a);
    uint8_t a4   = safe_uov_gf256_squ(a2);
    uint8_t a8   = safe_uov_gf256_squ(a4);
    uint8_t a6   = safe_uov_gf256_mul(a4, a2);
    uint8_t a14  = safe_uov_gf256_mul(a6, a8);
    uint8_t a112 = safe_uov_gf256_squ(safe_uov_gf256_squ(safe_uov_gf256_squ(a14)));
    uint8_t a126 = safe_uov_gf256_mul(a112, a14);
    uint8_t a252 = safe_uov_gf256_squ(a126);
    return safe_uov_gf256_mul(a2, a252);
}

#if (defined(SAFE_UOV_HAVE_SSSE3) && !defined(SAFE_UOV_HAVE_GFNI) && !defined(SAFE_UOV_HAVE_GFNI_SSE)) || defined(SAFE_UOV_HAVE_NEON)
SAFE_PQC_ALIGN64 static const uint8_t safe_uov_tower_iso_lo[32] = {
    0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67,
    0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b,
    0x00, 0x01, 0x20, 0x21, 0x46, 0x47, 0x66, 0x67,
    0x4c, 0x4d, 0x6c, 0x6d, 0x0a, 0x0b, 0x2a, 0x2b
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_tower_iso_hi[32] = {
    0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd,
    0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38,
    0x00, 0x3c, 0xd5, 0xe9, 0x34, 0x08, 0xe1, 0xdd,
    0xe5, 0xd9, 0x30, 0x0c, 0xd1, 0xed, 0x04, 0x38
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_tower_inv_lo[32] = {
    0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd,
    0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed,
    0x00, 0x01, 0x5c, 0x5d, 0xe0, 0xe1, 0xbc, 0xbd,
    0x50, 0x51, 0x0c, 0x0d, 0xb0, 0xb1, 0xec, 0xed
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_tower_inv_hi[32] = {
    0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18,
    0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3,
    0x00, 0xa2, 0x02, 0xa0, 0xb8, 0x1a, 0xba, 0x18,
    0xdb, 0x79, 0xd9, 0x7b, 0x63, 0xc1, 0x61, 0xc3
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_tower_lam_sq[32] = {
    0x00, 0x08, 0x06, 0x0e, 0x0b, 0x03, 0x0d, 0x05,
    0x0a, 0x02, 0x0c, 0x04, 0x01, 0x09, 0x07, 0x0f,
    0x00, 0x08, 0x06, 0x0e, 0x0b, 0x03, 0x0d, 0x05,
    0x0a, 0x02, 0x0c, 0x04, 0x01, 0x09, 0x07, 0x0f
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_gf16_log_tab[32] = {
    0xd0, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a,
    0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
    0xd0, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a,
    0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_gf16_alog_tab[32] = {
    0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b,
    0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00,
    0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b,
    0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_gf16_log_inv_tab[32] = {
    0xd0, 0x00, 0x0e, 0x0b, 0x0d, 0x07, 0x0a, 0x05,
    0x0c, 0x01, 0x06, 0x08, 0x09, 0x02, 0x04, 0x03,
    0xd0, 0x00, 0x0e, 0x0b, 0x0d, 0x07, 0x0a, 0x05,
    0x0c, 0x01, 0x06, 0x08, 0x09, 0x02, 0x04, 0x03
};
#endif

#if defined(SAFE_UOV_HAVE_SSSE3)
SAFE_PQC_INLINE __m128i safe_uov_gf256_inv_xmm(__m128i v) {
#if defined(SAFE_UOV_HAVE_GFNI) || defined(SAFE_UOV_HAVE_GFNI_SSE)
    const __m128i id_mat = _mm_set1_epi64x((long long)UINT64_C(0x0102040810204080));
    return _mm_gf2p8affineinv_epi64_epi8(v, id_mat, 0);
#else
    const __m128i m0f     = _mm_set1_epi8(0x0F);
    const __m128i c15     = _mm_set1_epi8(15);
    const __m128i iso_lo  = _mm_load_si128((const __m128i *)(const void *)safe_uov_tower_iso_lo);
    const __m128i iso_hi  = _mm_load_si128((const __m128i *)(const void *)safe_uov_tower_iso_hi);
    const __m128i inv_lo  = _mm_load_si128((const __m128i *)(const void *)safe_uov_tower_inv_lo);
    const __m128i inv_hi  = _mm_load_si128((const __m128i *)(const void *)safe_uov_tower_inv_hi);
    const __m128i lam_sq  = _mm_load_si128((const __m128i *)(const void *)safe_uov_tower_lam_sq);
    const __m128i log_t   = _mm_load_si128((const __m128i *)(const void *)safe_uov_gf16_log_tab);
    const __m128i alog_t  = _mm_load_si128((const __m128i *)(const void *)safe_uov_gf16_alog_tab);
    const __m128i loginv  = _mm_load_si128((const __m128i *)(const void *)safe_uov_gf16_log_inv_tab);

    __m128i v_lo = _mm_and_si128(v, m0f);
    __m128i v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
    __m128i t    = _mm_xor_si128(_mm_shuffle_epi8(iso_lo, v_lo), _mm_shuffle_epi8(iso_hi, v_hi));
    __m128i al   = _mm_and_si128(t, m0f);
    __m128i ah   = _mm_and_si128(_mm_srli_epi16(t, 4), m0f);
    __m128i as   = _mm_xor_si128(al, ah);

    __m128i ll   = _mm_shuffle_epi8(log_t, al);
    __m128i lh   = _mm_shuffle_epi8(log_t, ah);
    __m128i ls   = _mm_shuffle_epi8(log_t, as);

    __m128i sls  = _mm_add_epi8(ll, ls);
    sls          = _mm_min_epu8(sls, _mm_sub_epi8(sls, c15));
    __m128i pls  = _mm_shuffle_epi8(alog_t, sls);
    __m128i dlt  = _mm_xor_si128(_mm_shuffle_epi8(lam_sq, ah), pls);
    __m128i ldi  = _mm_shuffle_epi8(loginv, dlt);

    __m128i sh   = _mm_add_epi8(lh, ldi);
    sh           = _mm_min_epu8(sh, _mm_sub_epi8(sh, c15));
    __m128i bh   = _mm_shuffle_epi8(alog_t, sh);

    __m128i ss   = _mm_add_epi8(ls, ldi);
    ss           = _mm_min_epu8(ss, _mm_sub_epi8(ss, c15));
    __m128i bl   = _mm_shuffle_epi8(alog_t, ss);

    return _mm_xor_si128(_mm_shuffle_epi8(inv_lo, bl), _mm_shuffle_epi8(inv_hi, bh));
#endif
}
#endif

#if defined(SAFE_UOV_HAVE_AVX2)
SAFE_PQC_INLINE __m256i safe_uov_gf256_inv_ymm(__m256i v) {
#if defined(SAFE_UOV_HAVE_GFNI)
    const __m256i id_mat = _mm256_set1_epi64x((long long)UINT64_C(0x0102040810204080));
    return _mm256_gf2p8affineinv_epi64_epi8(v, id_mat, 0);
#else
    const __m256i m0f     = _mm256_set1_epi8(0x0F);
    const __m256i c15     = _mm256_set1_epi8(15);
    const __m256i iso_lo  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_tower_iso_lo);
    const __m256i iso_hi  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_tower_iso_hi);
    const __m256i inv_lo  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_tower_inv_lo);
    const __m256i inv_hi  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_tower_inv_hi);
    const __m256i lam_sq  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_tower_lam_sq);
    const __m256i log_t   = _mm256_load_si256((const __m256i *)(const void *)safe_uov_gf16_log_tab);
    const __m256i alog_t  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_gf16_alog_tab);
    const __m256i loginv  = _mm256_load_si256((const __m256i *)(const void *)safe_uov_gf16_log_inv_tab);

    __m256i v_lo = _mm256_and_si256(v, m0f);
    __m256i v_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    __m256i t    = _mm256_xor_si256(_mm256_shuffle_epi8(iso_lo, v_lo), _mm256_shuffle_epi8(iso_hi, v_hi));
    __m256i al   = _mm256_and_si256(t, m0f);
    __m256i ah   = _mm256_and_si256(_mm256_srli_epi16(t, 4), m0f);
    __m256i as   = _mm256_xor_si256(al, ah);

    __m256i ll   = _mm256_shuffle_epi8(log_t, al);
    __m256i lh   = _mm256_shuffle_epi8(log_t, ah);
    __m256i ls   = _mm256_shuffle_epi8(log_t, as);

    __m256i sls  = _mm256_add_epi8(ll, ls);
    sls          = _mm256_min_epu8(sls, _mm256_sub_epi8(sls, c15));
    __m256i pls  = _mm256_shuffle_epi8(alog_t, sls);
    __m256i dlt  = _mm256_xor_si256(_mm256_shuffle_epi8(lam_sq, ah), pls);
    __m256i ldi  = _mm256_shuffle_epi8(loginv, dlt);

    __m256i sh   = _mm256_add_epi8(lh, ldi);
    sh           = _mm256_min_epu8(sh, _mm256_sub_epi8(sh, c15));
    __m256i bh   = _mm256_shuffle_epi8(alog_t, sh);

    __m256i ss   = _mm256_add_epi8(ls, ldi);
    ss           = _mm256_min_epu8(ss, _mm256_sub_epi8(ss, c15));
    __m256i bl   = _mm256_shuffle_epi8(alog_t, ss);

    return _mm256_xor_si256(_mm256_shuffle_epi8(inv_lo, bl), _mm256_shuffle_epi8(inv_hi, bh));
#endif
}
#endif

#if defined(SAFE_UOV_HAVE_NEON)
SAFE_PQC_INLINE uint8x16_t safe_uov_gf256_inv_neon(uint8x16_t v) {
    const uint8x16_t m0f    = vdupq_n_u8(0x0FU);
    const uint8x16_t c15    = vdupq_n_u8(15U);
    const uint8x16_t iso_lo = vld1q_u8(safe_uov_tower_iso_lo);
    const uint8x16_t iso_hi = vld1q_u8(safe_uov_tower_iso_hi);
    const uint8x16_t inv_lo = vld1q_u8(safe_uov_tower_inv_lo);
    const uint8x16_t inv_hi = vld1q_u8(safe_uov_tower_inv_hi);
    const uint8x16_t lam_sq = vld1q_u8(safe_uov_tower_lam_sq);
    const uint8x16_t log_t  = vld1q_u8(safe_uov_gf16_log_tab);
    const uint8x16_t alog_t = vld1q_u8(safe_uov_gf16_alog_tab);
    const uint8x16_t loginv = vld1q_u8(safe_uov_gf16_log_inv_tab);

    uint8x16_t v_lo = vandq_u8(v, m0f);
    uint8x16_t v_hi = vshrq_n_u8(v, 4);
    uint8x16_t t    = veorq_u8(vqtbl1q_u8(iso_lo, v_lo), vqtbl1q_u8(iso_hi, v_hi));
    uint8x16_t al   = vandq_u8(t, m0f);
    uint8x16_t ah   = vshrq_n_u8(t, 4);
    uint8x16_t as   = veorq_u8(al, ah);

    uint8x16_t ll   = vqtbl1q_u8(log_t, al);
    uint8x16_t lh   = vqtbl1q_u8(log_t, ah);
    uint8x16_t ls   = vqtbl1q_u8(log_t, as);

    uint8x16_t sls  = vaddq_u8(ll, ls);
    sls             = vminq_u8(sls, vsubq_u8(sls, c15));
    uint8x16_t pls  = vqtbl1q_u8(alog_t, sls);
    uint8x16_t dlt  = veorq_u8(vqtbl1q_u8(lam_sq, ah), pls);
    uint8x16_t ldi  = vqtbl1q_u8(loginv, dlt);

    uint8x16_t sh   = vaddq_u8(lh, ldi);
    sh              = vminq_u8(sh, vsubq_u8(sh, c15));
    uint8x16_t bh   = vqtbl1q_u8(alog_t, sh);

    uint8x16_t ss   = vaddq_u8(ls, ldi);
    ss              = vminq_u8(ss, vsubq_u8(ss, c15));
    uint8x16_t bl   = vqtbl1q_u8(alog_t, ss);

    return veorq_u8(vqtbl1q_u8(inv_lo, bl), vqtbl1q_u8(inv_hi, bh));
}
#endif

uint8_t safe_uov_gf256_inv_simd(uint8_t a) {
#if defined(SAFE_UOV_HAVE_SSSE3)
    __m128i x = _mm_cvtsi32_si128((int)(uint32_t)a);
    __m128i r = safe_uov_gf256_inv_xmm(x);
    return (uint8_t)((uint32_t)_mm_cvtsi128_si32(r) & UINT32_C(0xFF));
#elif defined(SAFE_UOV_HAVE_NEON)
    uint8x16_t x = vdupq_n_u8(a);
    uint8x16_t r = safe_uov_gf256_inv_neon(x);
    return vgetq_lane_u8(r, 0);
#else
    return safe_uov_gf256_inv_ct(a);
#endif
}

void safe_uov_gf256_inv_batch(uint8_t *out, const uint8_t *in, size_t len) {
    size_t i = 0U;
    if (len == 0U || out == NULL || in == NULL) {
        return;
    }
#if defined(SAFE_UOV_HAVE_AVX2)
    for (; i + 32U <= len; i += 32U) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(in + i));
        _mm256_storeu_si256((__m256i *)(void *)(out + i), safe_uov_gf256_inv_ymm(v));
    }
    if (i + 16U <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(in + i));
        _mm_storeu_si128((__m128i *)(void *)(out + i), safe_uov_gf256_inv_xmm(v));
        i += 16U;
    }
    if (i < len) {
        size_t rem = len - i;
        __m128i v = safe_uov_load_xmm_tail(in + i, rem);
        safe_uov_store_xmm_tail(out + i, rem, safe_uov_gf256_inv_xmm(v));
    }
#elif defined(SAFE_UOV_HAVE_SSSE3)
    for (; i + 16U <= len; i += 16U) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(in + i));
        _mm_storeu_si128((__m128i *)(void *)(out + i), safe_uov_gf256_inv_xmm(v));
    }
    if (i < len) {
        size_t rem = len - i;
        __m128i v = safe_uov_load_xmm_tail(in + i, rem);
        safe_uov_store_xmm_tail(out + i, rem, safe_uov_gf256_inv_xmm(v));
    }
#elif defined(SAFE_UOV_HAVE_NEON)
    for (; i + 16U <= len; i += 16U) {
        uint8x16_t v = vld1q_u8(in + i);
        vst1q_u8(out + i, safe_uov_gf256_inv_neon(v));
    }
    if (i < len) {
        size_t rem = len - i;
        uint8x16_t v = safe_uov_load_neon_tail(in + i, rem);
        safe_uov_store_neon_tail(out + i, rem, safe_uov_gf256_inv_neon(v));
    }
#else
    for (; i < len; i++) {
        out[i] = safe_uov_gf256_inv_ct(in[i]);
    }
#endif
}

/* =========================================================================
 * Fix U4-B: Table-Free AES S-Box & Fixsliced 4-Round / 10-Round AES-128
 * ========================================================================= */

SAFE_PQC_INLINE uint8_t safe_uov_rotl8(uint8_t v, unsigned c) {
    return (uint8_t)((v << c) | (v >> (8U - c)));
}

uint8_t safe_uov_aes_sbox_ct(uint8_t x) {
    uint8_t inv = safe_uov_gf256_inv_simd(x);
    return (uint8_t)(inv
                   ^ safe_uov_rotl8(inv, 1U)
                   ^ safe_uov_rotl8(inv, 2U)
                   ^ safe_uov_rotl8(inv, 3U)
                   ^ safe_uov_rotl8(inv, 4U)
                   ^ UINT8_C(0x63));
}

static uint32_t safe_uov_le_load32(const uint8_t *x) {
    return ((uint32_t)x[0])
         | ((uint32_t)x[1] << 8)
         | ((uint32_t)x[2] << 16)
         | ((uint32_t)x[3] << 24);
}

static void safe_uov_le_store32(uint8_t *x, uint32_t y) {
    x[0] = (uint8_t)(y & UINT32_C(0xFF));
    x[1] = (uint8_t)((y >> 8) & UINT32_C(0xFF));
    x[2] = (uint8_t)((y >> 16) & UINT32_C(0xFF));
    x[3] = (uint8_t)(y >> 24);
}

#define SAFE_UOV_ROR32(x, y) (((x) >> (y)) | ((x) << (32U - (y))))
#define SAFE_UOV_SWAPMOVE(a, b, mask, n)       \
    do {                                       \
        uint32_t sm_tmp = ((b) ^ ((a) >> (n))) & (mask); \
        (b) ^= sm_tmp;                         \
        (a) ^= (sm_tmp << (n));                \
    } while (0)

static void safe_uov_ffs_packing(uint32_t *out, const uint8_t *in0, const uint8_t *in1) {
    out[0] = safe_uov_le_load32(in0);
    out[1] = safe_uov_le_load32(in1);
    out[2] = safe_uov_le_load32(in0 + 4);
    out[3] = safe_uov_le_load32(in1 + 4);
    out[4] = safe_uov_le_load32(in0 + 8);
    out[5] = safe_uov_le_load32(in1 + 8);
    out[6] = safe_uov_le_load32(in0 + 12);
    out[7] = safe_uov_le_load32(in1 + 12);
    SAFE_UOV_SWAPMOVE(out[1], out[0], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(out[3], out[2], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(out[5], out[4], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(out[7], out[6], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(out[2], out[0], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(out[3], out[1], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(out[6], out[4], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(out[7], out[5], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(out[4], out[0], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(out[5], out[1], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(out[6], out[2], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(out[7], out[3], UINT32_C(0x0F0F0F0F), 4U);
}

static void safe_uov_ffs_unpacking(uint8_t *out0, uint8_t *out1, uint32_t *in) {
    SAFE_UOV_SWAPMOVE(in[4], in[0], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(in[5], in[1], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(in[6], in[2], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(in[7], in[3], UINT32_C(0x0F0F0F0F), 4U);
    SAFE_UOV_SWAPMOVE(in[2], in[0], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(in[3], in[1], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(in[6], in[4], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(in[7], in[5], UINT32_C(0x33333333), 2U);
    SAFE_UOV_SWAPMOVE(in[1], in[0], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(in[3], in[2], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(in[5], in[4], UINT32_C(0x55555555), 1U);
    SAFE_UOV_SWAPMOVE(in[7], in[6], UINT32_C(0x55555555), 1U);
    safe_uov_le_store32(out0,      in[0]);
    safe_uov_le_store32(out0 + 4,  in[2]);
    safe_uov_le_store32(out0 + 8,  in[4]);
    safe_uov_le_store32(out0 + 12, in[6]);
    safe_uov_le_store32(out1,      in[1]);
    safe_uov_le_store32(out1 + 4,  in[3]);
    safe_uov_le_store32(out1 + 8,  in[5]);
    safe_uov_le_store32(out1 + 12, in[7]);
}

static void safe_uov_ffs_sbox(uint32_t *state) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9;
    uint32_t t10, t11, t12, t13, t14, t15, t16, t17;
    t0       = state[3] ^ state[5];
    t1       = state[0] ^ state[6];
    t2       = t1 ^ t0;
    t3       = state[4] ^ t2;
    t4       = t3 ^ state[5];
    t5       = t2 & t4;
    t6       = t4 ^ state[7];
    t7       = t3 ^ state[1];
    t8       = state[0] ^ state[3];
    t9       = t7 ^ t8;
    t10      = t8 & t9;
    t11      = state[7] ^ t9;
    t12      = state[0] ^ state[5];
    t13      = state[1] ^ state[2];
    t14      = t4 ^ t13;
    t15      = t14 ^ t9;
    t16      = t0 & t15;
    t17      = t16 ^ t10;
    state[1] = t14 ^ t12;
    state[2] = (t12 & t14) ^ t10;
    state[4] = t13 ^ t9;
    state[5] = t1 ^ state[4];
    t3       = t1 & state[4];
    t10      = state[0] ^ state[4];
    t13     ^= state[7];
    state[3] ^= t13;
    t16      = (state[3] & state[7]) ^ t5 ^ state[2];
    state[1] ^= t16;
    state[0] ^= t13;
    t16      = (state[0] & t11) ^ t3;
    state[2] = state[2] ^ t16 ^ t10;
    state[6] ^= t13;
    t10      = state[6] & t13;
    t3       = t3 ^ t10 ^ t17;
    state[5] ^= t3;
    t3       = state[6] ^ t12;
    t10      = t3 & t6;
    t5       = t5 ^ t10 ^ t7 ^ t17;
    t7       = t5 & state[5];
    t10      = state[2] ^ t7;
    t7      ^= state[1];
    t5      ^= state[1];
    t16      = t5 & t10;
    state[1] ^= t16;
    t17      = state[1] & state[0];
    t11      = state[1] & t11;
    t16      = state[5] ^ state[2];
    t7       = (t7 & t16) ^ state[2];
    t16      = t10 ^ t7;
    state[2] &= t16;
    t10      = (t10 ^ state[2]) & state[1];
    t5      ^= t10;
    t10      = state[1] ^ t5;
    state[4] &= t10;
    t11     ^= state[4];
    t1      &= t10;
    state[6] &= t5;
    t10      = t5 & t13;
    state[4] ^= t10;
    state[5] ^= t7;
    state[2] ^= state[5];
    state[5] = t5 ^ state[2];
    t5       = state[5] & t14;
    t10      = state[5] & t12;
    t12      = t7 ^ state[2];
    t4      &= t12;
    t2      &= t12;
    t3      &= state[2];
    state[2] = (state[2] & t6) ^ t4;
    t13      = state[4] ^ state[2];
    state[3] &= t7;
    state[1] ^= t7;
    state[5] ^= state[1];
    t6       = state[5] & t15;
    state[4] ^= t6;
    t0      &= state[5];
    state[5] = (state[1] & t9) ^ state[4];
    state[1] &= t8;
    t6       = state[1] ^ state[5];
    t0      ^= state[1];
    state[1] = t3 ^ t0;
    t15      = state[1] ^ state[3];
    t2      ^= state[1];
    state[0] = t2 ^ state[5];
    state[3] = t2 ^ t13;
    state[1] = state[3] ^ state[5];
    t0      ^= state[6];
    state[5] = t7 & state[7];
    t14      = t4 ^ state[5];
    state[6] = t1 ^ t14 ^ t5 ^ state[4];
    state[2] = t17 ^ state[6];
    state[5] = t15 ^ state[2];
    state[2] = state[2] ^ t6 ^ t10;
    t14     ^= t11;
    t0      ^= t14;
    state[6] ^= t0;
    state[7] = t1 ^ t0;
    state[4] = t14 ^ state[3];
}

/* Endian-safe byte extraction for packing round keys into fixsliced layout. */
static void safe_uov_pack_rkey_words(uint32_t *dst_ffs, const uint32_t rk[4]) {
    uint8_t rk_le[16];
    safe_uov_le_store32(rk_le + 0,  rk[0]);
    safe_uov_le_store32(rk_le + 4,  rk[1]);
    safe_uov_le_store32(rk_le + 8,  rk[2]);
    safe_uov_le_store32(rk_le + 12, rk[3]);
    safe_uov_ffs_packing(dst_ffs, rk_le, rk_le);
    safe_pqc_zeroize(rk_le, sizeof(rk_le));
}

static uint32_t safe_uov_rot_subword_ct(uint32_t w) {
    uint8_t in[4];
    uint8_t out[4];
    uint32_t res;
    in[0] = (uint8_t)(w & UINT32_C(0xFF));
    in[1] = (uint8_t)((w >> 8) & UINT32_C(0xFF));
    in[2] = (uint8_t)((w >> 16) & UINT32_C(0xFF));
    in[3] = (uint8_t)((w >> 24) & UINT32_C(0xFF));
    safe_uov_gf256_inv_batch(out, in, 4U);
    {
        unsigned k;
        for (k = 0U; k < 4U; k++) {
            uint8_t inv = out[k];
            out[k] = (uint8_t)(inv
                             ^ safe_uov_rotl8(inv, 1U)
                             ^ safe_uov_rotl8(inv, 2U)
                             ^ safe_uov_rotl8(inv, 3U)
                             ^ safe_uov_rotl8(inv, 4U)
                             ^ UINT8_C(0x63));
        }
    }
    /* Matches upstream RotWord + SubWord placement: (S[b0]<<24) | (S[b3]<<16) | (S[b2]<<8) | S[b1]. */
    res = ((uint32_t)out[0] << 24)
        | ((uint32_t)out[3] << 16)
        | ((uint32_t)out[2] << 8)
        | ((uint32_t)out[1]);
    safe_pqc_zeroize(in, sizeof(in));
    safe_pqc_zeroize(out, sizeof(out));
    return res;
}

static void safe_uov_inv_shiftrows_rkey(uint32_t *rk, unsigned round_mod4) {
    uint32_t t0 = rk[0];
    uint32_t t1 = rk[1];
    uint32_t t2 = rk[2];
    if (round_mod4 == 1U) {
        rk[0] = (rk[0] & UINT32_C(0x000000FF)) | (rk[3] & UINT32_C(0x0000FF00))
              | (rk[2] & UINT32_C(0x00FF0000)) | (rk[1] & UINT32_C(0xFF000000));
        rk[1] = (rk[1] & UINT32_C(0x000000FF)) | (t0    & UINT32_C(0x0000FF00))
              | (rk[3] & UINT32_C(0x00FF0000)) | (rk[2] & UINT32_C(0xFF000000));
        rk[2] = (rk[2] & UINT32_C(0x000000FF)) | (t1    & UINT32_C(0x0000FF00))
              | (t0    & UINT32_C(0x00FF0000)) | (rk[3] & UINT32_C(0xFF000000));
        rk[3] = (rk[3] & UINT32_C(0x000000FF)) | (t2    & UINT32_C(0x0000FF00))
              | (t1    & UINT32_C(0x00FF0000)) | (t0    & UINT32_C(0xFF000000));
    } else if (round_mod4 == 2U) {
        SAFE_UOV_SWAPMOVE(rk[2], rk[0], UINT32_C(0xFF00FF00), 0U);
        SAFE_UOV_SWAPMOVE(rk[3], rk[1], UINT32_C(0xFF00FF00), 0U);
    } else if (round_mod4 == 3U) {
        rk[0] = (rk[0] & UINT32_C(0x000000FF)) | (rk[1] & UINT32_C(0x0000FF00))
              | (rk[2] & UINT32_C(0x00FF0000)) | (rk[3] & UINT32_C(0xFF000000));
        rk[1] = (rk[1] & UINT32_C(0x000000FF)) | (rk[2] & UINT32_C(0x0000FF00))
              | (rk[3] & UINT32_C(0x00FF0000)) | (t0    & UINT32_C(0xFF000000));
        rk[2] = (rk[2] & UINT32_C(0x000000FF)) | (rk[3] & UINT32_C(0x0000FF00))
              | (t0    & UINT32_C(0x00FF0000)) | (t1    & UINT32_C(0xFF000000));
        rk[3] = (rk[3] & UINT32_C(0x000000FF)) | (t0    & UINT32_C(0x0000FF00))
              | (t1    & UINT32_C(0x00FF0000)) | (t2    & UINT32_C(0xFF000000));
    }
}

static const uint8_t safe_uov_aes_rcon[11] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36
};

void safe_uov_aes128_4r_keyschedule_ffs_ct(uint32_t *rkeys_ffs, const uint8_t *key) {
    uint32_t rkeys[20];
    unsigned rnd;

    if (rkeys_ffs == NULL || key == NULL) {
        return;
    }

    rkeys[0] = safe_uov_le_load32(key);
    rkeys[1] = safe_uov_le_load32(key + 4);
    rkeys[2] = safe_uov_le_load32(key + 8);
    rkeys[3] = safe_uov_le_load32(key + 12);

    for (rnd = 1U; rnd <= 4U; rnd++) {
        unsigned off = rnd << 2;
        rkeys[off]     = rkeys[off - 4U] ^ (uint32_t)safe_uov_aes_rcon[rnd]
                       ^ safe_uov_rot_subword_ct(rkeys[off - 1U]);
        rkeys[off + 1U] = rkeys[off]      ^ rkeys[off - 3U];
        rkeys[off + 2U] = rkeys[off + 1U] ^ rkeys[off - 2U];
        rkeys[off + 3U] = rkeys[off + 2U] ^ rkeys[off - 1U];
    }

    for (rnd = 1U; rnd <= 4U; rnd++) {
        safe_uov_inv_shiftrows_rkey(rkeys + (rnd << 2), rnd & 3U);
    }

    safe_uov_pack_rkey_words(rkeys_ffs, rkeys);
    for (rnd = 1U; rnd <= 4U; rnd++) {
        uint32_t *dst = rkeys_ffs + (rnd << 3);
        safe_uov_pack_rkey_words(dst, rkeys + (rnd << 2));
        dst[1] ^= UINT32_C(0xFFFFFFFF);
        dst[2] ^= UINT32_C(0xFFFFFFFF);
        dst[6] ^= UINT32_C(0xFFFFFFFF);
        dst[7] ^= UINT32_C(0xFFFFFFFF);
    }

    safe_pqc_zeroize(rkeys, sizeof(rkeys));
}

void safe_uov_aes128_keyschedule_ffs_ct(uint32_t *rkeys_ffs, const uint8_t *key) {
    uint32_t rkeys[44];
    unsigned rnd;

    if (rkeys_ffs == NULL || key == NULL) {
        return;
    }

    rkeys[0] = safe_uov_le_load32(key);
    rkeys[1] = safe_uov_le_load32(key + 4);
    rkeys[2] = safe_uov_le_load32(key + 8);
    rkeys[3] = safe_uov_le_load32(key + 12);

    for (rnd = 1U; rnd <= 10U; rnd++) {
        unsigned off = rnd << 2;
        rkeys[off]     = rkeys[off - 4U] ^ (uint32_t)safe_uov_aes_rcon[rnd]
                       ^ safe_uov_rot_subword_ct(rkeys[off - 1U]);
        rkeys[off + 1U] = rkeys[off]      ^ rkeys[off - 3U];
        rkeys[off + 2U] = rkeys[off + 1U] ^ rkeys[off - 2U];
        rkeys[off + 3U] = rkeys[off + 2U] ^ rkeys[off - 1U];
    }

    for (rnd = 1U; rnd <= 9U; rnd++) {
        safe_uov_inv_shiftrows_rkey(rkeys + (rnd << 2), rnd & 3U);
    }

    safe_uov_pack_rkey_words(rkeys_ffs, rkeys);
    for (rnd = 1U; rnd <= 10U; rnd++) {
        uint32_t *dst = rkeys_ffs + (rnd << 3);
        safe_uov_pack_rkey_words(dst, rkeys + (rnd << 2));
        dst[1] ^= UINT32_C(0xFFFFFFFF);
        dst[2] ^= UINT32_C(0xFFFFFFFF);
        dst[6] ^= UINT32_C(0xFFFFFFFF);
        dst[7] ^= UINT32_C(0xFFFFFFFF);
    }

    safe_pqc_zeroize(rkeys, sizeof(rkeys));
}

#define SAFE_UOV_BYTE_ROR6(x) ((((x) >> 6) & UINT32_C(0x03030303)) | (((x) & UINT32_C(0x3F3F3F3F)) << 2))
#define SAFE_UOV_BYTE_ROR4(x) ((((x) >> 4) & UINT32_C(0x0F0F0F0F)) | (((x) & UINT32_C(0x0F0F0F0F)) << 4))
#define SAFE_UOV_BYTE_ROR2(x) ((((x) >> 2) & UINT32_C(0x3F3F3F3F)) | (((x) & UINT32_C(0x03030303)) << 6))

static void safe_uov_ffs_ark(uint32_t *state, const uint32_t *rkey) {
    unsigned i;
    for (i = 0U; i < 8U; i++) {
        state[i] ^= rkey[i];
    }
}

static void safe_uov_ffs_mixcolumns_0(uint32_t *state) {
    uint32_t t0, t1, t2, t3, t4;
    t3 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[0]), 8U);
    t0 = state[0] ^ t3;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[7]), 8U);
    t2 = state[7] ^ t1;
    state[7] = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U) ^ t1 ^ t0;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[6]), 8U);
    t4 = t1 ^ state[6];
    state[6] = t2 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[5]), 8U);
    t2 = t1 ^ state[5];
    state[5] = t4 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[4]), 8U);
    t4 = t1 ^ state[4];
    state[4] = t2 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[3]), 8U);
    t2 = t1 ^ state[3];
    state[3] = t4 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[2]), 8U);
    t4 = t1 ^ state[2];
    state[2] = t2 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR6(state[1]), 8U);
    t2 = t1 ^ state[1];
    state[1] = t4 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    state[0] = t2 ^ t3 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t0), 16U);
}

static void safe_uov_ffs_mixcolumns_1(uint32_t *state) {
    uint32_t t0, t1, t2;
    t0 = state[0] ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(state[0]), 8U);
    t1 = state[7] ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(state[7]), 8U);
    t2 = state[6];
    state[6] = t1 ^ t0;
    state[7] ^= state[6] ^ SAFE_UOV_ROR32(t1, 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[6] ^= t1;
    t1 ^= t2;
    state[6] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[5];
    state[5] = t1;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[5] ^= t1;
    t1 ^= t2;
    state[5] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[4];
    state[4] = t1 ^ t0;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[4] ^= t1;
    t1 ^= t2;
    state[4] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[3];
    state[3] = t1 ^ t0;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[3] ^= t1;
    t1 ^= t2;
    state[3] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[2];
    state[2] = t1;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[2] ^= t1;
    t1 ^= t2;
    state[2] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[1];
    state[1] = t1;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[1] ^= t1;
    t1 ^= t2;
    state[1] ^= SAFE_UOV_ROR32(t1, 16U);
    t2 = state[0];
    state[0] = t1;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 8U);
    state[0] ^= t1;
    t1 ^= t2;
    state[0] ^= SAFE_UOV_ROR32(t1, 16U);
}

static void safe_uov_ffs_mixcolumns_2(uint32_t *state) {
    uint32_t t0, t1, t2, t3, t4;
    t3 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[0]), 8U);
    t0 = state[0] ^ t3;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[7]), 8U);
    t2 = state[7] ^ t1;
    state[7] = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U) ^ t1 ^ t0;
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[6]), 8U);
    t4 = t1 ^ state[6];
    state[6] = t2 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[5]), 8U);
    t2 = t1 ^ state[5];
    state[5] = t4 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[4]), 8U);
    t4 = t1 ^ state[4];
    state[4] = t2 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[3]), 8U);
    t2 = t1 ^ state[3];
    state[3] = t4 ^ t0 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[2]), 8U);
    t4 = t1 ^ state[2];
    state[2] = t2 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t4), 16U);
    t1 = SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR2(state[1]), 8U);
    t2 = t1 ^ state[1];
    state[1] = t4 ^ t1 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t2), 16U);
    state[0] = t2 ^ t3 ^ SAFE_UOV_ROR32(SAFE_UOV_BYTE_ROR4(t0), 16U);
}

void safe_uov_aes128_4r_encrypt_ffs_ct(
    uint8_t *ctext0,
    uint8_t *ctext1,
    const uint8_t *ptext0,
    const uint8_t *ptext1,
    const uint32_t *rkeys_ffs
) {
    uint32_t state[8];
    if (!ctext0 || !ctext1 || !ptext0 || !ptext1 || !rkeys_ffs) {
        return;
    }
    safe_uov_ffs_packing(state, ptext0, ptext1);
    safe_uov_ffs_ark(state, rkeys_ffs);
    safe_uov_ffs_sbox(state);
    safe_uov_ffs_mixcolumns_0(state);
    safe_uov_ffs_ark(state, rkeys_ffs + 8);
    safe_uov_ffs_sbox(state);
    safe_uov_ffs_mixcolumns_1(state);
    safe_uov_ffs_ark(state, rkeys_ffs + 16);
    safe_uov_ffs_sbox(state);
    safe_uov_ffs_mixcolumns_2(state);
    safe_uov_ffs_ark(state, rkeys_ffs + 24);
    safe_uov_ffs_sbox(state);
    safe_uov_ffs_ark(state, rkeys_ffs + 32);
    safe_uov_ffs_unpacking(ctext0, ctext1, state);
    safe_pqc_zeroize(state, sizeof(state));
}

/* =========================================================================
 * Portable 64-bit Endian-Invariant SWAR Vector Helpers for GF(16) & GF(256)
 * ========================================================================= */

SAFE_PQC_INLINE uint8_t safe_uov_gf16v_get(const uint8_t *a, unsigned i) {
    return (uint8_t)(((uint32_t)a[i >> 1] >> ((i & 1U) << 2)) & UINT32_C(0x0F));
}

SAFE_PQC_INLINE void safe_uov_gf16v_set(uint8_t *a, unsigned i, uint8_t v) {
    unsigned sh = (i & 1U) << 2;
    uint8_t m = (uint8_t)(UINT32_C(0x0F) << sh);
    a[i >> 1] = (uint8_t)((a[i >> 1] & (uint8_t)(~m)) | ((v & UINT8_C(0x0F)) << sh));
}

static void safe_uov_cadd_bytes_ref(uint8_t *dst, uint8_t mask_0xff, const uint8_t *src, size_t len) {
    uint32_t m32 = SAFE_PQC_BARRIER_U32((uint32_t)mask_0xff);
    uint64_t m64 = SAFE_PQC_BARRIER_U64((uint64_t)(m32 & UINT32_C(0xFF)) * UINT64_C(0x0101010101010101));
    size_t i = 0U;

    for (; i + 8U <= len; i += 8U) {
        uint64_t wd;
        uint64_t ws;
        memcpy(&wd, dst + i, 8U);
        memcpy(&ws, src + i, 8U);
        wd ^= ws & m64;
        memcpy(dst + i, &wd, 8U);
    }
    for (; i < len; i++) {
        dst[i] ^= (uint8_t)(src[i] & (uint8_t)m32);
    }
}

static uint64_t safe_uov_gf16v_mul_u64(uint64_t a, const uint64_t bm[4]) {
    uint64_t v = a;
    uint64_t r = v & bm[0];
    uint64_t msb;

    msb = v & UINT64_C(0x8888888888888888);
    v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
    r ^= v & bm[1];

    msb = v & UINT64_C(0x8888888888888888);
    v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
    r ^= v & bm[2];

    msb = v & UINT64_C(0x8888888888888888);
    v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
    r ^= v & bm[3];

    return r;
}

static void safe_uov_gf16v_mul_scalar_ref(uint8_t *a, uint8_t b, size_t len) {
    uint64_t ub = (uint64_t)b & UINT64_C(0x0F);
    uint64_t bm[4];
    size_t i = 0U;

    bm[0] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 0) & UINT64_C(1)));
    bm[1] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 1) & UINT64_C(1)));
    bm[2] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 2) & UINT64_C(1)));
    bm[3] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 3) & UINT64_C(1)));

    for (; i + 8U <= len; i += 8U) {
        uint64_t w;
        memcpy(&w, a + i, 8U);
        w = safe_uov_gf16v_mul_u64(w, bm);
        memcpy(a + i, &w, 8U);
    }
    for (; i < len; i++) {
        uint8_t lo = safe_uov_gf16_mul((uint8_t)(a[i] & 0x0FU), b);
        uint8_t hi = safe_uov_gf16_mul((uint8_t)(a[i] >> 4), b);
        a[i] = (uint8_t)(lo | (hi << 4));
    }
    safe_pqc_zeroize(bm, sizeof(bm));
}

static void safe_uov_gf16v_madd_ref(uint8_t *accu, const uint8_t *a, uint8_t b, size_t len) {
    uint64_t ub = (uint64_t)b & UINT64_C(0x0F);
    uint64_t bm[4];
    size_t i = 0U;

    bm[0] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 0) & UINT64_C(1)));
    bm[1] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 1) & UINT64_C(1)));
    bm[2] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 2) & UINT64_C(1)));
    bm[3] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> 3) & UINT64_C(1)));

    for (; i + 8U <= len; i += 8U) {
        uint64_t wa;
        uint64_t wc;
        memcpy(&wa, a + i, 8U);
        memcpy(&wc, accu + i, 8U);
        wc ^= safe_uov_gf16v_mul_u64(wa, bm);
        memcpy(accu + i, &wc, 8U);
    }
    for (; i < len; i++) {
        uint8_t lo = safe_uov_gf16_mul((uint8_t)(a[i] & 0x0FU), b);
        uint8_t hi = safe_uov_gf16_mul((uint8_t)(a[i] >> 4), b);
        accu[i] ^= (uint8_t)(lo | (hi << 4));
    }
    safe_pqc_zeroize(bm, sizeof(bm));
}

static uint64_t safe_uov_gf256v_mul_u64(uint64_t a, const uint64_t bm[8]) {
    uint64_t v = a;
    uint64_t r = v & bm[0];
    unsigned k;
    for (k = 1U; k < 8U; k++) {
        uint64_t msb = v & UINT64_C(0x8080808080808080);
        v = ((v ^ msb) << 1) ^ ((msb >> 7) * UINT64_C(0x1B));
        r ^= v & bm[k];
    }
    return r;
}

static void safe_uov_gf256v_mul_scalar_ref(uint8_t *a, uint8_t b, size_t len) {
    uint64_t ub = (uint64_t)b;
    uint64_t bm[8];
    unsigned k;
    size_t i = 0U;

    for (k = 0U; k < 8U; k++) {
        bm[k] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> k) & UINT64_C(1)));
    }
    for (; i + 8U <= len; i += 8U) {
        uint64_t w;
        memcpy(&w, a + i, 8U);
        w = safe_uov_gf256v_mul_u64(w, bm);
        memcpy(a + i, &w, 8U);
    }
    for (; i < len; i++) {
        a[i] = safe_uov_gf256_mul(a[i], b);
    }
    safe_pqc_zeroize(bm, sizeof(bm));
}

static void safe_uov_gf256v_madd_ref(uint8_t *accu, const uint8_t *a, uint8_t b, size_t len) {
    uint64_t ub = (uint64_t)b;
    uint64_t bm[8];
    unsigned k;
    size_t i = 0U;

    for (k = 0U; k < 8U; k++) {
        bm[k] = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ub >> k) & UINT64_C(1)));
    }
    for (; i + 8U <= len; i += 8U) {
        uint64_t wa;
        uint64_t wc;
        memcpy(&wa, a + i, 8U);
        memcpy(&wc, accu + i, 8U);
        wc ^= safe_uov_gf256v_mul_u64(wa, bm);
        memcpy(accu + i, &wc, 8U);
    }
    for (; i < len; i++) {
        accu[i] ^= safe_uov_gf256_mul(a[i], b);
    }
    safe_pqc_zeroize(bm, sizeof(bm));
}

/* =========================================================================
 * Portable C99 Zeroized Gaussian Elimination & Back-Substitution
 * ========================================================================= */

#define SAFE_UOV_GF16_ROW_PAD (((SAFE_UOV_MAX_O >> 1) + 32U) & ~31U)
#define SAFE_UOV_GF256_ROW_PAD ((SAFE_UOV_MAX_O + 1U + 31U) & ~31U)

unsigned safe_uov_gf16mat_gaussian_elim_ref(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t rhs[SAFE_UOV_MAX_O];
    unsigned width_o;
    unsigned width_pad;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width_o = (len + 1U) >> 1;
    width_pad = (width_o + 7U) & ~7U;
    memset(mat, 0, (size_t)len * (size_t)width_pad);
    memset(rhs, 0, sizeof(rhs));

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        for (j = 0U; j < len; j++) {
            safe_uov_gf16v_set(ai, j, safe_uov_gf16v_get(sqmat_a + (size_t)j * (size_t)width_o, i));
        }
        rhs[i] = safe_uov_gf16v_get(constant, i);
    }

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        unsigned b_start = (i >> 1) & ~7U;
        uint8_t pivot;
        uint8_t inv_p;

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t cur_p = safe_uov_gf16v_get(ai, i);
            uint8_t zmask = safe_uov_if_zero_then_0xff(cur_p);
            safe_uov_cadd_bytes_ref(ai + b_start, zmask, aj + b_start, (size_t)(width_pad - b_start));
            rhs[i] ^= (uint8_t)(zmask & rhs[j]);
        }

        pivot = safe_uov_gf16v_get(ai, i);
        r8 &= (unsigned)safe_uov_gf16_is_nonzero(pivot);
        inv_p = safe_uov_gf16_inv_ct(pivot);

        safe_uov_gf16v_mul_scalar_ref(ai + b_start, inv_p, (size_t)(width_pad - b_start));
        rhs[i] = safe_uov_gf16_mul(rhs[i], inv_p);

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t factor = safe_uov_gf16v_get(aj, i);
            safe_uov_gf16v_madd_ref(aj + b_start, ai + b_start, factor, (size_t)(width_pad - b_start));
            rhs[j] ^= safe_uov_gf16_mul(rhs[i], factor);
        }
    }

    memset(constant, 0, (size_t)width_o);
    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        memcpy(sqmat_a + (size_t)i * (size_t)width_o, ai, (size_t)width_o);
        if ((len & 1U) != 0U) {
            sqmat_a[(size_t)i * (size_t)width_o + (size_t)(width_o - 1U)] &= UINT8_C(0x0F);
        }
        safe_uov_gf16v_set(constant, i, rhs[i]);
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width_pad);
    safe_pqc_zeroize(rhs, sizeof(rhs));
    return r8;
}

void safe_uov_gf16mat_back_substitute_ref(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t col_buf[SAFE_UOV_GF16_ROW_PAD];
    unsigned width_o;
    unsigned i;
    unsigned j;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    width_o = (len + 1U) >> 1;
    memset(temp, 0, sizeof(temp));
    memset(col_buf, 0, sizeof(col_buf));
    memcpy(temp, constant, (size_t)width_o);
    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned col_bytes = ((i + 1U) >> 1);
        unsigned pad_bytes = (col_bytes + 7U) & ~7U;
        uint8_t xi = safe_uov_gf16v_get(temp, i);

        memset(col_buf, 0, (size_t)pad_bytes);
        for (j = 0U; j < i; j++) {
            uint8_t ele = safe_uov_gf16v_get(sq_row_mat_a + (size_t)j * (size_t)width_o, i);
            safe_uov_gf16v_set(col_buf, j, ele);
        }
        safe_uov_gf16v_madd_ref(temp, col_buf, xi, (size_t)pad_bytes);
    }

    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }
    memcpy(constant, temp, (size_t)width_o);

    safe_pqc_zeroize(temp, sizeof(temp));
    safe_pqc_zeroize(col_buf, sizeof(col_buf));
}

unsigned safe_uov_gf256mat_gaussian_elim_ref(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF256_ROW_PAD];
    unsigned width;
    unsigned offset;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width = (len + 1U + 7U) & ~7U;
    offset = width - (len + 1U);
    memset(mat, 0, (size_t)len * (size_t)width);

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        for (j = 0U; j < len; j++) {
            ai[offset + j] = sqmat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        ai[offset + len] = constant[i];
    }

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        unsigned idx = offset + i;
        unsigned i_start = idx & ~7U;
        uint8_t pivot;

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width;
            uint8_t zmask = safe_uov_if_zero_then_0xff(ai[idx]);
            safe_uov_cadd_bytes_ref(ai + i_start, zmask, aj + i_start, (size_t)(width - i_start));
        }

        pivot = ai[idx];
        r8 &= (unsigned)safe_uov_gf256_is_nonzero(pivot);
        pivot = safe_uov_gf256_inv_ct(pivot);
        safe_uov_gf256v_mul_scalar_ref(ai + i_start, pivot, (size_t)(width - i_start));

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width;
            safe_uov_gf256v_madd_ref(aj + i_start, ai + i_start, aj[idx], (size_t)(width - i_start));
        }
    }

    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width;
        memcpy(sqmat_a + (size_t)i * (size_t)len, ai + offset, (size_t)len);
        constant[i] = ai[offset + len];
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width);
    return r8;
}

void safe_uov_gf256mat_back_substitute_ref(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t column[SAFE_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF256_ROW_PAD];
    unsigned i;
    unsigned j;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    memset(column, 0, sizeof(column));
    memset(temp, 0, sizeof(temp));
    memcpy(temp, constant, (size_t)len);

    for (i = len - 1U; i > 0U; i--) {
        unsigned pad_len = (i + 7U) & ~7U;
        for (j = 0U; j < i; j++) {
            column[j] = sq_row_mat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        column[i] = 0U;
        safe_uov_gf256v_madd_ref(temp, column, temp[i], (size_t)pad_len);
    }

    memcpy(constant, temp, (size_t)len);
    safe_pqc_zeroize(column, sizeof(column));
    safe_pqc_zeroize(temp, sizeof(temp));
}

/* =========================================================================
 * Register-Only SIMD Split-Nibble Multiplication & Hardened Solvers
 * ========================================================================= */

#if defined(SAFE_UOV_HAVE_SSSE3) || defined(SAFE_UOV_HAVE_NEON)

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_simd_gf16_log[32] = {
    0xd0, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a,
    0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c,
    0xd0, 0x00, 0x01, 0x04, 0x02, 0x08, 0x05, 0x0a,
    0x03, 0x0e, 0x09, 0x07, 0x06, 0x0d, 0x0b, 0x0c
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_simd_gf16_alog[32] = {
    0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b,
    0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00,
    0x01, 0x02, 0x04, 0x08, 0x03, 0x06, 0x0c, 0x0b,
    0x05, 0x0a, 0x07, 0x0e, 0x0f, 0x0d, 0x09, 0x00
};

SAFE_PQC_ALIGN64 static const uint8_t safe_uov_gf256_mulbase[8][32] = {
    {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f,
     0x00,0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80,0x90,0xa0,0xb0,0xc0,0xd0,0xe0,0xf0},
    {0x00,0x02,0x04,0x06,0x08,0x0a,0x0c,0x0e,0x10,0x12,0x14,0x16,0x18,0x1a,0x1c,0x1e,
     0x00,0x20,0x40,0x60,0x80,0xa0,0xc0,0xe0,0x1b,0x3b,0x5b,0x7b,0x9b,0xbb,0xdb,0xfb},
    {0x00,0x04,0x08,0x0c,0x10,0x14,0x18,0x1c,0x20,0x24,0x28,0x2c,0x30,0x34,0x38,0x3c,
     0x00,0x40,0x80,0xc0,0x1b,0x5b,0x9b,0xdb,0x36,0x76,0xb6,0xf6,0x2d,0x6d,0xad,0xed},
    {0x00,0x08,0x10,0x18,0x20,0x28,0x30,0x38,0x40,0x48,0x50,0x58,0x60,0x68,0x70,0x78,
     0x00,0x80,0x1b,0x9b,0x36,0xb6,0x2d,0xad,0x6c,0xec,0x77,0xf7,0x5a,0xda,0x41,0xc1},
    {0x00,0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80,0x90,0xa0,0xb0,0xc0,0xd0,0xe0,0xf0,
     0x00,0x1b,0x36,0x2d,0x6c,0x77,0x5a,0x41,0xd8,0xc3,0xee,0xf5,0xb4,0xaf,0x82,0x99},
    {0x00,0x20,0x40,0x60,0x80,0xa0,0xc0,0xe0,0x1b,0x3b,0x5b,0x7b,0x9b,0xbb,0xdb,0xfb,
     0x00,0x36,0x6c,0x5a,0xd8,0xee,0xb4,0x82,0xab,0x9d,0xc7,0xf1,0x73,0x45,0x1f,0x29},
    {0x00,0x40,0x80,0xc0,0x1b,0x5b,0x9b,0xdb,0x36,0x76,0xb6,0xf6,0x2d,0x6d,0xad,0xed,
     0x00,0x6c,0xd8,0xb4,0xab,0xc7,0x73,0x1f,0x4d,0x21,0x95,0xf9,0xe6,0x8a,0x3e,0x52},
    {0x00,0x80,0x1b,0x9b,0x36,0xb6,0x2d,0xad,0x6c,0xec,0x77,0xf7,0x5a,0xda,0x41,0xc1,
     0x00,0xd8,0xab,0x73,0x4d,0x95,0xe6,0x3e,0x9a,0x42,0x31,0xe9,0xd7,0x0f,0x7c,0xa4}
};

#endif

#if defined(SAFE_UOV_HAVE_AVX2)

SAFE_PQC_INLINE void safe_uov_gf16_multab_ymm(uint8_t b, __m256i *ml, __m256i *mh) {
    const __m256i logt = _mm256_load_si256((const __m256i *)(const void *)safe_uov_simd_gf16_log);
    const __m256i alog = _mm256_load_si256((const __m256i *)(const void *)safe_uov_simd_gf16_alog);
    __m256i bb = _mm256_set1_epi8((char)(b & 0x0FU));
    __m256i idx = _mm256_add_epi8(logt, _mm256_shuffle_epi8(logt, bb));
    idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
    *ml = _mm256_shuffle_epi8(alog, idx);
    *mh = _mm256_slli_epi16(*ml, 4);
}

SAFE_PQC_INLINE void safe_uov_gf256_multab_ymm(uint8_t b, __m256i *ml, __m256i *mh) {
    __m256i bx = _mm256_set1_epi8((char)b);
    __m256i one = _mm256_set1_epi8(1);
    __m256i tab = _mm256_and_si256(
        _mm256_load_si256((const __m256i *)(const void *)safe_uov_gf256_mulbase[0]),
        _mm256_cmpeq_epi8(_mm256_and_si256(bx, one), one)
    );
    unsigned i;
    for (i = 1U; i < 8U; i++) {
        __m256i bit_m = _mm256_set1_epi8((char)(1U << i));
        __m256i cond = _mm256_cmpeq_epi8(_mm256_and_si256(bx, bit_m), bit_m);
        tab = _mm256_xor_si256(tab, _mm256_and_si256(_mm256_load_si256((const __m256i *)(const void *)safe_uov_gf256_mulbase[i]), cond));
    }
    *ml = _mm256_permute2x128_si256(tab, tab, 0x00);
    *mh = _mm256_permute2x128_si256(tab, tab, 0x11);
}

SAFE_PQC_INLINE __m256i safe_uov_linmap_ymm(__m256i ml, __m256i mh, __m256i v, __m256i m0f) {
    __m256i lo = _mm256_and_si256(v, m0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(ml, lo), _mm256_shuffle_epi8(mh, hi));
}

SAFE_PQC_INLINE uint8_t safe_uov_gf16_inv_avx2(uint8_t a) {
    const __m128i tab = _mm_setr_epi8(
        0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8
    );
    __m128i idx = _mm_set1_epi8((char)(a & 0x0FU));
    return (uint8_t)((uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(tab, idx)) & 0x0FU);
}

static unsigned safe_uov_gf16mat_gaussian_elim_avx2(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t rhs[SAFE_UOV_MAX_O];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    unsigned width_o;
    unsigned width_pad;
    unsigned n_ymm;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width_o = (len + 1U) >> 1;
    width_pad = (width_o + 31U) & ~31U;
    n_ymm = width_pad >> 5;
    memset(mat, 0, (size_t)len * (size_t)width_pad);
    memset(rhs, 0, sizeof(rhs));

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        for (j = 0U; j < len; j++) {
            safe_uov_gf16v_set(ai, j, safe_uov_gf16v_get(sqmat_a + (size_t)j * (size_t)width_o, i));
        }
        rhs[i] = safe_uov_gf16v_get(constant, i);
    }

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        unsigned k_start = (i >> 1) >> 5;
        uint8_t pivot;
        uint8_t inv_p;
        __m256i ml;
        __m256i mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t zmask = safe_uov_if_zero_then_0xff(safe_uov_gf16v_get(ai, i));
            __m256i vm = _mm256_set1_epi8((char)zmask);
            for (k = k_start; k < n_ymm; k++) {
                __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(ai + 32U * k));
                __m256i rj = _mm256_load_si256((const __m256i *)(const void *)(aj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(ai + 32U * k), _mm256_xor_si256(ri, _mm256_and_si256(vm, rj)));
            }
            rhs[i] ^= (uint8_t)(zmask & rhs[j]);
        }

        pivot = safe_uov_gf16v_get(ai, i);
        r8 &= (unsigned)safe_uov_gf16_is_nonzero(pivot);
        inv_p = safe_uov_gf16_inv_avx2(pivot);
        safe_uov_gf16_multab_ymm(inv_p, &ml, &mh);
        for (k = k_start; k < n_ymm; k++) {
            __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(ai + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(ai + 32U * k), safe_uov_linmap_ymm(ml, mh, ri, m0f));
        }
        rhs[i] = (uint8_t)((uint32_t)_mm_cvtsi128_si32(
            _mm_shuffle_epi8(_mm256_castsi256_si128(ml), _mm_cvtsi32_si128((int)rhs[i]))
        ) & 0x0FU);

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t factor = safe_uov_gf16v_get(aj, i);
            safe_uov_gf16_multab_ymm(factor, &ml, &mh);
            for (k = k_start; k < n_ymm; k++) {
                __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(ai + 32U * k));
                __m256i rj = _mm256_load_si256((const __m256i *)(const void *)(aj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(aj + 32U * k), _mm256_xor_si256(rj, safe_uov_linmap_ymm(ml, mh, ri, m0f)));
            }
            rhs[j] ^= (uint8_t)((uint32_t)_mm_cvtsi128_si32(
                _mm_shuffle_epi8(_mm256_castsi256_si128(ml), _mm_cvtsi32_si128((int)rhs[i]))
            ) & 0x0FU);
        }
    }

    memset(constant, 0, (size_t)width_o);
    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        memcpy(sqmat_a + (size_t)i * (size_t)width_o, ai, (size_t)width_o);
        if ((len & 1U) != 0U) {
            sqmat_a[(size_t)i * (size_t)width_o + (size_t)(width_o - 1U)] &= UINT8_C(0x0F);
        }
        safe_uov_gf16v_set(constant, i, rhs[i]);
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width_pad);
    safe_pqc_zeroize(rhs, sizeof(rhs));
    return r8;
}

static void safe_uov_gf16mat_back_substitute_avx2(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t col_buf[SAFE_UOV_GF16_ROW_PAD];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    unsigned width_o;
    unsigned i;
    unsigned j;
    unsigned k;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    width_o = (len + 1U) >> 1;
    memset(temp, 0, sizeof(temp));
    memset(col_buf, 0, sizeof(col_buf));
    memcpy(temp, constant, (size_t)width_o);
    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned col_bytes = (i + 1U) >> 1;
        unsigned n_ymm = ((col_bytes + 31U) & ~31U) >> 5;
        uint8_t xi = safe_uov_gf16v_get(temp, i);
        __m256i ml;
        __m256i mh;

        memset(col_buf, 0, (size_t)(n_ymm << 5));
        for (j = 0U; j < i; j++) {
            uint8_t ele = safe_uov_gf16v_get(sq_row_mat_a + (size_t)j * (size_t)width_o, i);
            safe_uov_gf16v_set(col_buf, j, ele);
        }
        safe_uov_gf16_multab_ymm(xi, &ml, &mh);
        for (k = 0U; k < n_ymm; k++) {
            __m256i tv = _mm256_load_si256((const __m256i *)(const void *)(temp + 32U * k));
            __m256i cv = _mm256_load_si256((const __m256i *)(const void *)(col_buf + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(temp + 32U * k), _mm256_xor_si256(tv, safe_uov_linmap_ymm(ml, mh, cv, m0f)));
        }
    }

    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }
    safe_uov_store_ymm_tail(constant, (size_t)((width_o <= 32U) ? width_o : 32U),
                            _mm256_load_si256((const __m256i *)(const void *)temp));
    if (width_o > 32U) {
        memcpy(constant + 32U, temp + 32U, (size_t)(width_o - 32U));
    }

    safe_pqc_zeroize(temp, sizeof(temp));
    safe_pqc_zeroize(col_buf, sizeof(col_buf));
}

static unsigned safe_uov_gf256mat_gaussian_elim_avx2(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF256_ROW_PAD];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    unsigned width;
    unsigned offset;
    unsigned n_ymm;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width = (len + 1U + 31U) & ~31U;
    offset = width - (len + 1U);
    n_ymm = width >> 5;
    memset(mat, 0, (size_t)len * (size_t)width);

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        for (j = 0U; j < len; j++) {
            ai[offset + j] = sqmat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        ai[offset + len] = constant[i];
    }

    for (i = 0U; i < len; i++) {
        uint8_t *mi = mat + (size_t)i * (size_t)width;
        unsigned idx = offset + i;
        unsigned k_start = idx >> 5;
        uint8_t pivot;
        uint8_t inv_p;
        __m256i ml;
        __m256i mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            uint8_t zmask = safe_uov_if_zero_then_0xff(mi[idx]);
            __m256i vm = _mm256_set1_epi8((char)zmask);
            for (k = k_start; k < n_ymm; k++) {
                __m256i pi = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
                __m256i pj = _mm256_load_si256((const __m256i *)(const void *)(mj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(mi + 32U * k), _mm256_xor_si256(pi, _mm256_and_si256(vm, pj)));
            }
        }

        pivot = mi[idx];
        r8 &= (unsigned)safe_uov_gf256_is_nonzero(pivot);
        inv_p = safe_uov_gf256_inv_simd(pivot);
        safe_uov_gf256_multab_ymm(inv_p, &ml, &mh);

        for (k = k_start; k < n_ymm; k++) {
            __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(mi + 32U * k), safe_uov_linmap_ymm(ml, mh, ri, m0f));
        }

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            uint8_t factor = mj[idx];
            safe_uov_gf256_multab_ymm(factor, &ml, &mh);
            for (k = k_start; k < n_ymm; k++) {
                __m256i ri = _mm256_load_si256((const __m256i *)(const void *)(mi + 32U * k));
                __m256i rj = _mm256_load_si256((const __m256i *)(const void *)(mj + 32U * k));
                _mm256_store_si256((__m256i *)(void *)(mj + 32U * k), _mm256_xor_si256(rj, safe_uov_linmap_ymm(ml, mh, ri, m0f)));
            }
        }
    }

    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width;
        memcpy(sqmat_a + (size_t)i * (size_t)len, ai + offset, (size_t)len);
        constant[i] = ai[offset + len];
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width);
    return r8;
}

static void safe_uov_gf256mat_back_substitute_avx2(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t column[SAFE_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF256_ROW_PAD];
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    unsigned full32;
    unsigned rem32;
    unsigned i;
    unsigned j;
    unsigned k;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    memset(column, 0, sizeof(column));
    memset(temp, 0, sizeof(temp));

    full32 = len >> 5;
    rem32 = len & 31U;
    for (k = 0U; k < full32; k++) {
        _mm256_store_si256((__m256i *)(void *)(temp + 32U * k), _mm256_loadu_si256((const __m256i *)(const void *)(constant + 32U * k)));
    }
    if (rem32 != 0U) {
        _mm256_store_si256((__m256i *)(void *)(temp + 32U * full32), safe_uov_load_ymm_tail(constant + 32U * full32, (size_t)rem32));
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned n_ymm = ((i + 31U) & ~31U) >> 5;
        __m256i ml;
        __m256i mh;
        for (j = 0U; j < i; j++) {
            column[j] = sq_row_mat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        column[i] = 0U;
        safe_uov_gf256_multab_ymm(temp[i], &ml, &mh);
        for (k = 0U; k < n_ymm; k++) {
            __m256i tv = _mm256_load_si256((const __m256i *)(const void *)(temp + 32U * k));
            __m256i cv = _mm256_load_si256((const __m256i *)(const void *)(column + 32U * k));
            _mm256_store_si256((__m256i *)(void *)(temp + 32U * k), _mm256_xor_si256(tv, safe_uov_linmap_ymm(ml, mh, cv, m0f)));
        }
    }

    for (k = 0U; k < full32; k++) {
        _mm256_storeu_si256((__m256i *)(void *)(constant + 32U * k), _mm256_load_si256((const __m256i *)(const void *)(temp + 32U * k)));
    }
    if (rem32 != 0U) {
        safe_uov_store_ymm_tail(constant + 32U * full32, (size_t)rem32, _mm256_load_si256((const __m256i *)(const void *)(temp + 32U * full32)));
    }

    safe_pqc_zeroize(column, sizeof(column));
    safe_pqc_zeroize(temp, sizeof(temp));
}

#elif defined(SAFE_UOV_HAVE_SSSE3)

SAFE_PQC_INLINE void safe_uov_gf16_multab_xmm(uint8_t b, __m128i *ml, __m128i *mh) {
    const __m128i logt = _mm_load_si128((const __m128i *)(const void *)safe_uov_simd_gf16_log);
    const __m128i alog = _mm_load_si128((const __m128i *)(const void *)safe_uov_simd_gf16_alog);
    __m128i bb = _mm_set1_epi8((char)(b & 0x0FU));
    __m128i idx = _mm_add_epi8(logt, _mm_shuffle_epi8(logt, bb));
    idx = _mm_min_epu8(idx, _mm_sub_epi8(idx, _mm_set1_epi8(15)));
    *ml = _mm_shuffle_epi8(alog, idx);
    *mh = _mm_slli_epi16(*ml, 4);
}

SAFE_PQC_INLINE void safe_uov_gf256_multab_xmm(uint8_t b, __m128i *ml, __m128i *mh) {
    __m128i bx = _mm_set1_epi8((char)b);
    __m128i one = _mm_set1_epi8(1);
    __m128i cond0 = _mm_cmpeq_epi8(_mm_and_si128(bx, one), one);
    __m128i rl = _mm_and_si128(_mm_load_si128((const __m128i *)(const void *)safe_uov_gf256_mulbase[0]), cond0);
    __m128i rh = _mm_and_si128(_mm_load_si128((const __m128i *)(const void *)(safe_uov_gf256_mulbase[0] + 16)), cond0);
    unsigned i;
    for (i = 1U; i < 8U; i++) {
        __m128i bit_m = _mm_set1_epi8((char)(1U << i));
        __m128i cond = _mm_cmpeq_epi8(_mm_and_si128(bx, bit_m), bit_m);
        rl = _mm_xor_si128(rl, _mm_and_si128(_mm_load_si128((const __m128i *)(const void *)safe_uov_gf256_mulbase[i]), cond));
        rh = _mm_xor_si128(rh, _mm_and_si128(_mm_load_si128((const __m128i *)(const void *)(safe_uov_gf256_mulbase[i] + 16)), cond));
    }
    *ml = rl;
    *mh = rh;
}

SAFE_PQC_INLINE __m128i safe_uov_linmap_xmm(__m128i ml, __m128i mh, __m128i v, __m128i m0f) {
    __m128i lo = _mm_and_si128(v, m0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
    return _mm_xor_si128(_mm_shuffle_epi8(ml, lo), _mm_shuffle_epi8(mh, hi));
}

static unsigned safe_uov_gf16mat_gaussian_elim_ssse3(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t rhs[SAFE_UOV_MAX_O];
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i inv_tab = _mm_setr_epi8(0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8);
    unsigned width_o;
    unsigned width_pad;
    unsigned n_xmm;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width_o = (len + 1U) >> 1;
    width_pad = (width_o + 15U) & ~15U;
    n_xmm = width_pad >> 4;
    memset(mat, 0, (size_t)len * (size_t)width_pad);
    memset(rhs, 0, sizeof(rhs));

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        for (j = 0U; j < len; j++) {
            safe_uov_gf16v_set(ai, j, safe_uov_gf16v_get(sqmat_a + (size_t)j * (size_t)width_o, i));
        }
        rhs[i] = safe_uov_gf16v_get(constant, i);
    }

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        unsigned k_start = (i >> 1) >> 4;
        uint8_t pivot;
        uint8_t inv_p;
        __m128i ml;
        __m128i mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t zmask = safe_uov_if_zero_then_0xff(safe_uov_gf16v_get(ai, i));
            __m128i vm = _mm_set1_epi8((char)zmask);
            for (k = k_start; k < n_xmm; k++) {
                __m128i ri = _mm_load_si128((const __m128i *)(const void *)(ai + 16U * k));
                __m128i rj = _mm_load_si128((const __m128i *)(const void *)(aj + 16U * k));
                _mm_store_si128((__m128i *)(void *)(ai + 16U * k), _mm_xor_si128(ri, _mm_and_si128(vm, rj)));
            }
            rhs[i] ^= (uint8_t)(zmask & rhs[j]);
        }

        pivot = safe_uov_gf16v_get(ai, i);
        r8 &= (unsigned)safe_uov_gf16_is_nonzero(pivot);
        inv_p = (uint8_t)((uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(inv_tab, _mm_set1_epi8((char)pivot))) & 0x0FU);
        safe_uov_gf16_multab_xmm(inv_p, &ml, &mh);
        for (k = k_start; k < n_xmm; k++) {
            __m128i ri = _mm_load_si128((const __m128i *)(const void *)(ai + 16U * k));
            _mm_store_si128((__m128i *)(void *)(ai + 16U * k), safe_uov_linmap_xmm(ml, mh, ri, m0f));
        }
        rhs[i] = (uint8_t)((uint32_t)_mm_cvtsi128_si32(
            _mm_shuffle_epi8(ml, _mm_cvtsi32_si128((int)rhs[i]))
        ) & 0x0FU);

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t factor = safe_uov_gf16v_get(aj, i);
            safe_uov_gf16_multab_xmm(factor, &ml, &mh);
            for (k = k_start; k < n_xmm; k++) {
                __m128i ri = _mm_load_si128((const __m128i *)(const void *)(ai + 16U * k));
                __m128i rj = _mm_load_si128((const __m128i *)(const void *)(aj + 16U * k));
                _mm_store_si128((__m128i *)(void *)(aj + 16U * k), _mm_xor_si128(rj, safe_uov_linmap_xmm(ml, mh, ri, m0f)));
            }
            rhs[j] ^= (uint8_t)((uint32_t)_mm_cvtsi128_si32(
                _mm_shuffle_epi8(ml, _mm_cvtsi32_si128((int)rhs[i]))
            ) & 0x0FU);
        }
    }

    memset(constant, 0, (size_t)width_o);
    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        memcpy(sqmat_a + (size_t)i * (size_t)width_o, ai, (size_t)width_o);
        if ((len & 1U) != 0U) {
            sqmat_a[(size_t)i * (size_t)width_o + (size_t)(width_o - 1U)] &= UINT8_C(0x0F);
        }
        safe_uov_gf16v_set(constant, i, rhs[i]);
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width_pad);
    safe_pqc_zeroize(rhs, sizeof(rhs));
    return r8;
}

static unsigned safe_uov_gf256mat_gaussian_elim_ssse3(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF256_ROW_PAD];
    const __m128i m0f = _mm_set1_epi8(0x0F);
    unsigned width;
    unsigned offset;
    unsigned n_xmm;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width = (len + 1U + 15U) & ~15U;
    offset = width - (len + 1U);
    n_xmm = width >> 4;
    memset(mat, 0, (size_t)len * (size_t)width);

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        for (j = 0U; j < len; j++) {
            ai[offset + j] = sqmat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        ai[offset + len] = constant[i];
    }

    for (i = 0U; i < len; i++) {
        uint8_t *mi = mat + (size_t)i * (size_t)width;
        unsigned idx = offset + i;
        unsigned k_start = idx >> 4;
        uint8_t pivot;
        uint8_t inv_p;
        __m128i ml;
        __m128i mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            uint8_t zmask = safe_uov_if_zero_then_0xff(mi[idx]);
            __m128i vm = _mm_set1_epi8((char)zmask);
            for (k = k_start; k < n_xmm; k++) {
                __m128i pi = _mm_load_si128((const __m128i *)(const void *)(mi + 16U * k));
                __m128i pj = _mm_load_si128((const __m128i *)(const void *)(mj + 16U * k));
                _mm_store_si128((__m128i *)(void *)(mi + 16U * k), _mm_xor_si128(pi, _mm_and_si128(vm, pj)));
            }
        }

        pivot = mi[idx];
        r8 &= (unsigned)safe_uov_gf256_is_nonzero(pivot);
        inv_p = safe_uov_gf256_inv_simd(pivot);
        safe_uov_gf256_multab_xmm(inv_p, &ml, &mh);
        for (k = k_start; k < n_xmm; k++) {
            __m128i ri = _mm_load_si128((const __m128i *)(const void *)(mi + 16U * k));
            _mm_store_si128((__m128i *)(void *)(mi + 16U * k), safe_uov_linmap_xmm(ml, mh, ri, m0f));
        }

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            safe_uov_gf256_multab_xmm(mj[idx], &ml, &mh);
            for (k = k_start; k < n_xmm; k++) {
                __m128i ri = _mm_load_si128((const __m128i *)(const void *)(mi + 16U * k));
                __m128i rj = _mm_load_si128((const __m128i *)(const void *)(mj + 16U * k));
                _mm_store_si128((__m128i *)(void *)(mj + 16U * k), _mm_xor_si128(rj, safe_uov_linmap_xmm(ml, mh, ri, m0f)));
            }
        }
    }

    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width;
        memcpy(sqmat_a + (size_t)i * (size_t)len, ai + offset, (size_t)len);
        constant[i] = ai[offset + len];
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width);
    return r8;
}

static void safe_uov_gf256mat_back_substitute_ssse3(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t column[SAFE_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF256_ROW_PAD];
    const __m128i m0f = _mm_set1_epi8(0x0F);
    unsigned full16;
    unsigned rem16;
    unsigned i;
    unsigned j;
    unsigned k;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    memset(column, 0, sizeof(column));
    memset(temp, 0, sizeof(temp));

    full16 = len >> 4;
    rem16 = len & 15U;
    for (k = 0U; k < full16; k++) {
        _mm_store_si128((__m128i *)(void *)(temp + 16U * k), _mm_loadu_si128((const __m128i *)(const void *)(constant + 16U * k)));
    }
    if (rem16 != 0U) {
        _mm_store_si128((__m128i *)(void *)(temp + 16U * full16), safe_uov_load_xmm_tail(constant + 16U * full16, (size_t)rem16));
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned n_xmm = ((i + 15U) & ~15U) >> 4;
        __m128i ml;
        __m128i mh;
        for (j = 0U; j < i; j++) {
            column[j] = sq_row_mat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        column[i] = 0U;
        safe_uov_gf256_multab_xmm(temp[i], &ml, &mh);
        for (k = 0U; k < n_xmm; k++) {
            __m128i tv = _mm_load_si128((const __m128i *)(const void *)(temp + 16U * k));
            __m128i cv = _mm_load_si128((const __m128i *)(const void *)(column + 16U * k));
            _mm_store_si128((__m128i *)(void *)(temp + 16U * k), _mm_xor_si128(tv, safe_uov_linmap_xmm(ml, mh, cv, m0f)));
        }
    }

    for (k = 0U; k < full16; k++) {
        _mm_storeu_si128((__m128i *)(void *)(constant + 16U * k), _mm_load_si128((const __m128i *)(const void *)(temp + 16U * k)));
    }
    if (rem16 != 0U) {
        safe_uov_store_xmm_tail(constant + 16U * full16, (size_t)rem16, _mm_load_si128((const __m128i *)(const void *)(temp + 16U * full16)));
    }

    safe_pqc_zeroize(column, sizeof(column));
    safe_pqc_zeroize(temp, sizeof(temp));
}

#elif defined(SAFE_UOV_HAVE_NEON)

SAFE_PQC_INLINE void safe_uov_gf16_multab_neon(uint8_t b, uint8x16_t *ml, uint8x16_t *mh) {
    const uint8x16_t logt = vld1q_u8(safe_uov_simd_gf16_log);
    const uint8x16_t alog = vld1q_u8(safe_uov_simd_gf16_alog);
    uint8x16_t bb = vdupq_n_u8((uint8_t)(b & 0x0FU));
    uint8x16_t idx = vaddq_u8(logt, vqtbl1q_u8(logt, bb));
    idx = vminq_u8(idx, vsubq_u8(idx, vdupq_n_u8(15U)));
    *ml = vqtbl1q_u8(alog, idx);
    *mh = vshlq_n_u8(*ml, 4);
}

SAFE_PQC_INLINE void safe_uov_gf256_multab_neon(uint8_t b, uint8x16_t *ml, uint8x16_t *mh) {
    uint8x16_t bx = vdupq_n_u8(b);
    uint8x16_t one = vdupq_n_u8(1U);
    uint8x16_t cond0 = vceqq_u8(vandq_u8(bx, one), one);
    uint8x16_t rl = vandq_u8(vld1q_u8(safe_uov_gf256_mulbase[0]), cond0);
    uint8x16_t rh = vandq_u8(vld1q_u8(safe_uov_gf256_mulbase[0] + 16), cond0);
    unsigned i;
    for (i = 1U; i < 8U; i++) {
        uint8x16_t bit_m = vdupq_n_u8((uint8_t)(1U << i));
        uint8x16_t cond = vceqq_u8(vandq_u8(bx, bit_m), bit_m);
        rl = veorq_u8(rl, vandq_u8(vld1q_u8(safe_uov_gf256_mulbase[i]), cond));
        rh = veorq_u8(rh, vandq_u8(vld1q_u8(safe_uov_gf256_mulbase[i] + 16), cond));
    }
    *ml = rl;
    *mh = rh;
}

SAFE_PQC_INLINE uint8x16_t safe_uov_linmap_neon(uint8x16_t ml, uint8x16_t mh, uint8x16_t v, uint8x16_t m0f) {
    uint8x16_t lo = vandq_u8(v, m0f);
    uint8x16_t hi = vshrq_n_u8(v, 4);
    return veorq_u8(vqtbl1q_u8(ml, lo), vqtbl1q_u8(mh, hi));
}

static unsigned safe_uov_gf16mat_gaussian_elim_neon(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    static const uint8_t inv16[16] = {0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8};
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t rhs[SAFE_UOV_MAX_O];
    const uint8x16_t m0f = vdupq_n_u8(0x0FU);
    const uint8x16_t inv_v = vld1q_u8(inv16);
    unsigned width_o;
    unsigned width_pad;
    unsigned n_vec;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width_o = (len + 1U) >> 1;
    width_pad = (width_o + 15U) & ~15U;
    n_vec = width_pad >> 4;
    memset(mat, 0, (size_t)len * (size_t)width_pad);
    memset(rhs, 0, sizeof(rhs));

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        for (j = 0U; j < len; j++) {
            safe_uov_gf16v_set(ai, j, safe_uov_gf16v_get(sqmat_a + (size_t)j * (size_t)width_o, i));
        }
        rhs[i] = safe_uov_gf16v_get(constant, i);
    }

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        unsigned k_start = (i >> 1) >> 4;
        uint8_t pivot;
        uint8_t inv_p;
        uint8x16_t ml;
        uint8x16_t mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t zmask = safe_uov_if_zero_then_0xff(safe_uov_gf16v_get(ai, i));
            uint8x16_t vm = vdupq_n_u8(zmask);
            for (k = k_start; k < n_vec; k++) {
                uint8x16_t ri = vld1q_u8(ai + 16U * k);
                uint8x16_t rj = vld1q_u8(aj + 16U * k);
                vst1q_u8(ai + 16U * k, veorq_u8(ri, vandq_u8(vm, rj)));
            }
            rhs[i] ^= (uint8_t)(zmask & rhs[j]);
        }

        pivot = safe_uov_gf16v_get(ai, i);
        r8 &= (unsigned)safe_uov_gf16_is_nonzero(pivot);
        inv_p = (uint8_t)(vgetq_lane_u8(vqtbl1q_u8(inv_v, vdupq_n_u8(pivot)), 0) & 0x0FU);
        safe_uov_gf16_multab_neon(inv_p, &ml, &mh);
        for (k = k_start; k < n_vec; k++) {
            uint8x16_t ri = vld1q_u8(ai + 16U * k);
            vst1q_u8(ai + 16U * k, safe_uov_linmap_neon(ml, mh, ri, m0f));
        }
        rhs[i] = (uint8_t)(vgetq_lane_u8(vqtbl1q_u8(ml, vdupq_n_u8(rhs[i])), 0) & 0x0FU);

        for (j = i + 1U; j < len; j++) {
            uint8_t *aj = mat + (size_t)j * (size_t)width_pad;
            uint8_t factor = safe_uov_gf16v_get(aj, i);
            safe_uov_gf16_multab_neon(factor, &ml, &mh);
            for (k = k_start; k < n_vec; k++) {
                uint8x16_t ri = vld1q_u8(ai + 16U * k);
                uint8x16_t rj = vld1q_u8(aj + 16U * k);
                vst1q_u8(aj + 16U * k, veorq_u8(rj, safe_uov_linmap_neon(ml, mh, ri, m0f)));
            }
            rhs[j] ^= (uint8_t)(vgetq_lane_u8(vqtbl1q_u8(ml, vdupq_n_u8(rhs[i])), 0) & 0x0FU);
        }
    }

    memset(constant, 0, (size_t)width_o);
    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width_pad;
        memcpy(sqmat_a + (size_t)i * (size_t)width_o, ai, (size_t)width_o);
        if ((len & 1U) != 0U) {
            sqmat_a[(size_t)i * (size_t)width_o + (size_t)(width_o - 1U)] &= UINT8_C(0x0F);
        }
        safe_uov_gf16v_set(constant, i, rhs[i]);
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width_pad);
    safe_pqc_zeroize(rhs, sizeof(rhs));
    return r8;
}

static void safe_uov_gf16mat_back_substitute_neon(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF16_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t col_buf[SAFE_UOV_GF16_ROW_PAD];
    const uint8x16_t m0f = vdupq_n_u8(0x0FU);
    unsigned width_o;
    unsigned i;
    unsigned j;
    unsigned k;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    width_o = (len + 1U) >> 1;
    memset(temp, 0, sizeof(temp));
    memset(col_buf, 0, sizeof(col_buf));
    memcpy(temp, constant, (size_t)width_o);
    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned col_bytes = (i + 1U) >> 1;
        unsigned n_vec = ((col_bytes + 15U) & ~15U) >> 4;
        uint8_t xi = safe_uov_gf16v_get(temp, i);
        uint8x16_t ml;
        uint8x16_t mh;

        memset(col_buf, 0, (size_t)(n_vec << 4));
        for (j = 0U; j < i; j++) {
            uint8_t ele = safe_uov_gf16v_get(sq_row_mat_a + (size_t)j * (size_t)width_o, i);
            safe_uov_gf16v_set(col_buf, j, ele);
        }
        safe_uov_gf16_multab_neon(xi, &ml, &mh);
        for (k = 0U; k < n_vec; k++) {
            uint8x16_t tv = vld1q_u8(temp + 16U * k);
            uint8x16_t cv = vld1q_u8(col_buf + 16U * k);
            vst1q_u8(temp + 16U * k, veorq_u8(tv, safe_uov_linmap_neon(ml, mh, cv, m0f)));
        }
    }

    if ((len & 1U) != 0U) {
        temp[width_o - 1U] &= UINT8_C(0x0F);
    }
    memcpy(constant, temp, (size_t)width_o);

    safe_pqc_zeroize(temp, sizeof(temp));
    safe_pqc_zeroize(col_buf, sizeof(col_buf));
}

static unsigned safe_uov_gf256mat_gaussian_elim_neon(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
    SAFE_PQC_ALIGN64 uint8_t mat[SAFE_UOV_MAX_O * SAFE_UOV_GF256_ROW_PAD];
    const uint8x16_t m0f = vdupq_n_u8(0x0FU);
    unsigned width;
    unsigned offset;
    unsigned n_vec;
    unsigned r8 = 1U;
    unsigned i;
    unsigned j;
    unsigned k;

    if (sqmat_a == NULL || constant == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width = (len + 1U + 15U) & ~15U;
    offset = width - (len + 1U);
    n_vec = width >> 4;
    memset(mat, 0, (size_t)len * (size_t)width);

    for (i = 0U; i < len; i++) {
        uint8_t *ai = mat + (size_t)i * (size_t)width;
        for (j = 0U; j < len; j++) {
            ai[offset + j] = sqmat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        ai[offset + len] = constant[i];
    }

    for (i = 0U; i < len; i++) {
        uint8_t *mi = mat + (size_t)i * (size_t)width;
        unsigned idx = offset + i;
        unsigned k_start = idx >> 4;
        uint8_t pivot;
        uint8_t inv_p;
        uint8x16_t ml;
        uint8x16_t mh;

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            uint8_t zmask = safe_uov_if_zero_then_0xff(mi[idx]);
            uint8x16_t vm = vdupq_n_u8(zmask);
            for (k = k_start; k < n_vec; k++) {
                uint8x16_t pi = vld1q_u8(mi + 16U * k);
                uint8x16_t pj = vld1q_u8(mj + 16U * k);
                vst1q_u8(mi + 16U * k, veorq_u8(pi, vandq_u8(vm, pj)));
            }
        }

        pivot = mi[idx];
        r8 &= (unsigned)safe_uov_gf256_is_nonzero(pivot);
        inv_p = safe_uov_gf256_inv_simd(pivot);
        safe_uov_gf256_multab_neon(inv_p, &ml, &mh);
        for (k = k_start; k < n_vec; k++) {
            uint8x16_t ri = vld1q_u8(mi + 16U * k);
            vst1q_u8(mi + 16U * k, safe_uov_linmap_neon(ml, mh, ri, m0f));
        }

        for (j = i + 1U; j < len; j++) {
            uint8_t *mj = mat + (size_t)j * (size_t)width;
            safe_uov_gf256_multab_neon(mj[idx], &ml, &mh);
            for (k = k_start; k < n_vec; k++) {
                uint8x16_t ri = vld1q_u8(mi + 16U * k);
                uint8x16_t rj = vld1q_u8(mj + 16U * k);
                vst1q_u8(mj + 16U * k, veorq_u8(rj, safe_uov_linmap_neon(ml, mh, ri, m0f)));
            }
        }
    }

    for (i = 0U; i < len; i++) {
        const uint8_t *ai = mat + (size_t)i * (size_t)width;
        memcpy(sqmat_a + (size_t)i * (size_t)len, ai + offset, (size_t)len);
        constant[i] = ai[offset + len];
    }

    safe_pqc_zeroize(mat, (size_t)len * (size_t)width);
    return r8;
}

static void safe_uov_gf256mat_back_substitute_neon(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t column[SAFE_UOV_GF256_ROW_PAD];
    SAFE_PQC_ALIGN64 uint8_t temp[SAFE_UOV_GF256_ROW_PAD];
    const uint8x16_t m0f = vdupq_n_u8(0x0FU);
    unsigned full16;
    unsigned rem16;
    unsigned i;
    unsigned j;
    unsigned k;

    if (constant == NULL || sq_row_mat_a == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return;
    }

    memset(column, 0, sizeof(column));
    memset(temp, 0, sizeof(temp));

    full16 = len >> 4;
    rem16 = len & 15U;
    for (k = 0U; k < full16; k++) {
        vst1q_u8(temp + 16U * k, vld1q_u8(constant + 16U * k));
    }
    if (rem16 != 0U) {
        vst1q_u8(temp + 16U * full16, safe_uov_load_neon_tail(constant + 16U * full16, (size_t)rem16));
    }

    for (i = len - 1U; i > 0U; i--) {
        unsigned n_vec = ((i + 15U) & ~15U) >> 4;
        uint8x16_t ml;
        uint8x16_t mh;
        for (j = 0U; j < i; j++) {
            column[j] = sq_row_mat_a[(size_t)j * (size_t)len + (size_t)i];
        }
        column[i] = 0U;
        safe_uov_gf256_multab_neon(temp[i], &ml, &mh);
        for (k = 0U; k < n_vec; k++) {
            uint8x16_t tv = vld1q_u8(temp + 16U * k);
            uint8x16_t cv = vld1q_u8(column + 16U * k);
            vst1q_u8(temp + 16U * k, veorq_u8(tv, safe_uov_linmap_neon(ml, mh, cv, m0f)));
        }
    }

    for (k = 0U; k < full16; k++) {
        vst1q_u8(constant + 16U * k, vld1q_u8(temp + 16U * k));
    }
    if (rem16 != 0U) {
        safe_uov_store_neon_tail(constant + 16U * full16, (size_t)rem16, vld1q_u8(temp + 16U * full16));
    }

    safe_pqc_zeroize(column, sizeof(column));
    safe_pqc_zeroize(temp, sizeof(temp));
}

#endif /* SIMD Backends */

/* =========================================================================
 * Public Dispatched Gaussian Elimination, Back-Substitution, and Solvers
 * ========================================================================= */

unsigned safe_uov_gf16mat_gaussian_elim_ct(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
#if defined(SAFE_UOV_HAVE_AVX2)
    return safe_uov_gf16mat_gaussian_elim_avx2(sqmat_a, constant, len);
#elif defined(SAFE_UOV_HAVE_SSSE3)
    return safe_uov_gf16mat_gaussian_elim_ssse3(sqmat_a, constant, len);
#elif defined(SAFE_UOV_HAVE_NEON)
    return safe_uov_gf16mat_gaussian_elim_neon(sqmat_a, constant, len);
#else
    return safe_uov_gf16mat_gaussian_elim_ref(sqmat_a, constant, len);
#endif
}

void safe_uov_gf16mat_back_substitute_ct(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
#if defined(SAFE_UOV_HAVE_AVX2)
    safe_uov_gf16mat_back_substitute_avx2(constant, sq_row_mat_a, len);
#elif defined(SAFE_UOV_HAVE_NEON)
    safe_uov_gf16mat_back_substitute_neon(constant, sq_row_mat_a, len);
#else
    safe_uov_gf16mat_back_substitute_ref(constant, sq_row_mat_a, len);
#endif
}

unsigned safe_uov_gf16mat_solve_ct(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t work_a[SAFE_UOV_MAX_O * ((SAFE_UOV_MAX_O + 1U) >> 1)];
    unsigned width_o;
    unsigned ok;

    if (sol == NULL || col_mat_a == NULL || b == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    width_o = (len + 1U) >> 1;
    memcpy(work_a, col_mat_a, (size_t)len * (size_t)width_o);
    memcpy(sol, b, (size_t)width_o);
    if ((len & 1U) != 0U) {
        sol[width_o - 1U] &= UINT8_C(0x0F);
    }

    ok = safe_uov_gf16mat_gaussian_elim_ct(work_a, sol, len);
    if (ok != 0U) {
        safe_uov_gf16mat_back_substitute_ct(sol, work_a, len);
    } else {
        safe_pqc_zeroize(sol, (size_t)width_o);
    }

    safe_pqc_zeroize(work_a, (size_t)len * (size_t)width_o);
    safe_pqc_wipe_stack(512U);
    return ok;
}

unsigned safe_uov_gf256mat_gaussian_elim_ct(uint8_t *sqmat_a, uint8_t *constant, unsigned len) {
#if defined(SAFE_UOV_HAVE_AVX2)
    return safe_uov_gf256mat_gaussian_elim_avx2(sqmat_a, constant, len);
#elif defined(SAFE_UOV_HAVE_SSSE3)
    return safe_uov_gf256mat_gaussian_elim_ssse3(sqmat_a, constant, len);
#elif defined(SAFE_UOV_HAVE_NEON)
    return safe_uov_gf256mat_gaussian_elim_neon(sqmat_a, constant, len);
#else
    return safe_uov_gf256mat_gaussian_elim_ref(sqmat_a, constant, len);
#endif
}

void safe_uov_gf256mat_back_substitute_ct(
    uint8_t *constant,
    const uint8_t *sq_row_mat_a,
    unsigned len
) {
#if defined(SAFE_UOV_HAVE_AVX2)
    safe_uov_gf256mat_back_substitute_avx2(constant, sq_row_mat_a, len);
#elif defined(SAFE_UOV_HAVE_SSSE3)
    safe_uov_gf256mat_back_substitute_ssse3(constant, sq_row_mat_a, len);
#elif defined(SAFE_UOV_HAVE_NEON)
    safe_uov_gf256mat_back_substitute_neon(constant, sq_row_mat_a, len);
#else
    safe_uov_gf256mat_back_substitute_ref(constant, sq_row_mat_a, len);
#endif
}

unsigned safe_uov_gf256mat_solve_ct(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
) {
    SAFE_PQC_ALIGN64 uint8_t work_a[SAFE_UOV_MAX_O * SAFE_UOV_MAX_O];
    unsigned ok;

    if (sol == NULL || col_mat_a == NULL || b == NULL || len == 0U || len > SAFE_UOV_MAX_O) {
        return 0U;
    }

    memcpy(work_a, col_mat_a, (size_t)len * (size_t)len);
    memcpy(sol, b, (size_t)len);

    ok = safe_uov_gf256mat_gaussian_elim_ct(work_a, sol, len);
    if (ok != 0U) {
        safe_uov_gf256mat_back_substitute_ct(sol, work_a, len);
    } else {
        safe_pqc_zeroize(sol, (size_t)len);
    }

    safe_pqc_zeroize(work_a, (size_t)len * (size_t)len);
    safe_pqc_wipe_stack(512U);
    return ok;
}
