/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmark comparing upstream MAYO sample_solution
 * (EF + 32 / (m - row) back-substitution) against safe_mayo_sample_solution_ct
 * across MAYO-1, MAYO-2, MAYO-3, and MAYO-5.
 */

#if !defined(_MSC_VER) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_mayo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(SAFE_MAYO_FORCE_PORTABLE)
#if defined(__AVX2__)
#define BENCH_MAYO_AVX2 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define BENCH_MAYO_NEON 1
#include <arm_neon.h>
#endif
#endif

static double now_ns(void) {
#if defined(CLOCK_MONOTONIC) && !defined(_MSC_VER)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
    }
#endif
    return ((double)clock() / (double)CLOCKS_PER_SEC) * 1.0e9;
}

/* =========================================================================
 * Upstream Baseline: EF + Back-Substitution With Runtime 32 / (m - row) DIV
 * (Caller pads A, r, and x by +32 bytes so upstream OOB reads/writes do not
 * corrupt benchmark memory.)
 * ========================================================================= */

static SAFE_PQC_NOINLINE int upstream_backsub_div_bound(int row, int m, int ko) {
    volatile int denom = m - row;
    int b = row + (32 / denom);
    return (b < ko) ? b : ko;
}

#if defined(BENCH_MAYO_AVX2)

SAFE_PQC_ALIGN64 static const uint8_t up_gf16_log[32] = {
    0xd0, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12,
    0xd0, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12
};

SAFE_PQC_ALIGN64 static const uint8_t up_gf16_alog[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 0,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 0
};

SAFE_PQC_ALIGN64 static const uint8_t up_lt_mask32[64] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static __m256i up_multab_bb(__m256i bb) {
    const __m256i logt = _mm256_load_si256((const __m256i *)(const void *)up_gf16_log);
    const __m256i alog = _mm256_load_si256((const __m256i *)(const void *)up_gf16_alog);
    __m256i idx = _mm256_add_epi8(logt, _mm256_shuffle_epi8(logt, bb));
    idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
    return _mm256_shuffle_epi8(alog, idx);
}

static __m256i up_multab(uint8_t b) {
    return up_multab_bb(_mm256_set1_epi8((char)b));
}

static __m256i up_multab_x2(uint8_t b0, uint8_t b1) {
    __m256i bb = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8((char)b0)),
        _mm_set1_epi8((char)b1),
        1
    );
    return up_multab_bb(bb);
}

static uint8_t up_inv_avx2(uint8_t a) {
    const __m128i tab = _mm_setr_epi8(
        0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8
    );
    return (uint8_t)((uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(tab, _mm_set1_epi8((char)(a & 0x0f)))) & 0x0fU);
}

static void up_bits_to_bytes(uint64_t bits, uint8_t out[64]) {
    const __m256i b = _mm256_set1_epi64x((long long)bits);
    const __m256i bit = _mm256_set1_epi64x((long long)UINT64_C(0x8040201008040201));
    const __m256i lo = _mm256_setr_epi64x(
        0LL,
        (long long)UINT64_C(0x0101010101010101),
        (long long)UINT64_C(0x0202020202020202),
        (long long)UINT64_C(0x0303030303030303)
    );
    const __m256i hi = _mm256_add_epi8(lo, _mm256_set1_epi8(4));
    _mm256_storeu_si256((__m256i *)(void *)out, _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, lo), bit), bit));
    _mm256_storeu_si256((__m256i *)(void *)(out + 32), _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, hi), bit), bit));
}

static void up_transpose_16x16(const uint8_t *src, int ss, uint8_t *dst, int ds) {
    __m128i r[16];
    __m128i t[16];
    int i;
    int g;
    int h;
    int j;
    for (i = 0; i < 16; i++) r[i] = _mm_loadu_si128((const __m128i *)(const void *)(src + (size_t)i * (size_t)ss));
    for (i = 0; i < 8; i++) {
        t[2 * i]     = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (g = 0; g < 4; g++) {
        r[4 * g + 0] = _mm_unpacklo_epi16(t[4 * g + 0], t[4 * g + 2]);
        r[4 * g + 1] = _mm_unpackhi_epi16(t[4 * g + 0], t[4 * g + 2]);
        r[4 * g + 2] = _mm_unpacklo_epi16(t[4 * g + 1], t[4 * g + 3]);
        r[4 * g + 3] = _mm_unpackhi_epi16(t[4 * g + 1], t[4 * g + 3]);
    }
    for (h = 0; h < 2; h++) {
        for (j = 0; j < 4; j++) {
            t[8 * h + 2 * j]     = _mm_unpacklo_epi32(r[8 * h + j], r[8 * h + j + 4]);
            t[8 * h + 2 * j + 1] = _mm_unpackhi_epi32(r[8 * h + j], r[8 * h + j + 4]);
        }
    }
    for (j = 0; j < 8; j++) {
        r[2 * j]     = _mm_unpacklo_epi64(t[j], t[j + 8]);
        r[2 * j + 1] = _mm_unpackhi_epi64(t[j], t[j + 8]);
    }
    for (i = 0; i < 16; i++) _mm_storeu_si128((__m128i *)(void *)(dst + (size_t)i * (size_t)ds), r[i]);
}

static SAFE_PQC_NOINLINE int upstream_sample_solution(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
) {
    const int m = p->m;
    const int ko = p->k * p->o;
    const int ncols = ko + 1;
    const int regs_per_row = (ncols + 31) / 32;
    const int max_cols = regs_per_row * 32;
    const __m256i logt = _mm256_load_si256((const __m256i *)(const void *)up_gf16_log);
    const __m256i alog = _mm256_load_si256((const __m256i *)(const void *)up_gf16_alog);
    uint8_t Ar[SAFE_MAYO_M_MAX];
    uint8_t rpad[6 * 32];
    __m256i logr[6];
    __m256i piv_vec[6];
    __m256i A_avx[6 * SAFE_MAYO_M_MAX];
    uint8_t *A_bytes = (uint8_t *)A_avx;
    uint8_t ef_val[64];
    uint8_t ef_sel[64];
    int pivot_row = 0;
    int pivot_col;
    uint8_t full_rank = 0U;
    int i;
    int j;

    if (m <= 0 || m > SAFE_MAYO_M_MAX || ko <= 0 || ko > SAFE_MAYO_KO_MAX) {
        return 0;
    }

    for (i = 0; i < ko; i++) x[i] = r[i];
    for (i = 0; i < m; i++) A[ko + i * ncols] = 0U;

    memset(rpad, 0, sizeof(rpad));
    memcpy(rpad, r, (size_t)ncols);
    for (j = 0; j < regs_per_row; j++) {
        logr[j] = _mm256_shuffle_epi8(logt, _mm256_loadu_si256((const __m256i *)(const void *)(rpad + 32 * j)));
    }
    for (i = 0; i < m; i++) {
        __m256i acc = _mm256_setzero_si256();
        __m128i h;
        for (j = 0; j < regs_per_row; j++) {
            __m256i av = _mm256_loadu_si256((const __m256i *)(const void *)(A + i * ncols + 32 * j));
            __m256i idx = _mm256_add_epi8(_mm256_shuffle_epi8(logt, av), logr[j]);
            idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
            acc = _mm256_xor_si256(acc, _mm256_shuffle_epi8(alog, idx));
        }
        h = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 8));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 4));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 2));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 1));
        Ar[i] = (uint8_t)((uint32_t)_mm_cvtsi128_si32(h) & 0x0fU);
    }
    for (i = 0; i < m; i++) A[ko + i * ncols] = (uint8_t)(y[i] ^ Ar[i]);

    memset(ef_val, 0, sizeof(ef_val));
    for (i = 0; i < m; i++) {
        memcpy(A_bytes + i * max_cols + (max_cols - ncols), A + i * ncols, (size_t)ncols);
    }
    for (pivot_col = max_cols - ncols; pivot_col < max_cols; pivot_col++) {
        int pcr = pivot_col / 32;
        int lower = pivot_col + m - max_cols;
        int upper = pivot_col - max_cols + ncols;
        int ef_last;
        int ef_n;
        const __m256i z = _mm256_setzero_si256();
        uint64_t ef_nz;
        int64_t ef_d;
        uint32_t sh;
        uint64_t ef_cand;
        uint64_t ef_first;
        uint64_t ef_pfx;
        uint8_t pivot;
        uint32_t pivot_is_zero;
        __m256i inv_tab;
        int row;

        if (lower < 0) lower = 0;
        if (upper > m - 1) upper = m - 1;
        ef_last = (m - 1 < upper + 32) ? (m - 1) : (upper + 32);
        ef_n = ef_last - lower + 1;

        for (j = pcr; j < regs_per_row; j++) piv_vec[j] = z;
        for (i = 0; i < ef_n; i++) ef_val[i] = A_bytes[(lower + i) * max_cols + pivot_col];

        ef_nz = (uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)ef_val), z))
              | ((uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(ef_val + 32)), z)) << 32);
        ef_d = (int64_t)pivot_row - (int64_t)lower;
        sh = (ef_d > 0) ? ((ef_d < 63) ? (uint32_t)ef_d : 63U) : 0U;
        ef_cand = ((~UINT64_C(0)) >> (64 - ef_n)) & ((~UINT64_C(0)) << sh);
        ef_first = (ef_nz & ef_cand) & (~(ef_nz & ef_cand) + UINT64_C(1));
        ef_pfx = ef_cand & (ef_first | (ef_first - UINT64_C(1)));
        up_bits_to_bytes(ef_pfx, ef_sel);

        for (i = 0; i < ef_n; i++) {
            __m256i mask = _mm256_set1_epi8((char)ef_sel[i]);
            for (j = pcr; j < regs_per_row; j++) {
                piv_vec[j] = _mm256_xor_si256(piv_vec[j], _mm256_and_si256(mask, A_avx[(lower + i) * regs_per_row + j]));
            }
        }
        pivot = ((const uint8_t *)piv_vec)[pivot_col];
        pivot_is_zero = safe_pqc_ct_is_zero_u32((uint32_t)pivot);
        inv_tab = up_multab(up_inv_avx2(pivot));
        for (j = pcr; j < regs_per_row; j++) {
            piv_vec[j] = _mm256_shuffle_epi8(inv_tab, piv_vec[j]);
        }
        for (row = lower; row <= upper; row++) {
            uint8_t below = (uint8_t)safe_pqc_ct_lt_i32((int32_t)pivot_row, (int32_t)row);
            uint8_t elt = A_bytes[row * max_cols + pivot_col];
            __m256i mt = up_multab((uint8_t)(below & elt));
            uint32_t cp = safe_pqc_ct_eq_u32((uint32_t)row, (uint32_t)pivot_row) & ~pivot_is_zero;
            __m256i wm = _mm256_set1_epi32((int)cp);
            for (j = pcr; j < regs_per_row; j++) {
                A_avx[row * regs_per_row + j] = _mm256_xor_si256(
                    _mm256_blendv_epi8(A_avx[row * regs_per_row + j], piv_vec[j], wm),
                    _mm256_shuffle_epi8(mt, piv_vec[j])
                );
            }
        }
        for (; row + 1 < m; row += 2) {
            uint8_t e0 = A_bytes[row * max_cols + pivot_col];
            uint8_t e1 = A_bytes[(row + 1) * max_cols + pivot_col];
            __m256i mt = up_multab_x2(e0, e1);
            __m256i mt0 = _mm256_permute4x64_epi64(mt, 0x44);
            __m256i mt1 = _mm256_permute4x64_epi64(mt, 0xEE);
            for (j = pcr; j < regs_per_row; j++) {
                A_avx[row * regs_per_row + j] = _mm256_xor_si256(A_avx[row * regs_per_row + j], _mm256_shuffle_epi8(mt0, piv_vec[j]));
                A_avx[(row + 1) * regs_per_row + j] = _mm256_xor_si256(A_avx[(row + 1) * regs_per_row + j], _mm256_shuffle_epi8(mt1, piv_vec[j]));
            }
        }
        if (row < m) {
            __m256i mt = up_multab(A_bytes[row * max_cols + pivot_col]);
            for (j = pcr; j < regs_per_row; j++) {
                A_avx[row * regs_per_row + j] = _mm256_xor_si256(A_avx[row * regs_per_row + j], _mm256_shuffle_epi8(mt, piv_vec[j]));
            }
        }
        pivot_row += (int)((~pivot_is_zero) & 1U);
    }
    for (i = 0; i < m; i++) {
        memcpy(A + i * ncols, A_bytes + i * max_cols + (max_cols - ncols), (size_t)ncols);
    }

    for (i = 0; i < ko; i++) full_rank |= A[(m - 1) * ncols + i];
    if (full_rank == 0U) return 0;

    {
        const int bs_stride = ((m + 31) / 32) * 32;
        uint8_t y_bs[6 * 32];
        uint8_t T[SAFE_MAYO_KO_MAX * 6 * 32];
        int bc;
        int br;
        int row;

        memset(y_bs, 0, (size_t)bs_stride);
        for (i = 0; i < m; i++) y_bs[i] = A[i * ncols + ko];
        for (j = 0; j < ko; j++) {
            for (i = m; i < bs_stride; i++) T[j * bs_stride + i] = 0U;
        }
        for (bc = 0; bc < (ko + 15) / 16; bc++) {
            int c0 = (bc * 16 < ko - 16) ? (bc * 16) : (ko - 16);
            for (br = 0; br < (m + 15) / 16; br++) {
                int r0 = (br * 16 < m - 16) ? (br * 16) : (m - 16);
                up_transpose_16x16(A + (size_t)r0 * (size_t)ncols + (size_t)c0, ncols,
                                   T + (size_t)c0 * (size_t)bs_stride + (size_t)r0, bs_stride);
            }
        }
        for (row = m - 1; row >= 0; row--) {
            uint32_t finished = 0U;
            int col_upper = upstream_backsub_div_bound(row, m, ko);
            int full = row / 32;
            int rem = row % 32;
            int col;

            for (col = row; col <= col_upper; col++) {
                uint8_t elt = (col < ko) ? A[row * ncols + col] : y_bs[row];
                uint32_t correct = (~safe_pqc_ct_is_zero_u32((uint32_t)elt)) & ~finished;
                uint8_t u = (uint8_t)((uint32_t)y_bs[row] & correct);
                __m256i tab = up_multab(u);
                const uint8_t *src = (col < ko) ? (T + col * bs_stride) : y_bs;
                int c;

                x[col] ^= u;
                for (c = 0; c < full; c++) {
                    __m256i yv = _mm256_loadu_si256((const __m256i *)(const void *)(y_bs + 32 * c));
                    __m256i cv = _mm256_loadu_si256((const __m256i *)(const void *)(src + 32 * c));
                    _mm256_storeu_si256((__m256i *)(void *)(y_bs + 32 * c), _mm256_xor_si256(yv, _mm256_shuffle_epi8(tab, cv)));
                }
                if (rem != 0) {
                    __m256i mask = _mm256_loadu_si256((const __m256i *)(const void *)(up_lt_mask32 + 32 - rem));
                    __m256i yv = _mm256_loadu_si256((const __m256i *)(const void *)(y_bs + 32 * full));
                    __m256i cv = _mm256_loadu_si256((const __m256i *)(const void *)(src + 32 * full));
                    _mm256_storeu_si256((__m256i *)(void *)(y_bs + 32 * full), _mm256_xor_si256(yv, _mm256_and_si256(_mm256_shuffle_epi8(tab, cv), mask)));
                }
                finished |= correct;
            }
        }
    }
    return 1;
}

#else

/* Portable upstream baseline with runtime 32 / (m - row) division in backsub. */
static SAFE_PQC_NOINLINE int upstream_sample_solution(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
) {
    const int m = p->m;
    const int ko = p->k * p->o;
    const int A_cols = ko + 1;
    uint8_t Ar[SAFE_MAYO_M_MAX];
    uint32_t full_rank = 0U;
    int i;
    int j;
    int row;

    if (m <= 0 || m > SAFE_MAYO_M_MAX || ko <= 0 || ko > SAFE_MAYO_KO_MAX) {
        return 0;
    }

    for (i = 0; i < ko; i++) x[i] = (uint8_t)(r[i] & 0x0FU);
    for (i = 0; i < m; i++) {
        uint8_t acc = 0U;
        for (j = 0; j < ko; j++) {
            acc ^= safe_mayo_gf16_mul(A[i * A_cols + j], r[j]);
        }
        Ar[i] = acc;
    }
    for (i = 0; i < m; i++) {
        A[i * A_cols + ko] = (uint8_t)((y[i] ^ Ar[i]) & 0x0FU);
    }

    safe_mayo_ef_ct(A, m, A_cols);

    for (i = 0; i < ko; i++) full_rank |= A[(m - 1) * A_cols + i];
    if (full_rank == 0U) return 0;

    for (row = m - 1; row >= 0; row--) {
        uint32_t finished = 0U;
        int col_upper = upstream_backsub_div_bound(row, m, ko);
        int col;

        for (col = row; col <= col_upper; col++) {
            uint8_t elt = A[row * A_cols + col];
            uint32_t correct = (~safe_pqc_ct_is_zero_u32((uint32_t)elt)) & ~finished;
            uint8_t u = (uint8_t)((uint32_t)A[row * A_cols + ko] & correct);
            x[col] ^= u;
            for (i = 0; i + 8 <= row; i += 8) {
                uint64_t tmp =
                    ((uint64_t)A[(i + 0) * A_cols + col] <<  0) |
                    ((uint64_t)A[(i + 1) * A_cols + col] <<  8) |
                    ((uint64_t)A[(i + 2) * A_cols + col] << 16) |
                    ((uint64_t)A[(i + 3) * A_cols + col] << 24) |
                    ((uint64_t)A[(i + 4) * A_cols + col] << 32) |
                    ((uint64_t)A[(i + 5) * A_cols + col] << 40) |
                    ((uint64_t)A[(i + 6) * A_cols + col] << 48) |
                    ((uint64_t)A[(i + 7) * A_cols + col] << 56);
                tmp = safe_mayo_mul_fx8(u, tmp);
                A[(i + 0) * A_cols + ko] ^= (uint8_t)((tmp >>  0) & 0x0FU);
                A[(i + 1) * A_cols + ko] ^= (uint8_t)((tmp >>  8) & 0x0FU);
                A[(i + 2) * A_cols + ko] ^= (uint8_t)((tmp >> 16) & 0x0FU);
                A[(i + 3) * A_cols + ko] ^= (uint8_t)((tmp >> 24) & 0x0FU);
                A[(i + 4) * A_cols + ko] ^= (uint8_t)((tmp >> 32) & 0x0FU);
                A[(i + 5) * A_cols + ko] ^= (uint8_t)((tmp >> 40) & 0x0FU);
                A[(i + 6) * A_cols + ko] ^= (uint8_t)((tmp >> 48) & 0x0FU);
                A[(i + 7) * A_cols + ko] ^= (uint8_t)((tmp >> 56) & 0x0FU);
            }
            for (; i < row; i++) {
                A[i * A_cols + ko] ^= safe_mayo_gf16_mul(u, A[i * A_cols + col]);
            }
            finished |= correct;
        }
    }
    return 1;
}

#endif

static uint32_t bench_prng(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static int bench_variant(const safe_mayo_params_t *p, int iters) {
    const int m = p->m;
    const int ko = p->k * p->o;
    const int A_cols = ko + 1;
    uint8_t *A_src  = (uint8_t *)calloc((size_t)(m * A_cols + 64), 1U);
    uint8_t *A_work = (uint8_t *)calloc((size_t)(m * A_cols + 64), 1U);
    uint8_t *y      = (uint8_t *)calloc((size_t)(m + 16), 1U);
    uint8_t *r      = (uint8_t *)calloc((size_t)(ko + 32), 1U);
    uint8_t *x_up   = (uint8_t *)calloc((size_t)(ko + 32), 1U);
    uint8_t *x_safe = (uint8_t *)calloc((size_t)ko, 1U);
    uint32_t rng = UINT32_C(0xA5A5F00D) ^ (uint32_t)(m * 131 + ko);
    double t0;
    double t1;
    double us_up;
    double us_safe;
    volatile uint8_t sink = 0U;
    int i;
    int j;
    int it;
    int rc = 1;

    if (!A_src || !A_work || !y || !r || !x_up || !x_safe) {
        fprintf(stderr, "calloc failed\n");
        goto cleanup;
    }

    /* Construct a dense full-rank matrix over GF(16). */
    for (i = 0; i < m; i++) {
        for (j = 0; j < ko; j++) {
            A_src[i * A_cols + j] = (uint8_t)(bench_prng(&rng) & 0x0FU);
        }
        A_src[i * A_cols + i] = (uint8_t)(1U + (bench_prng(&rng) % 15U));
        y[i] = (uint8_t)(bench_prng(&rng) & 0x0FU);
    }
    for (i = 0; i < ko; i++) {
        r[i] = (uint8_t)(bench_prng(&rng) & 0x0FU);
    }
    /* Ensure full rank; tweak diagonal if random perturbation hit singularity. */
    memcpy(A_work, A_src, (size_t)(m * A_cols));
    if (safe_mayo_sample_solution_ct(p, A_work, y, r, x_safe) != 1) {
        memset(A_src, 0, (size_t)(m * A_cols));
        for (i = 0; i < m; i++) {
            A_src[i * A_cols + i] = 1U;
            for (j = i + 1; j < ko; j++) {
                A_src[i * A_cols + j] = (uint8_t)(bench_prng(&rng) & 0x0FU);
            }
        }
        memcpy(A_work, A_src, (size_t)(m * A_cols));
        if (safe_mayo_sample_solution_ct(p, A_work, y, r, x_safe) != 1) {
            fprintf(stderr, "failed to build full-rank benchmark matrix\n");
            goto cleanup;
        }
    }

    memcpy(A_work, A_src, (size_t)(m * A_cols));
    if (upstream_sample_solution(p, A_work, y, r, x_up) != 1 ||
        memcmp(x_up, x_safe, (size_t)ko) != 0) {
        fprintf(stderr, "benchmark parity check failed for %s\n", p->name);
        goto cleanup;
    }

    /* Warmup */
    for (it = 0; it < 64; it++) {
        memcpy(A_work, A_src, (size_t)(m * A_cols));
        sink ^= (uint8_t)upstream_sample_solution(p, A_work, y, r, x_up);
        memcpy(A_work, A_src, (size_t)(m * A_cols));
        sink ^= (uint8_t)safe_mayo_sample_solution_ct(p, A_work, y, r, x_safe);
    }

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        memcpy(A_work, A_src, (size_t)(m * A_cols));
        sink ^= (uint8_t)upstream_sample_solution(p, A_work, y, r, x_up);
        sink ^= x_up[0];
    }
    t1 = now_ns();
    us_up = (t1 - t0) / ((double)iters * 1000.0);

    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        memcpy(A_work, A_src, (size_t)(m * A_cols));
        sink ^= (uint8_t)safe_mayo_sample_solution_ct(p, A_work, y, r, x_safe);
        sink ^= x_safe[0];
    }
    t1 = now_ns();
    us_safe = (t1 - t0) / ((double)iters * 1000.0);

    (void)sink;
    printf("%-8s | %3d x %-3d | %9.2f us | %9.2f us | %6.2fx | %d -> 0 DIV\n",
           p->name, m, ko, us_up, us_safe,
           (us_safe > 0.0) ? (us_up / us_safe) : 1.0, m);
    rc = 0;

cleanup:
    free(A_src);
    free(A_work);
    free(y);
    free(r);
    free(x_up);
    free(x_safe);
    return rc;
}

int main(int argc, char **argv) {
#if defined(BENCH_MAYO_AVX2) || defined(BENCH_MAYO_NEON)
    int iters = 2000;
#else
    int iters = 300;
#endif
    if (argc > 1 && strcmp(argv[1], "--quick") == 0) {
        iters = 8;
    }
    printf("MAYO Linear Solver Microbenchmark (backend=%s, iters=%d)\n",
           safe_mayo_backend_name(), iters);
    printf("Variant  | Dim (mxko)| Upstream EF  | Safe-PQC CT  | Ratio  | Runtime DIVs\n");
    printf("---------+-----------+--------------+--------------+--------+-------------\n");
    if (bench_variant(&SAFE_MAYO_1, iters) != 0) return 1;
    if (bench_variant(&SAFE_MAYO_2, iters) != 0) return 1;
    if (bench_variant(&SAFE_MAYO_3, iters) != 0) return 1;
    if (bench_variant(&SAFE_MAYO_5, iters) != 0) return 1;
    return 0;
}
