/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Zero-division constant-time linear-system echelon reduction, bounds-exact
 * solution sampling over GF(16), SplitRank certified back-substitution bound
 * computation, and canonical odd-nibble signature decoding for MAYO.
 */

#include "safe_mayo.h"
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && !defined(SAFE_MAYO_FORCE_PORTABLE)
#if defined(__AVX2__) && !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_MAYO_HAVE_AVX2 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SAFE_MAYO_HAVE_NEON 1
#include <arm_neon.h>
#endif
#endif

const safe_mayo_params_t SAFE_MAYO_1 = {
    SAFE_MAYO_1_N, SAFE_MAYO_1_M, SAFE_MAYO_1_O, SAFE_MAYO_1_K, "MAYO_1"
};

const safe_mayo_params_t SAFE_MAYO_2 = {
    SAFE_MAYO_2_N, SAFE_MAYO_2_M, SAFE_MAYO_2_O, SAFE_MAYO_2_K, "MAYO_2"
};

const safe_mayo_params_t SAFE_MAYO_3 = {
    SAFE_MAYO_3_N, SAFE_MAYO_3_M, SAFE_MAYO_3_O, SAFE_MAYO_3_K, "MAYO_3"
};

const safe_mayo_params_t SAFE_MAYO_5 = {
    SAFE_MAYO_5_N, SAFE_MAYO_5_M, SAFE_MAYO_5_O, SAFE_MAYO_5_K, "MAYO_5"
};

const char *safe_mayo_backend_name(void) {
#if defined(SAFE_MAYO_HAVE_AVX2)
    return "avx2";
#elif defined(SAFE_MAYO_HAVE_NEON)
    return "neon";
#else
    return "portable";
#endif
}

/* =========================================================================
 * Fix M1: SplitRank 24-bit Certified Ceil-Reciprocal Table for d in [1, 256]
 *
 * For M24[d] = ceil(2^24 / d) and dividend n = 32:
 *   32 * (d - 1) <= 32 * 255 = 8160 < 2^24 = 16777216,
 * which certifies floor((32 * M24[d]) / 2^24) == floor(32 / d) with zero
 * correction steps and zero division instructions across all d in [1, 256].
 * ========================================================================= */

#define SAFE_MAYO_SR24(d) \
    ((uint32_t)(((UINT32_C(1) << 24) + (uint32_t)(d) - UINT32_C(1)) / (uint32_t)(d)))

#define SAFE_MAYO_SR24_ROW8(base) \
    SAFE_MAYO_SR24((base) + 0U), SAFE_MAYO_SR24((base) + 1U), \
    SAFE_MAYO_SR24((base) + 2U), SAFE_MAYO_SR24((base) + 3U), \
    SAFE_MAYO_SR24((base) + 4U), SAFE_MAYO_SR24((base) + 5U), \
    SAFE_MAYO_SR24((base) + 6U), SAFE_MAYO_SR24((base) + 7U)

#define SAFE_MAYO_SR24_ROW32(base) \
    SAFE_MAYO_SR24_ROW8((base) +  0U), SAFE_MAYO_SR24_ROW8((base) +  8U), \
    SAFE_MAYO_SR24_ROW8((base) + 16U), SAFE_MAYO_SR24_ROW8((base) + 24U)

SAFE_PQC_ALIGN64 static const uint32_t safe_mayo_splitrank_recip24[257] = {
    UINT32_C(0),
    SAFE_MAYO_SR24_ROW32(1U),
    SAFE_MAYO_SR24_ROW32(33U),
    SAFE_MAYO_SR24_ROW32(65U),
    SAFE_MAYO_SR24_ROW32(97U),
    SAFE_MAYO_SR24_ROW32(129U),
    SAFE_MAYO_SR24_ROW32(161U),
    SAFE_MAYO_SR24_ROW32(193U),
    SAFE_MAYO_SR24_ROW32(225U)
};

int safe_mayo_backsub_bound(int row, int m, int ko) {
    uint32_t ud;
    uint32_t in_table;
    uint32_t idx;
    uint32_t q;
    int32_t cand;
    int32_t max_col;
    uint32_t clamp_mask;

    if (ko <= 0) {
        return -1;
    }
    if (m <= row) {
        ud = UINT32_C(1);
    } else {
        ud = (uint32_t)(m - row);
    }

    in_table = safe_pqc_ct_le_u32(ud, (uint32_t)SAFE_MAYO_MAX_D);
    idx = safe_pqc_ct_select_u32(in_table, ud, UINT32_C(1));
    q = ((UINT32_C(32) * safe_mayo_splitrank_recip24[idx]) >> 24) & in_table;

    cand = (int32_t)row + (int32_t)q;
    max_col = (int32_t)ko - 1;
    clamp_mask = safe_pqc_ct_lt_i32(max_col, cand);
    return (int)(int32_t)safe_pqc_ct_select_u32(
        clamp_mask,
        (uint32_t)max_col,
        (uint32_t)cand
    );
}

/* =========================================================================
 * Portable C99 Constant-Time Nibblesliced Echelon Form & Linear Solver
 * ========================================================================= */

#define SAFE_MAYO_PACKED_LIMBS ((SAFE_MAYO_ACOLS_MAX + 15) >> 4)

static uint8_t safe_mayo_extract_nibble(const uint64_t *in, int index) {
    unsigned u = (unsigned)index;
    unsigned leg = u >> 4;
    unsigned shift = (u & 15U) << 2;
    return (uint8_t)((in[leg] >> shift) & UINT64_C(0x0F));
}

static void safe_mayo_pack_row(const uint8_t *in, uint64_t *out, int ncols) {
    int row_len = (ncols + 15) >> 4;
    int leg;
    for (leg = 0; leg < row_len; leg++) {
        uint64_t w = UINT64_C(0);
        int base = leg << 4;
        int k;
        for (k = 0; k < 16 && (base + k) < ncols; k++) {
            w |= ((uint64_t)(in[base + k] & 0x0FU)) << ((unsigned)k << 2);
        }
        out[leg] = w;
    }
}

static void safe_mayo_unpack_row(const uint64_t *in, uint8_t *out, int ncols) {
    int row_len = (ncols + 15) >> 4;
    int leg;
    for (leg = 0; leg < row_len; leg++) {
        uint64_t w = in[leg];
        int base = leg << 4;
        int k;
        for (k = 0; k < 16 && (base + k) < ncols; k++) {
            out[base + k] = (uint8_t)((w >> ((unsigned)k << 2)) & UINT64_C(0x0F));
        }
    }
}

/*
 * Multiplies a packed 16-nibble-per-uint64_t vector in[0..legs-1] by secret
 * GF(16) scalar a in [0, 15] and XOR-accumulates into acc[0..legs-1], using
 * strictly barriered 64-bit bitmasks and zero integer multiplies.
 */
static void safe_mayo_vec_mul_add_u64(
    int legs,
    const uint64_t *in,
    uint8_t a,
    uint64_t *acc
) {
    uint64_t ua = (uint64_t)a & UINT64_C(0x0F);
    uint64_t bm0 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (ua & UINT64_C(1)));
    uint64_t bm1 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 1) & UINT64_C(1)));
    uint64_t bm2 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 2) & UINT64_C(1)));
    uint64_t bm3 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 3) & UINT64_C(1)));
    int i;

    for (i = 0; i < legs; i++) {
        uint64_t v = in[i];
        uint64_t r = v & bm0;
        uint64_t msb;

        msb = v & UINT64_C(0x8888888888888888);
        v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
        r ^= v & bm1;

        msb = v & UINT64_C(0x8888888888888888);
        v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
        r ^= v & bm2;

        msb = v & UINT64_C(0x8888888888888888);
        v = ((v ^ msb) << 1) ^ (msb >> 3) ^ (msb >> 2);
        r ^= v & bm3;

        acc[i] ^= r;
    }
}

void safe_mayo_ef_ref(uint8_t *A, int nrows, int ncols) {
    SAFE_PQC_ALIGN64 uint64_t pivot_row_buf[SAFE_MAYO_PACKED_LIMBS];
    SAFE_PQC_ALIGN64 uint64_t pivot_row_norm[SAFE_MAYO_PACKED_LIMBS];
    SAFE_PQC_ALIGN64 uint64_t packed_A[SAFE_MAYO_PACKED_LIMBS * SAFE_MAYO_M_MAX];
    int row_len;
    int pivot_row = 0;
    int pivot_col;
    int i;

    if (A == NULL || nrows <= 0 || nrows > SAFE_MAYO_M_MAX ||
        ncols <= 0 || ncols > SAFE_MAYO_ACOLS_MAX) {
        return;
    }

    row_len = (ncols + 15) >> 4;
    memset(packed_A, 0, sizeof(packed_A));

    for (i = 0; i < nrows; i++) {
        safe_mayo_pack_row(A + (size_t)i * (size_t)ncols, packed_A + (size_t)i * (size_t)row_len, ncols);
    }

    for (pivot_col = 0; pivot_col < ncols; pivot_col++) {
        int lower = pivot_col + nrows - ncols;
        int upper = (nrows - 1 < pivot_col) ? (nrows - 1) : pivot_col;
        int search_end;
        uint8_t pivot = 0U;
        uint64_t pivot_is_zero = ~UINT64_C(0);
        uint32_t pivot_is_zero32;
        uint8_t inv;
        int row;

        if (lower < 0) {
            lower = 0;
        }
        search_end = upper + 32;
        if (search_end > nrows - 1) {
            search_end = nrows - 1;
        }

        for (i = 0; i < row_len; i++) {
            pivot_row_buf[i] = UINT64_C(0);
            pivot_row_norm[i] = UINT64_C(0);
        }

        for (row = lower; row <= search_end; row++) {
            uint64_t is_piv = safe_pqc_ct_mask64_from_u32(
                safe_pqc_ct_eq_u32((uint32_t)row, (uint32_t)pivot_row)
            );
            uint64_t gt_piv = safe_pqc_ct_mask64_from_u32(
                safe_pqc_ct_lt_i32((int32_t)pivot_row, (int32_t)row)
            );
            uint64_t sel = SAFE_PQC_BARRIER_U64(is_piv | (gt_piv & pivot_is_zero));
            const uint64_t *src_row = packed_A + (size_t)row * (size_t)row_len;
            int j;

            for (j = 0; j < row_len; j++) {
                pivot_row_buf[j] ^= sel & src_row[j];
            }
            pivot = safe_mayo_extract_nibble(pivot_row_buf, pivot_col);
            pivot_is_zero = safe_pqc_ct_is_zero_u64((uint64_t)pivot);
        }

        inv = safe_mayo_gf16_inv(pivot);
        safe_mayo_vec_mul_add_u64(row_len, pivot_row_buf, inv, pivot_row_norm);

        pivot_is_zero32 = safe_pqc_ct_is_zero_u32((uint32_t)pivot);
        for (row = lower; row <= upper; row++) {
            uint32_t eq32 = safe_pqc_ct_eq_u32((uint32_t)row, (uint32_t)pivot_row);
            uint64_t do_copy = safe_pqc_ct_mask64_from_u32(eq32 & ~pivot_is_zero32);
            uint64_t *dst_row = packed_A + (size_t)row * (size_t)row_len;
            int col;

            for (col = 0; col < row_len; col++) {
                dst_row[col] ^= do_copy & (dst_row[col] ^ pivot_row_norm[col]);
            }
        }

        for (row = lower; row < nrows; row++) {
            uint32_t below32 = safe_pqc_ct_lt_i32((int32_t)pivot_row, (int32_t)row);
            uint8_t below8 = (uint8_t)(below32 & UINT32_C(0x0F));
            uint64_t *dst_row = packed_A + (size_t)row * (size_t)row_len;
            uint8_t elt = safe_mayo_extract_nibble(dst_row, pivot_col);

            safe_mayo_vec_mul_add_u64(row_len, pivot_row_norm, (uint8_t)(below8 & elt), dst_row);
        }

        pivot_row += (int)(SAFE_PQC_BARRIER_U32((~pivot_is_zero32) & UINT32_C(1)));
    }

    for (i = 0; i < nrows; i++) {
        safe_mayo_unpack_row(
            packed_A + (size_t)i * (size_t)row_len,
            A + (size_t)i * (size_t)ncols,
            ncols
        );
    }

    safe_pqc_zeroize(pivot_row_buf, sizeof(pivot_row_buf));
    safe_pqc_zeroize(pivot_row_norm, sizeof(pivot_row_norm));
    safe_pqc_zeroize(packed_A, sizeof(packed_A));
}

int safe_mayo_sample_solution_ref(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
) {
    int m;
    int ko;
    int A_cols;
    uint8_t Ar[SAFE_MAYO_M_MAX];
    uint32_t full_rank = UINT32_C(0);
    int i;
    int j;
    int row;

    if (p == NULL || A == NULL || y == NULL || r == NULL || x == NULL) {
        return 0;
    }

    m = p->m;
    ko = p->k * p->o;
    A_cols = ko + 1;
    if (m <= 0 || m > SAFE_MAYO_M_MAX || ko <= 0 || ko > SAFE_MAYO_KO_MAX) {
        return 0;
    }

    /* Copy exact ko bytes of randomness r into x[0..ko-1]. */
    for (i = 0; i < ko; i++) {
        x[i] = (uint8_t)(r[i] & 0x0FU);
    }

    /* Compute Ar = A[:, 0..ko-1] * r[0..ko-1] reading strictly r[0..ko-1]. */
    for (i = 0; i < m; i++) {
        const uint8_t *A_row = A + (size_t)i * (size_t)A_cols;
        uint8_t acc = 0U;
        for (j = 0; j < ko; j++) {
            acc ^= safe_mayo_gf16_mul(A_row[j], r[j]);
        }
        Ar[i] = acc;
    }

    /* Place y - Ar into the augmented RHS column ko of A. */
    for (i = 0; i < m; i++) {
        A[(size_t)i * (size_t)A_cols + (size_t)ko] = safe_mayo_gf16_sub(y[i], Ar[i]);
    }
    safe_pqc_zeroize(Ar, sizeof(Ar));

    safe_mayo_ef_ref(A, m, A_cols);

    for (i = 0; i < ko; i++) {
        full_rank |= (uint32_t)(A[(size_t)(m - 1) * (size_t)A_cols + (size_t)i] & 0x0FU);
    }
    if (full_rank == UINT32_C(0)) {
        safe_pqc_zeroize(A, (size_t)m * (size_t)A_cols);
        safe_pqc_zeroize(x, (size_t)ko);
        safe_pqc_wipe_stack(4096U);
        return 0;
    }

    /* Constant-time back-substitution strictly bounded to col <= ko - 1 and idx < row. */
    for (row = m - 1; row >= 0; row--) {
        uint32_t finished = UINT32_C(0);
        int col_upper = safe_mayo_backsub_bound(row, m, ko);
        int col;

        for (col = row; col <= col_upper; col++) {
            uint8_t elt = (uint8_t)(A[(size_t)row * (size_t)A_cols + (size_t)col] & 0x0FU);
            uint32_t nz_mask = ~safe_pqc_ct_is_zero_u32((uint32_t)elt);
            uint32_t correct = SAFE_PQC_BARRIER_U32(nz_mask & ~finished);
            uint8_t rhs_val = (uint8_t)(A[(size_t)row * (size_t)A_cols + (size_t)ko] & 0x0FU);
            uint8_t u = (uint8_t)((uint32_t)rhs_val & correct);

            /* col <= col_upper <= ko - 1 strictly prevents x[ko] OOB access. */
            x[col] ^= u;

            for (i = 0; i + 8 <= row; i += 8) {
                uint64_t tmp =
                    ((uint64_t)A[(size_t)(i + 0) * (size_t)A_cols + (size_t)col] <<  0) |
                    ((uint64_t)A[(size_t)(i + 1) * (size_t)A_cols + (size_t)col] <<  8) |
                    ((uint64_t)A[(size_t)(i + 2) * (size_t)A_cols + (size_t)col] << 16) |
                    ((uint64_t)A[(size_t)(i + 3) * (size_t)A_cols + (size_t)col] << 24) |
                    ((uint64_t)A[(size_t)(i + 4) * (size_t)A_cols + (size_t)col] << 32) |
                    ((uint64_t)A[(size_t)(i + 5) * (size_t)A_cols + (size_t)col] << 40) |
                    ((uint64_t)A[(size_t)(i + 6) * (size_t)A_cols + (size_t)col] << 48) |
                    ((uint64_t)A[(size_t)(i + 7) * (size_t)A_cols + (size_t)col] << 56);
                tmp = safe_mayo_mul_fx8(u, tmp);
                A[(size_t)(i + 0) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >>  0) & 0x0FU);
                A[(size_t)(i + 1) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >>  8) & 0x0FU);
                A[(size_t)(i + 2) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 16) & 0x0FU);
                A[(size_t)(i + 3) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 24) & 0x0FU);
                A[(size_t)(i + 4) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 32) & 0x0FU);
                A[(size_t)(i + 5) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 40) & 0x0FU);
                A[(size_t)(i + 6) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 48) & 0x0FU);
                A[(size_t)(i + 7) * (size_t)A_cols + (size_t)ko] ^= (uint8_t)((tmp >> 56) & 0x0FU);
            }
            if (i < row) {
                uint64_t tmp = UINT64_C(0);
                int k;
                for (k = 0; i + k < row; k++) {
                    tmp |= ((uint64_t)A[(size_t)(i + k) * (size_t)A_cols + (size_t)col])
                           << ((unsigned)k << 3);
                }
                tmp = safe_mayo_mul_fx8(u, tmp);
                for (k = 0; i + k < row; k++) {
                    A[(size_t)(i + k) * (size_t)A_cols + (size_t)ko] ^=
                        (uint8_t)((tmp >> ((unsigned)k << 3)) & 0x0FU);
                }
            }

            finished = SAFE_PQC_BARRIER_U32(finished | correct);
        }
    }

    safe_pqc_zeroize(A, (size_t)m * (size_t)A_cols);
    safe_pqc_wipe_stack(4096U);
    return 1;
}

/* =========================================================================
 * Guarded x86-64 AVX2 Fast Path (Zero EVEX, Zero DIV, Zero Secret Shifts)
 * ========================================================================= */

#if defined(SAFE_MAYO_HAVE_AVX2)

#define SAFE_MAYO_AVX_MAX_REGS ((SAFE_MAYO_ACOLS_MAX + 31) >> 5)
#define SAFE_MAYO_AVX_BS_CHUNKS ((SAFE_MAYO_M_MAX + 31) >> 5)
#define SAFE_MAYO_AVX_BS_STRIDE (SAFE_MAYO_AVX_BS_CHUNKS * 32)

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_gf16_log[32] = {
    0xd0, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12,
    0xd0, 0, 1, 4, 2, 8, 5, 10, 3, 14, 9, 7, 6, 13, 11, 12
};

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_gf16_alog[32] = {
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 0,
    1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9, 0
};

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_lane_idx64[64] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
};

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_lt_mask32[64] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

SAFE_PQC_INLINE uint8_t safe_mayo_inv_avx2(uint8_t a) {
    const __m128i tab = _mm_setr_epi8(
        0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8
    );
    __m128i idx = _mm_set1_epi8((char)(a & 0x0FU));
    return (uint8_t)((uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(tab, idx)) & 0x0FU);
}

SAFE_PQC_INLINE __m256i safe_mayo_multab_bb_avx2(__m256i bb) {
    const __m256i logt = _mm256_load_si256((const __m256i *)(const void *)safe_mayo_gf16_log);
    const __m256i alog = _mm256_load_si256((const __m256i *)(const void *)safe_mayo_gf16_alog);
    __m256i idx = _mm256_add_epi8(logt, _mm256_shuffle_epi8(logt, bb));
    idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
    return _mm256_shuffle_epi8(alog, idx);
}

SAFE_PQC_INLINE __m256i safe_mayo_multab_avx2(uint8_t b) {
    return safe_mayo_multab_bb_avx2(_mm256_set1_epi8((char)(b & 0x0FU)));
}

SAFE_PQC_INLINE __m256i safe_mayo_multab_x2_avx2(uint8_t b0, uint8_t b1) {
    __m128i lo = _mm_set1_epi8((char)(b0 & 0x0FU));
    __m128i hi = _mm_set1_epi8((char)(b1 & 0x0FU));
    __m256i bb = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    return safe_mayo_multab_bb_avx2(bb);
}

SAFE_PQC_INLINE void safe_mayo_bits_to_bytes_avx2(uint64_t bits, uint8_t out[64]) {
    const __m256i b = _mm256_set1_epi64x((long long)bits);
    const __m256i bit = _mm256_set1_epi64x((long long)UINT64_C(0x8040201008040201));
    const __m256i lo = _mm256_setr_epi64x(
        0LL,
        (long long)UINT64_C(0x0101010101010101),
        (long long)UINT64_C(0x0202020202020202),
        (long long)UINT64_C(0x0303030303030303)
    );
    const __m256i hi = _mm256_add_epi8(lo, _mm256_set1_epi8(4));
    __m256i m0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, lo), bit), bit);
    __m256i m1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, hi), bit), bit);
    _mm256_storeu_si256((__m256i *)(void *)out, m0);
    _mm256_storeu_si256((__m256i *)(void *)(out + 32), m1);
}

/*
 * Data-oblivious SIMD lane comparison replacing upstream's secret shift count
 * ((~0ULL) << (ef_d & ~(ef_d >> 63))). Bit i (0 <= i < 64) is 1 iff
 * base + i >= pivot_row, using vector byte comparisons with zero variable shifts.
 */
SAFE_PQC_INLINE uint64_t safe_mayo_ge_bits_avx2(int base, int pivot_row) {
    int32_t d = (int32_t)pivot_row - (int32_t)base;
    uint32_t neg_m = safe_pqc_ct_lt_i32(d, 0);
    uint32_t d_pos = safe_pqc_ct_select_u32(neg_m, UINT32_C(0), (uint32_t)d);
    uint32_t hi_m = safe_pqc_ct_lt_u32(UINT32_C(64), d_pos);
    uint8_t d_clamped = (uint8_t)safe_pqc_ct_select_u32(hi_m, UINT32_C(64), d_pos);
    const __m256i dv = _mm256_set1_epi8((char)d_clamped);
    const __m256i idx0 = _mm256_load_si256((const __m256i *)(const void *)safe_mayo_lane_idx64);
    const __m256i idx1 = _mm256_load_si256((const __m256i *)(const void *)(safe_mayo_lane_idx64 + 32));
    uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(idx0, dv), idx0));
    uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(idx1, dv), idx1));
    return SAFE_PQC_BARRIER_U64((uint64_t)m0 | ((uint64_t)m1 << 32));
}

static void safe_mayo_ef_avx2(uint8_t *A, int nrows, int ncols) {
    SAFE_PQC_ALIGN64 __m256i pivot_row_vec[SAFE_MAYO_AVX_MAX_REGS];
    SAFE_PQC_ALIGN64 __m256i A_avx[SAFE_MAYO_AVX_MAX_REGS * SAFE_MAYO_M_MAX];
    SAFE_PQC_ALIGN64 uint8_t ef_val[64];
    SAFE_PQC_ALIGN64 uint8_t ef_sel[64];
    uint8_t *A_bytes = (uint8_t *)A_avx;
    int regs_per_row;
    int max_cols;
    int col_off;
    int pivot_row = 0;
    int pivot_col;
    int i;

    if (A == NULL || nrows <= 0 || nrows > SAFE_MAYO_M_MAX ||
        ncols <= 0 || ncols > SAFE_MAYO_ACOLS_MAX) {
        return;
    }
    if (ncols - nrows > 31) {
        safe_mayo_ef_ref(A, nrows, ncols);
        return;
    }

    regs_per_row = (ncols + 31) >> 5;
    max_cols = regs_per_row << 5;
    col_off = max_cols - ncols;

    memset(A_avx, 0, (size_t)nrows * (size_t)max_cols);
    memset(ef_val, 0, sizeof(ef_val));
    memset(ef_sel, 0, sizeof(ef_sel));

    {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        int j;
        for (i = 0; i < nrows; i++) {
            __m256i *row_vec = A_avx + (size_t)i * (size_t)regs_per_row;
            memcpy(
                A_bytes + (size_t)i * (size_t)max_cols + (size_t)col_off,
                A + (size_t)i * (size_t)ncols,
                (size_t)ncols
            );
            for (j = 0; j < regs_per_row; j++) {
                row_vec[j] = _mm256_and_si256(row_vec[j], mask0f);
            }
        }
    }

    for (pivot_col = col_off; pivot_col < max_cols; pivot_col++) {
        int pcr = (int)((unsigned)pivot_col >> 5);
        int lower = pivot_col + nrows - max_cols;
        int upper = pivot_col - col_off;
        int ef_last;
        int ef_n;
        const __m256i z = _mm256_setzero_si256();
        uint32_t nz0;
        uint32_t nz1;
        uint64_t ef_nz;
        uint64_t n_mask;
        uint64_t ef_cand;
        uint64_t nz_cand;
        uint64_t ef_first;
        uint64_t ef_pfx;
        uint8_t pivot;
        uint32_t pivot_is_zero;
        uint8_t inv;
        __m256i inv_tab;
        int row;
        int j;

        if (lower < 0) {
            lower = 0;
        }
        if (upper > nrows - 1) {
            upper = nrows - 1;
        }
        ef_last = upper + 32;
        if (ef_last > nrows - 1) {
            ef_last = nrows - 1;
        }
        if (ef_last > lower + 63) {
            ef_last = lower + 63;
        }
        ef_n = ef_last - lower + 1;

        for (j = pcr; j < regs_per_row; j++) {
            pivot_row_vec[j] = z;
        }

        for (i = 0; i < ef_n; i++) {
            ef_val[i] = (uint8_t)(A_bytes[(size_t)(lower + i) * (size_t)max_cols + (size_t)pivot_col] & 0x0FU);
        }
        for (; i < 64; i++) {
            ef_val[i] = 0U;
        }

        nz0 = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i *)(const void *)ef_val), z));
        nz1 = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i *)(const void *)(ef_val + 32)), z));
        ef_nz = (uint64_t)nz0 | ((uint64_t)nz1 << 32);

        n_mask = (ef_n >= 64) ? (~UINT64_C(0)) : ((UINT64_C(1) << (unsigned)ef_n) - UINT64_C(1));
        ef_cand = safe_mayo_ge_bits_avx2(lower, pivot_row) & n_mask;
        nz_cand = ef_nz & ef_cand;
        ef_first = nz_cand & (UINT64_C(0) - nz_cand);
        ef_pfx = SAFE_PQC_BARRIER_U64(ef_cand & (ef_first | (ef_first - UINT64_C(1))));
        safe_mayo_bits_to_bytes_avx2(ef_pfx, ef_sel);

        for (i = 0; i < ef_n; i++) {
            __m256i mask = _mm256_set1_epi8((char)ef_sel[i]);
            const __m256i *src_r = A_avx + (size_t)(lower + i) * (size_t)regs_per_row;
            for (j = pcr; j < regs_per_row; j++) {
                pivot_row_vec[j] = _mm256_xor_si256(
                    pivot_row_vec[j],
                    _mm256_and_si256(mask, src_r[j])
                );
            }
        }

        pivot = (uint8_t)(((const uint8_t *)pivot_row_vec)[pivot_col] & 0x0FU);
        pivot_is_zero = safe_pqc_ct_is_zero_u32((uint32_t)pivot);

        inv = safe_mayo_inv_avx2(pivot);
        inv_tab = safe_mayo_multab_avx2(inv);
        for (j = pcr; j < regs_per_row; j++) {
            pivot_row_vec[j] = _mm256_shuffle_epi8(inv_tab, pivot_row_vec[j]);
        }

        for (row = lower; row <= upper; row++) {
            uint32_t below32 = safe_pqc_ct_lt_i32((int32_t)pivot_row, (int32_t)row);
            uint32_t eq32 = safe_pqc_ct_eq_u32((uint32_t)row, (uint32_t)pivot_row);
            uint32_t copy32 = SAFE_PQC_BARRIER_U32(eq32 & ~pivot_is_zero);
            uint8_t elt = A_bytes[(size_t)row * (size_t)max_cols + (size_t)pivot_col];
            __m256i multab = safe_mayo_multab_avx2((uint8_t)(elt & (uint8_t)below32));
            __m256i wmask = _mm256_set1_epi32((int)copy32);
            __m256i *dst_r = A_avx + (size_t)row * (size_t)regs_per_row;

            for (j = pcr; j < regs_per_row; j++) {
                __m256i blended = _mm256_blendv_epi8(dst_r[j], pivot_row_vec[j], wmask);
                dst_r[j] = _mm256_xor_si256(blended, _mm256_shuffle_epi8(multab, pivot_row_vec[j]));
            }
        }

        for (; row + 1 < nrows; row += 2) {
            uint8_t e0 = A_bytes[(size_t)row * (size_t)max_cols + (size_t)pivot_col];
            uint8_t e1 = A_bytes[(size_t)(row + 1) * (size_t)max_cols + (size_t)pivot_col];
            __m256i mt = safe_mayo_multab_x2_avx2(e0, e1);
            __m256i mt0 = _mm256_permute4x64_epi64(mt, 0x44);
            __m256i mt1 = _mm256_permute4x64_epi64(mt, 0xEE);
            __m256i *r0 = A_avx + (size_t)row * (size_t)regs_per_row;
            __m256i *r1 = A_avx + (size_t)(row + 1) * (size_t)regs_per_row;

            for (j = pcr; j < regs_per_row; j++) {
                r0[j] = _mm256_xor_si256(r0[j], _mm256_shuffle_epi8(mt0, pivot_row_vec[j]));
                r1[j] = _mm256_xor_si256(r1[j], _mm256_shuffle_epi8(mt1, pivot_row_vec[j]));
            }
        }
        if (row < nrows) {
            uint8_t e0 = A_bytes[(size_t)row * (size_t)max_cols + (size_t)pivot_col];
            __m256i mt0 = safe_mayo_multab_avx2(e0);
            __m256i *r0 = A_avx + (size_t)row * (size_t)regs_per_row;
            for (j = pcr; j < regs_per_row; j++) {
                r0[j] = _mm256_xor_si256(r0[j], _mm256_shuffle_epi8(mt0, pivot_row_vec[j]));
            }
        }

        pivot_row += (int)(SAFE_PQC_BARRIER_U32((~pivot_is_zero) & UINT32_C(1)));
    }

    for (i = 0; i < nrows; i++) {
        memcpy(
            A + (size_t)i * (size_t)ncols,
            A_bytes + (size_t)i * (size_t)max_cols + (size_t)col_off,
            (size_t)ncols
        );
    }

    safe_pqc_zeroize(pivot_row_vec, sizeof(pivot_row_vec));
    safe_pqc_zeroize(ef_val, sizeof(ef_val));
    safe_pqc_zeroize(ef_sel, sizeof(ef_sel));
    safe_pqc_zeroize(A_avx, (size_t)nrows * (size_t)max_cols);
}

/*
 * Tail-safe AVX2 matrix-vector product Ar = A[:, 0..ko-1] * r[0..ko-1].
 * Reads strictly r[0..ko-1] and A[i * A_cols + 0 .. ko-1] (0 OOB reads).
 */
static void safe_mayo_mat_vec_mul_avx2(
    const uint8_t *A,
    const uint8_t *r,
    uint8_t *Ar,
    int m,
    int ko,
    int A_cols
) {
    const __m256i logt = _mm256_load_si256((const __m256i *)(const void *)safe_mayo_gf16_log);
    const __m256i alog = _mm256_load_si256((const __m256i *)(const void *)safe_mayo_gf16_alog);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    SAFE_PQC_ALIGN64 uint8_t rpad[SAFE_MAYO_AVX_MAX_REGS * 32];
    SAFE_PQC_ALIGN64 uint8_t tail_buf[32];
    __m256i logr[SAFE_MAYO_AVX_MAX_REGS];
    int mv_regs = (ko + 31) >> 5;
    int full_regs = ko >> 5;
    int tail_bytes = ko & 31;
    int i;
    int j;

    memset(rpad, 0, sizeof(rpad));
    memset(tail_buf, 0, sizeof(tail_buf));
    for (i = 0; i < ko; i++) {
        rpad[i] = (uint8_t)(r[i] & 0x0FU);
    }
    for (j = 0; j < mv_regs; j++) {
        logr[j] = _mm256_shuffle_epi8(logt, _mm256_load_si256((const __m256i *)(const void *)(rpad + 32 * j)));
    }

    for (i = 0; i < m; i++) {
        const uint8_t *A_row = A + (size_t)i * (size_t)A_cols;
        __m256i acc = _mm256_setzero_si256();
        __m128i h;

        for (j = 0; j < full_regs; j++) {
            __m256i av = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(const void *)(A_row + 32 * j)), mask0f);
            __m256i idx = _mm256_add_epi8(_mm256_shuffle_epi8(logt, av), logr[j]);
            idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
            acc = _mm256_xor_si256(acc, _mm256_shuffle_epi8(alog, idx));
        }
        if (tail_bytes > 0) {
            __m256i av;
            __m256i idx;
            for (j = 0; j < tail_bytes; j++) {
                tail_buf[j] = (uint8_t)(A_row[32 * full_regs + j] & 0x0FU);
            }
            av = _mm256_load_si256((const __m256i *)(const void *)tail_buf);
            idx = _mm256_add_epi8(_mm256_shuffle_epi8(logt, av), logr[full_regs]);
            idx = _mm256_min_epu8(idx, _mm256_sub_epi8(idx, _mm256_set1_epi8(15)));
            acc = _mm256_xor_si256(acc, _mm256_shuffle_epi8(alog, idx));
        }

        h = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 8));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 4));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 2));
        h = _mm_xor_si128(h, _mm_srli_si128(h, 1));
        Ar[i] = (uint8_t)((uint32_t)_mm_cvtsi128_si32(h) & 0x0FU);
    }

    safe_pqc_zeroize(tail_buf, sizeof(tail_buf));
    safe_pqc_zeroize(rpad, sizeof(rpad));
    safe_pqc_zeroize(logr, sizeof(logr));
}

static void safe_mayo_transpose_16x16_sse(
    const uint8_t *src,
    int ss,
    uint8_t *dst,
    int ds
) {
    __m128i r[16];
    __m128i t[16];
    int i;
    int g;
    int h;
    int j;

    {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (i = 0; i < 16; i++) {
            r[i] = _mm_and_si128(
                _mm_loadu_si128((const __m128i *)(const void *)(src + (size_t)i * (size_t)ss)),
                mask0f
            );
        }
    }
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
    for (i = 0; i < 16; i++) {
        _mm_storeu_si128((__m128i *)(void *)(dst + (size_t)i * (size_t)ds), r[i]);
    }
    safe_pqc_zeroize(r, sizeof(r));
    safe_pqc_zeroize(t, sizeof(t));
}

static void safe_mayo_backsub_avx2(
    const uint8_t *A,
    uint8_t *x,
    int m,
    int ko,
    int A_cols
) {
    SAFE_PQC_ALIGN64 uint8_t y_bs[SAFE_MAYO_AVX_BS_STRIDE];
    SAFE_PQC_ALIGN64 uint8_t T[SAFE_MAYO_KO_MAX * SAFE_MAYO_AVX_BS_STRIDE];
    int bs_chunks = (m + 31) >> 5;
    int bs_stride = bs_chunks << 5;
    int i;
    int col;
    int row;

    memset(y_bs, 0, (size_t)bs_stride);
    for (i = 0; i < m; i++) {
        y_bs[i] = (uint8_t)(A[(size_t)i * (size_t)A_cols + (size_t)ko] & 0x0FU);
    }

    for (col = 0; col < ko; col++) {
        memset(T + (size_t)col * (size_t)bs_stride + (size_t)m, 0, (size_t)(bs_stride - m));
    }

    if (m >= 16 && ko >= 16) {
        int nbc = (ko + 15) >> 4;
        int nbr = (m + 15) >> 4;
        int bc;
        int br;
        for (bc = 0; bc < nbc; bc++) {
            int c0 = (bc * 16 < ko - 16) ? (bc * 16) : (ko - 16);
            for (br = 0; br < nbr; br++) {
                int r0 = (br * 16 < m - 16) ? (br * 16) : (m - 16);
                safe_mayo_transpose_16x16_sse(
                    A + (size_t)r0 * (size_t)A_cols + (size_t)c0,
                    A_cols,
                    T + (size_t)c0 * (size_t)bs_stride + (size_t)r0,
                    bs_stride
                );
            }
        }
    } else {
        for (col = 0; col < ko; col++) {
            for (i = 0; i < m; i++) {
                T[(size_t)col * (size_t)bs_stride + (size_t)i] =
                    (uint8_t)(A[(size_t)i * (size_t)A_cols + (size_t)col] & 0x0FU);
            }
        }
    }

    for (row = m - 1; row >= 0; row--) {
        uint32_t finished = UINT32_C(0);
        int col_upper = safe_mayo_backsub_bound(row, m, ko);
        int full = (int)((unsigned)row >> 5);
        int rem = (int)((unsigned)row & 31U);

        for (col = row; col <= col_upper; col++) {
            uint8_t elt = (uint8_t)(A[(size_t)row * (size_t)A_cols + (size_t)col] & 0x0FU);
            uint32_t nz_mask = ~safe_pqc_ct_is_zero_u32((uint32_t)elt);
            uint32_t correct = SAFE_PQC_BARRIER_U32(nz_mask & ~finished);
            uint8_t u = (uint8_t)((uint32_t)y_bs[row] & correct);
            __m256i tab = safe_mayo_multab_avx2(u);
            const uint8_t *src = T + (size_t)col * (size_t)bs_stride;
            int c;

            x[col] ^= u;

            for (c = 0; c < full; c++) {
                __m256i yv = _mm256_load_si256((const __m256i *)(const void *)(y_bs + 32 * c));
                __m256i cv = _mm256_loadu_si256((const __m256i *)(const void *)(src + 32 * c));
                _mm256_store_si256((__m256i *)(void *)(y_bs + 32 * c), _mm256_xor_si256(yv, _mm256_shuffle_epi8(tab, cv)));
            }
            if (rem != 0) {
                __m256i mask = _mm256_loadu_si256((const __m256i *)(const void *)(safe_mayo_lt_mask32 + 32 - rem));
                __m256i yv = _mm256_load_si256((const __m256i *)(const void *)(y_bs + 32 * full));
                __m256i cv = _mm256_loadu_si256((const __m256i *)(const void *)(src + 32 * full));
                __m256i prod = _mm256_and_si256(_mm256_shuffle_epi8(tab, cv), mask);
                _mm256_store_si256((__m256i *)(void *)(y_bs + 32 * full), _mm256_xor_si256(yv, prod));
            }

            finished = SAFE_PQC_BARRIER_U32(finished | correct);
        }
    }

    safe_pqc_zeroize(y_bs, sizeof(y_bs));
    safe_pqc_zeroize(T, (size_t)ko * (size_t)bs_stride);
}

#elif defined(SAFE_MAYO_HAVE_NEON)

/* =========================================================================
 * Guarded ARM64 NEON Fast Path (Zero DIV, Tail-Safe Vector Loads, Barriers)
 * ========================================================================= */

#define SAFE_MAYO_NEON_MAX_REGS ((SAFE_MAYO_ACOLS_MAX + 15) >> 4)
#define SAFE_MAYO_NEON_BS_CHUNKS ((SAFE_MAYO_M_MAX + 15) >> 4)
#define SAFE_MAYO_NEON_BS_STRIDE (SAFE_MAYO_NEON_BS_CHUNKS * 16)

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_gf16_reduce_neon[16] = {
    0x00, 0x13, 0x26, 0x35, 0x4c, 0x5f, 0x6a, 0x79,
    0x8b, 0x98, 0xad, 0xbe, 0xc7, 0xd4, 0xe1, 0xf2
};

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_0_f_neon[16] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};

SAFE_PQC_ALIGN64 static const uint8_t safe_mayo_lt_mask16[32] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

SAFE_PQC_INLINE uint8_t safe_mayo_inv_neon(uint8_t a) {
    static const uint8_t tab[16] = {
        0, 1, 9, 14, 13, 11, 7, 6, 15, 2, 12, 5, 10, 4, 3, 8
    };
    uint8x16_t idx = vdupq_n_u8((uint8_t)(a & 0x0FU));
    return (uint8_t)(vgetq_lane_u8(vqtbl1q_u8(vld1q_u8(tab), idx), 0) & 0x0FU);
}

SAFE_PQC_INLINE uint8x16_t safe_mayo_mul_unpack_neon(
    uint8x16_t a0,
    uint8x16_t b0,
    uint8x16_t tab_reduce
) {
    uint8x16_t ab = vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(a0), vreinterpretq_p8_u8(b0)));
    return veorq_u8(ab, vqtbl1q_u8(tab_reduce, vshrq_n_u8(ab, 4)));
}

SAFE_PQC_INLINE uint8x16_t safe_mayo_multab_neon(uint8_t b) {
    uint8x16_t tab_reduce = vld1q_u8(safe_mayo_gf16_reduce_neon);
    uint8x16_t tab_0_f = vld1q_u8(safe_mayo_0_f_neon);
    return safe_mayo_mul_unpack_neon(vdupq_n_u8((uint8_t)(b & 0x0FU)), tab_0_f, tab_reduce);
}

static void safe_mayo_row_masks_neon(int pivot_row, int nrows, uint32_t *eq, uint32_t *gt) {
    static const int32_t lane0123[4] = {0, 1, 2, 3};
    const int32x4_t pr = vdupq_n_s32(pivot_row);
    const int32x4_t base = vld1q_s32(lane0123);
    int r;
    for (r = 0; r < nrows; r += 4) {
        int32x4_t rows = vaddq_s32(base, vdupq_n_s32(r));
        vst1q_u32(eq + r, vceqq_s32(rows, pr));
        vst1q_u32(gt + r, vcgtq_s32(rows, pr));
    }
}

static void safe_mayo_ef_neon(uint8_t *A, int nrows, int ncols) {
    SAFE_PQC_ALIGN64 uint8x16_t pivot_row_vec[SAFE_MAYO_NEON_MAX_REGS];
    SAFE_PQC_ALIGN64 uint8x16_t A_neon[SAFE_MAYO_NEON_MAX_REGS * SAFE_MAYO_M_MAX];
    uint32_t eq32[SAFE_MAYO_M_MAX + 8];
    uint32_t gt32[SAFE_MAYO_M_MAX + 8];
    uint32_t ef_sel[SAFE_MAYO_M_MAX];
    uint8_t *A_bytes = (uint8_t *)A_neon;
    int regs_per_row;
    int max_cols;
    int col_off;
    int pivot_row = 0;
    int pivot_col;
    int i;

    if (A == NULL || nrows <= 0 || nrows > SAFE_MAYO_M_MAX ||
        ncols <= 0 || ncols > SAFE_MAYO_ACOLS_MAX) {
        return;
    }
    if (ncols - nrows > 31) {
        safe_mayo_ef_ref(A, nrows, ncols);
        return;
    }

    regs_per_row = (ncols + 15) >> 4;
    max_cols = regs_per_row << 4;
    col_off = max_cols - ncols;

    memset(A_neon, 0, (size_t)nrows * (size_t)max_cols);
    memset(eq32, 0, sizeof(eq32));
    memset(gt32, 0, sizeof(gt32));
    memset(ef_sel, 0, sizeof(ef_sel));

    for (i = 0; i < nrows; i++) {
        int c;
        uint8_t *dst_row = A_bytes + (size_t)i * (size_t)max_cols + (size_t)col_off;
        const uint8_t *src_row = A + (size_t)i * (size_t)ncols;
        for (c = 0; c < ncols; c++) {
            dst_row[c] = (uint8_t)(src_row[c] & 0x0FU);
        }
    }

    for (pivot_col = col_off; pivot_col < max_cols; pivot_col++) {
        int pcr = (int)((unsigned)pivot_col >> 4);
        int lower = pivot_col + nrows - max_cols;
        int upper = pivot_col - col_off;
        int ef_last;
        uint8_t pivot = 0U;
        uint32_t still_zero = ~UINT32_C(0);
        uint32_t pivot_is_zero;
        uint8_t inv;
        uint8x16_t inv_tab;
        int row;
        int j;

        if (lower < 0) {
            lower = 0;
        }
        if (upper > nrows - 1) {
            upper = nrows - 1;
        }
        ef_last = upper + 32;
        if (ef_last > nrows - 1) {
            ef_last = nrows - 1;
        }

        safe_mayo_row_masks_neon(pivot_row, nrows, eq32, gt32);

        for (j = pcr; j < regs_per_row; j++) {
            pivot_row_vec[j] = vdupq_n_u8(0U);
        }

        for (row = lower; row <= ef_last; row++) {
            uint8_t val = (uint8_t)(A_bytes[(size_t)row * (size_t)max_cols + (size_t)pivot_col] & 0x0FU);
            uint32_t eq = SAFE_PQC_BARRIER_U32(eq32[row]);
            uint32_t gt = SAFE_PQC_BARRIER_U32(gt32[row]);
            uint32_t m = SAFE_PQC_BARRIER_U32(eq | (gt & still_zero));
            ef_sel[row] = m;
            pivot ^= (uint8_t)(m & (uint32_t)val);
            still_zero &= safe_pqc_ct_is_zero_u32((uint32_t)val) | ~(eq | gt);
        }

        pivot_is_zero = safe_pqc_ct_is_zero_u32((uint32_t)pivot);
        for (row = lower; row <= ef_last; row++) {
            uint8x16_t mask = vdupq_n_u8((uint8_t)ef_sel[row]);
            const uint8x16_t *src_r = A_neon + (size_t)row * (size_t)regs_per_row;
            for (j = pcr; j < regs_per_row; j++) {
                pivot_row_vec[j] = veorq_u8(pivot_row_vec[j], vandq_u8(mask, src_r[j]));
            }
        }

        inv = safe_mayo_inv_neon(pivot);
        inv_tab = safe_mayo_multab_neon(inv);
        for (j = pcr; j < regs_per_row; j++) {
            pivot_row_vec[j] = vqtbl1q_u8(inv_tab, pivot_row_vec[j]);
        }

        for (row = lower; row < nrows; row++) {
            uint8_t below8 = (uint8_t)SAFE_PQC_BARRIER_U32(gt32[row]);
            uint8_t elt = A_bytes[(size_t)row * (size_t)max_cols + (size_t)pivot_col];
            uint8x16_t multab = safe_mayo_multab_neon((uint8_t)(below8 & elt));
            uint8x16_t *dst_r = A_neon + (size_t)row * (size_t)regs_per_row;

            if (row <= upper) {
                uint32_t copy32 = SAFE_PQC_BARRIER_U32(eq32[row] & ~pivot_is_zero);
                uint8x16_t wmask = vdupq_n_u8((uint8_t)copy32);
                for (j = pcr; j < regs_per_row; j++) {
                    uint8x16_t blended = vbslq_u8(wmask, pivot_row_vec[j], dst_r[j]);
                    dst_r[j] = veorq_u8(blended, vqtbl1q_u8(multab, pivot_row_vec[j]));
                }
            } else {
                for (j = pcr; j < regs_per_row; j++) {
                    dst_r[j] = veorq_u8(dst_r[j], vqtbl1q_u8(multab, pivot_row_vec[j]));
                }
            }
        }

        pivot_row += (int)(SAFE_PQC_BARRIER_U32((~pivot_is_zero) & UINT32_C(1)));
    }

    for (i = 0; i < nrows; i++) {
        memcpy(
            A + (size_t)i * (size_t)ncols,
            A_bytes + (size_t)i * (size_t)max_cols + (size_t)col_off,
            (size_t)ncols
        );
    }

    safe_pqc_zeroize(pivot_row_vec, sizeof(pivot_row_vec));
    safe_pqc_zeroize(eq32, sizeof(eq32));
    safe_pqc_zeroize(gt32, sizeof(gt32));
    safe_pqc_zeroize(ef_sel, sizeof(ef_sel));
    safe_pqc_zeroize(A_neon, (size_t)nrows * (size_t)max_cols);
}

static void safe_mayo_mat_vec_mul_neon(
    const uint8_t *A,
    const uint8_t *r,
    uint8_t *Ar,
    int m,
    int ko,
    int A_cols
) {
    const uint8x16_t tab_reduce = vld1q_u8(safe_mayo_gf16_reduce_neon);
    const uint8x16_t mask0f = vdupq_n_u8(0x0FU);
    SAFE_PQC_ALIGN64 uint8_t rpad[SAFE_MAYO_NEON_MAX_REGS * 16];
    SAFE_PQC_ALIGN64 uint8_t tail_buf[16];
    uint8x16_t rv[SAFE_MAYO_NEON_MAX_REGS];
    int mv_regs = (ko + 15) >> 4;
    int full_regs = ko >> 4;
    int tail_bytes = ko & 15;
    int i;
    int j;

    memset(rpad, 0, sizeof(rpad));
    memset(tail_buf, 0, sizeof(tail_buf));
    for (i = 0; i < ko; i++) {
        rpad[i] = (uint8_t)(r[i] & 0x0FU);
    }
    for (j = 0; j < mv_regs; j++) {
        rv[j] = vld1q_u8(rpad + 16 * j);
    }

    for (i = 0; i < m; i++) {
        const uint8_t *A_row = A + (size_t)i * (size_t)A_cols;
        uint8x16_t acc = vdupq_n_u8(0U);
        uint8x8_t h;

        for (j = 0; j < full_regs; j++) {
            uint8x16_t av = vandq_u8(vld1q_u8(A_row + 16 * j), mask0f);
            acc = veorq_u8(acc, safe_mayo_mul_unpack_neon(av, rv[j], tab_reduce));
        }
        if (tail_bytes > 0) {
            uint8x16_t av;
            for (j = 0; j < tail_bytes; j++) {
                tail_buf[j] = (uint8_t)(A_row[16 * full_regs + j] & 0x0FU);
            }
            av = vld1q_u8(tail_buf);
            acc = veorq_u8(acc, safe_mayo_mul_unpack_neon(av, rv[full_regs], tab_reduce));
        }

        h = veor_u8(vget_low_u8(acc), vget_high_u8(acc));
        h = veor_u8(h, vext_u8(h, h, 4));
        h = veor_u8(h, vext_u8(h, h, 2));
        h = veor_u8(h, vext_u8(h, h, 1));
        Ar[i] = (uint8_t)(vget_lane_u8(h, 0) & 0x0FU);
    }

    safe_pqc_zeroize(tail_buf, sizeof(tail_buf));
    safe_pqc_zeroize(rpad, sizeof(rpad));
    safe_pqc_zeroize(rv, sizeof(rv));
}

static void safe_mayo_transpose_16x16_neon(
    const uint8_t *src,
    int ss,
    uint8_t *dst,
    int ds
) {
    uint8x16_t r[16];
    uint8x16_t t[16];
    int i;
    int g;
    int h;
    int j;

    for (i = 0; i < 16; i++) {
        r[i] = vandq_u8(vld1q_u8(src + (size_t)i * (size_t)ss), vdupq_n_u8(0x0FU));
    }
    for (i = 0; i < 8; i++) {
        t[2 * i]     = vzip1q_u8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = vzip2q_u8(r[2 * i], r[2 * i + 1]);
    }
    for (g = 0; g < 4; g++) {
        r[4 * g + 0] = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t[4 * g + 0]), vreinterpretq_u16_u8(t[4 * g + 2])));
        r[4 * g + 1] = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t[4 * g + 0]), vreinterpretq_u16_u8(t[4 * g + 2])));
        r[4 * g + 2] = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t[4 * g + 1]), vreinterpretq_u16_u8(t[4 * g + 3])));
        r[4 * g + 3] = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t[4 * g + 1]), vreinterpretq_u16_u8(t[4 * g + 3])));
    }
    for (h = 0; h < 2; h++) {
        for (j = 0; j < 4; j++) {
            t[8 * h + 2 * j]     = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r[8 * h + j]), vreinterpretq_u32_u8(r[8 * h + j + 4])));
            t[8 * h + 2 * j + 1] = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r[8 * h + j]), vreinterpretq_u32_u8(r[8 * h + j + 4])));
        }
    }
    for (j = 0; j < 8; j++) {
        r[2 * j]     = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t[j]), vreinterpretq_u64_u8(t[j + 8])));
        r[2 * j + 1] = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t[j]), vreinterpretq_u64_u8(t[j + 8])));
    }
    for (i = 0; i < 16; i++) {
        vst1q_u8(dst + (size_t)i * (size_t)ds, r[i]);
    }
    safe_pqc_zeroize(r, sizeof(r));
    safe_pqc_zeroize(t, sizeof(t));
}

static void safe_mayo_backsub_neon(
    const uint8_t *A,
    uint8_t *x,
    int m,
    int ko,
    int A_cols
) {
    SAFE_PQC_ALIGN64 uint8_t y_bs[SAFE_MAYO_NEON_BS_STRIDE];
    SAFE_PQC_ALIGN64 uint8_t T[SAFE_MAYO_KO_MAX * SAFE_MAYO_NEON_BS_STRIDE];
    int bs_chunks = (m + 15) >> 4;
    int bs_stride = bs_chunks << 4;
    int i;
    int col;
    int row;

    memset(y_bs, 0, (size_t)bs_stride);
    for (i = 0; i < m; i++) {
        y_bs[i] = (uint8_t)(A[(size_t)i * (size_t)A_cols + (size_t)ko] & 0x0FU);
    }

    for (col = 0; col < ko; col++) {
        memset(T + (size_t)col * (size_t)bs_stride + (size_t)m, 0, (size_t)(bs_stride - m));
    }

    if (m >= 16 && ko >= 16) {
        int nbc = (ko + 15) >> 4;
        int nbr = (m + 15) >> 4;
        int bc;
        int br;
        for (bc = 0; bc < nbc; bc++) {
            int c0 = (bc * 16 < ko - 16) ? (bc * 16) : (ko - 16);
            for (br = 0; br < nbr; br++) {
                int r0 = (br * 16 < m - 16) ? (br * 16) : (m - 16);
                safe_mayo_transpose_16x16_neon(
                    A + (size_t)r0 * (size_t)A_cols + (size_t)c0,
                    A_cols,
                    T + (size_t)c0 * (size_t)bs_stride + (size_t)r0,
                    bs_stride
                );
            }
        }
    } else {
        for (col = 0; col < ko; col++) {
            for (i = 0; i < m; i++) {
                T[(size_t)col * (size_t)bs_stride + (size_t)i] =
                    (uint8_t)(A[(size_t)i * (size_t)A_cols + (size_t)col] & 0x0FU);
            }
        }
    }

    for (row = m - 1; row >= 0; row--) {
        uint32_t finished = UINT32_C(0);
        int col_upper = safe_mayo_backsub_bound(row, m, ko);
        int full = (int)((unsigned)row >> 4);
        int rem = (int)((unsigned)row & 15U);

        for (col = row; col <= col_upper; col++) {
            uint8_t elt = (uint8_t)(A[(size_t)row * (size_t)A_cols + (size_t)col] & 0x0FU);
            uint32_t nz_mask = ~safe_pqc_ct_is_zero_u32((uint32_t)elt);
            uint32_t correct = SAFE_PQC_BARRIER_U32(nz_mask & ~finished);
            uint8_t u = (uint8_t)((uint32_t)y_bs[row] & correct);
            uint8x16_t tab = safe_mayo_multab_neon(u);
            const uint8_t *src = T + (size_t)col * (size_t)bs_stride;
            int c;

            x[col] ^= u;

            for (c = 0; c < full; c++) {
                uint8x16_t yv = vld1q_u8(y_bs + 16 * c);
                uint8x16_t cv = vld1q_u8(src + 16 * c);
                vst1q_u8(y_bs + 16 * c, veorq_u8(yv, vqtbl1q_u8(tab, cv)));
            }
            if (rem != 0) {
                uint8x16_t mask = vld1q_u8(safe_mayo_lt_mask16 + 16 - rem);
                uint8x16_t yv = vld1q_u8(y_bs + 16 * full);
                uint8x16_t cv = vld1q_u8(src + 16 * full);
                vst1q_u8(y_bs + 16 * full, veorq_u8(yv, vandq_u8(vqtbl1q_u8(tab, cv), mask)));
            }

            finished = SAFE_PQC_BARRIER_U32(finished | correct);
        }
    }

    safe_pqc_zeroize(y_bs, sizeof(y_bs));
    safe_pqc_zeroize(T, (size_t)ko * (size_t)bs_stride);
}

#endif /* SAFE_MAYO_HAVE_AVX2 / SAFE_MAYO_HAVE_NEON */

/* =========================================================================
 * Public Dispatched Entry Points & Canonical Odd-Nibble Decoder
 * ========================================================================= */

void safe_mayo_ef_ct(uint8_t *A, int nrows, int ncols) {
#if defined(SAFE_MAYO_HAVE_AVX2)
    safe_mayo_ef_avx2(A, nrows, ncols);
    _mm256_zeroupper();
#elif defined(SAFE_MAYO_HAVE_NEON)
    safe_mayo_ef_neon(A, nrows, ncols);
#else
    safe_mayo_ef_ref(A, nrows, ncols);
#endif
    safe_pqc_wipe_stack(1024U);
}

int safe_mayo_sample_solution_ct(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
) {
#if defined(SAFE_MAYO_HAVE_AVX2) || defined(SAFE_MAYO_HAVE_NEON)
    int m;
    int ko;
    int A_cols;
    uint8_t Ar[SAFE_MAYO_M_MAX];
    uint32_t full_rank = UINT32_C(0);
    int i;

    if (p == NULL || A == NULL || y == NULL || r == NULL || x == NULL) {
        return 0;
    }

    m = p->m;
    ko = p->k * p->o;
    A_cols = ko + 1;
    if (m <= 0 || m > SAFE_MAYO_M_MAX || ko <= 0 || ko > SAFE_MAYO_KO_MAX) {
        return 0;
    }

    for (i = 0; i < ko; i++) {
        x[i] = (uint8_t)(r[i] & 0x0FU);
    }

#if defined(SAFE_MAYO_HAVE_AVX2)
    safe_mayo_mat_vec_mul_avx2(A, r, Ar, m, ko, A_cols);
#else
    safe_mayo_mat_vec_mul_neon(A, r, Ar, m, ko, A_cols);
#endif

    for (i = 0; i < m; i++) {
        A[(size_t)i * (size_t)A_cols + (size_t)ko] = safe_mayo_gf16_sub(y[i], Ar[i]);
    }
    safe_pqc_zeroize(Ar, sizeof(Ar));

    safe_mayo_ef_ct(A, m, A_cols);

    for (i = 0; i < ko; i++) {
        full_rank |= (uint32_t)(A[(size_t)(m - 1) * (size_t)A_cols + (size_t)i] & 0x0FU);
    }
    if (full_rank == UINT32_C(0)) {
        safe_pqc_zeroize(A, (size_t)m * (size_t)A_cols);
        safe_pqc_zeroize(x, (size_t)ko);
        safe_pqc_wipe_stack(8192U);
        return 0;
    }

#if defined(SAFE_MAYO_HAVE_AVX2)
    safe_mayo_backsub_avx2(A, x, m, ko, A_cols);
#else
    safe_mayo_backsub_neon(A, x, m, ko, A_cols);
#endif

    safe_pqc_zeroize(A, (size_t)m * (size_t)A_cols);
    safe_pqc_wipe_stack(8192U);
    return 1;
#else
    return safe_mayo_sample_solution_ref(p, A, y, r, x);
#endif
}

int safe_mayo_decode_nibble_canonical(const uint8_t *src, uint8_t *dst, size_t elen) {
    size_t full_bytes;
    size_t i;

    if (elen == 0U) {
        return SAFE_MAYO_OK;
    }
    if (src == NULL || dst == NULL) {
        return SAFE_MAYO_ERR;
    }

    full_bytes = elen >> 1;
    for (i = 0U; i < full_bytes; i++) {
        uint8_t b = src[i];
        dst[2U * i]      = (uint8_t)(b & 0x0FU);
        dst[2U * i + 1U] = (uint8_t)(b >> 4);
    }

    if ((elen & 1U) != 0U) {
        uint8_t last = src[full_bytes];
        uint32_t canon_mask = safe_pqc_check_trailing_bits(last, 4U);
        if (canon_mask == UINT32_C(0)) {
            safe_pqc_zeroize(dst, elen);
            return SAFE_MAYO_ERR;
        }
        dst[elen - 1U] = (uint8_t)(last & 0x0FU);
    }

    return SAFE_MAYO_OK;
}
