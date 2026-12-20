/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time zero-DIV hardening primitives for SNOVA (NIST PQC Onramp
 * Round 3) across GF(16) and all Table 6 odd primes q in (11, 13, 17, 19, 23,
 * 29, 31):
 *   1. Certified single-correction SplitRank floor-reciprocal modular reduction
 *      and 64-bit base-q divmod (zero hardware DIV/IDIV/UDIV instructions at
 *      all optimization levels including ARM64 -O3 and x86-64 TINYMEM -Os),
 *      paired with register-only VPSHUFB/VQTBL2Q and Fermat prime-field
 *      inversion (zero RAM lookup tables and zero first_time init races).
 *   2. Constant-time full-sweep barriered prime-field Gaussian elimination and
 *      fixed-(q - 1)-step masked M + a*S invertible matrix projection matching
 *      SNOVA Algorithm 6 bit-for-bit across l in (2, 3, 4, 5).
 *   3. Unified odd-nibble 0xF0 canonicality enforcement closing the REF versus
 *      OPT/AVX2/GFNI/NEON/MEM/TINYMEM verification split, paired with
 *      link-time-optimization-safe stack and vector-register scrubbing.
 */

#ifndef SAFE_SNOVA_H
#define SAFE_SNOVA_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported linear-system dimension m1 = o * l in SNOVA (up to 37 * 4 =
 * 148 or 29 * 5 = 145; 256 covers all Table 5 and Table 6 parameter sets). */
#define SAFE_SNOVA_MAX_DIM        256U
#define SAFE_SNOVA_MAX_L            5U
#define SAFE_SNOVA_SAMPLE_MAX    8192U

#define SAFE_SNOVA_OK               0
#define SAFE_SNOVA_ERR_SINGULAR   (-1)
#define SAFE_SNOVA_ERR_CANONICAL  (-2)
#define SAFE_SNOVA_ERR_PARAM      (-3)

/* =========================================================================
 * Block 1: Certified SplitRank Zero-DIV Prime Reduction, DivMod, and Inverse
 * ========================================================================= */

SAFE_PQC_INLINE uint8_t safe_snova_mod_11(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0xba2e8ba2)) >> 35);
    uint32_t r = x - hi * 11U;
    uint32_t m = safe_pqc_ct_le_u32(11U, r);
    return (uint8_t)(r - (11U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_13(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0x9d89d89d)) >> 35);
    uint32_t r = x - hi * 13U;
    uint32_t m = safe_pqc_ct_le_u32(13U, r);
    return (uint8_t)(r - (13U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_17(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0xf0f0f0f0)) >> 36);
    uint32_t r = x - hi * 17U;
    uint32_t m = safe_pqc_ct_le_u32(17U, r);
    return (uint8_t)(r - (17U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_19(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0xd79435e5)) >> 36);
    uint32_t r = x - hi * 19U;
    uint32_t m = safe_pqc_ct_le_u32(19U, r);
    return (uint8_t)(r - (19U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_23(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0xb21642c8)) >> 36);
    uint32_t r = x - hi * 23U;
    uint32_t m = safe_pqc_ct_le_u32(23U, r);
    return (uint8_t)(r - (23U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_29(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0x8d3dcb08)) >> 36);
    uint32_t r = x - hi * 29U;
    uint32_t m = safe_pqc_ct_le_u32(29U, r);
    return (uint8_t)(r - (29U & m));
}

SAFE_PQC_INLINE uint8_t safe_snova_mod_31(uint32_t x) {
    uint32_t hi = (uint32_t)(((uint64_t)x * UINT64_C(0x84210842)) >> 36);
    uint32_t r = x - hi * 31U;
    uint32_t m = safe_pqc_ct_le_u32(31U, r);
    return (uint8_t)(r - (31U & m));
}

/* Zero-DIV x mod q for q in {11, 13, 16, 17, 19, 23, 29, 31}. */
uint8_t safe_snova_mod_q(uint32_t x, uint8_t q);

void safe_snova_divmod_q32(
    uint32_t val,
    uint8_t q,
    uint32_t *quo_out,
    uint32_t *rem_out
);

void safe_snova_divmod_q64(
    uint64_t val,
    uint8_t q,
    uint64_t *quo_out,
    uint64_t *rem_out
);

/* TINYMEM -Os zero-DIV index helpers (replacing signed / 4, % m1, / 336). */
SAFE_PQC_INLINE uint32_t safe_snova_tri_offset(uint32_t i, uint32_t bytes_row) {
    uint32_t im1 = (i > 0U) ? (i - 1U) : 0U;
    return i * bytes_row - ((im1 * im1) >> 2);
}

uint32_t safe_snova_i_prime(uint32_t mi, uint32_t alpha, uint32_t m1);
uint32_t safe_snova_mi_from_prime(uint32_t mi_prime, uint32_t alpha, uint32_t m1);
void safe_snova_pkx_divmod(
    uint32_t index,
    uint32_t pkx_block_bytes,
    uint32_t *block_out,
    uint32_t *pos_out
);

/* Constant-time field arithmetic over GF(16) and GF(q) (q in {11..31}). */
uint8_t safe_snova_gf_add(uint8_t a, uint8_t b, uint8_t q);
uint8_t safe_snova_gf_sub(uint8_t a, uint8_t b, uint8_t q);
uint8_t safe_snova_gf_mul(uint8_t a, uint8_t b, uint8_t q);
uint8_t safe_snova_gf_inv(uint8_t a, uint8_t q);
void safe_snova_gf_inv_batch(
    uint8_t *dst,
    const uint8_t *src,
    size_t len,
    uint8_t q
);

/* Vectorized zero-DIV modular reduction dst[i] = src[i] mod q over uint16_t. */
void safe_snova_mod_batch_u16(
    uint8_t *dst,
    const uint16_t *src,
    size_t len,
    uint8_t q
);

/* Zero-DIV base-q BYTES_GF, compress_gf, canonical expand_gf, and sampler. */
size_t safe_snova_bytes_gf(size_t num_gf, uint8_t q);

int safe_snova_compress_gf_ct(
    uint8_t *bytes_out,
    const uint8_t *gf_in,
    size_t num_gf,
    uint8_t q
);

int safe_snova_expand_gf_ct(
    uint8_t *gf_out,
    const uint8_t *bytes_in,
    size_t num_gf,
    uint8_t q
);

/*
 * Constant-time O(N log N) stream compaction for SNOVA odd-prime T12 and
 * vinegar rejection sampling (accepting raw_in[i] < floor(256 / q) * q and
 * reducing mod q without branches or DIVs). Writes up to max_out compacted
 * elements into gf_out (zero-padding any unfulfilled tail) and returns the
 * count of accepted elements capped at max_out.
 */
size_t safe_snova_sample_fq_ct(
    uint8_t *gf_out,
    size_t max_out,
    const uint8_t *raw_in,
    size_t raw_len,
    uint8_t q
);

/* =========================================================================
 * Block 2: Constant-Time Prime-Field Gauss and M + a*S Invertible Latch
 * ========================================================================= */

/* Thread-safe stateless generator for SNOVA irreducible l x l matrix S. */
int safe_snova_set_S(uint8_t *S_out, size_t l, uint8_t q);

/* Branchless 1x1..5x5 determinant matching snova_ref.c gf_mat_det bit-exact. */
uint8_t safe_snova_mat_det_ct(const uint8_t *mat, size_t l, uint8_t q);

/*
 * Constant-time fixed-(q - 1)-step implementation of SNOVA Algorithm 6
 * (be_invertible_by_add_aS). Evaluates the exact cumulative sequence of
 * snova_ref.c without early break and latches the first invertible matrix
 * (leaving orig unchanged when det(orig) != 0). If S_opt is NULL, generates
 * the canonical SNOVA S matrix for (l, q) on the stack.
 */
int safe_snova_make_invertible_ct(
    uint8_t *mat_out,
    const uint8_t *orig,
    const uint8_t *S_opt,
    size_t l,
    uint8_t q
);

/*
 * Constant-time full-sweep Gaussian elimination on a dim x (dim + 1) augmented
 * matrix aug[dim * (dim + 1)] over GF(q) (q in {11, 13, 16, 17, 19, 23, 29, 31}).
 * Returns SAFE_SNOVA_OK (0) when full-rank and writes the unique solution to
 * sol_out[0..dim-1]; returns SAFE_SNOVA_ERR_SINGULAR (-1) and zeroes sol_out
 * when singular, without early break.
 */
int safe_snova_gauss_prime_ct(
    uint8_t *aug,
    size_t dim,
    uint8_t q,
    uint8_t *sol_out
);

/* =========================================================================
 * Block 3: Unified Odd-Nibble 0xF0 Canonicality and -flto-Safe Frame Scrub
 * ========================================================================= */

int safe_snova_pack_gf16_ct(
    uint8_t *bytes_out,
    const uint8_t *gf_in,
    size_t num_gf
);

/*
 * Unpacks num_gf GF(16) elements (low nibble first, endian-independent). When
 * num_gf is odd, strictly enforces (bytes_in[num_gf / 2] & 0xF0) == 0 matching
 * snova_ref.c:385. On non-zero upper padding nibble, zeroes gf_out[0..num_gf-1]
 * and returns SAFE_SNOVA_ERR_CANONICAL (-2).
 */
int safe_snova_unpack_gf16_canonical(
    uint8_t *gf_out,
    const uint8_t *bytes_in,
    size_t num_gf
);

/* Scrubs secret_buf via DSE-resistant zeroize, clears SIMD state, and wipes stack. */
void safe_snova_scrub_frame(
    void *secret_buf,
    size_t secret_len,
    size_t stack_wipe_bytes
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_SNOVA_H */
