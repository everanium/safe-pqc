/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division, and register-only SIMD surgical replacements
 * for MQOM (VOLE/BLC-in-the-Head over GF(2), GF(16), and GF(256)):
 *   1. Register-only 4-bit split-nibble GF(256) (modulus 0x11B) elementwise
 *      and scalar-by-vector multiplication and multiply-accumulate across
 *      GFNI, AVX2 (VPSHUFB), SSSE3 (PSHUFB), ARM64 NEON (TBL), and endian-
 *      invariant 64-bit SWAR C99 (0 memory table lookups, retiring the 8-pass
 *      bit-serial blendv fallback).
 *   2. Precomputed SplitRank certified floor-reciprocal reduction modulo TAU
 *      for all TAU in {10..36} (and [1..64] in O(1), 0 DIV at -O0/-Os/-O2/-O3),
 *      masked and barriered GF(16) -> GF(256) subfield lifting, and mandatory
 *      DSE-resistant cipher-context and bitslice state zeroization.
 */

#ifndef SAFE_MQOM_H
#define SAFE_MQOM_H

#include <stddef.h>
#include <stdint.h>
#include "../include/safe_pqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Block 1: Register-Only Split-Nibble & SWAR GF(256) (0x11B) Arithmetic
 * ========================================================================= */

/* Scalar constant-time table-free multiplication in GF(2)[x] / (0x11B). */
uint8_t safe_mqom_gf256_mul_ct(uint8_t a, uint8_t b);

/*
 * Portable endian-invariant 64-bit SWAR elementwise GF(256) vector multiply
 * and multiply-accumulate:
 *   safe_mqom_gf256_mul_vec_swar: c[i]   = a[i] * b[i]
 *   safe_mqom_gf256_mad_vec_swar: acc[i] ^= a[i] * b[i]
 */
void safe_mqom_gf256_mul_vec_swar(
    uint8_t *c,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
);

void safe_mqom_gf256_mad_vec_swar(
    uint8_t *acc,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
);

/*
 * Hardware-dispatched constant-time elementwise GF(256) vector multiply and
 * multiply-accumulate (GFNI -> AVX2 VPSHUFB -> SSSE3 PSHUFB -> ARM64 NEON TBL
 * -> 64-bit SWAR C99). Supports arbitrary unaligned buffers, odd tail lengths,
 * and in-place aliasing with zero data-dependent memory accesses.
 */
void safe_mqom_gf256_mul_vec(
    uint8_t *c,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
);

void safe_mqom_gf256_mad_vec(
    uint8_t *acc,
    const uint8_t *a,
    const uint8_t *b,
    size_t len
);

/*
 * Constant-by-vector GF(256) multiplication and multiply-accumulate using
 * 2-table 4-bit split-nibble register shuffles constructed on the fly from
 * scalar_b with zero memory table lookups:
 *   safe_mqom_gf256_scale_vec:     c[i]   = scalar_b * a[i]
 *   safe_mqom_gf256_scale_mad_vec: acc[i] ^= scalar_b * a[i]
 */
void safe_mqom_gf256_scale_vec(
    uint8_t *c,
    uint8_t scalar_b,
    const uint8_t *a,
    size_t len
);

void safe_mqom_gf256_scale_mad_vec(
    uint8_t *acc,
    uint8_t scalar_b,
    const uint8_t *a,
    size_t len
);

/* =========================================================================
 * Block 2: SplitRank TAU Reciprocals, Barriered gf16_lift, and Zeroization
 * ========================================================================= */

/*
 * Constant-time zero-DIV quotient and remainder modulo TAU:
 *   *q = leaf / tau
 *   *r = leaf % tau
 * Uses O(1) precomputed SplitRank certified floor reciprocals for all tau in
 * [1..64] (covering all MQOM TAU in {10..36}), with safe_pqc_ct_divmod64
 * fallback for tau > 64. Writes *q = 0, *r = 0 if tau == 0.
 */
void safe_mqom_divmod_tau(
    uint32_t leaf,
    uint32_t tau,
    uint32_t *q,
    uint32_t *r
);

/*
 * Masked and opaque-barrier-protected GF(16) -> GF(256) subfield embedding
 * matching MQOM gf16_lift_ref on [0..15] while explicitly masking out
 * upper bits [4..7] when a_gf16 >= 16 (closing the unmasked -(a_gf16 >> 3)
 * high-bit bleed in fields_ref.h:784).
 */
uint8_t safe_mqom_gf16_lift_ct(uint8_t a_gf16);

/*
 * Unpacks num_elems packed 4-bit GF(16) nibbles (low nibble first per byte)
 * from src_packed_gf16 and writes their lifted GF(256) representatives into
 * dst_gf256 in constant time.
 */
void safe_mqom_gf16_vect_lift_ct(
    uint8_t *dst_gf256,
    const uint8_t *src_packed_gf16,
    size_t num_elems
);

/*
 * Unconditional DSE-resistant zeroization for MQOM cipher contexts, bitslice
 * q[8] arrays, and transient scratch buffers (enforcing cleansing regardless
 * of build-time USE_ENC_CTX_CLEANSING flags).
 */
void safe_mqom_clean_ctx(void *ctx, size_t ctx_bytes);
void safe_mqom_clean_bitslice(uint64_t q[8], void *scratch, size_t scratch_bytes);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_MQOM_H */
