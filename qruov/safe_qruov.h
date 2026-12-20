/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time zero-DIV hardening primitives for QR-UOV (NIST PQC Onramp
 * Round 3) over prime fields GF(7), GF(31), and GF(127):
 *   1. Branchless Mersenne-prime modular reduction and Fermat / SIMD
 *      register-permute field inversion (zero hardware DIV/UDIV instructions
 *      and zero secret-indexed RAM lookup tables).
 *   2. Constant-time O(N log N) register/array stream-compaction rejection
 *      sampler (bit-exact with Round-3 SHAKE256/AES-CTR KAT streams while
 *      retiring the 2 MiB bextmask/bdepmask DRAM tables) plus an optional
 *      128-bit SplitRank zero-rejection sampler.
 *   3. Flat-matrix branchless LU / echelon linear solver preserving bit-exact
 *      Round-3 pivot selection and free-variable assignment across full-rank
 *      and rank-deficient systems, with an opt-in strict_full_rank gate and
 *      branchless packed-element canonicality verification.
 */

#ifndef SAFE_QRUOV_H
#define SAFE_QRUOV_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported oil dimension m across all Round-3 QR-UOV parameter sets
 * (up to m = 190 in QR-UOV-5q7L10, padded to a 32-byte multiple). */
#define SAFE_QRUOV_MAX_M          192U
#define SAFE_QRUOV_MAX_DELTA        4U
#define SAFE_QRUOV_SAMPLE_FAST   4096U
#define SAFE_QRUOV_SAMPLE_MAX  131072U

/* Return codes for QR-UOV linear solver and decoders. */
#define SAFE_QRUOV_OK                  0
#define SAFE_QRUOV_ERR_RANK          (-1)
#define SAFE_QRUOV_ERR_INCONSISTENT  (-2)
#define SAFE_QRUOV_ERR_PARAM         (-3)

/* =========================================================================
 * Block 1: Zero-DIV Mersenne Reduction and Constant-Time Field Inversion
 * ========================================================================= */

/* Exact x % 7 over the entire uint32_t domain [0, UINT32_MAX] with 0 DIVs. */
SAFE_PQC_INLINE uint8_t safe_qruov_gf_reduce_7(uint32_t x) {
    x = (x & UINT32_C(0x0fff)) + ((x >> 12) & UINT32_C(0x0fff)) + (x >> 24);
    x = (x & UINT32_C(63)) + ((x >> 6) & UINT32_C(63)) + (x >> 12);
    x = (x & UINT32_C(7)) + (x >> 3);
    x = (x & UINT32_C(7)) + (x >> 3);
    return (uint8_t)((x + ((x + UINT32_C(1)) >> 3)) & UINT32_C(7));
}

/* Exact x % 31 over the entire uint32_t domain [0, UINT32_MAX] with 0 DIVs. */
SAFE_PQC_INLINE uint8_t safe_qruov_gf_reduce_31(uint32_t x) {
    x = (x & UINT32_C(0x7fff)) + ((x >> 15) & UINT32_C(0x7fff)) + (x >> 30);
    x = (x & UINT32_C(0x03ff)) + (x >> 10);
    x = (x & UINT32_C(31)) + (x >> 5);
    x = (x & UINT32_C(31)) + (x >> 5);
    return (uint8_t)((x + ((x + UINT32_C(1)) >> 5)) & UINT32_C(31));
}

/* Exact x % 127 over the entire uint32_t domain [0, UINT32_MAX] with 0 DIVs. */
SAFE_PQC_INLINE uint8_t safe_qruov_gf_reduce_127(uint32_t x) {
    x = (x & UINT32_C(0x3fff)) + ((x >> 14) & UINT32_C(0x3fff)) + (x >> 28);
    x = (x & UINT32_C(127)) + (x >> 7);
    x = (x & UINT32_C(127)) + (x >> 7);
    return (uint8_t)((x + ((x + UINT32_C(1)) >> 7)) & UINT32_C(127));
}

uint8_t safe_qruov_gf_reduce(uint32_t x, uint8_t q);

SAFE_PQC_INLINE uint8_t safe_qruov_gf_add(uint8_t a, uint8_t b, uint8_t q) {
    return safe_qruov_gf_reduce((uint32_t)a + (uint32_t)b, q);
}

SAFE_PQC_INLINE uint8_t safe_qruov_gf_sub(uint8_t a, uint8_t b, uint8_t q) {
    uint32_t ar = (uint32_t)safe_qruov_gf_reduce((uint32_t)a, q);
    uint32_t br = (uint32_t)safe_qruov_gf_reduce((uint32_t)b, q);
    return safe_qruov_gf_reduce(ar + (uint32_t)q - br, q);
}

SAFE_PQC_INLINE uint8_t safe_qruov_gf_mul(uint8_t a, uint8_t b, uint8_t q) {
    return safe_qruov_gf_reduce((uint32_t)a * (uint32_t)b, q);
}

uint8_t safe_qruov_gf_inv_7(uint8_t a);
uint8_t safe_qruov_gf_inv_31(uint8_t a);
uint8_t safe_qruov_gf_inv_127(uint8_t a);
uint8_t safe_qruov_gf_inv(uint8_t a, uint8_t q);

/* Vectorized register-permute / Fermat batch inversion (0 -> 0). */
void safe_qruov_gf_inv_batch(
    uint8_t *dst,
    const uint8_t *src,
    size_t len,
    uint8_t q
);

/* Constant-time zero-DIV inner product and row elimination over GF(q). */
uint8_t safe_qruov_dotprod_ct(
    const uint8_t *a,
    const uint8_t *b,
    size_t len,
    uint8_t q
);

void safe_qruov_row_elim_ct(
    uint8_t *dst,
    const uint8_t *pivot,
    uint8_t m_mul,
    size_t len,
    uint8_t q
);

/* =========================================================================
 * Block 2: Constant-Time Stream-Compaction and SplitRank Samplers
 * ========================================================================= */

/*
 * Constant-time KAT-exact replacement for QR-UOV fastop_rejection_sample.
 * Masks dst[0..tau-1] with q (q in {7, 31, 127}), preserves valid elements
 * (< q) in dst[0..length-1] in place, and replaces rejected slots (== q) in
 * order with compacted valid elements from dst[length..tau-1] (or 0 if the
 * auxiliary tail runs out), scrubbing all temporary stack state on exit.
 */
int safe_qruov_sample_fq_ct(
    uint8_t *dst,
    size_t tau,
    size_t length,
    uint8_t q
);

/*
 * Optional 128-bit SplitRank zero-rejection bias-free sampler.
 * Consumes 16 * length pseudorandom bytes from uniform_bytes16x (128-bit
 * little-endian integers U_i) and maps each U_i to floor((U_i * q) / 2^128)
 * in [0, q - 1] with statistical distance < 2^-123 from uniform and 0 DIVs.
 */
int safe_qruov_sample_fq_splitrank_ct(
    uint8_t *dst,
    size_t length,
    const uint8_t *uniform_bytes16x,
    uint8_t q
);

/* =========================================================================
 * Block 3: Flat-Matrix Branchless LU / Echelon Solver & Canonicality Gates
 * ========================================================================= */

typedef struct {
    uint8_t mat[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    uint8_t consistency_cache[SAFE_QRUOV_MAX_M * SAFE_QRUOV_MAX_M];
    uint8_t orig_row_id[SAFE_QRUOV_MAX_M];
    uint8_t index[SAFE_QRUOV_MAX_M];
    uint32_t m;
    uint32_t rank;
    uint32_t max_deficiency;
    uint8_t q;
    uint8_t has_consistency_cache;
} safe_qruov_echelon_t;

void safe_qruov_echelon_zeroize(safe_qruov_echelon_t *echelon);

int safe_qruov_linsys_lu_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *mat,
    size_t m,
    uint8_t q,
    size_t max_deficiency
);

int safe_qruov_linsys_check_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *b
);

int safe_qruov_linsys_prepare_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *u,
    uint8_t *rhs_out
);

int safe_qruov_linsys_check_prepared_consistency_ct(
    safe_qruov_echelon_t *echelon,
    const uint8_t *rhs,
    const uint8_t *t
);

int safe_qruov_linsys_sample_solution_ct(
    const safe_qruov_echelon_t *echelon,
    const uint8_t *b,
    const uint8_t *free_x,
    uint8_t *x_out
);

/*
 * All-in-one constant-time flat-matrix linear solver for A * x = b over GF(q).
 *   - strict_full_rank == 0: Round-3 KAT-exact mode accepting rank in
 *     [m - delta, m] when consistent and assigning free variables from free_x
 *     in descending column order matching upstream linsys.c bit-for-bit.
 *   - strict_full_rank != 0: Side-channel-hardened mode requiring rank == m
 *     (closing the q^(m - rank) salt-retry timing channel).
 * Zeroes x_out and scrubs all internal stack/echelon state on any failure.
 */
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
);

/* Returns 1 iff all elems[0..len-1] < q (no early-exit memchr), 0 otherwise. */
int safe_qruov_check_fq_canonical_ct(
    const uint8_t *elems,
    size_t len,
    uint8_t q
);

int safe_qruov_store_fq_ct(
    uint8_t *dst,
    const uint8_t *src,
    size_t src_len,
    uint8_t q
);

int safe_qruov_load_fq_checked_ct(
    uint8_t *dst,
    const uint8_t *src,
    size_t dst_len,
    uint8_t q
);

int safe_qruov_canonicalize_s_ct(
    uint8_t *sig_s,
    size_t len,
    uint8_t q
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_QRUOV_H */
