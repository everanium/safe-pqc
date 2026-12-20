/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Zero-division, zero-floating-point, and table-free constant-time surgical
 * replacements for SDitH (Regular Syndrome Decoding + VOLE-in-the-Head):
 *   1. Precomputed SplitRank certified floor-reciprocal division and pure
 *      integer fixed-point RSD codimension parameter derivation (28 -> 0 DIV,
 *      0 libm calls, 0 secret remainder branches).
 *   2. Constant-time 64-bit algebraic tower-field bitsliced AES-128 and
 *      Rijndael-256 (Nb=8, Nk=8, Nr=14) CTR PRNGs with guarded AES-NI and
 *      ARMv8 Crypto Extension acceleration and automatic DSE-resistant key
 *      and state zeroization.
 *   3. Bit-exact KAT RSD witness/syndrome generator, 128-bit SplitRank
 *      zero-rejection constant-time RSD witness/syndrome generator, unary MUX
 *      solution encoder, and public-key trailing-bit canonicality check.
 */

#ifndef SAFE_SDITH_H
#define SAFE_SDITH_H

#include <stddef.h>
#include <stdint.h>
#include "../include/safe_pqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Block 1: Zero-DIV Arithmetic, Mask Helpers, and Integer Parameter Math
 * ========================================================================= */

/*
 * Constant-time unsigned 32-bit quotient and remainder:
 *   *q = secret_n / public_d
 *   *r = secret_n % public_d
 * Uses O(1) precomputed SplitRank certified floor reciprocals for all
 * public_d in [1..256] (covering all MUX arities 2..32 and all shipped RSD
 * interval widths 185, 191, 252), falling back to branchless 64-step
 * safe_pqc_ct_divmod64 for arbitrary public_d > 256. For public_d == 0,
 * writes *q = 0 and *r = 0 without trapping.
 */
void safe_sdith_div_rem_u32_ct(
    uint32_t *q,
    uint32_t *r,
    uint32_t secret_n,
    uint32_t public_d
);

/*
 * Pure-integer table-free and libm-free replacement for compute_rsd_codim:
 * computes the smallest multiple of 8 >= ceil(rsd_w * log2(rsd_n / rsd_w)
 * + log2(100)) using Q12.52 binary-squaring fixed-point arithmetic and
 * zero-DIV integer division. Returns 0 if rsd_w == 0 or rsd_n < rsd_w.
 */
uint64_t safe_sdith_compute_rsd_codim_nodiv(uint64_t rsd_n, uint64_t rsd_w);

/*
 * Zero-DIV replacement for compute_rsd_codim_slice for lambda in
 * {128, 192, 256} (and arbitrary nonzero lambda via safe_pqc_ct_divmod64).
 */
void safe_sdith_compute_rsd_codim_slice_nodiv(
    uint64_t *rsd_codim_limbs,
    uint64_t *rsd_codim_slice,
    uint64_t lambda_bits,
    uint64_t rsd_codim
);

/*
 * Zero-DIV ceiling division ceil(num / arity) for PIOP MUX circuit tree
 * shape and scratch sizing. Returns 0 if num == 0 or arity == 0.
 */
uint64_t safe_sdith_ceil_div_arity_nodiv(uint64_t num, uint64_t arity);

/* Barriered constant-time 64-bit masks (~0ULL if true, 0ULL if false). */
uint64_t safe_sdith_mask_lt_u64_ct(uint64_t secret_a, uint64_t secret_b);
uint64_t safe_sdith_mask_eq_u64_ct(uint64_t secret_a, uint64_t secret_b);

/* Constant-time masked bit-vector helpers matching SDitH bit conventions. */
void safe_sdith_bitvec_xor_masked_ct(
    uint8_t *res,
    size_t bytelen,
    const uint8_t *secret_b,
    uint64_t secret_mask
);

void safe_sdith_bitvec_xorbit_ct(
    uint8_t *res,
    size_t bytelen,
    uint64_t secret_bitpos,
    uint64_t secret_mask
);

void safe_sdith_bitvec_xoru32_ct(
    uint8_t *res,
    size_t bytelen,
    uint64_t public_bitpos,
    uint64_t public_nbits,
    uint32_t secret_value
);

/* =========================================================================
 * Block 2: Constant-Time Table-Free AES-128 & Rijndael-256 CTR PRNG
 * ========================================================================= */

/*
 * Encrypts nblocks consecutive 16-byte blocks in SDitH little-endian no-carry
 * CTR mode (block i increments the low 64-bit little-endian counter word of
 * ctr_le128 by i, leaving the upper 64 bits unchanged).
 *
 * safe_sdith_aes128_ctr_bitslice_ct always executes the portable 4-block
 * 64-bit algebraic tower-field bitsliced C99 engine (zero lookup tables).
 * safe_sdith_aes128_ctr_ct dispatches to AES-NI or ARMv8 Crypto Extension
 * AESE/AESMC when compiled with hardware support, or falls back to the
 * 64-bit bitsliced engine. Expanded round keys are zeroized before return.
 */
void safe_sdith_aes128_ctr_bitslice_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t key128[16],
    const uint8_t ctr_le128[16]
);

void safe_sdith_aes128_ctr_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t key128[16],
    const uint8_t ctr_le128[16]
);

/*
 * Encrypts nblocks consecutive 32-byte blocks under Rijndael-256 (Nb=8,
 * Nk=8, Nr=14, ShiftRows offsets {0, 1, 3, 4}) in SDitH little-endian
 * no-carry CTR mode (block i increments the low 64-bit little-endian counter
 * word of ctr_le256 by i).
 *
 * key_bytes must be 24 (Category 3: 192-bit seed zero-padded to 256 bits in
 * a temporary stack buffer that is scrubbed immediately after key setup) or
 * 32 (Category 5: full 256-bit key). Expanded round keys and all stack
 * temporaries are scrubbed via DSE-resistant zeroization before return.
 */
void safe_sdith_rijndael256_ctr_bitslice_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t *key,
    size_t key_bytes,
    const uint8_t ctr_le256[32]
);

void safe_sdith_rijndael256_ctr_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t *key,
    size_t key_bytes,
    const uint8_t ctr_le256[32]
);

/* =========================================================================
 * Block 3: RSD Secret Witness Generators, MUX Encoder, and Canonicality
 * ========================================================================= */

/*
 * Bit-exact KAT RSD witness and syndrome generator matching NIST Round 3 SDitH
 * rsd_generate_random_instance_ref across Categories 1 (lambda_bits=128),
 * 3 (lambda_bits=192), and 5 (lambda_bits=256), while replacing all runtime
 * divisions with SplitRank certified reciprocals, replacing T-table/S-box
 * PRNGs with constant-time bitsliced/hardware AES-128 & Rijndael-256, and
 * enforcing DSE-resistant stack zeroization of sk_rng and row buffers.
 *
 * - solution_out: required output array of rsd_w coordinates in [0, rsd_n/rsd_w).
 * - full_witness_bits_out: optional packed bit-vector of ceil(rsd_n / 8) bytes
 *   receiving the regular-weight binary witness (may be NULL).
 * - pkey_y_out: optional packed bit-vector of ceil(rsd_codim / 8) bytes
 *   receiving syndrome y = H * witness (may be NULL; requires pk_seed != NULL).
 * Returns 0 on success, -1 on invalid parameters.
 */
int safe_sdith_rsd_keygen_witness_kat(
    uint32_t *solution_out,
    uint8_t *full_witness_bits_out,
    uint8_t *pkey_y_out,
    uint64_t lambda_bits,
    uint64_t rsd_n,
    uint64_t rsd_w,
    uint64_t rsd_codim,
    const uint8_t *sk_seed,
    const uint8_t *pk_seed
);

/*
 * Hardened 128-bit SplitRank zero-rejection constant-time RSD witness and
 * syndrome generator. Eliminates the variable-time do/while (pos >= npw_max)
 * loop on deterministic AES/Rijndael CTR(sk_seed) output by squeezing a fixed
 * 128 bits per coordinate and reducing modulo npw = rsd_n / rsd_w via
 * multi-step 64-bit SplitRank certified floor reciprocals (statistical bias
 * < 2^-120 for all shipped npw in {185, 191, 252}, 0 rejections, 0 DIV).
 * Returns 0 on success, -1 on invalid parameters.
 */
int safe_sdith_rsd_keygen_witness_ct128(
    uint32_t *solution_out,
    uint8_t *full_witness_bits_out,
    uint8_t *pkey_y_out,
    uint64_t lambda_bits,
    uint64_t rsd_n,
    uint64_t rsd_w,
    uint64_t rsd_codim,
    const uint8_t *sk_seed,
    const uint8_t *pk_seed
);

/*
 * Zero-DIV constant-time unary MUX encoder matching NIST Round 3 SDitH
 * rsd_encode_solution_ref. Returns 0 on success, -1 on invalid parameters.
 */
int safe_sdith_rsd_encode_solution_ct(
    uint8_t *encoded_out,
    size_t encoded_bytes,
    uint64_t rsd_n,
    uint64_t rsd_w,
    size_t mux_depth,
    const uint64_t *mux_arities,
    const uint32_t *solution
);

/*
 * Verifies in constant time that all unused upper padding bits in the final
 * byte of pkey_y (when rsd_codim % 8 != 0) are zero. Returns 1 when canonical
 * and 0 when non-canonical or invalid.
 */
int safe_sdith_check_pkey_y_canonical(const uint8_t *pkey_y, uint64_t rsd_codim);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_SDITH_H */
