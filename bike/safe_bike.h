/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division, trailing-bit canonicality, Fujisaki-Okamoto
 * full re-encryption verification, endian-clean and 192-bit fixed-point
 * Fisher-Yates support sampling, full secret workspace zeroization, and
 * OSXSAVE + AVX-512BW/DQ CPUID detection building blocks for Round-4 BIKE
 * (r in {12323, 24659, 40973}).
 */

#ifndef SAFE_BIKE_H
#define SAFE_BIKE_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Round-4 BIKE Parameter Constants
 * ========================================================================= */

#define SAFE_BIKE_L1_R_BITS          12323U
#define SAFE_BIKE_L1_R_BYTES         1541U
#define SAFE_BIKE_L1_D               71U
#define SAFE_BIKE_L1_T               134U
#define SAFE_BIKE_L1_VALID_LAST_BITS 3U
#define SAFE_BIKE_L1_LAST_BYTE_MASK  0x07U
#define SAFE_BIKE_L1_UNUSED_MASK     0xF8U

#define SAFE_BIKE_L3_R_BITS          24659U
#define SAFE_BIKE_L3_R_BYTES         3083U
#define SAFE_BIKE_L3_D               103U
#define SAFE_BIKE_L3_T               199U
#define SAFE_BIKE_L3_VALID_LAST_BITS 3U
#define SAFE_BIKE_L3_LAST_BYTE_MASK  0x07U
#define SAFE_BIKE_L3_UNUSED_MASK     0xF8U

#define SAFE_BIKE_L5_R_BITS          40973U
#define SAFE_BIKE_L5_R_BYTES         5122U
#define SAFE_BIKE_L5_D               137U
#define SAFE_BIKE_L5_T               264U
#define SAFE_BIKE_L5_VALID_LAST_BITS 5U
#define SAFE_BIKE_L5_LAST_BYTE_MASK  0x1FU
#define SAFE_BIKE_L5_UNUSED_MASK     0xE0U

#define SAFE_BIKE_MAX_R_BITS         40973U
#define SAFE_BIKE_MAX_R_BYTES        5122U
#define SAFE_BIKE_MAX_R_QWORDS       641U
#define SAFE_BIKE_MAX_D              137U
#define SAFE_BIKE_MAX_T              264U
#define SAFE_BIKE_SEED_BYTES         32U
#define SAFE_BIKE_M_BYTES            32U
#define SAFE_BIKE_IDX_INVALID        UINT32_C(0xFFFFFFFF)

/* =========================================================================
 * Block 1: Trailing-Bit Canonicality & Full Fujisaki-Okamoto Verification
 * ========================================================================= */

/*
 * Verifies that all unused upper padding bits in the final byte of an r_bits
 * polynomial (0xF8 for L1/L3, 0xE0 for L5) are zero.
 * Returns 0xFFFFFFFFU when canonical and 0x00000000U otherwise.
 */
uint32_t safe_bike_check_pk_canonical(const uint8_t *pk, uint32_t r_bits);

/*
 * Masks the final byte of poly[(r_bits + 7) >> 3 - 1] in-place to clear any
 * non-canonical high bits prior to syndrome decoding.
 */
void safe_bike_mask_r_poly(uint8_t *poly, uint32_t r_bits);

/*
 * Constant-time Fujisaki-Okamoto ciphertext and error-vector check folding:
 *   1. Raw-wire trailing-bit canonicality of ct_c0_wire,
 *   2. Full constant-time c0 equality (ct_c0_wire == reenc_c0, where
 *      reenc_c0 = pk * e1' + e0' mod (X^r - 1) has zeroed high padding bits),
 *   3. Full constant-time error equality (e_dec == e_reenc, i.e., e' == H(m'))
 * into a single barriered mask (0xFFFFFFFFU on valid ciphertext, 0U on reject).
 */
uint32_t safe_bike_fo_verify_ct(
    const uint8_t *ct_c0_wire,
    const uint8_t *reenc_c0,
    uint32_t r_bits,
    const uint8_t *e_dec,
    const uint8_t *e_reenc,
    size_t e_bytes
);

/*
 * Selects m_prime into m_out when success_mask == 0xFFFFFFFFU, or implicit-
 * rejection secret sigma when success_mask == 0x00000000U, in constant time.
 */
void safe_bike_fo_select_message(
    uint8_t *m_out,
    const uint8_t *m_prime,
    const uint8_t *sigma,
    size_t m_bytes,
    uint32_t success_mask
);

/* =========================================================================
 * Block 2: Unsigned Borrow Comparison, Zero-DIV k_sqr, Endian-Clean & 192-Bit
 *          Fisher-Yates Support Samplers, and Full Stack/Scratch Zeroization
 * ========================================================================= */

/*
 * Unsigned 32-bit constant-time comparison via 64-bit borrow + register
 * barrier. Returns 0xFFFFFFFFU when a < b (unsigned) and 0x00000000U when
 * a >= b, fixing x86 signed setl defects on values >= 0x80000000U
 * (including IDX_INVALID_VAL = 0xFFFFFFFFU).
 */
SAFE_PQC_INLINE uint32_t safe_bike_u32_lt_mask(uint32_t a, uint32_t b) {
    uint64_t borrow = ((uint64_t)a - (uint64_t)b) >> 63U;
    return SAFE_PQC_BARRIER_U32(UINT32_C(0) - (uint32_t)borrow);
}

/*
 * Computes (l_param * idx) mod r_bits with zero division instructions across
 * -O0/-Os/-O2/-O3 and 32-bit targets via certified SplitRank floor-reciprocals.
 */
uint32_t safe_bike_ksqr_map_ct(uint32_t l_param, uint32_t idx, uint32_t r_bits);

/*
 * Populates map_out[0..count-1] with map_out[i] = (l_param * i) mod r_bits
 * via branchless additive modular wrap (zero divisions and zero per-element
 * multiplications).
 */
void safe_bike_ksqr_generate_map_ct(
    uint32_t *map_out,
    uint32_t count,
    uint32_t l_param,
    uint32_t r_bits
);

/*
 * Computes c_poly = a_poly^(2^k) mod (X^r_bits - 1) where l_param = 2^(-k) mod
 * r_bits, using branchless additive modular wrap with zero divisions and
 * canonical zeroing of unused trailing bits in c_poly. Safe for c_poly == a_poly.
 */
int safe_bike_ksqr_permute(
    uint8_t *c_poly,
    const uint8_t *a_poly,
    uint32_t l_param,
    uint32_t r_bits
);

/*
 * Constant-time sequential 64-bit word sweep setting bits in r_poly[0..r_bytes-1]
 * for every index wlist[j] in [first_pos, first_pos + r_bits),endian-clean on
 * both Little-Endian and Big-Endian hosts, scrubbing all internal pos_qw and
 * pos_bit scratch arrays before return.
 */
int safe_bike_secure_set_bits_ct(
    uint8_t *r_poly,
    uint32_t r_bits,
    uint32_t first_pos,
    const uint32_t *wlist,
    size_t w_size
);

/*
 * Endian-clean Round-4 BIKE KAT-compatible inward Fisher-Yates index sampler.
 * Consumes 4 * num_indices bytes from prf_bytes using explicit little-endian
 * 32-bit loads so Little-Endian x86_64/ARM64/RISC-V and Big-Endian s390x
 * produce bit-identical index lists. Returns 0 on success, -1 on invalid args.
 */
int safe_bike_sample_fisher_yates_kat(
    uint32_t *wlist_out,
    size_t num_indices,
    uint32_t max_idx_val,
    const uint8_t *prf_bytes,
    size_t prf_len
);

/*
 * Zero-bias, zero-rejection, zero-division 192-bit fixed-point constant-time
 * inward Fisher-Yates index sampler replacing variable-time UNIFORM_SAMPLING.
 * Consumes 24 * num_indices bytes from prf_bytes (TVD < 2^-168).
 * Returns 0 on success, -1 on invalid args.
 */
int safe_bike_sample_fisher_yates_ct192(
    uint32_t *wlist_out,
    size_t num_indices,
    uint32_t max_idx_val,
    const uint8_t *prf_bytes,
    size_t prf_len
);

/*
 * Explicit scratch workspace for deterministic zeroization auditing of full
 * D*4 / T*4 wlist buffers, 64-bit word-scatter arrays, and PRF stream bytes.
 */
typedef struct {
    uint32_t wlist[SAFE_BIKE_MAX_T];
    uint32_t pos_qw[SAFE_BIKE_MAX_T];
    uint64_t pos_bit[SAFE_BIKE_MAX_T];
    uint64_t shake_state[25];
    uint8_t prf_stream[48U * SAFE_BIKE_MAX_D];
} safe_bike_sample_ws_t;

/* Self-contained endian-neutral FIPS 202 SHAKE256 XOF (zero divisions). */
void safe_bike_shake256(
    uint8_t *out,
    size_t out_len,
    const uint8_t *in,
    size_t in_len
);

/*
 * Generates Round-4 BIKE secret key polynomials (h0, h1) and index lists
 * (h0_wlist, h1_wlist) of weight d_weight over r_bits from a 32-byte seed,
 * scrubbing all D*4 temporary wlist bytes, scatter scratch, and SHAKE256 state.
 */
int safe_bike_generate_sk_kat_ws(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
);

int safe_bike_generate_sk_kat(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
);

int safe_bike_generate_sk_ct192_ws(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
);

int safe_bike_generate_sk_ct192(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
);

/*
 * Generates Round-4 BIKE error vector (e0, e1) of joint weight t_weight over
 * 2 * r_bits from a 32-byte seed, scrubbing ALL T*4 bytes of wlist (fixing
 * upstream sizeof(*wlist) == 4), scatter scratch arrays, and SHAKE256 state.
 */
int safe_bike_generate_error_vector_kat_ws(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
);

int safe_bike_generate_error_vector_kat(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
);

int safe_bike_generate_error_vector_ct192_ws(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
);

int safe_bike_generate_error_vector_ct192(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
);

/* =========================================================================
 * Block 3: Safe OSXSAVE + XGETBV + AVX-512BW/DQ CPUID Feature Detector
 * ========================================================================= */

#define SAFE_BIKE_ISA_PORTABLE UINT32_C(0x01)
#define SAFE_BIKE_ISA_PCLMUL   UINT32_C(0x02)
#define SAFE_BIKE_ISA_AVX2     UINT32_C(0x04)
#define SAFE_BIKE_ISA_AVX512   UINT32_C(0x08)
#define SAFE_BIKE_ISA_VPCLMUL  UINT32_C(0x10)

/*
 * Pure leaf evaluator validating OSXSAVE, XCR0 YMM (0x06) and ZMM+opmask
 * (0xE6) OS state, and full AVX512F + AVX512DQ + AVX512BW + AVX512VL support.
 */
uint32_t safe_bike_eval_x86_isa_leaves(
    uint32_t max_leaf,
    uint32_t leaf1_ecx,
    uint64_t xcr0,
    uint32_t leaf7_ebx,
    uint32_t leaf7_ecx
);

/*
 * Thread-safe runtime ISA detector preventing SIGILL on Knights Landing and
 * hypervisors/containers with YMM or ZMM disabled in XCR0.
 */
uint32_t safe_bike_detect_isa(void);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_BIKE_H */
