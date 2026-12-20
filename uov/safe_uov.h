/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time barrier-hardened GF(16) and GF(256) field arithmetic,
 * register-only tower-field GF(256) inversion, zero-initialized tail-safe
 * partial vector helpers, table-free fixsliced AES-128 key schedules, and
 * DSE-resistant zeroized Gaussian elimination and back-substitution for UOV.
 */

#ifndef SAFE_UOV_H
#define SAFE_UOV_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum supported linear-system dimension _O (covers OV-Ip 44/45, OV-Is 64, OV-III 72, OV-V 96). */
#define SAFE_UOV_MAX_O 128U

/* Canonical UOV parameter dimensions. */
#define SAFE_UOV_IS_N   160U
#define SAFE_UOV_IS_O    64U
#define SAFE_UOV_IP44_N 112U
#define SAFE_UOV_IP44_O  44U
#define SAFE_UOV_IP_N   119U
#define SAFE_UOV_IP_O    45U
#define SAFE_UOV_III_N  193U
#define SAFE_UOV_III_O   72U
#define SAFE_UOV_V_N    259U
#define SAFE_UOV_V_O     96U

/* =========================================================================
 * Fix U1: DSE-Resistant Memory, Heap Key, and Stack Zeroization Wrappers
 * ========================================================================= */

void safe_uov_zeroize(void *ptr, size_t len);
void safe_uov_secure_free(void *ptr, size_t len);
void safe_uov_wipe_stack(size_t bytes);

/* =========================================================================
 * Fix U2: Zero-Initialized Tail-Safe Partial Staging Helpers
 * ========================================================================= */

void safe_uov_load_tail16(uint8_t dst16[16], const uint8_t *src, size_t num_bytes);
void safe_uov_store_tail16(uint8_t *dst, size_t num_bytes, const uint8_t src16[16]);
void safe_uov_load_tail32(uint8_t dst32[32], const uint8_t *src, size_t num_bytes);
void safe_uov_store_tail32(uint8_t *dst, size_t num_bytes, const uint8_t src32[32]);

/* =========================================================================
 * Fix U3: Universal Register-Barrier Pivot & Nonzero Predicates
 * ========================================================================= */

/* Returns 0xFF when p == 0, and 0x00 when p != 0, routed through an opaque register barrier. */
SAFE_PQC_INLINE uint8_t safe_uov_if_zero_then_0xff(uint8_t p) {
    return (uint8_t)(safe_pqc_ct_is_zero_u32((uint32_t)p) & UINT32_C(0xFF));
}

/* Returns 1 when (a & 0x0F) != 0, and 0 when (a & 0x0F) == 0, barrier-protected. */
SAFE_PQC_INLINE uint8_t safe_uov_gf16_is_nonzero(uint8_t a) {
    uint32_t nz = ~safe_pqc_ct_is_zero_u32((uint32_t)a & UINT32_C(0x0F));
    return (uint8_t)(SAFE_PQC_BARRIER_U32(nz) & UINT32_C(1));
}

/* Returns 1 when a != 0, and 0 when a == 0, barrier-protected. */
SAFE_PQC_INLINE uint8_t safe_uov_gf256_is_nonzero(uint8_t a) {
    uint32_t nz = ~safe_pqc_ct_is_zero_u32((uint32_t)a);
    return (uint8_t)(SAFE_PQC_BARRIER_U32(nz) & UINT32_C(1));
}

/* =========================================================================
 * Constant-Time GF(16) = GF(2)[x] / (x^4 + x + 1) &
 * GF(256) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1) Primitives
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t safe_uov_bit_mask_u32(uint32_t b, unsigned bit_idx) {
    return SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((b >> bit_idx) & UINT32_C(1)));
}

SAFE_PQC_INLINE uint8_t safe_uov_gf16_mul(uint8_t a, uint8_t b) {
    uint32_t ua = (uint32_t)a & UINT32_C(0x0F);
    uint32_t ub = (uint32_t)b & UINT32_C(0x0F);
    uint32_t r8 = (ub & safe_uov_bit_mask_u32(ua, 0U))
                ^ ((ub << 1) & safe_uov_bit_mask_u32(ua, 1U))
                ^ ((ub << 2) & safe_uov_bit_mask_u32(ua, 2U))
                ^ ((ub << 3) & safe_uov_bit_mask_u32(ua, 3U));
    uint32_t r4 = r8
                ^ (UINT32_C(3)  & safe_uov_bit_mask_u32(r8, 4U))
                ^ (UINT32_C(6)  & safe_uov_bit_mask_u32(r8, 5U))
                ^ (UINT32_C(12) & safe_uov_bit_mask_u32(r8, 6U));
    return (uint8_t)(r4 & UINT32_C(0x0F));
}

SAFE_PQC_INLINE uint8_t safe_uov_gf16_squ(uint8_t a) {
    uint32_t ua = (uint32_t)a & UINT32_C(0x0F);
    uint32_t r4 = (ua & UINT32_C(1))
                ^ ((ua << 1) & UINT32_C(4))
                ^ (UINT32_C(3)  & safe_uov_bit_mask_u32(ua, 2U))
                ^ (UINT32_C(12) & safe_uov_bit_mask_u32(ua, 3U));
    return (uint8_t)(r4 & UINT32_C(0x0F));
}

SAFE_PQC_INLINE uint8_t safe_uov_gf16_inv_ct(uint8_t a) {
    uint8_t a2 = safe_uov_gf16_squ(a);
    uint8_t a4 = safe_uov_gf16_squ(a2);
    uint8_t a8 = safe_uov_gf16_squ(a4);
    uint8_t a6 = safe_uov_gf16_mul(a4, a2);
    return safe_uov_gf16_mul(a8, a6);
}

SAFE_PQC_INLINE uint8_t safe_uov_gf256_mul(uint8_t a, uint8_t b) {
    uint32_t a32 = (uint32_t)a;
    uint32_t b32 = (uint32_t)b;
    uint32_t r = a32 & safe_uov_bit_mask_u32(b32, 0U);
    unsigned i;
    for (i = 1U; i < 8U; i++) {
        a32 = ((a32 << 1) ^ (UINT32_C(0x1B) & safe_uov_bit_mask_u32(a32, 7U))) & UINT32_C(0xFF);
        r ^= a32 & safe_uov_bit_mask_u32(b32, i);
    }
    return (uint8_t)(r & UINT32_C(0xFF));
}

SAFE_PQC_INLINE uint8_t safe_uov_gf256_squ(uint8_t a) {
    uint32_t ua = (uint32_t)a;
    uint32_t r8 = (ua & UINT32_C(1))
                ^ ((ua << 1) & UINT32_C(0x04))
                ^ ((ua << 2) & UINT32_C(0x10))
                ^ ((ua << 3) & UINT32_C(0x40))
                ^ (UINT32_C(0x1B) & safe_uov_bit_mask_u32(ua, 4U))
                ^ (UINT32_C(0x6C) & safe_uov_bit_mask_u32(ua, 5U))
                ^ (UINT32_C(0xAB) & safe_uov_bit_mask_u32(ua, 6U))
                ^ (UINT32_C(0x9A) & safe_uov_bit_mask_u32(ua, 7U));
    return (uint8_t)(r8 & UINT32_C(0xFF));
}

/*
 * Fix U4: Register-Only GF(256) Inversion (0 memory LUTs, 0 divisions).
 *   - safe_uov_gf256_inv_ct: portable C99 algebraic Fermat chain (a^254).
 *   - safe_uov_gf256_inv_simd: GF((2^4)^2) tower-field VPSHUFB / PSHUFB / VTBL
 *     (or GFNI VGF2P8AFFINEINVQB), falling back to safe_uov_gf256_inv_ct.
 *   - safe_uov_gf256_inv_batch: vectorized batch inversion of len elements.
 */
uint8_t safe_uov_gf256_inv_ct(uint8_t a);
uint8_t safe_uov_gf256_inv_simd(uint8_t a);
void safe_uov_gf256_inv_batch(uint8_t *out, const uint8_t *in, size_t len);

/*
 * Fix U4: Table-free AES S-box and fully-fixsliced 4-round and 10-round
 * AES-128 key schedules & block encryptors retiring sbox_lut[256].
 */
uint8_t safe_uov_aes_sbox_ct(uint8_t x);
void safe_uov_aes128_4r_keyschedule_ffs_ct(uint32_t *rkeys_ffs, const uint8_t *key);
void safe_uov_aes128_keyschedule_ffs_ct(uint32_t *rkeys_ffs, const uint8_t *key);
void safe_uov_aes128_4r_encrypt_ffs_ct(
    uint8_t *ctext0,
    uint8_t *ctext1,
    const uint8_t *ptext0,
    const uint8_t *ptext1,
    const uint32_t *rkeys_ffs
);

/* =========================================================================
 * Fix U1/U2/U3/U4: Zeroized Constant-Time Gaussian Elimination & Solvers
 *
 * Compatible with upstream pqov matrix conventions:
 *   - sqmat_a: input is column-major len x len; overwritten with row-major
 *     row-echelon matrix on exit from gaussian_elim.
 *   - constant: input is RHS vector b; overwritten with transformed RHS by
 *     gaussian_elim and with solution x by back_substitute.
 *   - solve_ct: non-destructively solves col_mat_a * sol = b, scrubbing all
 *     intermediate echelon/pivot/multab workspaces on exit (and zeroizing sol
 *     when singular). Returns 1 if full rank, 0 if singular.
 * ========================================================================= */

unsigned safe_uov_gf16mat_gaussian_elim_ref(uint8_t *sqmat_a, uint8_t *constant, unsigned len);
void safe_uov_gf16mat_back_substitute_ref(uint8_t *constant, const uint8_t *sq_row_mat_a, unsigned len);
unsigned safe_uov_gf16mat_gaussian_elim_ct(uint8_t *sqmat_a, uint8_t *constant, unsigned len);
void safe_uov_gf16mat_back_substitute_ct(uint8_t *constant, const uint8_t *sq_row_mat_a, unsigned len);
unsigned safe_uov_gf16mat_solve_ct(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
);

unsigned safe_uov_gf256mat_gaussian_elim_ref(uint8_t *sqmat_a, uint8_t *constant, unsigned len);
void safe_uov_gf256mat_back_substitute_ref(uint8_t *constant, const uint8_t *sq_row_mat_a, unsigned len);
unsigned safe_uov_gf256mat_gaussian_elim_ct(uint8_t *sqmat_a, uint8_t *constant, unsigned len);
void safe_uov_gf256mat_back_substitute_ct(uint8_t *constant, const uint8_t *sq_row_mat_a, unsigned len);
unsigned safe_uov_gf256mat_solve_ct(
    uint8_t *sol,
    const uint8_t *col_mat_a,
    const uint8_t *b,
    unsigned len
);

/* Returns the active backend name ("gfni", "avx2", "ssse3", "neon", or "portable"). */
const char *safe_uov_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_UOV_H */
