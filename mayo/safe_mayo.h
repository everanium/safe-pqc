/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Zero-division constant-time linear-system echelon reduction, bounds-exact
 * solution sampling over GF(16), SplitRank certified back-substitution bound
 * computation, and canonical odd-nibble signature decoding for MAYO.
 */

#ifndef SAFE_MAYO_H
#define SAFE_MAYO_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes matching upstream MAYO conventions. */
#define SAFE_MAYO_OK   0
#define SAFE_MAYO_ERR (-1)

/* Maximum supported linear-system dimensions (covers MAYO-1/2/3/5 and dynamic sets). */
#define SAFE_MAYO_M_MAX      160
#define SAFE_MAYO_KO_MAX     160
#define SAFE_MAYO_ACOLS_MAX  (SAFE_MAYO_KO_MAX + 1)
#define SAFE_MAYO_MAX_D      256

/* Official Round-3 MAYO parameter constants. */
#define SAFE_MAYO_1_N  88
#define SAFE_MAYO_1_M  80
#define SAFE_MAYO_1_O  8
#define SAFE_MAYO_1_K  10
#define SAFE_MAYO_1_KO (SAFE_MAYO_1_K * SAFE_MAYO_1_O)

#define SAFE_MAYO_2_N  86
#define SAFE_MAYO_2_M  64
#define SAFE_MAYO_2_O  13
#define SAFE_MAYO_2_K  5
#define SAFE_MAYO_2_KO (SAFE_MAYO_2_K * SAFE_MAYO_2_O)

#define SAFE_MAYO_3_N  118
#define SAFE_MAYO_3_M  108
#define SAFE_MAYO_3_O  10
#define SAFE_MAYO_3_K  11
#define SAFE_MAYO_3_KO (SAFE_MAYO_3_K * SAFE_MAYO_3_O)

#define SAFE_MAYO_5_N  154
#define SAFE_MAYO_5_M  142
#define SAFE_MAYO_5_O  12
#define SAFE_MAYO_5_K  12
#define SAFE_MAYO_5_KO (SAFE_MAYO_5_K * SAFE_MAYO_5_O)

typedef struct {
    int n;
    int m;
    int o;
    int k;
    const char *name;
} safe_mayo_params_t;

extern const safe_mayo_params_t SAFE_MAYO_1;
extern const safe_mayo_params_t SAFE_MAYO_2;
extern const safe_mayo_params_t SAFE_MAYO_3;
extern const safe_mayo_params_t SAFE_MAYO_5;

/*
 * Constant-time GF(16) = GF(2)[x] / (x^4 + x + 1) scalar and 8-way unpacked
 * nibble arithmetic hardened with universal register value barriers.
 */
SAFE_PQC_INLINE uint8_t safe_mayo_gf16_add(uint8_t a, uint8_t b) {
    return (uint8_t)((a ^ b) & 0x0FU);
}

SAFE_PQC_INLINE uint8_t safe_mayo_gf16_sub(uint8_t a, uint8_t b) {
    return (uint8_t)((a ^ b) & 0x0FU);
}

SAFE_PQC_INLINE uint8_t safe_mayo_gf16_mul(uint8_t a, uint8_t b) {
    uint32_t ua = (uint32_t)a & 0x0FU;
    uint32_t ub = (uint32_t)b & 0x0FU;
    uint32_t m0 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (ua & 1U));
    uint32_t m1 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 1) & 1U));
    uint32_t m2 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 2) & 1U));
    uint32_t m3 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((ua >> 3) & 1U));
    uint32_t p = (ub & m0) ^ ((ub << 1) & m1) ^ ((ub << 2) & m2) ^ ((ub << 3) & m3);
    uint32_t top_p = p & UINT32_C(0xF0);
    return (uint8_t)((p ^ (top_p >> 4) ^ (top_p >> 3)) & UINT32_C(0x0F));
}

SAFE_PQC_INLINE uint64_t safe_mayo_mul_fx8(uint8_t a, uint64_t b) {
    uint64_t ua = (uint64_t)a & UINT64_C(0x0F);
    uint64_t ub = b & UINT64_C(0x0F0F0F0F0F0F0F0F);
    uint64_t m0 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (ua & UINT64_C(1)));
    uint64_t m1 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 1) & UINT64_C(1)));
    uint64_t m2 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 2) & UINT64_C(1)));
    uint64_t m3 = SAFE_PQC_BARRIER_U64(UINT64_C(0) - ((ua >> 3) & UINT64_C(1)));
    uint64_t p = (ub & m0) ^ ((ub << 1) & m1) ^ ((ub << 2) & m2) ^ ((ub << 3) & m3);
    uint64_t top_p = p & UINT64_C(0xF0F0F0F0F0F0F0F0);
    return (p ^ (top_p >> 4) ^ (top_p >> 3)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
}

SAFE_PQC_INLINE uint8_t safe_mayo_gf16_inv(uint8_t a) {
    uint8_t a2 = safe_mayo_gf16_mul(a, a);
    uint8_t a4 = safe_mayo_gf16_mul(a2, a2);
    uint8_t a8 = safe_mayo_gf16_mul(a4, a4);
    uint8_t a6 = safe_mayo_gf16_mul(a2, a4);
    return safe_mayo_gf16_mul(a8, a6);
}

/*
 * Fix M1 & Fix M2 (#3): Zero-division back-substitution column upper bound.
 * Computes min(row + floor(32 / (m - row)), ko - 1) for 0 <= row < m and ko >= 1
 * using a certified SplitRank 24-bit ceil-reciprocal table over d = m - row in
 * [1, 256] (with d > 256 yielding floor(32 / d) == 0), emitting 0 hardware or
 * library division instructions across all optimization levels and clamping
 * strictly to ko - 1 so column ko (the augmented RHS) is never written into x.
 */
int safe_mayo_backsub_bound(int row, int m, int ko);

/*
 * Fix M3: Constant-time row-echelon reduction over GF(16) on an nrows x ncols
 * byte-per-nibble matrix A (1 <= nrows <= SAFE_MAYO_M_MAX,
 * 2 <= ncols <= SAFE_MAYO_ACOLS_MAX).
 *
 * Uses universal opaque register barriers across all GCC/Clang/MSVC targets
 * (closing GCC <= 12 MAYO_BLOCKER == 0 branch/store synthesis), SIMD lane
 * comparisons replacing secret shift counts in AVX2, and DSE-resistant stack
 * scrubbing of the internal echelon workspace.
 */
void safe_mayo_ef_ref(uint8_t *A, int nrows, int ncols);
void safe_mayo_ef_ct(uint8_t *A, int nrows, int ncols);

/*
 * Fix M1, Fix M2, Fix M3: Bounds-exact constant-time linear solver sampling x
 * such that A[:, 0..ko-1] * x = y over GF(16) starting from randomness r.
 *
 * Buffer contracts (strictly honored with 0 out-of-bounds reads or writes):
 *   - A: m * (ko + 1) bytes (row-major, 1 nibble per byte; zeroized on exit)
 *   - y: m bytes (1 nibble per byte)
 *   - r: exact ko = k * o bytes (1 nibble per byte)
 *   - x: exact ko = k * o bytes (1 nibble per byte; zeroized on rank failure)
 *
 * Returns 1 when A[:, 0..ko-1] has full row rank m, or 0 when rank-deficient.
 */
int safe_mayo_sample_solution_ref(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
);

int safe_mayo_sample_solution_ct(
    const safe_mayo_params_t *p,
    uint8_t *A,
    const uint8_t *y,
    const uint8_t *r,
    uint8_t *x
);

/*
 * Fix M4: Canonical nibble decoder unpacking elen GF(16) elements from
 * (elen + 1) >> 1 packed bytes in src into dst[0..elen-1].
 * When elen is odd, verifies that the unused upper nibble (src[elen >> 1] & 0xF0)
 * is zero in constant time; on violation, zeroizes dst and returns SAFE_MAYO_ERR.
 */
int safe_mayo_decode_nibble_canonical(const uint8_t *src, uint8_t *dst, size_t elen);

/* Returns the active backend name ("avx2", "neon", or "portable"). */
const char *safe_mayo_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_MAYO_H */
