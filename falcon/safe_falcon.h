/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Portable ISO C99 constant-time, zero-DIV, zero-FPU building blocks for
 * Falcon (NIST Round 3 / PQClean) and FN-DSA (Pre-FIPS 206):
 *   1. Bit-exact IEEE-754 binary64 division (fpr_div) and Q32.32 fixed-point
 *      division (inner_fxr_div) backed by safe_pqc_ct_divmod128by64.
 *   2. Zero-IDIV certified floor-reciprocal quotient/remainder modulo 31 for
 *      RNS Babai scaling under -Os/-O0 and power-of-two scratch alignment.
 *   3. Normalized posit64(es=2) + quire512 complex FFT, 2D Babai nearest-plane
 *      reduction engine, and full NTRUSolve basis solver eliminating 53-bit
 *      floating-point intermediate cancellation (rescuing official NIST
 *      Falcon-512 Seed 50, Candidate 2) with DSE-resistant scratch wiping.
 */

#ifndef SAFE_FALCON_H
#define SAFE_FALCON_H

#include <stddef.h>
#include <stdint.h>
#include "safe_pqc.h"
#include "safe_posit.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Falcon prime modulus q = 12289 and maximum supported log2 ring degree. */
#define SAFE_FALCON_Q        12289
#define SAFE_FALCON_MAX_LOGN 10U

/* Scratch buffer byte size required by safe_falcon_ntru_solve_posit and safe_falcon_ntru_solve_fpr_ct. */
#define SAFE_FALCON_NTRU_TMP_BYTES(logn) (((size_t)104U << (logn)) + (size_t)2048U)

/* =========================================================================
 * Block 1: Bit-Exact Zero-DIV / Zero-FPU IEEE-754 fpr & Q32.32 fxr Division
 * ========================================================================= */

/*
 * Bit-exact zero-DIV, zero-FPU replacement for Falcon / PQClean IEEE-754
 * binary64 fpr_div(x, y) using safe_pqc_ct_divmod128by64. Matches upstream
 * FALCON_FPEMU fpr_div bit-for-bit across normal numbers, signed zeros,
 * subnormal/underflow flush, exponent bounds, signs, and Round-to-Nearest-Even
 * halfway ties.
 */
uint64_t safe_falcon_fpr_div(uint64_t x, uint64_t y);

/*
 * Companion zero-DIV, zero-FPU IEEE-754 binary64 integer-emulated primitives
 * matching Falcon FALCON_FPEMU bit-for-bit.
 */
uint64_t safe_falcon_fpr_scaled(int64_t i, int sc);
uint64_t safe_falcon_fpr_add(uint64_t x, uint64_t y);
uint64_t safe_falcon_fpr_sub(uint64_t x, uint64_t y);
uint64_t safe_falcon_fpr_mul(uint64_t x, uint64_t y);
int64_t  safe_falcon_fpr_rint(uint64_t x);
int      safe_falcon_fpr_lt(uint64_t x, uint64_t y);

/*
 * Bit-exact zero-DIV, zero-FPU replacement for Pre-FIPS 206 FN-DSA Q32.32
 * fixed-point inner_fxr_div(x, y) using safe_pqc_ct_divmod128by64.
 */
uint64_t safe_fndsa_fxr_div(uint64_t x, uint64_t y);

SAFE_PQC_INLINE int64_t safe_fndsa_fxr_div_i64(int64_t x, int64_t y) {
    return (int64_t)safe_fndsa_fxr_div((uint64_t)x, (uint64_t)y);
}

/* =========================================================================
 * Block 2: Zero-IDIV (-Os / -O0 / 32-bit ARM) Scale Reduction & Alignment
 * ========================================================================= */

/* Certified floor-reciprocal constant for divisor 31: ceil(2^21 / 31) = 67651. */
#define SAFE_FALCON_RECIP31_MUL   UINT32_C(67651)
#define SAFE_FALCON_RECIP31_SHIFT 21U
#define SAFE_FALCON_DIVREM31_MAX  UINT32_C(63487)

/*
 * Computes *q_out = scale_k / 31 and *r_out = scale_k % 31 in constant time
 * with zero division instructions across all compiler optimization levels
 * (-O0, -Os, -O2, -O3) for every scale_k in [0, 63487].
 */
void safe_falcon_divrem31(uint32_t scale_k, uint32_t *q_out, uint32_t *r_out);

/*
 * Power-of-two upward pointer alignment helpers replacing `k % sizeof(fpr)`
 * and `k % sizeof(uint32_t)` without modulo instructions at -O0 / -Os.
 */
SAFE_PQC_INLINE size_t safe_falcon_align_u64_offset(size_t byte_off) {
    return (byte_off + (size_t)7U) & ~(size_t)7U;
}

SAFE_PQC_INLINE size_t safe_falcon_align_u32_offset(size_t byte_off) {
    return (byte_off + (size_t)3U) & ~(size_t)3U;
}

SAFE_PQC_INLINE void *safe_falcon_align_fpr_ptr(void *base, void *data) {
    uint8_t *cb = (uint8_t *)base;
    uint8_t *cd = (uint8_t *)data;
    size_t diff = (size_t)(cd - cb);
    return (void *)(cb + safe_falcon_align_u64_offset(diff));
}

SAFE_PQC_INLINE void *safe_falcon_align_u32_ptr(void *base, void *data) {
    uint8_t *cb = (uint8_t *)base;
    uint8_t *cd = (uint8_t *)data;
    size_t diff = (size_t)(cd - cb);
    return (void *)(cb + safe_falcon_align_u32_offset(diff));
}

/* =========================================================================
 * Block 3: Normalized posit64(es=2) + quire512 Babai NTRUSolve Engine
 * ========================================================================= */

/*
 * Complex multiplication (d_re + i*d_im) = (a_re + i*a_im) * (b_re + i*b_im)
 * evaluated without intermediate rounding via two 512-bit quire accumulators
 * and a single final Round-to-Nearest-Even projection to posit64(es=2).
 */
void safe_falcon_posit_complex_mul(
    safe_posit64_t *d_re,
    safe_posit64_t *d_im,
    safe_posit64_t a_re,
    safe_posit64_t a_im,
    safe_posit64_t b_re,
    safe_posit64_t b_im
);

/*
 * Forward and inverse split-half complex FFT over Z[X]/(X^N + 1) (N = 2^logn,
 * 1 <= logn <= 10) in posit64(es=2) + quire512 arithmetic.
 */
void safe_falcon_posit_fft(safe_posit64_t *f, unsigned logn);
void safe_falcon_posit_ifft(safe_posit64_t *f, unsigned logn);

/*
 * Computes d[u] = 1 / (|a[u]|^2 + |b[u]|^2) for u in [0, N/2) in FFT domain,
 * accumulating the four squared terms in quire512 before a single division.
 */
void safe_falcon_posit_invnorm2_fft(
    safe_posit64_t *d,
    const safe_posit64_t *a,
    const safe_posit64_t *b,
    unsigned logn
);

/*
 * Computes the 2D Babai inner-product numerator d = F * adj(f) + G * adj(g)
 * in FFT domain, accumulating all four pairwise products for Re(d[u]) and
 * Im(d[u]) inside quire512 without intermediate rounding cancellation.
 */
void safe_falcon_posit_add_muladj_fft(
    safe_posit64_t *d,
    const safe_posit64_t *F,
    const safe_posit64_t *G,
    const safe_posit64_t *f,
    const safe_posit64_t *g,
    unsigned logn
);

/*
 * Executes one normalized 2D Babai nearest-plane multiplier step:
 * given normalized time-domain approximations (F_norm, G_norm) and precomputed
 * FFT-domain (f_fft, g_fft, invnorm_fg_fft), computes
 *   k_out[u] = round_to_even(2^(-dc) * iFFT((FFT(F)*adj(f) + FFT(G)*adj(g)) * invnorm))[u]
 * Returns 1 when every scaled coefficient satisfies |xv| < 2^31 - 1, or 0 on
 * range overflow. Wipes scratch_2n (capacity >= 2 * 2^logn posit64 words).
 */
int safe_falcon_posit_babai_reduce_step(
    int32_t *k_out,
    const safe_posit64_t *F_norm,
    const safe_posit64_t *G_norm,
    const safe_posit64_t *f_fft,
    const safe_posit64_t *g_fft,
    const safe_posit64_t *invnorm_fg_fft,
    int32_t dc,
    unsigned logn,
    safe_posit64_t *scratch_2n
);

/*
 * Evaluates the Gram-Schmidt orthogonalized squared norm ||B~||^2 of (f, g)
 * in posit64(es=2) + quire512 (2*N-term exact quire sum of squares) and wipes
 * scratch_3n (capacity >= 3 * 2^logn posit64 words).
 */
safe_posit64_t safe_falcon_posit_gs_norm(
    const int8_t *f,
    const int8_t *g,
    unsigned logn,
    safe_posit64_t *scratch_3n
);

/*
 * Solves f * G - g * F = 12289 mod (X^N + 1) (N = 2^logn, 1 <= logn <= 10)
 * using RNS tower-of-rings resultant lifting, constant-time binary extended
 * GCD, and normalized posit64(es=2) + quire512 2D Babai reduction.
 * Verifies max(|F[u]|, |G[u]|) <= lim and wipes tmp before returning 1 (success)
 * or 0 (unsolvable / out-of-bounds basis).
 */
int safe_falcon_ntru_solve_posit(
    unsigned logn,
    int8_t *F,
    int8_t *G,
    const int8_t *f,
    const int8_t *g,
    int lim,
    void *tmp,
    size_t tmp_len
);

/* Diagnostic record for tracing 53-bit fpr Babai overflow rejections. */
typedef struct {
    unsigned failed_depth;
    int32_t  failed_scale_k;
    int      babai_overflow;
} safe_falcon_ntru_diag_t;

/*
 * Bit-exact zero-DIV, zero-FPU 53-bit IEEE-754 fpr NTRUSolve engine (backed by
 * safe_falcon_fpr_div and safe_falcon_divrem31) preserving 100% NIST Round 3 /
 * PQClean rejection parity while recording any 53-bit Babai overflow site in
 * diag_out (when non-NULL) and wiping tmp before return.
 */
int safe_falcon_ntru_solve_fpr_ct(
    unsigned logn,
    int8_t *F,
    int8_t *G,
    const int8_t *f,
    const int8_t *g,
    int lim,
    void *tmp,
    size_t tmp_len,
    safe_falcon_ntru_diag_t *diag_out
);

/*
 * Verifies algebraically over Z[X]/(X^N + 1) (N = 2^logn) that
 *   f * G - g * F == 12289
 * and max(|F[u]|, |G[u]|) <= lim. Stores max(|F|, |G|) in *max_abs_out when
 * max_abs_out != NULL. Returns 1 if valid, 0 otherwise.
 */
int safe_falcon_verify_ntru_equation(
    unsigned logn,
    const int8_t *f,
    const int8_t *g,
    const int8_t *F,
    const int8_t *G,
    int lim,
    int *max_abs_out
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_FALCON_H */
