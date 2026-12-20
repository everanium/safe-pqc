/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Full-scan constant-time polynomial infinity-norm verification, branchless
 * LowBits overflow hint generation, constant-time linear-sweep SampleInBall
 * challenge sampling, branchless monotone barrel-compaction RejBoundedPoly
 * secret key expansion, and DSE-resistant signing frame zeroization for ML-DSA
 * (NIST FIPS 204: ML-DSA-44, ML-DSA-65, ML-DSA-87).
 */

#ifndef SAFE_MLDSA_H
#define SAFE_MLDSA_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SAFE_MLDSA_N               256U
#define SAFE_MLDSA_Q               8380417
#define SAFE_MLDSA_MAX_NORM_BOUND  ((SAFE_MLDSA_Q - 1) / 8)
#define SAFE_MLDSA_GAMMA2_44       ((SAFE_MLDSA_Q - 1) / 88)
#define SAFE_MLDSA_GAMMA2_65_87    ((SAFE_MLDSA_Q - 1) / 32)

#define SAFE_MLDSA_TAU_44          39U
#define SAFE_MLDSA_TAU_65          49U
#define SAFE_MLDSA_TAU_87          60U

#define SAFE_MLDSA_CTILDE_44       32U
#define SAFE_MLDSA_CTILDE_65       48U
#define SAFE_MLDSA_CTILDE_87       64U

#define SAFE_MLDSA_ETA_2           2U
#define SAFE_MLDSA_ETA_4           4U

#define SAFE_MLDSA_CRHBYTES        64U
#define SAFE_MLDSA_SHAKE256_RATE   136U

/*
 * Full-scan constant-time infinity-norm verification over all 256 coefficients
 * without early exit, closing rejection-loop timing leakage on unmasked
 * h = c * t0 and w0 - c * s2. Returns 0 when 0 < B <= (Q - 1) / 8 and
 * |a[i]| < B for all i in [0, 255]; returns 1 otherwise.
 */
int safe_mldsa_poly_chknorm_ct(const int32_t a[SAFE_MLDSA_N], int32_t B);

/*
 * Full-scan constant-time vector infinity-norm check across poly_count
 * consecutive 256-coefficient polynomials without early exit across vector
 * coordinates.
 */
int safe_mldsa_polyvec_chknorm_ct(
    const int32_t *vec,
    size_t poly_count,
    int32_t B
);

/*
 * Branchless LowBits overflow hint predicate for gamma2 in
 * {(Q - 1) / 88 = 95232, (Q - 1) / 32 = 261888}, evaluating
 * (a0 > gamma2 || a0 < -gamma2 || (a0 == -gamma2 && a1 != 0)) with zero
 * conditional branches.
 */
unsigned int safe_mldsa_make_hint_ct(int32_t a0, int32_t a1, int32_t gamma2);

/*
 * Branchless polynomial hint generation over all 256 coefficients; stores
 * 0/1 hint bits into h[0..255] and returns the total Hamming weight.
 */
unsigned int safe_mldsa_poly_make_hint_ct(
    int32_t h[SAFE_MLDSA_N],
    const int32_t a0[SAFE_MLDSA_N],
    const int32_t a1[SAFE_MLDSA_N],
    int32_t gamma2
);

/*
 * Constant-time FIPS 204 SampleInBall challenge generator for tau in
 * {39, 49, 60} (seedlen in {32, 48, 64}), eliminating secret-indexed
 * c[b] cache reads and writes during rejected signing iterations while
 * producing bit-exact FIPS 204 polynomials.
 */
void safe_mldsa_sample_in_ball_ct(
    int32_t c[SAFE_MLDSA_N],
    const uint8_t *seed,
    size_t seedlen,
    unsigned int tau
);

/*
 * Division-free branchless stream compaction for secret key nibble sampling
 * (eta in {2, 4}), eliminating a[ctr++] secret write offsets and < 15 / < 9
 * branches via monotone barrel compaction and SplitRank * 205 >> 10 reduction.
 * Returns the number of sampled coefficients written into a[0 .. len - 1].
 */
unsigned int safe_mldsa_rej_eta_ct(
    int32_t *a,
    unsigned int len,
    const uint8_t *buf,
    unsigned int buflen,
    unsigned int eta
);

/*
 * Constant-time FIPS 204 RejBoundedPoly secret polynomial expansion from
 * SHAKE256(seed[64] || le16(nonce)) for eta in {2, 4}, producing bit-exact
 * FIPS 204 outputs across single-block and multi-block streams and scrubbing
 * all intermediate SHAKE256 and compaction buffers.
 */
void safe_mldsa_poly_uniform_eta_ct(
    int32_t a[SAFE_MLDSA_N],
    const uint8_t seed[SAFE_MLDSA_CRHBYTES],
    uint16_t nonce,
    unsigned int eta
);

/*
 * DSE-resistant zeroization helper for ML-DSA KeyGen/Sign secret workspace
 * buffers and call-stack frames.
 */
void safe_mldsa_wipe_signing_frame(
    void *secret_buf,
    size_t secret_len,
    size_t stack_bytes
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_MLDSA_H */
