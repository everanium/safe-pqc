/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division building blocks for Classic McEliece (PQClean
 * parameter sets (SYS_N, SYS_T) in {(3488, 64), (4608, 96), (6688, 128),
 * (6960, 119), (8192, 128)}):
 *   1. Fixed-trip branchless stream compaction gen_e with 100% bit-exact
 *      PQClean KAT parity and zero ind[count++] secret-address/branch leaks,
 *   2. Zero-rejection 192-bit fixed-point Robert Floyd gen_e profile,
 *   3. Zero-IDIV unsigned Benes controlbits generator with full workspace
 *      initialization and secret zeroization.
 */

#ifndef SAFE_MCELIECE_H
#define SAFE_MCELIECE_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Classic McEliece Parameter Constants (All 5 Shipped Dimensions)
 * ========================================================================= */

#define SAFE_MCELIECE_348864_N   3488U
#define SAFE_MCELIECE_348864_T   64U
#define SAFE_MCELIECE_348864_M   12U

#define SAFE_MCELIECE_460896_N   4608U
#define SAFE_MCELIECE_460896_T   96U
#define SAFE_MCELIECE_460896_M   13U

#define SAFE_MCELIECE_6688128_N  6688U
#define SAFE_MCELIECE_6688128_T  128U
#define SAFE_MCELIECE_6688128_M  13U

#define SAFE_MCELIECE_6960119_N  6960U
#define SAFE_MCELIECE_6960119_T  119U
#define SAFE_MCELIECE_6960119_M  13U

#define SAFE_MCELIECE_8192128_N  8192U
#define SAFE_MCELIECE_8192128_T  128U
#define SAFE_MCELIECE_8192128_M  13U

#define SAFE_MCELIECE_MAX_N      8192U
#define SAFE_MCELIECE_MAX_EBYTES 1024U
#define SAFE_MCELIECE_MAX_T      128U
#define SAFE_MCELIECE_MAX_BATCH  256U
#define SAFE_MCELIECE_MAX_W      13U
#define SAFE_MCELIECE_MAX_BENES  8192U

/*
 * Callback supplying len pseudorandom bytes into dst from caller DRBG state.
 * Must return 0 on success and non-zero on failure.
 */
typedef int (*safe_mceliece_rng_fn)(uint8_t *dst, size_t len, void *rng_ctx);

/*
 * Explicit scratch workspace for deterministic canary zeroization auditing of
 * gen_e (KAT compaction and 192-bit Floyd modes).
 */
typedef struct {
    uint32_t comp_keys[SAFE_MCELIECE_MAX_BATCH];
    uint32_t ind[SAFE_MCELIECE_MAX_T];
    uint32_t pos_qw[SAFE_MCELIECE_MAX_T];
    uint64_t pos_bit[SAFE_MCELIECE_MAX_T];
    uint8_t raw_buf[24U * SAFE_MCELIECE_MAX_T];
} safe_mceliece_gen_e_ws_t;

/* =========================================================================
 * Block 1: Constant-Time gen_e Stream Compaction (100% PQClean KAT Parity)
 * ========================================================================= */

/*
 * Evaluates a single 2 * sys_t candidate batch (4 * sys_t raw bytes) in
 * constant time:
 *   1. Masks each 16-bit little-endian draw to GFBITS = ceil(log2(sys_n)),
 *   2. Compacts all in-range draws (< sys_n) to the front in exact stream
 *      order via a fixed-trip Batcher odd-even merge network over 32-bit
 *      (invalid_bit << 30 | stream_idx << 16 | val) keys — executing 0
 *      per-draw branches and 0 secret-offset ind[count++] stores,
 *   3. Sorts the first sys_t compacted slots via Batcher odd-even merge sort,
 *   4. Computes a barriered retry mask: (valid_count < sys_t) | has_adj_dup.
 *
 * Returns 0xFFFFFFFFU when the batch succeeded (first sys_t distinct sorted
 * indices are in ind_out[0..sys_t-1]) and 0x00000000U when a batch retry is
 * required. Internal comp_keys scratch is NOT left dirty when scrubbed by caller.
 */
uint32_t safe_mceliece_compact_batch_kat_ct(
    uint32_t *ind_out,
    uint32_t *comp_keys_scratch,
    const uint8_t *batch_bytes,
    uint32_t sys_n,
    uint32_t sys_t
);

/*
 * Generates a fixed-weight error vector e[0 .. sys_n/8 - 1] of Hamming weight
 * sys_t with 100% bit-for-bit PQClean KAT parity across every DRBG stream
 * (including multi-retry boundary streams), exposing ONLY the 1-bit public
 * batch-retry boolean per 4 * sys_t draw batch and scrubbing all workspace
 * buffers via safe_pqc_zeroize before returning.
 * If retries_out != NULL, writes the number of rejected batches prior to accept.
 */
int safe_mceliece_gen_e_kat_ct_ws(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    size_t *retries_out,
    safe_mceliece_gen_e_ws_t *ws
);

int safe_mceliece_gen_e_kat_ct(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    size_t *retries_out
);

/* =========================================================================
 * Block 2: Zero-Rejection 192-Bit Floyd gen_e & Zero-IDIV Benes controlbits
 * ========================================================================= */

/*
 * Single-pass, zero-rejection, zero-division constant-time fixed-weight error
 * vector generator using 192-bit fixed-point Robert Floyd sampling (24 * sys_t
 * DRBG bytes), Batcher odd-even merge sort, and 64-bit sequential word scatter.
 * Eliminates the 44.7%..70.7% batch retry loop of rejection-based gen_e.
 */
int safe_mceliece_gen_e_floyd192_ct_ws(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    safe_mceliece_gen_e_ws_t *ws
);

int safe_mceliece_gen_e_floyd192_ct(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx
);

/*
 * Unsigned shift-based Benes recursion step descriptor replacing signed
 * long long divisions (/ 2, / 4, / 8) that emit 4 signed idiv instructions
 * under gcc -Os in PQClean controlbits.c.
 */
typedef struct {
    size_t half_n;
    size_t quarter_n;
    size_t q_int32_offset;
    size_t last_layer_pos;
    size_t child0_pos;
    size_t child1_pos;
    size_t child_step;
    size_t total_cb_bytes;
} safe_mceliece_cb_step_t;

void safe_mceliece_cbrecursion_index_nodiv(
    safe_mceliece_cb_step_t *out_idx,
    size_t pos,
    size_t step,
    uint32_t w,
    size_t n
);

/*
 * Explicit workspace for zero-IDIV Benes control-bit generation (supports
 * 1 <= w <= 13, n = 2^w <= 8192 covering all Classic McEliece parameter sets).
 */
typedef struct {
    int32_t temp[2U * SAFE_MCELIECE_MAX_BENES];
    int16_t q_buf[2U * SAFE_MCELIECE_MAX_BENES];
    int16_t pi_test[SAFE_MCELIECE_MAX_BENES];
} safe_mceliece_cb_ws_t;

/*
 * Computes (2*w - 1)*(n/2) Benes network control bits from secret permutation
 * pi[0..n-1] (1 <= w <= 13, n == (1U << w)):
 *   - Eliminates all 4 signed idiv instructions at -Os via unsigned shifts,
 *   - Fixes upstream 4x undersized memset(temp, 0, 2*n) -> 2*n*sizeof(int32_t)
 *     and 2x undersized memset(pi_test, 0, n) -> n*sizeof(int16_t),
 *   - Verifies routing parity against pi in constant time and scrubs all
 *     2*n*sizeof(int32_t) temp and n*sizeof(int16_t) pi_test bytes via
 *     safe_pqc_zeroize.
 * Returns 0 on valid permutation and -1 on invalid parameters or non-bijection.
 */
int safe_mceliece_controlbits_ct_ws(
    uint8_t *out,
    const int16_t *pi,
    uint32_t w,
    uint32_t n,
    safe_mceliece_cb_ws_t *ws
);

int safe_mceliece_controlbits_ct(
    uint8_t *out,
    const int16_t *pi,
    uint32_t w,
    uint32_t n
);

/* Self-contained zero-division SHAKE256 helper for KAT/DRBG testing. */
void safe_mceliece_shake256(
    uint8_t *out,
    size_t out_len,
    const uint8_t *in,
    size_t in_len
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_MCELIECE_H */
