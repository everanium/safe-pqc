/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Division-free VLA-free 10-level SplitRank reciprocal wire codecs
 * (Rq_decode / Rounded_decode and Rq_encode / Rounded_encode), certified
 * 14-bit floor-reciprocal division, and DSE-resistant secret polynomial
 * workspace zeroization for OpenSSH sntrup761 (p = 761, q = 4591).
 */

#ifndef SAFE_SNTRUP761_H
#define SAFE_SNTRUP761_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SAFE_SNTRUP761_P                761U
#define SAFE_SNTRUP761_Q                4591
#define SAFE_SNTRUP761_Q12              2295
#define SAFE_SNTRUP761_ROUNDED_M0       1531
#define SAFE_SNTRUP761_RQ_BYTES         1158U
#define SAFE_SNTRUP761_ROUNDED_BYTES    1007U
#define SAFE_SNTRUP761_SMALL_BYTES      191U
#define SAFE_SNTRUP761_TREE_LEVELS      11U
#define SAFE_SNTRUP761_NUM_TREE_MODULI  31U

/* Complete sorted list of all 31 moduli occurring across the 10-level 4591 & 1531 trees. */
extern const uint16_t safe_sntrup761_tree_moduli[SAFE_SNTRUP761_NUM_TREE_MODULI];

/*
 * Division-free constant-time replacement for OpenSSH uint32_divmod_uint14
 * (eliminating runtime v = 0x80000000 / m hardware DIV instructions).
 * Valid for every 32-bit unsigned dividend x and every 14-bit modulus m in [1, 16383].
 */
void safe_sntrup761_divmod_u14(
    uint32_t *q_out,
    uint16_t *r_out,
    uint32_t x,
    uint16_t m
);

uint16_t safe_sntrup761_mod_u14(uint32_t x, uint16_t m);

/*
 * Division-free VLA-free iterative Rq_decode (q = 4591, 1,158 wire bytes ->
 * 761 Fq coefficients) and Rounded_decode ((q + 2) / 3 = 1531, 1,007 wire
 * bytes -> 761 rounded Fq coefficients), bit-for-bit identical to OpenSSH
 * sntrup761 across all canonical and non-canonical/malformed wire inputs.
 */
void safe_sntrup761_rq_decode(
    int16_t r[SAFE_SNTRUP761_P],
    const uint8_t s[SAFE_SNTRUP761_RQ_BYTES]
);

void safe_sntrup761_rounded_decode(
    int16_t r[SAFE_SNTRUP761_P],
    const uint8_t s[SAFE_SNTRUP761_ROUNDED_BYTES]
);

/*
 * Division-free VLA-free iterative Rq_encode and Rounded_encode counterparts.
 */
void safe_sntrup761_rq_encode(
    uint8_t s[SAFE_SNTRUP761_RQ_BYTES],
    const int16_t r[SAFE_SNTRUP761_P]
);

void safe_sntrup761_rounded_encode(
    uint8_t s[SAFE_SNTRUP761_ROUNDED_BYTES],
    const int16_t r[SAFE_SNTRUP761_P]
);

/*
 * DSE-resistant scrubbing of unpacked sntrup761 secret key and decrypted
 * plaintext polynomials (f[761], ginv[761], r[761]) plus stack frame wipe.
 */
void safe_sntrup761_wipe_secret_workspace(
    int8_t *f,
    int8_t *ginv,
    int8_t *r,
    size_t stack_bytes
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_SNTRUP761_H */
