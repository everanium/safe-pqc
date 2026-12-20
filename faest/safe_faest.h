/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Division-free constant-time AES/Rijndael key schedule, algebraic GF(2^8)
 * witness extension, prover/verifier ShiftRows index arithmetic, BAVC tree
 * leaf index decomposition, and DSE-resistant secret round-key zeroization
 * for FAEST.
 */

#ifndef SAFE_FAEST_H
#define SAFE_FAEST_H

#include "../include/safe_pqc.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SAFE_FAEST_AES_ROUNDS_128  10U
#define SAFE_FAEST_AES_ROUNDS_192  12U
#define SAFE_FAEST_AES_ROUNDS_256  14U
#define SAFE_FAEST_AES_MAX_ROUNDS  14U
#define SAFE_FAEST_MAX_BLOCK_WORDS 8U
#define SAFE_FAEST_NR              4U
#define SAFE_FAEST_MAX_WITNESS_BYTES 276U

typedef struct {
    uint32_t round_keys[SAFE_FAEST_AES_MAX_ROUNDS + 1U][SAFE_FAEST_MAX_BLOCK_WORDS];
} safe_faest_round_keys_t;

typedef enum {
    SAFE_FAEST_PARAM_INVALID = 0,
    SAFE_FAEST_128S          = 1,
    SAFE_FAEST_128F          = 2,
    SAFE_FAEST_192S          = 3,
    SAFE_FAEST_192F          = 4,
    SAFE_FAEST_256S          = 5,
    SAFE_FAEST_256F          = 6,
    SAFE_FAEST_EM_128S       = 7,
    SAFE_FAEST_EM_128F       = 8,
    SAFE_FAEST_EM_192S       = 9,
    SAFE_FAEST_EM_192F       = 10,
    SAFE_FAEST_EM_256S       = 11,
    SAFE_FAEST_EM_256F       = 12
} safe_faest_paramid_t;

typedef struct {
    uint16_t lambda;
    uint8_t  tau;
    uint8_t  w_grind;
    uint16_t T_open;
    uint16_t ell;
    uint16_t k;
    uint8_t  tau0;
    uint8_t  tau1;
    uint32_t L;
    uint16_t Nst;
    uint16_t Ske;
    uint16_t R;
    uint16_t Lke;
    uint16_t Lenc;
    uint8_t  owf_input_size;
    uint8_t  owf_output_size;
} safe_faest_params_t;

typedef struct {
    uint32_t           half;
    uint32_t           split;
    uint32_t           L;
    uint32_t           tau;
    uint32_t           tau1;
    safe_pqc_recip32_t recip_tau;
    safe_pqc_recip32_t recip_tau1;
} safe_faest_bavc_recip_t;

/* Returns the static descriptor for any of the 12 FAEST parameter sets, or NULL. */
const safe_faest_params_t *safe_faest_get_params(safe_faest_paramid_t id);

/* Algebraic GF(2^8) Fermat inversion (x^254) + AES affine S-box with zero LUTs. */
uint8_t safe_faest_sbox_ct(uint8_t in);

/*
 * Division-free constant-time quotient and remainder for d in {4, 6, 8},
 * using bit shifts/masks for {4, 8} and exact SplitRank reciprocal
 * ((uint64_t)k * 0xAAAAAAABULL) >> 34 for d == 6.
 */
void safe_faest_divmod_468_ct(
    uint32_t k,
    uint32_t d,
    uint32_t *q_out,
    uint32_t *r_out
);

/*
 * Division-free branchless cyclic wrap helpers for (c + r) % nst and
 * (c + nst - r) % nst where nst in {4, 6, 8}, 0 <= c < nst, and 0 <= r <= nst,
 * plus Rijndael-256-aware prover/verifier ShiftRows byte indices.
 */
uint32_t safe_faest_mod_nst_add_ct(uint32_t c, uint32_t r, uint32_t nst);
uint32_t safe_faest_mod_nst_sub_ct(uint32_t c, uint32_t r, uint32_t nst);
uint32_t safe_faest_shiftrows_idx_ct(uint32_t c, uint32_t r, uint32_t nst);
uint32_t safe_faest_inv_shiftrows_idx_ct(uint32_t c, uint32_t r, uint32_t nst);

/*
 * Zero-DIV constant-time AES/Rijndael key schedule for key_words in {4, 6, 8}
 * and block_words in {4, 6, 8}.
 */
void safe_faest_expand_key_ct(
    safe_faest_round_keys_t *round_keys,
    const uint8_t *key,
    unsigned int key_words,
    unsigned int block_words,
    unsigned int num_rounds
);

/*
 * Zero-DIV constant-time AES/Rijndael block encryption with DSE-resistant
 * intermediate state scrubbing.
 */
void safe_faest_encrypt_block_ct(
    const safe_faest_round_keys_t *keys,
    const uint8_t *plaintext,
    uint8_t *ciphertext,
    unsigned int block_words,
    unsigned int num_rounds
);

/*
 * Zero-DIV constant-time OWF witness extension across all 6 OWF configurations
 * (AES-128, AES-128-EM, AES-192, Rijndael-192-EM, AES-256, Rijndael-256-EM),
 * unconditionally scrubbing expanded round keys and AES state on exit.
 */
void safe_faest_extend_witness_ct(
    uint8_t *w,
    const uint8_t *key,
    const uint8_t *in,
    const safe_faest_params_t *params
);

/*
 * Precomputes SplitRank certified floor reciprocals for BAVC tree leaf index
 * decomposition across (tau, tau1, k, L) and decomposes leaf_pos = alpha - (L - 1)
 * into (i, j) with zero division instructions and zero data-dependent branches.
 */
void safe_faest_bavc_init(
    safe_faest_bavc_recip_t *ctx,
    uint32_t tau,
    uint32_t tau1,
    uint32_t k,
    uint32_t L
);

int safe_faest_bavc_init_param(
    safe_faest_bavc_recip_t *ctx,
    safe_faest_paramid_t id
);

void safe_faest_bavc_decompose_ct(
    uint32_t leaf_pos,
    const safe_faest_bavc_recip_t *ctx,
    uint32_t *i_out,
    uint32_t *j_out
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_FAEST_H */
