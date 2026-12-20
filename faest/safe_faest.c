/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Division-free constant-time AES/Rijndael key schedule, algebraic GF(2^8)
 * witness extension, prover/verifier ShiftRows index arithmetic, BAVC tree
 * leaf index decomposition, and DSE-resistant secret round-key zeroization
 * for FAEST.
 */

#include "safe_faest.h"
#include <string.h>

static const uint8_t faest_rcon[32] = {
    0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U, 0x1bU, 0x36U,
    0x6cU, 0xd8U, 0xabU, 0x4dU, 0x9aU, 0x2fU, 0x5eU, 0xbcU, 0x63U, 0xc6U,
    0x97U, 0x35U, 0x6aU, 0xd4U, 0xb3U, 0x7dU, 0xfaU, 0xefU, 0xc5U, 0x91U,
    0x00U, 0x00U
};

static const safe_faest_params_t faest_param_table[12] = {
    /* SAFE_FAEST_128S */
    { 128U, 11U,  7U, 102U,  960U, 12U, 11U,  0U, 22528U, 4U, 40U, 10U, 448U,  512U, 16U, 16U },
    /* SAFE_FAEST_128F */
    { 128U, 17U,  8U, 108U,  960U,  8U, 16U,  1U,  2304U, 4U, 40U, 10U, 448U,  512U, 16U, 16U },
    /* SAFE_FAEST_192S */
    { 192U, 16U, 12U, 162U, 1728U, 12U, 12U,  4U, 40960U, 4U, 32U, 12U, 448U,  640U, 16U, 32U },
    /* SAFE_FAEST_192F */
    { 192U, 24U,  8U, 163U, 1728U,  8U,  8U, 16U,  5120U, 4U, 32U, 12U, 448U,  640U, 16U, 32U },
    /* SAFE_FAEST_256S */
    { 256U, 22U,  6U, 225U, 2208U, 12U, 14U,  8U, 61440U, 4U, 52U, 14U, 672U,  768U, 16U, 32U },
    /* SAFE_FAEST_256F */
    { 256U, 33U,  8U, 229U, 2208U,  8U, 16U, 17U,  6400U, 4U, 52U, 14U, 672U,  768U, 16U, 32U },
    /* SAFE_FAEST_EM_128S */
    { 128U, 11U,  7U, 103U,  640U, 12U, 11U,  0U, 22528U, 4U,  0U, 10U, 128U,  512U, 16U, 16U },
    /* SAFE_FAEST_EM_128F */
    { 128U, 17U,  8U, 105U,  640U,  8U, 16U,  1U,  2304U, 4U,  0U, 10U, 128U,  512U, 16U, 16U },
    /* SAFE_FAEST_EM_192S */
    { 192U, 16U,  8U, 162U, 1152U, 12U,  8U,  8U, 49152U, 6U,  0U, 12U, 192U,  960U, 24U, 24U },
    /* SAFE_FAEST_EM_192F */
    { 192U, 25U,  8U, 171U, 1152U,  8U, 16U,  9U,  4352U, 6U,  0U, 12U, 192U,  960U, 24U, 24U },
    /* SAFE_FAEST_EM_256S */
    { 256U, 22U,  6U, 218U, 1792U, 12U, 14U,  8U, 61440U, 8U,  0U, 14U, 256U, 1536U, 32U, 32U },
    /* SAFE_FAEST_EM_256F */
    { 256U, 33U,  8U, 229U, 1792U,  8U, 16U, 17U,  6400U, 8U,  0U, 14U, 256U, 1536U, 32U, 32U }
};

const safe_faest_params_t *safe_faest_get_params(safe_faest_paramid_t id) {
    if ((int)id < (int)SAFE_FAEST_128S || (int)id > (int)SAFE_FAEST_EM_256F) {
        return NULL;
    }
    return &faest_param_table[(int)id - 1];
}

SAFE_PQC_INLINE uint32_t faest_load_le32(const uint8_t src[4]) {
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

SAFE_PQC_INLINE void faest_store_le32(uint8_t dst[4], uint32_t w) {
    dst[0] = (uint8_t)w;
    dst[1] = (uint8_t)(w >> 8);
    dst[2] = (uint8_t)(w >> 16);
    dst[3] = (uint8_t)(w >> 24);
}

SAFE_PQC_INLINE uint8_t faest_rotl8(uint8_t x, unsigned int s) {
    return (uint8_t)((uint8_t)(x << s) | (uint8_t)(x >> (8U - s)));
}

SAFE_PQC_INLINE uint32_t faest_rotr32_8(uint32_t x) {
    return (x >> 8) | (x << 24);
}

/* Constant-time GF(2^8) multiplication modulo X^8 + X^4 + X^3 + X + 1 (0x1b). */
SAFE_PQC_INLINE uint8_t faest_bf8_mul_ct(uint8_t lhs, uint8_t rhs) {
    uint32_t a = (uint32_t)lhs;
    uint32_t b = (uint32_t)rhs;
    uint32_t m0 = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (b & UINT32_C(1)));
    uint32_t acc = a & m0;
    unsigned int idx;

    for (idx = 1U; idx < 8U; idx++) {
        uint32_t hi = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((a >> 7) & UINT32_C(1)));
        uint32_t mb = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((b >> idx) & UINT32_C(1)));
        a = ((a << 1) & UINT32_C(0xff)) ^ (hi & UINT32_C(0x1b));
        acc ^= a & mb;
    }
    return (uint8_t)acc;
}

SAFE_PQC_INLINE uint8_t faest_bf8_mulx_ct(uint8_t value) {
    uint32_t v = (uint32_t)value;
    uint32_t hi = SAFE_PQC_BARRIER_U32(UINT32_C(0) - ((v >> 7) & UINT32_C(1)));
    return (uint8_t)(((v << 1) & UINT32_C(0xff)) ^ (hi & UINT32_C(0x1b)));
}

SAFE_PQC_INLINE uint8_t faest_bf8_square_ct(uint8_t lhs) {
    uint32_t sq = (uint32_t)lhs;
    uint32_t high;
    uint32_t carry;

    sq = (sq | (sq << 4)) & UINT32_C(0x0f0f);
    sq = (sq | (sq << 2)) & UINT32_C(0x3333);
    sq = (sq | (sq << 1)) & UINT32_C(0x5555);

    high = sq >> 8;
    sq = (sq & UINT32_C(0xff)) ^ high ^ (high << 1) ^ (high << 3) ^ (high << 4);
    carry = sq >> 8;
    return (uint8_t)((sq ^ carry ^ (carry << 1) ^ (carry << 3) ^ (carry << 4)) & UINT32_C(0xff));
}

SAFE_PQC_INLINE uint8_t faest_bf8_inv_ct(uint8_t in) {
    uint8_t t2   = faest_bf8_square_ct(in);
    uint8_t t3   = faest_bf8_mul_ct(in, t2);
    uint8_t t6   = faest_bf8_square_ct(t3);
    uint8_t t12  = faest_bf8_square_ct(t6);
    uint8_t t15  = faest_bf8_mul_ct(t12, t3);
    uint8_t t30  = faest_bf8_square_ct(t15);
    uint8_t t60  = faest_bf8_square_ct(t30);
    uint8_t t120 = faest_bf8_square_ct(t60);
    uint8_t t240 = faest_bf8_square_ct(t120);
    uint8_t t252 = faest_bf8_mul_ct(t240, t12);
    return faest_bf8_mul_ct(t252, t2);
}

uint8_t safe_faest_sbox_ct(uint8_t in) {
    uint8_t t = faest_bf8_inv_ct(in);
    return (uint8_t)(t ^ faest_rotl8(t, 1U) ^ faest_rotl8(t, 2U) ^
                     faest_rotl8(t, 3U) ^ faest_rotl8(t, 4U) ^ UINT8_C(0x63));
}

SAFE_PQC_INLINE uint32_t faest_sub_word_ct(uint32_t word) {
    uint32_t result = 0U;
    unsigned int r;
    for (r = 0U; r < SAFE_FAEST_NR; r++) {
        uint8_t b = (uint8_t)(word >> (8U * r));
        result |= (uint32_t)safe_faest_sbox_ct(b) << (8U * r);
    }
    return result;
}

void safe_faest_divmod_468_ct(
    uint32_t k,
    uint32_t d,
    uint32_t *q_out,
    uint32_t *r_out
) {
    uint32_t q4 = k >> 2;
    uint32_t r4 = k & UINT32_C(3);
    uint32_t q6 = (uint32_t)(((uint64_t)k * UINT64_C(0xAAAAAAAB)) >> 34);
    uint32_t r6 = k - q6 * UINT32_C(6);
    uint32_t q8 = k >> 3;
    uint32_t r8 = k & UINT32_C(7);

    uint32_t is6 = safe_pqc_ct_eq_u32(d, UINT32_C(6));
    uint32_t is8 = safe_pqc_ct_eq_u32(d, UINT32_C(8));

    uint32_t q = safe_pqc_ct_select_u32(is8, q8, safe_pqc_ct_select_u32(is6, q6, q4));
    uint32_t r = safe_pqc_ct_select_u32(is8, r8, safe_pqc_ct_select_u32(is6, r6, r4));

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = r;
    }
}

uint32_t safe_faest_mod_nst_add_ct(uint32_t c, uint32_t r, uint32_t nst) {
    uint32_t sum = c + r;
    uint32_t wrap = safe_pqc_ct_le_u32(nst, sum);
    sum -= nst & wrap;
    wrap = safe_pqc_ct_le_u32(nst, sum);
    return sum - (nst & wrap);
}

uint32_t safe_faest_mod_nst_sub_ct(uint32_t c, uint32_t r, uint32_t nst) {
    uint32_t sum = c + nst - r;
    uint32_t wrap = safe_pqc_ct_le_u32(nst, sum);
    return sum - (nst & wrap);
}

uint32_t safe_faest_shiftrows_idx_ct(uint32_t c, uint32_t r, uint32_t nst) {
    uint32_t extra = safe_pqc_ct_eq_u32(nst, UINT32_C(8)) & safe_pqc_ct_lt_u32(UINT32_C(1), r);
    uint32_t shift = r + (extra & UINT32_C(1));
    uint32_t col = safe_faest_mod_nst_add_ct(c, shift, nst);
    return (col << 2) + r;
}

uint32_t safe_faest_inv_shiftrows_idx_ct(uint32_t c, uint32_t r, uint32_t nst) {
    uint32_t extra = safe_pqc_ct_eq_u32(nst, UINT32_C(8)) & safe_pqc_ct_lt_u32(UINT32_C(1), r);
    uint32_t shift = r + (extra & UINT32_C(1));
    uint32_t col = safe_faest_mod_nst_sub_ct(c, shift, nst);
    return (col << 2) + r;
}

void safe_faest_expand_key_ct(
    safe_faest_round_keys_t *round_keys,
    const uint8_t *key,
    unsigned int key_words,
    unsigned int block_words,
    unsigned int num_rounds
) {
    uint32_t total_words;
    uint32_t k;
    uint32_t blk_row = 0U;
    uint32_t blk_col = 0U;
    uint32_t key_q = 0U;
    uint32_t key_rem = 0U;
    uint32_t prev_row = 0U;
    uint32_t prev_col = 0U;
    uint32_t m_row = 0U;
    uint32_t m_col = 0U;

    if (round_keys == NULL || key == NULL) {
        return;
    }
    if ((key_words != 4U && key_words != 6U && key_words != 8U) ||
        (block_words != 4U && block_words != 6U && block_words != 8U) ||
        num_rounds > SAFE_FAEST_AES_MAX_ROUNDS) {
        return;
    }

    memset(round_keys, 0, sizeof(*round_keys));
    total_words = (uint32_t)block_words * ((uint32_t)num_rounds + UINT32_C(1));

    for (k = 0U; k < (uint32_t)key_words; k++) {
        round_keys->round_keys[blk_row][blk_col] = faest_load_le32(&key[4U * k]);
        prev_row = blk_row;
        prev_col = blk_col;
        blk_col = safe_pqc_step_linear32(blk_col, (uint32_t)block_words);
        blk_row += safe_pqc_ct_is_zero_u32(blk_col) & UINT32_C(1);

        key_rem = safe_pqc_step_linear32(key_rem, (uint32_t)key_words);
        key_q += safe_pqc_ct_is_zero_u32(key_rem) & UINT32_C(1);
    }

    for (k = (uint32_t)key_words; k < total_words; k++) {
        uint32_t tmp = round_keys->round_keys[prev_row][prev_col];

        /* key_rem, key_q, and key_words are public cipher schedule indices */
        if (key_rem == 0U) {
            tmp = faest_sub_word_ct(faest_rotr32_8(tmp));
            tmp ^= (uint32_t)faest_rcon[(key_q - UINT32_C(1)) & UINT32_C(31)];
        } else if (key_words > 6U && key_rem == 4U) {
            tmp = faest_sub_word_ct(tmp);
        }

        round_keys->round_keys[blk_row][blk_col] =
            round_keys->round_keys[m_row][m_col] ^ tmp;

        prev_row = blk_row;
        prev_col = blk_col;
        blk_col = safe_pqc_step_linear32(blk_col, (uint32_t)block_words);
        blk_row += safe_pqc_ct_is_zero_u32(blk_col) & UINT32_C(1);

        m_col = safe_pqc_step_linear32(m_col, (uint32_t)block_words);
        m_row += safe_pqc_ct_is_zero_u32(m_col) & UINT32_C(1);

        key_rem = safe_pqc_step_linear32(key_rem, (uint32_t)key_words);
        key_q += safe_pqc_ct_is_zero_u32(key_rem) & UINT32_C(1);
    }
}

static void faest_add_round_key(
    unsigned int round,
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    const safe_faest_round_keys_t *round_key,
    unsigned int block_words
) {
    unsigned int c;
    for (c = 0U; c < block_words; c++) {
        state[c] ^= round_key->round_keys[round][c];
    }
}

static void faest_sub_bytes(
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    unsigned int block_words
) {
    unsigned int c;
    for (c = 0U; c < block_words; c++) {
        state[c] = faest_sub_word_ct(state[c]);
    }
}

static void faest_shift_row(
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    unsigned int block_words
) {
    unsigned int row;
    for (row = 1U; row < SAFE_FAEST_NR; row++) {
        uint32_t extra = safe_pqc_ct_eq_u32((uint32_t)block_words, UINT32_C(8)) &
                         safe_pqc_ct_lt_u32(UINT32_C(1), (uint32_t)row);
        unsigned int shift = row + (unsigned int)(extra & UINT32_C(1));
        uint32_t mask = UINT32_C(0xff) << (8U * row);
        uint32_t saved[4] = { 0U, 0U, 0U, 0U };
        unsigned int col;

        for (col = 0U; col < shift; col++) {
            saved[col] = state[col] & mask;
        }
        for (col = 0U; col < block_words - shift; col++) {
            state[col] = (state[col] & ~mask) | (state[col + shift] & mask);
        }
        for (col = 0U; col < shift; col++) {
            state[block_words - shift + col] =
                (state[block_words - shift + col] & ~mask) | saved[col];
        }
        safe_pqc_zeroize(saved, sizeof(saved));
    }
}

static void faest_mix_column(
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    unsigned int block_words
) {
    unsigned int col;
    for (col = 0U; col < block_words; col++) {
        uint8_t a   = (uint8_t)state[col];
        uint8_t b   = (uint8_t)(state[col] >> 8);
        uint8_t c   = (uint8_t)(state[col] >> 16);
        uint8_t d   = (uint8_t)(state[col] >> 24);
        uint8_t sum = (uint8_t)(a ^ b ^ c ^ d);

        state[col] = (uint32_t)(uint8_t)(a ^ sum ^ faest_bf8_mulx_ct((uint8_t)(a ^ b))) |
                     ((uint32_t)(uint8_t)(b ^ sum ^ faest_bf8_mulx_ct((uint8_t)(b ^ c))) << 8) |
                     ((uint32_t)(uint8_t)(c ^ sum ^ faest_bf8_mulx_ct((uint8_t)(c ^ d))) << 16) |
                     ((uint32_t)(uint8_t)(d ^ sum ^ faest_bf8_mulx_ct((uint8_t)(d ^ a))) << 24);
    }
}

static void faest_load_state(
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    const uint8_t *src,
    unsigned int block_words
) {
    unsigned int i;
    for (i = 0U; i < block_words; i++) {
        state[i] = faest_load_le32(&src[4U * i]);
    }
    for (; i < SAFE_FAEST_MAX_BLOCK_WORDS; i++) {
        state[i] = 0U;
    }
}

static uint8_t *faest_store_state(
    uint8_t *dst,
    const uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS],
    unsigned int block_words
) {
    unsigned int i;
    for (i = 0U; i < block_words; i++) {
        faest_store_le32(dst, state[i]);
        dst += 4U;
    }
    return dst;
}

void safe_faest_encrypt_block_ct(
    const safe_faest_round_keys_t *keys,
    const uint8_t *plaintext,
    uint8_t *ciphertext,
    unsigned int block_words,
    unsigned int num_rounds
) {
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS];
    unsigned int round;

    if (keys == NULL || plaintext == NULL || ciphertext == NULL) {
        return;
    }
    if ((block_words != 4U && block_words != 6U && block_words != 8U) ||
        num_rounds == 0U || num_rounds > SAFE_FAEST_AES_MAX_ROUNDS) {
        return;
    }

    faest_load_state(state, plaintext, block_words);
    faest_add_round_key(0U, state, keys, block_words);

    for (round = 1U; round < num_rounds; round++) {
        faest_sub_bytes(state, block_words);
        faest_shift_row(state, block_words);
        faest_mix_column(state, block_words);
        faest_add_round_key(round, state, keys, block_words);
    }

    faest_sub_bytes(state, block_words);
    faest_shift_row(state, block_words);
    faest_add_round_key(num_rounds, state, keys, block_words);

    (void)faest_store_state(ciphertext, state, block_words);
    safe_pqc_zeroize(state, sizeof(state));
}

void safe_faest_extend_witness_ct(
    uint8_t *w,
    const uint8_t *key,
    const uint8_t *in,
    const safe_faest_params_t *params
) {
    safe_faest_round_keys_t round_keys;
    uint32_t state[SAFE_FAEST_MAX_BLOCK_WORDS];
    uint8_t buf[16];
    unsigned int lambda;
    unsigned int num_rounds;
    unsigned int block_words;
    unsigned int blocksize;
    unsigned int beta;
    unsigned int key_words;
    int is_em;

    if (w == NULL || key == NULL || in == NULL || params == NULL) {
        return;
    }

    memset(&round_keys, 0, sizeof(round_keys));
    memset(state, 0, sizeof(state));
    memset(buf, 0, sizeof(buf));

    lambda      = (unsigned int)params->lambda;
    num_rounds  = (unsigned int)params->R;
    block_words = (unsigned int)params->Nst;
    if ((lambda != 128U && lambda != 192U && lambda != 256U) ||
        (block_words != 4U && block_words != 6U && block_words != 8U) ||
        num_rounds == 0U || num_rounds > SAFE_FAEST_AES_MAX_ROUNDS) {
        return;
    }
    blocksize   = block_words << 5;
    /* Division-free replacement for beta = (lambda + blocksize - 1) / blocksize */
    beta        = 1U + (unsigned int)(safe_pqc_ct_lt_u32((uint32_t)blocksize, (uint32_t)lambda) & UINT32_C(1));
    key_words   = lambda >> 5;
    is_em       = (params->Ske == 0U) ? 1 : 0;

    if (is_em) {
        const uint8_t *tmp = key;
        key = in;
        in  = tmp;
    }

    safe_faest_expand_key_ct(&round_keys, key, key_words, block_words, num_rounds);

    if (!is_em) {
        unsigned int nk = lambda >> 5;
        unsigned int s_ke_words = (unsigned int)params->Ske >> 2;
        unsigned int step = (lambda == 192U) ? 6U : 4U;
        unsigned int i;
        unsigned int j;
        unsigned int ik;

        for (i = 0U; i < nk; i++) {
            faest_store_le32(w, round_keys.round_keys[i >> 2][i & 3U]);
            w += 4U;
        }
        for (j = 0U, ik = nk; j < s_ke_words; j++, ik += step) {
            faest_store_le32(w, round_keys.round_keys[ik >> 2][ik & 3U]);
            w += 4U;
        }
    } else {
        unsigned int lambda_bytes = lambda >> 3;
        memcpy(w, in, lambda_bytes);
        w += lambda_bytes;
    }

    {
        unsigned int round;
        faest_load_state(state, in, block_words);
        faest_add_round_key(0U, state, &round_keys, block_words);

        for (round = 1U; round < num_rounds; round++) {
            faest_sub_bytes(state, block_words);
            faest_shift_row(state, block_words);
            if ((round & 1U) == 0U) {
                w = faest_store_state(w, state, block_words);
            }
            faest_mix_column(state, block_words);
            faest_add_round_key(round, state, &round_keys, block_words);
        }
    }

    if (beta == 2U) {
        unsigned int round;
        memcpy(buf, in, sizeof(buf));
        buf[0] ^= UINT8_C(0x01);

        faest_load_state(state, buf, 4U);
        faest_add_round_key(0U, state, &round_keys, block_words);

        for (round = 1U; round < num_rounds; round++) {
            faest_sub_bytes(state, block_words);
            faest_shift_row(state, block_words);
            if ((round & 1U) == 0U) {
                w = faest_store_state(w, state, block_words);
            }
            faest_mix_column(state, block_words);
            faest_add_round_key(round, state, &round_keys, block_words);
        }
    }

    safe_pqc_zeroize(buf, sizeof(buf));
    safe_pqc_zeroize(state, sizeof(state));
    safe_pqc_zeroize(&round_keys, sizeof(round_keys));
}

SAFE_PQC_INLINE void faest_fast_recip32_apply(
    uint32_t n,
    const safe_pqc_recip32_t *rc,
    uint32_t *q_out,
    uint32_t *r_out
) {
    uint32_t safe_d = safe_pqc_ct_select_u32(rc->is_one_mask, UINT32_C(2), rc->d);
    uint32_t hi = (uint32_t)(((uint64_t)n * (uint64_t)rc->recip) >> 32);
    /* rc->shift is a public parameter-set shift in [0, 31] */
    uint32_t q = hi >> (rc->shift & 31U);
    uint32_t r = n - q * safe_d;
    uint32_t corr_mask = safe_pqc_ct_le_u32(safe_d, r);
    q += corr_mask & UINT32_C(1);
    r -= safe_d & corr_mask;
    *q_out = safe_pqc_ct_select_u32(rc->is_one_mask, n, q);
    *r_out = safe_pqc_ct_select_u32(rc->is_one_mask, UINT32_C(0), r);
}

void safe_faest_bavc_init(
    safe_faest_bavc_recip_t *ctx,
    uint32_t tau,
    uint32_t tau1,
    uint32_t k,
    uint32_t L
) {
    uint32_t half;
    if (ctx == NULL) {
        return;
    }
    if (tau == 0U || k == 0U || k > 31U) {
        memset(ctx, 0, sizeof(*ctx));
        return;
    }
    half = UINT32_C(1) << (k - UINT32_C(1));
    ctx->half  = half;
    ctx->split = tau * half;
    ctx->L     = L;
    ctx->tau   = tau;
    ctx->tau1  = tau1;
    safe_pqc_recip32_init(&ctx->recip_tau, tau);
    safe_pqc_recip32_init(&ctx->recip_tau1, tau1);
}

int safe_faest_bavc_init_param(
    safe_faest_bavc_recip_t *ctx,
    safe_faest_paramid_t id
) {
    const safe_faest_params_t *p = safe_faest_get_params(id);
    if (ctx == NULL || p == NULL) {
        return -1;
    }
    safe_faest_bavc_init(ctx, (uint32_t)p->tau, (uint32_t)p->tau1, (uint32_t)p->k, p->L);
    return 0;
}

void safe_faest_bavc_decompose_ct(
    uint32_t leaf_pos,
    const safe_faest_bavc_recip_t *ctx,
    uint32_t *i_out,
    uint32_t *j_out
) {
    uint32_t q0 = 0U;
    uint32_t r0 = 0U;
    uint32_t q1 = 0U;
    uint32_t r1 = 0U;
    uint32_t rem;
    uint32_t use_lower;

    if (ctx == NULL || ctx->tau == 0U) {
        return;
    }

    faest_fast_recip32_apply(leaf_pos, &ctx->recip_tau, &q0, &r0);
    rem = leaf_pos - ctx->split;
    faest_fast_recip32_apply(rem, &ctx->recip_tau1, &q1, &r1);

    use_lower = safe_pqc_ct_lt_u32(leaf_pos, ctx->split) |
                safe_pqc_ct_is_zero_u32(ctx->tau1);

    if (i_out != NULL) {
        *i_out = safe_pqc_ct_select_u32(use_lower, r0, r1);
    }
    if (j_out != NULL) {
        *j_out = safe_pqc_ct_select_u32(use_lower, q0, ctx->half + q1);
    }
}
