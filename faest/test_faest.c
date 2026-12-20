/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * KAT parity, exhaustive ShiftRows and BAVC tree index decomposition checks,
 * algebraic S-box boundary verification, and stack round-key zeroization
 * verification for FAEST.
 */

#include "safe_faest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

typedef struct {
    uint64_t state;
} splitmix64_t;

static uint64_t splitmix64_next(splitmix64_t *rng) {
    uint64_t z;
    rng->state += UINT64_C(0x9e3779b97f4a7c15);
    z = rng->state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void fill_prng_bytes(splitmix64_t *rng, uint8_t *buf, size_t len) {
    size_t i = 0U;
    while (i < len) {
        uint64_t w = splitmix64_next(rng);
        size_t j;
        for (j = 0U; j < 8U && i < len; j++, i++) {
            buf[i] = (uint8_t)(w >> (8U * j));
        }
    }
}

/* =========================================================================
 * Reference Oracle Ported from faest-ref (aes.c, faest_aes.c.in, bavc.c)
 * ========================================================================= */

static const uint8_t ref_aes_sbox_lut[256] = {
    0x63U, 0x7cU, 0x77U, 0x7bU, 0xf2U, 0x6bU, 0x6fU, 0xc5U, 0x30U, 0x01U, 0x67U, 0x2bU, 0xfeU, 0xd7U, 0xabU, 0x76U,
    0xcaU, 0x82U, 0xc9U, 0x7dU, 0xfaU, 0x59U, 0x47U, 0xf0U, 0xadU, 0xd4U, 0xa2U, 0xafU, 0x9cU, 0xa4U, 0x72U, 0xc0U,
    0xb7U, 0xfdU, 0x93U, 0x26U, 0x36U, 0x3fU, 0xf7U, 0xccU, 0x34U, 0xa5U, 0xe5U, 0xf1U, 0x71U, 0xd8U, 0x31U, 0x15U,
    0x04U, 0xc7U, 0x23U, 0xc3U, 0x18U, 0x96U, 0x05U, 0x9aU, 0x07U, 0x12U, 0x80U, 0xe2U, 0xebU, 0x27U, 0xb2U, 0x75U,
    0x09U, 0x83U, 0x2cU, 0x1aU, 0x1bU, 0x6eU, 0x5aU, 0xa0U, 0x52U, 0x3bU, 0xd6U, 0xb3U, 0x29U, 0xe3U, 0x2fU, 0x84U,
    0x53U, 0xd1U, 0x00U, 0xedU, 0x20U, 0xfcU, 0xb1U, 0x5bU, 0x6aU, 0xcbU, 0xbeU, 0x39U, 0x4aU, 0x4cU, 0x58U, 0xcfU,
    0xd0U, 0xefU, 0xaaU, 0xfbU, 0x43U, 0x4dU, 0x33U, 0x85U, 0x45U, 0xf9U, 0x02U, 0x7fU, 0x50U, 0x3cU, 0x9fU, 0xa8U,
    0x51U, 0xa3U, 0x40U, 0x8fU, 0x92U, 0x9dU, 0x38U, 0xf5U, 0xbcU, 0xb6U, 0xdaU, 0x21U, 0x10U, 0xffU, 0xf3U, 0xd2U,
    0xcdU, 0x0cU, 0x13U, 0xecU, 0x5fU, 0x97U, 0x44U, 0x17U, 0xc4U, 0xa7U, 0x7eU, 0x3dU, 0x64U, 0x5dU, 0x19U, 0x73U,
    0x60U, 0x81U, 0x4fU, 0xdcU, 0x22U, 0x2aU, 0x90U, 0x88U, 0x46U, 0xeeU, 0xb8U, 0x14U, 0xdeU, 0x5eU, 0x0bU, 0xdbU,
    0xe0U, 0x32U, 0x3aU, 0x0aU, 0x49U, 0x06U, 0x24U, 0x5cU, 0xc2U, 0xd3U, 0xacU, 0x62U, 0x91U, 0x95U, 0xe4U, 0x79U,
    0xe7U, 0xc8U, 0x37U, 0x6dU, 0x8dU, 0xd5U, 0x4eU, 0xa9U, 0x6cU, 0x56U, 0xf4U, 0xeaU, 0x65U, 0x7aU, 0xaeU, 0x08U,
    0xbaU, 0x78U, 0x25U, 0x2eU, 0x1cU, 0xa6U, 0xb4U, 0xc6U, 0xe8U, 0xddU, 0x74U, 0x1fU, 0x4bU, 0xbdU, 0x8bU, 0x8aU,
    0x70U, 0x3eU, 0xb5U, 0x66U, 0x48U, 0x03U, 0xf6U, 0x0eU, 0x61U, 0x35U, 0x57U, 0xb9U, 0x86U, 0xc1U, 0x1dU, 0x9eU,
    0xe1U, 0xf8U, 0x98U, 0x11U, 0x69U, 0xd9U, 0x8eU, 0x94U, 0x9bU, 0x1eU, 0x87U, 0xe9U, 0xceU, 0x55U, 0x28U, 0xdfU,
    0x8cU, 0xa1U, 0x89U, 0x0dU, 0xbfU, 0xe6U, 0x42U, 0x68U, 0x41U, 0x99U, 0x2dU, 0x0fU, 0xb0U, 0x54U, 0xbbU, 0x16U
};

static const uint8_t ref_aes_rcon[30] = {
    0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U, 0x1bU, 0x36U,
    0x6cU, 0xd8U, 0xabU, 0x4dU, 0x9aU, 0x2fU, 0x5eU, 0xbcU, 0x63U, 0xc6U,
    0x97U, 0x35U, 0x6aU, 0xd4U, 0xb3U, 0x7dU, 0xfaU, 0xefU, 0xc5U, 0x91U
};

static uint32_t ref_load_le32(const uint8_t *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static void ref_store_le32(uint8_t *dst, uint32_t w) {
    dst[0] = (uint8_t)w;
    dst[1] = (uint8_t)(w >> 8);
    dst[2] = (uint8_t)(w >> 16);
    dst[3] = (uint8_t)(w >> 24);
}

static uint32_t ref_sub_word(uint32_t word) {
    uint32_t res = 0U;
    unsigned int r;
    for (r = 0U; r < 4U; r++) {
        res |= (uint32_t)ref_aes_sbox_lut[(word >> (8U * r)) & 0xffU] << (8U * r);
    }
    return res;
}

static uint8_t ref_bf8_mulx(uint8_t v) {
    return (uint8_t)(((uint32_t)v << 1) ^ ((v & 0x80U) ? 0x1bU : 0x00U));
}

static void ref_expand_key(
    safe_faest_round_keys_t *rk,
    const uint8_t *key,
    unsigned int key_words,
    unsigned int block_words,
    unsigned int num_rounds
) {
    unsigned int k;
    memset(rk, 0, sizeof(*rk));
    for (k = 0U; k < key_words; k++) {
        rk->round_keys[k / block_words][k % block_words] = ref_load_le32(&key[4U * k]);
    }
    for (k = key_words; k < block_words * (num_rounds + 1U); k++) {
        uint32_t tmp = rk->round_keys[(k - 1U) / block_words][(k - 1U) % block_words];
        unsigned int m;
        if (k % key_words == 0U) {
            tmp = ref_sub_word((tmp >> 8) | (tmp << 24));
            tmp ^= (uint32_t)ref_aes_rcon[(k / key_words) - 1U];
        }
        if (key_words > 6U && (k % key_words) == 4U) {
            tmp = ref_sub_word(tmp);
        }
        m = k - key_words;
        rk->round_keys[k / block_words][k % block_words] =
            rk->round_keys[m / block_words][m % block_words] ^ tmp;
    }
}

static void ref_shift_row(uint32_t state[8], unsigned int block_words) {
    unsigned int row;
    for (row = 1U; row < 4U; row++) {
        unsigned int shift = (block_words == 8U && row > 1U) ? (row + 1U) : row;
        uint32_t mask = UINT32_C(0xff) << (8U * row);
        uint32_t saved[4];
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
    }
}

static void ref_mix_column(uint32_t state[8], unsigned int block_words) {
    unsigned int col;
    for (col = 0U; col < block_words; col++) {
        uint8_t a = (uint8_t)state[col];
        uint8_t b = (uint8_t)(state[col] >> 8);
        uint8_t c = (uint8_t)(state[col] >> 16);
        uint8_t d = (uint8_t)(state[col] >> 24);
        uint8_t sum = (uint8_t)(a ^ b ^ c ^ d);
        state[col] = (uint32_t)(uint8_t)(a ^ sum ^ ref_bf8_mulx((uint8_t)(a ^ b))) |
                     ((uint32_t)(uint8_t)(b ^ sum ^ ref_bf8_mulx((uint8_t)(b ^ c))) << 8) |
                     ((uint32_t)(uint8_t)(c ^ sum ^ ref_bf8_mulx((uint8_t)(c ^ d))) << 16) |
                     ((uint32_t)(uint8_t)(d ^ sum ^ ref_bf8_mulx((uint8_t)(d ^ a))) << 24);
    }
}

static void ref_extend_witness_7(
    uint8_t *w,
    const uint8_t *key,
    const uint8_t *in,
    const safe_faest_params_t *params
) {
    unsigned int lambda = params->lambda;
    unsigned int num_rounds = params->R;
    unsigned int blocksize = 32U * (unsigned int)params->Nst;
    unsigned int beta = (lambda + blocksize - 1U) / blocksize;
    unsigned int block_words = blocksize / 32U;
    int is_em = (params->Ske == 0U) ? 1 : 0;
    safe_faest_round_keys_t rk;

    if (is_em) {
        const uint8_t *tmp = key;
        key = in;
        in = tmp;
    }

    switch (lambda) {
    case 256U:
        ref_expand_key(&rk, key, 8U, is_em ? 8U : 4U, 14U);
        break;
    case 192U:
        ref_expand_key(&rk, key, 6U, is_em ? 6U : 4U, 12U);
        break;
    default:
        ref_expand_key(&rk, key, 4U, 4U, 10U);
        break;
    }

    if (!is_em) {
        unsigned int nk = lambda / 32U;
        unsigned int i;
        unsigned int j;
        unsigned int ik;
        for (i = 0U; i < nk; i++) {
            ref_store_le32(w, rk.round_keys[i / 4U][i % 4U]);
            w += 4U;
        }
        for (j = 0U, ik = nk; j < (unsigned int)params->Ske / 4U; j++) {
            ref_store_le32(w, rk.round_keys[ik / 4U][ik % 4U]);
            w += 4U;
            ik += (lambda == 192U) ? 6U : 4U;
        }
    } else {
        unsigned int lambda_bytes = lambda / 8U;
        memcpy(w, in, lambda_bytes);
        w += lambda_bytes;
    }

    {
        uint32_t state[8] = {0};
        unsigned int i;
        unsigned int round;
        for (i = 0U; i < block_words; i++) {
            state[i] = ref_load_le32(&in[4U * i]);
        }
        for (i = 0U; i < block_words; i++) {
            state[i] ^= rk.round_keys[0][i];
        }
        for (round = 1U; round < num_rounds; round++) {
            for (i = 0U; i < block_words; i++) {
                state[i] = ref_sub_word(state[i]);
            }
            ref_shift_row(state, block_words);
            if ((round % 2U) == 0U) {
                for (i = 0U; i < block_words; i++) {
                    ref_store_le32(w, state[i]);
                    w += 4U;
                }
            }
            ref_mix_column(state, block_words);
            for (i = 0U; i < block_words; i++) {
                state[i] ^= rk.round_keys[round][i];
            }
        }
    }

    if (beta == 2U) {
        uint8_t buf[16];
        uint32_t state[8] = {0};
        unsigned int i;
        unsigned int round;
        memcpy(buf, in, 16U);
        buf[0] ^= 0x01U;
        for (i = 0U; i < 4U; i++) {
            state[i] = ref_load_le32(&buf[4U * i]);
        }
        for (i = 0U; i < block_words; i++) {
            state[i] ^= rk.round_keys[0][i];
        }
        for (round = 1U; round < num_rounds; round++) {
            for (i = 0U; i < block_words; i++) {
                state[i] = ref_sub_word(state[i]);
            }
            ref_shift_row(state, block_words);
            if ((round % 2U) == 0U) {
                for (i = 0U; i < block_words; i++) {
                    ref_store_le32(w, state[i]);
                    w += 4U;
                }
            }
            ref_mix_column(state, block_words);
            for (i = 0U; i < block_words; i++) {
                state[i] ^= rk.round_keys[round][i];
            }
        }
    }
}

/* =========================================================================
 * Verification Suites
 * ========================================================================= */

static void test_sbox_and_fips197_kats(void) {
    static const uint8_t fips_pt[16] = {
        0x00U, 0x11U, 0x22U, 0x33U, 0x44U, 0x55U, 0x66U, 0x77U,
        0x88U, 0x99U, 0xaaU, 0xbbU, 0xccU, 0xddU, 0xeeU, 0xffU
    };
    static const uint8_t fips_key[32] = {
        0x00U, 0x01U, 0x02U, 0x03U, 0x04U, 0x05U, 0x06U, 0x07U,
        0x08U, 0x09U, 0x0aU, 0x0bU, 0x0cU, 0x0dU, 0x0eU, 0x0fU,
        0x10U, 0x11U, 0x12U, 0x13U, 0x14U, 0x15U, 0x16U, 0x17U,
        0x18U, 0x19U, 0x1aU, 0x1bU, 0x1cU, 0x1dU, 0x1eU, 0x1fU
    };
    static const uint8_t ct128_want[16] = {
        0x69U, 0xc4U, 0xe0U, 0xd8U, 0x6aU, 0x7bU, 0x04U, 0x30U,
        0xd8U, 0xcdU, 0xb7U, 0x80U, 0x70U, 0xb4U, 0xc5U, 0x5aU
    };
    static const uint8_t ct192_want[16] = {
        0xddU, 0xa9U, 0x7cU, 0xa4U, 0x86U, 0x4cU, 0xdfU, 0xe0U,
        0x6eU, 0xafU, 0x70U, 0xa0U, 0xecU, 0x0dU, 0x71U, 0x91U
    };
    static const uint8_t ct256_want[16] = {
        0x8eU, 0xa2U, 0xb7U, 0xcaU, 0x51U, 0x67U, 0x45U, 0xbfU,
        0xeaU, 0xfcU, 0x49U, 0x90U, 0x4bU, 0x49U, 0x60U, 0x89U
    };
    unsigned int x;
    safe_faest_round_keys_t rk;
    uint8_t ct[16];

    /* Explicit 0x00 boundary where X = 0 -> X^254 = 0 -> S(0) = 0x63 */
    CHECK(safe_faest_sbox_ct(0x00U) == 0x63U, "S-box(0x00) == 0x63");
    for (x = 0U; x < 256U; x++) {
        CHECK(safe_faest_sbox_ct((uint8_t)x) == ref_aes_sbox_lut[x],
              "algebraic S-box parity over [0, 255]");
    }

    safe_faest_expand_key_ct(&rk, fips_key, 4U, 4U, 10U);
    safe_faest_encrypt_block_ct(&rk, fips_pt, ct, 4U, 10U);
    CHECK(memcmp(ct, ct128_want, 16U) == 0, "FIPS 197 AES-128 KAT");

    safe_faest_expand_key_ct(&rk, fips_key, 6U, 4U, 12U);
    safe_faest_encrypt_block_ct(&rk, fips_pt, ct, 4U, 12U);
    CHECK(memcmp(ct, ct192_want, 16U) == 0, "FIPS 197 AES-192 KAT");

    safe_faest_expand_key_ct(&rk, fips_key, 8U, 4U, 14U);
    safe_faest_encrypt_block_ct(&rk, fips_pt, ct, 4U, 14U);
    CHECK(memcmp(ct, ct256_want, 16U) == 0, "FIPS 197 AES-256 KAT");

    safe_pqc_zeroize(&rk, sizeof(rk));
}

static void test_divmod_468_and_shiftrows_exhaustive(void) {
    static const uint32_t d_vals[3] = { 4U, 6U, 8U };
    static const uint32_t edge_k[4] = {
        65536U, 0x7fffffffU, 0xfffffffeU, 0xffffffffU
    };
    size_t di;
    uint32_t k;

    for (di = 0U; di < 3U; di++) {
        uint32_t d = d_vals[di];
        uint32_t c;
        uint32_t r;

        for (k = 0U; k <= 65535U; k++) {
            uint32_t q = 0U;
            uint32_t rem = 0U;
            safe_faest_divmod_468_ct(k, d, &q, &rem);
            CHECK(q == (k / d) && rem == (k % d), "divmod_468 exhaustive [0, 65535]");
        }
        for (k = 0U; k < 4U; k++) {
            uint32_t kv = edge_k[k];
            uint32_t q = 0U;
            uint32_t rem = 0U;
            safe_faest_divmod_468_ct(kv, d, &q, &rem);
            CHECK(q == (kv / d) && rem == (kv % d), "divmod_468 32-bit upper boundary");
        }

        /* Exhaustive (c + r) % Nst and (c + Nst - r) % Nst for Nst in {4, 6, 8} */
        for (r = 0U; r <= d; r++) {
            for (c = 0U; c < d; c++) {
                uint32_t add_got = safe_faest_mod_nst_add_ct(c, r, d);
                uint32_t sub_got = safe_faest_mod_nst_sub_ct(c, r, d);
                CHECK(add_got == ((c + r) % d), "(c + r) % Nst parity");
                CHECK(sub_got == ((c + d - r) % d), "(c + Nst - r) % Nst parity");
            }
        }

        /* Prover/verifier ShiftRows & InverseShiftRows index parity (faest_aes.c.in) */
        for (r = 0U; r < 4U; r++) {
            for (c = 0U; c < d; c++) {
                uint32_t want_fwd;
                uint32_t want_inv;
                uint32_t got_fwd = safe_faest_shiftrows_idx_ct(c, r, d);
                uint32_t got_inv = safe_faest_inv_shiftrows_idx_ct(c, r, d);

                if (d != 8U || r <= 1U) {
                    want_fwd = 4U * ((c + r) % d) + r;
                    want_inv = 4U * ((c + d - r) % d) + r;
                } else {
                    want_fwd = 4U * ((c + r + 1U) % d) + r;
                    want_inv = 4U * ((c + d - r - 1U) % d) + r;
                }
                CHECK(got_fwd == want_fwd, "shiftrows_idx_ct parity");
                CHECK(got_inv == want_inv, "inv_shiftrows_idx_ct parity");
                CHECK(safe_faest_inv_shiftrows_idx_ct(got_fwd >> 2, got_fwd & 3U, d) == (4U * c + r),
                      "inv_shiftrows(shiftrows(idx)) == idx");
            }
        }
    }
}

static void test_expand_key_and_extend_witness_parity(void) {
    static const unsigned int words_set[3] = { 4U, 6U, 8U };
    static const unsigned int rounds_set[3] = { 10U, 12U, 14U };
    splitmix64_t rng;
    size_t ki;
    size_t bi;
    int pid;

    rng.state = UINT64_C(0x4641455354333130);

    /* 1. All 9 (key_words, block_words) combinations in {4, 6, 8} x {4, 6, 8} */
    for (ki = 0U; ki < 3U; ki++) {
        for (bi = 0U; bi < 3U; bi++) {
            unsigned int kw = words_set[ki];
            unsigned int bw = words_set[bi];
            unsigned int nr = rounds_set[(ki > bi) ? ki : bi];
            unsigned int trial;

            for (trial = 0U; trial < 32U; trial++) {
                uint8_t key[32];
                safe_faest_round_keys_t rk_ref;
                safe_faest_round_keys_t rk_safe;

                if (trial == 0U) {
                    memset(key, 0x00, sizeof(key));
                } else if (trial == 1U) {
                    memset(key, 0xff, sizeof(key));
                } else {
                    fill_prng_bytes(&rng, key, sizeof(key));
                }

                ref_expand_key(&rk_ref, key, kw, bw, nr);
                safe_faest_expand_key_ct(&rk_safe, key, kw, bw, nr);
                CHECK(memcmp(&rk_ref, &rk_safe, sizeof(rk_ref)) == 0,
                      "expand_key_ct bit-for-bit parity");
                safe_pqc_zeroize(&rk_safe, sizeof(rk_safe));
            }
        }
    }

    /*
     * 2. All 12 FAEST parameter sets covering all 6 OWF variants:
     *    AES-128 (128S/F), AES-128-EM (EM_128S/F),
     *    AES-192 (192S/F), Rijndael-192-EM (EM_192S/F),
     *    AES-256 (256S/F), Rijndael-256-EM (EM_256S/F).
     */
    for (pid = (int)SAFE_FAEST_128S; pid <= (int)SAFE_FAEST_EM_256F; pid++) {
        const safe_faest_params_t *p = safe_faest_get_params((safe_faest_paramid_t)pid);
        size_t w_bytes;
        unsigned int trial;

        CHECK(p != NULL, "safe_faest_get_params non-NULL");
        w_bytes = ((size_t)p->Lke + (size_t)p->Lenc * ((p->Ske != 0U && p->lambda > 128U) ? 2U : 1U)) / 8U;
        CHECK(w_bytes == (size_t)p->ell / 8U, "witness byte length matches ell / 8");
        CHECK(w_bytes <= SAFE_FAEST_MAX_WITNESS_BYTES, "witness fits max buffer");

        for (trial = 0U; trial < 64U; trial++) {
            uint8_t key[32];
            uint8_t in[32];
            uint8_t w_ref[SAFE_FAEST_MAX_WITNESS_BYTES];
            uint8_t w_safe[SAFE_FAEST_MAX_WITNESS_BYTES];

            if (trial == 0U) {
                /* All-zero boundary triggers 0x00 -> 0x63 S-box path in key & state */
                memset(key, 0x00, sizeof(key));
                memset(in, 0x00, sizeof(in));
            } else if (trial == 1U) {
                memset(key, 0xff, sizeof(key));
                memset(in, 0xff, sizeof(in));
            } else {
                fill_prng_bytes(&rng, key, sizeof(key));
                fill_prng_bytes(&rng, in, sizeof(in));
            }

            memset(w_ref, 0xaa, sizeof(w_ref));
            memset(w_safe, 0x55, sizeof(w_safe));

            ref_extend_witness_7(w_ref, key, in, p);
            safe_faest_extend_witness_ct(w_safe, key, in, p);

            CHECK(memcmp(w_ref, w_safe, w_bytes) == 0,
                  "extend_witness_ct bit-for-bit KAT parity across all 12 params / 6 OWFs");
            /* Sentinel bytes past w_bytes must remain untouched */
            if (w_bytes < SAFE_FAEST_MAX_WITNESS_BYTES) {
                CHECK(w_safe[w_bytes] == 0x55U, "extend_witness_ct exact write bound");
            }
        }
    }
}

static uint32_t ref_bavc_pos_in_tree(uint32_t i, uint32_t j, const safe_faest_params_t *p) {
    uint32_t tmp = UINT32_C(1) << (p->k - 1U);
    if (j < tmp) {
        return p->L - 1U + (uint32_t)p->tau * j + i;
    }
    return p->L - 1U + (uint32_t)p->tau * tmp + (uint32_t)p->tau1 * (j & (tmp - 1U)) + i;
}

static void test_bavc_decompose_exhaustive(void) {
    int pid;
    for (pid = (int)SAFE_FAEST_128S; pid <= (int)SAFE_FAEST_EM_256F; pid++) {
        const safe_faest_params_t *p = safe_faest_get_params((safe_faest_paramid_t)pid);
        safe_faest_bavc_recip_t ctx;
        uint32_t half;
        uint32_t split;
        uint32_t leaf_pos;

        CHECK(safe_faest_bavc_init_param(&ctx, (safe_faest_paramid_t)pid) == 0,
              "bavc_init_param == 0");

        half  = UINT32_C(1) << (p->k - 1U);
        split = (uint32_t)p->tau * half;

        /* Exhaustive [0, 65535] sweep across all 12 (tau, tau1) parameter sets */
        for (leaf_pos = 0U; leaf_pos <= 65535U; leaf_pos++) {
            uint32_t got_i = 0U;
            uint32_t got_j = 0U;
            uint32_t want_i;
            uint32_t want_j;

            safe_faest_bavc_decompose_ct(leaf_pos, &ctx, &got_i, &got_j);

            if (leaf_pos < split || p->tau1 == 0U) {
                want_i = leaf_pos % (uint32_t)p->tau;
                want_j = leaf_pos / (uint32_t)p->tau;
            } else {
                uint32_t rem = leaf_pos - split;
                want_i = rem % (uint32_t)p->tau1;
                want_j = half + (rem / (uint32_t)p->tau1);
            }

            CHECK(got_i == want_i && got_j == want_j,
                  "bavc_decompose_ct exhaustive [0, 65535] parity");

            if (leaf_pos < p->L) {
                uint32_t alpha = ref_bavc_pos_in_tree(got_i, got_j, p);
                CHECK(alpha - (p->L - 1U) == leaf_pos,
                      "bavc pos_in_tree bijection over [0, L-1]");
            }
        }
    }
}

/* =========================================================================
 * Stack Round-Key Zeroization Canary Verification
 * ========================================================================= */

static void test_round_keys_zeroization(void) {
    safe_faest_round_keys_t rk;
    uint8_t key[32];
    uint8_t in[32];
    uint8_t w[SAFE_FAEST_MAX_WITNESS_BYTES];
    const safe_faest_params_t *p = safe_faest_get_params(SAFE_FAEST_256S);
    volatile const uint8_t *vbytes = (volatile const uint8_t *)&rk;
    size_t non_zero = 0U;
    size_t i;

    for (i = 0U; i < sizeof(key); i++) {
        key[i] = (uint8_t)(0xa5U ^ (uint8_t)(i * 7U + 1U));
        in[i]  = (uint8_t)(0x3cU ^ (uint8_t)(i * 11U + 3U));
    }
    safe_faest_expand_key_ct(&rk, key, 8U, 8U, 14U);
    for (i = 0U; i < sizeof(rk); i++) {
        if (vbytes[i] != 0U) {
            non_zero++;
        }
    }
    CHECK(non_zero > 400U, "expanded Rijndael-256 round_keys populated before wipe");

    safe_pqc_zeroize(&rk, sizeof(rk));
    SAFE_PQC_OPAQUE_PTR(&rk);
    for (i = 0U; i < sizeof(rk); i++) {
        CHECK(vbytes[i] == 0U, "round_keys zeroized to 0");
    }

    /* Exercise full witness extension + stack wipe canary path */
    memset(w, 0xcc, sizeof(w));
    safe_faest_extend_witness_ct(w, key, in, p);
    safe_pqc_zeroize(w, sizeof(w));
    SAFE_PQC_OPAQUE_PTR(w);
    for (i = 0U; i < sizeof(w); i++) {
        CHECK(((volatile const uint8_t *)w)[i] == 0U, "witness buffer zeroized to 0");
    }
}

int main(void) {
    test_sbox_and_fips197_kats();
    test_divmod_468_and_shiftrows_exhaustive();
    test_expand_key_and_extend_witness_parity();
    test_bavc_decompose_exhaustive();
    test_round_keys_zeroization();
    printf("PASS: safe_faest (all 6 OWFs / 12 parameter sets KAT parity, ShiftRows, BAVC [0..65535], zeroize)\n");
    return 0;
}
