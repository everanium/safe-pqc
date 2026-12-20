/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream runtime-division FAEST
 * key expansion, OWF witness extension, and BAVC leaf index decomposition
 * against division-free constant-time replacements.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_faest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t bench_now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
#else
    return (uint64_t)clock() * (UINT64_C(1000000000) / (uint64_t)CLOCKS_PER_SEC);
#endif
}

/* Upstream reference functions using runtime '/' and '%' (faest-ref aes.c & bavc.c) */

static const uint8_t upstream_rcon[30] = {
    0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U, 0x1bU, 0x36U,
    0x6cU, 0xd8U, 0xabU, 0x4dU, 0x9aU, 0x2fU, 0x5eU, 0xbcU, 0x63U, 0xc6U,
    0x97U, 0x35U, 0x6aU, 0xd4U, 0xb3U, 0x7dU, 0xfaU, 0xefU, 0xc5U, 0x91U
};

static uint32_t upstream_load_le32(const uint8_t *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static void upstream_store_le32(uint8_t *dst, uint32_t w) {
    dst[0] = (uint8_t)w;
    dst[1] = (uint8_t)(w >> 8);
    dst[2] = (uint8_t)(w >> 16);
    dst[3] = (uint8_t)(w >> 24);
}

static uint32_t upstream_sub_word(uint32_t word) {
    uint32_t res = 0U;
    unsigned int r;
    for (r = 0U; r < 4U; r++) {
        res |= (uint32_t)safe_faest_sbox_ct((uint8_t)(word >> (8U * r))) << (8U * r);
    }
    return res;
}

static uint8_t upstream_bf8_mulx(uint8_t v) {
    uint8_t mask = (uint8_t)(0U - (v >> 7));
    return (uint8_t)(((uint32_t)v << 1) ^ ((uint32_t)mask & 0x1bU));
}

SAFE_PQC_NOINLINE static void upstream_expand_key(
    safe_faest_round_keys_t *round_keys,
    const uint8_t *key,
    unsigned int key_words,
    unsigned int block_words,
    unsigned int num_rounds
) {
    unsigned int k;
    if (key_words == 0U || block_words == 0U) {
        return;
    }
    for (k = 0U; k < key_words; k++) {
        round_keys->round_keys[k / block_words][k % block_words] = upstream_load_le32(&key[4U * k]);
    }
    for (k = key_words; k < block_words * (num_rounds + 1U); k++) {
        uint32_t tmp = round_keys->round_keys[(k - 1U) / block_words][(k - 1U) % block_words];
        unsigned int m;
        if (k % key_words == 0U) {
            tmp = upstream_sub_word((tmp >> 8) | (tmp << 24));
            tmp ^= (uint32_t)upstream_rcon[(k / key_words) - 1U];
        }
        if (key_words > 6U && (k % key_words) == 4U) {
            tmp = upstream_sub_word(tmp);
        }
        m = k - key_words;
        round_keys->round_keys[k / block_words][k % block_words] =
            round_keys->round_keys[m / block_words][m % block_words] ^ tmp;
    }
}

SAFE_PQC_NOINLINE static void upstream_extend_witness_7(
    uint8_t *w,
    const uint8_t *key,
    const uint8_t *in,
    const safe_faest_params_t *params
) {
    unsigned int lambda = params->lambda;
    unsigned int num_rounds = params->R;
    unsigned int blocksize = 32U * (unsigned int)params->Nst;
    unsigned int block_words = blocksize / 32U;
    int is_em = (params->Ske == 0U) ? 1 : 0;
    safe_faest_round_keys_t rk;

    memset(&rk, 0, sizeof(rk));
    if (is_em) {
        const uint8_t *tmp = key;
        key = in;
        in = tmp;
    }
    upstream_expand_key(&rk, key, lambda / 32U, block_words, num_rounds);

    if (!is_em) {
        unsigned int nk = lambda / 32U;
        unsigned int i;
        unsigned int j;
        unsigned int ik;
        for (i = 0U; i < nk; i++) {
            upstream_store_le32(w, rk.round_keys[i / 4U][i % 4U]);
            w += 4U;
        }
        for (j = 0U, ik = nk; j < (unsigned int)params->Ske / 4U; j++) {
            upstream_store_le32(w, rk.round_keys[ik / 4U][ik % 4U]);
            w += 4U;
            ik += (lambda == 192U) ? 6U : 4U;
        }
    } else {
        memcpy(w, in, lambda / 8U);
        w += lambda / 8U;
    }

    {
        unsigned int beta = (lambda + blocksize - 1U) / blocksize;
        unsigned int b;
        for (b = 0U; b < beta; b++) {
            uint8_t buf[32];
            uint32_t state[8] = {0};
            unsigned int i;
            unsigned int round;
            unsigned int load_words = (b == 1U) ? 4U : block_words;

            memcpy(buf, in, load_words * 4U);
            if (b == 1U) {
                buf[0] ^= 0x01U;
            }
            for (i = 0U; i < load_words; i++) {
                state[i] = upstream_load_le32(&buf[4U * i]);
            }
            for (i = 0U; i < block_words; i++) {
                state[i] ^= rk.round_keys[0][i];
            }
            for (round = 1U; round < num_rounds; round++) {
                unsigned int row;
                unsigned int col;
                for (i = 0U; i < block_words; i++) {
                    state[i] = upstream_sub_word(state[i]);
                }
                for (row = 1U; row < 4U; row++) {
                    unsigned int shift = (block_words == 8U && row > 1U) ? (row + 1U) : row;
                    uint32_t mask = UINT32_C(0xff) << (8U * row);
                    uint32_t saved[4];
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
                if ((round % 2U) == 0U) {
                    for (i = 0U; i < block_words; i++) {
                        upstream_store_le32(w, state[i]);
                        w += 4U;
                    }
                }
                for (col = 0U; col < block_words; col++) {
                    uint8_t a0 = (uint8_t)state[col];
                    uint8_t a1 = (uint8_t)(state[col] >> 8);
                    uint8_t a2 = (uint8_t)(state[col] >> 16);
                    uint8_t a3 = (uint8_t)(state[col] >> 24);
                    uint8_t s  = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
                    state[col] = (uint32_t)(uint8_t)(a0 ^ s ^ upstream_bf8_mulx((uint8_t)(a0 ^ a1))) |
                                 ((uint32_t)(uint8_t)(a1 ^ s ^ upstream_bf8_mulx((uint8_t)(a1 ^ a2))) << 8) |
                                 ((uint32_t)(uint8_t)(a2 ^ s ^ upstream_bf8_mulx((uint8_t)(a2 ^ a3))) << 16) |
                                 ((uint32_t)(uint8_t)(a3 ^ s ^ upstream_bf8_mulx((uint8_t)(a3 ^ a0))) << 24);
                }
                for (i = 0U; i < block_words; i++) {
                    state[i] ^= rk.round_keys[round][i];
                }
            }
        }
    }
}

SAFE_PQC_NOINLINE static void upstream_bavc_decompose(
    uint32_t leaf_pos,
    uint32_t tau,
    uint32_t tau1,
    uint32_t half,
    uint32_t split,
    uint32_t *i_out,
    uint32_t *j_out
) {
    uint32_t j = leaf_pos;
    uint32_t i;
    if (j < split) {
        i = j % tau;
        j /= tau;
    } else {
        j -= split;
        i = j % tau1;
        j = half + j / tau1;
    }
    *i_out = i;
    *j_out = j;
}

int main(void) {
    uint8_t key[32];
    uint8_t in[32];
    safe_faest_round_keys_t rk;
    volatile uint32_t sink = 0U;
    size_t i;

    for (i = 0U; i < 32U; i++) {
        key[i] = (uint8_t)(0x31U + i * 17U);
        in[i]  = (uint8_t)(0x9aU ^ (i * 29U));
    }

    printf("%-36s %12s %12s %10s %10s\n",
           "FAEST Building Block", "Upstream(ns)", "Safe-PQC(ns)", "Speedup", "DIVs");
    printf("------------------------------------------------------------------------------------\n");

    /* 1. expand_key (128 / 192 / 256) */
    {
        static const struct {
            const char *label;
            unsigned int kw;
            unsigned int bw;
            unsigned int nr;
        } cases[4] = {
            { "expand_key (AES-128, 4x4)",        4U, 4U, 10U },
            { "expand_key (AES-192, 6x4)",        6U, 4U, 12U },
            { "expand_key (AES-256, 8x4)",        8U, 4U, 14U },
            { "expand_key (Rijndael-256, 8x8)",   8U, 8U, 14U }
        };
        const size_t iters = 20000U;
        size_t c;

        for (c = 0U; c < 4U; c++) {
            uint64_t t0;
            uint64_t t1;
            double up_ns;
            double sf_ns;

            t0 = bench_now_ns();
            for (i = 0U; i < iters; i++) {
                key[0] ^= (uint8_t)i;
                upstream_expand_key(&rk, key, cases[c].kw, cases[c].bw, cases[c].nr);
                sink ^= rk.round_keys[cases[c].nr][0];
            }
            t1 = bench_now_ns();
            up_ns = (double)(t1 - t0) / (double)iters;

            t0 = bench_now_ns();
            for (i = 0U; i < iters; i++) {
                key[0] ^= (uint8_t)i;
                safe_faest_expand_key_ct(&rk, key, cases[c].kw, cases[c].bw, cases[c].nr);
                sink ^= rk.round_keys[cases[c].nr][0];
            }
            t1 = bench_now_ns();
            sf_ns = (double)(t1 - t0) / (double)iters;

            printf("%-36s %12.1f %12.1f %9.2fx %10s\n",
                   cases[c].label, up_ns, sf_ns, up_ns / sf_ns, "5 -> 0");
        }
    }

    /* 2. extend_witness (128 / 192 / 256 / EM-256) */
    {
        static const struct {
            const char *label;
            safe_faest_paramid_t id;
        } wcases[4] = {
            { "extend_witness (FAEST-128s)",      SAFE_FAEST_128S },
            { "extend_witness (FAEST-192s)",      SAFE_FAEST_192S },
            { "extend_witness (FAEST-256s)",      SAFE_FAEST_256S },
            { "extend_witness (FAEST-EM-256s)",   SAFE_FAEST_EM_256S }
        };
        const size_t iters = 5000U;
        size_t c;

        for (c = 0U; c < 4U; c++) {
            const safe_faest_params_t *p = safe_faest_get_params(wcases[c].id);
            uint8_t w[SAFE_FAEST_MAX_WITNESS_BYTES];
            uint64_t t0;
            uint64_t t1;
            double up_ns;
            double sf_ns;

            t0 = bench_now_ns();
            for (i = 0U; i < iters; i++) {
                key[0] ^= (uint8_t)i;
                upstream_extend_witness_7(w, key, in, p);
                sink ^= w[0];
            }
            t1 = bench_now_ns();
            up_ns = (double)(t1 - t0) / (double)iters;

            t0 = bench_now_ns();
            for (i = 0U; i < iters; i++) {
                key[0] ^= (uint8_t)i;
                safe_faest_extend_witness_ct(w, key, in, p);
                sink ^= w[0];
            }
            t1 = bench_now_ns();
            sf_ns = (double)(t1 - t0) / (double)iters;

            printf("%-36s %12.1f %12.1f %9.2fx %10s\n",
                   wcases[c].label, up_ns, sf_ns, up_ns / sf_ns, "6 -> 0");
        }
    }

    /* 3. BAVC leaf index decomposition (61,440 leaves per batch) */
    {
        const safe_faest_params_t *p = safe_faest_get_params(SAFE_FAEST_256S);
        safe_faest_bavc_recip_t ctx;
        uint32_t half = UINT32_C(1) << (p->k - 1U);
        uint32_t split = (uint32_t)p->tau * half;
        const size_t iters = 5000000U;
        uint64_t t0;
        uint64_t t1;
        double up_ns;
        double sf_ns;

        (void)safe_faest_bavc_init_param(&ctx, SAFE_FAEST_256S);

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            uint32_t oi = 0U;
            uint32_t oj = 0U;
            uint32_t lp = (uint32_t)((i * 2654435761U) & 0xFFFFU);
            if (lp >= p->L) {
                lp -= p->L;
            }
            upstream_bavc_decompose(lp, p->tau, p->tau1, half, split, &oi, &oj);
            sink ^= oi ^ oj;
        }
        t1 = bench_now_ns();
        up_ns = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            uint32_t oi = 0U;
            uint32_t oj = 0U;
            uint32_t lp = (uint32_t)((i * 2654435761U) & 0xFFFFU);
            if (lp >= p->L) {
                lp -= p->L;
            }
            safe_faest_bavc_decompose_ct(lp, &ctx, &oi, &oj);
            sink ^= oi ^ oj;
        }
        t1 = bench_now_ns();
        sf_ns = (double)(t1 - t0) / (double)iters;

        printf("%-36s %12.2f %12.2f %9.2fx %10s\n",
               "bavc_decompose (FAEST-256s, per op)", up_ns, sf_ns, up_ns / sf_ns, "2 -> 0");
    }

    if (sink == 0x12345678U) {
        printf("sink=%u\n", (unsigned int)sink);
    }
    return 0;
}
