/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Exhaustive boundary and bit-for-bit KAT parity suite for ML-DSA (FIPS 204:
 * ML-DSA-44, ML-DSA-65, ML-DSA-87) constant-time norm verification, branchless
 * hint generation, masked SampleInBall challenge sampling, monotone barrel
 * compaction RejBoundedPoly, and signing-frame secret zeroization.
 */

#include "safe_mldsa.h"

#include <limits.h>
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
 * Reference PQClean ML-DSA-44/65/87 Oracles (poly.c, rounding.c, fips202.c)
 * ========================================================================= */

static int ref_pqclean_poly_chknorm(const int32_t a[256], int32_t B) {
    unsigned int i;

    if (B > (SAFE_MLDSA_Q - 1) / 8) {
        return 1;
    }
    for (i = 0U; i < 256U; i++) {
        uint32_t ux = (uint32_t)a[i];
        uint32_t sgn = UINT32_C(0) - (ux >> 31);
        int32_t t = (int32_t)(ux - (sgn & (2U * ux)));
        if (t >= B) {
            return 1;
        }
    }
    return 0;
}

static unsigned int ref_pqclean_make_hint(int32_t a0, int32_t a1, int32_t gamma2) {
    int64_t g = (int64_t)gamma2;
    int64_t x0 = (int64_t)a0;
    if (x0 > g || x0 < -g || (x0 == -g && a1 != 0)) {
        return 1U;
    }
    return 0U;
}

static unsigned int ref_pqclean_rej_eta(
    int32_t *a,
    unsigned int len,
    const uint8_t *buf,
    unsigned int buflen,
    unsigned int eta
) {
    unsigned int ctr = 0U;
    unsigned int pos = 0U;

    while (ctr < len && pos < buflen) {
        uint32_t t0 = (uint32_t)buf[pos] & 0x0fU;
        uint32_t t1 = (uint32_t)buf[pos++] >> 4;

        if (eta == 2U) {
            if (t0 < 15U) {
                t0 = t0 - ((205U * t0) >> 10) * 5U;
                a[ctr++] = 2 - (int32_t)t0;
            }
            if (t1 < 15U && ctr < len) {
                t1 = t1 - ((205U * t1) >> 10) * 5U;
                a[ctr++] = 2 - (int32_t)t1;
            }
        } else {
            if (t0 < 9U) {
                a[ctr++] = 4 - (int32_t)t0;
            }
            if (t1 < 9U && ctr < len) {
                a[ctr++] = 4 - (int32_t)t1;
            }
        }
    }
    return ctr;
}

/* Compact reference TweetFIPS202 Keccak-f[1600] for independent cross-checking */
static uint64_t ref_rol64(uint64_t a, unsigned int offset) {
    return (offset == 0U) ? a : ((a << offset) ^ (a >> (64U - offset)));
}

static void ref_keccak_f1600(uint64_t st[25]) {
    static const uint64_t rc[24] = {
        UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082),
        UINT64_C(0x800000000000808a), UINT64_C(0x8000000080008000),
        UINT64_C(0x000000000000808b), UINT64_C(0x0000000080000001),
        UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009),
        UINT64_C(0x000000000000008a), UINT64_C(0x0000000000000088),
        UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000a),
        UINT64_C(0x000000008000808b), UINT64_C(0x800000000000008b),
        UINT64_C(0x8000000000008089), UINT64_C(0x8000000000008003),
        UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
        UINT64_C(0x000000000000800a), UINT64_C(0x800000008000000a),
        UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008080),
        UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008)
    };
    static const unsigned int rho[24] = {
        1U, 3U, 6U, 10U, 15U, 21U, 28U, 36U, 45U, 55U, 2U, 14U,
        27U, 41U, 56U, 8U, 25U, 43U, 62U, 18U, 39U, 61U, 20U, 44U
    };
    static const unsigned int piln[24] = {
        10U, 7U, 11U, 17U, 18U, 3U, 5U, 16U, 8U, 21U, 24U, 4U,
        15U, 23U, 19U, 13U, 12U, 2U, 20U, 14U, 22U, 9U, 6U, 1U
    };
    unsigned int r, x, y;

    for (r = 0U; r < 24U; r++) {
        uint64_t bc[5];
        uint64_t t;
        for (x = 0U; x < 5U; x++) {
            bc[x] = st[x] ^ st[x + 5U] ^ st[x + 10U] ^ st[x + 15U] ^ st[x + 20U];
        }
        for (x = 0U; x < 5U; x++) {
            t = bc[(x + 4U) % 5U] ^ ref_rol64(bc[(x + 1U) % 5U], 1U);
            for (y = 0U; y < 25U; y += 5U) {
                st[y + x] ^= t;
            }
        }
        t = st[1];
        for (x = 0U; x < 24U; x++) {
            unsigned int j = piln[x];
            bc[0] = st[j];
            st[j] = ref_rol64(t, rho[x]);
            t = bc[0];
        }
        for (y = 0U; y < 25U; y += 5U) {
            for (x = 0U; x < 5U; x++) {
                bc[x] = st[y + x];
            }
            for (x = 0U; x < 5U; x++) {
                st[y + x] ^= (~bc[(x + 1U) % 5U]) & bc[(x + 2U) % 5U];
            }
        }
        st[0] ^= rc[r];
    }
}

static void ref_shake256_init_absorb(uint64_t st[25], const uint8_t *in, size_t inlen) {
    uint8_t blk[136];
    size_t i;
    memset(st, 0, 25U * sizeof(uint64_t));
    while (inlen >= 136U) {
        for (i = 0U; i < 17U; i++) {
            uint64_t w = 0U;
            size_t b;
            for (b = 0U; b < 8U; b++) {
                w |= (uint64_t)in[8U * i + b] << (8U * b);
            }
            st[i] ^= w;
        }
        ref_keccak_f1600(st);
        in += 136U;
        inlen -= 136U;
    }
    memset(blk, 0, sizeof(blk));
    if (inlen > 0U) {
        memcpy(blk, in, inlen);
    }
    blk[inlen] ^= 0x1fU;
    blk[135] ^= 0x80U;
    for (i = 0U; i < 17U; i++) {
        uint64_t w = 0U;
        size_t b;
        for (b = 0U; b < 8U; b++) {
            w |= (uint64_t)blk[8U * i + b] << (8U * b);
        }
        st[i] ^= w;
    }
}

static void ref_shake256_squeeze_block(uint8_t out[136], uint64_t st[25]) {
    size_t i, b;
    ref_keccak_f1600(st);
    for (i = 0U; i < 17U; i++) {
        for (b = 0U; b < 8U; b++) {
            out[8U * i + b] = (uint8_t)(st[i] >> (8U * b));
        }
    }
}

static void ref_pqclean_poly_challenge(
    int32_t c[256],
    const uint8_t *seed,
    size_t seedlen,
    unsigned int tau
) {
    uint64_t st[25];
    uint8_t buf[136];
    uint64_t signs = 0U;
    unsigned int i, b, pos;

    ref_shake256_init_absorb(st, seed, seedlen);
    ref_shake256_squeeze_block(buf, st);

    for (i = 0U; i < 8U; i++) {
        signs |= (uint64_t)buf[i] << (8U * i);
    }
    pos = 8U;
    for (i = 0U; i < 256U; i++) {
        c[i] = 0;
    }
    for (i = 256U - tau; i < 256U; i++) {
        do {
            if (pos >= 136U) {
                ref_shake256_squeeze_block(buf, st);
                pos = 0U;
            }
            b = buf[pos++];
        } while (b > i);
        c[i] = c[b];
        c[b] = 1 - 2 * (int32_t)(signs & 1U);
        signs >>= 1;
    }
}

static unsigned int ref_pqclean_poly_uniform_eta(
    int32_t a[256],
    const uint8_t seed[64],
    uint16_t nonce,
    unsigned int eta,
    unsigned int *first_call_ctr_out
) {
    uint64_t st[25];
    uint8_t in[66];
    unsigned int nblocks = (eta == 2U) ? 1U : 2U;
    uint8_t buf[2U * 136U] = {0};
    unsigned int b;
    unsigned int ctr;
    unsigned int blocks_used = nblocks;

    memcpy(in, seed, 64U);
    in[64] = (uint8_t)nonce;
    in[65] = (uint8_t)(nonce >> 8);

    ref_shake256_init_absorb(st, in, 66U);
    for (b = 0U; b < nblocks; b++) {
        ref_shake256_squeeze_block(&buf[b * 136U], st);
    }
    ctr = ref_pqclean_rej_eta(a, 256U, buf, nblocks * 136U, eta);
    if (first_call_ctr_out != NULL) {
        *first_call_ctr_out = ctr;
    }
    while (ctr < 256U) {
        ref_shake256_squeeze_block(buf, st);
        blocks_used++;
        ctr += ref_pqclean_rej_eta(a + ctr, 256U - ctr, buf, 136U, eta);
    }
    return blocks_used;
}

/* =========================================================================
 * Verification Suites
 * ========================================================================= */

static void test_poly_chknorm_boundaries(void) {
    static const int32_t bounds[5] = {
        1,
        SAFE_MLDSA_GAMMA2_44,
        SAFE_MLDSA_GAMMA2_65_87,
        (1 << 19) - 196,
        SAFE_MLDSA_MAX_NORM_BOUND
    };
    static const size_t probe_indices[3] = { 0U, 127U, 255U };
    int32_t a[256];
    int32_t vec[4U * 256U];
    size_t bi;
    size_t pi;
    size_t i;

    /* Invalid bounds B > (Q - 1) / 8 and B <= 0 */
    memset(a, 0, sizeof(a));
    CHECK(safe_mldsa_poly_chknorm_ct(a, SAFE_MLDSA_MAX_NORM_BOUND + 1) == 1 &&
          ref_pqclean_poly_chknorm(a, SAFE_MLDSA_MAX_NORM_BOUND + 1) == 1,
          "chknorm B == (Q-1)/8 + 1 -> 1");
    CHECK(safe_mldsa_poly_chknorm_ct(a, INT32_MAX) == 1 &&
          ref_pqclean_poly_chknorm(a, INT32_MAX) == 1,
          "chknorm B == INT32_MAX -> 1");
    CHECK(safe_mldsa_poly_chknorm_ct(a, 0) == 1 &&
          ref_pqclean_poly_chknorm(a, 0) == 1,
          "chknorm B == 0 -> 1");
    CHECK(safe_mldsa_poly_chknorm_ct(a, -1) == 1 &&
          ref_pqclean_poly_chknorm(a, -1) == 1,
          "chknorm B == -1 -> 1");
    CHECK(safe_mldsa_poly_chknorm_ct(a, INT32_MIN) == 1,
          "chknorm B == INT32_MIN -> 1");

    for (bi = 0U; bi < 5U; bi++) {
        int32_t B = bounds[bi];

        /* All zero -> 0 */
        memset(a, 0, sizeof(a));
        CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 0 &&
              ref_pqclean_poly_chknorm(a, B) == 0,
              "chknorm all-zero -> 0");

        /* Alternating +(B - 1) and -(B - 1) -> 0 */
        for (i = 0U; i < 256U; i++) {
            a[i] = ((i & 1U) == 0U) ? (B - 1) : -(B - 1);
        }
        CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 0 &&
              ref_pqclean_poly_chknorm(a, B) == 0,
              "chknorm all +-(B-1) -> 0");

        /* Single violation at index 0, 127, 255 with +B, -B, +Q, -Q, INT32_MIN+1, INT32_MIN */
        for (pi = 0U; pi < 3U; pi++) {
            size_t idx = probe_indices[pi];

            a[idx] = B;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1 &&
                  ref_pqclean_poly_chknorm(a, B) == 1,
                  "chknorm +B violation");

            a[idx] = -B;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1 &&
                  ref_pqclean_poly_chknorm(a, B) == 1,
                  "chknorm -B violation");

            a[idx] = -SAFE_MLDSA_Q;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1 &&
                  ref_pqclean_poly_chknorm(a, B) == 1,
                  "chknorm -Q violation");

            /* Extreme 32-bit signed negative boundaries (UB-free in safe_mldsa) */
            a[idx] = INT32_MIN + 1;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1,
                  "chknorm INT32_MIN + 1 violation");

            a[idx] = INT32_MIN;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1,
                  "chknorm INT32_MIN violation");

            a[idx] = INT32_MAX;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 1,
                  "chknorm INT32_MAX violation");

            a[idx] = B - 1;
            CHECK(safe_mldsa_poly_chknorm_ct(a, B) == 0 &&
                  ref_pqclean_poly_chknorm(a, B) == 0,
                  "chknorm restored to B - 1 -> 0");
        }
    }

    /* Vector full-scan check */
    memset(vec, 0, sizeof(vec));
    CHECK(safe_mldsa_polyvec_chknorm_ct(vec, 4U, SAFE_MLDSA_GAMMA2_65_87) == 0,
          "polyvec_chknorm clean -> 0");
    vec[3U * 256U + 255U] = -SAFE_MLDSA_GAMMA2_65_87;
    CHECK(safe_mldsa_polyvec_chknorm_ct(vec, 4U, SAFE_MLDSA_GAMMA2_65_87) == 1,
          "polyvec_chknorm violation at last element -> 1");
}

static void test_make_hint_exhaustive_and_random(void) {
    static const int32_t gammas[2] = {
        SAFE_MLDSA_GAMMA2_44,
        SAFE_MLDSA_GAMMA2_65_87
    };
    splitmix64_t rng;
    size_t gi;

    rng.state = UINT64_C(0x4d4c44534148494e);

    for (gi = 0U; gi < 2U; gi++) {
        int32_t g2 = gammas[gi];
        int32_t d0;
        int32_t a1;
        size_t trial;

        /* 1. Exhaustive sweep across +-GAMMA2 +- 32 and a1 in [-48, 48] */
        for (d0 = -32; d0 <= 32; d0++) {
            int32_t cands[3];
            size_t ci;
            cands[0] = g2 + d0;
            cands[1] = -g2 + d0;
            cands[2] = d0;
            for (ci = 0U; ci < 3U; ci++) {
                int32_t a0 = cands[ci];
                for (a1 = -48; a1 <= 48; a1++) {
                    unsigned int got = safe_mldsa_make_hint_ct(a0, a1, g2);
                    unsigned int want = ref_pqclean_make_hint(a0, a1, g2);
                    CHECK(got == want, "make_hint_ct boundary parity");
                }
            }
        }

        /* Extreme int32 boundaries */
        CHECK(safe_mldsa_make_hint_ct(INT32_MIN, 0, g2) ==
              ref_pqclean_make_hint(INT32_MIN, 0, g2), "make_hint INT32_MIN");
        CHECK(safe_mldsa_make_hint_ct(INT32_MAX, 0, g2) ==
              ref_pqclean_make_hint(INT32_MAX, 0, g2), "make_hint INT32_MAX");
        CHECK(safe_mldsa_make_hint_ct(-g2, INT32_MIN, g2) ==
              ref_pqclean_make_hint(-g2, INT32_MIN, g2), "make_hint (-g2, INT32_MIN)");

        /* 2. 100,000 random (a0, a1) pairs + polynomial batch check */
        for (trial = 0U; trial < 100000U; trial++) {
            uint64_t r = splitmix64_next(&rng);
            int32_t ra0 = (int32_t)(r & UINT64_C(0xffffffff));
            int32_t ra1 = (int32_t)(r >> 32);
            if ((trial & 3U) == 0U) {
                ra0 = (ra0 % (2 * g2 + 5)) - (g2 + 2);
                ra1 = (ra1 & 63) - 16;
            }
            CHECK(safe_mldsa_make_hint_ct(ra0, ra1, g2) ==
                  ref_pqclean_make_hint(ra0, ra1, g2),
                  "make_hint_ct 100k random parity");
        }

        {
            int32_t p0[256];
            int32_t p1[256];
            int32_t h_got[256];
            unsigned int w_want = 0U;
            unsigned int w_got;
            size_t i;

            for (i = 0U; i < 256U; i++) {
                uint64_t r = splitmix64_next(&rng);
                p0[i] = ((int32_t)(r & 0x1fffffU)) - g2;
                p1[i] = (int32_t)((r >> 24) & 31U);
                if (i == 10U) {
                    p0[i] = -g2;
                    p1[i] = 0;
                } else if (i == 11U) {
                    p0[i] = -g2;
                    p1[i] = 7;
                } else if (i == 12U) {
                    p0[i] = g2;
                    p1[i] = 7;
                } else if (i == 13U) {
                    p0[i] = g2 + 1;
                    p1[i] = 0;
                }
                w_want += ref_pqclean_make_hint(p0[i], p1[i], g2);
            }
            w_got = safe_mldsa_poly_make_hint_ct(h_got, p0, p1, g2);
            CHECK(w_got == w_want, "poly_make_hint_ct Hamming weight parity");
            for (i = 0U; i < 256U; i++) {
                CHECK((unsigned int)h_got[i] == ref_pqclean_make_hint(p0[i], p1[i], g2),
                      "poly_make_hint_ct element parity");
            }
        }
    }
}

static void test_sample_in_ball_parity(void) {
    static const struct {
        unsigned int tau;
        size_t seedlen;
    } params[3] = {
        { SAFE_MLDSA_TAU_44, SAFE_MLDSA_CTILDE_44 },
        { SAFE_MLDSA_TAU_65, SAFE_MLDSA_CTILDE_65 },
        { SAFE_MLDSA_TAU_87, SAFE_MLDSA_CTILDE_87 }
    };
    splitmix64_t rng;
    size_t pi;

    rng.state = UINT64_C(0x53414d5042414c4c);

    for (pi = 0U; pi < 3U; pi++) {
        unsigned int tau = params[pi].tau;
        size_t slen = params[pi].seedlen;
        unsigned int trial;

        for (trial = 0U; trial < 256U; trial++) {
            uint8_t seed[64];
            int32_t c_ref[256];
            int32_t c_safe[256];
            unsigned int weight = 0U;
            unsigned int i;

            if (trial == 0U) {
                memset(seed, 0x00, sizeof(seed));
            } else if (trial == 1U) {
                memset(seed, 0xff, sizeof(seed));
            } else {
                fill_prng_bytes(&rng, seed, slen);
            }

            ref_pqclean_poly_challenge(c_ref, seed, slen, tau);
            safe_mldsa_sample_in_ball_ct(c_safe, seed, slen, tau);

            CHECK(memcmp(c_ref, c_safe, sizeof(c_ref)) == 0,
                  "sample_in_ball_ct bit-for-bit KAT parity");

            for (i = 0U; i < 256U; i++) {
                CHECK(c_safe[i] == -1 || c_safe[i] == 0 || c_safe[i] == 1,
                      "sample_in_ball_ct coeff in {-1, 0, 1}");
                if (c_safe[i] != 0) {
                    weight++;
                }
            }
            CHECK(weight == tau, "sample_in_ball_ct exact Hamming weight == TAU");
        }
    }
}

static void test_rej_eta_and_multiblock_parity(void) {
    static const unsigned int etas[2] = { SAFE_MLDSA_ETA_2, SAFE_MLDSA_ETA_4 };
    splitmix64_t rng;
    size_t ei;

    rng.state = UINT64_C(0x52454a4554414354);

    for (ei = 0U; ei < 2U; ei++) {
        unsigned int eta = etas[ei];
        uint8_t reject_byte = 0xffU;
        static const unsigned int valid_in_blk1_cases[6] = { 0U, 1U, 17U, 128U, 254U, 255U };
        size_t ci;
        unsigned int trial;
        unsigned int saw_multiblock = 0U;
        unsigned int saw_singlecall = 0U;

        /*
         * 1. Crafted multi-block boundary streams where < 256 nibbles succeed in
         *    block 1 (136 B) and across 7 blocks (> 816 B, testing linear tail!).
         */
        for (ci = 0U; ci < 6U; ci++) {
            uint8_t stream[960];
            int32_t a_ref[256];
            int32_t a_safe[256];
            unsigned int target_blk1 = valid_in_blk1_cases[ci];
            unsigned int placed = 0U;
            unsigned int pos;
            unsigned int ctr_ref;
            unsigned int ctr_safe;

            memset(stream, reject_byte, sizeof(stream));

            /* Populate exact target_blk1 valid nibbles inside block 1 [0..135] */
            for (pos = 0U; pos < 136U && placed < target_blk1; pos++) {
                uint8_t lo = (uint8_t)((pos * 3U + 1U) % ((eta == 2U) ? 15U : 9U));
                uint8_t hi = 0x0fU;
                placed++;
                if (placed < target_blk1) {
                    hi = (uint8_t)((pos * 5U + 2U) % ((eta == 2U) ? 15U : 9U));
                    placed++;
                }
                stream[pos] = (uint8_t)(lo | (uint8_t)(hi << 4));
            }

            /* Populate remaining valid nibbles across blocks 2..7 (including > 816 B!) */
            for (pos = (ci == 0U ? 810U : 136U); pos < sizeof(stream); pos++) {
                uint8_t lo = (uint8_t)((pos * 7U + 3U) % ((eta == 2U) ? 15U : 9U));
                uint8_t hi = (uint8_t)((pos * 11U + 4U) % ((eta == 2U) ? 15U : 9U));
                stream[pos] = (uint8_t)(lo | (uint8_t)(hi << 4));
            }

            memset(a_ref, 0x77, sizeof(a_ref));
            memset(a_safe, 0x77, sizeof(a_safe));

            /* Block-by-block PQClean reference vs single-call safe_mldsa_rej_eta_ct */
            ctr_ref = ref_pqclean_rej_eta(a_ref, 256U, stream, 136U, eta);
            CHECK(ctr_ref == target_blk1, "block 1 yielded exact < 256 valid nibbles");
            for (pos = 136U; ctr_ref < 256U && pos < sizeof(stream); pos += 136U) {
                unsigned int chunk = (sizeof(stream) - pos >= 136U) ? 136U : (unsigned int)(sizeof(stream) - pos);
                ctr_ref += ref_pqclean_rej_eta(a_ref + ctr_ref, 256U - ctr_ref, &stream[pos], chunk, eta);
            }

            ctr_safe = safe_mldsa_rej_eta_ct(a_safe, 256U, stream, (unsigned int)sizeof(stream), eta);
            CHECK(ctr_ref == 256U && ctr_safe == 256U, "multi-block stream filled 256 coeffs");
            CHECK(memcmp(a_ref, a_safe, sizeof(a_ref)) == 0,
                  "rej_eta_ct multi-block (< 256 in block 1) bit-for-bit parity");
        }

        /* 2. Partial / underfull buffer check (ctr < 256, untouched tail preservation) */
        {
            uint8_t short_buf[40];
            int32_t a_ref[256];
            int32_t a_safe[256];
            unsigned int cr, cs;

            fill_prng_bytes(&rng, short_buf, sizeof(short_buf));
            for (ci = 0U; ci < 256U; ci++) {
                a_ref[ci] = 12345;
                a_safe[ci] = 12345;
            }
            cr = ref_pqclean_rej_eta(a_ref, 256U, short_buf, (unsigned int)sizeof(short_buf), eta);
            cs = safe_mldsa_rej_eta_ct(a_safe, 256U, short_buf, (unsigned int)sizeof(short_buf), eta);
            CHECK(cr == cs && cr < 256U, "underfull rej_eta count parity");
            CHECK(memcmp(a_ref, a_safe, sizeof(a_ref)) == 0,
                  "underfull rej_eta untouched tail parity");
        }

        /* 3. 512 deterministic SHAKE256(seed || nonce) KATs vs PQClean poly_uniform_eta */
        for (trial = 0U; trial < 512U; trial++) {
            uint8_t seed[64];
            uint16_t nonce = (uint16_t)trial;
            int32_t a_ref[256];
            int32_t a_safe[256];
            unsigned int first_ctr = 0U;
            unsigned int i;

            if (trial == 0U && eta == SAFE_MLDSA_ETA_4) {
                /* Golden 3-block SHAKE256 vector yielding 253 < 256 nibbles in blocks 1..2 */
                for (i = 0U; i < 64U; i++) {
                    seed[i] = (uint8_t)(((i * 13U) ^ 0x5aU) & 0xffU);
                }
                seed[0] = 0x01U;
                nonce = 9568U;
            } else {
                fill_prng_bytes(&rng, seed, sizeof(seed));
            }
            (void)ref_pqclean_poly_uniform_eta(a_ref, seed, nonce, eta, &first_ctr);
            if (first_ctr < 256U) {
                saw_multiblock++;
            } else {
                saw_singlecall++;
            }

            safe_mldsa_poly_uniform_eta_ct(a_safe, seed, nonce, eta);
            CHECK(memcmp(a_ref, a_safe, sizeof(a_ref)) == 0,
                  "poly_uniform_eta_ct SHAKE256 KAT parity");

            for (i = 0U; i < 256U; i++) {
                CHECK(a_safe[i] >= -(int32_t)eta && a_safe[i] <= (int32_t)eta,
                      "poly_uniform_eta_ct coeff range [-ETA, ETA]");
            }
        }
        CHECK(saw_multiblock > 0U && saw_singlecall > 0U,
              "SHAKE256 corpus exercised both single-window and multi-block rejection paths");
    }
}

static void test_signing_frame_zeroization(void) {
    /* 12 KiB secret signing workspace representing (s1, s2, t0) */
    int32_t secret_polys[12U * 256U];
    volatile const uint8_t *vp = (volatile const uint8_t *)secret_polys;
    size_t non_zero = 0U;
    size_t i;

    for (i = 0U; i < 12U * 256U; i++) {
        secret_polys[i] = (int32_t)(0x5a5a0000U ^ (uint32_t)(i + 1U));
    }
    for (i = 0U; i < sizeof(secret_polys); i++) {
        if (vp[i] != 0U) {
            non_zero++;
        }
    }
    CHECK(non_zero > 8000U, "12 KiB secret polynomial workspace populated before wipe");

    safe_mldsa_wipe_signing_frame(secret_polys, sizeof(secret_polys), 12288U);
    SAFE_PQC_OPAQUE_PTR(secret_polys);

    for (i = 0U; i < sizeof(secret_polys); i++) {
        CHECK(vp[i] == 0U, "12 KiB secret polynomial workspace zeroized to 0");
    }
}

int main(void) {
    test_poly_chknorm_boundaries();
    test_make_hint_exhaustive_and_random();
    test_sample_in_ball_parity();
    test_rej_eta_and_multiblock_parity();
    test_signing_frame_zeroization();
    printf("PASS: safe_mldsa (chknorm_ct, make_hint_ct 100k+bounds, SampleInBall, rej_eta_ct multi-block, zeroize)\n");
    return 0;
}
