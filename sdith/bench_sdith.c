/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks for SDitH surgical replacements:
 *   1. Upstream 32-step branching / restoring div_rem_u32 vs O(1) SplitRank
 *      safe_sdith_div_rem_u32_ct (RSD npw = 185 and MUX arity = 3).
 *   2. Upstream secret-indexed T-table AES-128 & S-box LUT Rijndael-256 CTR
 *      vs constant-time bitsliced & hardware-accelerated safe_sdith_*_ctr_ct.
 *   3. RSD KeyGen witness sampling and syndrome generation (kat vs ct128)
 *      across Categories 1, 3, and 5.
 */

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "safe_sdith.h"

static uint64_t bench_now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
#endif
    return (uint64_t)clock() * (UINT64_C(1000000000) / (uint64_t)CLOCKS_PER_SEC);
}

/* =========================================================================
 * Upstream Reference Baselines (Isolated strictly inside bench_sdith.c)
 * ========================================================================= */

/* Upstream sdith/src/ct_utils.c:27-40 (32-step with secret-dependent branch) */
SAFE_PQC_NOINLINE static void upstream_div_rem_u32_branching(
    uint32_t *q,
    uint32_t *r,
    uint32_t secret_n,
    uint32_t public_d
) {
    uint64_t rem = 0U;
    uint32_t quo = 0U;
    int i;
    for (i = 31; i >= 0; --i) {
        rem = (rem << 1) | ((secret_n >> (unsigned)i) & 1U);
        if (rem >= public_d) {
            rem -= public_d;
            quo |= UINT32_C(1) << (unsigned)i;
        }
    }
    *q = quo;
    *r = (uint32_t)rem;
}

/* Upstream sdith/src/ct_utils_avx2.c:48-68 (32-step serial borrow restoring) */
SAFE_PQC_NOINLINE static void upstream_div_rem_u32_32step_ct(
    uint32_t *q,
    uint32_t *r,
    uint32_t secret_n,
    uint32_t public_d
) {
    uint64_t rem = 0U;
    uint32_t quo = 0U;
    int i;
    for (i = 31; i >= 0; --i) {
        uint64_t ge_mask;
        rem = (rem << 1) | ((secret_n >> (unsigned)i) & 1U);
        ge_mask = safe_pqc_ct_le_u64((uint64_t)public_d, rem);
        rem -= (uint64_t)public_d & ge_mask;
        quo |= (uint32_t)(ge_mask & UINT64_C(1)) << (unsigned)i;
    }
    *q = quo;
    *r = (uint32_t)rem;
}

/* Upstream S-box / mul2 / mul3 LUT baseline matching sdith/lib/aes/rijndael256.c */
static const uint8_t bench_lut_sbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

static uint32_t bench_te0[256];
static uint8_t bench_mul2[256];
static uint8_t bench_mul3[256];

static void init_bench_luts(void) {
    unsigned x;
    for (x = 0U; x < 256U; x++) {
        uint8_t s = bench_lut_sbox[x];
        uint8_t s2 = (uint8_t)(((uint32_t)s << 1) ^ ((s & 0x80U) ? 0x1BU : 0x00U));
        uint8_t s3 = (uint8_t)(s2 ^ s);
        uint8_t x2 = (uint8_t)((x << 1) ^ ((x & 0x80U) ? 0x1BU : 0x00U));
        bench_mul2[x] = x2;
        bench_mul3[x] = (uint8_t)(x2 ^ x);
        /* Little-endian T-table entry: [s2, s, s, s3] */
        bench_te0[x] = ((uint32_t)s2) | ((uint32_t)s << 8) | ((uint32_t)s << 16) | ((uint32_t)s3 << 24);
    }
}

static uint32_t rotl32(uint32_t v, unsigned s) {
    return (v << s) | (v >> (32U - s));
}

/* Upstream T-table AES-128 4-block CTR (cache-timing vulnerable baseline) */
SAFE_PQC_NOINLINE static void upstream_aes128_ttable_ctr4(
    uint8_t out[64],
    const uint8_t key[16],
    const uint8_t ctr[16]
) {
    static const uint8_t rcon[10] = { 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1B,0x36 };
    uint32_t rk[44];
    unsigned i;
    unsigned blk;

    for (i = 0U; i < 4U; i++) {
        memcpy(&rk[i], key + 4U * i, 4U);
    }
    for (i = 4U; i < 44U; i++) {
        uint32_t t = rk[i - 1U];
        if ((i & 3U) == 0U) {
            t = (((uint32_t)bench_lut_sbox[(t >> 8) & 0xFFU]) |
                 ((uint32_t)bench_lut_sbox[(t >> 16) & 0xFFU] << 8) |
                 ((uint32_t)bench_lut_sbox[(t >> 24) & 0xFFU] << 16) |
                 ((uint32_t)bench_lut_sbox[t & 0xFFU] << 24)) ^
                (uint32_t)rcon[(i >> 2) - 1U];
        }
        rk[i] = rk[i - 4U] ^ t;
    }

    for (blk = 0U; blk < 4U; blk++) {
        uint8_t pt[16];
        uint32_t s0, s1, s2, s3, t0, t1, t2, t3;
        uint64_t c0 = 0U;
        unsigned r;

        memcpy(pt, ctr, 16U);
        memcpy(&c0, pt, 8U);
        c0 += (uint64_t)blk;
        memcpy(pt, &c0, 8U);

        memcpy(&s0, pt + 0U, 4U);
        memcpy(&s1, pt + 4U, 4U);
        memcpy(&s2, pt + 8U, 4U);
        memcpy(&s3, pt + 12U, 4U);
        s0 ^= rk[0]; s1 ^= rk[1]; s2 ^= rk[2]; s3 ^= rk[3];

        for (r = 1U; r < 10U; r++) {
            t0 = bench_te0[s0 & 0xFFU] ^ rotl32(bench_te0[(s1 >> 8) & 0xFFU], 8U) ^
                 rotl32(bench_te0[(s2 >> 16) & 0xFFU], 16U) ^ rotl32(bench_te0[s3 >> 24], 24U) ^ rk[4U * r + 0U];
            t1 = bench_te0[s1 & 0xFFU] ^ rotl32(bench_te0[(s2 >> 8) & 0xFFU], 8U) ^
                 rotl32(bench_te0[(s3 >> 16) & 0xFFU], 16U) ^ rotl32(bench_te0[s0 >> 24], 24U) ^ rk[4U * r + 1U];
            t2 = bench_te0[s2 & 0xFFU] ^ rotl32(bench_te0[(s3 >> 8) & 0xFFU], 8U) ^
                 rotl32(bench_te0[(s0 >> 16) & 0xFFU], 16U) ^ rotl32(bench_te0[s1 >> 24], 24U) ^ rk[4U * r + 2U];
            t3 = bench_te0[s3 & 0xFFU] ^ rotl32(bench_te0[(s0 >> 8) & 0xFFU], 8U) ^
                 rotl32(bench_te0[(s1 >> 16) & 0xFFU], 16U) ^ rotl32(bench_te0[s2 >> 24], 24U) ^ rk[4U * r + 3U];
            s0 = t0; s1 = t1; s2 = t2; s3 = t3;
        }

        t0 = (((uint32_t)bench_lut_sbox[s0 & 0xFFU]) |
              ((uint32_t)bench_lut_sbox[(s1 >> 8) & 0xFFU] << 8) |
              ((uint32_t)bench_lut_sbox[(s2 >> 16) & 0xFFU] << 16) |
              ((uint32_t)bench_lut_sbox[s3 >> 24] << 24)) ^ rk[40];
        t1 = (((uint32_t)bench_lut_sbox[s1 & 0xFFU]) |
              ((uint32_t)bench_lut_sbox[(s2 >> 8) & 0xFFU] << 8) |
              ((uint32_t)bench_lut_sbox[(s3 >> 16) & 0xFFU] << 16) |
              ((uint32_t)bench_lut_sbox[s0 >> 24] << 24)) ^ rk[41];
        t2 = (((uint32_t)bench_lut_sbox[s2 & 0xFFU]) |
              ((uint32_t)bench_lut_sbox[(s3 >> 8) & 0xFFU] << 8) |
              ((uint32_t)bench_lut_sbox[(s0 >> 16) & 0xFFU] << 16) |
              ((uint32_t)bench_lut_sbox[s1 >> 24] << 24)) ^ rk[42];
        t3 = (((uint32_t)bench_lut_sbox[s3 & 0xFFU]) |
              ((uint32_t)bench_lut_sbox[(s0 >> 8) & 0xFFU] << 8) |
              ((uint32_t)bench_lut_sbox[(s1 >> 16) & 0xFFU] << 16) |
              ((uint32_t)bench_lut_sbox[s2 >> 24] << 24)) ^ rk[43];

        memcpy(out + 16U * blk + 0U, &t0, 4U);
        memcpy(out + 16U * blk + 4U, &t1, 4U);
        memcpy(out + 16U * blk + 8U, &t2, 4U);
        memcpy(out + 16U * blk + 12U, &t3, 4U);
    }
}

/* Upstream S-box/mul2/mul3 LUT Rijndael-256 4-block CTR (sdith/lib/aes/rijndael256.c) */
SAFE_PQC_NOINLINE static void upstream_rij256_lut_ctr4(
    uint8_t out[128],
    const uint8_t key[32],
    const uint8_t ctr[32]
) {
    static const uint8_t rc[14] = { 0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36,0x6c,0xd8,0xab,0x4d };
    static const size_t sr2[8] = { 2, 14, 26, 6, 18, 30, 10, 22 };
    uint8_t rk[15][32];
    unsigned r, i, blk;

    memcpy(rk[0], key, 32U);
    for (r = 1U; r <= 14U; r++) {
        rk[r][0] = (uint8_t)(rk[r - 1U][0] ^ bench_lut_sbox[rk[r - 1U][29]] ^ rc[r - 1U]);
        rk[r][1] = (uint8_t)(rk[r - 1U][1] ^ bench_lut_sbox[rk[r - 1U][30]]);
        rk[r][2] = (uint8_t)(rk[r - 1U][2] ^ bench_lut_sbox[rk[r - 1U][31]]);
        rk[r][3] = (uint8_t)(rk[r - 1U][3] ^ bench_lut_sbox[rk[r - 1U][28]]);
        for (i = 4U; i < 16U; i++) {
            rk[r][i] = (uint8_t)(rk[r - 1U][i] ^ rk[r][i - 4U]);
        }
        for (i = 0U; i < 4U; i++) {
            rk[r][16U + i] = (uint8_t)(rk[r - 1U][16U + i] ^ bench_lut_sbox[rk[r][12U + i]]);
        }
        for (i = 20U; i < 32U; i++) {
            rk[r][i] = (uint8_t)(rk[r - 1U][i] ^ rk[r][i - 4U]);
        }
    }

    for (blk = 0U; blk < 4U; blk++) {
        uint8_t st[32];
        uint64_t c0 = 0U;
        memcpy(st, ctr, 32U);
        memcpy(&c0, st, 8U);
        c0 += (uint64_t)blk;
        memcpy(st, &c0, 8U);

        for (i = 0U; i < 32U; i++) st[i] ^= rk[0][i];
        for (r = 1U; r <= 14U; r++) {
            for (i = 0U; i < 32U; i++) st[i] = bench_lut_sbox[st[i]];
            for (i = 0U; i < 7U; i++) {
                uint8_t t = st[4U * i + 1U]; st[4U * i + 1U] = st[4U * i + 5U]; st[4U * i + 5U] = t;
            }
            for (i = 0U; i < 7U; i++) {
                uint8_t t = st[sr2[i]]; st[sr2[i]] = st[sr2[i + 1U]]; st[sr2[i + 1U]] = t;
            }
            for (i = 0U; i < 4U; i++) {
                uint8_t t = st[4U * i + 3U]; st[4U * i + 3U] = st[4U * i + 19U]; st[4U * i + 19U] = t;
            }
            if (r < 14U) {
                for (i = 0U; i < 8U; i++) {
                    uint8_t a0 = st[4U * i + 0U], a1 = st[4U * i + 1U], a2 = st[4U * i + 2U], a3 = st[4U * i + 3U];
                    st[4U * i + 0U] = (uint8_t)(bench_mul2[a0] ^ bench_mul3[a1] ^ a2 ^ a3);
                    st[4U * i + 1U] = (uint8_t)(bench_mul2[a1] ^ bench_mul3[a2] ^ a3 ^ a0);
                    st[4U * i + 2U] = (uint8_t)(bench_mul2[a2] ^ bench_mul3[a3] ^ a0 ^ a1);
                    st[4U * i + 3U] = (uint8_t)(bench_mul2[a3] ^ bench_mul3[a0] ^ a1 ^ a2);
                }
            }
            for (i = 0U; i < 32U; i++) st[i] ^= rk[r][i];
        }
        memcpy(out + 32U * blk, st, 32U);
    }
}

int main(void) {
    const size_t div_iters = 4000000U;
    const size_t aes_iters = 40000U;
    const size_t kg_iters = 2000U;
    uint8_t key[32];
    uint8_t ctr[32];
    uint8_t pk_seed[32];
    uint8_t out[128];
    uint32_t sol[128];
    uint8_t pkey_y[128];
    volatile uint32_t sink = 0U;
    size_t i;
    uint64_t t0, t1;
    double ns_div_branch, ns_div_32step, ns_div_safe;
    double ns_aes_lut, ns_aes_bs, ns_aes_ct;
    double ns_rij_lut, ns_rij_bs, ns_rij_ct;
    double ns_kg1_kat, ns_kg1_ct128;
    double ns_kg3_kat, ns_kg3_ct128;
    double ns_kg5_kat, ns_kg5_ct128;

    init_bench_luts();
    for (i = 0U; i < 32U; i++) {
        key[i] = (uint8_t)(0x31U + i * 7U);
        ctr[i] = (uint8_t)(0x90U + i);
        pk_seed[i] = (uint8_t)(0x55U ^ (i * 11U));
    }

    /* 1. div_rem_u32 microbenchmark (d = 185 & d = 3 alternating) */
    {
        uint32_t acc = 0x12345678U;
        t0 = bench_now_ns();
        for (i = 0U; i < div_iters; i++) {
            uint32_t q, r;
            uint32_t d = (i & 1U) ? 185U : 3U;
            upstream_div_rem_u32_branching(&q, &r, acc ^ (uint32_t)i, d);
            acc ^= q + r;
        }
        t1 = bench_now_ns();
        sink ^= acc;
        ns_div_branch = (double)(t1 - t0) / (double)div_iters;
    }
    {
        uint32_t acc = 0x12345678U;
        t0 = bench_now_ns();
        for (i = 0U; i < div_iters; i++) {
            uint32_t q, r;
            uint32_t d = (i & 1U) ? 185U : 3U;
            upstream_div_rem_u32_32step_ct(&q, &r, acc ^ (uint32_t)i, d);
            acc ^= q + r;
        }
        t1 = bench_now_ns();
        sink ^= acc;
        ns_div_32step = (double)(t1 - t0) / (double)div_iters;
    }
    {
        uint32_t acc = 0x12345678U;
        t0 = bench_now_ns();
        for (i = 0U; i < div_iters; i++) {
            uint32_t q, r;
            uint32_t d = (i & 1U) ? 185U : 3U;
            safe_sdith_div_rem_u32_ct(&q, &r, acc ^ (uint32_t)i, d);
            acc ^= q + r;
        }
        t1 = bench_now_ns();
        sink ^= acc;
        ns_div_safe = (double)(t1 - t0) / (double)div_iters;
    }

    /* 2. AES-128 CTR (4 blocks = 64 B) & Rijndael-256 CTR (4 blocks = 128 B) */
    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        upstream_aes128_ttable_ctr4(out, key, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_aes_lut = (double)(t1 - t0) / (double)aes_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        safe_sdith_aes128_ctr_bitslice_ct(out, 4U, key, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_aes_bs = (double)(t1 - t0) / (double)aes_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        safe_sdith_aes128_ctr_ct(out, 4U, key, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_aes_ct = (double)(t1 - t0) / (double)aes_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        upstream_rij256_lut_ctr4(out, key, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_rij_lut = (double)(t1 - t0) / (double)aes_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        safe_sdith_rijndael256_ctr_bitslice_ct(out, 4U, key, 32U, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_rij_bs = (double)(t1 - t0) / (double)aes_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < aes_iters; i++) {
        ctr[0] = (uint8_t)i;
        safe_sdith_rijndael256_ctr_ct(out, 4U, key, 32U, ctr);
        sink ^= out[0];
    }
    t1 = bench_now_ns();
    ns_rij_ct = (double)(t1 - t0) / (double)aes_iters;

    /* 3. RSD witness + syndrome generation (kat vs ct128, Cat 1/3/5) */
    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_kat(sol, NULL, pkey_y, 128U, 10360U, 56U, 432U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg1_kat = (double)(t1 - t0) / (double)kg_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_ct128(sol, NULL, pkey_y, 128U, 10360U, 56U, 432U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg1_ct128 = (double)(t1 - t0) / (double)kg_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_kat(sol, NULL, pkey_y, 192U, 18396U, 73U, 592U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg3_kat = (double)(t1 - t0) / (double)kg_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_ct128(sol, NULL, pkey_y, 192U, 18396U, 73U, 592U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg3_ct128 = (double)(t1 - t0) / (double)kg_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_kat(sol, NULL, pkey_y, 256U, 19864U, 104U, 800U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg5_kat = (double)(t1 - t0) / (double)kg_iters;

    t0 = bench_now_ns();
    for (i = 0U; i < kg_iters; i++) {
        key[0] = (uint8_t)i;
        (void)safe_sdith_rsd_keygen_witness_ct128(sol, NULL, pkey_y, 256U, 19864U, 104U, 800U, key, pk_seed);
        sink ^= sol[0] ^ pkey_y[0];
    }
    t1 = bench_now_ns();
    ns_kg5_ct128 = (double)(t1 - t0) / (double)kg_iters;

    printf("=== SDitH Surgical Microbenchmarks (sink=%u) ===\n", (unsigned)sink);
    printf("div_rem_u32 (branching ref)        : %8.2f ns/op\n", ns_div_branch);
    printf("div_rem_u32 (32-step restoring CT) : %8.2f ns/op\n", ns_div_32step);
    printf("safe_sdith_div_rem_u32_ct (O(1))   : %8.2f ns/op (%.2fx vs 32-step CT, %.2fx vs branching)\n",
           ns_div_safe, ns_div_32step / ns_div_safe, ns_div_branch / ns_div_safe);
    printf("aes128_ctr 4-blk (5 KiB T-table)   : %8.2f ns/op\n", ns_aes_lut);
    printf("safe_sdith_aes128_ctr_bitslice_ct  : %8.2f ns/op (0 B LUT, + key/state wipe)\n", ns_aes_bs);
    printf("safe_sdith_aes128_ctr_ct (auto)    : %8.2f ns/op (%.2fx vs T-table)\n",
           ns_aes_ct, ns_aes_lut / ns_aes_ct);
    printf("rijndael256_ctr 4-blk (S-box LUT)  : %8.2f ns/op\n", ns_rij_lut);
    printf("safe_sdith_rij256_ctr_bitslice_ct  : %8.2f ns/op (0 B LUT, + key/state wipe)\n", ns_rij_bs);
    printf("safe_sdith_rij256_ctr_ct (auto)    : %8.2f ns/op (%.2fx vs S-box LUT)\n",
           ns_rij_ct, ns_rij_lut / ns_rij_ct);
    printf("rsd_keygen Cat1 (kat / ct128)      : %8.2f us / %8.2f us\n", ns_kg1_kat / 1000.0, ns_kg1_ct128 / 1000.0);
    printf("rsd_keygen Cat3 (kat / ct128)      : %8.2f us / %8.2f us\n", ns_kg3_kat / 1000.0, ns_kg3_ct128 / 1000.0);
    printf("rsd_keygen Cat5 (kat / ct128)      : %8.2f us / %8.2f us\n", ns_kg5_kat / 1000.0, ns_kg5_ct128 / 1000.0);

    return 0;
}
