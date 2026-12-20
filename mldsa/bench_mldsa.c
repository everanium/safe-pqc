/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream branching PQClean ML-DSA
 * norm checks, hint generation, SampleInBall challenge sampling, and secret
 * nibble rejection loops against constant-time division-free replacements.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_mldsa.h"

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

SAFE_PQC_NOINLINE static int upstream_poly_chknorm(const int32_t a[256], int32_t B) {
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

SAFE_PQC_NOINLINE static unsigned int upstream_poly_make_hint(
    int32_t h[256],
    const int32_t a0[256],
    const int32_t a1[256],
    int32_t gamma2
) {
    unsigned int i;
    unsigned int s = 0U;
    for (i = 0U; i < 256U; i++) {
        unsigned int bit = 0U;
        if (a0[i] > gamma2 || a0[i] < -gamma2 || (a0[i] == -gamma2 && a1[i] != 0)) {
            bit = 1U;
        }
        h[i] = (int32_t)bit;
        s += bit;
    }
    return s;
}

SAFE_PQC_NOINLINE static unsigned int upstream_rej_eta(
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

/* Upstream SampleInBall using identical Keccak-f[1600] sponge + branching scatter */
static uint64_t bench_load_le64(const uint8_t x[8]) {
    return (uint64_t)x[0] | ((uint64_t)x[1] << 8) | ((uint64_t)x[2] << 16) |
           ((uint64_t)x[3] << 24) | ((uint64_t)x[4] << 32) | ((uint64_t)x[5] << 40) |
           ((uint64_t)x[6] << 48) | ((uint64_t)x[7] << 56);
}

static void bench_store_le64(uint8_t x[8], uint64_t u) {
    unsigned int i;
    for (i = 0U; i < 8U; i++) {
        x[i] = (uint8_t)(u >> (8U * i));
    }
}

#define BENCH_ROL64(a, off) (((a) << (off)) ^ ((a) >> (64U - (off))))

static void bench_keccak_f1600(uint64_t st[25]) {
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
    unsigned int round;
    uint64_t Aba = st[0],  Abe = st[1],  Abi = st[2],  Abo = st[3],  Abu = st[4];
    uint64_t Aga = st[5],  Age = st[6],  Agi = st[7],  Ago = st[8],  Agu = st[9];
    uint64_t Aka = st[10], Ake = st[11], Aki = st[12], Ako = st[13], Aku = st[14];
    uint64_t Ama = st[15], Ame = st[16], Ami = st[17], Amo = st[18], Amu = st[19];
    uint64_t Asa = st[20], Ase = st[21], Asi = st[22], Aso = st[23], Asu = st[24];

    for (round = 0U; round < 24U; round += 2U) {
        uint64_t BCa, BCe, BCi, BCo, BCu, Da, De, Di, Do, Du;
        uint64_t Eba, Ebe, Ebi, Ebo, Ebu, Ega, Ege, Egi, Ego, Egu;
        uint64_t Eka, Eke, Eki, Eko, Eku, Ema, Eme, Emi, Emo, Emu;
        uint64_t Esa, Ese, Esi, Eso, Esu;

        BCa = Aba ^ Aga ^ Aka ^ Ama ^ Asa;
        BCe = Abe ^ Age ^ Ake ^ Ame ^ Ase;
        BCi = Abi ^ Agi ^ Aki ^ Ami ^ Asi;
        BCo = Abo ^ Ago ^ Ako ^ Amo ^ Aso;
        BCu = Abu ^ Agu ^ Aku ^ Amu ^ Asu;
        Da = BCu ^ BENCH_ROL64(BCe, 1U);
        De = BCa ^ BENCH_ROL64(BCi, 1U);
        Di = BCe ^ BENCH_ROL64(BCo, 1U);
        Do = BCi ^ BENCH_ROL64(BCu, 1U);
        Du = BCo ^ BENCH_ROL64(BCa, 1U);

        Aba ^= Da; BCa = Aba; Age ^= De; BCe = BENCH_ROL64(Age, 44U);
        Aki ^= Di; BCi = BENCH_ROL64(Aki, 43U); Amo ^= Do; BCo = BENCH_ROL64(Amo, 21U);
        Asu ^= Du; BCu = BENCH_ROL64(Asu, 14U);
        Eba = BCa ^ ((~BCe) & BCi) ^ rc[round]; Ebe = BCe ^ ((~BCi) & BCo);
        Ebi = BCi ^ ((~BCo) & BCu); Ebo = BCo ^ ((~BCu) & BCa); Ebu = BCu ^ ((~BCa) & BCe);

        Abo ^= Do; BCa = BENCH_ROL64(Abo, 28U); Agu ^= Du; BCe = BENCH_ROL64(Agu, 20U);
        Aka ^= Da; BCi = BENCH_ROL64(Aka, 3U);  Ame ^= De; BCo = BENCH_ROL64(Ame, 45U);
        Asi ^= Di; BCu = BENCH_ROL64(Asi, 61U);
        Ega = BCa ^ ((~BCe) & BCi); Ege = BCe ^ ((~BCi) & BCo);
        Egi = BCi ^ ((~BCo) & BCu); Ego = BCo ^ ((~BCu) & BCa); Egu = BCu ^ ((~BCa) & BCe);

        Abe ^= De; BCa = BENCH_ROL64(Abe, 1U);  Agi ^= Di; BCe = BENCH_ROL64(Agi, 6U);
        Ako ^= Do; BCi = BENCH_ROL64(Ako, 25U); Amu ^= Du; BCo = BENCH_ROL64(Amu, 8U);
        Asa ^= Da; BCu = BENCH_ROL64(Asa, 18U);
        Eka = BCa ^ ((~BCe) & BCi); Eke = BCe ^ ((~BCi) & BCo);
        Eki = BCi ^ ((~BCo) & BCu); Eko = BCo ^ ((~BCu) & BCa); Eku = BCu ^ ((~BCa) & BCe);

        Abu ^= Du; BCa = BENCH_ROL64(Abu, 27U); Aga ^= Da; BCe = BENCH_ROL64(Aga, 36U);
        Ake ^= De; BCi = BENCH_ROL64(Ake, 10U); Ami ^= Di; BCo = BENCH_ROL64(Ami, 15U);
        Aso ^= Do; BCu = BENCH_ROL64(Aso, 56U);
        Ema = BCa ^ ((~BCe) & BCi); Eme = BCe ^ ((~BCi) & BCo);
        Emi = BCi ^ ((~BCo) & BCu); Emo = BCo ^ ((~BCu) & BCa); Emu = BCu ^ ((~BCa) & BCe);

        Abi ^= Di; BCa = BENCH_ROL64(Abi, 62U); Ago ^= Do; BCe = BENCH_ROL64(Ago, 55U);
        Aku ^= Du; BCi = BENCH_ROL64(Aku, 39U); Ama ^= Da; BCo = BENCH_ROL64(Ama, 41U);
        Ase ^= De; BCu = BENCH_ROL64(Ase, 2U);
        Esa = BCa ^ ((~BCe) & BCi); Ese = BCe ^ ((~BCi) & BCo);
        Esi = BCi ^ ((~BCo) & BCu); Eso = BCo ^ ((~BCu) & BCa); Esu = BCu ^ ((~BCa) & BCe);

        BCa = Eba ^ Ega ^ Eka ^ Ema ^ Esa; BCe = Ebe ^ Ege ^ Eke ^ Eme ^ Ese;
        BCi = Ebi ^ Egi ^ Eki ^ Emi ^ Esi; BCo = Ebo ^ Ego ^ Eko ^ Emo ^ Eso;
        BCu = Ebu ^ Egu ^ Eku ^ Emu ^ Esu;
        Da = BCu ^ BENCH_ROL64(BCe, 1U); De = BCa ^ BENCH_ROL64(BCi, 1U);
        Di = BCe ^ BENCH_ROL64(BCo, 1U); Do = BCi ^ BENCH_ROL64(BCu, 1U);
        Du = BCo ^ BENCH_ROL64(BCa, 1U);

        Eba ^= Da; BCa = Eba; Ege ^= De; BCe = BENCH_ROL64(Ege, 44U);
        Eki ^= Di; BCi = BENCH_ROL64(Eki, 43U); Emo ^= Do; BCo = BENCH_ROL64(Emo, 21U);
        Esu ^= Du; BCu = BENCH_ROL64(Esu, 14U);
        Aba = BCa ^ ((~BCe) & BCi) ^ rc[round + 1U]; Abe = BCe ^ ((~BCi) & BCo);
        Abi = BCi ^ ((~BCo) & BCu); Abo = BCo ^ ((~BCu) & BCa); Abu = BCu ^ ((~BCa) & BCe);

        Ebo ^= Do; BCa = BENCH_ROL64(Ebo, 28U); Egu ^= Du; BCe = BENCH_ROL64(Egu, 20U);
        Eka ^= Da; BCi = BENCH_ROL64(Eka, 3U);  Eme ^= De; BCo = BENCH_ROL64(Eme, 45U);
        Esi ^= Di; BCu = BENCH_ROL64(Esi, 61U);
        Aga = BCa ^ ((~BCe) & BCi); Age = BCe ^ ((~BCi) & BCo);
        Agi = BCi ^ ((~BCo) & BCu); Ago = BCo ^ ((~BCu) & BCa); Agu = BCu ^ ((~BCa) & BCe);

        Ebe ^= De; BCa = BENCH_ROL64(Ebe, 1U);  Egi ^= Di; BCe = BENCH_ROL64(Egi, 6U);
        Eko ^= Do; BCi = BENCH_ROL64(Eko, 25U); Emu ^= Du; BCo = BENCH_ROL64(Emu, 8U);
        Esa ^= Da; BCu = BENCH_ROL64(Esa, 18U);
        Aka = BCa ^ ((~BCe) & BCi); Ake = BCe ^ ((~BCi) & BCo);
        Aki = BCi ^ ((~BCo) & BCu); Ako = BCo ^ ((~BCu) & BCa); Aku = BCu ^ ((~BCa) & BCe);

        Ebu ^= Du; BCa = BENCH_ROL64(Ebu, 27U); Ega ^= Da; BCe = BENCH_ROL64(Ega, 36U);
        Eke ^= De; BCi = BENCH_ROL64(Eke, 10U); Emi ^= Di; BCo = BENCH_ROL64(Emi, 15U);
        Eso ^= Do; BCu = BENCH_ROL64(Eso, 56U);
        Ama = BCa ^ ((~BCe) & BCi); Ame = BCe ^ ((~BCi) & BCo);
        Ami = BCi ^ ((~BCo) & BCu); Amo = BCo ^ ((~BCu) & BCa); Amu = BCu ^ ((~BCa) & BCe);

        Ebi ^= Di; BCa = BENCH_ROL64(Ebi, 62U); Ego ^= Do; BCe = BENCH_ROL64(Ego, 55U);
        Eku ^= Du; BCi = BENCH_ROL64(Eku, 39U); Ema ^= Da; BCo = BENCH_ROL64(Ema, 41U);
        Ese ^= De; BCu = BENCH_ROL64(Ese, 2U);
        Asa = BCa ^ ((~BCe) & BCi); Ase = BCe ^ ((~BCi) & BCo);
        Asi = BCi ^ ((~BCo) & BCu); Aso = BCo ^ ((~BCu) & BCa); Asu = BCu ^ ((~BCa) & BCe);
    }

    st[0]  = Aba; st[1]  = Abe; st[2]  = Abi; st[3]  = Abo; st[4]  = Abu;
    st[5]  = Aga; st[6]  = Age; st[7]  = Agi; st[8]  = Ago; st[9]  = Agu;
    st[10] = Aka; st[11] = Ake; st[12] = Aki; st[13] = Ako; st[14] = Aku;
    st[15] = Ama; st[16] = Ame; st[17] = Ami; st[18] = Amo; st[19] = Amu;
    st[20] = Asa; st[21] = Ase; st[22] = Asi; st[23] = Aso; st[24] = Asu;
}

SAFE_PQC_NOINLINE static void upstream_poly_challenge(
    int32_t c[256],
    const uint8_t *seed,
    size_t seedlen,
    unsigned int tau
) {
    uint64_t st[25];
    uint8_t blk[136];
    uint64_t signs;
    unsigned int i, b, pos;

    memset(st, 0, sizeof(st));
    memset(blk, 0, sizeof(blk));
    memcpy(blk, seed, seedlen);
    blk[seedlen] ^= 0x1fU;
    blk[135] ^= 0x80U;
    for (i = 0U; i < 17U; i++) {
        st[i] ^= bench_load_le64(&blk[8U * i]);
    }
    bench_keccak_f1600(st);
    for (i = 0U; i < 17U; i++) {
        bench_store_le64(&blk[8U * i], st[i]);
    }
    signs = bench_load_le64(blk);
    pos = 8U;
    for (i = 0U; i < 256U; i++) {
        c[i] = 0;
    }
    for (i = 256U - tau; i < 256U; i++) {
        do {
            if (pos >= 136U) {
                bench_keccak_f1600(st);
                for (b = 0U; b < 17U; b++) {
                    bench_store_le64(&blk[8U * b], st[b]);
                }
                pos = 0U;
            }
            b = blk[pos++];
        } while (b > i);
        c[i] = c[b];
        c[b] = 1 - 2 * (int32_t)(signs & 1U);
        signs >>= 1;
    }
}

int main(void) {
    int32_t poly_ok[256];
    int32_t poly_fail0[256];
    int32_t a0[256];
    int32_t a1[256];
    int32_t out[256];
    uint8_t stream[272];
    uint8_t seed[64];
    volatile int32_t sink = 0;
    size_t i;

    for (i = 0U; i < 256U; i++) {
        poly_ok[i]    = (int32_t)((i * 997U) % 200000U) - 100000;
        poly_fail0[i] = poly_ok[i];
        a0[i]         = (int32_t)((i * 4099U) % 600000U) - 300000;
        a1[i]         = (int32_t)(i & 15U);
    }
    poly_fail0[0] = SAFE_MLDSA_GAMMA2_65_87;

    for (i = 0U; i < sizeof(stream); i++) {
        stream[i] = (uint8_t)(i * 73U + 19U);
    }
    for (i = 0U; i < sizeof(seed); i++) {
        seed[i] = (uint8_t)(0x42U ^ (i * 13U));
    }

    printf("%-40s %12s %12s %10s %10s\n",
           "ML-DSA (FIPS 204) Building Block", "Upstream(ns)", "Safe-PQC(ns)", "Ratio", "DIVs");
    printf("----------------------------------------------------------------------------------------\n");

    /* 1. poly_chknorm (accepting vs early-exit index 0) */
    {
        const size_t iters = 1000000U;
        uint64_t t0, t1;
        double up_ok, up_fail0, sf_ok, sf_fail0;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            sink ^= upstream_poly_chknorm(poly_ok, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        up_ok = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            sink ^= upstream_poly_chknorm(poly_fail0, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        up_fail0 = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            sink ^= safe_mldsa_poly_chknorm_ct(poly_ok, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        sf_ok = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            sink ^= safe_mldsa_poly_chknorm_ct(poly_fail0, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        sf_fail0 = (double)(t1 - t0) / (double)iters;

        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "poly_chknorm (all 256 in-bounds)", up_ok, sf_ok, up_ok / sf_ok, "0 -> 0");
        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "poly_chknorm (reject at coeff 0)", up_fail0, sf_fail0, up_fail0 / sf_fail0, "0 -> 0");
    }

    /* 2. poly_make_hint */
    {
        int32_t h[256];
        const size_t iters = 500000U;
        uint64_t t0, t1;
        double up_ns, sf_ns;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            a0[0] ^= (int32_t)(i & 3U);
            sink ^= (int32_t)upstream_poly_make_hint(h, a0, a1, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        up_ns = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            a0[0] ^= (int32_t)(i & 3U);
            sink ^= (int32_t)safe_mldsa_poly_make_hint_ct(h, a0, a1, SAFE_MLDSA_GAMMA2_65_87);
        }
        t1 = bench_now_ns();
        sf_ns = (double)(t1 - t0) / (double)iters;

        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "poly_make_hint (N=256)", up_ns, sf_ns, up_ns / sf_ns, "0 -> 0");
    }

    /* 3. SampleInBall (ML-DSA-65, TAU=49) */
    {
        const size_t iters = 50000U;
        uint64_t t0, t1;
        double up_ns, sf_ns;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            seed[0] = (uint8_t)i;
            upstream_poly_challenge(out, seed, SAFE_MLDSA_CTILDE_65, SAFE_MLDSA_TAU_65);
            sink ^= out[255];
        }
        t1 = bench_now_ns();
        up_ns = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            seed[0] = (uint8_t)i;
            safe_mldsa_sample_in_ball_ct(out, seed, SAFE_MLDSA_CTILDE_65, SAFE_MLDSA_TAU_65);
            sink ^= out[255];
        }
        t1 = bench_now_ns();
        sf_ns = (double)(t1 - t0) / (double)iters;

        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "SampleInBall (ML-DSA-65, TAU=49)", up_ns, sf_ns, up_ns / sf_ns, "0 -> 0");
    }

    /* 4. rej_eta (ETA=2, 136 B and ETA=4, 272 B) */
    {
        const size_t iters = 50000U;
        uint64_t t0, t1;
        double up2, sf2, up4, sf4;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            stream[0] ^= (uint8_t)(i & 7U);
            sink ^= (int32_t)upstream_rej_eta(out, 256U, stream, 136U, 2U);
        }
        t1 = bench_now_ns();
        up2 = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            stream[0] ^= (uint8_t)(i & 7U);
            sink ^= (int32_t)safe_mldsa_rej_eta_ct(out, 256U, stream, 136U, 2U);
        }
        t1 = bench_now_ns();
        sf2 = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            stream[0] ^= (uint8_t)(i & 7U);
            sink ^= (int32_t)upstream_rej_eta(out, 256U, stream, 272U, 4U);
        }
        t1 = bench_now_ns();
        up4 = (double)(t1 - t0) / (double)iters;

        t0 = bench_now_ns();
        for (i = 0U; i < iters; i++) {
            stream[0] ^= (uint8_t)(i & 7U);
            sink ^= (int32_t)safe_mldsa_rej_eta_ct(out, 256U, stream, 272U, 4U);
        }
        t1 = bench_now_ns();
        sf4 = (double)(t1 - t0) / (double)iters;

        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "rej_eta (ETA=2, 136 B window)", up2, sf2, up2 / sf2, "0 -> 0");
        printf("%-40s %12.1f %12.1f %9.2fx %10s\n",
               "rej_eta (ETA=4, 272 B window)", up4, sf4, up4 / sf4, "0 -> 0");
    }

    if (sink == 0x76543210) {
        printf("sink=%d\n", (int)sink);
    }
    return 0;
}
