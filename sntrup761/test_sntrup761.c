/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Multi-million boundary verification of certified 14-bit floor-reciprocal
 * division, bit-for-bit KAT round-trip and malformed-wire decoding parity
 * against OpenSSH sntrup761, and secret polynomial workspace zeroization
 * verification.
 */

#include "safe_sntrup761.h"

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
 * Reference OpenSSH sntrup761 Codec Oracle (openssh-portable/sntrup761.c)
 * ========================================================================= */

static uint32_t ref_int32_negative_mask(uint32_t x) {
    return UINT32_C(0) - (x >> 31);
}

static void ref_uint32_divmod_uint14(uint32_t *Q, uint16_t *r, uint32_t x, uint16_t m) {
    uint32_t qpart;
    uint32_t mask;
    uint32_t v = UINT32_C(0x80000000) / (uint32_t)m;

    qpart = (uint32_t)(((uint64_t)x * (uint64_t)v) >> 31);
    x -= qpart * (uint32_t)m;
    *Q = qpart;

    qpart = (uint32_t)(((uint64_t)x * (uint64_t)v) >> 31);
    x -= qpart * (uint32_t)m;
    *Q += qpart;

    x -= (uint32_t)m;
    *Q += 1U;
    mask = ref_int32_negative_mask(x);
    x += mask & (uint32_t)m;
    *Q += mask;
    *r = (uint16_t)x;
}

static uint16_t ref_uint32_mod_uint14(uint32_t x, uint16_t m) {
    uint32_t Q;
    uint16_t r;
    ref_uint32_divmod_uint14(&Q, &r, x, m);
    return r;
}

static void ref_encode(uint8_t *out, const uint16_t *R, const uint16_t *M, size_t len) {
    if (len == 1U) {
        uint16_t r = R[0];
        uint16_t m = M[0];
        while (m > 1U) {
            *out++ = (uint8_t)r;
            r >>= 8;
            m = (uint16_t)((m + 255U) >> 8);
        }
        return;
    }
    if (len > 1U) {
        uint16_t R2[381];
        uint16_t M2[381];
        size_t i;
        for (i = 0U; i + 1U < len; i += 2U) {
            uint32_t m0 = M[i];
            uint32_t r = (uint32_t)R[i] + (uint32_t)R[i + 1U] * m0;
            uint32_t m = (uint32_t)M[i + 1U] * m0;
            while (m >= 16384U) {
                *out++ = (uint8_t)r;
                r >>= 8;
                m = (m + 255U) >> 8;
            }
            R2[i / 2U] = (uint16_t)r;
            M2[i / 2U] = (uint16_t)m;
        }
        if (i < len) {
            R2[i / 2U] = R[i];
            M2[i / 2U] = M[i];
        }
        ref_encode(out, R2, M2, (len + 1U) / 2U);
    }
}

static void ref_decode(uint16_t *out, const uint8_t *S, const uint16_t *M, size_t len) {
    if (len == 1U) {
        if (M[0] == 1U) {
            *out = 0U;
        } else if (M[0] <= 256U) {
            *out = ref_uint32_mod_uint14((uint32_t)S[0], M[0]);
        } else {
            *out = ref_uint32_mod_uint14((uint32_t)S[0] + ((uint32_t)S[1] << 8), M[0]);
        }
        return;
    }
    if (len > 1U) {
        uint16_t R2[381];
        uint16_t M2[381];
        uint16_t bottomr[380];
        uint32_t bottomt[380];
        size_t i;

        for (i = 0U; i + 1U < len; i += 2U) {
            uint32_t m = (uint32_t)M[i] * (uint32_t)M[i + 1U];
            if (m > 256U * 16383U) {
                bottomt[i / 2U] = 256U * 256U;
                bottomr[i / 2U] = (uint16_t)((uint32_t)S[0] + 256U * (uint32_t)S[1]);
                S += 2;
                M2[i / 2U] = (uint16_t)((((m + 255U) >> 8) + 255U) >> 8);
            } else if (m >= 16384U) {
                bottomt[i / 2U] = 256U;
                bottomr[i / 2U] = (uint16_t)S[0];
                S += 1;
                M2[i / 2U] = (uint16_t)((m + 255U) >> 8);
            } else {
                bottomt[i / 2U] = 1U;
                bottomr[i / 2U] = 0U;
                M2[i / 2U] = (uint16_t)m;
            }
        }
        if (i < len) {
            M2[i / 2U] = M[i];
        }
        ref_decode(R2, S, M2, (len + 1U) / 2U);
        for (i = 0U; i + 1U < len; i += 2U) {
            uint32_t r1;
            uint32_t r = (uint32_t)bottomr[i / 2U] + bottomt[i / 2U] * (uint32_t)R2[i / 2U];
            uint16_t r0;
            ref_uint32_divmod_uint14(&r1, &r0, r, M[i]);
            r1 = (uint32_t)ref_uint32_mod_uint14(r1, M[i + 1U]);
            *out++ = r0;
            *out++ = (uint16_t)r1;
        }
        if (i < len) {
            *out++ = R2[i / 2U];
        }
    }
}

static void ref_rq_encode(uint8_t s[1158], const int16_t r[761]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        R[i] = (uint16_t)((int32_t)r[i] + 2295);
        M[i] = 4591U;
    }
    ref_encode(s, R, M, 761U);
}

static void ref_rq_decode(int16_t r[761], const uint8_t s[1158]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        M[i] = 4591U;
    }
    ref_decode(R, s, M, 761U);
    for (i = 0U; i < 761U; i++) {
        r[i] = (int16_t)((int32_t)R[i] - 2295);
    }
}

static void ref_rounded_encode(uint8_t s[1007], const int16_t r[761]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        R[i] = (uint16_t)(((uint32_t)((int32_t)r[i] + 2295) * 10923U) >> 15);
        M[i] = 1531U;
    }
    ref_encode(s, R, M, 761U);
}

static void ref_rounded_decode(int16_t r[761], const uint8_t s[1007]) {
    uint16_t R[761];
    uint16_t M[761];
    size_t i;
    for (i = 0U; i < 761U; i++) {
        M[i] = 1531U;
    }
    ref_decode(R, s, M, 761U);
    for (i = 0U; i < 761U; i++) {
        r[i] = (int16_t)((int32_t)R[i] * 3 - 2295);
    }
}

/* =========================================================================
 * Verification Suites
 * ========================================================================= */

static void verify_divmod_point(uint32_t x, uint16_t m) {
    uint32_t q_got = 0U;
    uint16_t r_got = 0U;
    uint32_t q_want = x / (uint32_t)m;
    uint16_t r_want = (uint16_t)(x % (uint32_t)m);

    safe_sntrup761_divmod_u14(&q_got, &r_got, x, m);
    CHECK(q_got == q_want && r_got == r_want, "divmod_u14 exact quotient & remainder");
    CHECK(safe_sntrup761_mod_u14(x, m) == r_want, "mod_u14 exact remainder");

    if (x <= UINT32_C(0x7fffffff) && m >= 2U && m < 16384U) {
        uint32_t q_ref = 0U;
        uint16_t r_ref = 0U;
        ref_uint32_divmod_uint14(&q_ref, &r_ref, x, m);
        CHECK(q_got == q_ref && r_got == r_ref,
              "divmod_u14 matches OpenSSH uint32_divmod_uint14");
    }
}

static void test_divmod_u14_exhaustive_and_multimillion(void) {
    splitmix64_t rng;
    size_t mi;
    uint32_t x;
    uint16_t m_arb;

    /* m == 1 and m == 0 deterministic edge guards */
    verify_divmod_point(0U, 1U);
    verify_divmod_point(0x7fffffffU, 1U);
    verify_divmod_point(0xffffffffU, 1U);

    /*
     * 1. All 31 tree moduli across both 10-level trees (Rq=4591 & Rounded=1531):
     *    - Explicit critical boundaries (0, 1, m-1, m, m+1, 2^14-1, 2^16-1, 2^28-1, 0x7FFFFFFF, UINT32_MAX)
     *    - Exhaustive [0, 65535] sweep (31 * 65,536 = 2,031,616 checks)
     */
    for (mi = 0U; mi < SAFE_SNTRUP761_NUM_TREE_MODULI; mi++) {
        uint16_t m = safe_sntrup761_tree_moduli[mi];
        uint32_t boundaries[12];
        size_t bi;

        boundaries[0]  = 0U;
        boundaries[1]  = 1U;
        boundaries[2]  = (uint32_t)m - 1U;
        boundaries[3]  = (uint32_t)m;
        boundaries[4]  = (uint32_t)m + 1U;
        boundaries[5]  = 2U * (uint32_t)m - 1U;
        boundaries[6]  = 2U * (uint32_t)m;
        boundaries[7]  = (UINT32_C(1) << 14) - 1U;
        boundaries[8]  = (UINT32_C(1) << 16) - 1U;
        boundaries[9]  = (UINT32_C(1) << 28) - 1U;
        boundaries[10] = UINT32_C(0x7fffffff);
        boundaries[11] = UINT32_MAX;

        for (bi = 0U; bi < 12U; bi++) {
            verify_divmod_point(boundaries[bi], m);
        }

        for (x = 0U; x <= 65535U; x++) {
            uint32_t q_got = 0U;
            uint16_t r_got = 0U;
            safe_sntrup761_divmod_u14(&q_got, &r_got, x, m);
            CHECK(q_got == (x / (uint32_t)m) && r_got == (uint16_t)(x % (uint32_t)m),
                  "divmod_u14 exhaustive [0, 65535] x 31 tree moduli");
        }
    }

    /* 2. Boundary checks across every 14-bit modulus m in [2, 16383] */
    for (m_arb = 2U; m_arb <= 16383U; m_arb++) {
        verify_divmod_point((uint32_t)m_arb - 1U, m_arb);
        verify_divmod_point((uint32_t)m_arb, m_arb);
        verify_divmod_point(UINT32_C(0x7fffffff), m_arb);
    }

    /* 3. 1,000,000 random 32-bit dividends across the 31 tree moduli */
    rng.state = UINT64_C(0x534e545255503736);
    for (x = 0U; x < 1000000U; x++) {
        uint64_t r = splitmix64_next(&rng);
        uint32_t xv = (uint32_t)(r & UINT64_C(0x7fffffff));
        uint16_t m = safe_sntrup761_tree_moduli[(r >> 32) % SAFE_SNTRUP761_NUM_TREE_MODULI];
        uint32_t q_got = 0U;
        uint16_t r_got = 0U;
        safe_sntrup761_divmod_u14(&q_got, &r_got, xv, m);
        CHECK(q_got == (xv / (uint32_t)m) && r_got == (uint16_t)(xv % (uint32_t)m),
              "divmod_u14 1M random checks");
    }
}

static void verify_rq_roundtrip_and_parity(const int16_t poly[761]) {
    uint8_t wire_ref[SAFE_SNTRUP761_RQ_BYTES];
    uint8_t wire_safe[SAFE_SNTRUP761_RQ_BYTES];
    int16_t dec_ref[SAFE_SNTRUP761_P];
    int16_t dec_safe[SAFE_SNTRUP761_P];

    ref_rq_encode(wire_ref, poly);
    safe_sntrup761_rq_encode(wire_safe, poly);
    CHECK(memcmp(wire_ref, wire_safe, sizeof(wire_ref)) == 0,
          "rq_encode bit-for-bit wire parity");

    ref_rq_decode(dec_ref, wire_ref);
    safe_sntrup761_rq_decode(dec_safe, wire_ref);
    CHECK(memcmp(dec_ref, dec_safe, sizeof(dec_ref)) == 0,
          "rq_decode bit-for-bit parity");
    CHECK(memcmp(poly, dec_safe, sizeof(dec_safe)) == 0,
          "rq encode/decode exact round-trip");
}

static void verify_rounded_roundtrip_and_parity(const int16_t poly_mult3[761]) {
    uint8_t wire_ref[SAFE_SNTRUP761_ROUNDED_BYTES];
    uint8_t wire_safe[SAFE_SNTRUP761_ROUNDED_BYTES];
    int16_t dec_ref[SAFE_SNTRUP761_P];
    int16_t dec_safe[SAFE_SNTRUP761_P];

    ref_rounded_encode(wire_ref, poly_mult3);
    safe_sntrup761_rounded_encode(wire_safe, poly_mult3);
    CHECK(memcmp(wire_ref, wire_safe, sizeof(wire_ref)) == 0,
          "rounded_encode bit-for-bit wire parity");

    ref_rounded_decode(dec_ref, wire_ref);
    safe_sntrup761_rounded_decode(dec_safe, wire_ref);
    CHECK(memcmp(dec_ref, dec_safe, sizeof(dec_ref)) == 0,
          "rounded_decode bit-for-bit parity");
    CHECK(memcmp(poly_mult3, dec_safe, sizeof(dec_safe)) == 0,
          "rounded encode/decode exact round-trip");
}

static void test_codec_roundtrip_and_malformed_wire_parity(void) {
    splitmix64_t rng;
    int16_t poly[SAFE_SNTRUP761_P];
    size_t i;
    unsigned int trial;

    rng.state = UINT64_C(0x4f50454e53534831);

    /* 1. Boundary polynomials: all-zero, all +2295, all -2295, alternating +-2295 */
    memset(poly, 0, sizeof(poly));
    verify_rq_roundtrip_and_parity(poly);
    verify_rounded_roundtrip_and_parity(poly);

    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        poly[i] = 2295;
    }
    verify_rq_roundtrip_and_parity(poly);
    verify_rounded_roundtrip_and_parity(poly);

    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        poly[i] = -2295;
    }
    verify_rq_roundtrip_and_parity(poly);
    verify_rounded_roundtrip_and_parity(poly);

    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        poly[i] = ((i & 1U) == 0U) ? 2295 : -2295;
    }
    verify_rq_roundtrip_and_parity(poly);
    verify_rounded_roundtrip_and_parity(poly);

    /* 2. 128 deterministic random canonical polynomials */
    for (trial = 0U; trial < 128U; trial++) {
        for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
            uint32_t v = (uint32_t)(splitmix64_next(&rng) % 4591ULL);
            poly[i] = (int16_t)((int32_t)v - 2295);
        }
        verify_rq_roundtrip_and_parity(poly);

        for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
            uint32_t v = (uint32_t)(splitmix64_next(&rng) % 1531ULL);
            poly[i] = (int16_t)((int32_t)v * 3 - 2295);
        }
        verify_rounded_roundtrip_and_parity(poly);
    }

    /*
     * 3. Non-canonical / malformed wire byte parity:
     *    - All-0x00 wire bytes
     *    - All-0xFF non-canonical boundary wire bytes
     *    - Single-byte 0xFF spikes & 256 arbitrary random wire vectors
     */
    for (trial = 0U; trial < 260U; trial++) {
        uint8_t rq_wire[SAFE_SNTRUP761_RQ_BYTES];
        uint8_t rd_wire[SAFE_SNTRUP761_ROUNDED_BYTES];
        int16_t rq_ref[SAFE_SNTRUP761_P];
        int16_t rq_safe[SAFE_SNTRUP761_P];
        int16_t rd_ref[SAFE_SNTRUP761_P];
        int16_t rd_safe[SAFE_SNTRUP761_P];

        if (trial == 0U) {
            memset(rq_wire, 0x00, sizeof(rq_wire));
            memset(rd_wire, 0x00, sizeof(rd_wire));
        } else if (trial == 1U) {
            memset(rq_wire, 0xff, sizeof(rq_wire));
            memset(rd_wire, 0xff, sizeof(rd_wire));
        } else if (trial == 2U) {
            memset(rq_wire, 0x00, sizeof(rq_wire));
            memset(rd_wire, 0x00, sizeof(rd_wire));
            rq_wire[SAFE_SNTRUP761_RQ_BYTES - 1U]      = 0xffU;
            rq_wire[SAFE_SNTRUP761_RQ_BYTES - 2U]      = 0xffU;
            rd_wire[SAFE_SNTRUP761_ROUNDED_BYTES - 1U] = 0xffU;
            rd_wire[SAFE_SNTRUP761_ROUNDED_BYTES - 2U] = 0xffU;
        } else if (trial == 3U) {
            for (i = 0U; i < sizeof(rq_wire); i++) {
                rq_wire[i] = ((i & 1U) == 0U) ? 0xaaU : 0x55U;
            }
            for (i = 0U; i < sizeof(rd_wire); i++) {
                rd_wire[i] = ((i & 1U) == 0U) ? 0x55U : 0xaaU;
            }
        } else {
            fill_prng_bytes(&rng, rq_wire, sizeof(rq_wire));
            fill_prng_bytes(&rng, rd_wire, sizeof(rd_wire));
        }

        ref_rq_decode(rq_ref, rq_wire);
        safe_sntrup761_rq_decode(rq_safe, rq_wire);
        CHECK(memcmp(rq_ref, rq_safe, sizeof(rq_ref)) == 0,
              "rq_decode malformed/non-canonical wire parity");

        ref_rounded_decode(rd_ref, rd_wire);
        safe_sntrup761_rounded_decode(rd_safe, rd_wire);
        CHECK(memcmp(rd_ref, rd_safe, sizeof(rd_ref)) == 0,
              "rounded_decode malformed/non-canonical wire parity");
    }
}

static void test_secret_workspace_zeroization(void) {
    int8_t f[SAFE_SNTRUP761_P];
    int8_t ginv[SAFE_SNTRUP761_P];
    int8_t r[SAFE_SNTRUP761_P];
    volatile const int8_t *vf = (volatile const int8_t *)f;
    volatile const int8_t *vg = (volatile const int8_t *)ginv;
    volatile const int8_t *vr = (volatile const int8_t *)r;
    size_t non_zero = 0U;
    size_t i;

    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        f[i]    = ((i % 3U) == 0U) ? 1 : -1;
        ginv[i] = ((i % 2U) == 0U) ? -1 : 1;
        r[i]    = 1;
    }
    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        if (vf[i] != 0 || vg[i] != 0 || vr[i] != 0) {
            non_zero++;
        }
    }
    CHECK(non_zero == SAFE_SNTRUP761_P, "secret polynomials populated before wipe");

    safe_sntrup761_wipe_secret_workspace(f, ginv, r, 4096U);
    SAFE_PQC_OPAQUE_PTR(f);
    SAFE_PQC_OPAQUE_PTR(ginv);
    SAFE_PQC_OPAQUE_PTR(r);

    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        CHECK(vf[i] == 0 && vg[i] == 0 && vr[i] == 0,
              "secret polynomials (f, ginv, r) zeroized to 0");
    }
}

int main(void) {
    test_divmod_u14_exhaustive_and_multimillion();
    test_codec_roundtrip_and_malformed_wire_parity();
    test_secret_workspace_zeroization();
    printf("PASS: safe_sntrup761 (31-modulus divmod_u14 3M+ checks, Rq/Rounded valid & 0xFF..FF wire parity, zeroize)\n");
    return 0;
}
