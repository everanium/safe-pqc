/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division, zero-floating-point, and table-free surgical
 * replacements for SDitH (Regular Syndrome Decoding + VOLE-in-the-Head).
 */

#include "safe_sdith.h"
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__AES__) && defined(__SSE4_1__) && \
    !defined(__AVX512F__) && !defined(__AVX512VL__)
#define SAFE_SDITH_HAVE_X86_AESNI 1
#include <emmintrin.h>
#include <smmintrin.h>
#include <tmmintrin.h>
#include <wmmintrin.h>
#endif

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__aarch64__) && \
    (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
#define SAFE_SDITH_HAVE_ARM64_AESE 1
#include <arm_neon.h>
#endif

/* =========================================================================
 * Endian-Invariant Little-Endian Load/Store Helpers
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t safe_sdith_load_le32(const uint8_t p[4]) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

SAFE_PQC_INLINE uint64_t safe_sdith_load_le64(const uint8_t p[8]) {
    return ((uint64_t)p[0]) |
           ((uint64_t)p[1] << 8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

SAFE_PQC_INLINE void safe_sdith_store_le64(uint8_t p[8], uint64_t v) {
    p[0] = (uint8_t)(v);
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
}

SAFE_PQC_INLINE uint64_t safe_sdith_ror64(uint64_t x, unsigned s) {
    return (x >> s) | (x << (64U - s));
}

/* =========================================================================
 * Block 1: Precomputed SplitRank Certified Floor Reciprocals & Integer Math
 * ========================================================================= */

typedef struct {
    uint32_t recip;
    uint8_t shift;
} safe_sdith_recip_entry_t;

#define SDITH_RE(d) { SAFE_PQC_RECIP32_MUL(d), (uint8_t)SAFE_PQC_RECIP32_SHIFT(d) }
#define SDITH_RE8(b) \
    SDITH_RE((b) + 0U), SDITH_RE((b) + 1U), SDITH_RE((b) + 2U), SDITH_RE((b) + 3U), \
    SDITH_RE((b) + 4U), SDITH_RE((b) + 5U), SDITH_RE((b) + 6U), SDITH_RE((b) + 7U)
#define SDITH_RE32(b) \
    SDITH_RE8((b) + 0U), SDITH_RE8((b) + 8U), SDITH_RE8((b) + 16U), SDITH_RE8((b) + 24U)

/*
 * Certified SplitRank single-correction floor reciprocals for every public
 * divisor d in [2..256], covering all MUX arities (2..32), RSD weights
 * (56, 73, 104), security bit widths (128, 192, 256), and RSD interval
 * widths (185, 191, 252) in O(1) without runtime reciprocal setup.
 */
static const safe_sdith_recip_entry_t safe_sdith_recip32_tab[257] = {
    { 0U, 0U },
    { 0U, 0U },
    SDITH_RE(2U),  SDITH_RE(3U),  SDITH_RE(4U),  SDITH_RE(5U),  SDITH_RE(6U),  SDITH_RE(7U),
    SDITH_RE8(8U),
    SDITH_RE8(16U),
    SDITH_RE8(24U),
    SDITH_RE32(32U),
    SDITH_RE32(64U),
    SDITH_RE32(96U),
    SDITH_RE32(128U),
    SDITH_RE32(160U),
    SDITH_RE32(192U),
    SDITH_RE32(224U),
    SDITH_RE(256U)
};

#undef SDITH_RE32
#undef SDITH_RE8
#undef SDITH_RE

void safe_sdith_div_rem_u32_ct(
    uint32_t *q,
    uint32_t *r,
    uint32_t secret_n,
    uint32_t public_d
) {
    uint32_t qv = 0U;
    uint32_t rv = 0U;

    if (public_d == 0U) {
        if (q != NULL) {
            *q = 0U;
        }
        if (r != NULL) {
            *r = 0U;
        }
        return;
    }

    if (public_d == 1U) {
        qv = secret_n;
        rv = 0U;
    } else if (public_d <= 256U) {
        const safe_sdith_recip_entry_t rc = safe_sdith_recip32_tab[public_d];
        uint32_t hi = (uint32_t)(((uint64_t)secret_n * (uint64_t)rc.recip) >> 32);
        uint32_t q_hat = hi >> rc.shift;
        uint32_t rem = secret_n - q_hat * public_d;
        uint32_t corr = safe_pqc_ct_le_u32(public_d, rem);
        qv = q_hat + (corr & UINT32_C(1));
        rv = rem - (public_d & corr);
    } else {
        uint64_t q64 = 0U;
        uint64_t r64 = 0U;
        safe_pqc_ct_divmod64((uint64_t)secret_n, (uint64_t)public_d, &q64, &r64);
        qv = (uint32_t)q64;
        rv = (uint32_t)r64;
    }

    if (q != NULL) {
        *q = qv;
    }
    if (r != NULL) {
        *r = rv;
    }
}

static void safe_sdith_divmod_u64_public(
    uint64_t num,
    uint64_t pub_den,
    uint64_t *q_out,
    uint64_t *r_out
) {
    if (pub_den == 0U) {
        *q_out = 0U;
        *r_out = 0U;
        return;
    }
    if (num <= (uint64_t)UINT32_MAX && pub_den <= 256U) {
        uint32_t q32 = 0U;
        uint32_t r32 = 0U;
        safe_sdith_div_rem_u32_ct(&q32, &r32, (uint32_t)num, (uint32_t)pub_den);
        *q_out = (uint64_t)q32;
        *r_out = (uint64_t)r32;
        return;
    }
    safe_pqc_ct_divmod64(num, pub_den, q_out, r_out);
}

uint64_t safe_sdith_compute_rsd_codim_nodiv(uint64_t rsd_n, uint64_t rsd_w) {
    /*
     * Q12.52 representation of IEEE-754 double constant 6.64385618977
     * (log2(100.0)), equal to 29921275955679564 * 2^-52.
     */
    const uint64_t log2_inv_density_q52 = UINT64_C(29921275955679564);
    uint64_t nsw = 0U;
    uint64_t rem = 0U;
    unsigned lz;
    unsigned k;
    uint64_t f;
    uint64_t frac = 0U;
    unsigned b;
    uint64_t log2_q52;
    uint64_t p_hi;
    uint64_t p_lo;
    uint64_t carry;
    uint64_t min_codim;

    if (rsd_w == 0U || rsd_n < rsd_w) {
        return 0U;
    }

    safe_sdith_divmod_u64_public(rsd_n, rsd_w, &nsw, &rem);
    (void)rem;
    if (nsw == 0U) {
        return 0U;
    }

    lz = safe_pqc_ct_clz64(nsw);
    k = 63U - lz;
    f = (k <= 62U) ? (nsw << (62U - k)) : (nsw >> 1);

    /* 52-bit binary squaring fractional logarithm in Q2.62 fixed-point. */
    for (b = 0U; b < 52U; b++) {
        uint64_t hi;
        uint64_t lo;
        uint64_t sq;
        uint64_t ge2;
        safe_pqc_mul64_u128(f, f, &hi, &lo);
        sq = (hi << 2) | (lo >> 62);
        ge2 = (sq >> 63) & UINT64_C(1);
        frac = (frac << 1) | ge2;
        f = safe_pqc_ct_select_u64(UINT64_C(0) - ge2, sq >> 1, sq);
    }

    /* Round 53rd fractional bit to nearest to match IEEE-754 log2(nsw). */
    {
        uint64_t hi;
        uint64_t lo;
        uint64_t sq;
        safe_pqc_mul64_u128(f, f, &hi, &lo);
        sq = (hi << 2) | (lo >> 62);
        frac += (sq >> 63) & UINT64_C(1);
    }

    log2_q52 = ((uint64_t)k << 52) + frac;
    safe_pqc_mul64_u128(rsd_w, log2_q52, &p_hi, &p_lo);
    p_lo = safe_pqc_add64_carry(p_lo, log2_inv_density_q52, UINT64_C(0), &carry);
    p_hi += carry;

    min_codim = (p_hi << 12) | (p_lo >> 52);
    if ((p_lo & ((UINT64_C(1) << 52) - UINT64_C(1))) != UINT64_C(0)) {
        min_codim += UINT64_C(1);
    }

    return (min_codim + UINT64_C(7)) & ~UINT64_C(7);
}

void safe_sdith_compute_rsd_codim_slice_nodiv(
    uint64_t *rsd_codim_limbs,
    uint64_t *rsd_codim_slice,
    uint64_t lambda_bits,
    uint64_t rsd_codim
) {
    uint64_t prng_blk_bytes = (lambda_bits == 128U) ? 16U : 32U;
    uint64_t rsd_codim_bytes = (rsd_codim + 7U) >> 3;
    uint64_t limbs = 0U;
    uint64_t rem = 0U;
    uint64_t prng_blks;

    if (lambda_bits == 128U) {
        limbs = (rsd_codim + 127U) >> 7;
    } else if (lambda_bits == 256U) {
        limbs = (rsd_codim + 255U) >> 8;
    } else if (lambda_bits != 0U) {
        safe_sdith_divmod_u64_public(rsd_codim + lambda_bits - 1U, lambda_bits, &limbs, &rem);
        (void)rem;
    }

    prng_blks = (prng_blk_bytes == 16U)
                    ? ((rsd_codim_bytes + 15U) >> 4)
                    : ((rsd_codim_bytes + 31U) >> 5);

    if (rsd_codim_limbs != NULL) {
        *rsd_codim_limbs = limbs;
    }
    if (rsd_codim_slice != NULL) {
        *rsd_codim_slice = prng_blks * prng_blk_bytes;
    }
}

uint64_t safe_sdith_ceil_div_arity_nodiv(uint64_t num, uint64_t arity) {
    uint64_t q = 0U;
    uint64_t r = 0U;
    if (num == 0U || arity == 0U) {
        return 0U;
    }
    safe_sdith_divmod_u64_public(num + arity - 1U, arity, &q, &r);
    (void)r;
    return q;
}

uint64_t safe_sdith_mask_lt_u64_ct(uint64_t secret_a, uint64_t secret_b) {
    return safe_pqc_ct_lt_u64(secret_a, secret_b);
}

uint64_t safe_sdith_mask_eq_u64_ct(uint64_t secret_a, uint64_t secret_b) {
    return safe_pqc_ct_eq_u64(secret_a, secret_b);
}

void safe_sdith_bitvec_xor_masked_ct(
    uint8_t *res,
    size_t bytelen,
    const uint8_t *secret_b,
    uint64_t secret_mask
) {
    uint8_t m8 = (uint8_t)(SAFE_PQC_BARRIER_U64(secret_mask) & UINT64_C(0xFF));
    size_t i;
    for (i = 0U; i < bytelen; i++) {
        res[i] = (uint8_t)(res[i] ^ (secret_b[i] & m8));
    }
}

void safe_sdith_bitvec_xorbit_ct(
    uint8_t *res,
    size_t bytelen,
    uint64_t secret_bitpos,
    uint64_t secret_mask
) {
    uint64_t target_byte = secret_bitpos >> 3;
    uint32_t bit32 = safe_pqc_ct_shl32(UINT32_C(1), (uint32_t)(secret_bitpos & UINT64_C(7)));
    uint8_t bit_masked = (uint8_t)(bit32 & (uint32_t)(SAFE_PQC_BARRIER_U64(secret_mask) & UINT64_C(0xFF)));
    size_t i;
    for (i = 0U; i < bytelen; i++) {
        uint8_t eq = (uint8_t)(safe_pqc_ct_eq_u64((uint64_t)i, target_byte) & UINT64_C(0xFF));
        res[i] = (uint8_t)(res[i] ^ (bit_masked & eq));
    }
}

void safe_sdith_bitvec_xoru32_ct(
    uint8_t *res,
    size_t bytelen,
    uint64_t public_bitpos,
    uint64_t public_nbits,
    uint32_t secret_value
) {
    size_t first_byte = (size_t)(public_bitpos >> 3);
    unsigned shift = (unsigned)(public_bitpos & UINT64_C(7));
    size_t nbytes = (size_t)((shift + public_nbits + 7U) >> 3);
    uint32_t field_mask = (public_nbits >= 32U)
                              ? UINT32_C(0xFFFFFFFF)
                              : ((UINT32_C(1) << (unsigned)public_nbits) - UINT32_C(1));
    uint64_t shifted = ((uint64_t)(secret_value & field_mask)) << shift;
    size_t k;

    if (public_nbits == 0U || first_byte + nbytes > bytelen) {
        return;
    }
    for (k = 0U; k < nbytes; k++) {
        res[first_byte + k] = (uint8_t)(res[first_byte + k] ^ (uint8_t)(shifted >> (8U * k)));
    }
}

/* =========================================================================
 * Block 2: 64-Bit Algebraic Tower-Field Bitsliced AES-128 & Rijndael-256
 * ========================================================================= */

SAFE_PQC_INLINE void safe_sdith_gf16_mul_bs(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
    uint64_t b0, uint64_t b1, uint64_t b2, uint64_t b3,
    uint64_t *r0, uint64_t *r1, uint64_t *r2, uint64_t *r3
) {
    /* Multiplication in GF(2)[z] / (z^4 + z + 1). */
    uint64_t p0 = a0 & b0;
    uint64_t p1 = (a0 & b1) ^ (a1 & b0);
    uint64_t p2 = (a0 & b2) ^ (a1 & b1) ^ (a2 & b0);
    uint64_t p3 = (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0);
    uint64_t p4 = (a1 & b3) ^ (a2 & b2) ^ (a3 & b1);
    uint64_t p5 = (a2 & b3) ^ (a3 & b2);
    uint64_t p6 = a3 & b3;

    *r0 = p0 ^ p4;
    *r1 = p1 ^ p4 ^ p5;
    *r2 = p2 ^ p5 ^ p6;
    *r3 = p3 ^ p6;
}

/*
 * Evaluates 64 parallel AES S-boxes in constant time with zero lookup tables
 * via isomorphism to GF((2^4)^2) = GF(16)[Y] / (Y^2 + Y + z^3) over
 * GF(16) = GF(2)[z] / (z^4 + z + 1) followed by the FIPS-197 affine transform.
 * q[0] holds bit 0 (LSB) and q[7] holds bit 7 (MSB) across all 64 byte lanes.
 */
static void safe_sdith_sbox_bs64(uint64_t q[8]) {
    /* Isomorphism GF(2^8) polynomial basis -> GF((2^4)^2) tower basis. */
    uint64_t q57 = q[5] ^ q[7];
    uint64_t q34 = q[3] ^ q[4];
    uint64_t al0 = q[0] ^ q57;
    uint64_t al1 = q[2];
    uint64_t al2 = q[2] ^ q34 ^ q[5] ^ q[6] ^ q[7];
    uint64_t al3 = q34;

    uint64_t ah0 = q[4] ^ q[5] ^ q[6];
    uint64_t ah1 = q[1] ^ q[4] ^ q[6] ^ q[7];
    uint64_t ah2 = q[2] ^ q[3] ^ q57;
    uint64_t ah3 = q57;

    /* Square al^2 and ah^2 in GF(16), multiply ah^2 by z^3 = 8, and ah * al. */
    uint64_t al2_0 = al0 ^ al2;
    uint64_t al2_1 = al2;
    uint64_t al2_2 = al1 ^ al3;
    uint64_t al2_3 = al3;

    uint64_t ah2_0 = ah0 ^ ah2;
    uint64_t ah2_1 = ah2;
    uint64_t ah2_2 = ah1 ^ ah3;
    uint64_t ah2_3 = ah3;

    /* Multiply ah^2 by z^3 in GF(2)[z] / (z^4 + z + 1):
     * (a0 + a1*z + a2*z^2 + a3*z^3) * z^3
     * = a0*z^3 + a1*(z + 1) + a2*(z^2 + z) + a3*(z^3 + z^2).
     */
    uint64_t lam_0 = ah2_1;
    uint64_t lam_1 = ah2_1 ^ ah2_2;
    uint64_t lam_2 = ah2_2 ^ ah2_3;
    uint64_t lam_3 = ah2_0 ^ ah2_3;

    uint64_t m0, m1, m2, m3;
    safe_sdith_gf16_mul_bs(ah0, ah1, ah2, ah3, al0, al1, al2, al3, &m0, &m1, &m2, &m3);

    /* Norm d = ah^2 * z^3 + ah * al + al^2 in GF(16). */
    uint64_t d0 = lam_0 ^ m0 ^ al2_0;
    uint64_t d1 = lam_1 ^ m1 ^ al2_1;
    uint64_t d2 = lam_2 ^ m2 ^ al2_2;
    uint64_t d3 = lam_3 ^ m3 ^ al2_3;

    /* Direct degree-3 algebraic normal form of d^-1 = d^14 in GF(16). */
    uint64_t d01 = d0 & d1;
    uint64_t d02 = d0 & d2;
    uint64_t d03 = d0 & d3;
    uint64_t d12 = d1 & d2;
    uint64_t d13 = d1 & d3;
    uint64_t d23 = d2 & d3;
    uint64_t d123 = d12 & d3;

    uint64_t di0 = d0 ^ d1 ^ d2 ^ d02 ^ d12 ^ (d0 & d12) ^ d3 ^ d123;
    uint64_t di1 = d01 ^ d02 ^ d12 ^ d3 ^ d13 ^ (d01 & d3);
    uint64_t di2 = d01 ^ d2 ^ d02 ^ d3 ^ d03 ^ (d02 & d3);
    uint64_t di3 = d1 ^ d2 ^ d3 ^ d03 ^ d13 ^ d23 ^ d123;

    /* Inverse in GF((2^4)^2): rh = ah * di, rl = (ah ^ al) * di. */
    uint64_t ti0, ti1, ti2, ti3, ti4, ti5, ti6, ti7;
    safe_sdith_gf16_mul_bs(
        ah0 ^ al0, ah1 ^ al1, ah2 ^ al2, ah3 ^ al3,
        di0, di1, di2, di3,
        &ti0, &ti1, &ti2, &ti3
    );
    safe_sdith_gf16_mul_bs(
        ah0, ah1, ah2, ah3,
        di0, di1, di2, di3,
        &ti4, &ti5, &ti6, &ti7
    );

    /* Inverse isomorphism fused with FIPS-197 affine transform (^ 0x63). */
    q[0] = ~(ti0 ^ ti2 ^ ti6);
    q[1] = ~(ti0 ^ ti1 ^ ti2 ^ ti3 ^ ti4 ^ ti5);
    q[2] = ti0 ^ ti3 ^ ti5 ^ ti6;
    q[3] = ti0 ^ ti2 ^ ti5;
    q[4] = ti0 ^ ti1 ^ ti3 ^ ti4 ^ ti5;
    q[5] = ~(ti1 ^ ti2 ^ ti3 ^ ti5 ^ ti6 ^ ti7);
    q[6] = ~(ti4 ^ ti6 ^ ti7);
    q[7] = ti1 ^ ti2;
}

/* Constant-time table-free 4-byte SubWord via bitsliced S-box. */
static void safe_sdith_subword_ct(uint8_t w[4]) {
    uint64_t q[8];
    unsigned b;

    for (b = 0U; b < 8U; b++) {
        q[b] = ((uint64_t)(((uint32_t)w[0] >> b) & 1U) << 0) |
               ((uint64_t)(((uint32_t)w[1] >> b) & 1U) << 1) |
               ((uint64_t)(((uint32_t)w[2] >> b) & 1U) << 2) |
               ((uint64_t)(((uint32_t)w[3] >> b) & 1U) << 3);
    }

    safe_sdith_sbox_bs64(q);

    {
        uint8_t v0 = 0U, v1 = 0U, v2 = 0U, v3 = 0U;
        for (b = 0U; b < 8U; b++) {
            uint64_t qb = q[b];
            v0 = (uint8_t)(v0 | (((qb >> 0) & UINT64_C(1)) << b));
            v1 = (uint8_t)(v1 | (((qb >> 1) & UINT64_C(1)) << b));
            v2 = (uint8_t)(v2 | (((qb >> 2) & UINT64_C(1)) << b));
            v3 = (uint8_t)(v3 | (((qb >> 3) & UINT64_C(1)) << b));
            q[b] = SAFE_PQC_BARRIER_U64(UINT64_C(0));
        }
        w[0] = v0;
        w[1] = v1;
        w[2] = v2;
        w[3] = v3;
    }
}

/*
 * Row-major MixColumns across all 16 columns (4 AES-128 blocks or 2
 * Rijndael-256 blocks) packed in 16-bit row fields [0..15, 16..31, 32..47, 48..63].
 */
static void safe_sdith_mixcolumns_bs64(uint64_t q[8]) {
    uint64_t sum123[8];
    uint64_t d[8];
    unsigned b;

    for (b = 0U; b < 8U; b++) {
        uint64_t v = q[b];
        uint64_t v1 = safe_sdith_ror64(v, 16U);
        uint64_t v2 = safe_sdith_ror64(v, 32U);
        uint64_t v3 = safe_sdith_ror64(v, 48U);
        d[b] = v ^ v1;
        sum123[b] = v1 ^ v2 ^ v3;
    }

    q[0] = d[7] ^ sum123[0];
    q[1] = d[0] ^ d[7] ^ sum123[1];
    q[2] = d[1] ^ sum123[2];
    q[3] = d[2] ^ d[7] ^ sum123[3];
    q[4] = d[3] ^ d[7] ^ sum123[4];
    q[5] = d[4] ^ sum123[5];
    q[6] = d[5] ^ sum123[6];
    q[7] = d[6] ^ sum123[7];

    safe_pqc_zeroize(sum123, sizeof(sum123));
    safe_pqc_zeroize(d, sizeof(d));
}

static void safe_sdith_aes128_shiftrows_bs64(uint64_t q[8]) {
    unsigned b;
    for (b = 0U; b < 8U; b++) {
        uint64_t v = q[b];
        uint64_t r0 = v & UINT64_C(0xFFFF);
        uint64_t r1 = (v >> 16) & UINT64_C(0xFFFF);
        uint64_t r2 = (v >> 32) & UINT64_C(0xFFFF);
        uint64_t r3 = (v >> 48) & UINT64_C(0xFFFF);

        r1 = ((r1 >> 1) & UINT64_C(0x7777)) | ((r1 & UINT64_C(0x1111)) << 3);
        r2 = ((r2 >> 2) & UINT64_C(0x3333)) | ((r2 & UINT64_C(0x3333)) << 2);
        r3 = ((r3 >> 3) & UINT64_C(0x1111)) | ((r3 & UINT64_C(0x7777)) << 1);

        q[b] = r0 | (r1 << 16) | (r2 << 32) | (r3 << 48);
    }
}

static void safe_sdith_rij256_shiftrows_bs64(uint64_t q[8]) {
    unsigned b;
    for (b = 0U; b < 8U; b++) {
        uint64_t v = q[b];
        uint64_t r0 = v & UINT64_C(0xFFFF);
        uint64_t r1 = (v >> 16) & UINT64_C(0xFFFF);
        uint64_t r2 = (v >> 32) & UINT64_C(0xFFFF);
        uint64_t r3 = (v >> 48) & UINT64_C(0xFFFF);

        r1 = ((r1 >> 1) & UINT64_C(0x7F7F)) | ((r1 & UINT64_C(0x0101)) << 7);
        r2 = ((r2 >> 3) & UINT64_C(0x1F1F)) | ((r2 & UINT64_C(0x0707)) << 5);
        r3 = ((r3 >> 4) & UINT64_C(0x0F0F)) | ((r3 & UINT64_C(0x0F0F)) << 4);

        q[b] = r0 | (r1 << 16) | (r2 << 32) | (r3 << 48);
    }
}

static void safe_sdith_aes128_expand_rk_bytes(uint8_t rk[11U * 16U], const uint8_t key[16]) {
    uint8_t rc = 0x01U;
    unsigned r;
    unsigned c;

    memcpy(rk, key, 16U);
    for (r = 1U; r <= 10U; r++) {
        const uint8_t *prev = rk + 16U * (r - 1U);
        uint8_t *cur = rk + 16U * r;
        uint8_t t[4];
        uint8_t hi_msb;
        t[0] = prev[13];
        t[1] = prev[14];
        t[2] = prev[15];
        t[3] = prev[12];
        safe_sdith_subword_ct(t);
        t[0] = (uint8_t)(t[0] ^ rc);

        hi_msb = (uint8_t)(rc >> 7);
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));

        for (c = 0U; c < 4U; c++) {
            cur[c] = (uint8_t)(prev[c] ^ t[c]);
        }
        for (c = 4U; c < 16U; c++) {
            cur[c] = (uint8_t)(prev[c] ^ cur[c - 4U]);
        }
        safe_pqc_zeroize(t, sizeof(t));
    }
}

static void safe_sdith_rij256_expand_rk_bytes(uint8_t rk[15U * 32U], const uint8_t key[32]) {
    uint8_t rc = 0x01U;
    unsigned r;
    unsigned c;

    memcpy(rk, key, 32U);
    for (r = 1U; r <= 14U; r++) {
        const uint8_t *prev = rk + 32U * (r - 1U);
        uint8_t *cur = rk + 32U * r;
        uint8_t t[4];
        uint8_t hi_msb;

        t[0] = prev[29];
        t[1] = prev[30];
        t[2] = prev[31];
        t[3] = prev[28];
        safe_sdith_subword_ct(t);
        t[0] = (uint8_t)(t[0] ^ rc);

        hi_msb = (uint8_t)(rc >> 7);
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));

        for (c = 0U; c < 4U; c++) {
            cur[c] = (uint8_t)(prev[c] ^ t[c]);
        }
        for (c = 4U; c < 16U; c++) {
            cur[c] = (uint8_t)(prev[c] ^ cur[c - 4U]);
        }

        t[0] = cur[12];
        t[1] = cur[13];
        t[2] = cur[14];
        t[3] = cur[15];
        safe_sdith_subword_ct(t);

        for (c = 0U; c < 4U; c++) {
            cur[16U + c] = (uint8_t)(prev[16U + c] ^ t[c]);
        }
        for (c = 20U; c < 32U; c++) {
            cur[c] = (uint8_t)(prev[c] ^ cur[c - 4U]);
        }
        safe_pqc_zeroize(t, sizeof(t));
    }
}

static void safe_sdith_aes128_pack_rk_bs64(uint64_t rk_bs[11U * 8U], const uint8_t rk[11U * 16U]) {
    unsigned r;
    unsigned b;
    unsigned row;
    unsigned col;

    for (r = 0U; r < 11U; r++) {
        for (b = 0U; b < 8U; b++) {
            uint64_t word = 0U;
            for (row = 0U; row < 4U; row++) {
                uint64_t nib = 0U;
                for (col = 0U; col < 4U; col++) {
                    uint8_t byte_v = rk[16U * r + 4U * col + row];
                    nib |= (uint64_t)(((uint32_t)byte_v >> b) & 1U) << col;
                }
                nib |= nib << 4;
                nib |= nib << 8;
                word |= nib << (16U * row);
            }
            rk_bs[8U * r + b] = word;
        }
    }
}

static void safe_sdith_rij256_pack_rk_bs64(uint64_t rk_bs[15U * 8U], const uint8_t rk[15U * 32U]) {
    unsigned r;
    unsigned b;
    unsigned row;
    unsigned col;

    for (r = 0U; r < 15U; r++) {
        for (b = 0U; b < 8U; b++) {
            uint64_t word = 0U;
            for (row = 0U; row < 4U; row++) {
                uint64_t byt = 0U;
                for (col = 0U; col < 8U; col++) {
                    uint8_t byte_v = rk[32U * r + 4U * col + row];
                    byt |= (uint64_t)(((uint32_t)byte_v >> b) & 1U) << col;
                }
                byt |= byt << 8;
                word |= byt << (16U * row);
            }
            rk_bs[8U * r + b] = word;
        }
    }
}

static void safe_sdith_aes128_blocks4_bs64(
    uint8_t out64[64],
    const uint8_t in64[64],
    const uint64_t rk_bs[11U * 8U]
) {
    uint64_t q[8];
    unsigned b;
    unsigned blk;
    unsigned row;
    unsigned col;
    unsigned r;

    for (b = 0U; b < 8U; b++) {
        uint64_t word = 0U;
        for (blk = 0U; blk < 4U; blk++) {
            for (col = 0U; col < 4U; col++) {
                for (row = 0U; row < 4U; row++) {
                    uint8_t byte_v = in64[16U * blk + 4U * col + row];
                    uint64_t bit = (uint64_t)(((uint32_t)byte_v >> b) & 1U);
                    word |= bit << (16U * row + 4U * blk + col);
                }
            }
        }
        q[b] = word ^ rk_bs[b];
    }

    for (r = 1U; r < 10U; r++) {
        safe_sdith_sbox_bs64(q);
        safe_sdith_aes128_shiftrows_bs64(q);
        safe_sdith_mixcolumns_bs64(q);
        for (b = 0U; b < 8U; b++) {
            q[b] ^= rk_bs[8U * r + b];
        }
    }

    safe_sdith_sbox_bs64(q);
    safe_sdith_aes128_shiftrows_bs64(q);
    for (b = 0U; b < 8U; b++) {
        q[b] ^= rk_bs[8U * 10U + b];
    }

    memset(out64, 0, 64U);
    for (blk = 0U; blk < 4U; blk++) {
        for (col = 0U; col < 4U; col++) {
            for (row = 0U; row < 4U; row++) {
                unsigned pos = 16U * row + 4U * blk + col;
                uint8_t byte_v = 0U;
                for (b = 0U; b < 8U; b++) {
                    byte_v = (uint8_t)(byte_v | (((q[b] >> pos) & UINT64_C(1)) << b));
                }
                out64[16U * blk + 4U * col + row] = byte_v;
            }
        }
    }

    safe_pqc_zeroize(q, sizeof(q));
}

static void safe_sdith_rij256_blocks2_bs64(
    uint8_t out64[64],
    const uint8_t in64[64],
    const uint64_t rk_bs[15U * 8U]
) {
    uint64_t q[8];
    unsigned b;
    unsigned blk;
    unsigned row;
    unsigned col;
    unsigned r;

    for (b = 0U; b < 8U; b++) {
        uint64_t word = 0U;
        for (blk = 0U; blk < 2U; blk++) {
            for (col = 0U; col < 8U; col++) {
                for (row = 0U; row < 4U; row++) {
                    uint8_t byte_v = in64[32U * blk + 4U * col + row];
                    uint64_t bit = (uint64_t)(((uint32_t)byte_v >> b) & 1U);
                    word |= bit << (16U * row + 8U * blk + col);
                }
            }
        }
        q[b] = word ^ rk_bs[b];
    }

    for (r = 1U; r < 14U; r++) {
        safe_sdith_sbox_bs64(q);
        safe_sdith_rij256_shiftrows_bs64(q);
        safe_sdith_mixcolumns_bs64(q);
        for (b = 0U; b < 8U; b++) {
            q[b] ^= rk_bs[8U * r + b];
        }
    }

    safe_sdith_sbox_bs64(q);
    safe_sdith_rij256_shiftrows_bs64(q);
    for (b = 0U; b < 8U; b++) {
        q[b] ^= rk_bs[8U * 14U + b];
    }

    memset(out64, 0, 64U);
    for (blk = 0U; blk < 2U; blk++) {
        for (col = 0U; col < 8U; col++) {
            for (row = 0U; row < 4U; row++) {
                unsigned pos = 16U * row + 8U * blk + col;
                uint8_t byte_v = 0U;
                for (b = 0U; b < 8U; b++) {
                    byte_v = (uint8_t)(byte_v | (((q[b] >> pos) & UINT64_C(1)) << b));
                }
                out64[32U * blk + 4U * col + row] = byte_v;
            }
        }
    }

    safe_pqc_zeroize(q, sizeof(q));
}

static void safe_sdith_aes128_ctr_from_bs_rk(
    uint8_t *out,
    size_t nblocks,
    const uint64_t rk_bs[11U * 8U],
    const uint8_t ctr_le128[16]
) {
    uint8_t pt64[64];
    uint8_t ct64[64];
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le128);
    size_t idx = 0U;

    while (idx < nblocks) {
        size_t chunk = (nblocks - idx >= 4U) ? 4U : (nblocks - idx);
        size_t k;
        for (k = 0U; k < 4U; k++) {
            safe_sdith_store_le64(pt64 + 16U * k, ctr0 + (uint64_t)(idx + k));
            memcpy(pt64 + 16U * k + 8U, ctr_le128 + 8U, 8U);
        }
        safe_sdith_aes128_blocks4_bs64(ct64, pt64, rk_bs);
        memcpy(out + 16U * idx, ct64, 16U * chunk);
        idx += chunk;
    }

    safe_pqc_zeroize(pt64, sizeof(pt64));
    safe_pqc_zeroize(ct64, sizeof(ct64));
}

static void safe_sdith_rij256_ctr_from_bs_rk(
    uint8_t *out,
    size_t nblocks,
    const uint64_t rk_bs[15U * 8U],
    const uint8_t ctr_le256[32]
) {
    uint8_t pt64[64];
    uint8_t ct64[64];
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le256);
    size_t idx = 0U;

    while (idx < nblocks) {
        size_t chunk = (nblocks - idx >= 2U) ? 2U : (nblocks - idx);
        size_t k;
        for (k = 0U; k < 2U; k++) {
            safe_sdith_store_le64(pt64 + 32U * k, ctr0 + (uint64_t)(idx + k));
            memcpy(pt64 + 32U * k + 8U, ctr_le256 + 8U, 24U);
        }
        safe_sdith_rij256_blocks2_bs64(ct64, pt64, rk_bs);
        memcpy(out + 32U * idx, ct64, 32U * chunk);
        idx += chunk;
    }

    safe_pqc_zeroize(pt64, sizeof(pt64));
    safe_pqc_zeroize(ct64, sizeof(ct64));
}

void safe_sdith_aes128_ctr_bitslice_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t key128[16],
    const uint8_t ctr_le128[16]
) {
    uint8_t rk[11U * 16U];
    uint64_t rk_bs[11U * 8U];

    if (out == NULL || key128 == NULL || ctr_le128 == NULL || nblocks == 0U) {
        return;
    }

    safe_sdith_aes128_expand_rk_bytes(rk, key128);
    safe_sdith_aes128_pack_rk_bs64(rk_bs, rk);
    safe_pqc_zeroize(rk, sizeof(rk));

    safe_sdith_aes128_ctr_from_bs_rk(out, nblocks, rk_bs, ctr_le128);
    safe_pqc_zeroize(rk_bs, sizeof(rk_bs));
}

void safe_sdith_rijndael256_ctr_bitslice_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t *key,
    size_t key_bytes,
    const uint8_t ctr_le256[32]
) {
    uint8_t key256[32];
    uint8_t rk[15U * 32U];
    uint64_t rk_bs[15U * 8U];

    if (out == NULL || key == NULL || ctr_le256 == NULL || nblocks == 0U) {
        return;
    }
    if (key_bytes != 24U && key_bytes != 32U) {
        return;
    }

    memset(key256, 0, sizeof(key256));
    memcpy(key256, key, key_bytes);

    safe_sdith_rij256_expand_rk_bytes(rk, key256);
    safe_pqc_zeroize(key256, sizeof(key256));

    safe_sdith_rij256_pack_rk_bs64(rk_bs, rk);
    safe_pqc_zeroize(rk, sizeof(rk));

    safe_sdith_rij256_ctr_from_bs_rk(out, nblocks, rk_bs, ctr_le256);
    safe_pqc_zeroize(rk_bs, sizeof(rk_bs));
}

/* =========================================================================
 * Guarded Hardware AES-NI / ARMv8 Crypto Extension CTR Fast Paths
 * ========================================================================= */

#if defined(SAFE_SDITH_HAVE_X86_AESNI)

static void safe_sdith_aes128_expand_rk_hw(__m128i rk[11], const uint8_t key[16]) {
    const __m128i rot_bcast = _mm_set1_epi32(0x0C0F0E0D);
    __m128i k = _mm_loadu_si128((const __m128i *)(const void *)key);
    uint8_t rc = 0x01U;
    unsigned r;

    rk[0] = k;
    for (r = 1U; r <= 10U; r++) {
        __m128i g = _mm_aesenclast_si128(_mm_shuffle_epi8(k, rot_bcast), _mm_set1_epi32((int)rc));
        uint8_t hi_msb = (uint8_t)(rc >> 7);
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));
        k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
        k = _mm_xor_si128(k, _mm_slli_si128(k, 8));
        k = _mm_xor_si128(k, g);
        rk[r] = k;
    }
}

static void safe_sdith_rij256_expand_rk_hw(__m128i rkL[15], __m128i rkH[15], const uint8_t key[32]) {
    const __m128i rot_bcast = _mm_set1_epi32(0x0C0F0E0D);
    const __m128i w3_bcast  = _mm_set1_epi32(0x0F0E0D0C);
    const __m128i zero      = _mm_setzero_si128();
    __m128i lo = _mm_loadu_si128((const __m128i *)(const void *)key);
    __m128i hi = _mm_loadu_si128((const __m128i *)(const void *)(key + 16U));
    uint8_t rc = 0x01U;
    unsigned r;

    rkL[0] = lo;
    rkH[0] = hi;
    for (r = 1U; r <= 14U; r++) {
        __m128i glo = _mm_aesenclast_si128(_mm_shuffle_epi8(hi, rot_bcast), _mm_set1_epi32((int)rc));
        __m128i ghi;
        uint8_t hi_msb = (uint8_t)(rc >> 7);
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));

        lo = _mm_xor_si128(lo, _mm_slli_si128(lo, 4));
        lo = _mm_xor_si128(lo, _mm_slli_si128(lo, 8));
        lo = _mm_xor_si128(lo, glo);

        ghi = _mm_aesenclast_si128(_mm_shuffle_epi8(lo, w3_bcast), zero);
        hi = _mm_xor_si128(hi, _mm_slli_si128(hi, 4));
        hi = _mm_xor_si128(hi, _mm_slli_si128(hi, 8));
        hi = _mm_xor_si128(hi, ghi);

        rkL[r] = lo;
        rkH[r] = hi;
    }
}

static void safe_sdith_aes128_ctr_from_rk_hw(
    uint8_t *out,
    size_t nblocks,
    const __m128i rk[11],
    const uint8_t ctr_le128[16]
) {
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le128);
    uint64_t hi64 = safe_sdith_load_le64(ctr_le128 + 8U);
    unsigned r;
    size_t idx = 0U;

    while (idx + 4U <= nblocks) {
        __m128i b0 = _mm_xor_si128(_mm_set_epi64x((long long)hi64, (long long)(ctr0 + idx + 0U)), rk[0]);
        __m128i b1 = _mm_xor_si128(_mm_set_epi64x((long long)hi64, (long long)(ctr0 + idx + 1U)), rk[0]);
        __m128i b2 = _mm_xor_si128(_mm_set_epi64x((long long)hi64, (long long)(ctr0 + idx + 2U)), rk[0]);
        __m128i b3 = _mm_xor_si128(_mm_set_epi64x((long long)hi64, (long long)(ctr0 + idx + 3U)), rk[0]);
        for (r = 1U; r < 10U; r++) {
            b0 = _mm_aesenc_si128(b0, rk[r]);
            b1 = _mm_aesenc_si128(b1, rk[r]);
            b2 = _mm_aesenc_si128(b2, rk[r]);
            b3 = _mm_aesenc_si128(b3, rk[r]);
        }
        b0 = _mm_aesenclast_si128(b0, rk[10]);
        b1 = _mm_aesenclast_si128(b1, rk[10]);
        b2 = _mm_aesenclast_si128(b2, rk[10]);
        b3 = _mm_aesenclast_si128(b3, rk[10]);
        _mm_storeu_si128((__m128i *)(void *)(out + 16U * (idx + 0U)), b0);
        _mm_storeu_si128((__m128i *)(void *)(out + 16U * (idx + 1U)), b1);
        _mm_storeu_si128((__m128i *)(void *)(out + 16U * (idx + 2U)), b2);
        _mm_storeu_si128((__m128i *)(void *)(out + 16U * (idx + 3U)), b3);
        idx += 4U;
    }

    while (idx < nblocks) {
        __m128i b0 = _mm_xor_si128(_mm_set_epi64x((long long)hi64, (long long)(ctr0 + idx)), rk[0]);
        for (r = 1U; r < 10U; r++) {
            b0 = _mm_aesenc_si128(b0, rk[r]);
        }
        b0 = _mm_aesenclast_si128(b0, rk[10]);
        _mm_storeu_si128((__m128i *)(void *)(out + 16U * idx), b0);
        idx += 1U;
    }
}

static void safe_sdith_rij256_ctr_from_rk_hw(
    uint8_t *out,
    size_t nblocks,
    const __m128i rkL[15],
    const __m128i rkH[15],
    const uint8_t ctr_le256[32]
) {
    const __m128i bmask = _mm_setr_epi8(
        0, -1, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, 0, -1
    );
    const __m128i pmask = _mm_setr_epi8(
        0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3
    );
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le256);
    uint64_t w1 = safe_sdith_load_le64(ctr_le256 + 8U);
    __m128i hi_part = _mm_loadu_si128((const __m128i *)(const void *)(ctr_le256 + 16U));
    unsigned r;
    size_t idx;

    for (idx = 0U; idx < nblocks; idx++) {
        __m128i L = _mm_xor_si128(_mm_set_epi64x((long long)w1, (long long)(ctr0 + idx)), rkL[0]);
        __m128i H = _mm_xor_si128(hi_part, rkH[0]);
        for (r = 1U; r < 14U; r++) {
            __m128i tL = _mm_blendv_epi8(L, H, bmask);
            __m128i tH = _mm_blendv_epi8(H, L, bmask);
            L = _mm_aesenc_si128(_mm_shuffle_epi8(tL, pmask), rkL[r]);
            H = _mm_aesenc_si128(_mm_shuffle_epi8(tH, pmask), rkH[r]);
        }
        {
            __m128i tL = _mm_blendv_epi8(L, H, bmask);
            __m128i tH = _mm_blendv_epi8(H, L, bmask);
            L = _mm_aesenclast_si128(_mm_shuffle_epi8(tL, pmask), rkL[14]);
            H = _mm_aesenclast_si128(_mm_shuffle_epi8(tH, pmask), rkH[14]);
        }
        _mm_storeu_si128((__m128i *)(void *)(out + 32U * idx), L);
        _mm_storeu_si128((__m128i *)(void *)(out + 32U * idx + 16U), H);
    }
}

#elif defined(SAFE_SDITH_HAVE_ARM64_AESE)

static void safe_sdith_aes128_expand_rk_hw(uint8x16_t rk[11], const uint8_t key[16]) {
    static const uint8_t rot_idx[16] = { 13,14,15,12, 13,14,15,12, 13,14,15,12, 13,14,15,12 };
    uint8x16_t vrot = vld1q_u8(rot_idx);
    uint8x16_t zero = vdupq_n_u8(0U);
    uint8x16_t k = vld1q_u8(key);
    uint8_t rc = 0x01U;
    unsigned r;

    rk[0] = k;
    for (r = 1U; r <= 10U; r++) {
        uint8_t rc_blk[16] = { 0 };
        uint8x16_t g;
        uint8_t hi_msb = (uint8_t)(rc >> 7);
        rc_blk[0] = rc; rc_blk[4] = rc; rc_blk[8] = rc; rc_blk[12] = rc;
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));

        g = veorq_u8(vaeseq_u8(vqtbl1q_u8(k, vrot), zero), vld1q_u8(rc_blk));
        k = veorq_u8(k, vextq_u8(zero, k, 12));
        k = veorq_u8(k, vextq_u8(zero, k, 8));
        k = veorq_u8(k, g);
        rk[r] = k;
    }
}

static void safe_sdith_rij256_expand_rk_hw(uint8x16_t rkL[15], uint8x16_t rkH[15], const uint8_t key[32]) {
    static const uint8_t rot_idx[16] = { 13,14,15,12, 13,14,15,12, 13,14,15,12, 13,14,15,12 };
    static const uint8_t w3_idx[16]  = { 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15 };
    uint8x16_t vrot = vld1q_u8(rot_idx);
    uint8x16_t vw3  = vld1q_u8(w3_idx);
    uint8x16_t zero = vdupq_n_u8(0U);
    uint8x16_t lo = vld1q_u8(key);
    uint8x16_t hi = vld1q_u8(key + 16U);
    uint8_t rc = 0x01U;
    unsigned r;

    rkL[0] = lo;
    rkH[0] = hi;
    for (r = 1U; r <= 14U; r++) {
        uint8_t rc_blk[16] = { 0 };
        uint8x16_t glo;
        uint8x16_t ghi;
        uint8_t hi_msb = (uint8_t)(rc >> 7);
        rc_blk[0] = rc; rc_blk[4] = rc; rc_blk[8] = rc; rc_blk[12] = rc;
        rc = (uint8_t)((rc << 1) ^ (uint8_t)(0x1BU & (0U - (unsigned)hi_msb)));

        glo = veorq_u8(vaeseq_u8(vqtbl1q_u8(hi, vrot), zero), vld1q_u8(rc_blk));
        lo = veorq_u8(lo, vextq_u8(zero, lo, 12));
        lo = veorq_u8(lo, vextq_u8(zero, lo, 8));
        lo = veorq_u8(lo, glo);

        ghi = vaeseq_u8(vqtbl1q_u8(lo, vw3), zero);
        hi = veorq_u8(hi, vextq_u8(zero, hi, 12));
        hi = veorq_u8(hi, vextq_u8(zero, hi, 8));
        hi = veorq_u8(hi, ghi);

        rkL[r] = lo;
        rkH[r] = hi;
    }
}

static void safe_sdith_aes128_ctr_from_rk_hw(
    uint8_t *out,
    size_t nblocks,
    const uint8x16_t rk[11],
    const uint8_t ctr_le128[16]
) {
    uint8_t blk[16];
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le128);
    unsigned r;
    size_t idx;

    memcpy(blk, ctr_le128, 16U);

    for (idx = 0U; idx < nblocks; idx++) {
        uint8x16_t st;
        safe_sdith_store_le64(blk, ctr0 + (uint64_t)idx);
        st = vld1q_u8(blk);
        for (r = 0U; r < 9U; r++) {
            st = vaesmcq_u8(vaeseq_u8(st, rk[r]));
        }
        st = veorq_u8(vaeseq_u8(st, rk[9]), rk[10]);
        vst1q_u8(out + 16U * idx, st);
    }

    safe_pqc_zeroize(blk, sizeof(blk));
}

static void safe_sdith_rij256_ctr_from_rk_hw(
    uint8_t *out,
    size_t nblocks,
    const uint8x16_t rkL[15],
    const uint8x16_t rkH[15],
    const uint8_t ctr_le256[32]
) {
    static const uint8_t idxL_bytes[16] = {
         0, 17, 22, 23,  4,  5, 26, 27,  8,  9, 14, 31, 12, 13, 18, 19
    };
    static const uint8_t idxH_bytes[16] = {
        16,  1,  6,  7, 20, 21, 10, 11, 24, 25, 30, 15, 28, 29,  2,  3
    };
    uint8x16_t idxL = vld1q_u8(idxL_bytes);
    uint8x16_t idxH = vld1q_u8(idxH_bytes);
    uint8x16_t zero = vdupq_n_u8(0U);
    uint8_t blk_lo[16];
    uint8x16_t hi_part = vld1q_u8(ctr_le256 + 16U);
    uint64_t ctr0 = safe_sdith_load_le64(ctr_le256);
    unsigned r;
    size_t idx;

    memcpy(blk_lo, ctr_le256, 16U);

    for (idx = 0U; idx < nblocks; idx++) {
        uint8x16_t L;
        uint8x16_t H;
        uint8x16x2_t pair;
        safe_sdith_store_le64(blk_lo, ctr0 + (uint64_t)idx);
        L = veorq_u8(vld1q_u8(blk_lo), rkL[0]);
        H = veorq_u8(hi_part, rkH[0]);
        for (r = 1U; r < 14U; r++) {
            uint8x16_t sL;
            uint8x16_t sH;
            pair.val[0] = L;
            pair.val[1] = H;
            sL = vqtbl2q_u8(pair, idxL);
            sH = vqtbl2q_u8(pair, idxH);
            L = veorq_u8(vaesmcq_u8(vaeseq_u8(sL, zero)), rkL[r]);
            H = veorq_u8(vaesmcq_u8(vaeseq_u8(sH, zero)), rkH[r]);
        }
        pair.val[0] = L;
        pair.val[1] = H;
        L = veorq_u8(vaeseq_u8(vqtbl2q_u8(pair, idxL), zero), rkL[14]);
        H = veorq_u8(vaeseq_u8(vqtbl2q_u8(pair, idxH), zero), rkH[14]);
        vst1q_u8(out + 32U * idx, L);
        vst1q_u8(out + 32U * idx + 16U, H);
    }

    safe_pqc_zeroize(blk_lo, sizeof(blk_lo));
}

#endif

void safe_sdith_aes128_ctr_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t key128[16],
    const uint8_t ctr_le128[16]
) {
#if defined(SAFE_SDITH_HAVE_X86_AESNI)
    __m128i rk[11];
    if (out == NULL || key128 == NULL || ctr_le128 == NULL || nblocks == 0U) {
        return;
    }
    safe_sdith_aes128_expand_rk_hw(rk, key128);
    safe_sdith_aes128_ctr_from_rk_hw(out, nblocks, rk, ctr_le128);
    safe_pqc_zeroize(rk, sizeof(rk));
#elif defined(SAFE_SDITH_HAVE_ARM64_AESE)
    uint8x16_t rk[11];
    if (out == NULL || key128 == NULL || ctr_le128 == NULL || nblocks == 0U) {
        return;
    }
    safe_sdith_aes128_expand_rk_hw(rk, key128);
    safe_sdith_aes128_ctr_from_rk_hw(out, nblocks, rk, ctr_le128);
    safe_pqc_zeroize(rk, sizeof(rk));
#else
    safe_sdith_aes128_ctr_bitslice_ct(out, nblocks, key128, ctr_le128);
#endif
}

void safe_sdith_rijndael256_ctr_ct(
    uint8_t *out,
    size_t nblocks,
    const uint8_t *key,
    size_t key_bytes,
    const uint8_t ctr_le256[32]
) {
#if defined(SAFE_SDITH_HAVE_X86_AESNI)
    uint8_t key256[32];
    __m128i rkL[15];
    __m128i rkH[15];
    if (out == NULL || key == NULL || ctr_le256 == NULL || nblocks == 0U) {
        return;
    }
    if (key_bytes != 24U && key_bytes != 32U) {
        return;
    }
    memset(key256, 0, sizeof(key256));
    memcpy(key256, key, key_bytes);
    safe_sdith_rij256_expand_rk_hw(rkL, rkH, key256);
    safe_pqc_zeroize(key256, sizeof(key256));
    safe_sdith_rij256_ctr_from_rk_hw(out, nblocks, rkL, rkH, ctr_le256);
    safe_pqc_zeroize(rkL, sizeof(rkL));
    safe_pqc_zeroize(rkH, sizeof(rkH));
#elif defined(SAFE_SDITH_HAVE_ARM64_AESE)
    uint8_t key256[32];
    uint8x16_t rkL[15];
    uint8x16_t rkH[15];
    if (out == NULL || key == NULL || ctr_le256 == NULL || nblocks == 0U) {
        return;
    }
    if (key_bytes != 24U && key_bytes != 32U) {
        return;
    }
    memset(key256, 0, sizeof(key256));
    memcpy(key256, key, key_bytes);
    safe_sdith_rij256_expand_rk_hw(rkL, rkH, key256);
    safe_pqc_zeroize(key256, sizeof(key256));
    safe_sdith_rij256_ctr_from_rk_hw(out, nblocks, rkL, rkH, ctr_le256);
    safe_pqc_zeroize(rkL, sizeof(rkL));
    safe_pqc_zeroize(rkH, sizeof(rkH));
#else
    safe_sdith_rijndael256_ctr_bitslice_ct(out, nblocks, key, key_bytes, ctr_le256);
#endif
}

/* =========================================================================
 * Block 3: RSD Secret Witness Generators (KAT & 128-Bit Zero-Rejection CT)
 * ========================================================================= */

#define SAFE_SDITH_RNG_BUF_BYTES 128U
#define SAFE_SDITH_MAX_ROW_SLICE_BYTES 1024U

typedef struct {
    uint64_t lambda_bits;
    uint8_t buf[SAFE_SDITH_RNG_BUF_BYTES];
#if defined(SAFE_SDITH_HAVE_X86_AESNI)
    __m128i rk128_hw[11];
    __m128i rk256L_hw[15];
    __m128i rk256H_hw[15];
#elif defined(SAFE_SDITH_HAVE_ARM64_AESE)
    uint8x16_t rk128_hw[11];
    uint8x16_t rk256L_hw[15];
    uint8x16_t rk256H_hw[15];
#else
    uint64_t rk128_bs[11U * 8U];
    uint64_t rk256_bs[15U * 8U];
#endif
    uint64_t next_block;
    size_t buf_bytes;
    size_t off;
} safe_sdith_prng_state_t;

static void safe_sdith_prng_init(
    safe_sdith_prng_state_t *st,
    uint64_t lambda_bits,
    const uint8_t *seed
) {
    memset(st, 0, sizeof(*st));
    st->lambda_bits = lambda_bits;
    st->next_block = 0U;

    if (lambda_bits == 128U) {
        st->buf_bytes = 64U;
        st->off = 64U;
#if defined(SAFE_SDITH_HAVE_X86_AESNI) || defined(SAFE_SDITH_HAVE_ARM64_AESE)
        safe_sdith_aes128_expand_rk_hw(st->rk128_hw, seed);
#else
        {
            uint8_t rk_tmp[11U * 16U];
            safe_sdith_aes128_expand_rk_bytes(rk_tmp, seed);
            safe_sdith_aes128_pack_rk_bs64(st->rk128_bs, rk_tmp);
            safe_pqc_zeroize(rk_tmp, sizeof(rk_tmp));
        }
#endif
    } else {
        uint8_t key256[32];
        size_t seed_bytes = (lambda_bits == 192U) ? 24U : 32U;
        memset(key256, 0, sizeof(key256));
        memcpy(key256, seed, seed_bytes);
        st->buf_bytes = 128U;
        st->off = 128U;
#if defined(SAFE_SDITH_HAVE_X86_AESNI) || defined(SAFE_SDITH_HAVE_ARM64_AESE)
        safe_sdith_rij256_expand_rk_hw(st->rk256L_hw, st->rk256H_hw, key256);
#else
        {
            uint8_t rk_tmp[15U * 32U];
            safe_sdith_rij256_expand_rk_bytes(rk_tmp, key256);
            safe_sdith_rij256_pack_rk_bs64(st->rk256_bs, rk_tmp);
            safe_pqc_zeroize(rk_tmp, sizeof(rk_tmp));
        }
#endif
        safe_pqc_zeroize(key256, sizeof(key256));
    }
}

static void safe_sdith_prng_encrypt_blocks(
    const safe_sdith_prng_state_t *st,
    uint8_t *out,
    uint64_t first_block,
    size_t nblocks
) {
    if (st->lambda_bits == 128U) {
        uint8_t ctr[16];
        memset(ctr, 0, sizeof(ctr));
        safe_sdith_store_le64(ctr, first_block);
#if defined(SAFE_SDITH_HAVE_X86_AESNI) || defined(SAFE_SDITH_HAVE_ARM64_AESE)
        safe_sdith_aes128_ctr_from_rk_hw(out, nblocks, st->rk128_hw, ctr);
#else
        safe_sdith_aes128_ctr_from_bs_rk(out, nblocks, st->rk128_bs, ctr);
#endif
        safe_pqc_zeroize(ctr, sizeof(ctr));
    } else {
        uint8_t ctr[32];
        memset(ctr, 0, sizeof(ctr));
        safe_sdith_store_le64(ctr, first_block);
#if defined(SAFE_SDITH_HAVE_X86_AESNI) || defined(SAFE_SDITH_HAVE_ARM64_AESE)
        safe_sdith_rij256_ctr_from_rk_hw(out, nblocks, st->rk256L_hw, st->rk256H_hw, ctr);
#else
        safe_sdith_rij256_ctr_from_bs_rk(out, nblocks, st->rk256_bs, ctr);
#endif
        safe_pqc_zeroize(ctr, sizeof(ctr));
    }
}

static uint32_t safe_sdith_prng_next_u32(safe_sdith_prng_state_t *st) {
    uint32_t val;
    if (st->off >= st->buf_bytes) {
        safe_sdith_prng_encrypt_blocks(st, st->buf, st->next_block, 4U);
        st->next_block += 4U;
        st->off = 0U;
    }
    val = safe_sdith_load_le32(st->buf + st->off);
    st->off += 4U;
    return val;
}

/*
 * Reduces a 128-bit unsigned integer (w3:w2:w1:w0 in base 2^32) modulo npw
 * (npw >= 1) in strict constant time via sequential 64-bit SplitRank certified
 * floor reciprocals (0 divisions, 0 rejections, 0 branches).
 */
static uint32_t safe_sdith_mod128_splitrank_ct(
    uint32_t w3,
    uint32_t w2,
    uint32_t w1,
    uint32_t w0,
    const safe_pqc_recip64_t *rc64
) {
    uint64_t q_tmp = 0U;
    uint64_t r = 0U;
    safe_pqc_recip64_apply((uint64_t)w3, rc64, &q_tmp, &r);
    safe_pqc_recip64_apply((r << 32) | (uint64_t)w2, rc64, &q_tmp, &r);
    safe_pqc_recip64_apply((r << 32) | (uint64_t)w1, rc64, &q_tmp, &r);
    safe_pqc_recip64_apply((r << 32) | (uint64_t)w0, rc64, &q_tmp, &r);
    (void)q_tmp;
    return (uint32_t)r;
}

static int safe_sdith_rsd_keygen_common(
    uint32_t *solution_out,
    uint8_t *full_witness_bits_out,
    uint8_t *pkey_y_out,
    uint64_t lambda_bits,
    uint64_t rsd_n,
    uint64_t rsd_w,
    uint64_t rsd_codim,
    const uint8_t *sk_seed,
    const uint8_t *pk_seed,
    int use_ct128
) {
    uint64_t npw64 = 0U;
    uint64_t rem64 = 0U;
    uint32_t npw;
    size_t col_bytes;
    uint64_t rsd_codim_limbs = 0U;
    uint64_t rsd_codim_slice = 0U;
    safe_sdith_prng_state_t sk_rng;
    uint64_t i;

    if (solution_out == NULL || sk_seed == NULL) {
        return -1;
    }
    if (lambda_bits != 128U && lambda_bits != 192U && lambda_bits != 256U) {
        return -1;
    }
    if (rsd_n == 0U || rsd_w == 0U || rsd_codim == 0U || rsd_n < rsd_codim) {
        return -1;
    }

    safe_sdith_divmod_u64_public(rsd_n, rsd_w, &npw64, &rem64);
    if (rem64 != 0U || npw64 == 0U || npw64 > (uint64_t)UINT32_MAX) {
        return -1;
    }
    npw = (uint32_t)npw64;

    col_bytes = (size_t)((rsd_codim + 7U) >> 3);
    safe_sdith_compute_rsd_codim_slice_nodiv(
        &rsd_codim_limbs,
        &rsd_codim_slice,
        lambda_bits,
        rsd_codim
    );
    (void)rsd_codim_limbs;

    if (pkey_y_out != NULL) {
        if (pk_seed == NULL || rsd_codim_slice > SAFE_SDITH_MAX_ROW_SLICE_BYTES) {
            return -1;
        }
    }

    safe_sdith_prng_init(&sk_rng, lambda_bits, sk_seed);

    if (!use_ct128) {
        uint32_t q_max = 0U;
        uint32_t r_max = 0U;
        uint32_t npw_max;
        uint64_t win_len = rsd_w + UINT64_C(8);
        uint64_t acc_cnt = UINT64_C(0);
        uint64_t draw;
        uint32_t win_tmp[3];

        safe_sdith_div_rem_u32_ct(&q_max, &r_max, UINT32_MAX, npw);
        (void)q_max;
        npw_max = UINT32_MAX - r_max;

        for (i = 0U; i < rsd_w; i++) {
            solution_out[i] = 0U;
        }
        /*
         * Constant-time fixed-window (rsd_w + 8 words) stream compaction:
         * executes zero secret-dependent branches while preserving 100%
         * bit-for-bit parity with official PQCsignKAT vectors.
         */
        for (draw = 0U; draw < win_len; draw++) {
            uint32_t ok_pos;
            uint32_t need;
            uint32_t take;

            win_tmp[0] = safe_sdith_prng_next_u32(&sk_rng);
            win_tmp[1] = 0U;
            win_tmp[2] = 0U;
            ok_pos = safe_pqc_ct_lt_u32(win_tmp[0], npw_max);
            need = (uint32_t)safe_pqc_ct_lt_u64(acc_cnt, rsd_w);
            take = ok_pos & need;

            safe_sdith_div_rem_u32_ct(&win_tmp[1], &win_tmp[2], win_tmp[0], npw);
            for (i = 0U; i < rsd_w; i++) {
                uint32_t hit = take & (uint32_t)safe_pqc_ct_eq_u64(i, acc_cnt);
                solution_out[i] = safe_pqc_ct_select_u32(hit, win_tmp[2], solution_out[i]);
            }
            acc_cnt += (uint64_t)(take & UINT32_C(1));
        }
        safe_pqc_zeroize(win_tmp, sizeof(win_tmp));
    } else {
        safe_pqc_recip64_t rc64;
        uint32_t w[4];
        safe_pqc_recip64_init(&rc64, (uint64_t)npw);

        for (i = 0U; i < rsd_w; i++) {
            w[0] = safe_sdith_prng_next_u32(&sk_rng);
            w[1] = safe_sdith_prng_next_u32(&sk_rng);
            w[2] = safe_sdith_prng_next_u32(&sk_rng);
            w[3] = safe_sdith_prng_next_u32(&sk_rng);
            solution_out[i] = safe_sdith_mod128_splitrank_ct(w[3], w[2], w[1], w[0], &rc64);
        }
        safe_pqc_zeroize(w, sizeof(w));
        safe_pqc_zeroize(&rc64, sizeof(rc64));
    }

    safe_pqc_zeroize(&sk_rng, sizeof(sk_rng));

    if (full_witness_bits_out != NULL) {
        size_t wit_bytes = (size_t)((rsd_n + 7U) >> 3);
        memset(full_witness_bits_out, 0, wit_bytes);
        for (i = 0U; i < rsd_w; i++) {
            uint64_t real_index = i * (uint64_t)npw + (uint64_t)solution_out[i];
            safe_sdith_bitvec_xorbit_ct(full_witness_bits_out, wit_bytes, real_index, ~UINT64_C(0));
        }
    }

    if (pkey_y_out != NULL) {
        safe_sdith_prng_state_t pk_rng;
        uint8_t h_row[SAFE_SDITH_MAX_ROW_SLICE_BYTES];
        size_t bpr = (lambda_bits == 128U)
                         ? (size_t)((rsd_codim + 127U) >> 7)
                         : (size_t)((rsd_codim + 255U) >> 8);
        unsigned leftover_bits = (unsigned)(rsd_codim & UINT64_C(7));
        uint8_t last_byte_mask = (uint8_t)((leftover_bits == 0U)
                                     ? 0xFFU
                                     : ((1U << leftover_bits) - 1U));

        safe_sdith_prng_init(&pk_rng, lambda_bits, pk_seed);
        memset(pkey_y_out, 0, col_bytes);
        memset(h_row, 0, sizeof(h_row));

        for (i = 0U; i < rsd_w; i++) {
            uint64_t real_index = i * (uint64_t)npw + (uint64_t)solution_out[i];
            uint64_t in_id = safe_sdith_mask_lt_u64_ct(real_index, rsd_codim);
            uint64_t in_rnd = ~in_id;
            uint64_t row_idx = (real_index - rsd_codim) & in_rnd;

            safe_sdith_prng_encrypt_blocks(&pk_rng, h_row, row_idx * (uint64_t)bpr, bpr);
            h_row[col_bytes - 1U] = (uint8_t)(h_row[col_bytes - 1U] & last_byte_mask);

            safe_sdith_bitvec_xor_masked_ct(pkey_y_out, col_bytes, h_row, in_rnd);
            safe_sdith_bitvec_xorbit_ct(pkey_y_out, col_bytes, real_index & in_id, in_id);
        }

        safe_pqc_zeroize(h_row, sizeof(h_row));
        safe_pqc_zeroize(&pk_rng, sizeof(pk_rng));
    }

    safe_pqc_wipe_stack(512U);
    return 0;
}

int safe_sdith_rsd_keygen_witness_kat(
    uint32_t *solution_out,
    uint8_t *full_witness_bits_out,
    uint8_t *pkey_y_out,
    uint64_t lambda_bits,
    uint64_t rsd_n,
    uint64_t rsd_w,
    uint64_t rsd_codim,
    const uint8_t *sk_seed,
    const uint8_t *pk_seed
) {
    return safe_sdith_rsd_keygen_common(
        solution_out,
        full_witness_bits_out,
        pkey_y_out,
        lambda_bits,
        rsd_n,
        rsd_w,
        rsd_codim,
        sk_seed,
        pk_seed,
        0
    );
}

int safe_sdith_rsd_keygen_witness_ct128(
    uint32_t *solution_out,
    uint8_t *full_witness_bits_out,
    uint8_t *pkey_y_out,
    uint64_t lambda_bits,
    uint64_t rsd_n,
    uint64_t rsd_w,
    uint64_t rsd_codim,
    const uint8_t *sk_seed,
    const uint8_t *pk_seed
) {
    return safe_sdith_rsd_keygen_common(
        solution_out,
        full_witness_bits_out,
        pkey_y_out,
        lambda_bits,
        rsd_n,
        rsd_w,
        rsd_codim,
        sk_seed,
        pk_seed,
        1
    );
}

int safe_sdith_rsd_encode_solution_ct(
    uint8_t *encoded_out,
    size_t encoded_bytes,
    uint64_t rsd_n,
    uint64_t rsd_w,
    size_t mux_depth,
    const uint64_t *mux_arities,
    const uint32_t *solution
) {
    uint64_t npw = 0U;
    uint64_t rem = 0U;
    uint64_t mux_size = 1U;
    uint64_t mux_inputs = 0U;
    size_t min_bytes;
    uint64_t bitpos = 0U;
    size_t j;
    uint64_t i;

    if (encoded_out == NULL || mux_arities == NULL || solution == NULL) {
        return -1;
    }
    if (rsd_n == 0U || rsd_w == 0U || mux_depth == 0U) {
        return -1;
    }

    safe_sdith_divmod_u64_public(rsd_n, rsd_w, &npw, &rem);
    if (rem != 0U || npw == 0U) {
        return -1;
    }

    for (j = 0U; j < mux_depth; j++) {
        uint64_t arj = mux_arities[j];
        if (arj < 2U || arj >= 32U) {
            return -1;
        }
        mux_inputs += arj - 1U;
        mux_size *= arj;
    }
    if (mux_size < npw) {
        return -1;
    }

    min_bytes = (size_t)((mux_inputs * rsd_w + 7U) >> 3);
    if (encoded_bytes < min_bytes) {
        return -1;
    }

    memset(encoded_out, 0, encoded_bytes);

    for (i = 0U; i < rsd_w; i++) {
        uint32_t si = solution[i];
        uint32_t sij = 0U;
        uint32_t one_hot = 0U;
        for (j = 0U; j < mux_depth; j++) {
            uint32_t arj = (uint32_t)mux_arities[j];
            safe_sdith_div_rem_u32_ct(&si, &sij, si, arj);
            one_hot = safe_pqc_ct_shl32(UINT32_C(1), sij) >> 1;
            safe_sdith_bitvec_xoru32_ct(encoded_out, encoded_bytes, bitpos, (uint64_t)(arj - 1U), one_hot);
            bitpos += (uint64_t)(arj - 1U);
        }
        safe_pqc_zeroize(&si, sizeof(si));
        safe_pqc_zeroize(&sij, sizeof(sij));
        safe_pqc_zeroize(&one_hot, sizeof(one_hot));
    }

    safe_pqc_wipe_stack(256U);
    return 0;
}

int safe_sdith_check_pkey_y_canonical(const uint8_t *pkey_y, uint64_t rsd_codim) {
    unsigned valid_bits;
    size_t last_idx;
    uint32_t mask;

    if (pkey_y == NULL || rsd_codim == 0U) {
        return 0;
    }
    valid_bits = (unsigned)(rsd_codim & UINT64_C(7));
    if (valid_bits == 0U) {
        return 1;
    }
    last_idx = (size_t)((rsd_codim - UINT64_C(1)) >> 3);
    mask = safe_pqc_check_trailing_bits(pkey_y[last_idx], valid_bits);
    return (int)(mask & UINT32_C(1));
}
