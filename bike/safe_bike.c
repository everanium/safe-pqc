/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division, trailing-bit canonicality, Fujisaki-Okamoto
 * full re-encryption verification, endian-clean and 192-bit fixed-point
 * Fisher-Yates support sampling, full secret workspace zeroization, and
 * OSXSAVE + AVX-512BW/DQ CPUID detection building blocks for Round-4 BIKE
 * (r in {12323, 24659, 40973}).
 */

#include "safe_bike.h"
#include <string.h>

/* =========================================================================
 * Endian-Neutral Little-Endian Loads/Stores and Rotation Helpers
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t bike_load_le32(const uint8_t *src) {
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8U) |
           ((uint32_t)src[2] << 16U) |
           ((uint32_t)src[3] << 24U);
}

SAFE_PQC_INLINE uint64_t bike_load_le64(const uint8_t *src) {
    return (uint64_t)bike_load_le32(src) |
           ((uint64_t)bike_load_le32(src + 4U) << 32U);
}

SAFE_PQC_INLINE void bike_store_le64(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16U) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24U) & 0xFFU);
    dst[4] = (uint8_t)((v >> 32U) & 0xFFU);
    dst[5] = (uint8_t)((v >> 40U) & 0xFFU);
    dst[6] = (uint8_t)((v >> 48U) & 0xFFU);
    dst[7] = (uint8_t)((v >> 56U) & 0xFFU);
}

SAFE_PQC_INLINE uint64_t bike_rotl64(uint64_t x, unsigned s) {
    return (x << s) | (x >> (64U - s));
}

SAFE_PQC_INLINE unsigned bike_last_byte_valid_bits(uint32_t r_bits) {
    uint32_t rem = r_bits & 7U;
    uint32_t is_z = safe_pqc_ct_is_zero_u32(rem);
    return (unsigned)safe_pqc_ct_select_u32(is_z, 8U, rem);
}

SAFE_PQC_INLINE uint8_t bike_last_byte_mask(uint32_t r_bits) {
    unsigned valid = bike_last_byte_valid_bits(r_bits);
    uint32_t bit = safe_pqc_ct_shl32(UINT32_C(1), (uint32_t)valid);
    uint32_t is_full = safe_pqc_ct_eq_u32((uint32_t)valid, 8U);
    uint32_t m = safe_pqc_ct_select_u32(is_full, UINT32_C(0xFF), bit - UINT32_C(1));
    return (uint8_t)m;
}

/* =========================================================================
 * Self-Contained Zero-Division Endian-Clean FIPS 202 SHAKE256
 * ========================================================================= */

#define SAFE_BIKE_SHAKE256_RATE       136U
#define SAFE_BIKE_SHAKE256_RATE_WORDS 17U

static const uint64_t g_bike_keccak_rc[24] = {
    UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082),
    UINT64_C(0x800000000000808A), UINT64_C(0x8000000080008000),
    UINT64_C(0x000000000000808B), UINT64_C(0x0000000080000001),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009),
    UINT64_C(0x000000000000008A), UINT64_C(0x0000000000000088),
    UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000A),
    UINT64_C(0x000000008000808B), UINT64_C(0x800000000000008B),
    UINT64_C(0x8000000000008089), UINT64_C(0x8000000000008003),
    UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
    UINT64_C(0x000000000000800A), UINT64_C(0x800000008000000A),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008080),
    UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008)
};

static void bike_keccak_f1600(uint64_t state[25]) {
    static const uint8_t pi_lane[24] = {
        10U,  7U, 11U, 17U, 18U,  3U,  5U, 16U,
         8U, 21U, 24U,  4U, 15U, 23U, 19U, 13U,
        12U,  2U, 20U, 14U, 22U,  9U,  6U,  1U
    };
    static const uint8_t rho_rot[24] = {
         1U,  3U,  6U, 10U, 15U, 21U, 28U, 36U,
        45U, 55U,  2U, 14U, 27U, 41U, 56U,  8U,
        25U, 43U, 62U, 18U, 39U, 61U, 20U, 44U
    };

    uint64_t bc[5];
    uint64_t d0, d1, d2, d3, d4, t;
    size_t rnd, i, j;

    for (rnd = 0U; rnd < 24U; rnd++) {
        for (i = 0U; i < 5U; i++) {
            bc[i] = state[i] ^ state[i + 5U] ^ state[i + 10U] ^
                    state[i + 15U] ^ state[i + 20U];
        }
        d0 = bc[4] ^ bike_rotl64(bc[1], 1U);
        d1 = bc[0] ^ bike_rotl64(bc[2], 1U);
        d2 = bc[1] ^ bike_rotl64(bc[3], 1U);
        d3 = bc[2] ^ bike_rotl64(bc[4], 1U);
        d4 = bc[3] ^ bike_rotl64(bc[0], 1U);
        for (j = 0U; j < 25U; j += 5U) {
            state[j + 0U] ^= d0;
            state[j + 1U] ^= d1;
            state[j + 2U] ^= d2;
            state[j + 3U] ^= d3;
            state[j + 4U] ^= d4;
        }

        t = state[1U];
        for (i = 0U; i < 24U; i++) {
            size_t dst = (size_t)pi_lane[i];
            uint64_t next = state[dst];
            state[dst] = bike_rotl64(t, (unsigned)rho_rot[i]);
            t = next;
        }

        for (j = 0U; j < 25U; j += 5U) {
            bc[0] = state[j + 0U];
            bc[1] = state[j + 1U];
            bc[2] = state[j + 2U];
            bc[3] = state[j + 3U];
            bc[4] = state[j + 4U];
            state[j + 0U] = bc[0] ^ ((~bc[1]) & bc[2]);
            state[j + 1U] = bc[1] ^ ((~bc[2]) & bc[3]);
            state[j + 2U] = bc[2] ^ ((~bc[3]) & bc[4]);
            state[j + 3U] = bc[3] ^ ((~bc[4]) & bc[0]);
            state[j + 4U] = bc[4] ^ ((~bc[0]) & bc[1]);
        }

        state[0U] ^= g_bike_keccak_rc[rnd];
    }

    safe_pqc_zeroize(bc, sizeof(bc));
    t = SAFE_PQC_BARRIER_U64(UINT64_C(0));
    (void)t;
}

static void bike_shake256_with_state(
    uint64_t st[25],
    uint8_t *out,
    size_t out_len,
    const uint8_t *in,
    size_t in_len
) {
    uint8_t block[SAFE_BIKE_SHAKE256_RATE];
    size_t off = 0U;
    size_t w;

    memset(st, 0, 25U * sizeof(uint64_t));

    while (in_len - off >= SAFE_BIKE_SHAKE256_RATE) {
        for (w = 0U; w < SAFE_BIKE_SHAKE256_RATE_WORDS; w++) {
            st[w] ^= bike_load_le64(&in[off + (w << 3U)]);
        }
        bike_keccak_f1600(st);
        off += SAFE_BIKE_SHAKE256_RATE;
    }

    memset(block, 0, sizeof(block));
    if (in_len > off && in != NULL) {
        memcpy(block, &in[off], in_len - off);
    }
    block[in_len - off] ^= 0x1FU;
    block[SAFE_BIKE_SHAKE256_RATE - 1U] ^= 0x80U;

    for (w = 0U; w < SAFE_BIKE_SHAKE256_RATE_WORDS; w++) {
        st[w] ^= bike_load_le64(&block[w << 3U]);
    }

    off = 0U;
    while (out_len > off) {
        size_t take = out_len - off;
        if (take > SAFE_BIKE_SHAKE256_RATE) {
            take = SAFE_BIKE_SHAKE256_RATE;
        }
        bike_keccak_f1600(st);
        for (w = 0U; w < SAFE_BIKE_SHAKE256_RATE_WORDS; w++) {
            bike_store_le64(&block[w << 3U], st[w]);
        }
        memcpy(&out[off], block, take);
        off += take;
    }

    safe_pqc_zeroize(block, sizeof(block));
    safe_pqc_zeroize(st, 25U * sizeof(uint64_t));
}

void safe_bike_shake256(
    uint8_t *out,
    size_t out_len,
    const uint8_t *in,
    size_t in_len
) {
    uint64_t st[25];
    if (out == NULL && out_len > 0U) {
        return;
    }
    bike_shake256_with_state(st, out, out_len, in, in_len);
}

/* =========================================================================
 * Block 1: Trailing-Bit Canonicality & Full Fujisaki-Okamoto Verification
 * ========================================================================= */

uint32_t safe_bike_check_pk_canonical(const uint8_t *pk, uint32_t r_bits) {
    size_t r_bytes;
    unsigned valid_bits;

    if (pk == NULL || r_bits == 0U) {
        return UINT32_C(0);
    }
    r_bytes = (size_t)((r_bits + 7U) >> 3U);
    valid_bits = bike_last_byte_valid_bits(r_bits);
    return SAFE_PQC_BARRIER_U32(
        safe_pqc_check_trailing_bits(pk[r_bytes - 1U], valid_bits)
    );
}

void safe_bike_mask_r_poly(uint8_t *poly, uint32_t r_bits) {
    size_t r_bytes;
    if (poly == NULL || r_bits == 0U) {
        return;
    }
    r_bytes = (size_t)((r_bits + 7U) >> 3U);
    poly[r_bytes - 1U] = (uint8_t)(poly[r_bytes - 1U] & bike_last_byte_mask(r_bits));
}

uint32_t safe_bike_fo_verify_ct(
    const uint8_t *ct_c0_wire,
    const uint8_t *reenc_c0,
    uint32_t r_bits,
    const uint8_t *e_dec,
    const uint8_t *e_reenc,
    size_t e_bytes
) {
    size_t r_bytes;
    uint32_t canon_mask;
    uint32_t reenc_canon_mask;
    uint32_t c0_eq_mask;
    uint32_t e_eq_mask;

    if (ct_c0_wire == NULL || reenc_c0 == NULL || r_bits == 0U ||
        e_dec == NULL || e_reenc == NULL || e_bytes == 0U) {
        return UINT32_C(0);
    }

    r_bytes = (size_t)((r_bits + 7U) >> 3U);
    canon_mask = safe_bike_check_pk_canonical(ct_c0_wire, r_bits);
    reenc_canon_mask = safe_bike_check_pk_canonical(reenc_c0, r_bits);
    c0_eq_mask = safe_pqc_ct_memeq_mask(ct_c0_wire, reenc_c0, r_bytes);
    e_eq_mask = safe_pqc_ct_memeq_mask(e_dec, e_reenc, e_bytes);

    return SAFE_PQC_BARRIER_U32(
        canon_mask & reenc_canon_mask & c0_eq_mask & e_eq_mask
    );
}

void safe_bike_fo_select_message(
    uint8_t *m_out,
    const uint8_t *m_prime,
    const uint8_t *sigma,
    size_t m_bytes,
    uint32_t success_mask
) {
    uint32_t m;
    size_t i;

    if (m_out == NULL || m_prime == NULL || sigma == NULL) {
        return;
    }
    /* Normalize success_mask to exact all-ones or all-zeros through barrier. */
    m = SAFE_PQC_BARRIER_U32(~safe_pqc_ct_is_zero_u32(success_mask));
    for (i = 0U; i < m_bytes; i++) {
        uint32_t mp = (uint32_t)m_prime[i];
        uint32_t sg = (uint32_t)sigma[i];
        m_out[i] = (uint8_t)safe_pqc_ct_select_u32(m, mp, sg);
    }
}

/* =========================================================================
 * Block 2A: Zero-Division k_sqr SplitRank Reciprocal & Additive Wrap
 * ========================================================================= */

/*
 * Pre-certified SplitRank floor-reciprocal constants floor(2^(32+s) / r_bits):
 *   r = 12323: s = 13 (8192 < 12323 <= 16384), recip = 0xAA2E935FU
 *   r = 24659: s = 14 (16384 < 24659 <= 32768), recip = 0xAA179B96U
 *   r = 40973: s = 15 (32768 < 40973 <= 65536), recip = 0xCCBC2A4FU
 */
SAFE_PQC_INLINE uint32_t bike_mod_recip32_const(
    uint32_t n,
    uint32_t d,
    uint32_t recip,
    unsigned shift
) {
    uint32_t hi = (uint32_t)(((uint64_t)n * (uint64_t)recip) >> 32U);
    uint32_t q = hi >> shift;
    uint32_t r = n - q * d;
    uint32_t corr = safe_pqc_ct_le_u32(d, r);
    return r - (d & corr);
}

SAFE_PQC_INLINE uint32_t bike_mod_r_u32(uint32_t n, uint32_t r_bits) {
    if (r_bits == SAFE_BIKE_L1_R_BITS) {
        return bike_mod_recip32_const(n, SAFE_BIKE_L1_R_BITS, UINT32_C(0xAA2E935F), 13U);
    }
    if (r_bits == SAFE_BIKE_L3_R_BITS) {
        return bike_mod_recip32_const(n, SAFE_BIKE_L3_R_BITS, UINT32_C(0xAA179B96), 14U);
    }
    if (r_bits == SAFE_BIKE_L5_R_BITS) {
        return bike_mod_recip32_const(n, SAFE_BIKE_L5_R_BITS, UINT32_C(0xCCBC2A4F), 15U);
    }
    return (uint32_t)safe_pqc_ct_mod64((uint64_t)n, (uint64_t)r_bits);
}

uint32_t safe_bike_ksqr_map_ct(uint32_t l_param, uint32_t idx, uint32_t r_bits) {
    uint64_t prod;

    if (r_bits == 0U) {
        return UINT32_C(0);
    }
    prod = (uint64_t)l_param * (uint64_t)idx;
    if (prod <= UINT64_C(0xFFFFFFFF)) {
        return bike_mod_r_u32((uint32_t)prod, r_bits);
    }
    if (r_bits == SAFE_BIKE_L1_R_BITS ||
        r_bits == SAFE_BIKE_L3_R_BITS ||
        r_bits == SAFE_BIKE_L5_R_BITS) {
        uint32_t l_mod = bike_mod_r_u32(l_param, r_bits);
        uint32_t i_mod = bike_mod_r_u32(idx, r_bits);
        return bike_mod_r_u32(l_mod * i_mod, r_bits);
    }
    return (uint32_t)safe_pqc_ct_mod64(prod, (uint64_t)r_bits);
}

void safe_bike_ksqr_generate_map_ct(
    uint32_t *map_out,
    uint32_t count,
    uint32_t l_param,
    uint32_t r_bits
) {
    uint32_t l_mod;
    uint32_t pos = 0U;
    uint32_t i;

    if (map_out == NULL || r_bits == 0U) {
        return;
    }
    l_mod = bike_mod_r_u32(l_param, r_bits);
    for (i = 0U; i < count; i++) {
        uint32_t next;
        uint32_t wrap_mask;
        map_out[i] = pos;
        next = pos + l_mod;
        wrap_mask = safe_pqc_ct_le_u32(r_bits, next);
        pos = next - (r_bits & wrap_mask);
    }
}

int safe_bike_ksqr_permute(
    uint8_t *c_poly,
    const uint8_t *a_poly,
    uint32_t l_param,
    uint32_t r_bits
) {
    uint8_t out_buf[SAFE_BIKE_MAX_R_BYTES];
    size_t r_bytes;
    uint32_t l_mod;
    uint32_t pos = 0U;
    uint32_t idx;

    if (c_poly == NULL || a_poly == NULL ||
        r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS) {
        return -1;
    }

    r_bytes = (size_t)((r_bits + 7U) >> 3U);
    memset(out_buf, 0, r_bytes);
    l_mod = bike_mod_r_u32(l_param, r_bits);

    for (idx = 0U; idx < r_bits; idx++) {
        uint32_t pos_byte = pos >> 3U;
        uint32_t pos_bit = pos & 7U;
        uint8_t bit = (uint8_t)((a_poly[pos_byte] >> pos_bit) & 1U);
        uint32_t next = pos + l_mod;
        /* pos, l_mod, and r_bits are public ring parameters; branchless borrow wrap. */
        uint32_t borrow = (uint32_t)(((uint64_t)next - (uint64_t)r_bits) >> 63U);
        uint32_t wrap_mask = borrow - UINT32_C(1);

        out_buf[idx >> 3U] |= (uint8_t)(bit << (idx & 7U));
        pos = next - (r_bits & wrap_mask);
    }

    out_buf[r_bytes - 1U] &= bike_last_byte_mask(r_bits);
    memcpy(c_poly, out_buf, r_bytes);
    safe_pqc_zeroize(out_buf, r_bytes);
    return 0;
}

/* =========================================================================
 * Block 2B: Endian-Clean & 192-Bit Fisher-Yates Samplers + Full Zeroization
 * ========================================================================= */

/*
 * Computes floor(U * bound_exclusive / 2^192) where U is a 24-byte LE192
 * integer and bound_exclusive <= 0xFFFFFFFFU, using 64-bit limb arithmetic
 * with zero divisions and zero __int128 dependency.
 */
static uint32_t bike_mulhi192_le(const uint8_t *stream24, uint32_t bound_exclusive) {
    uint64_t carry = UINT64_C(0);
    uint64_t b = (uint64_t)bound_exclusive;
    size_t i;

    for (i = 0U; i < 6U; i++) {
        uint64_t limb = (uint64_t)bike_load_le32(&stream24[i << 2U]);
        uint64_t prod = limb * b + carry;
        carry = prod >> 32U;
    }
    return (uint32_t)carry;
}

static void bike_scatter_bits_with_scratch(
    uint8_t *r_poly,
    uint32_t r_bits,
    uint32_t first_pos,
    const uint32_t *wlist,
    size_t w_size,
    uint32_t *pos_qw,
    uint64_t *pos_bit
) {
    size_t r_bytes = (size_t)((r_bits + 7U) >> 3U);
    size_t r_qwords = (size_t)((r_bits + 63U) >> 6U);
    uint32_t limit_pos = first_pos + r_bits;
    size_t i, j;

    for (i = 0U; i < w_size; i++) {
        uint32_t idx = wlist[i];
        uint32_t ge_first = ~safe_bike_u32_lt_mask(idx, first_pos);
        uint32_t lt_limit = safe_bike_u32_lt_mask(idx, limit_pos);
        uint32_t in_range = ge_first & lt_limit;
        uint32_t rel = idx - first_pos;
        uint64_t bit64 = safe_pqc_ct_shl64(UINT64_C(1), rel & 63U);

        pos_qw[i] = safe_pqc_ct_select_u32(in_range, rel >> 6U, SAFE_BIKE_IDX_INVALID);
        pos_bit[i] = bit64 & safe_pqc_ct_mask64_from_u32(in_range);
    }

    for (i = 0U; i < r_qwords; i++) {
        uint64_t acc = UINT64_C(0);
        size_t byte_off = i << 3U;

        for (j = 0U; j < w_size; j++) {
            uint32_t eq32 = safe_pqc_ct_eq_u32(pos_qw[j], (uint32_t)i);
            uint64_t eq64 = safe_pqc_ct_mask64_from_u32(eq32);
            acc |= pos_bit[j] & eq64;
        }

        if (byte_off + 8U <= r_bytes) {
            bike_store_le64(&r_poly[byte_off], acc);
        } else {
            uint8_t tail[8];
            bike_store_le64(tail, acc);
            memcpy(&r_poly[byte_off], tail, r_bytes - byte_off);
            safe_pqc_zeroize(tail, sizeof(tail));
        }
    }

    r_poly[r_bytes - 1U] &= bike_last_byte_mask(r_bits);
    safe_pqc_zeroize(pos_qw, w_size * sizeof(uint32_t));
    safe_pqc_zeroize(pos_bit, w_size * sizeof(uint64_t));
}

int safe_bike_secure_set_bits_ct(
    uint8_t *r_poly,
    uint32_t r_bits,
    uint32_t first_pos,
    const uint32_t *wlist,
    size_t w_size
) {
    uint32_t pos_qw[SAFE_BIKE_MAX_T];
    uint64_t pos_bit[SAFE_BIKE_MAX_T];

    if (r_poly == NULL || r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS ||
        (w_size > 0U && wlist == NULL) || w_size > SAFE_BIKE_MAX_T) {
        return -1;
    }

    bike_scatter_bits_with_scratch(
        r_poly, r_bits, first_pos, wlist, w_size, pos_qw, pos_bit
    );
    return 0;
}

int safe_bike_sample_fisher_yates_kat(
    uint32_t *wlist_out,
    size_t num_indices,
    uint32_t max_idx_val,
    const uint8_t *prf_bytes,
    size_t prf_len
) {
    size_t off = 0U;
    size_t i, j;

    if (wlist_out == NULL || (num_indices > 0U && prf_bytes == NULL) ||
        num_indices > (size_t)max_idx_val || prf_len < (num_indices << 2U)) {
        return -1;
    }

    for (i = num_indices; i-- > 0U;) {
        uint32_t r32 = bike_load_le32(&prf_bytes[off]);
        uint64_t span = (uint64_t)(max_idx_val - (uint32_t)i);
        uint32_t l = (uint32_t)i + (uint32_t)(((uint64_t)r32 * span) >> 32U);
        uint32_t dup_mask = UINT32_C(0);

        off += 4U;
        for (j = i + 1U; j < num_indices; j++) {
            dup_mask |= safe_pqc_ct_eq_u32(l, wlist_out[j]);
        }
        wlist_out[i] = safe_pqc_ct_select_u32(dup_mask, (uint32_t)i, l);
    }

    return 0;
}

int safe_bike_sample_fisher_yates_ct192(
    uint32_t *wlist_out,
    size_t num_indices,
    uint32_t max_idx_val,
    const uint8_t *prf_bytes,
    size_t prf_len
) {
    size_t off = 0U;
    size_t i, j;

    if (wlist_out == NULL || (num_indices > 0U && prf_bytes == NULL) ||
        num_indices > (size_t)max_idx_val || prf_len < (24U * num_indices)) {
        return -1;
    }

    for (i = num_indices; i-- > 0U;) {
        uint32_t span = max_idx_val - (uint32_t)i;
        uint32_t l = (uint32_t)i + bike_mulhi192_le(&prf_bytes[off], span);
        uint32_t dup_mask = UINT32_C(0);

        off += 24U;
        for (j = i + 1U; j < num_indices; j++) {
            dup_mask |= safe_pqc_ct_eq_u32(l, wlist_out[j]);
        }
        wlist_out[i] = safe_pqc_ct_select_u32(dup_mask, (uint32_t)i, l);
    }

    return 0;
}

int safe_bike_generate_sk_kat_ws(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
) {
    size_t stream_bytes;

    if (h0_out == NULL || h1_out == NULL ||
        h0_wlist_out == NULL || h1_wlist_out == NULL ||
        seed == NULL || ws == NULL ||
        r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS ||
        d_weight == 0U || d_weight > SAFE_BIKE_MAX_D || d_weight > r_bits) {
        return -1;
    }

    stream_bytes = (size_t)d_weight << 3U; /* 2 * 4 * D bytes */
    bike_shake256_with_state(
        ws->shake_state, ws->prf_stream, stream_bytes, seed, SAFE_BIKE_SEED_BYTES
    );

    if (safe_bike_sample_fisher_yates_kat(
            ws->wlist, (size_t)d_weight, r_bits,
            ws->prf_stream, (size_t)d_weight << 2U) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }
    memcpy(h0_wlist_out, ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    bike_scatter_bits_with_scratch(
        h0_out, r_bits, 0U, ws->wlist, (size_t)d_weight, ws->pos_qw, ws->pos_bit
    );
    /* Full D * sizeof(uint32_t) wipe, fixing upstream sizeof(*wlist_temp) == 4. */
    safe_pqc_zeroize(ws->wlist, (size_t)d_weight * sizeof(uint32_t));

    if (safe_bike_sample_fisher_yates_kat(
            ws->wlist, (size_t)d_weight, r_bits,
            &ws->prf_stream[(size_t)d_weight << 2U], (size_t)d_weight << 2U) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }
    memcpy(h1_wlist_out, ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    bike_scatter_bits_with_scratch(
        h1_out, r_bits, 0U, ws->wlist, (size_t)d_weight, ws->pos_qw, ws->pos_bit
    );

    safe_pqc_zeroize(ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    safe_pqc_zeroize(ws->prf_stream, stream_bytes);
    return 0;
}

int safe_bike_generate_sk_kat(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
) {
    safe_bike_sample_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_bike_generate_sk_kat_ws(
        h0_out, h1_out, h0_wlist_out, h1_wlist_out, r_bits, d_weight, seed, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

int safe_bike_generate_sk_ct192_ws(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
) {
    size_t half_bytes;
    size_t stream_bytes;

    if (h0_out == NULL || h1_out == NULL ||
        h0_wlist_out == NULL || h1_wlist_out == NULL ||
        seed == NULL || ws == NULL ||
        r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS ||
        d_weight == 0U || d_weight > SAFE_BIKE_MAX_D || d_weight > r_bits) {
        return -1;
    }

    half_bytes = 24U * (size_t)d_weight;
    stream_bytes = half_bytes << 1U;
    bike_shake256_with_state(
        ws->shake_state, ws->prf_stream, stream_bytes, seed, SAFE_BIKE_SEED_BYTES
    );

    if (safe_bike_sample_fisher_yates_ct192(
            ws->wlist, (size_t)d_weight, r_bits, ws->prf_stream, half_bytes) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }
    memcpy(h0_wlist_out, ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    bike_scatter_bits_with_scratch(
        h0_out, r_bits, 0U, ws->wlist, (size_t)d_weight, ws->pos_qw, ws->pos_bit
    );
    safe_pqc_zeroize(ws->wlist, (size_t)d_weight * sizeof(uint32_t));

    if (safe_bike_sample_fisher_yates_ct192(
            ws->wlist, (size_t)d_weight, r_bits,
            &ws->prf_stream[half_bytes], half_bytes) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }
    memcpy(h1_wlist_out, ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    bike_scatter_bits_with_scratch(
        h1_out, r_bits, 0U, ws->wlist, (size_t)d_weight, ws->pos_qw, ws->pos_bit
    );

    safe_pqc_zeroize(ws->wlist, (size_t)d_weight * sizeof(uint32_t));
    safe_pqc_zeroize(ws->prf_stream, stream_bytes);
    return 0;
}

int safe_bike_generate_sk_ct192(
    uint8_t *h0_out,
    uint8_t *h1_out,
    uint32_t *h0_wlist_out,
    uint32_t *h1_wlist_out,
    uint32_t r_bits,
    uint32_t d_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
) {
    safe_bike_sample_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_bike_generate_sk_ct192_ws(
        h0_out, h1_out, h0_wlist_out, h1_wlist_out, r_bits, d_weight, seed, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

int safe_bike_generate_error_vector_kat_ws(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
) {
    size_t stream_bytes;
    uint32_t n_bits;

    if (e0_out == NULL || e1_out == NULL || seed == NULL || ws == NULL ||
        r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS ||
        t_weight == 0U || t_weight > SAFE_BIKE_MAX_T) {
        return -1;
    }

    n_bits = r_bits << 1U;
    if (t_weight > n_bits) {
        return -1;
    }

    stream_bytes = (size_t)t_weight << 2U;
    bike_shake256_with_state(
        ws->shake_state, ws->prf_stream, stream_bytes, seed, SAFE_BIKE_SEED_BYTES
    );

    if (safe_bike_sample_fisher_yates_kat(
            ws->wlist, (size_t)t_weight, n_bits, ws->prf_stream, stream_bytes) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }

    bike_scatter_bits_with_scratch(
        e0_out, r_bits, 0U, ws->wlist, (size_t)t_weight, ws->pos_qw, ws->pos_bit
    );
    bike_scatter_bits_with_scratch(
        e1_out, r_bits, r_bits, ws->wlist, (size_t)t_weight, ws->pos_qw, ws->pos_bit
    );

    /* Full T * sizeof(uint32_t) wipe, fixing upstream sizeof(*wlist) == 4. */
    safe_pqc_zeroize(ws->wlist, (size_t)t_weight * sizeof(uint32_t));
    safe_pqc_zeroize(ws->prf_stream, stream_bytes);
    return 0;
}

int safe_bike_generate_error_vector_kat(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
) {
    safe_bike_sample_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_bike_generate_error_vector_kat_ws(
        e0_out, e1_out, r_bits, t_weight, seed, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

int safe_bike_generate_error_vector_ct192_ws(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES],
    safe_bike_sample_ws_t *ws
) {
    size_t stream_bytes;
    uint32_t n_bits;

    if (e0_out == NULL || e1_out == NULL || seed == NULL || ws == NULL ||
        r_bits == 0U || r_bits > SAFE_BIKE_MAX_R_BITS ||
        t_weight == 0U || t_weight > SAFE_BIKE_MAX_T) {
        return -1;
    }

    n_bits = r_bits << 1U;
    if (t_weight > n_bits) {
        return -1;
    }

    stream_bytes = 24U * (size_t)t_weight;
    bike_shake256_with_state(
        ws->shake_state, ws->prf_stream, stream_bytes, seed, SAFE_BIKE_SEED_BYTES
    );

    if (safe_bike_sample_fisher_yates_ct192(
            ws->wlist, (size_t)t_weight, n_bits, ws->prf_stream, stream_bytes) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }

    bike_scatter_bits_with_scratch(
        e0_out, r_bits, 0U, ws->wlist, (size_t)t_weight, ws->pos_qw, ws->pos_bit
    );
    bike_scatter_bits_with_scratch(
        e1_out, r_bits, r_bits, ws->wlist, (size_t)t_weight, ws->pos_qw, ws->pos_bit
    );

    safe_pqc_zeroize(ws->wlist, (size_t)t_weight * sizeof(uint32_t));
    safe_pqc_zeroize(ws->prf_stream, stream_bytes);
    return 0;
}

int safe_bike_generate_error_vector_ct192(
    uint8_t *e0_out,
    uint8_t *e1_out,
    uint32_t r_bits,
    uint32_t t_weight,
    const uint8_t seed[SAFE_BIKE_SEED_BYTES]
) {
    safe_bike_sample_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_bike_generate_error_vector_ct192_ws(
        e0_out, e1_out, r_bits, t_weight, seed, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

/* =========================================================================
 * Block 3: Safe OSXSAVE + XGETBV + AVX-512BW/DQ CPUID Feature Detector
 * ========================================================================= */

uint32_t safe_bike_eval_x86_isa_leaves(
    uint32_t max_leaf,
    uint32_t leaf1_ecx,
    uint64_t xcr0,
    uint32_t leaf7_ebx,
    uint32_t leaf7_ecx
) {
    uint32_t flags = SAFE_BIKE_ISA_PORTABLE;
    int has_pclmul;
    int has_sse41;
    int has_osxsave;
    int has_avx;
    int os_ymm;
    int os_zmm;
    uint32_t avx512_req;

    if (max_leaf < 1U) {
        return flags;
    }

    has_pclmul = ((leaf1_ecx & (UINT32_C(1) << 1U)) != 0U);
    has_sse41 = ((leaf1_ecx & (UINT32_C(1) << 19U)) != 0U);
    has_osxsave = ((leaf1_ecx & (UINT32_C(1) << 27U)) != 0U);
    has_avx = ((leaf1_ecx & (UINT32_C(1) << 28U)) != 0U);

    if (has_pclmul && has_sse41) {
        flags |= SAFE_BIKE_ISA_PCLMUL;
    }

    if (!has_osxsave || !has_avx || max_leaf < 7U) {
        return flags;
    }

    /* XCR0 bits [2:1] = XMM + YMM state enabled by OS. */
    os_ymm = ((xcr0 & UINT64_C(0x06)) == UINT64_C(0x06));
    if (!os_ymm) {
        return flags;
    }

    if ((leaf7_ebx & (UINT32_C(1) << 5U)) != 0U) {
        flags |= SAFE_BIKE_ISA_AVX2;
    } else {
        return flags;
    }

    /*
     * XCR0 bits [7:5] (opmask, ZMM_Hi256, Hi16_ZMM) + [2:1] (YMM, XMM) = 0xE6,
     * paired with AVX512F (16) + AVX512DQ (17) + AVX512BW (30) + AVX512VL (31).
     * Prevents SIGILL on Knights Landing (which lacks BW/DQ/VL) and on VMs or
     * containers that mask AVX-512 state out of XCR0.
     */
    os_zmm = ((xcr0 & UINT64_C(0xE6)) == UINT64_C(0xE6));
    avx512_req = (UINT32_C(1) << 16U) |
                 (UINT32_C(1) << 17U) |
                 (UINT32_C(1) << 30U) |
                 (UINT32_C(1) << 31U);

    if (os_zmm && ((leaf7_ebx & avx512_req) == avx512_req)) {
        flags |= SAFE_BIKE_ISA_AVX512;
        if ((leaf7_ecx & (UINT32_C(1) << 10U)) != 0U) {
            flags |= SAFE_BIKE_ISA_VPCLMUL;
        }
    }

    return flags;
}

#if !defined(SAFE_PQC_FORCE_PURE_C99) && \
    (defined(SAFE_PQC_ARCH_X86_64) || defined(SAFE_PQC_ARCH_I386))

#if defined(_MSC_VER)
#include <intrin.h>
#endif

static void bike_cpuid_count(
    uint32_t leaf,
    uint32_t subleaf,
    uint32_t *eax,
    uint32_t *ebx,
    uint32_t *ecx,
    uint32_t *edx
) {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    *eax = (uint32_t)regs[0];
    *ebx = (uint32_t)regs[1];
    *ecx = (uint32_t)regs[2];
    *edx = (uint32_t)regs[3];
#elif defined(SAFE_PQC_ARCH_I386) && defined(__PIC__)
    __asm__ __volatile__(
        "xchgl %%ebx, %1\n\t"
        "cpuid\n\t"
        "xchgl %%ebx, %1\n\t"
        : "=a"(*eax), "=&r"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "0"(leaf), "2"(subleaf)
    );
#else
    __asm__ __volatile__(
        "cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "0"(leaf), "2"(subleaf)
    );
#endif
}

static uint64_t bike_xgetbv0(void) {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0U;
    uint32_t edx = 0U;
    __asm__ __volatile__(
        ".byte 0x0f, 0x01, 0xd0" /* xgetbv */
        : "=a"(eax), "=d"(edx)
        : "c"(0U)
    );
    return ((uint64_t)edx << 32U) | (uint64_t)eax;
#endif
}

static volatile long g_bike_isa_cache = -1L;

uint32_t safe_bike_detect_isa(void) {
    long cached;
    uint32_t max_leaf = 0U;
    uint32_t eax = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    uint32_t leaf1_ecx = 0U;
    uint32_t leaf7_ebx = 0U;
    uint32_t leaf7_ecx = 0U;
    uint64_t xcr0 = UINT64_C(0);
    uint32_t flags;

#if defined(__GNUC__) || defined(__clang__)
    cached = __atomic_load_n(&g_bike_isa_cache, __ATOMIC_RELAXED);
#elif defined(_MSC_VER)
    cached = _InterlockedCompareExchange(&g_bike_isa_cache, -1L, -1L);
#else
    cached = g_bike_isa_cache;
#endif
    if (cached >= 0L) {
        return (uint32_t)cached;
    }

    bike_cpuid_count(0U, 0U, &max_leaf, &ebx, &ecx, &edx);
    if (max_leaf >= 1U) {
        bike_cpuid_count(1U, 0U, &eax, &ebx, &leaf1_ecx, &edx);
        if ((leaf1_ecx & (UINT32_C(1) << 27U)) != 0U) {
            xcr0 = bike_xgetbv0();
        }
    }
    if (max_leaf >= 7U) {
        bike_cpuid_count(7U, 0U, &eax, &leaf7_ebx, &leaf7_ecx, &edx);
    }

    flags = safe_bike_eval_x86_isa_leaves(
        max_leaf, leaf1_ecx, xcr0, leaf7_ebx, leaf7_ecx
    );

#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&g_bike_isa_cache, (long)flags, __ATOMIC_RELAXED);
#elif defined(_MSC_VER)
    (void)_InterlockedExchange(&g_bike_isa_cache, (long)flags);
#else
    g_bike_isa_cache = (long)flags;
#endif
    return flags;
}

#else

uint32_t safe_bike_detect_isa(void) {
    return SAFE_BIKE_ISA_PORTABLE;
}

#endif
