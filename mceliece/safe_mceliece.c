/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-division building blocks for Classic McEliece (PQClean
 * parameter sets (SYS_N, SYS_T) in {(3488, 64), (4608, 96), (6688, 128),
 * (6960, 119), (8192, 128)}).
 */

#include "safe_mceliece.h"
#include <string.h>

/* =========================================================================
 * Endian-Neutral Little-Endian Loads/Stores and Bit Helpers
 * ========================================================================= */

SAFE_PQC_INLINE uint16_t mce_load_le16(const uint8_t *src) {
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8U));
}

SAFE_PQC_INLINE uint32_t mce_load_le32(const uint8_t *src) {
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8U) |
           ((uint32_t)src[2] << 16U) |
           ((uint32_t)src[3] << 24U);
}

SAFE_PQC_INLINE uint64_t mce_load_le64(const uint8_t *src) {
    return (uint64_t)mce_load_le32(src) |
           ((uint64_t)mce_load_le32(src + 4U) << 32U);
}

SAFE_PQC_INLINE void mce_store_le64(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16U) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24U) & 0xFFU);
    dst[4] = (uint8_t)((v >> 32U) & 0xFFU);
    dst[5] = (uint8_t)((v >> 40U) & 0xFFU);
    dst[6] = (uint8_t)((v >> 48U) & 0xFFU);
    dst[7] = (uint8_t)((v >> 56U) & 0xFFU);
}

SAFE_PQC_INLINE uint64_t mce_rotl64(uint64_t x, unsigned s) {
    return (x << s) | (x >> (64U - s));
}

/* Computes GFMASK = (1 << ceil(log2(sys_n))) - 1 for sys_n in [2, 16384]. */
SAFE_PQC_INLINE uint32_t mce_gfmask_for_n(uint32_t sys_n) {
    unsigned gfbits = 32U - safe_pqc_ct_clz32(sys_n - 1U);
    return safe_pqc_ct_shl32(UINT32_C(1), (uint32_t)gfbits) - UINT32_C(1);
}

/* =========================================================================
 * Self-Contained Zero-Division Endian-Clean FIPS 202 SHAKE256
 * ========================================================================= */

#define SAFE_MCE_SHAKE256_RATE       136U
#define SAFE_MCE_SHAKE256_RATE_WORDS 17U

static const uint64_t g_mce_keccak_rc[24] = {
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

static void mce_keccak_f1600(uint64_t state[25]) {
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
        d0 = bc[4] ^ mce_rotl64(bc[1], 1U);
        d1 = bc[0] ^ mce_rotl64(bc[2], 1U);
        d2 = bc[1] ^ mce_rotl64(bc[3], 1U);
        d3 = bc[2] ^ mce_rotl64(bc[4], 1U);
        d4 = bc[3] ^ mce_rotl64(bc[0], 1U);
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
            state[dst] = mce_rotl64(t, (unsigned)rho_rot[i]);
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

        state[0U] ^= g_mce_keccak_rc[rnd];
    }

    safe_pqc_zeroize(bc, sizeof(bc));
    t = SAFE_PQC_BARRIER_U64(UINT64_C(0));
    (void)t;
}

void safe_mceliece_shake256(
    uint8_t *out,
    size_t out_len,
    const uint8_t *in,
    size_t in_len
) {
    uint64_t st[25];
    uint8_t block[SAFE_MCE_SHAKE256_RATE];
    size_t off = 0U;
    size_t w;

    if (out == NULL && out_len > 0U) {
        return;
    }

    memset(st, 0, sizeof(st));
    while (in_len - off >= SAFE_MCE_SHAKE256_RATE) {
        for (w = 0U; w < SAFE_MCE_SHAKE256_RATE_WORDS; w++) {
            st[w] ^= mce_load_le64(&in[off + (w << 3U)]);
        }
        mce_keccak_f1600(st);
        off += SAFE_MCE_SHAKE256_RATE;
    }

    memset(block, 0, sizeof(block));
    if (in_len > off && in != NULL) {
        memcpy(block, &in[off], in_len - off);
    }
    block[in_len - off] ^= 0x1FU;
    block[SAFE_MCE_SHAKE256_RATE - 1U] ^= 0x80U;
    for (w = 0U; w < SAFE_MCE_SHAKE256_RATE_WORDS; w++) {
        st[w] ^= mce_load_le64(&block[w << 3U]);
    }

    off = 0U;
    while (out_len > off) {
        size_t take = out_len - off;
        if (take > SAFE_MCE_SHAKE256_RATE) {
            take = SAFE_MCE_SHAKE256_RATE;
        }
        mce_keccak_f1600(st);
        for (w = 0U; w < SAFE_MCE_SHAKE256_RATE_WORDS; w++) {
            mce_store_le64(&block[w << 3U], st[w]);
        }
        memcpy(&out[off], block, take);
        off += take;
    }

    safe_pqc_zeroize(block, sizeof(block));
    safe_pqc_zeroize(st, sizeof(st));
}

/* =========================================================================
 * Constant-Time Batcher Odd-Even Merge Sort (Arbitrary Length >= 1)
 * ========================================================================= */

static void mce_batcher_sort_u32_ct(uint32_t *a, size_t len) {
    size_t p, i;
    size_t top = 1U;

    if (len <= 1U) {
        return;
    }
    while (top < len) {
        top <<= 1U;
    }
    top >>= 1U;

    for (p = top; p > 0U; p >>= 1U) {
        size_t q = top;
        size_t r = 0U;
        size_t d = p;
        for (;;) {
            for (i = 0U; i + d < len; i++) {
                if ((i & p) == r) {
                    uint32_t x = a[i];
                    uint32_t y = a[i + d];
                    uint32_t swap_mask = safe_pqc_ct_lt_u32(y, x);
                    uint32_t diff = swap_mask & (x ^ y);
                    a[i] = x ^ diff;
                    a[i + d] = y ^ diff;
                }
            }
            if (q == p) {
                break;
            }
            d = q - p;
            q >>= 1U;
            r = p;
        }
    }
}

/* =========================================================================
 * Constant-Time Sequential 64-Bit Word Scatter into e[0 .. sys_n/8 - 1]
 * ========================================================================= */

static void mce_scatter_e_words_ct(
    uint8_t *e_out,
    uint32_t sys_n,
    const uint32_t *ind,
    uint32_t sys_t,
    uint32_t *pos_qw,
    uint64_t *pos_bit
) {
    size_t e_bytes = (size_t)(sys_n >> 3U);
    size_t e_qwords = (size_t)((sys_n + 63U) >> 6U);
    size_t i, j;

    for (j = 0U; j < (size_t)sys_t; j++) {
        uint32_t idx = ind[j];
        pos_qw[j] = idx >> 6U;
        pos_bit[j] = safe_pqc_ct_shl64(UINT64_C(1), idx & 63U);
    }

    i = 0U;
    for (; i + 4U <= e_qwords && ((i + 3U) << 3U) + 8U <= e_bytes; i += 4U) {
        uint32_t w0 = (uint32_t)(i + 0U);
        uint32_t w1 = (uint32_t)(i + 1U);
        uint32_t w2 = (uint32_t)(i + 2U);
        uint32_t w3 = (uint32_t)(i + 3U);
        uint64_t acc0 = UINT64_C(0);
        uint64_t acc1 = UINT64_C(0);
        uint64_t acc2 = UINT64_C(0);
        uint64_t acc3 = UINT64_C(0);

        for (j = 0U; j < (size_t)sys_t; j++) {
            uint32_t pq = pos_qw[j];
            uint64_t pb = pos_bit[j];
            uint64_t m0 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(pq, w0));
            uint64_t m1 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(pq, w1));
            uint64_t m2 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(pq, w2));
            uint64_t m3 = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_eq_u32(pq, w3));
            acc0 |= pb & m0;
            acc1 |= pb & m1;
            acc2 |= pb & m2;
            acc3 |= pb & m3;
        }
        mce_store_le64(&e_out[(i + 0U) << 3U], acc0);
        mce_store_le64(&e_out[(i + 1U) << 3U], acc1);
        mce_store_le64(&e_out[(i + 2U) << 3U], acc2);
        mce_store_le64(&e_out[(i + 3U) << 3U], acc3);
    }

    for (; i < e_qwords; i++) {
        uint64_t acc = UINT64_C(0);
        size_t byte_off = i << 3U;

        for (j = 0U; j < (size_t)sys_t; j++) {
            uint32_t eq32 = safe_pqc_ct_eq_u32(pos_qw[j], (uint32_t)i);
            uint64_t eq64 = safe_pqc_ct_mask64_from_u32(eq32);
            acc |= pos_bit[j] & eq64;
        }

        if (byte_off + 8U <= e_bytes) {
            mce_store_le64(&e_out[byte_off], acc);
        } else {
            /* Handles non-64-bit-multiple lengths such as 6960/8 = 870 bytes. */
            uint8_t tail[8];
            mce_store_le64(tail, acc);
            memcpy(&e_out[byte_off], tail, e_bytes - byte_off);
            safe_pqc_zeroize(tail, sizeof(tail));
        }
    }
}

/* =========================================================================
 * Block 1: Constant-Time gen_e Stream Compaction (100% PQClean KAT Parity)
 * ========================================================================= */

uint32_t safe_mceliece_compact_batch_kat_ct(
    uint32_t *ind_out,
    uint32_t *comp_keys_scratch,
    const uint8_t *batch_bytes,
    uint32_t sys_n,
    uint32_t sys_t
) {
    uint32_t gfmask;
    uint32_t batch_len;
    uint32_t valid_count = 0U;
    uint32_t dup_mask = 0U;
    uint32_t underflow_mask;
    uint32_t i;

    if (ind_out == NULL || comp_keys_scratch == NULL || batch_bytes == NULL ||
        sys_n < 2U || sys_n > SAFE_MCELIECE_MAX_N || (sys_n & 7U) != 0U ||
        sys_t == 0U || sys_t > SAFE_MCELIECE_MAX_T || sys_t > sys_n) {
        return UINT32_C(0);
    }

    gfmask = mce_gfmask_for_n(sys_n);
    batch_len = sys_t << 1U;

    /*
     * 1. Build fixed-layout 32-bit compaction keys:
     *      bit 30     : invalid_flag (0 when v < sys_n, 1 when v >= sys_n)
     *      bits 29..16: stream index i (0 .. 2*sys_t - 1)
     *      bits 15..0 : masked candidate v
     *    Sorting comp_keys_scratch[0 .. 2*sys_t - 1] via constant-time Batcher
     *    odd-even merge sort moves all valid candidates (< sys_n) ahead of all
     *    invalid candidates in their EXACT original stream order, without any
     *    per-candidate branch or secret-offset ind[count++] store.
     */
    for (i = 0U; i < batch_len; i++) {
        uint32_t v = (uint32_t)mce_load_le16(&batch_bytes[i << 1U]) & gfmask;
        uint32_t valid_mask = safe_pqc_ct_lt_u32(v, sys_n);
        uint32_t valid_bit = valid_mask & UINT32_C(1);
        uint32_t invalid_bit = UINT32_C(1) ^ valid_bit;

        valid_count += valid_bit;
        comp_keys_scratch[i] = (invalid_bit << 30U) | (i << 16U) | v;
    }

    mce_batcher_sort_u32_ct(comp_keys_scratch, (size_t)batch_len);

    /* 2. Extract the first sys_t compacted valid candidates, scrub scratch, and sort. */
    for (i = 0U; i < sys_t; i++) {
        ind_out[i] = comp_keys_scratch[i] & UINT32_C(0xFFFF);
    }
    safe_pqc_zeroize(comp_keys_scratch, (size_t)batch_len * sizeof(uint32_t));
    mce_batcher_sort_u32_ct(ind_out, (size_t)sys_t);

    /* 3. Constant-time adjacent-equality scan for collisions among first sys_t. */
    for (i = 0U; i + 1U < sys_t; i++) {
        dup_mask |= safe_pqc_ct_eq_u32(ind_out[i], ind_out[i + 1U]);
    }

    underflow_mask = safe_pqc_ct_lt_u32(valid_count, sys_t);
    return SAFE_PQC_BARRIER_U32(~(underflow_mask | dup_mask));
}

int safe_mceliece_gen_e_kat_ct_ws(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    size_t *retries_out,
    safe_mceliece_gen_e_ws_t *ws
) {
    size_t batch_bytes;
    size_t retries = 0U;

    if (e_out == NULL || rng_fn == NULL || ws == NULL ||
        sys_n < 2U || sys_n > SAFE_MCELIECE_MAX_N || (sys_n & 7U) != 0U ||
        sys_t == 0U || sys_t > SAFE_MCELIECE_MAX_T || sys_t > sys_n) {
        return -1;
    }

    batch_bytes = (size_t)sys_t << 2U; /* 2 * sys_t * sizeof(uint16_t) */

    for (;;) {
        uint32_t ok_mask;
        int accept_batch;

        if (rng_fn(ws->raw_buf, batch_bytes, rng_ctx) != 0) {
            safe_pqc_zeroize(ws, sizeof(*ws));
            return -1;
        }

        ok_mask = safe_mceliece_compact_batch_kat_ct(
            ws->ind, ws->comp_keys, ws->raw_buf, sys_n, sys_t
        );

        /* Expose ONLY the 1-bit public batch-accept/retry decision. */
        accept_batch = (int)(SAFE_PQC_BARRIER_U32(ok_mask) & UINT32_C(1));
        if (accept_batch != 0) {
            break;
        }
        retries++;
    }

    mce_scatter_e_words_ct(e_out, sys_n, ws->ind, sys_t, ws->pos_qw, ws->pos_bit);

    if (retries_out != NULL) {
        *retries_out = retries;
    }

    safe_pqc_zeroize(ws->comp_keys, ((size_t)sys_t << 1U) * sizeof(uint32_t));
    safe_pqc_zeroize(ws->ind, (size_t)sys_t * sizeof(uint32_t));
    safe_pqc_zeroize(ws->pos_qw, (size_t)sys_t * sizeof(uint32_t));
    safe_pqc_zeroize(ws->pos_bit, (size_t)sys_t * sizeof(uint64_t));
    safe_pqc_zeroize(ws->raw_buf, batch_bytes);
    return 0;
}

int safe_mceliece_gen_e_kat_ct(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    size_t *retries_out
) {
    safe_mceliece_gen_e_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_mceliece_gen_e_kat_ct_ws(
        e_out, sys_n, sys_t, rng_fn, rng_ctx, retries_out, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

/* =========================================================================
 * Block 2A: Zero-Rejection 192-Bit Robert Floyd gen_e Profile
 * ========================================================================= */

static uint32_t mce_mulhi192_le(const uint8_t *stream24, uint32_t bound_exclusive) {
    uint64_t carry = UINT64_C(0);
    uint64_t b = (uint64_t)bound_exclusive;
    size_t i;

    for (i = 0U; i < 6U; i++) {
        uint64_t limb = (uint64_t)mce_load_le32(&stream24[i << 2U]);
        uint64_t prod = limb * b + carry;
        carry = prod >> 32U;
    }
    return (uint32_t)carry;
}

int safe_mceliece_gen_e_floyd192_ct_ws(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx,
    safe_mceliece_gen_e_ws_t *ws
) {
    size_t stream_bytes;
    uint32_t k, j;

    if (e_out == NULL || rng_fn == NULL || ws == NULL ||
        sys_n < 2U || sys_n > SAFE_MCELIECE_MAX_N || (sys_n & 7U) != 0U ||
        sys_t == 0U || sys_t > SAFE_MCELIECE_MAX_T || sys_t > sys_n) {
        return -1;
    }

    stream_bytes = 24U * (size_t)sys_t;
    if (rng_fn(ws->raw_buf, stream_bytes, rng_ctx) != 0) {
        safe_pqc_zeroize(ws, sizeof(*ws));
        return -1;
    }

    for (k = 0U; k < sys_t; k++) {
        uint32_t m = sys_n - sys_t + k;
        uint32_t r = mce_mulhi192_le(&ws->raw_buf[(size_t)k * 24U], m + 1U);
        uint32_t found_mask = UINT32_C(0);

        for (j = 0U; j < k; j++) {
            found_mask |= safe_pqc_ct_eq_u32(r, ws->ind[j]);
        }
        ws->ind[k] = safe_pqc_ct_select_u32(found_mask, m, r);
    }

    mce_batcher_sort_u32_ct(ws->ind, (size_t)sys_t);
    mce_scatter_e_words_ct(e_out, sys_n, ws->ind, sys_t, ws->pos_qw, ws->pos_bit);

    safe_pqc_zeroize(ws->ind, (size_t)sys_t * sizeof(uint32_t));
    safe_pqc_zeroize(ws->pos_qw, (size_t)sys_t * sizeof(uint32_t));
    safe_pqc_zeroize(ws->pos_bit, (size_t)sys_t * sizeof(uint64_t));
    safe_pqc_zeroize(ws->raw_buf, stream_bytes);
    return 0;
}

int safe_mceliece_gen_e_floyd192_ct(
    uint8_t *e_out,
    uint32_t sys_n,
    uint32_t sys_t,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx
) {
    safe_mceliece_gen_e_ws_t ws;
    int rc;
    memset(&ws, 0, sizeof(ws));
    rc = safe_mceliece_gen_e_floyd192_ct_ws(
        e_out, sys_n, sys_t, rng_fn, rng_ctx, &ws
    );
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}

/* =========================================================================
 * Block 2B: Zero-IDIV Unsigned Benes controlbits + Full Workspace Zeroization
 * ========================================================================= */

void safe_mceliece_cbrecursion_index_nodiv(
    safe_mceliece_cb_step_t *out_idx,
    size_t pos,
    size_t step,
    uint32_t w,
    size_t n
) {
    size_t half_n;
    size_t quarter_n;
    size_t num_layers;

    if (out_idx == NULL) {
        return;
    }

    half_n = n >> 1U;
    quarter_n = n >> 2U;
    num_layers = (w >= 1U) ? ((size_t)(2U * w - 1U)) : 0U;

    out_idx->half_n = half_n;
    out_idx->quarter_n = quarter_n;
    out_idx->q_int32_offset = n + quarter_n;
    out_idx->last_layer_pos = (w >= 2U)
        ? (pos + ((size_t)(2U * w - 2U)) * step * half_n)
        : pos;
    out_idx->child0_pos = pos + step * half_n;
    out_idx->child1_pos = pos + step * half_n + step;
    out_idx->child_step = step << 1U;
    out_idx->total_cb_bytes = ((num_layers * half_n) + 7U) >> 3U;
}

SAFE_PQC_INLINE int32_t mce_int32_min_ct(int32_t a, int32_t b) {
    uint32_t m = safe_pqc_ct_lt_i32(a, b);
    return (int32_t)safe_pqc_ct_select_u32(m, (uint32_t)a, (uint32_t)b);
}

SAFE_PQC_INLINE void mce_int32_minmax_ct(int32_t *a, int32_t *b) {
    int32_t x = *a;
    int32_t y = *b;
    uint32_t swap_mask = safe_pqc_ct_lt_i32(y, x);
    uint32_t diff = swap_mask & ((uint32_t)x ^ (uint32_t)y);
    *a = (int32_t)((uint32_t)x ^ diff);
    *b = (int32_t)((uint32_t)y ^ diff);
}

static void mce_int32_sort_ct(int32_t *x, size_t n) {
    size_t top = 1U;
    size_t p, q, r, i;

    if (n < 2U) {
        return;
    }
    while (top < n - top) {
        top <<= 1U;
    }

    for (p = top; p > 0U; p >>= 1U) {
        for (i = 0U; i < n - p; i++) {
            if ((i & p) == 0U) {
                mce_int32_minmax_ct(&x[i], &x[i + p]);
            }
        }
        i = 0U;
        for (q = top; q > p; q >>= 1U) {
            for (; i < n - q; i++) {
                if ((i & p) == 0U) {
                    int32_t a = x[i + p];
                    for (r = q; r > p; r >>= 1U) {
                        mce_int32_minmax_ct(&a, &x[i + r]);
                    }
                    x[i + p] = a;
                }
            }
        }
    }
}

static void mce_cbrecursion_nodiv(
    uint8_t *out,
    size_t pos,
    size_t step,
    const int16_t *pi,
    uint32_t w,
    size_t n,
    int32_t *temp,
    int16_t *q_base
) {
    int32_t *a_arr = temp;
    int32_t *b_arr = temp + n;
    int16_t *q_arr = q_base + n;
    safe_mceliece_cb_step_t idx_info;
    size_t x, i, j, k;
    size_t cur_pos;

    if (w == 1U) {
        uint32_t bit = (uint32_t)((uint16_t)pi[0] & 1U);
        out[pos >> 3U] ^= (uint8_t)(bit << (pos & 7U));
        return;
    }

    safe_mceliece_cbrecursion_index_nodiv(&idx_info, pos, step, w, n);

    for (x = 0U; x < n; x++) {
        uint32_t hi = ((uint32_t)(uint16_t)pi[x] ^ UINT32_C(1)) & UINT32_C(0xFFFF);
        uint32_t lo = (uint32_t)(uint16_t)pi[x ^ 1U] & UINT32_C(0xFFFF);
        a_arr[x] = (int32_t)((hi << 16U) | lo);
    }
    mce_int32_sort_ct(a_arr, n);

    for (x = 0U; x < n; x++) {
        uint32_t ax = (uint32_t)a_arr[x];
        int32_t px = (int32_t)(ax & UINT32_C(0xFFFF));
        int32_t cx = mce_int32_min_ct(px, (int32_t)x);
        b_arr[x] = (int32_t)(((uint32_t)px << 16U) | ((uint32_t)cx & UINT32_C(0xFFFF)));
    }

    for (x = 0U; x < n; x++) {
        a_arr[x] = (int32_t)((((uint32_t)a_arr[x]) << 16U) | (uint32_t)x);
    }
    mce_int32_sort_ct(a_arr, n);

    for (x = 0U; x < n; x++) {
        uint32_t a_hi = ((uint32_t)a_arr[x]) << 16U;
        uint32_t b_hi = ((uint32_t)b_arr[x]) >> 16U;
        a_arr[x] = (int32_t)(a_hi + b_hi);
    }
    mce_int32_sort_ct(a_arr, n);

    if (w <= 10U) {
        for (x = 0U; x < n; x++) {
            uint32_t p10 = (((uint32_t)a_arr[x]) & UINT32_C(0xFFFF)) << 10U;
            uint32_t c10 = ((uint32_t)b_arr[x]) & UINT32_C(0x3FF);
            b_arr[x] = (int32_t)(p10 | c10);
        }

        for (i = 1U; i < (size_t)(w - 1U); i++) {
            for (x = 0U; x < n; x++) {
                uint32_t p_hi = (((uint32_t)b_arr[x]) & ~UINT32_C(0x3FF)) << 6U;
                a_arr[x] = (int32_t)(p_hi | (uint32_t)x);
            }
            mce_int32_sort_ct(a_arr, n);

            for (x = 0U; x < n; x++) {
                a_arr[x] = (int32_t)((((uint32_t)a_arr[x]) << 20U) | (uint32_t)b_arr[x]);
            }
            mce_int32_sort_ct(a_arr, n);

            for (x = 0U; x < n; x++) {
                uint32_t au = (uint32_t)a_arr[x];
                uint32_t bu = (uint32_t)b_arr[x];
                int32_t ppcpx = (int32_t)(au & UINT32_C(0xFFFFF));
                int32_t ppcx = (int32_t)((au & UINT32_C(0xFFC00)) | (bu & UINT32_C(0x3FF)));
                b_arr[x] = mce_int32_min_ct(ppcx, ppcpx);
            }
        }

        for (x = 0U; x < n; x++) {
            b_arr[x] = (int32_t)(((uint32_t)b_arr[x]) & UINT32_C(0x3FF));
        }
    } else {
        for (x = 0U; x < n; x++) {
            b_arr[x] = (int32_t)((((uint32_t)a_arr[x]) << 16U) |
                                 (((uint32_t)b_arr[x]) & UINT32_C(0xFFFF)));
        }

        for (i = 1U; i < (size_t)(w - 1U); i++) {
            for (x = 0U; x < n; x++) {
                a_arr[x] = (int32_t)((((uint32_t)b_arr[x]) & ~UINT32_C(0xFFFF)) |
                                     (uint32_t)x);
            }
            mce_int32_sort_ct(a_arr, n);

            for (x = 0U; x < n; x++) {
                a_arr[x] = (int32_t)((((uint32_t)a_arr[x]) << 16U) |
                                     (((uint32_t)b_arr[x]) & UINT32_C(0xFFFF)));
            }

            if (i < (size_t)(w - 2U)) {
                for (x = 0U; x < n; x++) {
                    b_arr[x] = (int32_t)((((uint32_t)a_arr[x]) & ~UINT32_C(0xFFFF)) |
                                         (((uint32_t)b_arr[x]) >> 16U));
                }
                mce_int32_sort_ct(b_arr, n);

                for (x = 0U; x < n; x++) {
                    b_arr[x] = (int32_t)((((uint32_t)b_arr[x]) << 16U) |
                                         (((uint32_t)a_arr[x]) & UINT32_C(0xFFFF)));
                }
            }

            mce_int32_sort_ct(a_arr, n);
            for (x = 0U; x < n; x++) {
                int32_t cpx = (int32_t)((((uint32_t)b_arr[x]) & ~UINT32_C(0xFFFF)) |
                                        (((uint32_t)a_arr[x]) & UINT32_C(0xFFFF)));
                b_arr[x] = mce_int32_min_ct(b_arr[x], cpx);
            }
        }

        for (x = 0U; x < n; x++) {
            b_arr[x] = (int32_t)(((uint32_t)b_arr[x]) & UINT32_C(0xFFFF));
        }
    }

    for (x = 0U; x < n; x++) {
        a_arr[x] = (int32_t)((((uint32_t)(uint16_t)pi[x]) << 16U) + (uint32_t)x);
    }
    mce_int32_sort_ct(a_arr, n);

    cur_pos = pos;
    for (j = 0U; j < idx_info.half_n; j++) {
        size_t x2 = j << 1U;
        uint32_t fj = ((uint32_t)b_arr[x2]) & UINT32_C(1);
        uint32_t fx = (uint32_t)x2 + fj;
        uint32_t fx1 = fx ^ UINT32_C(1);

        out[cur_pos >> 3U] ^= (uint8_t)(fj << (cur_pos & 7U));
        cur_pos += step;

        b_arr[x2] = (int32_t)((((uint32_t)a_arr[x2]) << 16U) | fx);
        b_arr[x2 + 1U] = (int32_t)((((uint32_t)a_arr[x2 + 1U]) << 16U) | fx1);
    }

    mce_int32_sort_ct(b_arr, n);

    cur_pos = idx_info.last_layer_pos;
    for (k = 0U; k < idx_info.half_n; k++) {
        size_t y2 = k << 1U;
        uint32_t lk = ((uint32_t)b_arr[y2]) & UINT32_C(1);
        uint32_t ly = (uint32_t)y2 + lk;
        uint32_t ly1 = ly ^ UINT32_C(1);

        out[cur_pos >> 3U] ^= (uint8_t)(lk << (cur_pos & 7U));
        cur_pos += step;

        a_arr[y2] = (int32_t)((ly << 16U) | (((uint32_t)b_arr[y2]) & UINT32_C(0xFFFF)));
        a_arr[y2 + 1U] = (int32_t)((ly1 << 16U) | (((uint32_t)b_arr[y2 + 1U]) & UINT32_C(0xFFFF)));
    }

    mce_int32_sort_ct(a_arr, n);

    for (j = 0U; j < idx_info.half_n; j++) {
        q_arr[j] = (int16_t)((((uint32_t)a_arr[j << 1U]) & UINT32_C(0xFFFF)) >> 1U);
        q_arr[j + idx_info.half_n] =
            (int16_t)((((uint32_t)a_arr[(j << 1U) + 1U]) & UINT32_C(0xFFFF)) >> 1U);
    }

    mce_cbrecursion_nodiv(
        out, idx_info.child0_pos, idx_info.child_step,
        q_arr, w - 1U, idx_info.half_n, temp, q_base
    );
    mce_cbrecursion_nodiv(
        out, idx_info.child1_pos, idx_info.child_step,
        q_arr + idx_info.half_n, w - 1U, idx_info.half_n, temp, q_base
    );
}

static void mce_benes_layer_bitoff(
    int16_t *p,
    const uint8_t *cb,
    size_t bit_offset,
    uint32_t s,
    size_t n
) {
    size_t stride = (size_t)1U << (s & 31U);
    size_t index = 0U;
    size_t i, j;

    for (i = 0U; i < n; i += (stride << 1U)) {
        for (j = 0U; j < stride; j++) {
            size_t bpos = bit_offset + index;
            uint32_t bit = ((uint32_t)cb[bpos >> 3U] >> (bpos & 7U)) & UINT32_C(1);
            uint32_t mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - bit);
            uint32_t diff = ((uint32_t)(uint16_t)p[i + j] ^
                             (uint32_t)(uint16_t)p[i + j + stride]) & mask;
            p[i + j] = (int16_t)((uint32_t)(uint16_t)p[i + j] ^ diff);
            p[i + j + stride] = (int16_t)((uint32_t)(uint16_t)p[i + j + stride] ^ diff);
            index++;
        }
    }
}

int safe_mceliece_controlbits_ct_ws(
    uint8_t *out,
    const int16_t *pi,
    uint32_t w,
    uint32_t n,
    safe_mceliece_cb_ws_t *ws
) {
    safe_mceliece_cb_step_t top_info;
    size_t temp_bytes;
    size_t q_bytes;
    size_t pi_bytes;
    size_t bit_off = 0U;
    uint32_t diff_acc = 0U;
    uint32_t s;
    size_t i;

    if (out == NULL || pi == NULL || ws == NULL ||
        w < 1U || w > SAFE_MCELIECE_MAX_W || n != (UINT32_C(1) << w)) {
        return -1;
    }

    temp_bytes = ((size_t)n << 1U) * sizeof(int32_t);
    q_bytes = ((size_t)n << 1U) * sizeof(int16_t);
    pi_bytes = (size_t)n * sizeof(int16_t);
    safe_mceliece_cbrecursion_index_nodiv(&top_info, 0U, 1U, w, (size_t)n);

    /* Full byte-accurate initialization (fixing upstream 4x/2x undersized memset). */
    memset(ws->temp, 0, temp_bytes);
    memset(ws->q_buf, 0, q_bytes);
    memset(ws->pi_test, 0, pi_bytes);
    memset(out, 0, top_info.total_cb_bytes);

    mce_cbrecursion_nodiv(out, 0U, 1U, pi, w, (size_t)n, ws->temp, ws->q_buf);

    for (i = 0U; i < (size_t)n; i++) {
        ws->pi_test[i] = (int16_t)i;
    }
    for (s = 0U; s < w; s++) {
        mce_benes_layer_bitoff(ws->pi_test, out, bit_off, s, (size_t)n);
        bit_off += top_info.half_n;
    }
    if (w >= 2U) {
        for (s = w - 1U; s-- > 0U;) {
            mce_benes_layer_bitoff(ws->pi_test, out, bit_off, s, (size_t)n);
            bit_off += top_info.half_n;
        }
    }

    for (i = 0U; i < (size_t)n; i++) {
        diff_acc |= (uint32_t)((uint16_t)pi[i] ^ (uint16_t)ws->pi_test[i]);
    }

    safe_pqc_zeroize(ws->temp, temp_bytes);
    safe_pqc_zeroize(ws->q_buf, q_bytes);
    safe_pqc_zeroize(ws->pi_test, pi_bytes);

    if (SAFE_PQC_BARRIER_U32(safe_pqc_ct_is_zero_u32(diff_acc)) == UINT32_C(0)) {
        safe_pqc_zeroize(out, top_info.total_cb_bytes);
        return -1;
    }
    return 0;
}

int safe_mceliece_controlbits_ct(
    uint8_t *out,
    const int16_t *pi,
    uint32_t w,
    uint32_t n
) {
    safe_mceliece_cb_ws_t ws;
    int rc;
    rc = safe_mceliece_controlbits_ct_ws(out, pi, w, n, &ws);
    safe_pqc_zeroize(&ws, sizeof(ws));
    return rc;
}
