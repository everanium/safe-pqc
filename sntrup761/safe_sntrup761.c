/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Division-free VLA-free 10-level SplitRank reciprocal wire codecs
 * (Rq_decode / Rounded_decode and Rq_encode / Rounded_encode), certified
 * 14-bit floor-reciprocal division, and DSE-resistant secret polynomial
 * workspace zeroization for OpenSSH sntrup761 (p = 761, q = 4591).
 */

#include "safe_sntrup761.h"
#include <string.h>

typedef struct {
    uint16_t len;
    uint16_t m_pref;
    uint32_t recip_pref;
    unsigned shift_pref;
    uint16_t m_last;
    uint32_t recip_last;
    unsigned shift_last;
    unsigned bytes_main;
    unsigned shift_main;
    unsigned bytes_tail;
    unsigned shift_tail;
    uint16_t wire_offset;
} sntrup_level_sched_t;

const uint16_t safe_sntrup761_tree_moduli[SAFE_SNTRUP761_NUM_TREE_MODULI] = {
    150U,   282U,   286U,   304U,   322U,   367U,   406U,   593U,
    625U,   644U,  1263U,  1280U,  1500U,  1526U,  1531U,  1557U,
   1608U,  1621U,  2188U,  3475U,  4591U,  6232U,  6400U,  9097U,
   9157U,  9470U, 10101U, 10265U, 11127U, 11468U, 11550U
};

static const sntrup_level_sched_t sntrup_rq_sched[SAFE_SNTRUP761_TREE_LEVELS] = {
    /* lv  0 */ { 761U,  4591U, SAFE_PQC_RECIP32_MUL( 4591U), SAFE_PQC_RECIP32_SHIFT( 4591U),  4591U, SAFE_PQC_RECIP32_MUL( 4591U), SAFE_PQC_RECIP32_SHIFT( 4591U), 2U, 16U, 2U, 16U,    0U },
    /* lv  1 */ { 381U,   322U, SAFE_PQC_RECIP32_MUL(  322U), SAFE_PQC_RECIP32_SHIFT(  322U),  4591U, SAFE_PQC_RECIP32_MUL( 4591U), SAFE_PQC_RECIP32_SHIFT( 4591U), 1U,  8U, 1U,  8U,  760U },
    /* lv  2 */ { 191U,   406U, SAFE_PQC_RECIP32_MUL(  406U), SAFE_PQC_RECIP32_SHIFT(  406U),  4591U, SAFE_PQC_RECIP32_MUL( 4591U), SAFE_PQC_RECIP32_SHIFT( 4591U), 1U,  8U, 1U,  8U,  950U },
    /* lv  3 */ {  96U,   644U, SAFE_PQC_RECIP32_MUL(  644U), SAFE_PQC_RECIP32_SHIFT(  644U),  4591U, SAFE_PQC_RECIP32_MUL( 4591U), SAFE_PQC_RECIP32_SHIFT( 4591U), 1U,  8U, 1U,  8U, 1045U },
    /* lv  4 */ {  48U,  1621U, SAFE_PQC_RECIP32_MUL( 1621U), SAFE_PQC_RECIP32_SHIFT( 1621U), 11550U, SAFE_PQC_RECIP32_MUL(11550U), SAFE_PQC_RECIP32_SHIFT(11550U), 1U,  8U, 2U, 16U, 1093U },
    /* lv  5 */ {  24U, 10265U, SAFE_PQC_RECIP32_MUL(10265U), SAFE_PQC_RECIP32_SHIFT(10265U),   286U, SAFE_PQC_RECIP32_MUL(  286U), SAFE_PQC_RECIP32_SHIFT(  286U), 2U, 16U, 1U,  8U, 1118U },
    /* lv  6 */ {  12U,  1608U, SAFE_PQC_RECIP32_MUL( 1608U), SAFE_PQC_RECIP32_SHIFT( 1608U), 11468U, SAFE_PQC_RECIP32_MUL(11468U), SAFE_PQC_RECIP32_SHIFT(11468U), 1U,  8U, 2U, 16U, 1141U },
    /* lv  7 */ {   6U, 10101U, SAFE_PQC_RECIP32_MUL(10101U), SAFE_PQC_RECIP32_SHIFT(10101U),   282U, SAFE_PQC_RECIP32_MUL(  282U), SAFE_PQC_RECIP32_SHIFT(  282U), 2U, 16U, 1U,  8U, 1148U },
    /* lv  8 */ {   3U,  1557U, SAFE_PQC_RECIP32_MUL( 1557U), SAFE_PQC_RECIP32_SHIFT( 1557U), 11127U, SAFE_PQC_RECIP32_MUL(11127U), SAFE_PQC_RECIP32_SHIFT(11127U), 1U,  8U, 1U,  8U, 1153U },
    /* lv  9 */ {   2U,  9470U, SAFE_PQC_RECIP32_MUL( 9470U), SAFE_PQC_RECIP32_SHIFT( 9470U), 11127U, SAFE_PQC_RECIP32_MUL(11127U), SAFE_PQC_RECIP32_SHIFT(11127U), 2U, 16U, 2U, 16U, 1154U },
    /* lv 10 */ {   1U,  1608U, SAFE_PQC_RECIP32_MUL( 1608U), SAFE_PQC_RECIP32_SHIFT( 1608U),  1608U, SAFE_PQC_RECIP32_MUL( 1608U), SAFE_PQC_RECIP32_SHIFT( 1608U), 2U,  0U, 2U,  0U, 1156U }
};

static const sntrup_level_sched_t sntrup_rounded_sched[SAFE_SNTRUP761_TREE_LEVELS] = {
    /* lv  0 */ { 761U,  1531U, SAFE_PQC_RECIP32_MUL( 1531U), SAFE_PQC_RECIP32_SHIFT( 1531U),  1531U, SAFE_PQC_RECIP32_MUL( 1531U), SAFE_PQC_RECIP32_SHIFT( 1531U), 1U,  8U, 1U,  8U,    0U },
    /* lv  1 */ { 381U,  9157U, SAFE_PQC_RECIP32_MUL( 9157U), SAFE_PQC_RECIP32_SHIFT( 9157U),  1531U, SAFE_PQC_RECIP32_MUL( 1531U), SAFE_PQC_RECIP32_SHIFT( 1531U), 2U, 16U, 2U, 16U,  380U },
    /* lv  2 */ { 191U,  1280U, SAFE_PQC_RECIP32_MUL( 1280U), SAFE_PQC_RECIP32_SHIFT( 1280U),  1531U, SAFE_PQC_RECIP32_MUL( 1531U), SAFE_PQC_RECIP32_SHIFT( 1531U), 1U,  8U, 1U,  8U,  760U },
    /* lv  3 */ {  96U,  6400U, SAFE_PQC_RECIP32_MUL( 6400U), SAFE_PQC_RECIP32_SHIFT( 6400U),  1531U, SAFE_PQC_RECIP32_MUL( 1531U), SAFE_PQC_RECIP32_SHIFT( 1531U), 2U, 16U, 2U, 16U,  855U },
    /* lv  4 */ {  48U,   625U, SAFE_PQC_RECIP32_MUL(  625U), SAFE_PQC_RECIP32_SHIFT(  625U),   150U, SAFE_PQC_RECIP32_MUL(  150U), SAFE_PQC_RECIP32_SHIFT(  150U), 1U,  8U, 1U,  8U,  951U },
    /* lv  5 */ {  24U,  1526U, SAFE_PQC_RECIP32_MUL( 1526U), SAFE_PQC_RECIP32_SHIFT( 1526U),   367U, SAFE_PQC_RECIP32_MUL(  367U), SAFE_PQC_RECIP32_SHIFT(  367U), 1U,  8U, 1U,  8U,  975U },
    /* lv  6 */ {  12U,  9097U, SAFE_PQC_RECIP32_MUL( 9097U), SAFE_PQC_RECIP32_SHIFT( 9097U),  2188U, SAFE_PQC_RECIP32_MUL( 2188U), SAFE_PQC_RECIP32_SHIFT( 2188U), 2U, 16U, 2U, 16U,  987U },
    /* lv  7 */ {   6U,  1263U, SAFE_PQC_RECIP32_MUL( 1263U), SAFE_PQC_RECIP32_SHIFT( 1263U),   304U, SAFE_PQC_RECIP32_MUL(  304U), SAFE_PQC_RECIP32_SHIFT(  304U), 1U,  8U, 1U,  8U,  999U },
    /* lv  8 */ {   3U,  6232U, SAFE_PQC_RECIP32_MUL( 6232U), SAFE_PQC_RECIP32_SHIFT( 6232U),  1500U, SAFE_PQC_RECIP32_MUL( 1500U), SAFE_PQC_RECIP32_SHIFT( 1500U), 2U, 16U, 2U, 16U, 1002U },
    /* lv  9 */ {   2U,   593U, SAFE_PQC_RECIP32_MUL(  593U), SAFE_PQC_RECIP32_SHIFT(  593U),  1500U, SAFE_PQC_RECIP32_MUL( 1500U), SAFE_PQC_RECIP32_SHIFT( 1500U), 1U,  8U, 1U,  8U, 1004U },
    /* lv 10 */ {   1U,  3475U, SAFE_PQC_RECIP32_MUL( 3475U), SAFE_PQC_RECIP32_SHIFT( 3475U),  3475U, SAFE_PQC_RECIP32_MUL( 3475U), SAFE_PQC_RECIP32_SHIFT( 3475U), 2U,  0U, 2U,  0U, 1005U }
};

/*
 * Fast certified single-correction floor-reciprocal divmod for public tree
 * schedule entries where shift is a public constant in [0, 15].
 */
SAFE_PQC_INLINE void sntrup_sched_divmod(
    uint32_t n,
    uint32_t d,
    uint32_t recip,
    unsigned shift,
    uint32_t *q_out,
    uint16_t *r_out
) {
    uint32_t hi = (uint32_t)(((uint64_t)n * (uint64_t)recip) >> 32);
    uint32_t q = hi >> shift;
    uint32_t r = n - q * d;
    uint32_t corr = safe_pqc_ct_le_u32(d, r);
    q += corr & UINT32_C(1);
    r -= d & corr;
    *q_out = q;
    *r_out = (uint16_t)r;
}

void safe_sntrup761_divmod_u14(
    uint32_t *q_out,
    uint16_t *r_out,
    uint32_t x,
    uint16_t m
) {
    safe_pqc_recip32_t rc;
    uint32_t q = 0U;
    uint32_t r = 0U;

    safe_pqc_recip32_init(&rc, (uint32_t)m);
    safe_pqc_recip32_apply(x, &rc, &q, &r);
    safe_pqc_zeroize(&rc, sizeof(rc));

    if (q_out != NULL) {
        *q_out = q;
    }
    if (r_out != NULL) {
        *r_out = (uint16_t)r;
    }
}

uint16_t safe_sntrup761_mod_u14(uint32_t x, uint16_t m) {
    uint32_t q = 0U;
    uint16_t r = 0U;
    safe_sntrup761_divmod_u14(&q, &r, x, m);
    (void)q;
    return r;
}

static void sntrup_decode_tree_ct(
    uint16_t out_u16[SAFE_SNTRUP761_P],
    const uint8_t *s,
    const sntrup_level_sched_t sched[SAFE_SNTRUP761_TREE_LEVELS]
) {
    uint16_t buf_a[SAFE_SNTRUP761_P] = {0};
    uint16_t buf_b[SAFE_SNTRUP761_P] = {0};
    uint16_t *cur = buf_a;
    uint16_t *nxt = buf_b;
    int lv;

    /* Base leaf level 10 (len == 1, 2 wire bytes) */
    {
        const sntrup_level_sched_t *top = &sched[10];
        uint32_t pos = (uint32_t)top->wire_offset;
        uint32_t raw = (uint32_t)s[pos] | ((uint32_t)s[pos + 1U] << 8);
        uint32_t q_unused = 0U;
        uint16_t r0 = 0U;
        sntrup_sched_divmod(raw, top->m_pref, top->recip_pref, top->shift_pref, &q_unused, &r0);
        (void)q_unused;
        cur[0] = r0;
    }

    /* Unwind levels 9 down to 0 iteratively with zero recursion and zero VLAs */
    for (lv = 9; lv >= 0; lv--) {
        const sntrup_level_sched_t *st = &sched[lv];
        uint32_t n = (uint32_t)st->len;
        uint32_t pairs = n >> 1;
        uint32_t pos = (uint32_t)st->wire_offset;
        uint32_t mp = (uint32_t)st->m_pref;
        uint32_t rp = st->recip_pref;
        unsigned sp = st->shift_pref;
        unsigned b_main = st->bytes_main;
        unsigned sh_main = st->shift_main;
        uint32_t p_idx;
        uint16_t *tmp_ptr;

        /* Fast inner loop over uniform prefix pairs 0 .. pairs - 2 */
        for (p_idx = 0U; p_idx + 1U < pairs; p_idx++) {
            uint32_t br;
            uint32_t r_comb;
            uint32_t r1 = 0U;
            uint32_t q_unused = 0U;
            uint16_t r0 = 0U;
            uint16_t r1_mod = 0U;

            if (b_main == 2U) {
                br = (uint32_t)s[pos] | ((uint32_t)s[pos + 1U] << 8);
                pos += 2U;
            } else if (b_main == 1U) {
                br = (uint32_t)s[pos];
                pos += 1U;
            } else {
                br = 0U;
            }

            r_comb = br + ((uint32_t)cur[p_idx] << sh_main);
            sntrup_sched_divmod(r_comb, mp, rp, sp, &r1, &r0);
            sntrup_sched_divmod(r1, mp, rp, sp, &q_unused, &r1_mod);
            (void)q_unused;
            nxt[2U * p_idx]      = r0;
            nxt[2U * p_idx + 1U] = r1_mod;
        }

        /* Tail pair p_idx = pairs - 1 */
        {
            uint32_t tail_idx = pairs - 1U;
            uint32_t br;
            uint32_t r_comb;
            uint32_t r1 = 0U;
            uint32_t q_unused = 0U;
            uint16_t r0 = 0U;
            uint16_t r1_mod = 0U;

            if (st->bytes_tail == 2U) {
                br = (uint32_t)s[pos] | ((uint32_t)s[pos + 1U] << 8);
            } else if (st->bytes_tail == 1U) {
                br = (uint32_t)s[pos];
            } else {
                br = 0U;
            }

            r_comb = br + ((uint32_t)cur[tail_idx] << st->shift_tail);
            sntrup_sched_divmod(r_comb, mp, rp, sp, &r1, &r0);

            if ((n & 1U) == 0U) {
                sntrup_sched_divmod(r1, st->m_last, st->recip_last, st->shift_last, &q_unused, &r1_mod);
            } else {
                sntrup_sched_divmod(r1, mp, rp, sp, &q_unused, &r1_mod);
            }
            (void)q_unused;

            nxt[2U * tail_idx]      = r0;
            nxt[2U * tail_idx + 1U] = r1_mod;
        }

        if ((n & 1U) != 0U) {
            nxt[n - 1U] = cur[pairs];
        }

        tmp_ptr = cur;
        cur = nxt;
        nxt = tmp_ptr;
    }

    memcpy(out_u16, cur, SAFE_SNTRUP761_P * sizeof(uint16_t));
    safe_pqc_zeroize(buf_a, sizeof(buf_a));
    safe_pqc_zeroize(buf_b, sizeof(buf_b));
}

static void sntrup_encode_tree_ct(
    uint8_t *s,
    const uint16_t in_u16[SAFE_SNTRUP761_P],
    const sntrup_level_sched_t sched[SAFE_SNTRUP761_TREE_LEVELS]
) {
    uint16_t buf_a[SAFE_SNTRUP761_P] = {0};
    uint16_t buf_b[SAFE_SNTRUP761_P] = {0};
    uint16_t *cur = buf_a;
    uint16_t *nxt = buf_b;
    unsigned int lv;

    memcpy(cur, in_u16, SAFE_SNTRUP761_P * sizeof(uint16_t));

    for (lv = 0U; lv < 10U; lv++) {
        const sntrup_level_sched_t *st = &sched[lv];
        uint32_t n = (uint32_t)st->len;
        uint32_t pairs = n >> 1;
        uint32_t pos = (uint32_t)st->wire_offset;
        uint32_t mp = (uint32_t)st->m_pref;
        uint32_t p_idx;
        uint16_t *tmp_ptr;

        for (p_idx = 0U; p_idx < pairs; p_idx++) {
            unsigned nb = (p_idx + 1U == pairs) ? st->bytes_tail : st->bytes_main;
            uint32_t comb = (uint32_t)cur[2U * p_idx] +
                            (uint32_t)cur[2U * p_idx + 1U] * mp;

            if (nb == 2U) {
                s[pos]      = (uint8_t)comb;
                s[pos + 1U] = (uint8_t)(comb >> 8);
                pos += 2U;
                comb >>= 16;
            } else if (nb == 1U) {
                s[pos] = (uint8_t)comb;
                pos += 1U;
                comb >>= 8;
            }
            nxt[p_idx] = (uint16_t)comb;
        }

        if ((n & 1U) != 0U) {
            nxt[pairs] = cur[n - 1U];
        }

        tmp_ptr = cur;
        cur = nxt;
        nxt = tmp_ptr;
    }

    {
        uint32_t pos = (uint32_t)sched[10].wire_offset;
        s[pos]      = (uint8_t)cur[0];
        s[pos + 1U] = (uint8_t)(cur[0] >> 8);
    }

    safe_pqc_zeroize(buf_a, sizeof(buf_a));
    safe_pqc_zeroize(buf_b, sizeof(buf_b));
}

void safe_sntrup761_rq_decode(
    int16_t r[SAFE_SNTRUP761_P],
    const uint8_t s[SAFE_SNTRUP761_RQ_BYTES]
) {
    uint16_t dec[SAFE_SNTRUP761_P];
    size_t i;

    if (r == NULL || s == NULL) {
        return;
    }
    sntrup_decode_tree_ct(dec, s, sntrup_rq_sched);
    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        r[i] = (int16_t)((int32_t)dec[i] - SAFE_SNTRUP761_Q12);
    }
    safe_pqc_zeroize(dec, sizeof(dec));
}

void safe_sntrup761_rounded_decode(
    int16_t r[SAFE_SNTRUP761_P],
    const uint8_t s[SAFE_SNTRUP761_ROUNDED_BYTES]
) {
    uint16_t dec[SAFE_SNTRUP761_P];
    size_t i;

    if (r == NULL || s == NULL) {
        return;
    }
    sntrup_decode_tree_ct(dec, s, sntrup_rounded_sched);
    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        r[i] = (int16_t)((int32_t)dec[i] * 3 - SAFE_SNTRUP761_Q12);
    }
    safe_pqc_zeroize(dec, sizeof(dec));
}

void safe_sntrup761_rq_encode(
    uint8_t s[SAFE_SNTRUP761_RQ_BYTES],
    const int16_t r[SAFE_SNTRUP761_P]
) {
    uint16_t enc[SAFE_SNTRUP761_P];
    size_t i;

    if (s == NULL || r == NULL) {
        return;
    }
    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        enc[i] = (uint16_t)((int32_t)r[i] + SAFE_SNTRUP761_Q12);
    }
    sntrup_encode_tree_ct(s, enc, sntrup_rq_sched);
    safe_pqc_zeroize(enc, sizeof(enc));
}

void safe_sntrup761_rounded_encode(
    uint8_t s[SAFE_SNTRUP761_ROUNDED_BYTES],
    const int16_t r[SAFE_SNTRUP761_P]
) {
    uint16_t enc[SAFE_SNTRUP761_P];
    size_t i;

    if (s == NULL || r == NULL) {
        return;
    }
    for (i = 0U; i < SAFE_SNTRUP761_P; i++) {
        enc[i] = (uint16_t)(((uint32_t)((int32_t)r[i] + SAFE_SNTRUP761_Q12) * UINT32_C(10923)) >> 15);
    }
    sntrup_encode_tree_ct(s, enc, sntrup_rounded_sched);
    safe_pqc_zeroize(enc, sizeof(enc));
}

void safe_sntrup761_wipe_secret_workspace(
    int8_t *f,
    int8_t *ginv,
    int8_t *r,
    size_t stack_bytes
) {
    if (f != NULL) {
        safe_pqc_zeroize(f, SAFE_SNTRUP761_P * sizeof(int8_t));
    }
    if (ginv != NULL) {
        safe_pqc_zeroize(ginv, SAFE_SNTRUP761_P * sizeof(int8_t));
    }
    if (r != NULL) {
        safe_pqc_zeroize(r, SAFE_SNTRUP761_P * sizeof(int8_t));
    }
    if (stack_bytes > 0U) {
        safe_pqc_wipe_stack(stack_bytes);
    }
}
