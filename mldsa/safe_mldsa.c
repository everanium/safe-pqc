/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Full-scan constant-time polynomial infinity-norm verification, branchless
 * LowBits overflow hint generation, constant-time linear-sweep SampleInBall
 * challenge sampling, branchless monotone barrel-compaction RejBoundedPoly
 * secret key expansion, and DSE-resistant signing frame zeroization for ML-DSA
 * (NIST FIPS 204: ML-DSA-44, ML-DSA-65, ML-DSA-87).
 */

#include "safe_mldsa.h"
#include <string.h>

/* =========================================================================
 * Block 1: Full-Scan Constant-Time Infinity-Norm Verification
 * ========================================================================= */

int safe_mldsa_poly_chknorm_ct(const int32_t a[SAFE_MLDSA_N], int32_t B) {
    uint32_t bad_bound;
    uint32_t ub;
    uint32_t acc = 0U;
    size_t i;

    if (a == NULL) {
        return 1;
    }

    bad_bound = safe_pqc_ct_le_i32(B, 0) |
                safe_pqc_ct_lt_i32(SAFE_MLDSA_MAX_NORM_BOUND, B);
    ub = (uint32_t)B;

    for (i = 0U; i < SAFE_MLDSA_N; i++) {
        uint32_t ux = (uint32_t)a[i];
        uint32_t sign_mask = SAFE_PQC_BARRIER_U32(UINT32_C(0) - (ux >> 31));
        uint32_t abs_u = (ux ^ sign_mask) - sign_mask;
        acc |= safe_pqc_ct_le_u32(ub, abs_u);
    }

    return (int)((bad_bound | acc) & UINT32_C(1));
}

int safe_mldsa_polyvec_chknorm_ct(
    const int32_t *vec,
    size_t poly_count,
    int32_t B
) {
    uint32_t acc = 0U;
    size_t k;

    if (vec == NULL) {
        return 1;
    }
    for (k = 0U; k < poly_count; k++) {
        acc |= (uint32_t)safe_mldsa_poly_chknorm_ct(&vec[k * SAFE_MLDSA_N], B);
    }
    return (int)(acc & UINT32_C(1));
}

/* =========================================================================
 * Block 2a: Branchless LowBits Overflow Hint Generation
 * ========================================================================= */

unsigned int safe_mldsa_make_hint_ct(int32_t a0, int32_t a1, int32_t gamma2) {
    uint32_t gt = safe_pqc_ct_lt_i32(gamma2, a0);
    uint32_t lt = safe_pqc_ct_lt_i32(a0, -gamma2);
    uint32_t eq_neg = safe_pqc_ct_eq_u32((uint32_t)a0, (uint32_t)(-gamma2));
    uint32_t a1_nz = ~safe_pqc_ct_is_zero_u32((uint32_t)a1);
    uint32_t mask = gt | lt | (eq_neg & a1_nz);
    return (unsigned int)(mask & UINT32_C(1));
}

unsigned int safe_mldsa_poly_make_hint_ct(
    int32_t h[SAFE_MLDSA_N],
    const int32_t a0[SAFE_MLDSA_N],
    const int32_t a1[SAFE_MLDSA_N],
    int32_t gamma2
) {
    unsigned int weight = 0U;
    size_t i;

    if (h == NULL || a0 == NULL || a1 == NULL) {
        return 0U;
    }

    for (i = 0U; i < SAFE_MLDSA_N; i++) {
        unsigned int bit = safe_mldsa_make_hint_ct(a0[i], a1[i], gamma2);
        h[i] = (int32_t)bit;
        weight += bit;
    }
    return weight;
}

/* =========================================================================
 * Internal Division-Free Endian-Clean FIPS 202 SHAKE256 Sponge
 * ========================================================================= */

#define MLDSA_ROL64(a, off) (((a) << (off)) ^ ((a) >> (64U - (off))))

static const uint64_t mldsa_keccak_rc[24] = {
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

SAFE_PQC_INLINE uint64_t mldsa_load_le64(const uint8_t x[8]) {
    return (uint64_t)x[0] |
           ((uint64_t)x[1] << 8) |
           ((uint64_t)x[2] << 16) |
           ((uint64_t)x[3] << 24) |
           ((uint64_t)x[4] << 32) |
           ((uint64_t)x[5] << 40) |
           ((uint64_t)x[6] << 48) |
           ((uint64_t)x[7] << 56);
}

SAFE_PQC_INLINE void mldsa_store_le64(uint8_t x[8], uint64_t u) {
    x[0] = (uint8_t)u;
    x[1] = (uint8_t)(u >> 8);
    x[2] = (uint8_t)(u >> 16);
    x[3] = (uint8_t)(u >> 24);
    x[4] = (uint8_t)(u >> 32);
    x[5] = (uint8_t)(u >> 40);
    x[6] = (uint8_t)(u >> 48);
    x[7] = (uint8_t)(u >> 56);
}

static void mldsa_keccak_f1600(uint64_t state[25]) {
    unsigned int round;
    uint64_t Aba = state[0],  Abe = state[1],  Abi = state[2],  Abo = state[3],  Abu = state[4];
    uint64_t Aga = state[5],  Age = state[6],  Agi = state[7],  Ago = state[8],  Agu = state[9];
    uint64_t Aka = state[10], Ake = state[11], Aki = state[12], Ako = state[13], Aku = state[14];
    uint64_t Ama = state[15], Ame = state[16], Ami = state[17], Amo = state[18], Amu = state[19];
    uint64_t Asa = state[20], Ase = state[21], Asi = state[22], Aso = state[23], Asu = state[24];

    for (round = 0U; round < 24U; round += 2U) {
        uint64_t BCa, BCe, BCi, BCo, BCu;
        uint64_t Da, De, Di, Do, Du;
        uint64_t Eba, Ebe, Ebi, Ebo, Ebu;
        uint64_t Ega, Ege, Egi, Ego, Egu;
        uint64_t Eka, Eke, Eki, Eko, Eku;
        uint64_t Ema, Eme, Emi, Emo, Emu;
        uint64_t Esa, Ese, Esi, Eso, Esu;

        BCa = Aba ^ Aga ^ Aka ^ Ama ^ Asa;
        BCe = Abe ^ Age ^ Ake ^ Ame ^ Ase;
        BCi = Abi ^ Agi ^ Aki ^ Ami ^ Asi;
        BCo = Abo ^ Ago ^ Ako ^ Amo ^ Aso;
        BCu = Abu ^ Agu ^ Aku ^ Amu ^ Asu;

        Da = BCu ^ MLDSA_ROL64(BCe, 1U);
        De = BCa ^ MLDSA_ROL64(BCi, 1U);
        Di = BCe ^ MLDSA_ROL64(BCo, 1U);
        Do = BCi ^ MLDSA_ROL64(BCu, 1U);
        Du = BCo ^ MLDSA_ROL64(BCa, 1U);

        Aba ^= Da; BCa = Aba;
        Age ^= De; BCe = MLDSA_ROL64(Age, 44U);
        Aki ^= Di; BCi = MLDSA_ROL64(Aki, 43U);
        Amo ^= Do; BCo = MLDSA_ROL64(Amo, 21U);
        Asu ^= Du; BCu = MLDSA_ROL64(Asu, 14U);
        Eba = BCa ^ ((~BCe) & BCi) ^ mldsa_keccak_rc[round];
        Ebe = BCe ^ ((~BCi) & BCo);
        Ebi = BCi ^ ((~BCo) & BCu);
        Ebo = BCo ^ ((~BCu) & BCa);
        Ebu = BCu ^ ((~BCa) & BCe);

        Abo ^= Do; BCa = MLDSA_ROL64(Abo, 28U);
        Agu ^= Du; BCe = MLDSA_ROL64(Agu, 20U);
        Aka ^= Da; BCi = MLDSA_ROL64(Aka, 3U);
        Ame ^= De; BCo = MLDSA_ROL64(Ame, 45U);
        Asi ^= Di; BCu = MLDSA_ROL64(Asi, 61U);
        Ega = BCa ^ ((~BCe) & BCi);
        Ege = BCe ^ ((~BCi) & BCo);
        Egi = BCi ^ ((~BCo) & BCu);
        Ego = BCo ^ ((~BCu) & BCa);
        Egu = BCu ^ ((~BCa) & BCe);

        Abe ^= De; BCa = MLDSA_ROL64(Abe, 1U);
        Agi ^= Di; BCe = MLDSA_ROL64(Agi, 6U);
        Ako ^= Do; BCi = MLDSA_ROL64(Ako, 25U);
        Amu ^= Du; BCo = MLDSA_ROL64(Amu, 8U);
        Asa ^= Da; BCu = MLDSA_ROL64(Asa, 18U);
        Eka = BCa ^ ((~BCe) & BCi);
        Eke = BCe ^ ((~BCi) & BCo);
        Eki = BCi ^ ((~BCo) & BCu);
        Eko = BCo ^ ((~BCu) & BCa);
        Eku = BCu ^ ((~BCa) & BCe);

        Abu ^= Du; BCa = MLDSA_ROL64(Abu, 27U);
        Aga ^= Da; BCe = MLDSA_ROL64(Aga, 36U);
        Ake ^= De; BCi = MLDSA_ROL64(Ake, 10U);
        Ami ^= Di; BCo = MLDSA_ROL64(Ami, 15U);
        Aso ^= Do; BCu = MLDSA_ROL64(Aso, 56U);
        Ema = BCa ^ ((~BCe) & BCi);
        Eme = BCe ^ ((~BCi) & BCo);
        Emi = BCi ^ ((~BCo) & BCu);
        Emo = BCo ^ ((~BCu) & BCa);
        Emu = BCu ^ ((~BCa) & BCe);

        Abi ^= Di; BCa = MLDSA_ROL64(Abi, 62U);
        Ago ^= Do; BCe = MLDSA_ROL64(Ago, 55U);
        Aku ^= Du; BCi = MLDSA_ROL64(Aku, 39U);
        Ama ^= Da; BCo = MLDSA_ROL64(Ama, 41U);
        Ase ^= De; BCu = MLDSA_ROL64(Ase, 2U);
        Esa = BCa ^ ((~BCe) & BCi);
        Ese = BCe ^ ((~BCi) & BCo);
        Esi = BCi ^ ((~BCo) & BCu);
        Eso = BCo ^ ((~BCu) & BCa);
        Esu = BCu ^ ((~BCa) & BCe);

        BCa = Eba ^ Ega ^ Eka ^ Ema ^ Esa;
        BCe = Ebe ^ Ege ^ Eke ^ Eme ^ Ese;
        BCi = Ebi ^ Egi ^ Eki ^ Emi ^ Esi;
        BCo = Ebo ^ Ego ^ Eko ^ Emo ^ Eso;
        BCu = Ebu ^ Egu ^ Eku ^ Emu ^ Esu;

        Da = BCu ^ MLDSA_ROL64(BCe, 1U);
        De = BCa ^ MLDSA_ROL64(BCi, 1U);
        Di = BCe ^ MLDSA_ROL64(BCo, 1U);
        Do = BCi ^ MLDSA_ROL64(BCu, 1U);
        Du = BCo ^ MLDSA_ROL64(BCa, 1U);

        Eba ^= Da; BCa = Eba;
        Ege ^= De; BCe = MLDSA_ROL64(Ege, 44U);
        Eki ^= Di; BCi = MLDSA_ROL64(Eki, 43U);
        Emo ^= Do; BCo = MLDSA_ROL64(Emo, 21U);
        Esu ^= Du; BCu = MLDSA_ROL64(Esu, 14U);
        Aba = BCa ^ ((~BCe) & BCi) ^ mldsa_keccak_rc[round + 1U];
        Abe = BCe ^ ((~BCi) & BCo);
        Abi = BCi ^ ((~BCo) & BCu);
        Abo = BCo ^ ((~BCu) & BCa);
        Abu = BCu ^ ((~BCa) & BCe);

        Ebo ^= Do; BCa = MLDSA_ROL64(Ebo, 28U);
        Egu ^= Du; BCe = MLDSA_ROL64(Egu, 20U);
        Eka ^= Da; BCi = MLDSA_ROL64(Eka, 3U);
        Eme ^= De; BCo = MLDSA_ROL64(Eme, 45U);
        Esi ^= Di; BCu = MLDSA_ROL64(Esi, 61U);
        Aga = BCa ^ ((~BCe) & BCi);
        Age = BCe ^ ((~BCi) & BCo);
        Agi = BCi ^ ((~BCo) & BCu);
        Ago = BCo ^ ((~BCu) & BCa);
        Agu = BCu ^ ((~BCa) & BCe);

        Ebe ^= De; BCa = MLDSA_ROL64(Ebe, 1U);
        Egi ^= Di; BCe = MLDSA_ROL64(Egi, 6U);
        Eko ^= Do; BCi = MLDSA_ROL64(Eko, 25U);
        Emu ^= Du; BCo = MLDSA_ROL64(Emu, 8U);
        Esa ^= Da; BCu = MLDSA_ROL64(Esa, 18U);
        Aka = BCa ^ ((~BCe) & BCi);
        Ake = BCe ^ ((~BCi) & BCo);
        Aki = BCi ^ ((~BCo) & BCu);
        Ako = BCo ^ ((~BCu) & BCa);
        Aku = BCu ^ ((~BCa) & BCe);

        Ebu ^= Du; BCa = MLDSA_ROL64(Ebu, 27U);
        Ega ^= Da; BCe = MLDSA_ROL64(Ega, 36U);
        Eke ^= De; BCi = MLDSA_ROL64(Eke, 10U);
        Emi ^= Di; BCo = MLDSA_ROL64(Emi, 15U);
        Eso ^= Do; BCu = MLDSA_ROL64(Eso, 56U);
        Ama = BCa ^ ((~BCe) & BCi);
        Ame = BCe ^ ((~BCi) & BCo);
        Ami = BCi ^ ((~BCo) & BCu);
        Amo = BCo ^ ((~BCu) & BCa);
        Amu = BCu ^ ((~BCa) & BCe);

        Ebi ^= Di; BCa = MLDSA_ROL64(Ebi, 62U);
        Ego ^= Do; BCe = MLDSA_ROL64(Ego, 55U);
        Eku ^= Du; BCi = MLDSA_ROL64(Eku, 39U);
        Ema ^= Da; BCo = MLDSA_ROL64(Ema, 41U);
        Ese ^= De; BCu = MLDSA_ROL64(Ese, 2U);
        Asa = BCa ^ ((~BCe) & BCi);
        Ase = BCe ^ ((~BCi) & BCo);
        Asi = BCi ^ ((~BCo) & BCu);
        Aso = BCo ^ ((~BCu) & BCa);
        Asu = BCu ^ ((~BCa) & BCe);
    }

    state[0]  = Aba; state[1]  = Abe; state[2]  = Abi; state[3]  = Abo; state[4]  = Abu;
    state[5]  = Aga; state[6]  = Age; state[7]  = Agi; state[8]  = Ago; state[9]  = Agu;
    state[10] = Aka; state[11] = Ake; state[12] = Aki; state[13] = Ako; state[14] = Aku;
    state[15] = Ama; state[16] = Ame; state[17] = Ami; state[18] = Amo; state[19] = Amu;
    state[20] = Asa; state[21] = Ase; state[22] = Asi; state[23] = Aso; state[24] = Asu;
}

static void mldsa_shake256_absorb_once(
    uint64_t state[25],
    const uint8_t *in,
    size_t inlen
) {
    uint8_t tail[SAFE_MLDSA_SHAKE256_RATE];
    size_t i;

    memset(state, 0, 25U * sizeof(uint64_t));

    while (inlen >= SAFE_MLDSA_SHAKE256_RATE) {
        for (i = 0U; i < 17U; i++) {
            state[i] ^= mldsa_load_le64(&in[8U * i]);
        }
        mldsa_keccak_f1600(state);
        in += SAFE_MLDSA_SHAKE256_RATE;
        inlen -= SAFE_MLDSA_SHAKE256_RATE;
    }

    memset(tail, 0, sizeof(tail));
    if (inlen > 0U) {
        memcpy(tail, in, inlen);
    }
    tail[inlen] ^= UINT8_C(0x1f);
    tail[SAFE_MLDSA_SHAKE256_RATE - 1U] ^= UINT8_C(0x80);

    for (i = 0U; i < 17U; i++) {
        state[i] ^= mldsa_load_le64(&tail[8U * i]);
    }
    safe_pqc_zeroize(tail, sizeof(tail));
}

static void mldsa_shake256_squeezeblocks(
    uint8_t *out,
    size_t nblocks,
    uint64_t state[25]
) {
    size_t b;
    size_t i;

    for (b = 0U; b < nblocks; b++) {
        mldsa_keccak_f1600(state);
        for (i = 0U; i < 17U; i++) {
            mldsa_store_le64(&out[8U * i], state[i]);
        }
        out += SAFE_MLDSA_SHAKE256_RATE;
    }
}

/* =========================================================================
 * Block 2b: Constant-Time FIPS 204 SampleInBall Masked Challenge Scatter
 * ========================================================================= */

static uint32_t mldsa_extract_ball_positions_ct(
    uint32_t b_arr[60],
    uint32_t acc_count,
    unsigned int tau,
    const uint8_t *stream,
    size_t stream_len
) {
    uint32_t base_i = SAFE_MLDSA_N - (uint32_t)tau;
    size_t k;

    for (k = 0U; k < stream_len; k++) {
        uint32_t x = (uint32_t)stream[k];
        uint32_t cur_i = base_i + acc_count;
        uint32_t need = safe_pqc_ct_lt_u32(acc_count, (uint32_t)tau);
        uint32_t ok = safe_pqc_ct_le_u32(x, cur_i) & need;
        uint32_t t;

        for (t = 0U; t < (uint32_t)tau; t++) {
            uint32_t hit = ok & safe_pqc_ct_eq_u32(t, acc_count);
            b_arr[t] = safe_pqc_ct_select_u32(hit, x, b_arr[t]);
        }
        acc_count += ok & UINT32_C(1);
    }
    return acc_count;
}

void safe_mldsa_sample_in_ball_ct(
    int32_t c[SAFE_MLDSA_N],
    const uint8_t *seed,
    size_t seedlen,
    unsigned int tau
) {
    uint64_t sponge[25];
    uint8_t buf[4U * SAFE_MLDSA_SHAKE256_RATE];
    uint32_t b_arr[60];
    uint64_t signs;
    uint32_t i;

    if (c == NULL || seed == NULL || tau == 0U || tau > 60U) {
        return;
    }

    memset(b_arr, 0, sizeof(b_arr));
    mldsa_shake256_absorb_once(sponge, seed, seedlen);

    /*
     * Fixed upfront squeeze of 4 SHAKE256 blocks (544 bytes: 8 sign bytes +
     * 536 candidate indices; probability of < 60 accepted indices is < 2^-380).
     */
    mldsa_shake256_squeezeblocks(buf, 4U, sponge);
    signs = mldsa_load_le64(buf);
    (void)mldsa_extract_ball_positions_ct(b_arr, 0U, tau, &buf[8], sizeof(buf) - 8U);

    for (i = 0U; i < SAFE_MLDSA_N; i++) {
        c[i] = 0;
    }

    /* Constant-time linear-sweep masked swap across c[0 .. i] */
    for (i = SAFE_MLDSA_N - (uint32_t)tau; i < SAFE_MLDSA_N; i++) {
        uint32_t t = i - (SAFE_MLDSA_N - (uint32_t)tau);
        uint32_t b = b_arr[t];
        uint32_t sb = SAFE_PQC_BARRIER_U32((uint32_t)(signs & UINT64_C(1)));
        int32_t sign_val = 1 - 2 * (int32_t)sb;
        uint32_t picked = 0U;
        uint32_t j;
        uint32_t eq_i;

        signs >>= 1;

        for (j = 0U; j < i; j++) {
            uint32_t hit = safe_pqc_ct_eq_u32(j, b);
            uint32_t cj = (uint32_t)c[j];
            picked |= cj & hit;
            c[j] = (int32_t)safe_pqc_ct_select_u32(hit, (uint32_t)sign_val, cj);
        }

        eq_i = safe_pqc_ct_eq_u32(i, b);
        c[i] = (int32_t)safe_pqc_ct_select_u32(eq_i, (uint32_t)sign_val, picked);
    }

    safe_pqc_zeroize(&signs, sizeof(signs));
    safe_pqc_zeroize(b_arr, sizeof(b_arr));
    safe_pqc_zeroize(buf, sizeof(buf));
    safe_pqc_zeroize(sponge, sizeof(sponge));
}

/* =========================================================================
 * Block 2c: Branchless Monotone Barrel-Compaction RejBoundedPoly (rej_eta_ct)
 * ========================================================================= */

#define MLDSA_BARREL_MAX_BYTES   (6U * SAFE_MLDSA_SHAKE256_RATE)
#define MLDSA_BARREL_MAX_NIBBLES (2U * MLDSA_BARREL_MAX_BYTES)

SAFE_PQC_INLINE void mldsa_eval_nibble_ct(
    uint32_t t,
    uint32_t is_eta2,
    uint32_t bound,
    uint32_t *valid_mask_out,
    uint32_t *coeff_out
) {
    /* SplitRank exact reciprocal mod 5 for t in [0, 14]: (205 * t) >> 10 == t / 5 */
    uint32_t q5 = (UINT32_C(205) * t) >> 10;
    uint32_t r5 = t - q5 * UINT32_C(5);
    uint32_t val2 = (uint32_t)(2 - (int32_t)r5);
    uint32_t val4 = (uint32_t)(4 - (int32_t)t);

    *valid_mask_out = safe_pqc_ct_lt_u32(t, bound);
    *coeff_out = safe_pqc_ct_select_u32(is_eta2, val2, val4);
}

unsigned int safe_mldsa_rej_eta_ct(
    int32_t *a,
    unsigned int len,
    const uint8_t *buf,
    unsigned int buflen,
    unsigned int eta
) {
    uint32_t val[MLDSA_BARREL_MAX_NIBBLES];
    uint32_t dist[MLDSA_BARREL_MAX_NIBBLES];
    uint32_t is_eta2;
    uint32_t bound;
    unsigned int barrel_bytes;
    unsigned int m;
    uint32_t acc = 0U;
    uint32_t out_cnt;
    unsigned int pos;
    unsigned int k;
    unsigned int j;

    if (a == NULL || buf == NULL || len == 0U || buflen == 0U ||
        (eta != SAFE_MLDSA_ETA_2 && eta != SAFE_MLDSA_ETA_4)) {
        return 0U;
    }

    is_eta2 = safe_pqc_ct_eq_u32((uint32_t)eta, SAFE_MLDSA_ETA_2);
    bound = safe_pqc_ct_select_u32(is_eta2, UINT32_C(15), UINT32_C(9));

    barrel_bytes = (buflen <= MLDSA_BARREL_MAX_BYTES) ? buflen : MLDSA_BARREL_MAX_BYTES;
    m = 2U * barrel_bytes;

    for (pos = 0U; pos < barrel_bytes; pos++) {
        uint32_t byte_v = (uint32_t)buf[pos];
        uint32_t t0 = byte_v & UINT32_C(0x0f);
        uint32_t t1 = byte_v >> 4;
        uint32_t vm0, c0, vm1, c1;
        uint32_t idx0 = 2U * pos;
        uint32_t idx1 = idx0 + 1U;

        mldsa_eval_nibble_ct(t0, is_eta2, bound, &vm0, &c0);
        val[idx0]  = c0 & vm0;
        dist[idx0] = (idx0 - acc) & vm0;
        acc += vm0 & UINT32_C(1);

        mldsa_eval_nibble_ct(t1, is_eta2, bound, &vm1, &c1);
        val[idx1]  = c1 & vm1;
        dist[idx1] = (idx1 - acc) & vm1;
        acc += vm1 & UINT32_C(1);
    }

    /*
     * Monotone LSB-first binary left-shift compaction:
     * At stage k (step s = 2^k), valid item at pos_k = rank + 2^k * floor(d / 2^k)
     * maintains strict order pos_k(a) < pos_k(b) with zero collisions.
     */
    for (k = 0U; (1U << k) < m; k++) {
        unsigned int s = 1U << k;
        for (j = 0U; j + s < m; j++) {
            uint32_t bit = (dist[j + s] >> k) & UINT32_C(1);
            uint32_t move = SAFE_PQC_BARRIER_U32(UINT32_C(0) - bit);
            val[j]  = safe_pqc_ct_select_u32(move, val[j + s], val[j]);
            dist[j] = safe_pqc_ct_select_u32(move, dist[j + s], dist[j]);
            dist[j + s] &= ~move;
        }
    }

    out_cnt = safe_pqc_ct_select_u32(safe_pqc_ct_lt_u32(acc, (uint32_t)len), acc, (uint32_t)len);

    {
        unsigned int copy_bound = (len <= m) ? len : m;
        for (j = 0U; j < copy_bound; j++) {
            uint32_t wmask = safe_pqc_ct_lt_u32((uint32_t)j, out_cnt);
            a[j] = (int32_t)safe_pqc_ct_select_u32(wmask, val[j], (uint32_t)a[j]);
        }
    }

    /* Constant-time linear-sweep continuation when buflen > 816 bytes */
    for (pos = barrel_bytes; pos < buflen; pos++) {
        uint32_t byte_v = (uint32_t)buf[pos];
        unsigned int nib;
        for (nib = 0U; nib < 2U; nib++) {
            uint32_t t = (byte_v >> (4U * nib)) & UINT32_C(0x0f);
            uint32_t vm, cv;
            uint32_t take;
            mldsa_eval_nibble_ct(t, is_eta2, bound, &vm, &cv);
            take = vm & safe_pqc_ct_lt_u32(out_cnt, (uint32_t)len);
            for (j = 0U; j < len; j++) {
                uint32_t hit = take & safe_pqc_ct_eq_u32((uint32_t)j, out_cnt);
                a[j] = (int32_t)safe_pqc_ct_select_u32(hit, cv, (uint32_t)a[j]);
            }
            out_cnt += take & UINT32_C(1);
        }
    }

    safe_pqc_zeroize(val, sizeof(val));
    safe_pqc_zeroize(dist, sizeof(dist));
    return (unsigned int)out_cnt;
}

void safe_mldsa_poly_uniform_eta_ct(
    int32_t a[SAFE_MLDSA_N],
    const uint8_t seed[SAFE_MLDSA_CRHBYTES],
    uint16_t nonce,
    unsigned int eta
) {
    uint64_t sponge[25];
    uint8_t inbuf[SAFE_MLDSA_CRHBYTES + 2U];
    uint8_t stream[MLDSA_BARREL_MAX_BYTES];
    size_t init_blocks;

    if (a == NULL || seed == NULL ||
        (eta != SAFE_MLDSA_ETA_2 && eta != SAFE_MLDSA_ETA_4)) {
        return;
    }

    memcpy(inbuf, seed, SAFE_MLDSA_CRHBYTES);
    inbuf[SAFE_MLDSA_CRHBYTES]      = (uint8_t)nonce;
    inbuf[SAFE_MLDSA_CRHBYTES + 1U] = (uint8_t)(nonce >> 8);

    mldsa_shake256_absorb_once(sponge, inbuf, sizeof(inbuf));

    /*
     * Fixed upfront squeeze window (zero dynamic squeeze loop):
     *   eta == 2: 3 blocks (408 B = 816 nibbles, P(ctr < 256) < 2^-380)
     *   eta == 4: 6 blocks (816 B = 1632 nibbles, P(ctr < 256) < 2^-200)
     */
    init_blocks = (eta == SAFE_MLDSA_ETA_2) ? 3U : 6U;
    mldsa_shake256_squeezeblocks(stream, init_blocks, sponge);

    memset(a, 0, SAFE_MLDSA_N * sizeof(int32_t));
    (void)safe_mldsa_rej_eta_ct(
        a,
        SAFE_MLDSA_N,
        stream,
        (unsigned int)(init_blocks * SAFE_MLDSA_SHAKE256_RATE),
        eta
    );

    safe_pqc_zeroize(inbuf, sizeof(inbuf));
    safe_pqc_zeroize(stream, sizeof(stream));
    safe_pqc_zeroize(sponge, sizeof(sponge));
}

void safe_mldsa_wipe_signing_frame(
    void *secret_buf,
    size_t secret_len,
    size_t stack_bytes
) {
    if (secret_buf != NULL && secret_len > 0U) {
        safe_pqc_zeroize(secret_buf, secret_len);
    }
    if (stack_bytes > 0U) {
        safe_pqc_wipe_stack(stack_bytes);
    }
}
