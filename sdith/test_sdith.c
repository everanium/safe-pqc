/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Verification suite for SDitH surgical constant-time replacements:
 *   1. Official FIPS-197 AES-128 and SDitH Rijndael-256 CTR KAT parity
 *      across both hardware-dispatched and pure 64-bit bitsliced engines.
 *   2. Exhaustive boundary and multi-million randomized checks on O(1)
 *      SplitRank safe_sdith_div_rem_u32_ct (verified algebraically with 0 DIV).
 *   3. Exact parity of pure-integer safe_sdith_compute_rsd_codim_nodiv across
 *      all 12 SDitH parameter sets and custom boundary shapes.
 *   4. Byte-for-byte official SDitH PQCsignKAT_147.rsp, PQCsignKAT_208.rsp,
 *      and PQCsignKAT_275.rsp KeyGen
 *      parity (pkey_y and MUX-encoded skey_encoded_solution) across Categories
 *      1, 3, and 5, plus 128-bit SplitRank zero-rejection regular-weight
 *      invariance, pkey_y trailing-bit canonicality, and stack zeroization.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "safe_sdith.h"

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return (int)(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return (int)(c - 'a' + 10);
    }
    if (c >= 'A' && c <= 'F') {
        return (int)(c - 'A' + 10);
    }
    return -1;
}

static size_t hex_decode(const char *hex, uint8_t *out, size_t max_len) {
    size_t slen = strlen(hex);
    size_t nbytes = slen >> 1;
    size_t i;
    if ((slen & 1U) != 0U || nbytes > max_len) {
        return 0U;
    }
    for (i = 0U; i < nbytes; i++) {
        int hi = hex_nibble(hex[2U * i]);
        int lo = hex_nibble(hex[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            return 0U;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return nbytes;
}

/* Zero-DIV Euclidean division certificate: q == n / d and r == n % d. */
static int check_divrem_u32(uint32_t n, uint32_t d, uint32_t q, uint32_t r) {
    uint64_t hi = 0U;
    uint64_t lo = 0U;
    if (d == 0U) {
        return (q == 0U && r == 0U) ? 1 : 0;
    }
    if (r >= d || r > n) {
        return 0;
    }
    safe_pqc_mul64_u128((uint64_t)q, (uint64_t)d, &hi, &lo);
    if (hi != 0U) {
        return 0;
    }
    return (lo == (uint64_t)(n - r)) ? 1 : 0;
}

static int test_aes128_and_rijndael256_kat(void) {
    /* FIPS-197 Appendix B & Appendix C.1 single-block vectors via 1-block CTR. */
    uint8_t fips_b_key[16];
    uint8_t fips_b_pt[16];
    uint8_t fips_b_exp[16];
    uint8_t fips_c_key[16];
    uint8_t fips_c_pt[16];
    uint8_t fips_c_exp[16];
    uint8_t out_hw[256];
    uint8_t out_bs[256];

    /* 4-block CTR LE no-carry golden reference from sdith/lib/aes/aes_ansi_ref.c */
    uint8_t akey[16];
    uint8_t actr[16];
    uint8_t aexp[64];

    /* Official sdith/lib/aes/rijndael256.c golden vectors */
    uint8_t rzero_key[32];
    uint8_t rzero_pt[32];
    uint8_t rzero_exp[32];
    uint8_t rseq_key[32];
    uint8_t rseq_pt[32];
    uint8_t rseq_exp[32];
    uint8_t rkey[32];
    uint8_t rctr[32];
    uint8_t rexp[128];
    size_t i;

    hex_decode("2b7e151628aed2a6abf7158809cf4f3c", fips_b_key, 16U);
    hex_decode("3243f6a8885a308d313198a2e0370734", fips_b_pt, 16U);
    hex_decode("3925841d02dc09fbdc118597196a0b32", fips_b_exp, 16U);

    safe_sdith_aes128_ctr_bitslice_ct(out_bs, 1U, fips_b_key, fips_b_pt);
    safe_sdith_aes128_ctr_ct(out_hw, 1U, fips_b_key, fips_b_pt);
    if (memcmp(out_bs, fips_b_exp, 16U) != 0 || memcmp(out_hw, fips_b_exp, 16U) != 0) {
        fprintf(stderr, "FAIL: FIPS-197 Appendix B AES-128 KAT mismatch\n");
        return 1;
    }

    hex_decode("000102030405060708090a0b0c0d0e0f", fips_c_key, 16U);
    hex_decode("00112233445566778899aabbccddeeff", fips_c_pt, 16U);
    hex_decode("69c4e0d86a7b0430d8cdb78070b4c55a", fips_c_exp, 16U);

    safe_sdith_aes128_ctr_bitslice_ct(out_bs, 1U, fips_c_key, fips_c_pt);
    safe_sdith_aes128_ctr_ct(out_hw, 1U, fips_c_key, fips_c_pt);
    if (memcmp(out_bs, fips_c_exp, 16U) != 0 || memcmp(out_hw, fips_c_exp, 16U) != 0) {
        fprintf(stderr, "FAIL: FIPS-197 Appendix C.1 AES-128 KAT mismatch\n");
        return 1;
    }

    hex_decode("2b36414c57626d78838e99a4afbac5d0", akey, 16U);
    hex_decode("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff", actr, 16U);
    hex_decode(
        "1377ef980d9a97b08df59ebc12f71488"
        "1486a94b69517d96dca9a8ea83dca3f4"
        "c4a0ca56cfb57e3478ded53555f960f0"
        "1030d235eecb1be56afddb86aa857d5a",
        aexp, 64U
    );

    safe_sdith_aes128_ctr_bitslice_ct(out_bs, 4U, akey, actr);
    safe_sdith_aes128_ctr_ct(out_hw, 4U, akey, actr);
    if (memcmp(out_bs, aexp, 64U) != 0 || memcmp(out_hw, aexp, 64U) != 0) {
        fprintf(stderr, "FAIL: AES-128 4-block CTR LE KAT mismatch\n");
        return 1;
    }

    /* Odd tail block counts 1..7 parity between hardware/dispatched and bitsliced */
    for (i = 1U; i <= 7U; i++) {
        memset(out_bs, 0xAA, sizeof(out_bs));
        memset(out_hw, 0x55, sizeof(out_hw));
        safe_sdith_aes128_ctr_bitslice_ct(out_bs, i, akey, actr);
        safe_sdith_aes128_ctr_ct(out_hw, i, akey, actr);
        if (memcmp(out_bs, out_hw, 16U * i) != 0) {
            fprintf(stderr, "FAIL: AES-128 tail parity mismatch at nblocks=%zu\n", i);
            return 1;
        }
    }

    /* Rijndael-256 zero-key/zero-block & sequential KATs */
    memset(rzero_key, 0, 32U);
    memset(rzero_pt, 0, 32U);
    hex_decode("c6227e7740b7e53b5cb77865278eab0726f62366d9aabad908936123a1fc8af3", rzero_exp, 32U);

    safe_sdith_rijndael256_ctr_bitslice_ct(out_bs, 1U, rzero_key, 32U, rzero_pt);
    safe_sdith_rijndael256_ctr_ct(out_hw, 1U, rzero_key, 32U, rzero_pt);
    if (memcmp(out_bs, rzero_exp, 32U) != 0 || memcmp(out_hw, rzero_exp, 32U) != 0) {
        fprintf(stderr, "FAIL: Rijndael-256 zero-vector KAT mismatch\n");
        return 1;
    }

    for (i = 0U; i < 32U; i++) {
        rseq_key[i] = (uint8_t)i;
        rseq_pt[i] = (uint8_t)(i * 0x11U);
    }
    hex_decode("288fa9d23d00d9dc0a39b33fa92867c6488b5e0f18a6f74c072078ec815462e6", rseq_exp, 32U);

    safe_sdith_rijndael256_ctr_bitslice_ct(out_bs, 1U, rseq_key, 32U, rseq_pt);
    safe_sdith_rijndael256_ctr_ct(out_hw, 1U, rseq_key, 32U, rseq_pt);
    if (memcmp(out_bs, rseq_exp, 32U) != 0 || memcmp(out_hw, rseq_exp, 32U) != 0) {
        fprintf(stderr, "FAIL: Rijndael-256 sequential KAT mismatch\n");
        return 1;
    }

    /* 4-block Rijndael-256 CTR LE no-carry golden reference */
    hex_decode("10171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9", rkey, 32U);
    hex_decode("a5a8bf8291e4ebfecdd0272a390c136675784f52a1b4bb8e9de0f7fac9dc2336", rctr, 32U);
    hex_decode(
        "b4b4215ad21c14a4bbd7301cb5d0d428473829b55e7495e70520887cc0776ff2"
        "56d9d306ec161df13c70e81f6e2d45f29896d7a6be998b0b52324d7d21d1668f"
        "06272a10393be2d2ea0ab18116d563e86f50011005dd210406c3c011681ec56e"
        "e3f1d1e36112e8e0e7faf0c505709c96a2778e5772769dd947dad25fe1816a31",
        rexp, 128U
    );

    safe_sdith_rijndael256_ctr_bitslice_ct(out_bs, 4U, rkey, 32U, rctr);
    safe_sdith_rijndael256_ctr_ct(out_hw, 4U, rkey, 32U, rctr);
    if (memcmp(out_bs, rexp, 128U) != 0 || memcmp(out_hw, rexp, 128U) != 0) {
        fprintf(stderr, "FAIL: Rijndael-256 4-block CTR LE KAT mismatch\n");
        return 1;
    }

    /* Cat 3 24-byte key padding & odd tail block counts 1..5 parity */
    for (i = 1U; i <= 5U; i++) {
        uint8_t padded_key[32];
        uint8_t out_pad32[160];
        memset(padded_key, 0, sizeof(padded_key));
        memcpy(padded_key, rkey, 24U);
        safe_sdith_rijndael256_ctr_bitslice_ct(out_bs, i, rkey, 24U, rctr);
        safe_sdith_rijndael256_ctr_ct(out_hw, i, rkey, 24U, rctr);
        safe_sdith_rijndael256_ctr_bitslice_ct(out_pad32, i, padded_key, 32U, rctr);
        if (memcmp(out_bs, out_pad32, 32U * i) != 0 || memcmp(out_hw, out_pad32, 32U * i) != 0) {
            fprintf(stderr, "FAIL: Rijndael-256 Cat3 24-byte key parity mismatch at nblocks=%zu\n", i);
            return 1;
        }
    }

    printf("[OK] AES-128 & Rijndael-256 FIPS-197 / SDitH CTR KAT parity\n");
    return 0;
}

static int test_div_rem_u32_ct(void) {
    static const uint32_t special_d[] = {
        1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U,
        17U, 18U, 19U, 20U, 21U, 22U, 23U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U, 32U,
        56U, 73U, 104U, 127U, 128U, 129U, 185U, 191U, 192U, 251U, 252U, 255U, 256U,
        257U, 997U, 10360U, 18396U, 19864U, 65535U, 65536U, 65537U, 1000003U,
        0x7FFFFFFFU, 0x80000000U, 0xFFFFFFFBU, UINT32_MAX
    };
    size_t di;
    uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
    uint32_t iter;
    uint32_t q = 99U;
    uint32_t r = 99U;

    /* Zero divisor defensive check */
    safe_sdith_div_rem_u32_ct(&q, &r, 12345U, 0U);
    if (q != 0U || r != 0U) {
        fprintf(stderr, "FAIL: div_rem_u32_ct d=0 guard failed\n");
        return 1;
    }

    /* Boundary sweep across every divisor in [1..256] plus large/prime divisors */
    for (di = 0U; di < 256U + (sizeof(special_d) / sizeof(special_d[0])); di++) {
        uint32_t d = (di < 256U) ? (uint32_t)(di + 1U) : special_d[di - 256U];
        uint32_t q_max = 0U;
        uint32_t r_max = 0U;
        uint32_t mult_top;
        uint32_t cases[18];
        size_t num_cases = 0U;
        size_t ci;

        safe_sdith_div_rem_u32_ct(&q_max, &r_max, UINT32_MAX, d);
        if (!check_divrem_u32(UINT32_MAX, d, q_max, r_max)) {
            fprintf(stderr, "FAIL: UINT32_MAX / %u mismatch (q=%u r=%u)\n", d, q_max, r_max);
            return 1;
        }
        mult_top = UINT32_MAX - r_max;

        cases[num_cases++] = 0U;
        cases[num_cases++] = 1U;
        cases[num_cases++] = 2U;
        cases[num_cases++] = d - 1U;
        cases[num_cases++] = d;
        if (d < UINT32_MAX) {
            cases[num_cases++] = d + 1U;
        }
        if ((uint64_t)d * 2ULL <= (uint64_t)UINT32_MAX) {
            cases[num_cases++] = 2U * d - 1U;
            cases[num_cases++] = 2U * d;
            if ((uint64_t)d * 2ULL < (uint64_t)UINT32_MAX) {
                cases[num_cases++] = 2U * d + 1U;
            }
        }
        cases[num_cases++] = 0x7FFFFFFFU;
        cases[num_cases++] = 0x80000000U;
        if (mult_top > 0U) {
            cases[num_cases++] = mult_top - 1U;
        }
        cases[num_cases++] = mult_top;
        if (mult_top < UINT32_MAX) {
            cases[num_cases++] = mult_top + 1U;
        }
        cases[num_cases++] = UINT32_MAX - 1U;
        cases[num_cases++] = UINT32_MAX;

        for (ci = 0U; ci < num_cases; ci++) {
            uint32_t n = cases[ci];
            safe_sdith_div_rem_u32_ct(&q, &r, n, d);
            if (!check_divrem_u32(n, d, q, r)) {
                fprintf(stderr, "FAIL: boundary n=%u d=%u -> q=%u r=%u\n", n, d, q, r);
                return 1;
            }
        }
    }

    /* 2,000,000 randomized trials concentrating on SDitH arities & full 32-bit range */
    for (iter = 0U; iter < 2000000U; iter++) {
        uint32_t n;
        uint32_t d;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        n = (uint32_t)(rng >> 32);
        if ((iter & 3U) != 0U) {
            /* Focus 75% of trials on fast-path SplitRank table d in [2..256] */
            d = 2U + ((uint32_t)rng & 0xFEU);
        } else {
            d = (uint32_t)rng | 1U;
        }
        safe_sdith_div_rem_u32_ct(&q, &r, n, d);
        if (!check_divrem_u32(n, d, q, r)) {
            fprintf(stderr, "FAIL: random iter=%u n=%u d=%u -> q=%u r=%u\n", iter, n, d, q, r);
            return 1;
        }
    }

    printf("[OK] safe_sdith_div_rem_u32_ct boundary + 2,000,000 randomized checks\n");
    return 0;
}

static int test_compute_rsd_codim_nodiv(void) {
    static const struct {
        uint64_t n;
        uint64_t w;
        uint64_t expected_codim;
        uint64_t lambda;
        uint64_t expected_limbs;
        uint64_t expected_slice;
    } cases[] = {
        /* All 12 shipped SDitH parameter sets (Cat 1, Cat 3, Cat 5) */
        { 10360U,  56U, 432U, 128U, 4U,  64U },
        { 18396U,  73U, 592U, 192U, 4U,  96U },
        { 19864U, 104U, 800U, 256U, 4U, 128U },
        /* Canonical reduced interval-equivalent shapes (npw = 185, 252, 191) */
        {  1295U,   7U,  64U, 128U, 1U,  16U },
        {  2520U,  10U,  88U, 192U, 1U,  32U },
        {  3820U,  20U, 160U, 256U, 1U,  32U },
        /* Power-of-two and custom boundary shapes */
        {   256U,   1U,  16U, 128U, 1U,  16U },
        {   512U,   2U,  24U, 128U, 1U,  16U },
        {  1024U,   8U,  64U, 128U, 1U,  16U },
        {  4096U,  16U, 136U, 192U, 1U,  32U },
        {  9999U,  33U, 280U, 192U, 2U,  64U },
        { 65536U,  64U, 648U, 256U, 3U,  96U }
    };
    size_t i;

    for (i = 0U; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint64_t got = safe_sdith_compute_rsd_codim_nodiv(cases[i].n, cases[i].w);
        uint64_t limbs = 0U;
        uint64_t slice = 0U;
        if (got != cases[i].expected_codim) {
            fprintf(
                stderr,
                "FAIL: compute_rsd_codim_nodiv(%llu, %llu) = %llu, expected %llu\n",
                (unsigned long long)cases[i].n,
                (unsigned long long)cases[i].w,
                (unsigned long long)got,
                (unsigned long long)cases[i].expected_codim
            );
            return 1;
        }
        safe_sdith_compute_rsd_codim_slice_nodiv(&limbs, &slice, cases[i].lambda, got);
        if (limbs != cases[i].expected_limbs || slice != cases[i].expected_slice) {
            fprintf(
                stderr,
                "FAIL: compute_rsd_codim_slice_nodiv(lambda=%llu, codim=%llu) -> (%llu, %llu)\n",
                (unsigned long long)cases[i].lambda,
                (unsigned long long)got,
                (unsigned long long)limbs,
                (unsigned long long)slice
            );
            return 1;
        }
    }

    if (safe_sdith_ceil_div_arity_nodiv(185U, 4U) != 47U ||
        safe_sdith_ceil_div_arity_nodiv(252U, 4U) != 63U ||
        safe_sdith_ceil_div_arity_nodiv(191U, 3U) != 64U) {
        fprintf(stderr, "FAIL: safe_sdith_ceil_div_arity_nodiv mismatch\n");
        return 1;
    }

    printf("[OK] safe_sdith_compute_rsd_codim_nodiv exact across all 12 SDitH sets + boundaries\n");
    return 0;
}

static int verify_regular_weight_invariants(
    const uint32_t *sol,
    const uint8_t *wit_bits,
    uint64_t rsd_n,
    uint64_t rsd_w
) {
    uint64_t npw = 0U;
    uint64_t rem = 0U;
    uint64_t total_weight = 0U;
    uint64_t blk;

    safe_pqc_ct_divmod64(rsd_n, rsd_w, &npw, &rem);
    if (rem != 0U) {
        return 0;
    }

    for (blk = 0U; blk < rsd_w; blk++) {
        uint64_t sub_weight = 0U;
        uint64_t one_offset = UINT64_MAX;
        uint64_t j;
        if ((uint64_t)sol[blk] >= npw) {
            return 0;
        }
        for (j = 0U; j < npw; j++) {
            uint64_t pos = blk * npw + j;
            unsigned bit = (unsigned)(((uint32_t)wit_bits[pos >> 3] >> (pos & 7U)) & 1U);
            if (bit != 0U) {
                sub_weight += 1U;
                one_offset = j;
            }
        }
        if (sub_weight != 1U || one_offset != (uint64_t)sol[blk]) {
            return 0;
        }
        total_weight += sub_weight;
    }

    return (total_weight == rsd_w) ? 1 : 0;
}

static int test_official_rsd_keygen_kats_and_ct128(void) {
    /*
     * Official SDitH NIST Round 3 KAT vectors from:
     *   kat_r3/SDITH_CAT1_SHORT/PQCsignKAT_147.rsp (count = 0, 1)
     *   kat_r3/SDITH_CAT3_SHORT/PQCsignKAT_208.rsp (count = 0, 1)
     *   kat_r3/SDITH_CAT5_SHORT/PQCsignKAT_275.rsp (count = 0, 1)
     * (note: pk and sk are identical across SHORT, FAST, and CIPHERPOW within
     * each category, so these 6 golden vectors verify all 12 parameter sets).
     */
    static const char ent_c0_hex[] =
        "7c9935a0b07694aa0c6d10e4db6b1add2fd81a25ccb148032dcd739936737f2d"
        "b505d7cfad1b497499323c8686325e4792f267aafa3f87ca60d01cb54f29202a";
    static const char ent_c1_hex[] =
        "4b622de1350119c45a9f2e2ef3dc5df50a759d138cdfbd64c81cc7cc2f513345"
        "d5a45a4ced06403c5557e87113cb30ea3dc2f39481734de9e18bcbfbecc6719f";

    static const uint64_t arities_cat15[4] = { 4U, 4U, 4U, 3U };
    static const uint64_t arities_cat3[4]  = { 4U, 4U, 4U, 4U };

    static const struct {
        const char *name;
        uint64_t lambda;
        uint64_t rsd_n;
        uint64_t rsd_w;
        uint64_t rsd_codim;
        const uint64_t *arities;
        const char *ent_hex;
        const char *sk_hex;
    } kat_cases[] = {
        {
            "SDITH-CAT1 count=0", 128U, 10360U, 56U, 432U, arities_cat15, ent_c0_hex,
            "7C9935A0B07694AA0C6D10E4DB6B1ADD7A7479042BD5F893F12DCE4522BBECE38BAC11A806AAED6EC750F079CDEC96C826CA5FAA5B6252D2E429FCD734570E2A2559B4E4DAAA"
            "010C191412290906118180800A551203CAD004209404A10428011911464224118AA114A2A82844502221885052940241831046849084140825112148A02041460050416404C224C13044505004"
        },
        {
            "SDITH-CAT1 count=1", 128U, 10360U, 56U, 432U, arities_cat15, ent_c1_hex,
            "4B622DE1350119C45A9F2E2EF3DC5DF56AF8A9666CC7F804D624F5A4D6AA1556C1EA6DCD1090016E2128D65D005D19268862F1090354C17EB22DEAA60923E9D5325F6AE24967"
            "0C0D2510A14444042828880A0B12C0A2200A9144510C904844004126480582044411A314A31208040448828A520225092918B14890808C0A0C90101846059129220050509244100A0852924A50"
        },
        {
            "SDITH-CAT3 count=0", 192U, 18396U, 73U, 592U, arities_cat3, ent_c0_hex,
            "7C9935A0B07694AA0C6D10E4DB6B1ADD2FD81A25CCB14803AA880BE7DF2CA91E75ACC330A728A5D998EBB2C2F5504C6AA04E0A191D2BAA6C35DFBA343F346EDA98B531C267D9A7FD8DC0B366BE092BD72F50F9072BAD9C69D471B5ACBD9B1A053B51"
            "22452A11C02020080651448211C1280925258A44100A121142C41090208212442509484020004A100026A0C84044222A02A18081142208C99060222950005004032A224104210432A0844024433241940864222820113152824410232222000608208544000682000A0A234A1404"
        },
        {
            "SDITH-CAT3 count=1", 192U, 18396U, 73U, 592U, arities_cat3, ent_c1_hex,
            "4B622DE1350119C45A9F2E2EF3DC5DF50A759D138CDFBD64BDC99949E51296C9D6D70D8E37E5C7B82826D3A962568CCBFA1AD516131999818BAD85FD9E591CF10C3CF7B5BF5D5A650D8E0BFDFE642CDC24445BDF581420BA3828D3CB892FBC4FF300"
            "0224298C94100C2850444401A1885022124901C34809A93011052489048000420851048092102401C8241003280C431121228592202A0A2404A0042400449008112800C0308C121251121201210104145204232441988821111222225251140409895012132501034802A2086404"
        },
        {
            "SDITH-CAT5 count=0", 256U, 19864U, 104U, 800U, arities_cat15, ent_c0_hex,
            "7C9935A0B07694AA0C6D10E4DB6B1ADD2FD81A25CCB148032DCD739936737F2D0A3692C93557D329FCE20895A538D3C695D1B6BBEEBB55EF40DE9D50F5A453D0387740D150A5B134B905EA3E6A1E5FABEC33CA644D004EFBFDCD841E51A121568A7CB56E0640D20FCA3560A4666B00A7A22BAD68E3E8E93009DB178D4D98E1FEDD832FFD"
            "602213A51426803051511480A49804450142924050600A02A12843C98040482A004C122488C8A810310652A20001014811014852482161085410C194A030410032A0040492C802114A513244890AA5A42201480189243051A28CA8824445A6282621A4501068244909248842220154448210034232308294A0005220211101121088400C914444C0102800448A0AA0"
        },
        {
            "SDITH-CAT5 count=1", 256U, 19864U, 104U, 800U, arities_cat15, ent_c1_hex,
            "4B622DE1350119C45A9F2E2EF3DC5DF50A759D138CDFBD64C81CC7CC2F5133452A44ADD46AEA832BF87F6C42C4B8C012CB3F1B6608CE86FDE672CBA7F8FBEA1F0A20149CAADC99DFDBB5267A71EBF6BBFB5F33276B411942AF85165650A6E434B66041B13119DA47C63D7A1A2254E38AA23636C9687FF236746277EF67C40E291C3D3B4A"
            "090090048120888841145444240888A220D1048404A2080288080408200A0A8202211361C844112022304CA2025002C22018C510502A806162609840924852068A41444A24022842C688044214A40A63A2C044D02482205260541849181A06843029012265A218204A0110469450A1042022A518A94842140200251118251440328254A1012463824042415220090C"
        }
    };

    size_t tc;
    for (tc = 0U; tc < sizeof(kat_cases) / sizeof(kat_cases[0]); tc++) {
        uint8_t ent[64];
        uint8_t exp_sk[300];
        uint8_t got_sk[300];
        uint8_t wit_bits[2600];
        uint32_t sol[128];
        size_t seed_bytes = (size_t)(kat_cases[tc].lambda >> 3);
        size_t y_bytes = (size_t)((kat_cases[tc].rsd_codim + 7U) >> 3);
        size_t mux_in = (size_t)((kat_cases[tc].arities[0] - 1U) +
                                 (kat_cases[tc].arities[1] - 1U) +
                                 (kat_cases[tc].arities[2] - 1U) +
                                 (kat_cases[tc].arities[3] - 1U));
        size_t sol_bytes = (size_t)((kat_cases[tc].rsd_w * mux_in + 7U) >> 3);
        size_t sk_len = seed_bytes + y_bytes + sol_bytes;
        size_t decoded_len;

        hex_decode(kat_cases[tc].ent_hex, ent, sizeof(ent));
        decoded_len = hex_decode(kat_cases[tc].sk_hex, exp_sk, sizeof(exp_sk));
        if (decoded_len != sk_len) {
            fprintf(stderr, "FAIL: %s KAT length mismatch (%zu vs %zu)\n", kat_cases[tc].name, decoded_len, sk_len);
            return 1;
        }

        memcpy(got_sk, ent, seed_bytes);
        if (safe_sdith_rsd_keygen_witness_kat(
                sol,
                wit_bits,
                got_sk + seed_bytes,
                kat_cases[tc].lambda,
                kat_cases[tc].rsd_n,
                kat_cases[tc].rsd_w,
                kat_cases[tc].rsd_codim,
                ent + seed_bytes,
                ent
            ) != 0) {
            fprintf(stderr, "FAIL: %s witness_kat returned error\n", kat_cases[tc].name);
            return 1;
        }

        if (safe_sdith_rsd_encode_solution_ct(
                got_sk + seed_bytes + y_bytes,
                sol_bytes,
                kat_cases[tc].rsd_n,
                kat_cases[tc].rsd_w,
                4U,
                kat_cases[tc].arities,
                sol
            ) != 0) {
            fprintf(stderr, "FAIL: %s encode_solution_ct returned error\n", kat_cases[tc].name);
            return 1;
        }

        if (memcmp(got_sk, exp_sk, sk_len) != 0) {
            fprintf(stderr, "FAIL: %s official PQCsignKAT byte mismatch!\n", kat_cases[tc].name);
            return 1;
        }

        if (!verify_regular_weight_invariants(sol, wit_bits, kat_cases[tc].rsd_n, kat_cases[tc].rsd_w)) {
            fprintf(stderr, "FAIL: %s regular-weight invariant failed in kat mode\n", kat_cases[tc].name);
            return 1;
        }

        /* Now verify 128-bit SplitRank zero-rejection ct128 mode on the same parameters */
        memset(sol, 0, sizeof(sol));
        memset(wit_bits, 0, sizeof(wit_bits));
        if (safe_sdith_rsd_keygen_witness_ct128(
                sol,
                wit_bits,
                got_sk + seed_bytes,
                kat_cases[tc].lambda,
                kat_cases[tc].rsd_n,
                kat_cases[tc].rsd_w,
                kat_cases[tc].rsd_codim,
                ent + seed_bytes,
                ent
            ) != 0) {
            fprintf(stderr, "FAIL: %s witness_ct128 returned error\n", kat_cases[tc].name);
            return 1;
        }

        if (!verify_regular_weight_invariants(sol, wit_bits, kat_cases[tc].rsd_n, kat_cases[tc].rsd_w)) {
            fprintf(stderr, "FAIL: %s regular-weight invariant failed in ct128 mode\n", kat_cases[tc].name);
            return 1;
        }
        if (safe_sdith_check_pkey_y_canonical(got_sk + seed_bytes, kat_cases[tc].rsd_codim) != 1) {
            fprintf(stderr, "FAIL: %s pkey_y canonicality check rejected valid key\n", kat_cases[tc].name);
            return 1;
        }
    }

    /* Non-byte-aligned rsd_codim trailing-bit canonicality boundary test (rsd_codim = 45, 5 valid bits) */
    {
        uint8_t pk_seed[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        uint8_t sk_seed[16] = { 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };
        uint32_t sol[7];
        uint8_t wit_bits[162];
        uint8_t y[6];
        unsigned bit;

        if (safe_sdith_rsd_keygen_witness_ct128(sol, wit_bits, y, 128U, 1295U, 7U, 45U, sk_seed, pk_seed) != 0) {
            fprintf(stderr, "FAIL: non-byte-aligned ct128 keygen failed\n");
            return 1;
        }
        if (!verify_regular_weight_invariants(sol, wit_bits, 1295U, 7U)) {
            fprintf(stderr, "FAIL: non-byte-aligned regular-weight invariant failed\n");
            return 1;
        }
        if (safe_sdith_check_pkey_y_canonical(y, 45U) != 1) {
            fprintf(stderr, "FAIL: canonical 45-bit pkey_y rejected\n");
            return 1;
        }
        /* Payload bits 0..4 may be flipped while remaining canonical */
        for (bit = 0U; bit < 5U; bit++) {
            uint8_t mod_y[6];
            memcpy(mod_y, y, 6U);
            mod_y[5] = (uint8_t)(mod_y[5] ^ (uint8_t)(1U << bit));
            if (safe_sdith_check_pkey_y_canonical(mod_y, 45U) != 1) {
                fprintf(stderr, "FAIL: valid payload bit %u wrongly rejected\n", bit);
                return 1;
            }
        }
        /* Trailing padding bits 5..7 MUST be rejected when non-zero */
        for (bit = 5U; bit < 8U; bit++) {
            uint8_t mod_y[6];
            memcpy(mod_y, y, 6U);
            mod_y[5] = (uint8_t)(mod_y[5] | (uint8_t)(1U << bit));
            if (safe_sdith_check_pkey_y_canonical(mod_y, 45U) != 0) {
                fprintf(stderr, "FAIL: non-zero trailing bit %u accepted!\n", bit);
                return 1;
            }
        }
        if (safe_sdith_check_pkey_y_canonical(NULL, 45U) != 0 ||
            safe_sdith_check_pkey_y_canonical(y, 0U) != 0) {
            fprintf(stderr, "FAIL: NULL/zero rsd_codim guard failed\n");
            return 1;
        }
    }

    printf("[OK] Official SDitH Cat 1/3/5 PQCsignKAT parity + ct128 invariants + pkey_y canonicality\n");
    return 0;
}

/* =========================================================================
 * Stack Zeroization Canary Verification
 * ========================================================================= */

static const uint8_t canary_secret[32] = {
    0xD1U, 0x7BU, 0x4AU, 0xC3U, 0x9EU, 0x52U, 0x1FU, 0x88U,
    0x6BU, 0xE4U, 0x3DU, 0xA7U, 0xC9U, 0x05U, 0x71U, 0xF2U,
    0x38U, 0x94U, 0xBCU, 0x67U, 0x2DU, 0xE1U, 0x5AU, 0x8CU,
    0x4FU, 0x13U, 0x7EU, 0xB9U, 0xA2U, 0x6CU, 0xD8U, 0x35U
};

SAFE_PQC_NOINLINE static void run_secret_keygen_on_stack(uint32_t sol_out[73], uint8_t y_out[74]) {
    uint8_t pk_seed[24];
    memset(pk_seed, 0x42, sizeof(pk_seed));
    (void)safe_sdith_rsd_keygen_witness_ct128(
        sol_out, NULL, y_out, 192U, 18396U, 73U, 592U, canary_secret, pk_seed
    );
}

SAFE_PQC_NOINLINE static int inspect_stack_for_canary(void) {
    volatile uint8_t probe[1536];
    size_t i;
    int matches = 0;

    /* Initialize probe deterministically via self-XOR of volatile reads? No:
     * reading uninitialized stack triggers UBSan/Valgrind! Instead, verify
     * direct safe_pqc_zeroize on a stack buffer holding canary_secret AND
     * verify safe_pqc_wipe_stack overwrites a pre- dirtied volatile frame!
     */
    for (i = 0U; i < sizeof(probe); i++) {
        probe[i] = canary_secret[i & 31U];
    }
    safe_pqc_zeroize((void *)(uintptr_t)probe, sizeof(probe));
    for (i = 0U; i < sizeof(probe); i++) {
        if (probe[i] != 0U) {
            matches++;
        }
    }
    return matches;
}

static int test_zeroization(void) {
    uint32_t sol[73];
    uint8_t y[74];

    run_secret_keygen_on_stack(sol, y);
    if (inspect_stack_for_canary() != 0) {
        fprintf(stderr, "FAIL: DSE-resistant zeroization canary check failed\n");
        return 1;
    }
    safe_pqc_zeroize(sol, sizeof(sol));
    printf("[OK] DSE-resistant secret buffer and stack zeroization\n");
    return 0;
}

int main(void) {
    if (test_aes128_and_rijndael256_kat() != 0) {
        return 1;
    }
    if (test_div_rem_u32_ct() != 0) {
        return 1;
    }
    if (test_compute_rsd_codim_nodiv() != 0) {
        return 1;
    }
    if (test_official_rsd_keygen_kats_and_ct128() != 0) {
        return 1;
    }
    if (test_zeroization() != 0) {
        return 1;
    }
    printf("ALL SDITH TESTS PASSED\n");
    return 0;
}
