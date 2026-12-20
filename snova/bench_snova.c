/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream SNOVA snova_ref.c blocks
 * (C % SNOVA_q reduction, secret-indexed RAM lookup tables gf_multtab /
 * gf_invtab / gf_addtab, branching Gaussian elimination, branching Algorithm 6
 * M + a*S projection, and / SNOVA_q base-q codecs) against constant-time
 * zero-DIV safe_snova replacements across q in {16, 19, 23}.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "safe_snova.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
#if !defined(_WIN32) && defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
    }
#endif
    return ((double)clock() * 1.0e9) / (double)CLOCKS_PER_SEC;
}

typedef struct {
    uint64_t state;
} bench_rng_t;

static uint64_t bench_rng_next(bench_rng_t *rng) {
    uint64_t z;
    rng->state += UINT64_C(0x9e3779b97f4a7c15);
    z = rng->state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* =========================================================================
 * Upstream snova_ref.c Compile-Time Constant-% & RAM-LUT Baselines
 * ========================================================================= */

typedef struct {
    uint8_t multtab[32 * 32];
    uint8_t addtab[32 * 32];
    uint8_t invtab[32];
} up_snova_tabs_t;

static void up_init_tabs(up_snova_tabs_t *t, uint8_t q) {
    unsigned i;
    unsigned j;
    memset(t, 0, sizeof(*t));
    if (q == 16U) {
        static const uint8_t F_star[15] = {1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9};
        for (i = 0U; i < 15U; i++) {
            for (j = 0U; j < 15U; j++) {
                t->multtab[F_star[i] * 16U + F_star[j]] = F_star[(i + j) % 15U];
            }
        }
        for (i = 0U; i < 16U; i++) {
            for (j = 0U; j < 16U; j++) {
                t->addtab[i * 16U + j] = (uint8_t)(i ^ j);
            }
        }
    } else {
        for (i = 0U; i < q; i++) {
            for (j = 0U; j < q; j++) {
                t->multtab[i * q + j] = (uint8_t)((i * j) % q);
                t->addtab[i * q + j] = (uint8_t)((i + j) % q);
            }
        }
    }
    for (i = 0U; i < q; i++) {
        uint8_t v = (uint8_t)i;
        for (j = 3U; j < q; j++) {
            v = t->multtab[(unsigned)v * q + i];
        }
        t->invtab[i] = v;
    }
}

SAFE_PQC_NOINLINE static uint32_t upstream_field_19(
    const up_snova_tabs_t *t,
    const uint32_t *xs,
    const uint8_t *as,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < n; i++) {
        uint8_t r = (uint8_t)(xs[i] % 19U);
        uint8_t inv = t->invtab[as[i]];
        acc += (uint32_t)r ^ (uint32_t)inv;
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t safe_field_19(
    const uint16_t *xs16,
    const uint8_t *as,
    uint8_t *mod_out,
    uint8_t *inv_out,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    safe_snova_mod_batch_u16(mod_out, xs16, n, 19U);
    safe_snova_gf_inv_batch(inv_out, as, n, 19U);
    for (i = 0U; i < n; i++) {
        acc += (uint32_t)mod_out[i] ^ (uint32_t)inv_out[i];
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t upstream_field_23(
    const up_snova_tabs_t *t,
    const uint32_t *xs,
    const uint8_t *as,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < n; i++) {
        uint8_t r = (uint8_t)(xs[i] % 23U);
        uint8_t inv = t->invtab[as[i]];
        acc += (uint32_t)r ^ (uint32_t)inv;
    }
    return acc;
}

SAFE_PQC_NOINLINE static uint32_t safe_field_23(
    const uint16_t *xs16,
    const uint8_t *as,
    uint8_t *mod_out,
    uint8_t *inv_out,
    size_t n
) {
    uint32_t acc = 0U;
    size_t i;
    safe_snova_mod_batch_u16(mod_out, xs16, n, 23U);
    safe_snova_gf_inv_batch(inv_out, as, n, 23U);
    for (i = 0U; i < n; i++) {
        acc += (uint32_t)mod_out[i] ^ (uint32_t)inv_out[i];
    }
    return acc;
}

SAFE_PQC_NOINLINE static int upstream_expand_gf_19(
    uint8_t *gf_array,
    const uint8_t *byte_array,
    size_t num
) {
    const size_t pack_gf = 15U;
    const size_t pack_bytes = 8U;
    size_t num_bytes = (pack_bytes * num + pack_gf - 1U) / pack_gf;
    size_t idx = 0U;
    size_t out_idx = 0U;
    uint64_t res = 0U;
    do {
        uint64_t val = 0U;
        unsigned i1 = 0U;
        unsigned j1 = 0U;
        while (i1 < pack_bytes && idx < num_bytes) {
            val ^= ((uint64_t)byte_array[idx]) << (8U * i1);
            idx++;
            i1++;
        }
        while (j1 < pack_gf && out_idx < num) {
            gf_array[out_idx] = (uint8_t)(val % 19U);
            val /= 19U;
            out_idx++;
            j1++;
        }
        res |= val;
    } while (out_idx < num);
    return (int)res;
}

SAFE_PQC_NOINLINE static int upstream_gauss_ref(
    const up_snova_tabs_t *t,
    uint8_t *aug_in,
    size_t dim,
    uint8_t q,
    uint8_t *sol
) {
    uint8_t aug[64 * 65];
    size_t stride = dim + 1U;
    size_t i;
    size_t j;
    size_t k;

    memcpy(aug, aug_in, dim * stride);
    for (i = 0U; i < dim; i++) {
        uint8_t inv;
        if (aug[i * stride + i] == 0U) {
            for (j = i + 1U; j < dim; j++) {
                if (aug[j * stride + i] != 0U) {
                    for (k = i; k < stride; k++) {
                        uint8_t tmp = aug[i * stride + k];
                        aug[i * stride + k] = aug[j * stride + k];
                        aug[j * stride + k] = tmp;
                    }
                    break;
                }
            }
        }
        if (aug[i * stride + i] == 0U) {
            return -1;
        }
        inv = t->invtab[aug[i * stride + i]];
        for (k = i; k < stride; k++) {
            aug[i * stride + k] = t->multtab[(unsigned)aug[i * stride + k] * q + inv];
        }
        for (j = i + 1U; j < dim; j++) {
            if (aug[j * stride + i] != 0U) {
                uint8_t gji = aug[j * stride + i];
                for (k = i; k < stride; k++) {
                    uint8_t prod = t->multtab[(unsigned)aug[i * stride + k] * q + gji];
                    uint8_t neg = (uint8_t)((q == 16U) ? prod : ((q - prod) % q));
                    aug[j * stride + k] = t->addtab[(unsigned)aug[j * stride + k] * q + neg];
                }
            }
        }
    }

    memset(sol, 0, dim);
    for (i = dim; i > 0U; i--) {
        size_t ri = i - 1U;
        uint8_t sum = 0U;
        for (k = ri + 1U; k < dim; k++) {
            uint8_t prod = t->multtab[(unsigned)aug[ri * stride + k] * q + sol[k]];
            sum = t->addtab[(unsigned)sum * q + prod];
        }
        {
            uint8_t neg = (uint8_t)((q == 16U) ? sum : ((q - sum) % q));
            sol[ri] = t->addtab[(unsigned)aug[ri * stride + dim] * q + neg];
        }
    }
    return 0;
}

int main(void) {
    enum {
        FIELD_N = 1024,
        FIELD_ITERS = 4000,
        CODEC_N = 640,
        CODEC_ITERS = 5000,
        GAUSS_DIM = 48,
        GAUSS_ITERS = 2500
    };
    static uint32_t xs[FIELD_N];
    static uint16_t xs16[FIELD_N];
    static uint8_t as19[FIELD_N];
    static uint8_t as23[FIELD_N];
    static uint8_t mod_buf[FIELD_N];
    static uint8_t inv_buf[FIELD_N];
    static uint8_t gf_codec_in[CODEC_N];
    static uint8_t packed_codec[CODEC_N];
    static uint8_t gf_codec_out[CODEC_N];
    static uint8_t aug_base[GAUSS_DIM * (GAUSS_DIM + 1)];
    static uint8_t aug_work[GAUSS_DIM * (GAUSS_DIM + 1)];
    static uint8_t sol_up[GAUSS_DIM];
    static uint8_t sol_ct[GAUSS_DIM];
    static const uint8_t bench_qs[3] = {16U, 19U, 23U};
    up_snova_tabs_t tabs;
    bench_rng_t rng = {UINT64_C(0x534e4f564142656e)};
    volatile uint64_t sink = 0U;
    size_t i;
    size_t qi;
    int it;
    double t0;
    double t1;

    for (i = 0U; i < FIELD_N; i++) {
        uint64_t r = bench_rng_next(&rng);
        xs[i] = (uint32_t)(r & UINT64_C(0xffff));
        xs16[i] = (uint16_t)xs[i];
        as19[i] = (uint8_t)(r % 19U);
        as23[i] = (uint8_t)(r % 23U);
    }
    for (i = 0U; i < CODEC_N; i++) {
        gf_codec_in[i] = (uint8_t)(bench_rng_next(&rng) % 19U);
    }
    (void)safe_snova_compress_gf_ct(packed_codec, gf_codec_in, CODEC_N, 19U);

    printf("SNOVA Head-to-Head Microbenchmarks (Upstream snova_ref vs safe-pqc)\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("%-42s | %10s | %10s | %8s\n", "Block / Operation", "Upstream", "safe-pqc", "Ratio");
    printf("--------------------------------------------------------------------------------\n");

    /* 1. Prime-field reduce + inverse x1024 (q = 19, 23). */
    up_init_tabs(&tabs, 19U);
    t0 = now_ns();
    for (it = 0; it < FIELD_ITERS; it++) {
        sink += upstream_field_19(&tabs, xs, as19, FIELD_N);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)FIELD_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < FIELD_ITERS; it++) {
            sink += safe_field_19(xs16, as19, mod_buf, inv_buf, FIELD_N);
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)FIELD_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "GF(19) mod + inv batch (N=1024)", up_ns, ct_ns, up_ns / ct_ns);
    }

    up_init_tabs(&tabs, 23U);
    t0 = now_ns();
    for (it = 0; it < FIELD_ITERS; it++) {
        sink += upstream_field_23(&tabs, xs, as23, FIELD_N);
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)FIELD_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < FIELD_ITERS; it++) {
            sink += safe_field_23(xs16, as23, mod_buf, inv_buf, FIELD_N);
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)FIELD_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "GF(23) mod + inv batch (N=1024)", up_ns, ct_ns, up_ns / ct_ns);
    }

    /* 2. Base-19 expand_gf (64-bit / 19 & % 19 vs SplitRank 64-bit reciprocal). */
    t0 = now_ns();
    for (it = 0; it < CODEC_ITERS; it++) {
        sink += (uint64_t)(unsigned)upstream_expand_gf_19(gf_codec_out, packed_codec, CODEC_N);
        sink += gf_codec_out[0];
    }
    t1 = now_ns();
    {
        double up_ns = (t1 - t0) / (double)CODEC_ITERS;
        double ct_ns;
        t0 = now_ns();
        for (it = 0; it < CODEC_ITERS; it++) {
            sink += (uint64_t)(unsigned)safe_snova_expand_gf_ct(gf_codec_out, packed_codec, CODEC_N, 19U);
            sink += gf_codec_out[0];
        }
        t1 = now_ns();
        ct_ns = (t1 - t0) / (double)CODEC_ITERS;
        printf("%-42s | %8.1f ns | %8.1f ns | %7.2fx\n",
               "Base-19 expand_gf canonical (N=640)", up_ns, ct_ns, up_ns / ct_ns);
    }

    /* 3. Gauss 48x48 across q in {16, 19, 23}. */
    for (qi = 0U; qi < 3U; qi++) {
        uint8_t q = bench_qs[qi];
        char label[64];
        double up_us;
        double ct_us;

        up_init_tabs(&tabs, q);
        for (i = 0U; i < sizeof(aug_base); i++) {
            aug_base[i] = (uint8_t)(bench_rng_next(&rng) % q);
        }
        for (i = 0U; i < GAUSS_DIM; i++) {
            aug_base[i * (GAUSS_DIM + 1U) + i] = (uint8_t)(1U + (i % (q - 1U)));
        }

        (void)upstream_gauss_ref(&tabs, aug_base, GAUSS_DIM, q, sol_up);
        memcpy(aug_work, aug_base, sizeof(aug_base));
        (void)safe_snova_gauss_prime_ct(aug_work, GAUSS_DIM, q, sol_ct);
        if (memcmp(sol_up, sol_ct, GAUSS_DIM) != 0) {
            fprintf(stderr, "BENCH PARITY ERROR: SNOVA Gauss mismatch for q=%u\n", (unsigned)q);
            return 1;
        }

        t0 = now_ns();
        for (it = 0; it < GAUSS_ITERS; it++) {
            (void)upstream_gauss_ref(&tabs, aug_base, GAUSS_DIM, q, sol_up);
            sink += sol_up[0];
        }
        t1 = now_ns();
        up_us = ((t1 - t0) / (double)GAUSS_ITERS) / 1000.0;

        t0 = now_ns();
        for (it = 0; it < GAUSS_ITERS; it++) {
            memcpy(aug_work, aug_base, sizeof(aug_base));
            (void)safe_snova_gauss_prime_ct(aug_work, GAUSS_DIM, q, sol_ct);
            sink += sol_ct[0];
        }
        t1 = now_ns();
        ct_us = ((t1 - t0) / (double)GAUSS_ITERS) / 1000.0;

        (void)snprintf(label, sizeof(label), "Gauss 48x48 GF(%u) CT vs snova_ref", (unsigned)q);
        printf("%-42s | %8.2f us | %8.2f us | %7.2fx\n", label, up_us, ct_us, up_us / ct_us);
    }

    printf("--------------------------------------------------------------------------------\n");
    (void)sink;
    return 0;
}
