/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks for Classic McEliece across (3488,64),
 * (4608,96), (6688,128), (6960,119), and (8192,128):
 *   1. Upstream PQClean branching gen_e vs safe_mceliece_gen_e_kat_ct vs
 *      zero-rejection safe_mceliece_gen_e_floyd192_ct,
 *   2. Upstream signed-division controlbitsfrompermutation (-Os 4 idiv) vs
 *      safe_mceliece_controlbits_ct (0 idiv + full workspace zeroization).
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "safe_mceliece.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
    }
#endif
    return (double)clock() * (1e9 / (double)CLOCKS_PER_SEC);
}

typedef struct {
    const uint8_t *pool;
    size_t pool_len;
    size_t pos;
} ring_rng_t;

static int ring_rng_read(uint8_t *dst, size_t len, void *ctx) {
    ring_rng_t *r = (ring_rng_t *)ctx;
    if (r->pos + len > r->pool_len) {
        r->pos = 0U;
    }
    memcpy(dst, &r->pool[r->pos], len);
    r->pos += len;
    return 0;
}

static uint16_t load_le16_b(const uint8_t *src) {
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8U));
}

static uint8_t same_mask_b(uint16_t x, uint16_t y) {
    uint32_t m = (uint32_t)(x ^ y);
    m -= 1U;
    m >>= 31U;
    m = 0U - m;
    return (uint8_t)(m & 0xFFU);
}

/* Upstream PQClean clean/encrypt.c:46-108 branching gen_e. */
SAFE_PQC_NOINLINE static void upstream_pqclean_gen_e(
    uint8_t *e,
    uint32_t sys_n,
    uint32_t sys_t,
    uint16_t gfmask,
    safe_mceliece_rng_fn rng_fn,
    void *rng_ctx
) {
    uint8_t bytes[SAFE_MCELIECE_MAX_BATCH * 2U];
    uint16_t nums[SAFE_MCELIECE_MAX_BATCH];
    uint16_t ind[SAFE_MCELIECE_MAX_T];
    uint8_t val[SAFE_MCELIECE_MAX_T];
    uint32_t i, j;

    for (;;) {
        uint32_t count = 0U;
        int eq = 0;

        (void)rng_fn(bytes, (size_t)sys_t * 4U, rng_ctx);
        for (i = 0U; i < sys_t * 2U; i++) {
            nums[i] = (uint16_t)(load_le16_b(&bytes[i * 2U]) & gfmask);
        }
        for (i = 0U; i < sys_t * 2U && count < sys_t; i++) {
            if (nums[i] < (uint16_t)sys_n) {
                ind[count++] = nums[i];
            }
        }
        if (count < sys_t) {
            continue;
        }
        for (i = 1U; i < sys_t; i++) {
            for (j = 0U; j < i; j++) {
                if (ind[i] == ind[j]) {
                    eq = 1;
                }
            }
        }
        if (eq == 0) {
            break;
        }
    }

    for (j = 0U; j < sys_t; j++) {
        val[j] = (uint8_t)(1U << (ind[j] & 7U));
    }
    for (i = 0U; i < sys_n / 8U; i++) {
        e[i] = 0U;
        for (j = 0U; j < sys_t; j++) {
            e[i] |= (uint8_t)(val[j] & same_mask_b((uint16_t)i, (uint16_t)(ind[j] >> 3U)));
        }
    }
}

int main(void) {
    static const struct {
        const char *name;
        uint32_t sys_n;
        uint32_t sys_t;
        uint16_t gfmask;
    } suites[5] = {
        { "mceliece348864  (3488,  64)", 3488U,  64U,  0x0FFFU },
        { "mceliece460896  (4608,  96)", 4608U,  96U,  0x1FFFU },
        { "mceliece6688128 (6688, 128)", 6688U, 128U,  0x1FFFU },
        { "mceliece6960119 (6960, 119)", 6960U, 119U,  0x1FFFU },
        { "mceliece8192128 (8192, 128)", 8192U, 128U,  0x1FFFU }
    };

    const size_t pool_len = 1048576U; /* 1 MiB deterministic DRBG stream */
    uint8_t *pool;
    uint8_t e_buf[SAFE_MCELIECE_MAX_EBYTES];
    uint8_t seed[32];
    volatile uint32_t sink = 0U;
    const size_t iters = 3000U;
    size_t s, i;

    pool = (uint8_t *)malloc(pool_len);
    if (pool == NULL) {
        return 1;
    }
    memset(seed, 0x77, sizeof(seed));
    safe_mceliece_shake256(pool, pool_len, seed, sizeof(seed));

    printf("=== Classic McEliece gen_e Head-to-Head Microbenchmarks ===\n");
    printf("%-28s | %12s | %12s | %12s | %8s / %8s\n",
           "Parameter Set", "Upstream", "KAT-CT", "Floyd192-CT", "KAT Spd", "Floyd Spd");
    printf("-----------------------------+--------------+--------------+--------------+--------------------\n");

    for (s = 0U; s < 5U; s++) {
        ring_rng_t rng;
        double t0, t1, up_us, kat_us, floyd_us;

        rng.pool = pool;
        rng.pool_len = pool_len;
        rng.pos = 0U;
        t0 = now_ns();
        for (i = 0U; i < iters; i++) {
            upstream_pqclean_gen_e(
                e_buf, suites[s].sys_n, suites[s].sys_t, suites[s].gfmask,
                ring_rng_read, &rng
            );
            sink ^= e_buf[i & 63U];
        }
        t1 = now_ns();
        up_us = (t1 - t0) / ((double)iters * 1000.0);

        rng.pos = 0U;
        t0 = now_ns();
        for (i = 0U; i < iters; i++) {
            (void)safe_mceliece_gen_e_kat_ct(
                e_buf, suites[s].sys_n, suites[s].sys_t,
                ring_rng_read, &rng, NULL
            );
            sink ^= e_buf[i & 63U];
        }
        t1 = now_ns();
        kat_us = (t1 - t0) / ((double)iters * 1000.0);

        rng.pos = 0U;
        t0 = now_ns();
        for (i = 0U; i < iters; i++) {
            (void)safe_mceliece_gen_e_floyd192_ct(
                e_buf, suites[s].sys_n, suites[s].sys_t,
                ring_rng_read, &rng
            );
            sink ^= e_buf[i & 63U];
        }
        t1 = now_ns();
        floyd_us = (t1 - t0) / ((double)iters * 1000.0);

        printf("%-28s | %9.2f us | %9.2f us | %9.2f us | %6.2fx / %6.2fx\n",
               suites[s].name, up_us, kat_us, floyd_us,
               up_us / kat_us, up_us / floyd_us);
    }

    /* Also benchmark zero-IDIV Benes controlbits (w=12 n=4096 and w=13 n=8192). */
    {
        int16_t *pi = (int16_t *)malloc(8192U * sizeof(int16_t));
        uint8_t *cb = (uint8_t *)malloc(16384U);
        safe_mceliece_cb_ws_t *ws = (safe_mceliece_cb_ws_t *)malloc(sizeof(*ws));
        if (pi != NULL && cb != NULL && ws != NULL) {
            uint32_t k;
            double t0, t1;
            for (k = 0U; k < 8192U; k++) {
                pi[k] = (int16_t)(8191U - k);
            }
            t0 = now_ns();
            for (i = 0U; i < 20U; i++) {
                (void)safe_mceliece_controlbits_ct_ws(cb, pi, 12U, 4096U, ws);
                sink ^= cb[0];
            }
            t1 = now_ns();
            printf("\ncontrolbits_ct (w=12, n=4096, 0 IDIV + zeroize): %.2f ms/op\n",
                   (t1 - t0) / (20.0 * 1e6));

            t0 = now_ns();
            for (i = 0U; i < 10U; i++) {
                (void)safe_mceliece_controlbits_ct_ws(cb, pi, 13U, 8192U, ws);
                sink ^= cb[0];
            }
            t1 = now_ns();
            printf("controlbits_ct (w=13, n=8192, 0 IDIV + zeroize): %.2f ms/op\n",
                   (t1 - t0) / (10.0 * 1e6));
        }
        free(ws);
        free(cb);
        free(pi);
    }

    (void)sink;
    free(pool);
    return 0;
}
