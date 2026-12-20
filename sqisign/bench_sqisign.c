/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Head-to-head microbenchmarks comparing upstream SQIsign (Round 3) variable-time
 * and hardware-division big-integer/quaternion routines against constant-time,
 * zero-division safe_sqisign replacements.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include "safe_sqisign.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t bench_now_ns(void) {
#if !defined(_WIN32) && defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
#endif
    {
        clock_t c = clock();
        return ((uint64_t)c * UINT64_C(1000000000)) / (uint64_t)CLOCKS_PER_SEC;
    }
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
 * Upstream Reference Baselines (Non-CT / Hardware-DIV Algorithms from mp.c,
 * primality_test.h, integers.c, and ideal.c)
 * ========================================================================= */

static uint64_t upstream_div128by64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t *rem_out) {
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 u128_t;
    u128_t num = ((u128_t)hi << 64) | (u128_t)lo;
    uint64_t q = (uint64_t)(num / (u128_t)d);
    *rem_out = (uint64_t)(num % (u128_t)d);
    return q;
#else
    uint64_t q = 0;
    uint64_t r = 0;
    safe_pqc_ct_divmod128by64(hi, lo, d, &q, &r);
    *rem_out = r;
    return q;
#endif
}

static unsigned upstream_clz64_non_ct(uint64_t x) {
    unsigned c = 0U;
    int bit;
    for (bit = 63; bit >= 0; bit--) {
        if (((x >> (unsigned)bit) & UINT64_C(1)) != UINT64_C(0)) {
            return c;
        }
        c++;
    }
    return 64U;
}

/* Upstream Knuth Algorithm D mp_divmod_schoolbook with limb trimming & HW DIV. */
static void upstream_ibz_div_schoolbook(
    safe_sqisign_ibz_t *quotient,
    safe_sqisign_ibz_t *remainder,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t abs_a;
    safe_sqisign_ibz_t abs_b;
    uint64_t vn[SAFE_SQISIGN_NLIMBS];
    uint64_t un[SAFE_SQISIGN_NLIMBS + 1];
    int ulen;
    int vlen;
    int a_neg = (safe_sqisign_ibz_is_positive_ct(a) == 0);
    int b_neg = (safe_sqisign_ibz_is_positive_ct(b) == 0);
    int i;
    int j;

    memset(vn, 0, sizeof(vn));
    memset(un, 0, sizeof(un));
    safe_sqisign_ibz_abs_ct(&abs_a, a);
    safe_sqisign_ibz_abs_ct(&abs_b, b);

    ulen = SAFE_SQISIGN_LIMBS(a->bitlen);
    if (ulen > SAFE_SQISIGN_NLIMBS) {
        ulen = SAFE_SQISIGN_NLIMBS;
    }
    while (ulen > 1 && abs_a.limbs[ulen - 1] == UINT64_C(0)) {
        ulen--;
    }
    vlen = SAFE_SQISIGN_LIMBS(b->bitlen);
    if (vlen > SAFE_SQISIGN_NLIMBS) {
        vlen = SAFE_SQISIGN_NLIMBS;
    }
    while (vlen > 1 && abs_b.limbs[vlen - 1] == UINT64_C(0)) {
        vlen--;
    }

    safe_sqisign_ibz_init(quotient);
    safe_sqisign_ibz_init(remainder);
    quotient->bitlen = a->bitlen;
    remainder->bitlen = b->bitlen;

    if (vlen <= 0 || ulen < vlen) {
        if (ulen > 0) {
            memcpy(remainder->limbs, abs_a.limbs, (size_t)ulen * sizeof(uint64_t));
        }
    } else if (vlen == 1) {
        uint64_t d = abs_b.limbs[0];
        uint64_t rem = UINT64_C(0);
        for (i = ulen - 1; i >= 0; i--) {
            quotient->limbs[i] = upstream_div128by64(rem, abs_a.limbs[i], d, &rem);
        }
        remainder->limbs[0] = rem;
    } else {
        unsigned shift = upstream_clz64_non_ct(abs_b.limbs[vlen - 1]);
        uint64_t carry = UINT64_C(0);
        int qlen = ulen - vlen + 1;

        for (i = 0; i < vlen; i++) {
            uint64_t w = abs_b.limbs[i];
            vn[i] = (shift == 0U) ? w : ((w << shift) | carry);
            carry = (shift == 0U) ? UINT64_C(0) : (w >> (64U - shift));
        }
        carry = UINT64_C(0);
        for (i = 0; i < ulen; i++) {
            uint64_t w = abs_a.limbs[i];
            un[i] = (shift == 0U) ? w : ((w << shift) | carry);
            carry = (shift == 0U) ? UINT64_C(0) : (w >> (64U - shift));
        }
        un[ulen] = carry;

        for (j = qlen - 1; j >= 0; j--) {
            uint64_t qhat;
            uint64_t rhat = UINT64_C(0);
            int rhat_ovf = 0;

            if (un[j + vlen] >= vn[vlen - 1]) {
                qhat = UINT64_MAX;
                rhat = un[j + vlen - 1] + vn[vlen - 1];
                rhat_ovf = (rhat < un[j + vlen - 1]);
            } else {
                qhat = upstream_div128by64(un[j + vlen], un[j + vlen - 1], vn[vlen - 1], &rhat);
            }

            while (!rhat_ovf) {
                uint64_t hi;
                uint64_t lo;
                safe_pqc_mul64_u128(qhat, vn[vlen - 2], &hi, &lo);
                if (hi > rhat || (hi == rhat && lo > un[j + vlen - 2])) {
                    qhat--;
                    rhat += vn[vlen - 1];
                    if (rhat < vn[vlen - 1]) {
                        rhat_ovf = 1;
                    }
                } else {
                    break;
                }
            }

            {
                uint64_t borrow = UINT64_C(0);
                uint64_t mul_c = UINT64_C(0);
                for (i = 0; i < vlen; i++) {
                    uint64_t hi;
                    uint64_t lo;
                    uint64_t c1;
                    safe_pqc_mul64_u128(qhat, vn[i], &hi, &lo);
                    lo = safe_pqc_add64_carry(lo, mul_c, UINT64_C(0), &c1);
                    mul_c = hi + c1;
                    un[j + i] = safe_pqc_sub64_borrow(un[j + i], lo, borrow, &borrow);
                }
                un[j + vlen] = safe_pqc_sub64_borrow(un[j + vlen], mul_c, borrow, &borrow);

                if (borrow != UINT64_C(0)) {
                    uint64_t addc = UINT64_C(0);
                    qhat--;
                    for (i = 0; i < vlen; i++) {
                        un[j + i] = safe_pqc_add64_carry(un[j + i], vn[i], addc, &addc);
                    }
                    un[j + vlen] += addc;
                }
            }
            quotient->limbs[j] = qhat;
        }

        for (i = 0; i < vlen; i++) {
            uint64_t lo = un[i];
            uint64_t hi = (i + 1 < vlen) ? un[i + 1] : UINT64_C(0);
            remainder->limbs[i] = (shift == 0U) ? lo : ((lo >> shift) | (hi << (64U - shift)));
        }
    }

    if (a_neg != b_neg) {
        safe_sqisign_ibz_neg_ct(quotient, quotient);
    }
    if (a_neg) {
        safe_sqisign_ibz_neg_ct(remainder, remainder);
    }
}

/* Upstream qlapoty_mod_digit + qlapoty_find_jacobi_minus_one + small-prime DIV sieve. */
static const uint32_t bench_small_primes_54[] = {
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
    71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
    163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257
};

static uint64_t upstream_qlapoty_mod_digit(const safe_sqisign_ibz_t *n, uint64_t m) {
    int nlimbs = SAFE_SQISIGN_LIMBS(n->bitlen);
    uint64_t r = UINT64_C(0);
    int i;
    for (i = nlimbs - 1; i >= 0; i--) {
        (void)upstream_div128by64(r, n->limbs[i], m, &r);
    }
    return r;
}

static uint32_t upstream_sieve_and_jacobi_div(const safe_sqisign_ibz_t *n) {
    size_t i;
    uint32_t acc_out = 0U;
    for (i = 0U; i < sizeof(bench_small_primes_54) / sizeof(bench_small_primes_54[0]); i++) {
        uint32_t p = bench_small_primes_54[i];
        uint64_t r = upstream_qlapoty_mod_digit(n, (uint64_t)p);
        if (r == UINT64_C(0)) {
            return 0U;
        }
        acc_out ^= (uint32_t)r;
    }
    if ((n->limbs[0] & UINT64_C(7)) == UINT64_C(5)) {
        return acc_out ^ 2U;
    }
    for (i = 0U; i < 33U; i++) {
        uint32_t a = bench_small_primes_54[i];
        uint64_t r = upstream_qlapoty_mod_digit(n, (uint64_t)a);
        uint32_t e = (a - 1U) >> 1U;
        uint64_t base = r;
        uint64_t acc = UINT64_C(1);
        if (r == UINT64_C(0)) {
            continue;
        }
        while (e != 0U) {
            if ((e & 1U) != 0U) {
                acc = (acc * base) % (uint64_t)a;
            }
            base = (base * base) % (uint64_t)a;
            e >>= 1U;
        }
        if (acc == (uint64_t)(a - 1U)) {
            return acc_out ^ a;
        }
    }
    return acc_out;
}

/* Upstream variable-time Euclidean / Lehmer XGCD & InvMod with HW DIV. */
static void upstream_ibz_xgcd_var(
    safe_sqisign_ibz_t *g_out,
    safe_sqisign_ibz_t *u_out,
    safe_sqisign_ibz_t *v_out,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
) {
    safe_sqisign_ibz_t r0, r1, s0, s1, t0, t1;
    safe_sqisign_ibz_abs_ct(&r0, a);
    safe_sqisign_ibz_abs_ct(&r1, b);
    safe_sqisign_ibz_set(&s0, 1, 2);
    safe_sqisign_ibz_set(&s1, 0, 2);
    safe_sqisign_ibz_set(&t0, 0, 2);
    safe_sqisign_ibz_set(&t1, 1, 2);

    while (safe_sqisign_ibz_is_zero_ct(&r1) == 0) {
        safe_sqisign_ibz_t q, r2, p, s2, t2;
        upstream_ibz_div_schoolbook(&q, &r2, &r0, &r1);
        safe_sqisign_ibz_mul_ct(&p, &q, &s1);
        safe_sqisign_ibz_sub_ct(&s2, &s0, &p);
        safe_sqisign_ibz_mul_ct(&p, &q, &t1);
        safe_sqisign_ibz_sub_ct(&t2, &t0, &p);
        safe_sqisign_ibz_copy(&r0, &r1);
        safe_sqisign_ibz_copy(&r1, &r2);
        safe_sqisign_ibz_copy(&s0, &s1);
        safe_sqisign_ibz_copy(&s1, &s2);
        safe_sqisign_ibz_copy(&t0, &t1);
        safe_sqisign_ibz_copy(&t1, &t2);
    }
    safe_sqisign_ibz_copy(g_out, &r0);
    safe_sqisign_ibz_copy(u_out, &s0);
    safe_sqisign_ibz_copy(v_out, &t0);
}

static int upstream_ibz_invmod_var(
    safe_sqisign_ibz_t *inv,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *mod
) {
    safe_sqisign_ibz_t g, u, v, q;
    upstream_ibz_xgcd_var(&g, &u, &v, a, mod);
    upstream_ibz_div_schoolbook(&q, inv, &u, mod);
    if (safe_sqisign_ibz_is_positive_ct(inv) == 0) {
        safe_sqisign_ibz_add_ct(inv, inv, mod);
    }
    return safe_sqisign_ibz_is_one_ct(&g);
}

/* Upstream variable-time Heron/Newton integer floor square root with limb trimming. */
static void upstream_ibz_sqrt_floor_var(
    safe_sqisign_ibz_t *s_out,
    const safe_sqisign_ibz_t *a
) {
    safe_sqisign_ibz_t x, q, r;
    int bits = safe_sqisign_ibz_bitsize_ct(a);
    if (bits == 0) {
        safe_sqisign_ibz_init(s_out);
        return;
    }
    safe_sqisign_ibz_mul_2exp_ct(&x, &safe_sqisign_ibz_const_one, (uint32_t)((bits + 1) >> 1));
    for (;;) {
        safe_sqisign_ibz_t sum, next;
        upstream_ibz_div_schoolbook(&q, &r, a, &x);
        safe_sqisign_ibz_add_ct(&sum, &x, &q);
        safe_sqisign_ibz_div_2exp_ct(&next, &sum, 1U);
        if (safe_sqisign_ibz_cmp_ct(&next, &x) >= 0) {
            break;
        }
        safe_sqisign_ibz_copy(&x, &next);
    }
    safe_sqisign_ibz_copy(s_out, &x);
}

/* Upstream non-CT Cornacchia (DIV Jacobi + binary branchy powmod + early-exit Euclid). */
static int upstream_cornacchia_var(
    safe_sqisign_ibz_t *x,
    safe_sqisign_ibz_t *y,
    const safe_sqisign_ibz_t *p
) {
    uint32_t a = 0U;
    size_t i;
    safe_sqisign_ibz_t base, exp_e, acc, q, s;
    int ebits;
    int b;

    if ((p->limbs[0] & UINT64_C(7)) == UINT64_C(5)) {
        a = 2U;
    } else {
        for (i = 0U; i < 33U; i++) {
            uint32_t cand = bench_small_primes_54[i];
            uint64_t rem = upstream_qlapoty_mod_digit(p, (uint64_t)cand);
            uint32_t e = (cand - 1U) >> 1U;
            uint64_t bs = rem;
            uint64_t ac = UINT64_C(1);
            if (rem == UINT64_C(0)) {
                continue;
            }
            while (e != 0U) {
                if ((e & 1U) != 0U) {
                    ac = (ac * bs) % (uint64_t)cand;
                }
                bs = (bs * bs) % (uint64_t)cand;
                e >>= 1U;
            }
            if (ac == (uint64_t)(cand - 1U)) {
                a = cand;
                break;
            }
        }
    }
    if (a == 0U) {
        return 0;
    }

    safe_sqisign_ibz_set_u64(&base, (uint64_t)a, 65);
    safe_sqisign_ibz_div_2exp_ct(&exp_e, p, 2U);
    safe_sqisign_ibz_set(&acc, 1, 2);
    ebits = safe_sqisign_ibz_bitsize_ct(&exp_e);
    for (b = ebits - 1; b >= 0; b--) {
        safe_sqisign_ibz_t prod;
        safe_sqisign_ibz_mul_ct(&prod, &acc, &acc);
        upstream_ibz_div_schoolbook(&q, &acc, &prod, p);
        if (((exp_e.limbs[b >> 6] >> ((unsigned)b & 63U)) & UINT64_C(1)) != UINT64_C(0)) {
            safe_sqisign_ibz_mul_ct(&prod, &acc, &base);
            upstream_ibz_div_schoolbook(&q, &acc, &prod, p);
        }
    }

    upstream_ibz_sqrt_floor_var(&s, p);
    {
        safe_sqisign_ibz_t r0, r1, r2;
        safe_sqisign_ibz_copy(&r0, p);
        safe_sqisign_ibz_copy(&r1, &acc);
        while (safe_sqisign_ibz_cmp_ct(&r1, &s) > 0) {
            upstream_ibz_div_schoolbook(&q, &r2, &r0, &r1);
            safe_sqisign_ibz_copy(&r0, &r1);
            safe_sqisign_ibz_copy(&r1, &r2);
        }
        upstream_ibz_div_schoolbook(&q, &r2, &r0, &r1);
        if (safe_sqisign_ibz_cmp_ct(&r2, &r1) <= 0) {
            safe_sqisign_ibz_copy(x, &r2);
            safe_sqisign_ibz_copy(y, &r1);
        } else {
            safe_sqisign_ibz_copy(x, &r1);
            safe_sqisign_ibz_copy(y, &r2);
        }
    }
    return 1;
}

/* Upstream ideal.c:398-408 rejection loop: sample in [1, norm]^4 until gcd(Nrd, norm) == 1. */
static unsigned upstream_rerand_rejection_loop(
    safe_sqisign_quat_alg_elem_t *gen_out,
    const safe_sqisign_ibz_t *norm,
    const safe_sqisign_quat_alg_t *alg,
    bench_rng_t *rng
) {
    unsigned tries = 0U;
    safe_sqisign_ibz_t q, nrd, g, u_ign, v_ign;
    int nw = SAFE_SQISIGN_LIMBS(norm->bitlen);
    int c;
    int w;

    safe_sqisign_ibz_set(&gen_out->denom, 1, 2);
    for (;;) {
        safe_sqisign_ibz_t raw;
        tries++;
        for (c = 0; c < 4; c++) {
            uint64_t buf[SAFE_SQISIGN_NLIMBS];
            memset(buf, 0, sizeof(buf));
            for (w = 0; w < nw; w++) {
                buf[w] = bench_rng_next(rng);
            }
            safe_sqisign_ibz_copy_digits_ct(&raw, buf, nw);
            upstream_ibz_div_schoolbook(&q, &gen_out->coord.v[c], &raw, norm);
            if (safe_sqisign_ibz_is_zero_ct(&gen_out->coord.v[c]) != 0) {
                safe_sqisign_ibz_set(&gen_out->coord.v[c], 1, 2);
            }
        }
        safe_sqisign_quat_alg_norm_int_ct(&nrd, gen_out, alg);
        upstream_ibz_xgcd_var(&g, &u_ign, &v_ign, &nrd, norm);
        if (safe_sqisign_ibz_is_one_ct(&g) != 0) {
            return tries;
        }
    }
}

/* =========================================================================
 * Benchmark Driver
 * ========================================================================= */

static void print_row(
    const char *label,
    uint64_t up_ns,
    unsigned iters_up,
    uint64_t safe_ns,
    unsigned iters_safe
) {
    uint64_t up_per = up_ns / (uint64_t)iters_up;
    uint64_t safe_per = safe_ns / (uint64_t)iters_safe;
    uint64_t ratio_x100 = (safe_per > 0U)
                              ? ((up_per * UINT64_C(100) + (safe_per >> 1)) / safe_per)
                              : UINT64_C(0);
    printf("| %-40s | %9" PRIu64 " ns | %9" PRIu64 " ns | %3" PRIu64 ".%02" PRIu64 "x |\n",
           label,
           up_per,
           safe_per,
           ratio_x100 / UINT64_C(100),
           ratio_x100 % UINT64_C(100));
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    unsigned n_fast = quick ? 40U : 2000U;
    unsigned n_med  = quick ? 20U : 500U;
    unsigned n_corn = quick ? 5U  : 200U;
    bench_rng_t rng = { UINT64_C(0x123456789abcdef0) };
    safe_sqisign_ibz_t a650, b326, p342, pow2_196, odd196, comp_norm196;
    safe_sqisign_ibz_t q_out, r_out, u_out, v_out;
    safe_sqisign_quat_alg_elem_t q_elem;
    volatile uint64_t sink = UINT64_C(0);
    uint64_t t0, t1, up_ns, safe_ns;
    unsigned i;
    int w;

    /* 1. 650-bit dividend, 326-bit divisor (p324_3 lattice bounding-box dimensions). */
    {
        uint64_t buf[11];
        for (w = 0; w < 11; w++) {
            buf[w] = bench_rng_next(&rng);
        }
        buf[10] &= UINT64_C(0x3ff);
        safe_sqisign_ibz_copy_bits_ct(&a650, buf, 650);
    }
    b326 = safe_sqisign_pinfty_p324_3.p;

    /* 2. Live 342-bit Round-3 NIST KAT prime p == 1 (mod 4) from p324_3. */
    safe_sqisign_ibz_init(&p342);
    p342.bitlen = 344;
    p342.limbs[0] = UINT64_C(0xb5a20247a76c0fe5);
    p342.limbs[1] = UINT64_C(0x7fc9a3769235bf8a);
    p342.limbs[2] = UINT64_C(0x92b317b1df8f5627);
    p342.limbs[3] = UINT64_C(0xef9928028782060d);
    p342.limbs[4] = UINT64_C(0xabc6ef929aa47e7b);
    p342.limbs[5] = UINT64_C(0x0000000000202679);

    /* 3. 2^196 modulus and 196-bit odd secret degree (sign.c:333 response inversion). */
    safe_sqisign_ibz_mul_2exp_ct(&pow2_196, &safe_sqisign_ibz_const_one, 196U);
    {
        uint64_t buf[4];
        for (w = 0; w < 4; w++) {
            buf[w] = bench_rng_next(&rng);
        }
        buf[0] |= UINT64_C(1);
        buf[3] &= UINT64_C(0xf);
        safe_sqisign_ibz_copy_bits_ct(&odd196, buf, 196);
    }

    /* 4. 196-bit composite odd norm = 3*5*7*11*13*17*19*23 * odd_168 (ideal.c:398). */
    {
        safe_sqisign_ibz_t sp, tail;
        uint64_t buf[3];
        safe_sqisign_ibz_set_u64(&sp, UINT64_C(111546435), 65);
        buf[0] = bench_rng_next(&rng) | UINT64_C(1);
        buf[1] = bench_rng_next(&rng);
        buf[2] = (bench_rng_next(&rng) & UINT64_C(0xffffff)) | UINT64_C(0x800000);
        safe_sqisign_ibz_copy_bits_ct(&tail, buf, 168);
        safe_sqisign_ibz_mul_ct(&comp_norm196, &sp, &tail);
    }

    printf("SQIsign (Round 3 p324_3, IBZ_NLIMBS=%d) Head-to-Head Microbenchmarks\n",
           SAFE_SQISIGN_NLIMBS);
    printf("| %-40s | %12s | %12s | %6s |\n",
           "Operation", "Upstream DIV", "Safe-PQC CT", "Ratio");
    printf("|------------------------------------------|--------------|--------------|--------|\n");

    /* Bench 1: ibz_div (650-bit / 326-bit) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        a650.limbs[0] ^= (uint64_t)i;
        upstream_ibz_div_schoolbook(&q_out, &r_out, &a650, &b326);
        sink ^= q_out.limbs[0] ^ r_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        a650.limbs[0] ^= (uint64_t)i;
        safe_sqisign_ibz_divmod_ct(&q_out, &r_out, &a650, &b326);
        sink ^= q_out.limbs[0] ^ r_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_div (650b / 326b)", up_ns, n_fast, safe_ns, n_fast);

    /* Bench 2: Prime sieve + Jacobi base scan (342-bit) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        sink ^= (uint64_t)upstream_sieve_and_jacobi_div(&p342);
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        int s_ok = safe_sqisign_sieve_small_primes_ct(&p342, 257U);
        uint32_t jb = safe_sqisign_find_jacobi_minus_one_ct(&p342);
        sink ^= (uint64_t)(uint32_t)s_ok ^ (uint64_t)jb;
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("Sieve + Jacobi scan (342b, SplitRank)", up_ns, n_fast, safe_ns, n_fast);

    /* Bench 3: ibz_sqrt_floor (650-bit) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        a650.limbs[0] ^= (uint64_t)i;
        upstream_ibz_sqrt_floor_var(&q_out, &a650);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_fast; i++) {
        a650.limbs[0] ^= (uint64_t)i;
        safe_sqisign_ibz_sqrt_floor_ct(&q_out, &a650);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_sqrt_floor (650b)", up_ns, n_fast, safe_ns, n_fast);

    /* Bench 4: Power-of-two inverse mod 2^196 (sign.c:333 anti-pattern -> Hensel) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] = (odd196.limbs[0] + UINT64_C(2)) | UINT64_C(1);
        (void)upstream_ibz_invmod_var(&q_out, &odd196, &pow2_196);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] = (odd196.limbs[0] + UINT64_C(2)) | UINT64_C(1);
        (void)safe_sqisign_ibz_invmod_2e_ct(&q_out, &odd196, 196);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_invmod mod 2^196 (Hensel vs Euclid)", up_ns, n_med, safe_ns, n_med);

    /* Bench 5: Odd-modulus ibz_invmod (326-bit prime) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] += UINT64_C(2);
        (void)upstream_ibz_invmod_var(&q_out, &odd196, &b326);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] += UINT64_C(2);
        (void)safe_sqisign_ibz_invmod_ct(&q_out, &odd196, &b326);
        sink ^= q_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_invmod odd (326b, BY-62 divsteps)", up_ns, n_med, safe_ns, n_med);

    /* Bench 6: Full canonical minimal-Bezout ibz_xgcd (326-bit) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] += UINT64_C(2);
        upstream_ibz_xgcd_var(&q_out, &u_out, &v_out, &odd196, &b326);
        sink ^= u_out.limbs[0] ^ v_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_med; i++) {
        odd196.limbs[0] += UINT64_C(2);
        safe_sqisign_ibz_xgcd_ct(&q_out, &u_out, &v_out, &odd196, &b326);
        sink ^= u_out.limbs[0] ^ v_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_xgcd minimal-Bezout (326b)", up_ns, n_med, safe_ns, n_med);

    /* Bench 7: ibz_cornacchia_prime (342-bit Round-3 KAT prime) */
    t0 = bench_now_ns();
    for (i = 0U; i < n_corn; i++) {
        (void)upstream_cornacchia_var(&u_out, &v_out, &p342);
        sink ^= u_out.limbs[0] ^ v_out.limbs[0];
    }
    t1 = bench_now_ns();
    up_ns = t1 - t0;

    t0 = bench_now_ns();
    for (i = 0U; i < n_corn; i++) {
        (void)safe_sqisign_ibz_cornacchia_prime_ct(&u_out, &v_out, &p342);
        sink ^= u_out.limbs[0] ^ v_out.limbs[0];
    }
    t1 = bench_now_ns();
    safe_ns = t1 - t0;
    print_row("ibz_cornacchia_prime (342b KAT prime)", up_ns, n_corn, safe_ns, n_corn);

    /* Bench 8: Quaternion ideal rerandomizer (196-bit composite odd norm) */
    {
        unsigned total_tries = 0U;
        t0 = bench_now_ns();
        for (i = 0U; i < n_med; i++) {
            total_tries += upstream_rerand_rejection_loop(
                &q_elem,
                &comp_norm196,
                &safe_sqisign_pinfty_p324_3,
                &rng
            );
            sink ^= q_elem.coord.v[0].limbs[0];
        }
        t1 = bench_now_ns();
        up_ns = t1 - t0;

        t0 = bench_now_ns();
        for (i = 0U; i < n_med; i++) {
            (void)safe_sqisign_coprime_rerand_ct(
                &q_elem,
                &comp_norm196,
                &safe_sqisign_pinfty_p324_3,
                i,
                i + 5U,
                i + 11U,
                NULL
            );
            sink ^= q_elem.coord.v[0].limbs[0];
        }
        t1 = bench_now_ns();
        safe_ns = t1 - t0;
        print_row("O0 coprime rerand (196b, Theorem 2.1)", up_ns, n_med, safe_ns, n_med);
        {
            uint64_t avg_x100 = ((uint64_t)total_tries * UINT64_C(100)) / (uint64_t)n_med;
            printf("(Upstream gcd==1 rejection avg tries/call: %" PRIu64 ".%02" PRIu64 " -> 1.00 fixed; sink=%" PRIx64 ")\n",
                   avg_x100 / UINT64_C(100),
                   avg_x100 % UINT64_C(100),
                   (uint64_t)sink & UINT64_C(0xff));
        }
    }

    return 0;
}
