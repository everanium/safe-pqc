/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Constant-time, zero-DIV, zero-FPU ISO C99 multi-limb signed big-integer,
 * SplitRank reciprocal prime-sieve, integer square-root, 4D lattice bounding
 * parallelogram, Bernstein-Yang divsteps GCD/XGCD/InvMod/Kronecker, Hensel
 * power-of-two inversion, masked crossing-latch Cornacchia two-square solver,
 * and Theorem 2.1 oversized-prime quaternion ideal rerandomizer for SQIsign.
 */

#ifndef SAFE_SQISIGN_H
#define SAFE_SQISIGN_H

#include "../include/safe_pqc.h"
#include "../include/safe_posit.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Multi-Limb Signed Two's-Complement Container Matching Upstream struct ibz_t
 *
 * Upstream SQIsign (Round 3) defines struct ibz_t as { int bitlen; digit_t
 * limbs[IBZ_NLIMBS]; } with 64-bit limbs at RADIX=64:
 *   - p324_3 (Level 1): 30 limbs (1920 bits)
 *   - p500_27 (Level 3): 40 limbs (2560 bits)
 *   - p664_17 (Level 5): 55 limbs (3520 bits)
 *
 * limbs[0 .. L-1] (where L = (bitlen + 63) >> 6) stores the signed value in
 * two's-complement form with the sign bit extended to bit 63 of limbs[L-1].
 * bitlen is the public precision bound (-2^(bitlen-1) < value < 2^(bitlen-1)).
 * ========================================================================= */

#ifndef SAFE_SQISIGN_NLIMBS
#ifdef IBZ_NLIMBS
#define SAFE_SQISIGN_NLIMBS IBZ_NLIMBS
#else
#define SAFE_SQISIGN_NLIMBS 30
#endif
#endif

#define SAFE_SQISIGN_RADIX        64
#define SAFE_SQISIGN_MAX_BITS     (SAFE_SQISIGN_NLIMBS * SAFE_SQISIGN_RADIX)
#define SAFE_SQISIGN_LIMBS(bits)  ((int)(((unsigned)(bits) + 63U) >> 6U))

typedef uint64_t safe_sqisign_digit_t;
typedef int64_t  safe_sqisign_sdigit_t;

typedef struct safe_sqisign_ibz_t {
    int bitlen;
    safe_sqisign_digit_t limbs[SAFE_SQISIGN_NLIMBS];
} safe_sqisign_ibz_t;

typedef struct safe_sqisign_vec_2_t {
    safe_sqisign_ibz_t v[2];
} safe_sqisign_vec_2_t;

typedef struct safe_sqisign_vec_4_t {
    safe_sqisign_ibz_t v[4];
} safe_sqisign_vec_4_t;

typedef struct safe_sqisign_mat_2x2_t {
    safe_sqisign_ibz_t m[2][2];
} safe_sqisign_mat_2x2_t;

typedef struct safe_sqisign_mat_4x4_t {
    safe_sqisign_ibz_t m[4][4];
} safe_sqisign_mat_4x4_t;

typedef struct safe_sqisign_quat_alg_t {
    safe_sqisign_ibz_t p;
} safe_sqisign_quat_alg_t;

typedef struct safe_sqisign_quat_alg_elem_t {
    safe_sqisign_ibz_t denom;
    safe_sqisign_vec_4_t coord;
} safe_sqisign_quat_alg_elem_t;

typedef struct safe_sqisign_quat_lattice_t {
    safe_sqisign_ibz_t denom;
    safe_sqisign_mat_4x4_t basis;
} safe_sqisign_quat_lattice_t;

/* 128-bit unsigned 4-coordinate O0 quaternion entry (denom = 1). */
typedef struct safe_sqisign_o0_gen128_t {
    uint64_t coord[4][2];
} safe_sqisign_o0_gen128_t;

/* Precomputed SplitRank floor-reciprocal entry for small sieve primes. */
typedef struct safe_sqisign_prime_recip_t {
    uint32_t p;
    uint32_t shift;
    uint32_t recip32;
    uint64_t recip64;
} safe_sqisign_prime_recip_t;

/* Callback prototype matching upstream quat_lll_dual_reduce_ideal. */
typedef void (*safe_sqisign_dual_reduce_fn)(
    safe_sqisign_quat_lattice_t *reduced,
    safe_sqisign_ibz_t gram_diag[4],
    safe_sqisign_mat_4x4_t *ainv,
    const safe_sqisign_quat_lattice_t *lat,
    const safe_sqisign_quat_alg_t *alg
);

extern const safe_sqisign_ibz_t safe_sqisign_ibz_const_zero;
extern const safe_sqisign_ibz_t safe_sqisign_ibz_const_one;
extern const safe_sqisign_ibz_t safe_sqisign_ibz_const_two;
extern const safe_sqisign_ibz_t safe_sqisign_ibz_const_three;

extern const safe_sqisign_quat_alg_t safe_sqisign_pinfty_p324_3;

/* =========================================================================
 * Foundational Constant-Time ibz Initialization, Arithmetic, and Predicates
 *
 * Boolean predicates follow upstream mp.h convention: -1 when true, 0 when false.
 * ========================================================================= */

void safe_sqisign_ibz_init(safe_sqisign_ibz_t *x);
void safe_sqisign_ibz_zeroize(safe_sqisign_ibz_t *x);
void safe_sqisign_ibz_set(safe_sqisign_ibz_t *a, int64_t x, int bitlen);
void safe_sqisign_ibz_set_u64(safe_sqisign_ibz_t *a, uint64_t x, int bitlen);
int32_t safe_sqisign_ibz_get(const safe_sqisign_ibz_t *a);

void safe_sqisign_ibz_copy(safe_sqisign_ibz_t *target, const safe_sqisign_ibz_t *value);
void safe_sqisign_ibz_swap(safe_sqisign_ibz_t *a, safe_sqisign_ibz_t *b);
void safe_sqisign_ibz_cswap(safe_sqisign_ibz_t *a, safe_sqisign_ibz_t *b, uint64_t cond);

int  safe_sqisign_ibz_get_bound(const safe_sqisign_ibz_t *x);
void safe_sqisign_ibz_set_bound_ct(safe_sqisign_ibz_t *a, int bitlen);
void safe_sqisign_ibz_copy_bits_ct(
    safe_sqisign_ibz_t *target,
    const safe_sqisign_digit_t *source,
    int bitlen
);
void safe_sqisign_ibz_copy_digits_ct(
    safe_sqisign_ibz_t *target,
    const safe_sqisign_digit_t *source,
    int numwords
);

/*
 * Constant-time replacements for leaky ibz_to_digits: copies a fixed public
 * word count without invoking variable-time ibz_bitsize.
 */
void safe_sqisign_ibz_to_digits_ct(
    safe_sqisign_digit_t *target,
    const safe_sqisign_ibz_t *source
);
void safe_sqisign_ibz_to_digits_bounded_ct(
    safe_sqisign_digit_t *target,
    size_t target_words,
    const safe_sqisign_ibz_t *source
);

#define SAFE_SQISIGN_IBZ_TO_DIGIT_ARRAY_CT(T, I) \
    safe_sqisign_ibz_to_digits_bounded_ct((T), sizeof(T) / sizeof((T)[0]), (I))

void safe_sqisign_ibz_add_ct(
    safe_sqisign_ibz_t *sum,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);
void safe_sqisign_ibz_sub_ct(
    safe_sqisign_ibz_t *diff,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);
void safe_sqisign_ibz_neg_ct(safe_sqisign_ibz_t *neg, const safe_sqisign_ibz_t *a);
void safe_sqisign_ibz_cneg_ct(
    safe_sqisign_ibz_t *out,
    const safe_sqisign_ibz_t *a,
    uint64_t mask
);
void safe_sqisign_ibz_abs_ct(safe_sqisign_ibz_t *abs_out, const safe_sqisign_ibz_t *a);
void safe_sqisign_ibz_mul_ct(
    safe_sqisign_ibz_t *prod,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

void safe_sqisign_ibz_div_2exp_ct(
    safe_sqisign_ibz_t *quotient,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
);
void safe_sqisign_ibz_mul_2exp_ct(
    safe_sqisign_ibz_t *product,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
);
void safe_sqisign_ibz_mod2exp_ct(
    safe_sqisign_ibz_t *r,
    const safe_sqisign_ibz_t *a,
    uint32_t exp
);

/* =========================================================================
 * Block 1: Zero-DIV Constant-Time Division, Modulo, Rounded Division, and
 * Constant-Prime SplitRank Reciprocal Sieve
 * ========================================================================= */

/*
 * Truncated-toward-zero Euclidean division matching upstream ibz_div:
 * a = quotient * b + remainder with 0 <= |remainder| < |b|, where remainder
 * carries the sign of a (or 0). Either quotient or remainder may be NULL or
 * alias a or b (provided quotient != remainder when both are non-NULL).
 */
void safe_sqisign_ibz_divmod_ct(
    safe_sqisign_ibz_t *quotient,
    safe_sqisign_ibz_t *remainder,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

/*
 * Floored-toward-negative-infinity division: a = quotient * b + remainder where
 * quotient = floor(a / b) and remainder carries the sign of b (or 0).
 */
void safe_sqisign_ibz_floored_divmod_ct(
    safe_sqisign_ibz_t *quotient,
    safe_sqisign_ibz_t *remainder,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

/* Non-negative Euclidean remainder r in [0, |b|) matching upstream ibz_mod. */
void safe_sqisign_ibz_mod_ct(
    safe_sqisign_ibz_t *r,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

/* Non-negative single-word remainder (n mod d) in [0, d) with 0 DIVs. */
uint64_t safe_sqisign_ibz_mod_u64_ct(const safe_sqisign_ibz_t *n, uint64_t d);
unsigned long safe_sqisign_ibz_mod_ui_ct(const safe_sqisign_ibz_t *n, unsigned long d);

/* Returns -1 when b divides a, 0 otherwise. */
int safe_sqisign_ibz_divides_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

/*
 * Nearest-integer rounded division with exact halfway ties rounded toward zero,
 * matching all 28 signed corner cases of upstream ibz_rounded_div.
 */
void safe_sqisign_ibz_rounded_div_ct(
    safe_sqisign_ibz_t *q,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

/*
 * SplitRank precomputed-reciprocal reduction of non-negative n modulo one of
 * the 171 small odd primes in [3, 1021] (index 0..170), plus full constant-time
 * small-prime trial sieve up to sieve_bound (e.g. 509 or 1021). Returns 1 if n
 * has no small prime factor <= sieve_bound (or equals that prime), 0 if composite.
 */
uint32_t safe_sqisign_mod_sieve_prime_ct(
    const safe_sqisign_ibz_t *n,
    unsigned prime_index
);
int safe_sqisign_sieve_small_primes_ct(
    const safe_sqisign_ibz_t *n,
    uint32_t sieve_bound
);
uint32_t safe_sqisign_find_jacobi_minus_one_ct(const safe_sqisign_ibz_t *n);

/* =========================================================================
 * Block 2: Zero-DIV Constant-Time ibz_sqrt_floor_ct, Branchless Predicates,
 * and 4D Lattice Bounding Parallelogram (Closing ct-lattice-known.supp)
 * ========================================================================= */

int safe_sqisign_ibz_cmp_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);
int safe_sqisign_ibz_cmp_int32_ct(const safe_sqisign_ibz_t *x, int32_t y);
int safe_sqisign_ibz_is_zero_ct(const safe_sqisign_ibz_t *x);
int safe_sqisign_ibz_is_one_ct(const safe_sqisign_ibz_t *x);
int safe_sqisign_ibz_is_positive_ct(const safe_sqisign_ibz_t *x);
int safe_sqisign_ibz_is_even_ct(const safe_sqisign_ibz_t *x);
int safe_sqisign_ibz_is_odd_ct(const safe_sqisign_ibz_t *x);
int safe_sqisign_ibz_bitsize_ct(const safe_sqisign_ibz_t *a);
int safe_sqisign_ibz_two_adic_ct(const safe_sqisign_ibz_t *pow);

/*
 * Fixed-schedule restoring digit-by-digit binary integer square root: computes
 * s = floor(sqrt(a)) for any non-negative ibz a in [0, 2^(MAX_BITS-1) - 1]
 * using only public a->bitlen loop bounds, 0 multiplications, and 0 divisions.
 */
void safe_sqisign_ibz_sqrt_floor_ct(
    safe_sqisign_ibz_t *sqrt_out,
    const safe_sqisign_ibz_t *a
);

/*
 * Constant-time post-dual-reduction bounding parallelogram box and unimodular
 * transpose U = Ainv^T, eliminating all variable-time ibz_div, ibz_sqrt_floor,
 * ibz_bitsize, and normalise leaks exempted in test/ct-lattice-known.supp.
 */
int safe_sqisign_quat_bound_box_from_dual_ct(
    safe_sqisign_vec_4_t *box,
    safe_sqisign_mat_4x4_t *u_out,
    const safe_sqisign_ibz_t gram_diag[4],
    const safe_sqisign_mat_4x4_t *ainv,
    const safe_sqisign_ibz_t *lat_m00,
    const safe_sqisign_ibz_t *pinfty_p,
    const safe_sqisign_ibz_t *radius
);

int safe_sqisign_quat_lattice_bound_parallelogram_ct(
    safe_sqisign_vec_4_t *box,
    safe_sqisign_mat_4x4_t *u_out,
    const safe_sqisign_quat_lattice_t *lat,
    const safe_sqisign_ibz_t *radius,
    const safe_sqisign_quat_alg_t *pinfty,
    safe_sqisign_dual_reduce_fn dual_reduce
);

/* =========================================================================
 * Block 3: Zero-DIV Constant-Time 62-Step Batched Bernstein-Yang GCD,
 * Canonical Minimal-Bezout XGCD, InvMod, Hensel InvMod2e, CRT, and Legendre
 * ========================================================================= */

void safe_sqisign_ibz_gcd_ct(
    safe_sqisign_ibz_t *gcd,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

void safe_sqisign_ibz_xgcd_ct(
    safe_sqisign_ibz_t *gcd,
    safe_sqisign_ibz_t *u,
    safe_sqisign_ibz_t *v,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *b
);

int safe_sqisign_ibz_invmod_ct(
    safe_sqisign_ibz_t *inv,
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *mod
);

int safe_sqisign_ibz_invmod_2e_ct(
    safe_sqisign_ibz_t *inv,
    const safe_sqisign_ibz_t *a,
    int e
);

int safe_sqisign_ibz_invmat_2e_ct(
    safe_sqisign_ibz_t *r1,
    safe_sqisign_ibz_t *r2,
    safe_sqisign_ibz_t *s1,
    safe_sqisign_ibz_t *s2,
    int e
);

void safe_sqisign_ibz_crt_ct(
    safe_sqisign_ibz_t *x,
    const safe_sqisign_ibz_t *a1,
    const safe_sqisign_ibz_t *a2,
    const safe_sqisign_ibz_t *m1,
    const safe_sqisign_ibz_t *m2
);

int safe_sqisign_ibz_legendre_ct(
    const safe_sqisign_ibz_t *a,
    const safe_sqisign_ibz_t *p
);

/* =========================================================================
 * Block 4: Constant-Time Cornacchia Two-Square Solver and Theorem 2.1
 * Oversized-Prime Coprime Quaternion Rerandomizer
 * ========================================================================= */

int safe_sqisign_ibz_pow_mod_ct(
    safe_sqisign_ibz_t *pow_out,
    const safe_sqisign_ibz_t *x,
    const safe_sqisign_ibz_t *e,
    const safe_sqisign_ibz_t *p
);

int safe_sqisign_ibz_sqrt_m1_mod_ct(
    safe_sqisign_ibz_t *res,
    const safe_sqisign_ibz_t *n
);

/*
 * Solves x^2 + y^2 = p with 0 <= x <= y in constant time using SplitRank
 * Jacobi base selection, fixed-window CIOS Montgomery exponentiation, and
 * fixed-bound masked crossing-latch 2D reduction. Returns 1 on verified
 * decomposition and 0 when no two-square representation exists.
 */
int safe_sqisign_ibz_cornacchia_prime_ct(
    safe_sqisign_ibz_t *x,
    safe_sqisign_ibz_t *y,
    const safe_sqisign_ibz_t *p
);

void safe_sqisign_quat_alg_coord_mul_mod_ct(
    safe_sqisign_vec_4_t *res,
    const safe_sqisign_vec_4_t *a,
    const safe_sqisign_vec_4_t *b,
    const safe_sqisign_ibz_t *pinfty_p,
    const safe_sqisign_ibz_t *norm
);

void safe_sqisign_quat_alg_norm_int_ct(
    safe_sqisign_ibz_t *nrd_out,
    const safe_sqisign_quat_alg_elem_t *elem,
    const safe_sqisign_quat_alg_t *alg
);

/*
 * Theorem 2.1 Oversized-Prime Coprime Quaternion Rerandomizer:
 * Selects three O0 quaternion generators from a 16-entry table whose reduced
 * norms q_i are certified primes > N_max via register-masked linear scans and
 * multiplies them modulo norm in O(1) constant time with 0 GCD calls and 0
 * rejections. Automatically selects built-in p324_3, p500_27, or p664_17
 * tables when custom_table == NULL.
 */
int safe_sqisign_coprime_rerand_ct(
    safe_sqisign_quat_alg_elem_t *gen_rerand_out,
    const safe_sqisign_ibz_t *norm,
    const safe_sqisign_quat_alg_t *alg,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2,
    const safe_sqisign_o0_gen128_t custom_table[16]
);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_SQISIGN_H */
