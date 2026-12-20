/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Portable ISO C99 constant-time mask primitives, opaque compiler value
 * barriers, 64x64->128 integer multiplication, zero-DIV integer division,
 * single-correction certified floor-reciprocal reduction, oversized-prime
 * coprime unit generation, trailing-bit canonicality verification, and
 * dead-store-elimination-resistant memory and stack zeroization.
 */

#ifndef SAFE_PQC_H
#define SAFE_PQC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Compiler, Architecture, and Attribute Macros
 * ========================================================================= */

#ifndef __has_attribute
#define __has_attribute(x) 0
#endif

#ifndef __has_feature
#define __has_feature(x) 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define SAFE_PQC_ARCH_X86_64 1
#elif defined(__i386__) || defined(_M_IX86)
#define SAFE_PQC_ARCH_I386 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SAFE_PQC_ARCH_AARCH64 1
#elif defined(__arm__) || defined(_M_ARM)
#define SAFE_PQC_ARCH_ARM32 1
#elif defined(__riscv) && (__riscv_xlen == 64)
#define SAFE_PQC_ARCH_RISCV64 1
#elif defined(__riscv) && (__riscv_xlen == 32)
#define SAFE_PQC_ARCH_RISCV32 1
#elif defined(__s390x__)
#define SAFE_PQC_ARCH_S390X 1
#endif

#if defined(SAFE_PQC_FORCE_PURE_C99)
#define SAFE_PQC_INLINE static inline
#define SAFE_PQC_ALIGN64
#define SAFE_PQC_NOINLINE
#define SAFE_PQC_NO_STACK_PROTECTOR
#elif defined(_MSC_VER)
#include <intrin.h>
#define SAFE_PQC_INLINE static __inline
#define SAFE_PQC_ALIGN64 __declspec(align(64))
#define SAFE_PQC_NOINLINE __declspec(noinline)
#define SAFE_PQC_NO_STACK_PROTECTOR __declspec(safebuffers)
#elif defined(__clang__) || defined(__GNUC__)
#define SAFE_PQC_INLINE static inline
#define SAFE_PQC_ALIGN64 __attribute__((aligned(64)))
#if __has_attribute(noipa)
#define SAFE_PQC_NOINLINE __attribute__((noinline, noipa))
#elif __has_attribute(noclone)
#define SAFE_PQC_NOINLINE __attribute__((noinline, noclone))
#else
#define SAFE_PQC_NOINLINE __attribute__((noinline))
#endif
#if __has_attribute(no_stack_protector)
#define SAFE_PQC_NO_STACK_PROTECTOR __attribute__((no_stack_protector))
#else
#define SAFE_PQC_NO_STACK_PROTECTOR
#endif
#else
#define SAFE_PQC_INLINE static inline
#define SAFE_PQC_ALIGN64
#define SAFE_PQC_NOINLINE
#define SAFE_PQC_NO_STACK_PROTECTOR
#endif

/* =========================================================================
 * Opaque Register Value and Memory Barriers
 * ========================================================================= */

SAFE_PQC_INLINE void safe_pqc_compiler_barrier(void) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("" : : : "memory");
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    volatile uint32_t v = 0U;
    (void)v;
#endif
}

SAFE_PQC_INLINE void safe_pqc_opaque_ptr(const void *p) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("" : : "r"(p) : "memory");
#else
    volatile const void *vp = p;
    (void)vp;
    safe_pqc_compiler_barrier();
#endif
}

SAFE_PQC_INLINE uint32_t safe_pqc_barrier_u32(uint32_t x) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("" : "+r"(x));
    return x;
#else
    volatile uint32_t v = x;
    return v;
#endif
}

SAFE_PQC_INLINE uint64_t safe_pqc_barrier_u64(uint64_t x) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(SAFE_PQC_ARCH_X86_64) || defined(SAFE_PQC_ARCH_AARCH64) || \
     defined(SAFE_PQC_ARCH_RISCV64) || defined(SAFE_PQC_ARCH_S390X) || \
     (defined(UINTPTR_MAX) && (UINTPTR_MAX > 0xFFFFFFFFUL)))
    __asm__ __volatile__("" : "+r"(x));
    return x;
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__))
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    __asm__ __volatile__("" : "+r"(lo), "+r"(hi));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    volatile uint64_t v = x;
    return v;
#endif
}

#define SAFE_PQC_COMPILER_BARRIER() safe_pqc_compiler_barrier()
#define SAFE_PQC_OPAQUE_PTR(p)      safe_pqc_opaque_ptr(p)
#define SAFE_PQC_BARRIER_U32(x)     safe_pqc_barrier_u32(x)
#define SAFE_PQC_BARRIER_U64(x)     safe_pqc_barrier_u64(x)

/* =========================================================================
 * Constant-Time Mask Primitives
 *
 * Mask convention: all-ones (0xFFFFFFFFU or 0xFFFFFFFFFFFFFFFFULL) when the
 * predicate holds, and 0 when false. Every mask passes through an opaque
 * register barrier to prevent compiler branch-reintroduction under -O2/-O3/-Os.
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t safe_pqc_ct_is_zero_u32(uint32_t x) {
    uint32_t nz = (x | (UINT32_C(0) - x)) >> 31;
    return SAFE_PQC_BARRIER_U32(UINT32_C(0) - (nz ^ UINT32_C(1)));
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_is_zero_u64(uint64_t x) {
    uint64_t nz = (x | (UINT64_C(0) - x)) >> 63;
    return SAFE_PQC_BARRIER_U64(UINT64_C(0) - (nz ^ UINT64_C(1)));
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_eq_u32(uint32_t a, uint32_t b) {
    return safe_pqc_ct_is_zero_u32(a ^ b);
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_eq_u64(uint64_t a, uint64_t b) {
    return safe_pqc_ct_is_zero_u64(a ^ b);
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_lt_u32(uint32_t a, uint32_t b) {
    uint32_t diff = a - b;
    uint32_t lt = ((~a & b) | ((~a | b) & diff)) >> 31;
    return SAFE_PQC_BARRIER_U32(UINT32_C(0) - lt);
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_lt_u64(uint64_t a, uint64_t b) {
    uint64_t diff = a - b;
    uint64_t lt = ((~a & b) | ((~a | b) & diff)) >> 63;
    return SAFE_PQC_BARRIER_U64(UINT64_C(0) - lt);
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_le_u32(uint32_t a, uint32_t b) {
    return ~safe_pqc_ct_lt_u32(b, a);
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_le_u64(uint64_t a, uint64_t b) {
    return ~safe_pqc_ct_lt_u64(b, a);
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_lt_i32(int32_t a, int32_t b) {
    uint32_t ua = (uint32_t)a ^ UINT32_C(0x80000000);
    uint32_t ub = (uint32_t)b ^ UINT32_C(0x80000000);
    return safe_pqc_ct_lt_u32(ua, ub);
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_le_i32(int32_t a, int32_t b) {
    return ~safe_pqc_ct_lt_i32(b, a);
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_lt_i64(int64_t a, int64_t b) {
    uint64_t ua = (uint64_t)a ^ UINT64_C(0x8000000000000000);
    uint64_t ub = (uint64_t)b ^ UINT64_C(0x8000000000000000);
    return safe_pqc_ct_lt_u64(ua, ub);
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_le_i64(int64_t a, int64_t b) {
    return ~safe_pqc_ct_lt_i64(b, a);
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_select_u32(uint32_t mask, uint32_t a, uint32_t b) {
    uint32_t m = SAFE_PQC_BARRIER_U32(mask);
    return b ^ (m & (a ^ b));
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_select_u64(uint64_t mask, uint64_t a, uint64_t b) {
    uint64_t m = SAFE_PQC_BARRIER_U64(mask);
    return b ^ (m & (a ^ b));
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_mask64_from_u32(uint32_t mask32) {
    uint64_t bit = (uint64_t)(mask32 & UINT32_C(1));
    return SAFE_PQC_BARRIER_U64(UINT64_C(0) - bit);
}

/* Swaps len bytes between a and b when swap != 0; leaves both unchanged when swap == 0. */
SAFE_PQC_INLINE void safe_pqc_ct_cswap_bytes(uint8_t *a, uint8_t *b, size_t len, uint64_t swap) {
    uint8_t m = (uint8_t)(~safe_pqc_ct_is_zero_u64(swap));
    size_t i;
    for (i = 0U; i < len; i++) {
        uint8_t diff = (uint8_t)((a[i] ^ b[i]) & m);
        a[i] = (uint8_t)(a[i] ^ diff);
        b[i] = (uint8_t)(b[i] ^ diff);
    }
}

/* Copies len bytes from src into dst when move != 0; leaves dst unchanged when move == 0. */
SAFE_PQC_INLINE void safe_pqc_ct_cmov_bytes(uint8_t *dst, const uint8_t *src, size_t len, uint64_t move) {
    uint8_t m = (uint8_t)(~safe_pqc_ct_is_zero_u64(move));
    size_t i;
    for (i = 0U; i < len; i++) {
        dst[i] = (uint8_t)(dst[i] ^ ((dst[i] ^ src[i]) & m));
    }
}

/* Returns 0xFFFFFFFFU when a[0..len-1] == b[0..len-1], 0U otherwise. */
SAFE_PQC_INLINE uint32_t safe_pqc_ct_memeq_mask(const void *a, const void *b, size_t len) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    uint32_t acc = 0U;
    size_t i;
    for (i = 0U; i < len; i++) {
        acc |= (uint32_t)(pa[i] ^ pb[i]);
    }
    return safe_pqc_ct_is_zero_u32(acc);
}

/* Returns 1 when a[0..len-1] == b[0..len-1], 0 otherwise. */
SAFE_PQC_INLINE int safe_pqc_ct_memeq(const void *a, const void *b, size_t len) {
    return (int)(safe_pqc_ct_memeq_mask(a, b, len) & UINT32_C(1));
}

/* =========================================================================
 * Constant-Time Variable Shifts and Leading-Zero Count
 *
 * Shifts by amounts >= word width evaluate deterministically to 0 without C99
 * undefined behavior and without 32-bit shift-helper conditional branches.
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t safe_pqc_ct_shl32(uint32_t x, uint32_t s) {
    uint32_t valid = safe_pqc_ct_lt_u32(s, 32U);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 0) & 1U), x << 1,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 1) & 1U), x << 2,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 2) & 1U), x << 4,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 3) & 1U), x << 8,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 4) & 1U), x << 16, x);
    return x & valid;
}

SAFE_PQC_INLINE uint32_t safe_pqc_ct_shr32(uint32_t x, uint32_t s) {
    uint32_t valid = safe_pqc_ct_lt_u32(s, 32U);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 0) & 1U), x >> 1,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 1) & 1U), x >> 2,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 2) & 1U), x >> 4,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 3) & 1U), x >> 8,  x);
    x = safe_pqc_ct_select_u32(UINT32_C(0) - ((s >> 4) & 1U), x >> 16, x);
    return x & valid;
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_shl64(uint64_t x, uint32_t s) {
    uint64_t valid = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_lt_u32(s, 64U));
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 0) & 1U), x << 1,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 1) & 1U), x << 2,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 2) & 1U), x << 4,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 3) & 1U), x << 8,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 4) & 1U), x << 16, x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 5) & 1U), x << 32, x);
    return x & valid;
}

SAFE_PQC_INLINE uint64_t safe_pqc_ct_shr64(uint64_t x, uint32_t s) {
    uint64_t valid = safe_pqc_ct_mask64_from_u32(safe_pqc_ct_lt_u32(s, 64U));
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 0) & 1U), x >> 1,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 1) & 1U), x >> 2,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 2) & 1U), x >> 4,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 3) & 1U), x >> 8,  x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 4) & 1U), x >> 16, x);
    x = safe_pqc_ct_select_u64(UINT64_C(0) - (uint64_t)((s >> 5) & 1U), x >> 32, x);
    return x & valid;
}

SAFE_PQC_INLINE unsigned safe_pqc_ct_clz32(uint32_t x) {
    uint32_t is_z = safe_pqc_ct_is_zero_u32(x);
    unsigned n = 0U;
    uint32_t m16 = safe_pqc_ct_is_zero_u32(x >> 16);
    n += (unsigned)(m16 & 16U);
    x = safe_pqc_ct_select_u32(m16, x << 16, x);

    {
        uint32_t m8 = safe_pqc_ct_is_zero_u32(x >> 24);
        n += (unsigned)(m8 & 8U);
        x = safe_pqc_ct_select_u32(m8, x << 8, x);
    }
    {
        uint32_t m4 = safe_pqc_ct_is_zero_u32(x >> 28);
        n += (unsigned)(m4 & 4U);
        x = safe_pqc_ct_select_u32(m4, x << 4, x);
    }
    {
        uint32_t m2 = safe_pqc_ct_is_zero_u32(x >> 30);
        n += (unsigned)(m2 & 2U);
        x = safe_pqc_ct_select_u32(m2, x << 2, x);
    }
    {
        uint32_t m1 = safe_pqc_ct_is_zero_u32(x >> 31);
        n += (unsigned)(m1 & 1U);
    }
    n += (unsigned)(is_z & 1U);
    return n;
}

SAFE_PQC_INLINE unsigned safe_pqc_ct_clz64(uint64_t x) {
    uint64_t is_z = safe_pqc_ct_is_zero_u64(x);
    unsigned n = 0U;
    uint64_t m32 = safe_pqc_ct_is_zero_u64(x >> 32);
    n += (unsigned)(m32 & 32ULL);
    x = safe_pqc_ct_select_u64(m32, x << 32, x);

    {
        uint64_t m16 = safe_pqc_ct_is_zero_u64(x >> 48);
        n += (unsigned)(m16 & 16ULL);
        x = safe_pqc_ct_select_u64(m16, x << 16, x);
    }
    {
        uint64_t m8 = safe_pqc_ct_is_zero_u64(x >> 56);
        n += (unsigned)(m8 & 8ULL);
        x = safe_pqc_ct_select_u64(m8, x << 8, x);
    }
    {
        uint64_t m4 = safe_pqc_ct_is_zero_u64(x >> 60);
        n += (unsigned)(m4 & 4ULL);
        x = safe_pqc_ct_select_u64(m4, x << 4, x);
    }
    {
        uint64_t m2 = safe_pqc_ct_is_zero_u64(x >> 62);
        n += (unsigned)(m2 & 2ULL);
        x = safe_pqc_ct_select_u64(m2, x << 2, x);
    }
    {
        uint64_t m1 = safe_pqc_ct_is_zero_u64(x >> 63);
        n += (unsigned)(m1 & 1ULL);
    }
    n += (unsigned)(is_z & 1ULL);
    return n;
}

/* =========================================================================
 * 64-bit Carry/Borrow and 64x64 -> 128 Portable Multiplication Helpers
 * ========================================================================= */

SAFE_PQC_INLINE uint64_t safe_pqc_add64_carry(
    uint64_t a,
    uint64_t b,
    uint64_t carry_in,
    uint64_t *carry_out
) {
    uint64_t cin = carry_in & UINT64_C(1);
    uint64_t s1 = a + b;
    uint64_t c1 = ((a & b) | ((a | b) & ~s1)) >> 63;
    uint64_t s2 = s1 + cin;
    uint64_t c2 = (s1 & ~s2) >> 63;
    *carry_out = c1 | c2;
    return s2;
}

SAFE_PQC_INLINE uint64_t safe_pqc_sub64_borrow(
    uint64_t a,
    uint64_t b,
    uint64_t borrow_in,
    uint64_t *borrow_out
) {
    uint64_t bin = borrow_in & UINT64_C(1);
    uint64_t d1 = a - b;
    uint64_t b1 = ((~a & b) | ((~a | b) & d1)) >> 63;
    uint64_t d2 = d1 - bin;
    uint64_t b2 = (~d1 & d2) >> 63;
    *borrow_out = b1 | b2;
    return d2;
}

SAFE_PQC_INLINE void safe_pqc_mul64_u128(
    uint64_t a,
    uint64_t b,
    uint64_t *hi_out,
    uint64_t *lo_out
) {
#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 safe_pqc_u128_ext_t;
    safe_pqc_u128_ext_t p = (safe_pqc_u128_ext_t)a * (safe_pqc_u128_ext_t)b;
    *hi_out = (uint64_t)(p >> 64);
    *lo_out = (uint64_t)p;
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_MSC_VER) && defined(_M_X64)
    *lo_out = _umul128(a, b, hi_out);
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_MSC_VER) && defined(_M_ARM64)
    *lo_out = a * b;
    *hi_out = __umulh(a, b);
#else
    uint64_t a_lo = (uint32_t)a;
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b;
    uint64_t b_hi = b >> 32;

    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;

    uint64_t mid1 = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    uint64_t mid2 = (mid1 >> 32) + (p1 >> 32) + (p2 >> 32);

    *lo_out = (p0 & UINT64_C(0xFFFFFFFF)) | (mid1 << 32);
    *hi_out = p3 + mid2;
#endif
}

SAFE_PQC_INLINE uint64_t safe_pqc_mulhi64(uint64_t a, uint64_t b) {
    uint64_t hi;
    uint64_t lo;
    safe_pqc_mul64_u128(a, b, &hi, &lo);
    (void)lo;
    return hi;
}

SAFE_PQC_INLINE void safe_pqc_mul64_i128(
    int64_t a,
    int64_t b,
    int64_t *hi_out,
    uint64_t *lo_out
) {
    uint64_t ua = (uint64_t)a;
    uint64_t ub = (uint64_t)b;
    uint64_t uhi;
    uint64_t ulo;
    uint64_t neg_a = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (ua >> 63));
    uint64_t neg_b = SAFE_PQC_BARRIER_U64(UINT64_C(0) - (ub >> 63));
    safe_pqc_mul64_u128(ua, ub, &uhi, &ulo);
    uhi -= (ub & neg_a) + (ua & neg_b);
    *hi_out = (int64_t)uhi;
    *lo_out = ulo;
}

/* =========================================================================
 * Arbitrary-Divisor Zero-DIV Constant-Time Division (common/safe_ctdiv.c)
 * ========================================================================= */

void safe_pqc_ct_divmod64(uint64_t n, uint64_t d, uint64_t *q_out, uint64_t *r_out);
uint64_t safe_pqc_ct_div64(uint64_t n, uint64_t d);
uint64_t safe_pqc_ct_mod64(uint64_t n, uint64_t d);
void safe_pqc_ct_divmod128by64(
    uint64_t hi,
    uint64_t lo,
    uint64_t d,
    uint64_t *q_out,
    uint64_t *r_out
);

/* Advances linear_idx in [0, total) by +1 modulo total (total > 0) branchlessly. */
SAFE_PQC_INLINE uint64_t safe_pqc_step_linear(uint64_t linear_idx, uint64_t total) {
    uint64_t next = linear_idx + UINT64_C(1);
    uint64_t wrap_mask = safe_pqc_ct_le_u64(total, next);
    return next - (total & wrap_mask);
}

SAFE_PQC_INLINE uint32_t safe_pqc_step_linear32(uint32_t linear_idx, uint32_t total) {
    uint32_t next = linear_idx + UINT32_C(1);
    uint32_t wrap_mask = safe_pqc_ct_le_u32(total, next);
    return next - (total & wrap_mask);
}

/* =========================================================================
 * Certified Single-Correction Floor-Reciprocal Division Helpers
 *
 * For a divisor d >= 2 with 2^s < d <= 2^(s+1), recip = floor(2^(W+s) / d)
 * fits in W bits (W in {32, 64}) and q_hat = mulhi(n, recip) >> s satisfies
 * floor(n/d) - 1 <= q_hat <= floor(n/d) for every W-bit dividend n, so one
 * constant-time subtraction correction yields the exact quotient and remainder.
 * ========================================================================= */

#define SAFE_PQC_RECIP32_SHIFT(d) ( \
    ((uint32_t)(d) > UINT32_C(0x80000000)) ? 31U : \
    ((uint32_t)(d) > UINT32_C(0x40000000)) ? 30U : \
    ((uint32_t)(d) > UINT32_C(0x20000000)) ? 29U : \
    ((uint32_t)(d) > UINT32_C(0x10000000)) ? 28U : \
    ((uint32_t)(d) > UINT32_C(0x08000000)) ? 27U : \
    ((uint32_t)(d) > UINT32_C(0x04000000)) ? 26U : \
    ((uint32_t)(d) > UINT32_C(0x02000000)) ? 25U : \
    ((uint32_t)(d) > UINT32_C(0x01000000)) ? 24U : \
    ((uint32_t)(d) > UINT32_C(0x00800000)) ? 23U : \
    ((uint32_t)(d) > UINT32_C(0x00400000)) ? 22U : \
    ((uint32_t)(d) > UINT32_C(0x00200000)) ? 21U : \
    ((uint32_t)(d) > UINT32_C(0x00100000)) ? 20U : \
    ((uint32_t)(d) > UINT32_C(0x00080000)) ? 19U : \
    ((uint32_t)(d) > UINT32_C(0x00040000)) ? 18U : \
    ((uint32_t)(d) > UINT32_C(0x00020000)) ? 17U : \
    ((uint32_t)(d) > UINT32_C(0x00010000)) ? 16U : \
    ((uint32_t)(d) > UINT32_C(0x00008000)) ? 15U : \
    ((uint32_t)(d) > UINT32_C(0x00004000)) ? 14U : \
    ((uint32_t)(d) > UINT32_C(0x00002000)) ? 13U : \
    ((uint32_t)(d) > UINT32_C(0x00001000)) ? 12U : \
    ((uint32_t)(d) > UINT32_C(0x00000800)) ? 11U : \
    ((uint32_t)(d) > UINT32_C(0x00000400)) ? 10U : \
    ((uint32_t)(d) > UINT32_C(0x00000200)) ?  9U : \
    ((uint32_t)(d) > UINT32_C(0x00000100)) ?  8U : \
    ((uint32_t)(d) > UINT32_C(0x00000080)) ?  7U : \
    ((uint32_t)(d) > UINT32_C(0x00000040)) ?  6U : \
    ((uint32_t)(d) > UINT32_C(0x00000020)) ?  5U : \
    ((uint32_t)(d) > UINT32_C(0x00000010)) ?  4U : \
    ((uint32_t)(d) > UINT32_C(0x00000008)) ?  3U : \
    ((uint32_t)(d) > UINT32_C(0x00000004)) ?  2U : \
    ((uint32_t)(d) > UINT32_C(0x00000002)) ?  1U : 0U )

/* Compile-time reciprocal multiplier for constant divisor d in [2, UINT32_MAX]. */
#define SAFE_PQC_RECIP32_MUL(d) \
    ((uint32_t)((UINT64_C(1) << (32U + SAFE_PQC_RECIP32_SHIFT(d))) / (uint64_t)(uint32_t)(d)))

SAFE_PQC_INLINE void safe_pqc_recip32_divmod(
    uint32_t n,
    uint32_t d,
    uint32_t recip,
    unsigned shift,
    uint32_t *q_out,
    uint32_t *r_out
) {
    uint32_t hi = (uint32_t)(((uint64_t)n * (uint64_t)recip) >> 32);
    uint32_t q = safe_pqc_ct_shr32(hi, (uint32_t)shift);
    uint32_t r = n - q * d;
    uint32_t corr_mask = safe_pqc_ct_le_u32(d, r);
    q += corr_mask & UINT32_C(1);
    r -= d & corr_mask;
    *q_out = q;
    *r_out = r;
}

SAFE_PQC_INLINE void safe_pqc_recip64_divmod(
    uint64_t n,
    uint64_t d,
    uint64_t recip,
    unsigned shift,
    uint64_t *q_out,
    uint64_t *r_out
) {
    uint64_t hi = safe_pqc_mulhi64(n, recip);
    uint64_t q = safe_pqc_ct_shr64(hi, (uint32_t)shift);
    uint64_t r = n - q * d;
    uint64_t corr_mask = safe_pqc_ct_le_u64(d, r);
    q += corr_mask & UINT64_C(1);
    r -= d & corr_mask;
    *q_out = q;
    *r_out = r;
}

typedef struct {
    uint32_t d;
    uint32_t recip;
    unsigned shift;
    uint32_t is_one_mask;
} safe_pqc_recip32_t;

typedef struct {
    uint64_t d;
    uint64_t recip;
    unsigned shift;
    uint64_t is_one_mask;
} safe_pqc_recip64_t;

void safe_pqc_recip32_init(safe_pqc_recip32_t *rc, uint32_t d);
void safe_pqc_recip32_apply(
    uint32_t n,
    const safe_pqc_recip32_t *rc,
    uint32_t *q_out,
    uint32_t *r_out
);

void safe_pqc_recip64_init(safe_pqc_recip64_t *rc, uint64_t d);
void safe_pqc_recip64_apply(
    uint64_t n,
    const safe_pqc_recip64_t *rc,
    uint64_t *q_out,
    uint64_t *r_out
);

/* =========================================================================
 * Theorem 2.1 Oversized-Prime Coprime Unit Generator (common/safe_ctdiv.c)
 *
 * Generates a certified coprime unit u in (Z / n_secret Z)* for any secret
 * modulus 2 <= n_secret < q_min by register-masked lookup over a 16-entry
 * table of primes q_i > n_max followed by constant-time modular reduction and
 * 128-bit modular multiplication, executing 0 GCD calls and 0 rejections.
 * ========================================================================= */

#define SAFE_PQC_OVERSIZED_PRIME64_MIN UINT64_C(0xfffffffffffffcb5)

extern const uint64_t safe_pqc_oversized_primes64[16];

uint64_t safe_pqc_coprime_unit64_custom(
    uint64_t n_secret,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2,
    const uint64_t q_table[16]
);

uint64_t safe_pqc_coprime_unit64(
    uint64_t n_secret,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t idx2
);

/* =========================================================================
 * Trailing-Bit Canonicality Helper
 *
 * Verifies that all unused upper padding bits [valid_bits .. 7] in last_byte
 * are zero. Returns 0xFFFFFFFFU when canonical and 0x00000000U otherwise.
 * For valid_bits >= 8, all 8 bits are payload bits and 0xFFFFFFFFU is returned.
 * For valid_bits == 0, all 8 bits must be zero.
 * ========================================================================= */

SAFE_PQC_INLINE uint32_t safe_pqc_check_trailing_bits(uint8_t last_byte, unsigned valid_bits) {
    uint32_t excess = safe_pqc_ct_shr32((uint32_t)last_byte, (uint32_t)valid_bits);
    return safe_pqc_ct_is_zero_u32(excess);
}

/* =========================================================================
 * DSE-Resistant Memory and Stack Zeroization (common/safe_zeroize.c)
 * ========================================================================= */

void safe_pqc_zeroize(void *ptr, size_t len);
void safe_pqc_wipe_stack(size_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* SAFE_PQC_H */
