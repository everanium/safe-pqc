/*
 * SPDX-License-Identifier: CC0-1.0
 *
 * Dead-store-elimination-resistant memory buffer and stack-frame zeroization.
 */

#include "../include/safe_pqc.h"
#include <string.h>

#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

SAFE_PQC_NOINLINE void safe_pqc_zeroize(void *ptr, size_t len) {
    if (ptr == NULL || len == 0U) {
        return;
    }
#if !defined(SAFE_PQC_FORCE_PURE_C99) && defined(_WIN32)
    SecureZeroMemory(ptr, len);
    SAFE_PQC_COMPILER_BARRIER();
#elif !defined(SAFE_PQC_FORCE_PURE_C99) && (defined(__GNUC__) || defined(__clang__))
    memset(ptr, 0, len);
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#else
    {
        volatile uint8_t *vp = (volatile uint8_t *)ptr;
        size_t i;
        for (i = 0U; i < len; i++) {
            vp[i] = 0U;
        }
    }
    SAFE_PQC_COMPILER_BARRIER();
#endif
}

SAFE_PQC_NOINLINE SAFE_PQC_NO_STACK_PROTECTOR
static void safe_pqc_wipe_stack_step(size_t remaining) {
    uint8_t frame[512];
    safe_pqc_zeroize(frame, sizeof(frame));
    if (remaining > sizeof(frame)) {
        safe_pqc_wipe_stack_step(remaining - sizeof(frame));
    }
    SAFE_PQC_OPAQUE_PTR(frame);
}

SAFE_PQC_NOINLINE SAFE_PQC_NO_STACK_PROTECTOR
void safe_pqc_wipe_stack(size_t bytes) {
    size_t capped = bytes;
    if (capped == 0U) {
        return;
    }
    /* Cap stack wipe depth at 64 KiB to prevent unbounded recursion. */
    if (capped > (size_t)65536U) {
        capped = (size_t)65536U;
    }
    safe_pqc_wipe_stack_step(capped);
}
