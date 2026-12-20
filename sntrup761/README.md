## sntrup761 — Division-Free VLA-Free 10-Level SplitRank Wire Codecs and Secret Workspace Zeroization

Portable ISO C99 zero-division wire codecs and DSE-resistant secret polynomial scrubbing for the OpenSSH production post-quantum KEM sntrup761 (p = 761, q = 4591).

### Problem

1. **Hardware Division Instructions in Recursive Decode**: In the OpenSSH portable sntrup761 implementation, `uint32_divmod_uint14` evaluates `v = 0x80000000 / m` at runtime across the 10-level recursive modulus array `M2[(len + 1) / 2]` inside `Decode` (invoked by `Rq_decode` on q = 4591 and by `Rounded_decode` on (q + 2) / 3 = 1531 during encapsulation and decapsulation). Because the compiler cannot constant-fold `0x80000000 / m` across recursive VLA frames, the compiled object emits 5 static hardware `div` instructions and executes ~1,521 dynamic hardware divisions per `Decode` (~760 pair decompositions), violating zero-division ELF gates and incurring variable-latency integer division penalties.
2. **Recursive VLA Stack Frames and Unscrubbed Secret Polynomials**: Recursive `Encode` and `Decode` allocate variable-length arrays (`R2`, `M2`, `bottomr`, `bottomt`) at every tree depth without scrubbing decoded buffers, while KEM decapsulation and key generation leave unpacked secret polynomials (f, ginv) and recovered plaintext (r) unscrubbed on the stack.

### Solution

1. **Static 10-Level SplitRank Certified Floor-Reciprocal Schedule**: Across every level of the p = 761 recursion tree for both q = 4591 (`Rq_decode`, 1,158 bytes) and (q + 2) / 3 = 1531 (`Rounded_decode`, 1,007 bytes), all prefix entries M[0 .. len - 2] share one uniform modulus and only M[len - 1] differs, yielding exactly 31 distinct 14-bit moduli across both trees. `safe_sntrup761_rq_decode` and `safe_sntrup761_rounded_decode` replace recursive VLAs and runtime `0x80000000 / m` divisions with a flat iterative 11-entry compile-time SplitRank reciprocal schedule (`SAFE_PQC_RECIP32_MUL` and `SAFE_PQC_RECIP32_SHIFT`), computing exact quotients and remainders in a single 32x32->64 multiply and branchless correction with **0 hardware division instructions** and **0 VLAs**.
2. **General Zero-Division `safe_sntrup761_divmod_u14` and Secret Workspace Scrubbing**: `safe_sntrup761_divmod_u14` provides a branchless division-free replacement for `uint32_divmod_uint14` across all 32-bit unsigned dividends and all 16-bit moduli via `safe_pqc_recip32_init` and `safe_pqc_recip32_apply`, while intermediate ping-pong codec buffers and secret KEM polynomials (f, ginv, r) are scrubbed via `safe_pqc_zeroize` and `safe_sntrup761_wipe_secret_workspace`.

### KAT Parity & Microbenchmarks

Verification covers over 3,000,000 `safe_sntrup761_divmod_u14` checks across all 31 tree moduli (exhaustive [0, 65535], critical boundaries 0, 1, m - 1, m, m + 1, 2^14 - 1, 2^16 - 1, 2^28 - 1, `0x7FFFFFFF`, `UINT32_MAX`, and 1,000,000 random dividends), plus bit-for-bit wire parity against OpenSSH `Rq_encode`/`Rq_decode` and `Rounded_encode`/`Rounded_decode` across canonical polynomials (0, +-2295, random) and malformed non-canonical wire inputs (including all-`0xFF` ciphertext and public-key byte vectors). Disassembly inspection across x86_64, i386, s390x (Big-Endian), riscv64, and aarch64 at `-O0`, `-Os`, `-O2`, and `-O3` confirms **0 hardware division instructions**.

Single-core latency in nanoseconds per call on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`):

| Building Block | x86-64 Upstream (ns) | x86-64 Safe-PQC (ns) | x86-64 Speedup | ARM64 Graviton4 Upstream (ns) | ARM64 Graviton4 Safe-PQC (ns) | ARM64 Speedup | Dynamic DIVs |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **Rq_decode (1,158 B -> 761 Fq)** | 3,714.0 | **3,026.0** | **1.23x** | 6,831.3 | **2,888.6** | **2.36x** | **~1,521 -> 0** |
| **Rounded_decode (1,007 B -> 761 Fq)** | 3,626.3 | **2,964.7** | **1.22x** | 6,807.4 | **2,853.8** | **2.39x** | **~1,521 -> 0** |

Build and verification commands:

```sh
cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   test_sntrup761.c safe_sntrup761.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/test_sntrup761 && /tmp/test_sntrup761

cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   bench_sntrup761.c safe_sntrup761.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/bench_sntrup761 && /tmp/bench_sntrup761
```
