## MAYO — Zero-Division Bounds-Exact Constant-Time Linear Solver Over GF(16)

Surgical C99 and guarded AVX2 / ARM64 NEON hardening module (`safe_mayo.h`, `safe_mayo.c`) for the MAYO multivariate oil-and-vinegar signature scheme across all four NIST Round-3 parameter sets (MAYO-1, MAYO-2, MAYO-3, MAYO-5).

---

### Problem

1. **Runtime Hardware Division Instructions in Back-Substitution (152 DIV/IDIV Sites)**:
   Upstream `sample_solution` and `EF_backsub` evaluate `row + (32 / (m - row))` on every row of the m x (k * o + 1) linear system during signature generation, emitting hardware `div` or `idiv` instructions across all five compiled x86-64 tiers (ref, opt, avx2, avx2_gfni, avx512_gfni) and software/hardware division instructions on 32-bit and RISC targets.
2. **Three Out-of-Bounds Buffer Accesses in `sample_solution` (AddressSanitizer Violations)**:
   - Matrix-vector multiplication A * r iterates over `A_cols = k * o + 1` columns instead of k * o, reading one byte past `r[0 .. k * o - 1]`.
   - Unconditional 32-byte AVX2 and 16-byte NEON row loads in `EF_mat_vec_mul` over-read up to 31 bytes (AVX2) or 15 bytes (NEON) past the end of A on the final row.
   - Back-substitution clamps `col_upper_bound` to k * o (the augmented right-hand-side column) rather than k * o - 1 and executes `x[col] ^= u`, performing an out-of-bounds read-modify-write at `x[k * o]` on every full-rank solve; in addition, the reference 8-row unrolled update accesses up to 4 rows past row m - 1 when m is not a multiple of 8 (MAYO-3 with m = 108 and MAYO-5 with m = 142).
3. **Disabled Value Barrier on GCC 12 and Older (`MAYO_BLOCKER == 0`) Plus Secret Shift Count**:
   Upstream disables its volatile mask blocker on GCC <= 12 on x86-64 (`#define MAYO_BLOCKER(b) 0`), omits barriers in `mul_fx8`, evaluates relational `row > pivot_row` as a C boolean prior to masking, and uses a secret-dependent variable shift (`shlx`) in AVX2 pivot-candidate masking. Under `-O3` with `MAYO_BLOCKER == 0`, compilers synthesize a secret-dependent early-exit branch and a secret-indexed stack store (`rsp + pivot_row * 48`) inside `EF`.
4. **Uncanonicalized Trailing Padding Nibble Under Odd Dynamic Lengths**:
   Nibble unpacking ignores the upper 4 bits of the final byte when decoding an odd element count rather than rejecting non-zero padding bits.

---

### Solution

1. **Certified SplitRank 24-Bit Ceil-Reciprocal Bound (`safe_mayo_backsub_bound`, 152 -> 0 DIV)**:
   Replaces `32 / (m - row)` with a compile-time certified 24-bit ceil-reciprocal lookup M24[d] = ceil(2^24 / d) over d = m - row in [1, 256] (floor((32 * M24[d]) / 2^24) == floor(32 / d) identically because 32 * (d - 1) <= 8160 < 2^24, with d > 256 masked to 0), and clamps the upper column bound strictly to k * o - 1. Disassembly across x86_64, i386, s390x, riscv64, and aarch64 at `-O0`, `-Os`, `-O2`, and `-O3` contains 0 division instructions.
2. **Bounds-Exact Matrix-Vector Product, Tail-Safe Vector Loads, and Clamped Back-Substitution (`safe_mayo_sample_solution_ct`)**:
   Restricts A * r strictly to 0 .. k * o - 1, stages sub-vector row tails through zero-initialized aligned buffers, bounds unrolled scalar back-substitution updates to i + 8 <= row with a bounded remainder loop over i < row, and restricts `x[col] ^= u` to col <= k * o - 1. Passes AddressSanitizer and Valgrind with tight exact `malloc(k * o)` allocations for r and x.
3. **Universal Zero-Cost Register Value Barriers and SIMD Lane Comparisons (`safe_mayo_ef_ct`)**:
   Routes every pivot equality, signed row-order comparison, and GF(16) multiplier bitmask through `SAFE_PQC_BARRIER_U32` and `SAFE_PQC_BARRIER_U64` across all GCC, Clang, and MSVC versions, masks loaded matrix nibbles (`& 0x0F`) consistently across portable, AVX2, and NEON paths, replaces the AVX2 variable shift with a data-oblivious 64-lane VPCMPEQB + VPMAXUB comparison (`safe_mayo_ge_bits_avx2`) emitting zero `0x62` EVEX bytes, and scrubs all echelon and transpose workspaces via DSE-resistant `safe_pqc_zeroize` and `safe_pqc_wipe_stack`.
4. **Constant-Time Odd-Nibble Canonicality Enforcement (`safe_mayo_decode_nibble_canonical`)**:
   Verifies `(src[elen >> 1] & 0xF0) == 0` via `safe_pqc_check_trailing_bits` whenever `elen & 1` is non-zero, scrubbing `dst` and returning `SAFE_MAYO_ERR` on non-canonical encodings.

---

### KAT Parity & Microbenchmarks

Verified bit-for-bit against all four official `test_sample_solution` regression vectors, all four NIST Round-3 PQCsignKAT count = 0 linear systems (MAYO-1, MAYO-2, MAYO-3, MAYO-5), natural singular-matrix rejection and retry transcripts, synthetic rank-deficient (rank = 0, rank = m - 1) and zero-diagonal/last-row-pivot boundary matrices, exhaustive d in [1, 260] `safe_mayo_backsub_bound` parity, tight `malloc(k * o)` AddressSanitizer checks, and QEMU execution across i386, s390x (Big-Endian), riscv64, and aarch64.

#### 1. x86-64 — Intel Core i7-11700K (3.60 GHz, Linux, GCC 16.2 `-O3 -mavx2 -mno-avx512f`)

| Variant | System (m x ko) | Upstream EF + backsub (AVX2) | `safe_mayo_sample_solution_ct` (AVX2) | Ratio | Runtime DIVs |
| :--- | :---: | ---: | ---: | :---: | :---: |
| **MAYO-1** | 80 x 80 | 11.81 us | **12.60 us** | 0.94x | 80 -> **0** |
| **MAYO-2** | 64 x 65 | 8.12 us | **9.23 us** | 0.88x | 64 -> **0** |
| **MAYO-3** | 108 x 110 | 22.34 us | **22.80 us** | 0.98x | 108 -> **0** |
| **MAYO-5** | 142 x 144 | 39.78 us | **39.19 us** | **1.01x** | 142 -> **0** |

| Variant | System (m x ko) | Upstream EF + backsub (Portable C99) | `safe_mayo_sample_solution_ct` (Portable C99) | Ratio | Runtime DIVs |
| :--- | :---: | ---: | ---: | :---: | :---: |
| **MAYO-1** | 80 x 80 | 84.89 us | **80.47 us** | 1.05x | 80 -> **0** |
| **MAYO-2** | 64 x 65 | 59.45 us | **58.11 us** | 1.02x | 64 -> **0** |
| **MAYO-3** | 108 x 110 | 153.44 us | **155.64 us** | 0.99x | 108 -> **0** |
| **MAYO-5** | 142 x 144 | 269.54 us | **273.84 us** | 0.98x | 142 -> **0** |

#### 2. ARM64 — AWS Graviton4 (`c8g.4xlarge`, Neoverse-V2, aarch64 Linux, GCC 15.2 `-O3 -mcpu=native`)

| Variant | System (m x ko) | Upstream EF + backsub | `safe_mayo_sample_solution_ct` (NEON) | Speedup | Runtime DIVs |
| :--- | :---: | ---: | ---: | :---: | :---: |
| **MAYO-1** | 80 x 80 | 37.15 us | **20.24 us** | **1.84x** | 80 -> **0** |
| **MAYO-2** | 64 x 65 | 25.62 us | **14.68 us** | **1.75x** | 64 -> **0** |
| **MAYO-3** | 108 x 110 | 68.13 us | **39.13 us** | **1.74x** | 108 -> **0** |
| **MAYO-5** | 142 x 144 | 118.22 us | **69.08 us** | **1.71x** | 142 -> **0** |

#### Standalone Build & Verification

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_mayo.c test_mayo.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/test_mayo && /tmp/test_mayo

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_mayo.c bench_mayo.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/bench_mayo && /tmp/bench_mayo
```
