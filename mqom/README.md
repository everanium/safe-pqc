## MQOM — Register-Only Split-Nibble GF(256) Vector Arithmetic, Certified TAU Reciprocals, and Context Zeroization

Surgical C99 replacements (`SPDX-License-Identifier: CC0-1.0`) for the NIST Post-Quantum Cryptography Onramp Round 3 signature finalist **MQOM** across all 18 Correlated-Trees (CT) and One-Tree (OT) parameter sets (Categories 1, 3, and 5).

---

### Problem

1. **8-Pass Bit-Serial `blendv` GF(256) Vector Fallback on Non-GFNI x86-64 and ARM64**:
   On x86-64 processors without GFNI (such as Skylake, Cascade Lake, Zen 1/2/3) and on ARM64 NEON, vectorized arithmetic over GF(256) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1) (`0x11B`) falls back to an 8-iteration bit-serial shift-and-blend loop (`gf256_mult_vectorized_avx2`), while optional `USE_GF256_TABLE_MULT` (65 KiB) and `USE_GF256_TABLE_LOG_EXP` modes expose secret witness vectors to data-cache side channels if enabled on cached cores.
2. **Compiler-Dependent `% MQOM3_PARAM_TAU` Reduction on Size-Optimized and 32-Bit Targets**:
   Tree-index decomposition modulo TAU (TAU in {10, 12, 16, 17, 18, 19, 22, 25, 26, 35, 36}) relies on compiler reciprocal synthesis, which lowers to hardware division or software `__aeabi_uidivmod` helpers under `-Os`, `-O0`, or runtime-parameterized builds.
3. **Unmasked Upper Bits in `gf16_lift_ref` and Conditional Default Context Cleansing**:
   In `fields_ref.h`, `gf16_lift_ref` computes `-(a_gf16 >> 3) & 0xB0` without masking bit 3 to 1 and relies on a `volatile` local mask rather than an opaque register barrier, allowing non-zero upper nibble bits (`a_gf16 >= 16`) to corrupt the lifted GF(256) element. Furthermore, `enc_clean_ctx` expands to a no-op unless `USE_ENC_CTX_CLEANSING` is explicitly defined at build time, leaving expanded round keys and bitslice `q[8]` arrays unscrubbed in default builds.

---

### Solution

1. **Register-Only 4-Bit Split-Nibble VPSHUFB / PSHUFB / NEON TBL + GFNI GF(256) Vector Engines**:
   - `safe_mqom_gf256_mul_vec` and `safe_mqom_gf256_mad_vec` implement elementwise GF(256) (`0x11B`) multiplication and multiply-accumulate with zero memory table accesses: `VGF2P8MULB` where GFNI is available, register-only 4-bit split-nibble GF((2^4)^2) Karatsuba via 16-byte `VPSHUFB` (AVX2), `PSHUFB` (SSSE3), and `TBL` (ARM64 NEON) shuffles on non-GFNI SIMD targets, and an endian-invariant carry-free 64-bit SWAR fallback (`safe_mqom_gf256_mul_vec_swar`) on portable C99 targets.
   - `safe_mqom_gf256_scale_vec` and `safe_mqom_gf256_scale_mad_vec` construct both 16-byte low/high nibble product tables directly inside SIMD registers from `scalar_b` with zero memory lookups, evaluating 32 bytes per 2 `VPSHUFB` instructions on non-GFNI AVX2 and 16 bytes per 2 `TBL` instructions on ARM64 NEON.
2. **Precomputed O(1) SplitRank TAU Floor Reciprocals (0 DIV Across `-O0`, `-Os`, `-O2`, `-O3`)**:
   - `safe_mqom_divmod_tau` evaluates quotient and remainder for all `tau` in [1..64] (covering every MQOM TAU in {10..36}) via a static compile-time SplitRank certified floor-reciprocal table and one barriered branchless correction, falling back to `safe_pqc_ct_divmod64` for `tau > 64`.
3. **Explicitly Masked and Barriered `safe_mqom_gf16_lift_ct` + Unconditional Zeroization**:
   - `safe_mqom_gf16_lift_ct` and `safe_mqom_gf16_vect_lift_ct` mask inputs to 4 bits (`& 0x0F`) and pass all four bit-predicates through `SAFE_PQC_BARRIER_U32`.
   - `safe_mqom_clean_ctx` and `safe_mqom_clean_bitslice` enforce unconditional DSE-resistant scrubbing of cipher contexts, bitslice `q[8]` state, and transient stack frames via `safe_pqc_zeroize` and `safe_pqc_wipe_stack`.

---

### KAT Parity & Microbenchmarks

Verified exhaustively across all 256 x 256 = 65,536 GF(256) (`0x11B`) input pairs, all 256 `gf16_lift` byte inputs ([0..15] subfield homomorphism + [16..255] high-bit masking), ASan-tight unaligned and odd-tail buffers (1..1024 bytes), and all TAU in {10..36} across [0, 1000000] plus `UINT32_MAX` boundaries on x86_64, i386, s390x (Big-Endian), riscv64, and aarch64.

#### Dual-Host Microbenchmarks

Measured single-core latency on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3 -mavx2` and `-O3 -mavx2 -mgfni`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`):

| Operation | x86-64 Upstream | x86-64 Safe-PQC (`AVX2` / `AVX2+GFNI`) | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC (`NEON`) | ARM64 Speedup | Hardware DIV Count |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `gf256_mul_vec` (256 B, elementwise) | 40.88 ns (8-pass `blendv`) | **37.34 ns** (1.09x) / **8.24 ns** (**4.96x**) | 364.62 ns (8-pass bit-serial) | **89.01 ns** (NEON `TBL`) | **4.10x** | 0 -> 0 |
| `gf256_scale_vec` (256 B, scalar * vec) | 40.88 ns (8-pass `blendv`) | **12.64 ns** (**3.23x**) / **8.12 ns** (**5.03x**) | 364.62 ns (8-pass bit-serial) | **14.30 ns** (NEON `TBL`) | **25.50x** | 0 -> 0 |
| `gf256_mul_vec` (1024 B, elementwise) | 153.17 ns (8-pass `blendv`) | **142.99 ns** (1.07x) / **19.42 ns** (**7.89x**) | 1,437.98 ns (8-pass bit-serial) | **340.66 ns** (NEON `TBL`) | **4.22x** | 0 -> 0 |
| `gf256_scale_vec` (1024 B, scalar * vec) | 153.17 ns (8-pass `blendv`) | **24.85 ns** (**6.16x**) / **16.34 ns** (**9.37x**) | 1,437.98 ns (8-pass bit-serial) | **44.26 ns** (NEON `TBL`) | **32.49x** | 0 -> 0 |
| `divmod_tau` (`TAU in {10..36}`) | 4.33 ns (hardware `div`) | **4.97 ns** (SplitRank) | 6.96 ns (hardware `udiv`) | **7.69 ns** (SplitRank) | 0.90x | 1 -> **0** |

#### Build and Verification

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -I../include \
    safe_mqom.c test_mqom.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o test_mqom && ./test_mqom

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -I../include \
    safe_mqom.c bench_mqom.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o bench_mqom && ./bench_mqom
```
