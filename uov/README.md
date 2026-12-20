## UOV — Barrier-Hardened Zeroized Gaussian Solvers and Register-Only Tower-Field GF(256) Inversion

Surgical C99 and guarded SSSE3 / AVX2 / GFNI / ARM64 NEON hardening module (`safe_uov.h`, `safe_uov.c`) for the Unbalanced Oil and Vinegar (UOV / pqov) post-quantum signature scheme across all NIST Round-3 parameter sets (OV-Is over GF(16) 64 x 64, OV-Ip over GF(256) 44 x 44 and 45 x 45, OV-III 72 x 72, and OV-V 96 x 96).

---

### Problem

1. **Absent Secret Heap and Stack Zeroization**:
   Upstream `ov_free(void *ptr, size_t len)` discards `len` and calls `free(ptr)` directly without scrubbing expanded secret keys (235 KB to 1.3 MB containing `sk_seed` and secret oil subspace O), while `gf16mat_gaussian_elim`, `gf256mat_gaussian_elim`, `gf16mat_back_substitute`, and `gf256mat_back_substitute` leave secret echelon matrices `mat[]`, `pivots[]`, `multabs[]`, `column[]`, and `temp[]` intact on the stack across ref, avx2, gfni, and neon.
2. **Uninitialized Stack Reads Into Vector Registers (`_load_ymm` and `_load_xmm`)**:
   Upstream `_load_ymm` (`blas_avx2.h`) and `_load_xmm` (`blas_sse.h`) declare uninitialized `uint8_t temp[32]`, copy fewer than 32 (or 16) tail bytes, and issue full 256-bit or 128-bit vector loads, breaking `-Werror=maybe-uninitialized` builds on GCC 16 and ingesting unzeroized stack residue into live vector registers. In addition, `gf16mat_gaussian_elim_ref` truncates `width_o = len / 2` whereas `gf16mat_back_substitute_ref` computes `(len + 1) / 2` on odd dimensions.
3. **Incomplete Register Value-Barrier Coverage on Secret Pivot Masks**:
   Upstream `_if_zero_then_0xff(uint8_t p)` relies on an unbarriered signed integer shift `(p - 1) >> 4` inside `_gf16mat_sol_64x64_avx2`, while `!gf16_is_nonzero(...)` and `!gf256_is_nonzero(...)` apply C boolean negation `!` prior to value barriers in conditional row additions.
4. **Scalar `divsteps` Bottleneck in Non-GFNI `gf256_inv_sse` and 256-Byte Memory LUT in Fixsliced AES Key Schedule**:
   In SSSE3, AVX2, and ARM64 NEON tiers without GFNI, `gf256_inv_sse` falls back to a 15-iteration scalar extended-GCD loop (`divsteps`), and standalone fixsliced 4-round/10-round AES-128 key expansion indexes a 256-byte memory lookup table (`sbox_lut[256]`, spanning four L1D cache lines).

---

### Solution

1. **DSE-Resistant Heap and Stack Trapdoor Scrubbing (`safe_uov_zeroize`, `safe_uov_secure_free`, `safe_uov_wipe_stack`)**:
   Scrubs heap-allocated secret key structures prior to `free` and unconditionally zeroizes every echelon matrix, RHS vector, pivot workspace, partial vector staging buffer, SWAR bitmask array, and AES round-key schedule across both full-rank and singular return paths.
2. **Zero-Initialized Bounds-Clamped Partial Vector Helpers and Odd-Dimension Parity (`safe_uov_load_tail16`, `safe_uov_load_tail32`)**:
   Initializes aligned 16-byte and 32-byte staging buffers to zero before copying partial tails, scrubs staging buffers immediately after vector load/store, and unifies GF(16) row width to `(len + 1) >> 1` with explicit RHS separation supporting arbitrary even and odd matrix dimensions under tight AddressSanitizer allocations.
3. **Universal Opaque Register Barriers on Pivot Masks (`safe_uov_if_zero_then_0xff`, `safe_uov_gf16_is_nonzero`, `safe_uov_gf256_is_nonzero`)**:
   Computes unsigned zero-detection masks routed directly through `SAFE_PQC_BARRIER_U32` without signed right shifts or pre-barrier boolean `!` operators.
4. **Register-Only GF((2^4)^2) Tower-Field Inversion and Table-Free Fixsliced AES-128 (`safe_uov_gf256_inv_simd`, `safe_uov_gf256_inv_batch`, `safe_uov_aes128_4r_keyschedule_ffs_ct`)**:
   Maps AES GF(256) (x^8 + x^4 + x^3 + x + 1) linearly into the quadratic extension GF(16)[Y] / (Y^2 + Y + u^3) over GF(16) = GF(2)[u] / (u^4 + u + 1), evaluating 32 simultaneous GF(256) inversions in 11 register-resident VPSHUFB instructions on AVX2 (PSHUFB on SSSE3, TBL on ARM64 NEON, single-instruction VGF2P8AFFINEINVQB on GFNI, and a table-free constant-time Fermat a^254 chain in portable C99), and replaces `sbox_lut[256]` in the 4-round and 10-round fixsliced AES-128 key schedules with register-only GF(256) inversion plus the FIPS 197 bitwise affine map. Emits 0 division instructions and 0 `0x62` EVEX bytes across all compiled units.

---

### KAT Parity & Microbenchmarks

Verified against all 256 GF(256) and 16 GF(16) field multiplication/squaring/inversion identities, all 256 FIPS 197 AES S-box outputs and fixsliced round-key schedules, official NIST Round-3 count = 0 Gaussian linear-system KATs for OV-Is (64 x 64), OV-Ip (44 x 44 and 45 x 45), OV-III (72 x 72), and OV-V (96 x 96), zero-diagonal anti-diagonal row-swap stress matrices, rank O - 1 singular rejections at columns 0, O / 2, and O - 1, odd matrix/batch dimensions under AddressSanitizer and Valgrind, and QEMU execution across i386, s390x (Big-Endian), riscv64, and aarch64.

#### 1. x86-64 — Intel Core i7-11700K (3.60 GHz, Linux, GCC 16.2 `-O3 -mno-avx512f`)

| Operation | Upstream pqov (AVX2) | Safe-PQC (AVX2, 0 EVEX) | AVX2 Speedup | Safe-PQC (VEX-GFNI, 0 EVEX) | GFNI Speedup |
| :--- | ---: | ---: | :---: | ---: | :---: |
| **gf256_inv (single)** | 30.14 ns | **15.42 ns** | **1.95x** | **11.31 ns** | **2.67x** |
| **gf256_inv (batch = 64)** | 1,969.43 ns | **12.69 ns** | **155.22x** | **7.53 ns** | **261.54x** |
| **gf256_inv (batch = 256)** | 7,443.69 ns | **28.78 ns** | **258.68x** | **8.82 ns** | **843.96x** |
| **gf16mat_solve_64x64 (OV-Is)** | 17.88 us | **20.75 us** | 0.86x | **25.72 us** | 0.70x |
| **gf256mat_solve_44x44 (OV-Ip)** | 12.41 us | **8.64 us** | **1.44x** | **8.06 us** | **1.54x** |
| **gf256mat_solve_72x72 (OV-III)** | 32.25 us | **23.07 us** | **1.40x** | **22.66 us** | **1.42x** |
| **gf256mat_solve_96x96 (OV-V)** | 57.27 us | **41.49 us** | **1.38x** | **40.59 us** | **1.41x** |

| Operation | Upstream pqov (SSSE3) | Safe-PQC (SSSE3) | SSSE3 Speedup | Safe-PQC (Portable C99) |
| :--- | ---: | ---: | :---: | ---: |
| **gf256_inv (single)** | 32.23 ns | **23.99 ns** | **1.34x** | 65.44 ns |
| **gf256_inv (batch = 64)** | 2,332.23 ns | **26.59 ns** | **87.70x** | 4,476.31 ns |
| **gf256_inv (batch = 256)** | 10,630.50 ns | **77.97 ns** | **136.34x** | 20,105.98 ns |
| **gf16mat_solve_64x64 (OV-Is)** | 46.09 us | **39.11 us** | **1.18x** | 60.80 us |
| **gf256mat_solve_44x44 (OV-Ip)** | 43.46 us | **14.74 us** | **2.95x** | 43.64 us |
| **gf256mat_solve_72x72 (OV-III)** | 161.99 us | **34.45 us** | **4.70x** | 171.44 us |
| **gf256mat_solve_96x96 (OV-V)** | 305.96 us | **77.09 us** | **3.97x** | 369.25 us |

#### 2. ARM64 — AWS Graviton4 (`c8g.4xlarge`, Neoverse-V2, aarch64 Linux, GCC 15.2 `-O3 -mcpu=native`)

| Operation | Upstream pqov (ARM64) | Safe-PQC (NEON, 0 LUTs) | NEON Speedup | Hardening |
| :--- | ---: | ---: | :---: | :--- |
| **gf256_inv (single)** | 35.06 ns | **28.06 ns** | **1.25x** | 0 DIV, register tower-field |
| **gf256_inv (batch = 64)** | 2,196.19 ns | **25.37 ns** | **86.56x** | 0 DIV, NEON TBL tower-field |
| **gf256_inv (batch = 256)** | 8,721.22 ns | **79.15 ns** | **110.19x** | 0 DIV, NEON TBL tower-field |
| **gf16mat_solve_64x64 (OV-Is)** | 52.11 us | **31.27 us** | **1.67x** | Barrier pivot masks + stack wipe |
| **gf256mat_solve_44x44 (OV-Ip)** | 52.15 us | **17.80 us** | **2.93x** | NEON tower-field + stack wipe |
| **gf256mat_solve_72x72 (OV-III)** | 194.51 us | **49.38 us** | **3.94x** | NEON tower-field + stack wipe |
| **gf256mat_solve_96x96 (OV-V)** | 434.58 us | **85.54 us** | **5.08x** | NEON tower-field + stack wipe |

#### Standalone Build & Verification

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_uov.c test_uov.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/test_uov && /tmp/test_uov

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_uov.c bench_uov.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/bench_uov && /tmp/bench_uov
```
