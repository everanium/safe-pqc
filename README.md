## SAFE-PQC: Constant-Time Zero-Division ISO C99 Hardening Building Blocks for 13 Post-Quantum Schemes

[![C Standard: ISO C99](https://img.shields.io/badge/C-ISO_C99-blue.svg)](include/safe_pqc.h)
[![static-analysis: passing](https://img.shields.io/badge/static--analysis-passing-green)](Makefile)
[![zero-DIV audit: passing](https://img.shields.io/badge/zero--DIV_audit-passing-brightgreen)](scripts/audit_binaries.py)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)

`safe-pqc` is a dependency-free ISO C99 library (with guarded SSSE3, AVX2, AES-NI, GFNI, and ARMv8 NEON/Crypto SIMD accelerations) providing constant-time, zero-division, zero-FPU, bounds-exact, and dead-store-elimination-resistant surgical replacements ([technical note](https://doi.org/10.5281/zenodo.25466008)) across 13 standardized, finalist, and production post-quantum schemes:

- **NIST Pre-FIPS 206 & FIPS 204 Signatures**: [Falcon / FN-DSA](falcon/README.md), [ML-DSA](mldsa/README.md)
- **NIST Additional Digital Signatures Round-3 Finalists**: [SQIsign](sqisign/README.md), [MAYO](mayo/README.md), [UOV](uov/README.md), [QR-UOV](qruov/README.md), [SNOVA](snova/README.md), [SDitH](sdith/README.md), [MQOM](mqom/README.md), [FAEST](faest/README.md)
- **NIST Round-4 & OpenSSH Production KEMs**: [BIKE](bike/README.md), [Classic McEliece](mceliece/README.md), [sntrup761](sntrup761/README.md)

Every compiled library translation unit passes automated disassembly inspection across x86_64, i386, aarch64, riscv64, Big-Endian s390x, and 32-bit Big-Endian mips at `-O0`, `-Os`, `-O2`, and `-O3` with **0 integer or floating-point division/remainder/sqrt instructions**, **0 soft-division helper relocations**, and **0 EVEX (`0x62`) leakage** in non-AVX-512 compilation units. The entire repository is dedicated to the public domain under **Creative Commons CC0 1.0 Universal** (`SPDX-License-Identifier: CC0-1.0`).

---

## Architectural Origin: Six Core Building Blocks from ITB

The shared arithmetic and memory-hygiene core (`include/safe_pqc.h`, `include/safe_posit.h`, `common/safe_ctdiv.c`, `common/safe_posit.c`, `common/safe_zeroize.c`) ports six constant-time algebraic and systems building blocks developed in **[everanium/itb](https://github.com/everanium/itb)** ([DOI: 10.5281/zenodo.19229395](https://doi.org/10.5281/zenodo.19229395)):

1. **Fixed-Schedule Constant-Time Integer Division (`safe_pqc_ct_divmod64`, `safe_pqc_ct_divmod128by64`)**:
   Evaluates 64-by-64 and normalized 128-by-64 unsigned integer quotients and remainders via branchless 64-iteration restoring conditional-subtract sweeps through opaque register barriers, retiring hardware DIV / IDIV / UDIV / FDIV instructions in IEEE-754 binary64 emulation (`safe_falcon_fpr_div`), Q32.32 fixed-point division (`safe_fndsa_fxr_div`), and multi-limb signed big-integer arithmetic (`safe_sqisign_ibz_divmod_ct`).
2. **SplitRank Certified Single-Correction Floor Reciprocals (`SAFE_PQC_RECIP32_MUL`, `safe_pqc_recip32_divmod`, `safe_pqc_recip64_apply`)**:
   Replaces runtime `/` and `%` by compile-time or runtime-initialized moduli with a single high-half 64-bit or 128-bit product and one register-barriered branchless remainder correction (rem >= d), eliminating hundreds of compiler-emitted hardware divisions across MAYO (152 -> 0), QR-UOV (319 -> 0 on ARM64), SNOVA (54 -> 0), SDitH (28 -> 0), MQOM, FAEST, BIKE, Falcon (`scale_k / 31`), SQIsign small-prime sieves, and OpenSSH sntrup761 (~1,521 -> 0 dynamic divisions per Decode).
3. **Tapered Posit64(es=2) + Exact Quire512 Accumulators + Integer Square Roots (`safe_posit.h`, `common/safe_posit.c`)**:
   Implements pure-integer posit64(es=2) arithmetic (providing 60 effective significand bits near unity inside the k in {-1, 0} regimes versus 53 bits in IEEE-754 binary64), exact 512-bit fixed-point quire512 dot-product accumulation with a single final Round-to-Nearest-Even projection, and fixed-schedule 128-bit integer/posit square roots (`safe_posit_isqrt128`), rescuing valid short NTRU bases such as official NIST Falcon-512 **Seed 50, Candidate 2** from 53-bit Babai intermediate cancellation overflow while retiring floating-point sqrt in SQIsign 4D lattice bounding boxes.
4. **Oversized-Prime Multiplicative Unit Closure (`safe_pqc_coprime_unit64`, `safe_sqisign_coprime_rerand_ct`)**:
   Generates invertible elements in (Z / n Z)* (and maximal-order O0 quaternion left-ideal rerandomizers modulo secret composite norms N in SQIsign) by multiplying masked table lookups over certified primes q_i > N_max modulo the secret modulus. Because every generator prime strictly exceeds N_max, gcd(q_i, N) == 1 holds unconditionally by closure, producing a coprime unit in a single constant-time pass with **0 GCD evaluations** and **0 rejection retries**.
5. **Register-Barriered Pivot, Stream-Compaction, and Register-Only SIMD Finite-Field Multiplexers**:
   Routes every secret predicate and bitmask through zero-cost opaque register value barriers (`SAFE_PQC_BARRIER_U32`, `SAFE_PQC_BARRIER_U64`) across GCC, Clang, and MSVC; replaces DRAM-resident lookup tables (2 MiB compaction tables in QR-UOV, 5 KiB AES T-tables in SDitH, 256-byte inversion tables in UOV/SNOVA) and 8-pass bit-serial loops (MQOM) with register-only GF(16) and GF(256) tower-field and split-nibble permutations (VPSHUFB, PSHUFB, NEON TBL, GFNI) and O(N log N) Batcher / barrel stream-compaction networks; and pairs KAT-exact samplers with 128-bit and 192-bit zero-rejection SplitRank, Robert Floyd, and Fisher-Yates samplers.
6. **DSE-Resistant Zeroization and Wire Trailing-Bit Canonicality (`safe_pqc_zeroize`, `safe_pqc_wipe_stack`, `safe_pqc_check_trailing_bits`)**:
   Enforces compiler-barriered and `-flto`-safe scrubbing of secret key schedules, Gaussian/echelon matrices, bitslice buffers, and call-stack frames across both normal and error exits, alongside constant-time raw-wire trailing-bit and odd-nibble (`0xF0`) canonicality verification closing Fujisaki-Okamoto implicit-rejection bypasses (BIKE) and cross-tier verification splits (SNOVA, MAYO, QR-UOV, SDitH).

---

## Master Summary Matrix Across All 13 Hardened PQC Schemes

| Scheme | Module | Defects & Side Channels Closed | DIVs Eliminated | KAT & Boundary Parity |
| :--- | :--- | :--- | :---: | :--- |
| **Falcon / FN-DSA** (Pre-FIPS 206) | [`falcon/`](falcon/README.md) | Hardware `divsd`/`fdivd` in `fpr_div`; `-Os` `idiv` on `scale_k / 31`; 53-bit IEEE-754 Babai cancellation rejecting NIST Falcon-512 Seed 50, Cand. 2; unwiped RNS/FFT `tmp` buffers | FPU FDIV + `-Os` IDIV -> **0** | 100% bit-exact `fpr_div` & `fxr_div` (1.2M vectors); 100% Falcon-16/512/1024 (F, G) KAT parity + Seed 50 Cand. 2 solved |
| **SQIsign** (NIST Round 3) | [`sqisign/`](sqisign/README.md) | 95 hardware/libgcc divisions in `ibz_t`; FPU+Newton `ibz_sqrt_floor` (`ct-lattice-known.supp`); early-exit `ibz_to_digits`; variable-time Lehmer GCD/XGCD/InvMod/Legendre & Cornacchia; unbounded gcd == 1 ideal rerandomization loop | **95 -> 0** (0 FPU, 0 `__udivti3`) | 100% parity on 28 signed rounding vectors, minimal-Bezout cofactors, 248–519b Round-3 Cornacchia primes, and 1,000 composite norms |
| **MAYO** (NIST Round 3) | [`mayo/`](mayo/README.md) | Runtime `32 / (m - row)` divisions in back-substitution; 3 ASan OOB reads/writes in `sample_solution`; disabled `MAYO_BLOCKER` on GCC <= 12 + secret AVX2 shift; uncanonicalized trailing `0xF0` nibble | **152 -> 0** | 100% bit-exact across MAYO-1/2/3/5 official `test_sample_solution` & Round-3 PQCsignKAT vectors under tight `malloc(k * o)` ASan |
| **UOV** (NIST Round 3) | [`uov/`](uov/README.md) | No-op `ov_free` heap scrub & unwiped echelon stacks; uninitialized stack reads in `_load_ymm`/`_load_xmm`; unbarriered `_if_zero_then_0xff`; scalar 15-step `divsteps` in non-GFNI `gf256_inv_sse` & 256 B AES S-box LUT | **0** (0 EVEX, 0 LUTs) | 100% parity across OV-Is, OV-Ip, OV-III, OV-V Round-3 KATs, singular/anti-diagonal boundary matrices, and 256/256 FIPS 197 S-boxes |
| **QR-UOV** (NIST Round 3) | [`qruov/`](qruov/README.md) | 123–319 ARM64 UDIVs from `% 7, % 31, % 127` & 256 B pivot table; 2 MiB DRAM compaction LUTs & secret branches; pointer-swapping branching LU solver & `memchr` unpacking | **123–319 -> 0** (ARM64 `-O3`) | 100% bit-exact against `fastop_rejection_sample` & `linsys.c` across full-rank and rank-deficient (m - delta .. m) systems |
| **SNOVA** (NIST Round 3) | [`snova/`](snova/README.md) | Unhardened `snova_ref.c` fallback for all Table 6 odd primes q in {11..31} (19–54 ARM64 UDIVs, RAM LUTs, `first_time` race) & 19 TINYMEM `-Os` DIVs; branching Gauss & Alg. 6 M + a*S; cross-tier `0xF0` nibble split | **19–54 -> 0** | 100% bit-exact against `snova_ref.c` across GF(16) and all 7 odd primes q in {11, 13, 17, 19, 23, 29, 31} + `UINT64_MAX` bounds |
| **SDitH** (NIST Round 3) | [`sdith/`](sdith/README.md) | 28 runtime DIVs & `libm` float `log2`/`ceil`; secret branch `if (rem >= d)` on non-AVX2; 5 KiB AES T-tables & Rijndael-256 LUTs on ARM64/ref; deterministic CTR `do/while` KeyGen leak & unwiped `sk_rng` | **28 -> 0** (0 float, 0 B LUT) | 100% bit-exact with FIPS 197, Rijndael-256, all 12 codimension shapes, and Round-3 `PQCsignKAT_147.rsp`, `PQCsignKAT_208.rsp`, and `PQCsignKAT_275.rsp` transcripts |
| **MQOM** (NIST Round 3) | [`mqom/`](mqom/README.md) | 8-pass bit-serial `blendv` GF(256) fallback on non-GFNI x86-64 & ARM64 (or 65 KiB cache tables); `% TAU` divisions under `-Os`/32-bit; unmasked `gf16_lift_ref` high bits; disabled default `enc_clean_ctx` | `% TAU` DIV -> **0** | Exhaustive 65,536/65,536 GF(256) pairs, 256/256 `gf16_lift` inputs, odd ASan tails, and all TAU in {10..36} up to `UINT32_MAX` |
| **FAEST** (NIST Round 3) | [`faest/`](faest/README.md) | Secret-path `/` and `%` by {4, 6, 8} in AES/Rijndael `expand_key`, `extend_witness`, and ShiftRows; runtime `tau`/`tau1` divisions in BAVC leaf decomposition; residual round-key & witness stack state | **13 -> 0** | 100% bit-exact across FIPS 197 AES-128/192/256 and all 6 FAEST OWFs / 12 parameter sets + [0, 65535] BAVC leaf checks |
| **BIKE** (NIST Round 4) | [`bike/`](bike/README.md) | Missing `pk`/`c0` trailing-bit canonicality & missing `c0` re-encryption check (200/200 FO implicit-rejection bypass); 4-byte `sizeof(*wlist)` wipe bug; signed `setl` borrow bug; `-Os` `k_sqr` `div`; Big-Endian/var-time sampling; OSXSAVE+XGETBV CPUID bug | **3 -> 0** (`-Os`) | 100% Round-4 L1/L3/L5 KAT seed parity on Little- & Big-Endian (s390x), 100% FO tamper rejection, full D * 4 / T * 4 wipe |
| **Classic McEliece** (NIST Round 4) | [`mceliece/`](mceliece/README.md) | Variable-time `if (nums[i] < SYS_N) ind[count++]` compaction & secret stack offsets in `gen_e`; 4 `-Os` `idiv`s, 4x/2x undersized `memset`, and `int16_t`/`int32_t` aliasing in `controlbits.c`; unwiped 64 KiB workspace | **4 -> 0** (`-Os` IDIV) | 100% bit-exact `e[]` & DRBG byte-offset parity across 640 multi-retry PQClean streams (all 5 sets) + Benes w in {1..13} parity |
| **ML-DSA** (FIPS 204) | [`mldsa/`](mldsa/README.md) | 11.4x–23.6x early-exit timing leak (`-O3`; up to 88.6x scalar) in `poly_chknorm` on unmasked h = c * t0; branching `make_hint`; secret-indexed cache scatter in rejected SampleInBall; branching `rej_eta` `a[ctr++]` & unwiped 12 KiB signing frame | `% 5` -> **0** (SplitRank) | 100% bit-exact FIPS 204 / PQClean parity across ML-DSA-44/65/87 norm bounds (`INT32_MIN`), `make_hint`, 768 SampleInBall & multi-block `rej_eta` KATs |
| **sntrup761** (OpenSSH) | [`sntrup761/`](sntrup761/README.md) | 5 static `div` sites / ~1,521 dynamic runtime `0x80000000 / m` divisions per recursive `Decode` (~3,042 per Decap); recursive VLA stack frames & unscrubbed secret polynomials (f, ginv, r) | **5 static / ~1,521 dynamic -> 0** | 3M+ checks across all 31 tree moduli + 100% bit-exact wire parity with OpenSSH `Rq_decode` & `Rounded_decode` (valid & `0xFF..FF`) |

---

## Dual-Host Microbenchmarks (x86-64 & AWS Graviton4 Neoverse-V2 ARM64)

Measured single-core latencies via `python3 scripts/run_bench.py` at `-O3` on:
- **x86-64**: 11th Gen Intel Core i7-11700K (Rocket Lake, 3.60 GHz, GCC 16.2 `-O3 -mavx2 -mno-avx512f -maes -mpclmul`)
- **ARM64**: AWS Graviton4 (`c8g.4xlarge`, 16 dedicated Neoverse-V2 physical cores, GCC 15.2 `-O3 -mcpu=native -march=armv8-a+crypto`)

### 1. Shared Core Primitives (`common/`)

| Core Primitive | x86-64 Latency | ARM64 Graviton4 Latency | Notes |
| :--- | ---: | ---: | :--- |
| `safe_pqc_recip32_divmod` (q = 3329) | **9.78 ns** | **11.12 ns** | Certified single-correction 32-bit SplitRank floor reciprocal (0 DIV) |
| `safe_pqc_recip64_apply` (64-bit runtime divisor) | **13.26 ns** | **15.48 ns** | Precomputed 64x64->128 floor reciprocal + barriered correction (0 DIV) |
| `safe_pqc_ct_divmod64` / `ct_divmod128by64` | **183.17 / 178.94 ns** | **259.59 / 259.38 ns** | 64-step constant-time restoring integer dividers (0 DIV) |
| `safe_pqc_coprime_unit64` vs Stein GCD rejection | **900.57 vs 2,182.70 ns** (**2.42x**) | **1,256.86 vs 2,567.49 ns** (**2.04x**) | Oversized-prime unit closure (0 GCD, 0 retries) |
| `safe_posit64_mul` / `add` / `div` / `sqrt` (es = 2) | **117.5 / 193.4 / 290.2 / 328.9 ns** | **152.2 / 246.8 / 398.1 / 423.4 ns** | Pure-integer tapered posit64(es=2) (0 FPU, 0 DIV) |
| `safe_quire512` (8x `add_product` + `to_posit`) | **1,120.19 ns** | **1,448.96 ns** | Exact 512-bit unrounded inner product + single RNE projection |

### 2. Per-Scheme Head-to-Head Highlights (Upstream vs Safe-PQC)

| Scheme | Operation | x86-64 Upstream -> Safe-PQC | ARM64 Graviton4 Upstream -> Safe-PQC | Hardening Gain |
| :--- | :--- | ---: | ---: | :--- |
| **sntrup761** | `Rq_decode` / `Rounded_decode` (p = 761) | 3,650 -> **3,006 ns** (**1.21x–1.24x**) | 6,828 -> **2,884 ns** (**2.37x–2.39x**) | ~1,521 -> 0 dynamic DIVs, 0 VLAs |
| **MQOM** | `gf256_scale_vec` (1024 B, non-GFNI SIMD) | 155.9 -> **24.82 ns** (**6.28x**) | 1,437.9 -> **44.30 ns** (**32.46x**) | Register split-nibble VPSHUFB / NEON TBL |
| **MQOM** | `gf256_mul_vec` (1024 B, elementwise) | 155.9 -> **142.9 ns** (**19.4 ns** GFNI) | 1,437.9 -> **340.77 ns** (**4.22x**) | 0 cache LUTs, unconditional ctx wipe |
| **UOV** | `gf256_inv` (batch = 256) | 7,471.2 -> **30.82 ns** (**242.4x**) | 8,720.1 -> **79.01 ns** (**110.4x**) | Register GF((2^4)^2) tower-field (0 LUTs) |
| **UOV** | `gf256mat_solve_96x96` (OV-V) | 57.76 -> **41.14 us** (**1.40x**) | 421.48 -> **85.44 us** (**4.93x**) | Barrier pivot masks + full stack/heap wipe |
| **QR-UOV** | GF(127) reduce + inv batch (N = 1024) | 1,140.3 -> **635.7 ns** (**1.79x**) | 2,501.6 -> **616.8 ns** (**4.06x**) | 319 -> 0 ARM64 UDIVs, retires 2 MiB LUT |
| **SNOVA** | GF(19) mod + inv batch (N = 1024) | 1,127.3 -> **277.7 ns** (**4.06x**) | 2,577.1 -> **483.6 ns** (**5.33x**) | 54 -> 0 ARM64 UDIVs, retires global LUTs |
| **SNOVA** | Gauss 48 x 48 GF(23) (`snova_ref` vs CT) | 56.34 -> **27.71 us** (**2.03x**) | 97.26 -> **28.76 us** (**3.38x**) | Full-sweep constant-time Gauss + `-flto` wipe |
| **MAYO** | `sample_solution` MAYO-1 / MAYO-5 | 11.81 -> **12.60 us** / 39.78 -> **39.19 us** | 37.15 -> **20.24 us** (**1.84x**) / 118.22 -> **69.08 us** (**1.71x**) | 80–142 -> 0 DIVs, fixes 3 ASan OOB bugs |
| **SQIsign** | `ibz_invmod_2e_ct` (mod 2^196 Hensel) | 67,775 -> **373 ns** (**181.7x**) | 74,758 -> **495 ns** (**151.0x**) | Quadratic 2-adic Hensel vs Lehmer DIV |
| **SQIsign** | `coprime_rerand_ct` (p324_3, oversized-prime closure) | 266,739 -> **81,620 ns** (**3.27x**) | 289,239 -> **80,863 ns** (**3.58x**) | 3.85 -> 1.00 fixed pass, 0 GCD rejections |
| **SQIsign** | `ibz_invmod_ct` (326b odd, BY-62 divsteps) | 95,149 -> **27,171 ns** (**3.50x**) | 103,794 -> **30,009 ns** (**3.46x**) | 95 -> 0 DIVs, retires `ct-lattice-known.supp` |
| **SDitH** | `div_rem_u32_ct` (vs 32-step restoring CT) | 78.90 -> **5.21 ns** (**15.13x**) | 89.35 -> **7.67 ns** (**11.66x**) | 28 -> 0 DIVs, 0 float, 0 secret branches |
| **SDitH** | Rijndael-256 CTR (4 blocks + key wipe) | 1,857.2 -> **109.10 ns** (**17.02x**) | 2,341.5 -> **220.67 ns** (**10.61x**) | Hardware AES-NI / ARMv8 AESE, retires 5 KiB LUT |
| **FAEST** | `expand_key` (Rijndael-256) / `extend_witness` (256s) | 7,375 -> **7,171 ns** / 29.30 -> **29.21 us** | 8,018 -> **7,834 ns** / 31.38 -> **31.33 us** | 13 -> 0 DIVs, table-free S-box + state wipe |
| **BIKE** | `k_sqr` permute L5 (r = 40,973) / FO check L5 | 64.5 -> **68.6 us** (1.35x at `-Os`) / **16.0x** | 130.8 -> **103.3 us** (**1.27x**) / **21.4x** | Closes 200/200 FO bypass + `sizeof(wlist)` wipe |
| **McEliece** | `gen_e` (6960, 119 Floyd192-CT vs var-time) | 18.37 (var-time) -> **16.80 us** (**1.09x**) | 14.62 (var-time) -> **19.63 us** (CT, 0-rej) | 0 per-draw branches, 4 -> 0 `-Os` IDIV |
| **Falcon** | `scale_k / 31` (`-Os`) / NTRUSolve (posit64) | 4.38 -> **2.86 ns** (**1.53x**) / 8.74 -> **36.21 ms** | 5.19 -> **3.95 ns** (**1.31x**) / 10.36 -> **44.28 ms** | 0 DIV / 0 FPU; rescues NIST Seed 50, Cand. 2 |
| **ML-DSA** | `poly_chknorm` (in-bounds vs coeff-0 reject) | 28.5 vs 2.5 ns -> **263.7 vs 258.2 ns** | 61.3 vs 2.6 ns -> **308.0 vs 308.1 ns** | Closes 11.4x–23.6x (23.6x Graviton4; up to 88.6x scalar) leak + 12 KiB wipe |

---

## Build, Verification, Sanitizers & Cross-Architecture Testing

```sh
# Build libsafepqc.a and all 14 test binaries into build/bin/, run KAT/boundary/zeroization suites, and audit ELF disassembly:
make test

# Cross-architecture zero-DIV / zero-soft-div / zero-EVEX disassembly audit (host + aarch64, i386, riscv64, Big-Endian s390x, 32-bit Big-Endian mips):
python3 scripts/audit_binaries.py --cross

# Static analysis gate (gcc -fanalyzer, clang-tidy --warnings-as-errors="*", cppcheck --enable=all, flawfinder):
make lint

# Runtime sanitizers (GCC ASan+UBSan, Clang ASan+UBSan, Clang MSan, and Valgrind memcheck across all 14 test suites):
make test-sanitizers

# 9-architecture static QEMU verification (aarch64, riscv64, s390x [64b BE], powerpc64le, arm [32b LE], i386 [32b LE], mips64 [64b BE], mips [32b BE], loongarch64):
make test-qemu

# Windows x64 MinGW-w64 cross-build + Wine64 execution across all 14 .exe test suites:
make test-mingw

# CMake + CTest build and verification:
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure

# Head-to-head microbenchmarks (pass QUICK=1 or --quick for fast smoke runs):
make bench
```

---

## Release Verification

Release tags, commits, and `SHA256SUMS` manifests (`SHA256SUMS.sig`) are signed with the project Ed25519 signing key:

- **Public key:** `ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFNXVn74pDakH4cj6+Qk5uDVFASGfPL4XdDihoeOlp/F andrew@encloud.blue`
- **Fingerprint:** `SHA256:Fo2/bsjgnGr4KtJZgr83Q4NE/ZGeY7dTOx7vzukqvAo`

```sh
printf 'andrew@encloud.blue ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFNXVn74pDakH4cj6+Qk5uDVFASGfPL4XdDihoeOlp/F\n' > /tmp/safe-pqc-allowed-signers
git -c gpg.ssh.allowedSignersFile=/tmp/safe-pqc-allowed-signers verify-tag <tag>
ssh-keygen -Y verify -f /tmp/safe-pqc-allowed-signers -I andrew@encloud.blue -n file -s SHA256SUMS.sig < SHA256SUMS
sha256sum --check SHA256SUMS
```

---

## License

Dedicated to the public domain under **[Creative Commons CC0 1.0 Universal (CC0-1.0)](LICENSE)** — no copyright reserved.
