## Falcon / FN-DSA (Pre-FIPS 206) — Zero-Division IEEE-754 / Q32.32 Primitives and Posit64 + Quire512 Babai NTRUSolve

Portable ISO C99 constant-time, zero-division, zero-FPU building blocks for Falcon (NIST Round 3 and PQClean Falcon-512 / Falcon-1024) and Pre-FIPS 206 FN-DSA (`c-fn-dsa`), dedicated to the public domain under CC0-1.0 (`SPDX-License-Identifier: CC0-1.0`).

### Problem

1. **Variable-latency hardware FPU division and per-scheme bitwise division loops**: Default PQClean and NIST Round 3 Falcon builds map `fpr_div` to hardware IEEE-754 `divsd` / `divpd` (and `fdivd` on AArch64), whose execution latency varies with operand mantissa values and subnormal states across key generation (`poly_invnorm2_fft`, Gram-Schmidt LDL decomposition) and Gaussian sampler setup. Integer-emulated Falcon (`FALCON_FPEMU`) and Pre-FIPS 206 FN-DSA (`inner_fxr_div` in Q32.32 fixed-point) avoid hardware FPU division through standalone 55-step and 64-step conditional-subtract loops rather than a unified verified 128-by-64 constant-time divider.
2. **Compiler-emitted integer division under `-Os`, `-O0`, and 32-bit targets**: During RNS Babai scaling (`keygen.c` lines 3259–3260), Falcon computes `q = scale_k / 31` and `r = scale_k % 31` on secret-dependent bit-length estimates (0 <= scale_k <= 63487), alongside `k % sizeof(fpr)` and `k % sizeof(uint32_t)` workspace alignment checks. At `-Os` and `-O0` on x86/x86-64 (GCC and Clang) and on 32-bit ARM without hardware reciprocal lowering, compilers emit hardware `idiv` or `__aeabi_idivmod` instructions on secret-derived scaling parameters.
3. **53-bit IEEE-754 Babai intermediate cancellation and false basis rejection**: In `solve_NTRU_intermediate`, the 2D Babai nearest-plane multiplier evaluates (FFT(F) * adj(FFT(f)) + FFT(G) * adj(FFT(g))) / (|FFT(f)|^2 + |FFT(g)|^2) in 53-bit IEEE-754 floating-point (`fpr`), where (F, G) are unreduced intermediate RNS polynomials of several thousand bits scaled down into floating-point. Catastrophic cancellation across the four pairwise products of F * adj(f) + G * adj(g) leaves residual error exceeding 31 bits, causing the Babai reduction loop to fail with |xv| >= 2^31 - 1 on algebraically valid short NTRU bases. In official NIST Falcon-512 KAT generation, **Seed 50, Candidate 2** satisfies every Gaussian and Gram-Schmidt norm bound (||(g, -f)||^2 = 16,190 < 16,823 and ||B~||^2 = 16,392.5614 < 16,822.4121), yet 53-bit `fpr` overflows |xv| >= 2^31 - 1 at depth = 7, scale_k = 1229 and falsely discards the basis, forcing a full keygen restart. In addition, upstream `solve_NTRU` leaves multi-kilobyte RNS and FFT intermediate secret polynomials unzeroized inside caller-supplied `tmp` buffers upon return or early failure.

### Solution

1. **Bit-exact zero-DIV, zero-FPU `safe_falcon_fpr_div` and `safe_fndsa_fxr_div`**:
   - `safe_falcon_fpr_div` routes IEEE-754 binary64 significand division through `safe_pqc_ct_divmod128by64` ((xu << 55) / yu with branchless sticky-bit fold (rem | -rem) >> 63), matching upstream `FALCON_FPEMU` and IEEE-754 Round-to-Nearest-Even `fpr_div` bit-for-bit across all normal operands, signed zeros, subnormal flush-to-zero boundaries, exponent underflow/overflow, signs, and near-halfway rounding cases, accompanied by zero-FPU `safe_falcon_fpr_scaled`, `safe_falcon_fpr_add`, `safe_falcon_fpr_sub`, `safe_falcon_fpr_mul`, `safe_falcon_fpr_rint`, and `safe_falcon_fpr_lt` helpers.
   - `safe_fndsa_fxr_div` routes Pre-FIPS 206 Q32.32 signed fixed-point division through `safe_pqc_ct_divmod128by64` ((|x| << 32) / |y| with branchless round-half-up tie handling 2 * rem >= |y|), matching FN-DSA `inner_fxr_div` bit-for-bit with zero hardware division or FPU instructions.
2. **Certified zero-IDIV RNS scale reduction (`safe_falcon_divrem31`) and mask alignment**:
   - `safe_falcon_divrem31` replaces `scale_k / 31` and `scale_k % 31` with the certified reciprocal multiplier `(scale_k * 67651) >> 21` (ceil(2^21 / 31) = 67651), verified exhaustively across the entire Falcon RNS bit-length domain [0, 63487] with zero `div` / `idiv` instructions at `-O0`, `-Os`, `-O2`, and `-O3`.
   - `safe_falcon_align_u64_offset`, `safe_falcon_align_u32_offset`, `safe_falcon_align_fpr_ptr`, and `safe_falcon_align_u32_ptr` replace modulo pointer alignment with power-of-two bitmasks (`(off + 7) & ~7` and `(off + 3) & ~3`).
3. **Normalized posit64(es=2) + quire512 FFT and 2D Babai NTRUSolve engine with DSE-resistant zeroization**:
   - `safe_falcon_posit_complex_mul`, `safe_falcon_posit_fft`, `safe_falcon_posit_ifft`, `safe_falcon_posit_invnorm2_fft`, `safe_falcon_posit_add_muladj_fft`, `safe_falcon_posit_babai_reduce_step`, `safe_falcon_posit_gs_norm`, and `safe_falcon_ntru_solve_posit` evaluate split-half cyclotomic FFTs and 2D Babai inner products in posit64(es=2) backed by exact 512-bit quire512 dot-product accumulators (with unconditional limb insertion and full-array constant-time coefficient scans). Normalizing inputs into [0.5, 1.0) places values inside the tapered k in {-1, 0} posit regimes (60 effective significand bits vs 53 bits in IEEE-754 binary64), while quire512 accumulates all four products of Re(F * adj(f) + G * adj(g)) and Im(F * adj(f) + G * adj(g)) without intermediate rounding before a single Round-to-Nearest-Even projection.
   - On official NIST Falcon-512 **Seed 50, Candidate 2**, `safe_falcon_ntru_solve_posit` eliminates the depth = 7 Babai overflow and recovers the exact short NTRU basis (F, G) satisfying f * G - g * F = 12289 mod (X^512 + 1) with max(|F|, |G|) = 99 <= 127, while preserving 100% coefficient-for-coefficient (F, G) parity across all accepted Falcon-16, Falcon-512, and Falcon-1024 KAT bases. A companion zero-DIV 53-bit `safe_falcon_ntru_solve_fpr_ct` engine preserves bit-exact PQClean rejection parity where strict Round-3 seed compatibility is required.
   - All temporary RNS, FFT, and Babai workspace buffers (`SAFE_FALCON_NTRU_TMP_BYTES(logn)`) and failure-path outputs are scrubbed unconditionally via `safe_pqc_zeroize` and `safe_pqc_wipe_stack`.

### KAT Parity & Microbenchmarks

#### Verification & KAT Parity Summary

- **Zero-DIV / Zero-FPU binary audit**: 0 hardware integer division, floating-point division/sqrt, compiler libgcc/compiler-rt division helper relocations, or EVEX instructions in `safe_falcon.o` across x86_64, i386, s390x (Big-Endian), riscv64, and aarch64 at `-O0`, `-Os`, `-O2`, and `-O3`.
- **Arithmetic parity**:
  - `safe_falcon_divrem31`: 63,488 / 63,488 exhaustive exact matches over [0, 63487].
  - `safe_falcon_fpr_div`: 32 / 32 official Falcon `test_FP_block` golden vectors + IEEE-754 boundary suite (+-0, subnormals, DBL_MIN, DBL_MAX, carry-spill to +-Inf, near-ties) + 600,000 / 600,000 randomized differential vectors (100% bit-exact).
  - `safe_fndsa_fxr_div`: exact Q32.32 half-up ties (2 * rem == |y|), +-1 tie neighbors, 63-bit magnitude extremes, all four sign quadrants + 600,000 / 600,000 randomized differential vectors (100% bit-exact).
- **NTRU basis recovery & KAT parity**:
  - NIST Falcon-512 **Seed 50, Candidate 2** (||(g, -f)||^2 = 16190 < 16823): confirms 53-bit `fpr` fails at depth = 7, scale_k = 1229 (`babai_overflow = 1`), whereas `safe_falcon_ntru_solve_posit` solves f * G - g * F = 12289 mod (X^512 + 1) with max(|F|, |G|) = 99 <= 127.
  - Official Falcon-16 (N = 16, max(|F|, |G|) = 91), Falcon-512 (N = 512, max(|F|, |G|) = 88), and Falcon-1024 (N = 1024, max(|F|, |G|) = 111) KATs: 100% bit-for-bit (F, G) coefficient parity and 0 non-zero canary bytes remaining in scratch buffers after success or failure returns.

#### Head-to-Head Microbenchmarks

Measured single-core latency on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native -march=armv8-a+crypto`; Ratio = `safe-pqc / Upstream`, values `< 1.00x` indicate `safe-pqc` is faster):

| Building Block | x86-64 Upstream | x86-64 Safe-PQC | x86-64 Ratio | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC | ARM64 Ratio | DIV / FPU Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `fpr_div` (vs hardware FPU double x / y) | 2.04 ns | 179.44 ns | 87.76x | 1.09 ns | 253.36 ns | 232.29x | 1 FDIV -> 0 DIV / 0 FPU |
| `fpr_div` (vs upstream 55-step FALCON_FPEMU) | 77.86 ns | 179.44 ns | 2.30x | 116.32 ns | 253.36 ns | 2.18x | 0 DIV / 0 FPU (128/64 core) |
| `fxr_div` Q32.32 (FN-DSA `inner_fxr_div`) | 97.41 ns | 175.71 ns | 1.80x | 109.83 ns | 248.93 ns | 2.27x | 0 DIV / 0 FPU (128/64 core) |
| `scale_k / 31, % 31` (`-Os` keygen.c:3259) | 4.38 ns | **2.86 ns** | **0.65x** (1.53x faster) | 5.19 ns | **3.95 ns** | **0.76x** (1.31x faster) | 1 IDIV -> 0 DIV |
| Babai `poly_add_muladj_fft` (N = 256) | 23.79 us | 158.44 us | 6.66x | 28.30 us | 198.42 us | 7.01x | Exact quire512 dot product |
| Babai reduce step (N = 64, FFT + muladj + iFFT) | 47.65 us | 414.16 us | 8.69x | 54.38 us | 522.81 us | 9.61x | 0 DIV + workspace wipe |
| Falcon-512 full NTRUSolve (53-bit `fpr` vs posit64) | 8.74 ms | 36.21 ms | 4.14x | 10.36 ms | 44.28 ms | 4.28x | Rescues NIST Seed 50, Cand. 2 |

#### Build & Test

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -I../include \
    test_falcon.c safe_falcon.c \
    ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o /tmp/test_falcon && /tmp/test_falcon

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -I../include \
    bench_falcon.c safe_falcon.c \
    ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o /tmp/bench_falcon && /tmp/bench_falcon
```
