## ML-DSA (FIPS 204) — Full-Scan Norm Verification, Branchless Hint Generation, Masked Challenge Sampling, and Barrel-Compacted Key Expansion

Portable ISO C99 constant-time and zero-division building blocks for NIST FIPS 204 ML-DSA (**ML-DSA-44**, **ML-DSA-65**, **ML-DSA-87**; q = 8380417, N = 256).

### Problem

1. **Early-Exit Timing Leakage on Unmasked Secret Signing Vectors**: Reference `poly_chknorm` implementations abort immediately on the first coefficient satisfying |a[i]| >= B (executing in 2.5 ns on a coefficient-0 rejection versus 28.5 ns on an in-bounds polynomial on x86-64 and 2.6 ns versus 61.3 ns on Graviton4 at `-O3` — an 11.4x–23.6x timing ratio, and up to 88.6x, or 1.7 ns versus 150.7 ns, on scalar builds). During signing, `poly_chknorm` is evaluated not only on z = y + c * s1, but also on w0 - c * s2 and the unmasked product h = c * t0; on rejected signing iterations the challenge c is itself secret, so early-exit timing exposes which stage and which coordinate (k, i) triggered rejection.
2. **Branching Overflow Hint Predicate on Secret Remainders**: Reference `make_hint` evaluates short-circuit conditional branches (`a0 > GAMMA2 || a0 < -GAMMA2 || (a0 == -GAMMA2 && a1 != 0)`) on secret remainders w0 - c * s2 + c * t0 prior to the OMEGA weight check.
3. **Secret-Indexed Cache Scatter in Rejected SampleInBall Loops**: Reference `poly_challenge` performs rejection branches `while (b > i)` and variable-indexed memory reads and writes `c->coeffs[b]` across 16 L1 cache lines on secret-attempt challenge polynomials during rejected signing iterations.
4. **Branching Nibble Rejection and Unscrubbed Signing Frames**: Reference `rej_eta` executes secret-dependent branches (`t < 15` or `t < 9`) and variable write offsets `a[ctr++]` while expanding secret key polynomials (s1, s2) from rhoprime, and reference KeyGen/Sign routines leave unpacked secret polynomials (~12 KiB) live on the stack upon return.

### Solution

1. **Full-Scan Constant-Time `safe_mldsa_poly_chknorm_ct`**: Sweeps all 256 coefficients (and all vector coordinates via `safe_mldsa_polyvec_chknorm_ct`) unconditionally without early exit, computing unsigned magnitudes free of signed-shift undefined behavior and accumulating bound violations through register-barriered masks.
2. **Branchless `safe_mldsa_make_hint_ct` and `safe_mldsa_poly_make_hint_ct`**: Evaluates the exact FIPS 204 LowBits overflow predicate across both GAMMA2 = 95232 (ML-DSA-44) and GAMMA2 = 261888 (ML-DSA-65/87) via barriered signed-comparison and non-zero masks with zero branches.
3. **Constant-Time Linear-Sweep `safe_mldsa_sample_in_ball_ct`**: Pre-squeezes a fixed 4-block (544-byte) SHAKE256 window upfront, extracts TAU in {39, 49, 60} valid swap positions through branchless register masks with zero rejection loops, and performs a constant-time linear-sweep masked swap across `c[0 .. i]`, eliminating secret-indexed cache scatters while preserving 100% bit-exact FIPS 204 challenge outputs.
4. **Monotone Barrel-Compacted `safe_mldsa_rej_eta_ct` and Frame Zeroization**: Pre-squeezes a fixed 3-block (408-byte, ETA = 2) or 6-block (816-byte, ETA = 4) SHAKE256 window in `safe_mldsa_poly_uniform_eta_ct` and replaces `a[ctr++]` and `< 15` / `< 9` branches with an LSB-first binary left-shift barrel compaction network and SplitRank `(205 * t) >> 10` reduction modulo 5 (zero hardware divisions, zero secret loop bounds, 100% bit-exact FIPS 204 RejBoundedPoly outputs), paired with `safe_mldsa_wipe_signing_frame` for DSE-resistant secret workspace and stack scrubbing.

### KAT Parity & Microbenchmarks

Bit-for-bit parity is verified against PQClean reference implementations of ML-DSA-44, ML-DSA-65, and ML-DSA-87 across all norm boundaries (0, +-(B - 1), +-B, `INT32_MIN`, B > (Q - 1) / 8), exhaustive (a0, a1) neighbourhoods around +-GAMMA2 plus 200,000 random pairs, 768 SampleInBall KATs across TAU in {39, 49, 60}, and single-block plus multi-block (< 256 accepted nibbles in block 1) RejBoundedPoly SHAKE256 streams. Disassembly inspection across x86_64, i386, s390x (Big-Endian), riscv64, and aarch64 at `-O0`, `-Os`, `-O2`, and `-O3` confirms **0 hardware division instructions**.

Single-core latency in nanoseconds per call on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`):

| Building Block | x86-64 Upstream (ns) | x86-64 Safe-PQC (ns) | ARM64 Graviton4 Upstream (ns) | ARM64 Graviton4 Safe-PQC (ns) | Timing Variance / DIVs |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **poly_chknorm (all 256 in-bounds)** | 28.5 | **263.7** | 61.3 | **308.0** | **Fixed scan / 0 DIV** |
| **poly_chknorm (reject at coeff 0)** | 2.5 | **258.2** | 2.6 | **308.1** | **11.4x–23.6x (23.6x Graviton4; up to 88.6x scalar) leak closed / 0 DIV** |
| **poly_make_hint (N = 256)** | 188.9 | **569.3** | 191.3 | **740.7** | **0 branches / 0 DIV** |
| **SampleInBall (ML-DSA-65, TAU = 49, 4-blk)** | 390.8 | **40,184.3** | 404.6 | **45,648.4** | **0 cache scatters / 0 DIV** |
| **rej_eta (ETA = 2, 136 B window)** | 223.6 | **3,287.4** | 252.4 | **3,813.7** | **Barrel compact / 0 DIV** |
| **rej_eta (ETA = 4, 272 B window)** | 229.7 | **6,836.3** | 260.8 | **7,943.8** | **Barrel compact / 0 DIV** |

Build and verification commands:

```sh
cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   test_mldsa.c safe_mldsa.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/test_mldsa && /tmp/test_mldsa

cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   bench_mldsa.c safe_mldsa.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/bench_mldsa && /tmp/bench_mldsa
```
