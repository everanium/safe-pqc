## SQIsign — Constant-Time Zero-Division Multi-Limb Arithmetic and Ideal Rerandomization

Self-contained ISO C99 constant-time, zero-division replacement layer (`safe_sqisign.h`, `safe_sqisign.c`) for the multi-limb signed big-integer (`ibz_t`), 4D quaternion lattice bounding-box, Cornacchia two-square solver, and left-ideal coprime rerandomization routines of the SQIsign NIST Additional Digital Signatures Round-3 reference implementation across p324_3 (30 limbs), p500_27 (40 limbs), and p664_17 (55 limbs).

---

### Problem

1. **95 Variable-Time Hardware Division and 128-Bit Helper Sites in Secret Big-Integer Arithmetic**:
   In the upstream custom `ibz_t` (`src/mp/ref/lvlx/mp.c`, `modqx.c`, and `primality_test.h`), schoolbook and Burnikel-Ziegler multi-limb division (`mp_divmod_schoolbook`, `mp_divmod_bz`), signed rounded division (`ibz_rounded_div`), and small-prime trial division emit 53 hardware `divq` instructions and 42 libgcc `__udivmodti4` / `__umodti3` 128-bit division calls across the compiled binaries. On x86-64, ARM64, and RISC-V cores, integer division latency depends on operand bit-lengths and quotient magnitudes, exposing secret key-generation and signing intermediates (`quat_lideal_create_principal`, `ibz_rounded_div` Babai rounding, and secret norm reductions) to timing side channels.

2. **Secret-Dependent Control Flow in Integer Square Root, 4D Lattice Bounding Boxes, and Digit Serialization**:
   Upstream `ibz_sqrt_floor` (`mp.c`) uses floating-point `sqrt((double)top)` seed approximation followed by a data-dependent Newton-Raphson convergence loop (`divq` per step), forcing the entire `quat_lattice_bound_parallelogram` / `quat_bound_box_from_dual` call chain in `lll_applications.c` to be suppressed under `test/ct-lattice-known.supp`. In addition, `ibz_to_digits` (`mp.c`) scans backward with an early-exit `while (nwords > 0 && limbs[nwords - 1] == 0)` loop, leaking the exact nonzero limb count of secret quaternion coordinates (75 lines of `ct-quaternion.supp`).

3. **Variable-Time Lehmer GCD / XGCD / InvMod / Legendre and Power-of-Two Inversion Anti-Pattern**:
   Upstream `mp_lehmer_inner`, `ibz_gcd`, `ibz_xgcd`, `ibz_invmod`, and `ibz_legendre` (`mp.c`) rely on top-limb `__udivmodti4` Lehmer quotient estimation with five data-dependent `break` exits and variable Euclidean iteration counts. Furthermore, `sign.c` computes secret odd degree inversions modulo 2^RESPONSE_BITS (2^196 at Category I) through general multi-limb Euclidean `ibz_invmod` rather than 2-adic Hensel lifting.

4. **Non-Constant-Time Cornacchia Front-End and Unbounded gcd == 1 Ideal Rerandomization Rejection Loop**:
   Upstream `ibz_cornacchia_prime` (`integers.c`) combines division-heavy trial sieving, variable-time Tonelli-Shanks / Jacobi base search, and unmasked half-GCD reduction when solving x^2 + y^2 = p. During signing, `quat_lideal_coprime_rerand` (`ideal.c`) repeatedly samples random quaternion coordinates modulo the secret ideal norm N, evaluates full reduced norms, and invokes variable-time `ibz_gcd` in an unbounded rejection loop (averaging 3.85 attempts per signature on odd composite norms) whose iteration count and per-trial timing depend on the prime factorization of N.

---

### Solution

1. **Zero-Division Constant-Time Multi-Limb DivMod, Signed RoundedDiv, and Packed SplitRank Reciprocal Sieve**:
   - `safe_sqisign_ibz_divmod_ct`, `safe_sqisign_ibz_floored_divmod_ct`, `safe_sqisign_ibz_mod_ct`, and `safe_sqisign_ibz_mod_u64_ct` replace all schoolbook and Burnikel-Ziegler divisions with fixed-schedule restoring shift-subtract multi-limb kernels and `safe_pqc_ct_divmod128by64`.
   - `safe_sqisign_ibz_rounded_div_ct` implements constant-time signed nearest-integer division (round(a / b)) with exact halfway .5 ties rounded toward zero (2 * |rem| > |b|), matching all 28 upstream signed rounding corner cases bit-for-bit without hardware division.
   - `safe_sqisign_sieve_small_primes_ct` and `safe_sqisign_find_jacobi_minus_one_ct` pack the 171 odd primes up to 1021 into 52 certified 31-bit prime-product batches (`sqi_sieve_batches`) with precomputed 64-bit and 32-bit SplitRank floor reciprocals, amortizing multi-limb modular reduction across up to 8 primes per multiplication pass with zero division instructions.

2. **Fixed-Schedule Digit-by-Digit `ibz_sqrt_floor_ct`, Branchless `quat_lattice_bound_parallelogram_ct`, and Constant-Bound `to_digits_ct`**:
   - `safe_sqisign_ibz_sqrt_floor_ct` computes exact floor(sqrt(a)) via a fixed-trip 2-bit-per-step restoring radical schedule (0 FPU instructions, 0 divisions), enabling `safe_sqisign_quat_bound_box_from_dual_ct` and `safe_sqisign_quat_lattice_bound_parallelogram_ct` to retire `test/ct-lattice-known.supp` completely.
   - `safe_sqisign_ibz_set`, `safe_sqisign_ibz_cmp_ct`, `safe_sqisign_ibz_bitsize_ct`, `safe_sqisign_ibz_two_adic_ct`, `safe_sqisign_ibz_to_digits_ct`, and `safe_sqisign_ibz_to_digits_bounded_ct` operate strictly over the public type bound `bitlen` without secret nonzero-limb trimming.

3. **62-Step Batched Bernstein-Yang Divsteps, Canonical Minimal-Bezout `ibz_xgcd_ct`, and 2-Adic Hensel `ibz_invmod_2e_ct`**:
   - `safe_sqisign_ibz_gcd_ct`, `safe_sqisign_ibz_invmod_ct`, and `safe_sqisign_ibz_legendre_ct` implement division-free 62-step batched Bernstein-Yang constant-time divsteps with quadratic-reciprocity Kronecker symbol accumulation over arbitrary odd prime or composite moduli.
   - `safe_sqisign_ibz_invmod_2e_ct` and `safe_sqisign_ibz_invmat_2e_ct` invert odd integers and 2x2 matrices modulo 2^e via fixed-schedule quadratic Hensel Newton-Raphson lifting (x' = x * (2 - a * x) mod 2^(2k)), accelerating `sign.c` 2^196 inversions by over 150x while eliminating all divisions. General mixed even moduli 2^k * M_odd (plus <= 0 and == 1 edge moduli) are unified branchlessly in `safe_sqisign_ibz_invmod_ct` via constant-time Garner CRT (`safe_sqisign_ibz_crt_ct`).
   - `safe_sqisign_ibz_xgcd_ct` recovers canonical minimal-Bezout cofactors (g, u, v) satisfying a * u + b * v = g via centered modular inversion u_min = (A')^-1 mod B' and double-width exact quotient recovery v_min = (1 - u_min * A') / B', matching Euclidean cofactor bounds across all signed and zero boundary inputs.

4. **Constant-Time Crossing-Latch `ibz_cornacchia_prime_ct`, Oversized-Prime Quaternion Rerandomizer, and Stack Zeroization**:
   - `safe_sqisign_ibz_cornacchia_prime_ct` combines SplitRank Jacobi non-residue selection, fixed-window 4-bit CIOS Montgomery modular exponentiation (`safe_sqisign_ibz_pow_mod_ct`, `safe_sqisign_ibz_sqrt_m1_mod_ct`), and a fixed-bound masked crossing-latch 2D reduction maintaining u * cv + v * cu == p until v <= floor(sqrt(p)). Because Fermat's two-square decomposition x^2 + y^2 = p with 0 <= x <= y is unique for every prime p == 1 (mod 4) (and p = 2), outputs match upstream KATs bit-for-bit.
   - `safe_sqisign_coprime_rerand_ct` applies oversized-prime multiplicative unit closure using built-in 16-entry maximal-order O0 quaternion generator tables for p324_3, p500_27, and p664_17 whose reduced norms q_i are certified primes strictly exceeding N_max (581–583-bit, 761–762-bit, and 924–925-bit reduced norms respectively). Three register-masked linear table scans and two modular quaternion multiplications produce a rerandomizer satisfying gcd(Nrd(gamma), N) == 1 in a single constant-time pass with 0 GCD calls and 0 rejections.
   - All temporary multi-limb buffers and quaternion workspace structures are scrubbed before return via DSE-resistant `safe_pqc_zeroize`.

---

### KAT Parity & Microbenchmarks

#### 1. KAT and Boundary Verification Parity

- **Bit-Exact Drop-In Replacements (100% Upstream KAT Parity)**:
  - `safe_sqisign_ibz_divmod_ct`, `safe_sqisign_ibz_floored_divmod_ct`, `safe_sqisign_ibz_mod_ct`, `safe_sqisign_ibz_mod_ui_ct`, and `safe_sqisign_ibz_rounded_div_ct` (verified across all 28 upstream signed rounding vectors, exact .5 ties toward zero, power-of-two boundaries, and 500 randomized multi-limb signed pairs).
  - `safe_sqisign_ibz_sqrt_floor_ct` and `safe_sqisign_quat_lattice_bound_parallelogram_ct` (verified s^2 <= a < (s + 1)^2 across 0, 1, 2^(64k) - 1, 2^(64k), negative inputs, and full-scale p324_3 4D dual Gram lattices).
  - `safe_sqisign_ibz_gcd_ct`, `safe_sqisign_ibz_xgcd_ct`, `safe_sqisign_ibz_invmod_ct`, `safe_sqisign_ibz_invmod_2e_ct`, `safe_sqisign_ibz_invmat_2e_ct`, `safe_sqisign_ibz_crt_ct`, and `safe_sqisign_ibz_legendre_ct` (verified Bezout identities, canonical cofactor bounds, quadratic reciprocity on odd prime and composite moduli, and mixed even moduli).
  - `safe_sqisign_ibz_cornacchia_prime_ct` (verified 100% bit-exact 0 <= x <= y decompositions on p in {1, 2, 5, 13, 17, 29, 97, 65537}, p == 3 (mod 4) and composite rejections, and live Round-3 KAT primes extracted at 248, 260, 342, and 519 bits).
- **Mode-Gated Zero-Rejection Rerandomization**:
  - `safe_sqisign_coprime_rerand_ct` replaces the secret-norm gcd == 1 rejection sampler in hardened constant-time signing mode (verified gcd(Nrd(gamma), N) == 1 across 1,000 odd composite norms packed with small prime factors 3 * 5 * 7 * 11 * 13 * 17), while deterministic NIST KAT replay retains the upstream PRNG draw sequence.

#### 2. Head-to-Head Microbenchmarks (p324_3, `IBZ_NLIMBS = 30`)

Measured single-core latency comparing upstream division/variable-time routines against `safe_sqisign_*` constant-time zero-division replacements (Speedup = Upstream / Safe-PQC; values > 1.00x indicate Safe-PQC is faster in addition to eliminating all divisions and timing leaks):

| Operation (p324_3, `IBZ_NLIMBS = 30`) | x86-64 Upstream | x86-64 Safe-PQC | x86-64 Speedup | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC | ARM64 Speedup | DIV Instructions |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `ibz_divmod_ct` (650b / 326b) | 159 ns | 12,014 ns | 0.01x | 271 ns | 12,143 ns | 0.02x | 95 -> **0** |
| SplitRank sieve + Jacobi scan (342b) | 742 ns | 3,958 ns | 0.19x | 2,917 ns | 4,256 ns | 0.69x | 171 -> **0** |
| `ibz_sqrt_floor_ct` (650b) | 2,396 ns | 6,299 ns | 0.38x | 3,261 ns | 8,530 ns | 0.38x | Newton+FPU -> **0** |
| `ibz_invmod_2e_ct` (mod 2^196 Hensel) | 67,775 ns | **373 ns** | **181.70x** | 74,758 ns | **495 ns** | **151.03x** | Lehmer DIV -> **0** |
| `ibz_invmod_ct` (326b odd, BY-62 divsteps) | 95,149 ns | **27,171 ns** | **3.50x** | 103,794 ns | **30,009 ns** | **3.46x** | Lehmer DIV -> **0** |
| `ibz_xgcd_ct` (326b minimal-Bezout) | 96,120 ns | **56,485 ns** | **1.70x** | 104,965 ns | **62,454 ns** | **1.68x** | Lehmer DIV -> **0** |
| `ibz_cornacchia_prime_ct` (342b KAT prime) | 123,984 ns | 169,425 ns | 0.73x | 164,495 ns | 184,346 ns | 0.89x | Sieve+HGCD -> **0** |
| `coprime_rerand_ct` (196b, oversized-prime closure) | 266,739 ns | **81,620 ns** | **3.27x** | 289,239 ns | **80,863 ns** | **3.58x** | ~3.85x GCD -> **0** |

*(x86-64 host: 11th Gen Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3`. ARM64 host: AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native -march=armv8-a+crypto`. Disassembly audit across x86_64, i386, aarch64, riscv64, Big-Endian s390x, and 32-bit Big-Endian mips at `-O0`, `-Os`, `-O2`, and `-O3` confirms 0 hardware division/remainder instructions, 0 floating-point instructions, and 0 libgcc division relocations in `safe_sqisign.o`.)*

#### 3. Standalone Build, Verification, and Benchmark Commands

```sh
cc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -I../include \
    safe_sqisign.c test_sqisign.c \
    ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o /tmp/test_sqisign && /tmp/test_sqisign

cc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -I../include \
    safe_sqisign.c bench_sqisign.c \
    ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o /tmp/bench_sqisign && /tmp/bench_sqisign
```
