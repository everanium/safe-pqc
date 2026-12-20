## SNOVA — Constant-Time Zero-DIV Odd-Prime Arithmetic, Prime-Field Gauss, Invertible Ring Latch, and Canonical GF(16) Unpacking

Surgical C99 (+ guarded AVX2 and ARM64 NEON SIMD) hardening module for SNOVA (NIST PQC Onramp Round 3) across GF(16) and all seven odd-characteristic primes q in {11, 13, 17, 19, 23, 29, 31}.

### Problem

1. **Unhardened `snova_ref.c` Fallback for All Table 6 Odd-Prime and l in {2, 3} Parameter Sets (19–54 ARM64 UDIV and 19 TINYMEM `-Os` DIV Instructions)**: While upstream SNOVA hardens the nine recommended Table 5 (q = 16, l in {4, 5}) parameter sets in OPT, AVX2, GFNI, and NEON, every Table 6 alternative set (l = 2 compact-signature sets and odd-characteristic sets over q in {11, 13, 19}, plus general q in {17, 23, 29, 31}) falls back exclusively to `snova_ref.c`. Under `aarch64-linux-gnu-gcc -O3`, `snova_ref.c` emits 19–54 variable-latency UDIV instructions on secret T12, vinegar, determinant, and signing paths, indexes RAM lookup tables (`gf_multtab`, `gf_invtab`, `gf_addtab`) by secret values, initializes global tables under an unsynchronized `first_time` flag (data race), and branches on secret rejection samples. Separately, `snova_tinymem.c` compiles to 19 DIV/IDIV instructions under `gcc -Os`.
2. **Branching Gaussian Elimination and Early-Exit M + a*S Matrix Projection**: In `snova_ref.c`, linear-system solving scans for non-zero pivots with data-dependent branches and early `break` statements, while Algorithm 6 (`be_invertible_by_add_aS`) branches on `gf_mat_det(mat) == 0` and exits early on the first scalar f1 in [1, q - 1] yielding an invertible cumulative matrix.
3. **Odd-Nibble `0xF0` Verification Divergence and `-flto` Stack Residue**: For odd element counts in GF(16), `snova_ref.c` (`expand_gf`) rejects non-zero upper padding nibbles (`byte_array[num / 2] & 0xF0`), whereas `convert_bytes_to_GF` and `get_gf` across OPT, AVX2, GFNI, NEON, MEM, and TINYMEM silently mask `& 0x0F` and ignore `0xF0`, creating a cross-tier verification split. Furthermore, `snova_tinymem.c` performs zero stack scrubbing of secret T12, whipped_F12, whipped_F21, and tri, and post-call sibling `DEFINE_CLEAR_STACK` helpers in other tiers can leave secret residues under Clang `-flto`.

### Solution

1. **Block 1 — Certified SplitRank Zero-DIV Prime Reciprocals, Register-Only Inversion, and Stream-Compaction Sampling (`safe_snova_mod_q`, `safe_snova_divmod_q64`, `safe_snova_gf_inv_batch`, `safe_snova_expand_gf_ct`, `safe_snova_sample_fq_ct`)**:
   - Replaces all `% q` and `/ q` operations across q in {11, 13, 17, 19, 23, 29, 31} (16-bit SIMD lanes, 32-bit reductions, and 64-bit base-q `compress_gf` / `expand_gf` packing words) plus TINYMEM `-Os` index divisions (`safe_snova_tri_offset`, `safe_snova_i_prime`, `safe_snova_pkx_divmod`) with certified single-correction SplitRank floor reciprocals, emitting 0 DIV/IDIV/UDIV/SDIV instructions across all architectures and optimization levels.
   - Retires `gf_multtab`, `gf_invtab`, `gf_addtab`, and the `first_time` global initialization race via stateless constant-time 5-step Fermat a^(q - 2) inversion (0 -> 0) accelerated by 32-entry register-only VPSHUFB (AVX2) and VQTBL2Q (ARM64 NEON) shuffles, paired with O(N log N) constant-time stream compaction for T12 and vinegar rejection sampling.
2. **Block 2 — Constant-Time Prime-Field Gaussian Elimination and Fixed-Sweep Algorithm 6 Latch (`safe_snova_gauss_prime_ct`, `safe_snova_mat_det_ct`, `safe_snova_make_invertible_ct`)**:
   - `safe_snova_gauss_prime_ct` executes full-sweep barriered pivot selection (`do_swap = j_nz & ~piv_nz`), unconditional AVX2/NEON 16-bit SplitRank / GF(16)-register-shuffle row elimination, and branchless end-of-matrix singularity masking (`SAFE_SNOVA_ERR_SINGULAR`, zeroing `sol_out` on singular systems) with 100% bit-for-bit parity against `snova_ref.c` across GF(16) and all seven odd primes.
   - `safe_snova_make_invertible_ct` evaluates branchless 1x1 .. 5x5 Laplace determinants across all q - 1 cumulative steps of `snova_ref.c` (`be_invertible_by_add_aS`) without early `break`, latching the exact first invertible candidate (and preserving `orig` unchanged when det(`orig`) != 0).
3. **Block 3 — Unified Odd-Nibble `0xF0` Canonicality and `-flto`-Safe Frame Scrubbing (`safe_snova_unpack_gf16_canonical`, `safe_snova_scrub_frame`)**:
   - `safe_snova_unpack_gf16_canonical` unpacks GF(16) nibble streams endian-independently while enforcing `(bytes_in[num_gf / 2] & 0xF0) == 0` in constant time whenever `num_gf` is odd (zeroing `gf_out` and returning `SAFE_SNOVA_ERR_CANONICAL` on violation), unifying all tiers with `snova_ref.c`.
   - `safe_snova_scrub_frame` combines DSE-resistant `safe_pqc_zeroize` on live secret buffers, SIMD upper-register cleanup, and noinline stack-frame wiping (`safe_pqc_wipe_stack`) hardened against dead-store elimination and `-flto`.

### KAT Parity & Microbenchmarks

Exhaustively verified across [0, 65535], `UINT32_MAX`, and `UINT64_MAX` boundaries for all seven SNOVA primes q in {11, 13, 17, 19, 23, 29, 31} plus GF(16), bit-for-bit parity against `snova_ref.c` on full-rank and singular Gaussian systems, Algorithm 6 M + a*S projection across l in {1, 2, 3, 4, 5}, base-q `compress_gf` / `expand_gf` canonicality, odd-length GF(16) `0xF0` padding rejection, and cross-architecture execution under ASan + UBSan, Valgrind, and QEMU (i386, s390x Big-Endian, riscv64, aarch64).

Single-core head-to-head latency on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3 -mavx2 -mno-avx512f`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`; 0 hardware DIV/UDIV instructions and 0 EVEX bytes):

| Block / Operation | x86-64 Upstream | x86-64 Safe-PQC | x86-64 Speedup | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC | ARM64 Speedup | ARM64 `-O3` / `-Os` DIVs |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| GF(19) mod + inverse batch (N = 1024) | 1,127.3 ns | **277.7 ns** | **4.06x** | 2,577.1 ns | **483.6 ns** | **5.33x** | 54 -> **0** |
| GF(23) mod + inverse batch (N = 1024) | 833.3 ns | **283.5 ns** | **2.94x** | 777.4 ns | **482.7 ns** | **1.61x** | 33 -> **0** |
| Gauss 48 x 48 GF(23) (`snova_ref` vs CT) | 56.34 us (branching + LUT) | **27.71 us** (full-sweep CT) | **2.03x** | 97.26 us (branching + LUT) | **28.76 us** (full-sweep CT) | **3.38x** | 33 -> **0** |
| Gauss 48 x 48 GF(19) (`snova_ref` vs CT) | 55.84 us (branching + LUT) | **27.83 us** (full-sweep CT) | **2.01x** | 96.06 us (branching + LUT) | **30.22 us** (full-sweep CT) | **3.18x** | 54 -> **0** |
| Gauss 48 x 48 GF(16) (`snova_ref` vs CT) | 34.09 us (branching + LUT) | **46.16 us** (full-sweep CT) | 0.74x | 34.27 us (branching + LUT) | **41.67 us** (full-sweep CT) | 0.82x | 19 (`-Os`) -> **0** |
| Base-19 `expand_gf` canonical (N = 640) | 721.1 ns | **2,634.2 ns** (64-bit CT) | 0.27x | 871.8 ns | **2,802.1 ns** (64-bit CT) | 0.31x | 2 -> **0** |

Build and run standalone verification and microbenchmarks:

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_snova.c test_snova.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o test_snova && ./test_snova

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_snova.c bench_snova.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o bench_snova && ./bench_snova
```
