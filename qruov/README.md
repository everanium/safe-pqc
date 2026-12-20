## QR-UOV — Constant-Time Zero-DIV Prime-Field Arithmetic, Stream-Compaction Sampling, and Flat-Matrix LU Solver

Surgical C99 (+ guarded AVX2 and ARM64 NEON SIMD) hardening module for QR-UOV (NIST PQC Onramp Round 3) over the Mersenne prime fields GF(7), GF(31), and GF(127).

### Problem

1. **ARM64 and Size-Optimized Hardware Divisions on Secret State (123–319 UDIV Instructions)**: Upstream `src/gf.h`, `src/fql.h`, `src/linsys.c`, and `src/avx2/qruov.c` reduce sums and products via C `% QRUOV_q`. Under GCC `-O3` on ARM64 (`aarch64-linux-gnu-gcc`), the AArch64 cost model lowers 32-bit `% 7`, `% 31`, and `% 127` to 123–319 variable-latency hardware UDIV instructions across secret key (`sd`), secret vinegar (`y`), and secret Gaussian elimination paths (and emits hardware DIV instructions on x86-64 under `-Os`). Simultaneously, `gf_inv` indexes a 256-byte static RAM table (`gf_inv_table[a]`) directly by secret Gaussian pivots across all upstream tiers (ref, opt, avx2).
2. **Secret-Dependent Rejection Sampling and 2 MiB DRAM Lookup Tables**: The reference and scalar-optimized tiers branch directly on secret SHAKE256/AES-CTR bytes (`if (*dst == QRUOV_q)`) during `sd`, `y`, and `free_oil` sampling. The AVX2 tier replaces scalar branches with two 1 MiB global lookup tables (`qruov_avx2_bextmask[65536][16]` and `qruov_avx2_bdepmask[65536][16]`, spanning 32,768 cache lines), indexes them by the secret 16-bit rejection mask, advances pointers by secret `__builtin_popcount(mask)` across cache-line boundaries, and leaves the compressed `tmp[]` stack VLA uncleansed on return.
3. **Branching Pointer-Swapping LU Solver, Rank-Deficiency Leakage, and Short-Circuit Unpacking**: Upstream `src/linsys.c` scans for pivots via `while (EQN(echelon, j, c) == 0)`, permutes an array of row pointers (`row_swap(echelon->eqn, i, j)`) producing secret-dependent row memory addresses, branches on free-variable column indices (`col == echelon->index[pivot_idx]`), and leaks exact rank deficiency m - rank (0 <= m - rank <= delta, with delta in {2, 3, 4}) through both variable-trip consistency loops and an average of q^(m - rank) salt-retry iterations. In addition, `load_fq_checked` validates element range via early-exit `memchr`.

### Solution

1. **Block 1 — Zero-DIV Mersenne Fold Reduction and Fermat / Register-Permute Inversion (`safe_qruov_gf_reduce_*`, `safe_qruov_gf_inv_*`, `safe_qruov_gf_inv_batch`)**:
   - Replaces every `% 7`, `% 31`, and `% 127` reduction over the full 32-bit unsigned domain [0, `UINT32_MAX`] (and 16-bit SIMD lanes [0, 32767]) with constant-time branchless Mersenne shift-and-fold identities ending in `((x + ((x + 1) >> k)) & q)`, compiling to 0 DIV/IDIV/UDIV/SDIV instructions at `-O0`, `-Os`, `-O2`, and `-O3` across x86_64, aarch64, i386, riscv64, and Big-Endian s390x.
   - Retires `gf_inv_table[256]` via short constant-time Fermat addition chains (a^5 in 3 multiplications for GF(7), a^29 in 7 multiplications for GF(31), a^125 in 9 multiplications for GF(127), mapping 0 -> 0) paired with vectorized register-only VPSHUFB (AVX2) and VQTBL1Q/VQTBL2Q/VQTBL4Q (ARM64 NEON) batch inversion.
2. **Block 2 — Constant-Time O(N log N) Stream-Compaction and 128-Bit SplitRank Samplers (`safe_qruov_sample_fq_ct`, `safe_qruov_sample_fq_splitrank_ct`)**:
   - `safe_qruov_sample_fq_ct` preserves 100% bit-for-bit Round-3 KAT stream compatibility with `fastop_rejection_sample` (keeping valid head slots in [0, length) in place and substituting rejected == q slots in order from compacted valid tail elements in [length, tau), zero-filling upon tail exhaustion) using a 3-pass collision-free power-of-two compaction-expansion network (p_r = r + 2^s * floor(d_r / 2^s)). All memory addresses and loop bounds depend strictly on public (tau, length), retiring the 2 MiB DRAM tables and scrubbing all workspace buffers via `safe_pqc_zeroize` (using heap allocation above `SAFE_QRUOV_SAMPLE_FAST` to stay well inside constrained thread stacks).
   - `safe_qruov_sample_fq_splitrank_ct` provides an optional zero-rejection sampler mapping 128-bit little-endian random blocks U to floor((U * q) / 2^128) in [0, q - 1] with per-draw statistical distance below 2^-123 from uniform and 0 divisions.
3. **Block 3 — Flat-Matrix Branchless LU / Echelon Solver and Canonicality Gates (`safe_qruov_linsys_solve_ct`, `safe_qruov_load_fq_checked_ct`, `safe_qruov_canonicalize_s_ct`)**:
   - Eliminates row-pointer indirection by storing the m x m working matrix flat inside `safe_qruov_echelon_t`. Latches the canonical first non-zero pivot row r >= rank via `first_nz = nz & ~found`, performs masked 2-row swaps and unconditional SIMD row elimination across all m rows, packs lower-triangular L columns via constant-time log-depth compaction, evaluates rank-deficiency consistency checks over fixed delta slots without early exit, and assigns free variables in descending column order matching upstream `src/linsys.c` bit-for-bit across full-rank and rank-deficient (m - delta <= rank <= m) systems.
   - Supports an opt-in `strict_full_rank` flag requiring rank == m to close the q^(m - rank) salt-retry side channel, zeroes output buffers on any rank or consistency failure, and replaces `memchr` unpacking with full-scan `safe_qruov_check_fq_canonical_ct` + trailing-bit verification.

### KAT Parity & Microbenchmarks

Exhaustively verified across [0, 65535] and `UINT32_MAX` boundaries for GF(7), GF(31), and GF(127), bit-for-bit parity against upstream `fastop_rejection_sample` (including head/tail exhaustion boundaries), bit-for-bit parity against upstream `linsys.c` across full-rank (rank == m), consistent and inconsistent rank-deficient (rank == m - 1 .. m - delta), and rejected (rank < m - delta) systems, and cross-architecture execution under ASan + UBSan, Valgrind, and QEMU (i386, s390x Big-Endian, riscv64, aarch64).

Single-core head-to-head latency on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3 -mavx2 -mno-avx512f`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`; 0 hardware DIV/UDIV instructions and 0 EVEX bytes):

| Block / Operation | x86-64 Upstream | x86-64 Safe-PQC | x86-64 Speedup | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC | ARM64 Speedup | ARM64 `-O3` UDIVs |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| GF(7) reduce + inverse batch (N = 1024) | 1,111.3 ns | **398.5 ns** | **2.79x** | 2,850.9 ns | **724.1 ns** | **3.94x** | 251–269 -> **0** |
| GF(31) reduce + inverse batch (N = 1024) | 1,158.7 ns | **426.6 ns** | **2.72x** | 2,555.7 ns | **659.0 ns** | **3.88x** | 150–255 -> **0** |
| GF(127) reduce + inverse batch (N = 1024) | 1,142.9 ns | **635.7 ns** | **1.80x** | 2,500.5 ns | **616.0 ns** | **4.06x** | 123–319 -> **0** |
| Sample GF(127) 128-bit SplitRank (v = 156, 0-rej) | 49.1 ns (branching) | **199.9 ns** (CT, 0 LUT) | 0.25x | 70.9 ns (branching) | **187.0 ns** (CT, 0 LUT) | 0.38x | — -> **0** |
| Sample GF(127) KAT-exact (tau = 192, v = 156) | 49.1 ns (branching / 2 MiB LUT) | **1,068.1 ns** (CT, 0 LUT) | 0.05x | 70.9 ns (branching) | **1,481.7 ns** (CT, 0 LUT) | 0.05x | — -> **0** |
| LU Solve 54 x 54 GF(127) (1q127L3) | 29.53 us (branching ptr-swap) | **146.65 us** (full-sweep CT) | 0.20x | 34.07 us (branching ptr-swap) | **135.94 us** (full-sweep CT) | 0.25x | 27 -> **0** |

Build and run standalone verification and microbenchmarks:

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_qruov.c test_qruov.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o test_qruov && ./test_qruov

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -mavx2 -mno-avx512f -I../include \
   safe_qruov.c bench_qruov.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o bench_qruov && ./bench_qruov
```
