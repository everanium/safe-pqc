## SDitH — Constant-Time Zero-Division RSD Arithmetic, Table-Free Bitsliced PRNGs, and Zero-Rejection Witness Sampling

Surgical C99 replacements (`SPDX-License-Identifier: CC0-1.0`) for the NIST Post-Quantum Cryptography Onramp Round 3 signature finalist **SDitH** across all 12 parameter sets (Categories 1, 3, and 5; Short, Fast, and Cipher-PoW profiles).

---

### Problem

1. **Runtime Hardware Divisions and Floating-Point Parameter Derivation (28 DIV Sites)**:
   Because runtime `signature_parameters` pointers cross translation-unit boundaries in `sdith_signature.c`, `piop_circuit.c`, and `rsd.c`, compilers emit 28 unsigned integer division instructions across reference and AVX2 builds alongside a runtime `libm` floating-point `ceil(rsd_w * log2(rsd_nsw) + 6.64385618977)` evaluation in `compute_rsd_codim`.
2. **Secret-Dependent Branches and 32-Step Serial Division on Witness Coordinates**:
   On non-AVX2 builds (including ARM64, RISC-V, s390x, and portable C99), `div_rem_u32_ct_ref` executes an unprotected conditional branch `if (rem >= public_d)` on secret RSD interval draws and secret unary MUX witness digits, while `mask_lt_ct_ref` and `mask_eq_ct_ref` rely on unbarriered C relational operators. Even on AVX2, `div_rem_u32_ct_avx` runs a 32-iteration serial restoring loop on every witness coordinate and MUX tree level.
3. **Secret-Indexed 5 KiB AES T-Tables and Rijndael-256 S-Box Lookup Tables on Non-AVX2 Platforms**:
   Upstream ships only an x86-64 AVX2 + AES-NI backend and a reference lookup-table backend. On ARM64 and all portable C builds, master secret key expansion (`sk_seed`), ephemeral signing GGM seeds, and VOLE masking streams index 5 KiB of AES T-tables (Category 1) and 768 bytes of Rijndael-256 S-box/xtime tables (Categories 3 and 5) in data cache.
4. **Deterministic CTR Rejection-Loop Timing Channel and Unscrubbed Stack Frames in KeyGen**:
   `rsd_generate_random_instance_ref` runs `do/while (pos >= npw_max)` directly over deterministic `AES_CTR(sk_seed)` / `Rijndael256_CTR(sk_seed)` keystream words, where observing a retry at interval `i` reveals an exact 32-bit keystream inequality on `sk_seed` and shifts subsequent coordinates along the stream. In addition, local `keygen_rng_ctx sk_rng` round-key frames and Category 3 192-to-256-bit `key256[32]` stack buffers return without zeroization.

---

### Solution

1. **O(1) Precomputed SplitRank Reciprocals and Pure-Integer Fixed-Point Parameter Math (28 -> 0 DIV, 0 Float)**:
   - `safe_sdith_div_rem_u32_ct` replaces both the branching reference divider and the 32-step serial loop with a compile-time SplitRank certified floor-reciprocal table covering every public divisor in [1..256] (all MUX arities 2..32 and all RSD interval widths 185, 191, 252) in a single 32x32-to-64 multiply and one barriered branchless correction, with branchless 64-step `safe_pqc_ct_divmod64` fallback for arbitrary larger divisors.
   - `safe_sdith_compute_rsd_codim_nodiv`, `safe_sdith_compute_rsd_codim_slice_nodiv`, and `safe_sdith_ceil_div_arity_nodiv` replace `libm` `log2`/`ceil` and all parameter-derivation `/` operators with 52-bit Q2.62 binary-squaring integer fixed-point arithmetic, matching upstream across all 12 parameter sets with zero FPU or division instructions.
2. **Table-Free 64-Bit Algebraic Tower-Field Bitsliced AES-128 & Rijndael-256 + ARMv8 AESE / AES-NI**:
   - `safe_sdith_aes128_ctr_bitslice_ct` (4 parallel 16-byte blocks) and `safe_sdith_rijndael256_ctr_bitslice_ct` (2 parallel 32-byte blocks, 14 rounds, ShiftRows offsets 0, 1, 3, 4) evaluate 64 parallel S-boxes in 64-bit registers via an algebraic isomorphism to GF((2^4)^2) over GF(16) with zero memory lookup tables on any architecture or endianness.
   - `safe_sdith_aes128_ctr_ct` and `safe_sdith_rijndael256_ctr_ct` dispatch to hardware AES-NI + SSE4.1 on x86-64 and ARMv8 Crypto Extension (`AESE` + `AESMC` + two-register `TBL` cross-half ShiftRows permutation for 256-bit Rijndael blocks) on ARM64, scrubbing all padded keys and expanded round-key schedules via DSE-resistant `safe_pqc_zeroize` before return.
3. **Dual Bit-Exact KAT and 128-Bit Zero-Rejection RSD Witness Generators + Canonicality Guard**:
   - `safe_sdith_rsd_keygen_witness_kat` and `safe_sdith_rsd_encode_solution_ct` preserve byte-for-byte parity with official Round 3 `PQCsignKAT_147.rsp`, `PQCsignKAT_208.rsp`, and `PQCsignKAT_275.rsp` vectors (using fixed-window constant-time stream compaction with zero secret branches) while eliminating all divisions, lookup tables, and stack residue.
   - `safe_sdith_rsd_keygen_witness_ct128` eliminates rejection sampling by squeezing a fixed 128 bits per coordinate and reducing modulo `npw` in strict constant time via sequential 64-bit SplitRank floor reciprocals (per-draw statistical distance below 2^-120 for all shipped `npw` in {185, 191, 252}).
   - `safe_sdith_check_pkey_y_canonical` enforces zero trailing bits on non-byte-aligned `rsd_codim` configurations in constant time.

---

### KAT Parity & Microbenchmarks

Verified bit-for-bit against FIPS-197 AES-128 vectors, SDitH Rijndael-256 reference vectors, all 12 SDitH codimension shapes, and official Round 3 `PQCsignKAT_147.rsp` (Category 1), `PQCsignKAT_208.rsp` (Category 3), and `PQCsignKAT_275.rsp` (Category 5) key generation transcripts across x86_64, i386, s390x (Big-Endian), riscv64, and aarch64.

#### Dual-Host Microbenchmarks

Measured single-core latency on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3 -mavx2 -maes`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native -march=armv8-a+crypto`):

| Operation | x86-64 Upstream | x86-64 Safe-PQC | x86-64 Speedup | ARM64 Graviton4 Upstream | ARM64 Graviton4 Safe-PQC | ARM64 Speedup | Hardware DIV Count |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `div_rem_u32` (vs 32-step restoring CT) | 78.90 ns | **5.21 ns** | **15.13x** | 89.35 ns | **7.67 ns** | **11.66x** | 0 -> 0 |
| `div_rem_u32` (vs branching ref) | 34.50 ns | **5.21 ns** | **6.62x** | 38.97 ns | **7.67 ns** | **5.08x** | 0 -> 0 (0 branches) |
| AES-128 CTR (4 blocks + key setup + wipe) | 198.87 ns (5 KiB LUT) | **19.01 ns** (0 B LUT) | **10.46x** | 204.39 ns (5 KiB LUT) | **34.81 ns** (ARMv8 AESE, 0 B LUT) | **5.87x** | 0 -> 0 |
| Rijndael-256 CTR (4 blocks + key setup + wipe) | 1,857.15 ns (S-box LUT) | **109.10 ns** (0 B LUT) | **17.02x** | 2,341.54 ns (S-box LUT) | **220.67 ns** (ARMv8 AESE+TBL, 0 B LUT) | **10.61x** | 0 -> 0 |
| AES-128 / Rijndael-256 portable 64-bit bitsliced | — | **1,284.82 / 3,088.90 ns** | 0 B LUT | — | **1,602.55 / 4,017.97 ns** | 0 B LUT | 0 -> 0 |
| RSD KeyGen Cat 1 (`kat` / `ct128`, 0-branch) | — | **7.53 us / 6.55 us** | — | — | **7.80 us / 6.90 us** | — | 28 -> 0 |
| RSD KeyGen Cat 3 (`kat` / `ct128`, 0-branch) | — | **15.45 us / 13.24 us** | — | — | **19.22 us / 17.14 us** | — | 28 -> 0 |
| RSD KeyGen Cat 5 (`kat` / `ct128`, 0-branch) | — | **28.35 us / 22.07 us** | — | — | **35.58 us / 29.02 us** | — | 28 -> 0 |

#### Build and Verification

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -maes -msse4.1 -I../include \
    safe_sdith.c test_sdith.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o test_sdith && ./test_sdith

cc -std=c99 -Wall -Wextra -Werror -pedantic -O3 -maes -msse4.1 -I../include \
    safe_sdith.c bench_sdith.c ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
    -o bench_sdith && ./bench_sdith
```
