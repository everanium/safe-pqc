## FAEST — Division-Free AES/Rijndael Key Schedule, Witness Extension, and BAVC Tree Index Decomposition

Portable ISO C99 constant-time and zero-division building blocks for the FAEST post-quantum signature scheme across all 12 parameter sets and all 6 one-way function (OWF) configurations (AES-128, AES-128-EM, AES-192, Rijndael-192-EM, AES-256, and Rijndael-256-EM).

### Problem

1. **Secret-Path Hardware Division Instructions in Key Expansion and Witness Extension**: The reference key expansion routine evaluates runtime `/` and `%` operators by `block_words` and `key_words` in {4, 6, 8}, emitting 5 hardware division instructions on the secret OWF signing key path, while witness extension emits an additional hardware division for `(lambda + blocksize - 1) / blocksize` and 6 hardware divisions across prover and verifier ShiftRows routines (`(c + r) % Nst` and `(c + Nst - r) % Nst` for `Nst` in {4, 6, 8}).
2. **Runtime Divisions in BAVC Subtree Key Reconstruction**: Subtree leaf index inversion evaluates runtime divisions and remainders by `tau` and `tau1` on every reconstructed leaf across all 12 parameter sets, breaking zero-division binary verification gates.
3. **Residual Intermediate Witness State on Stack**: Witness generation expands AES and Rijndael round keys and computes multi-round intermediate state words on the stack without scrubbing all intermediate state and block buffers prior to return.

### Solution

1. **Division-Free Key Schedule, ShiftRows Indexing, and Algebraic GF(2^8) Witness Extension**: `safe_faest_expand_key_ct` and `safe_faest_extend_witness_ct` replace all `/` and `%` index operations over {4, 6, 8} with bit shifts, masks, exact SplitRank floor-reciprocal multiplication (`(k * 0xAAAAAAAB) >> 34` for divisor 6), and branchless `safe_pqc_step_linear32` cyclic state counters. The S-box is evaluated algebraically over GF(2^8) via Fermat inversion (`x^254` followed by the AES affine transform) with zero memory lookup tables, while `safe_faest_shiftrows_idx_ct` and `safe_faest_inv_shiftrows_idx_ct` compute forward and inverse ShiftRows offsets via branchless conditional subtraction.
2. **Certified SplitRank Floor Reciprocals for BAVC Tree Decomposition**: `safe_faest_bavc_init` and `safe_faest_bavc_decompose_ct` precompute single-correction 32-bit floor reciprocals for `(tau, tau1)` (handling both `tau1 = 0` and `tau1 = 1` boundary parameter sets without branches), decomposing leaf indices into `(i, j)` coordinates with zero hardware division instructions.
3. **DSE-Resistant Round-Key and State Scrubbing**: `safe_faest_extend_witness_ct` and `safe_faest_encrypt_block_ct` unconditionally scrub expanded round keys, intermediate cipher state arrays, and ShiftRows scratch words via `safe_pqc_zeroize` before returning.

### KAT Parity & Microbenchmarks

Bit-for-bit KAT parity is verified against FIPS 197 AES-128/192/256 test vectors and the upstream FAEST reference implementation across all 6 OWF configurations and all 12 parameter sets (including the `0x00 -> 0x63` algebraic S-box boundary), alongside exhaustive verification of ShiftRows index mappings for `Nst` in {4, 6, 8} and `safe_faest_bavc_decompose_ct` over `[0, 65535]` across all 12 `(tau, tau1)` parameter pairs. Disassembly inspection across x86_64, i386, s390x (Big-Endian), riscv64, and aarch64 at `-O0`, `-Os`, `-O2`, and `-O3` confirms **0 hardware division instructions**.

Single-core latency in nanoseconds per call on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`):

| Building Block | x86-64 Upstream (ns) | x86-64 Safe-PQC (ns) | x86-64 Ratio | ARM64 Graviton4 Upstream (ns) | ARM64 Graviton4 Safe-PQC (ns) | ARM64 Ratio | Hardware DIVs |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **expand_key (AES-128, 4x4)** | 2,631.9 | **2,642.4** | 1.00x | 2,867.2 | **2,807.3** | **1.02x** | **5 -> 0** |
| **expand_key (AES-192, 6x4)** | 2,201.4 | **2,117.2** | **1.04x** | 2,426.0 | **2,326.8** | **1.04x** | **5 -> 0** |
| **expand_key (AES-256, 8x4)** | 3,412.7 | **3,359.8** | **1.02x** | 3,730.2 | **3,652.0** | **1.02x** | **5 -> 0** |
| **expand_key (Rijndael-256, 8x8)** | 7,314.2 | **7,168.4** | **1.02x** | 8,014.9 | **7,832.8** | **1.02x** | **5 -> 0** |
| **extend_witness (FAEST-128s)** | 11,528.9 | **11,555.6** | 1.00x | 12,455.1 | **12,403.0** | 1.00x | **6 -> 0** |
| **extend_witness (FAEST-192s)** | 23,916.8 | **24,118.7** | 0.99x | 25,830.4 | **25,766.6** | 1.00x | **6 -> 0** |
| **extend_witness (FAEST-256s)** | 30,251.6 | **29,751.8** | **1.02x** | 31,380.4 | **31,336.3** | 1.00x | **6 -> 0** |
| **extend_witness (FAEST-EM-256s)** | 32,738.4 | **32,841.2** | 1.00x | 35,310.2 | **35,189.9** | 1.00x | **6 -> 0** |
| **bavc_decompose (FAEST-256s, per leaf)** | 1.92 | **7.14** | 0.27x | 2.64 | **7.63** | 0.35x | **2 -> 0** |

Build and verification commands:

```sh
cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   test_faest.c safe_faest.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/test_faest && /tmp/test_faest

cc -std=c99 -Wall -Wextra -Werror -O3 -I../include \
   bench_faest.c safe_faest.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o /tmp/bench_faest && /tmp/bench_faest
```
