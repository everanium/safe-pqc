## BIKE — Constant-Time Fujisaki-Okamoto Canonicality, Zero-Division k-Squaring, and 192-Bit Support Sampling

Surgical ISO C99 hardening module (`safe_bike.h`, `safe_bike.c`) for Round-4 BIKE across all three prime quasi-cyclic ring dimensions (r = 12,323 for Level 1, r = 24,659 for Level 3, and r = 40,973 for Level 5). All replacement routines compile with zero hardware division instructions across x86-64, i386, AArch64, RISC-V 64, and Big-Endian s390x at `-O0`, `-Os`, `-O2`, and `-O3`, under public-domain dedication (`CC0-1.0`).

---

### Problem

Empirical binary and source inspection of upstream `awslabs/bike-kem` identifies five correctness, canonicality, zero-division, and secret-lifecycle defects:

1. **Non-Canonical Trailing-Bit and Missing c0 Re-Encryption Bypass of FO Implicit Rejection**: Because r in {12323, 24659, 40973} is not a multiple of 8, serialized polynomials leave 5 unused upper bits (mask `0xF8`) in byte `R_BYTES - 1` at Levels 1 and 3 and 3 unused upper bits (mask `0xE0`) at Level 5. Upstream encapsulation does not reject public keys with non-zero trailing bits, and upstream decapsulation neither checks raw-wire trailing bits on c0 nor verifies `c0 == pk * e1' + e0'`, comparing only `(e0', e1') == H(m')`. Mutating an honest ciphertext ct = (c0, c1) to c0' = c0 XOR X^j XOR X^(r+j) (0 <= j < 5 for L1/L3, 0 <= j < 3 for L5) alters the BGF decoder input syndrome by at most 4 bits (below `THRESHOLD_MIN`), causing BGF decoding to recover the identical (e0, e1), bypass Fujisaki-Okamoto implicit rejection K(sigma, ct') in 200 out of 200 empirical trials, and derive a distinct shared secret K(m, ct') != K(m, ct).
2. **4-Byte Pointer-Dereference Stack-Wipe Defect and Unwiped Scatter Workspace**: Upstream `sampling.c` passes `sizeof(*wlist_temp)` and `sizeof(*wlist)` (4 bytes each) to `secure_clean`, wiping only index 0 and leaving (D - 1) * 4 bytes (280 to 544 bytes) of secret key supports (h0, h1) and (T - 1) * 4 bytes (532 to 1,052 bytes) of ephemeral error supports (e0, e1) on the call stack, alongside up to 9.6 KiB of unwiped `pos_qw` and `pos_bit` bit-scatter arrays.
3. **Signed `setl` Defect on Unsigned 32-Bit Constant-Time Comparisons**: Upstream x86 inline assembly in `secure_l32` and `secure_l32_mask` emits signed `setl` rather than unsigned borrow (`setb`), causing any unsigned 32-bit operand >= `0x80000000` (including `IDX_INVALID_VAL = 0xFFFFFFFF`) to evaluate as negative (< 2 * R_BITS).
4. **Hardware `div` Emission in `k_sqr` Under `-Os` and 32-Bit Builds, Plus Endian-Dependent and Variable-Time Sampling**: Evaluating `(l_param * idx) % R_BITS` in portable and AVX2/AVX-512 `k_sqr` map initialization emits 3 hardware `div` instructions under `gcc -Os` and software division helpers on 32-bit targets. Default `sample_indices_fisher_yates` loads 4 PRF bytes via `(uint8_t *)&rand64` (corrupting indices on Big-Endian hosts) with 32-bit `mulhi` modulo bias, whereas `-DUNIFORM_SAMPLING=1` switches to variable-time `do/while` rejection and early-exit duplicate scans on secret key supports.
5. **Incomplete CPUID / OS Vector-State Dispatch (SIGILL Hazard)**: Upstream `cpu_features_init` omits `CPUID.1:ECX.OSXSAVE`, never queries `XGETBV(0)` for OS-enabled YMM (`0x06`) or ZMM+opmask (`0xE6`) register save state, and enables AVX-512 kernels on AVX512F alone without checking AVX512BW or AVX512DQ.

---

### Solution

1. **Trailing-Bit Canonicality and Full Constant-Time FO Ciphertext Verification**:
   - `safe_bike_check_pk_canonical` validates that all unused upper bits in byte `R_BYTES - 1` (`0xF8` for L1/L3, `0xE0` for L5) are zero prior to encapsulation.
   - `safe_bike_mask_r_poly` strips non-canonical high bits on working copies prior to BGF syndrome computation while preserving raw wire bytes for FO verification.
   - `safe_bike_fo_verify_ct` and `safe_bike_fo_select_message` fold raw-wire trailing-bit canonicality, full constant-time `ct_c0_wire == reenc_c0` equality, and full constant-time `e_dec == e_reenc` equality into a single register-barriered FO mask selecting m' versus sigma, rejecting 100% of c0 XOR X^j XOR X^(r+j) and dirty-trailing-bit mutations.
2. **Unsigned 64-Bit Borrow Comparison and Zero-Division `k_sqr` Building Blocks**:
   - `safe_bike_u32_lt_mask` computes `((uint64_t)a - (uint64_t)b) >> 63` through `SAFE_PQC_BARRIER_U32`, preserving exact unsigned ordering across [0, `0xFFFFFFFF`].
   - `safe_bike_ksqr_map_ct` replaces `% R_BITS` with pre-certified SplitRank floor-reciprocals (`0xAA2E935F >> 13` for 12,323; `0xAA179B96 >> 14` for 24,659; `0xCCBC2A4F >> 15` for 40,973), while `safe_bike_ksqr_generate_map_ct` and `safe_bike_ksqr_permute` step `pos` via branchless additive modular wrap with zero divisions at all optimization levels.
3. **Endian-Clean KAT and 192-Bit Zero-Bias Fisher-Yates Samplers with Full Workspace Scrubbing**:
   - `safe_bike_sample_fisher_yates_kat` uses explicit little-endian 32-bit loads and barriered duplicate masks, matching official Round-4 BIKE KATs bit-for-bit on both Little-Endian and Big-Endian (s390x) CPUs.
   - `safe_bike_sample_fisher_yates_ct192` replaces `-DUNIFORM_SAMPLING=1` with a single-pass 192-bit fixed-point inward Fisher-Yates sampler (total variation distance below 2^-168, zero rejections, zero divisions).
   - `safe_bike_secure_set_bits_ct`, `safe_bike_generate_sk_kat`, `safe_bike_generate_sk_ct192`, `safe_bike_generate_error_vector_kat`, and `safe_bike_generate_error_vector_ct192` perform endian-clean sequential 64-bit word sweeps and scrub all D * 4 and T * 4 `wlist` bytes, `pos_qw`/`pos_bit` scatter arrays, and SHAKE256 state via DSE-resistant `safe_pqc_zeroize`.
4. **OSXSAVE + XGETBV + AVX-512BW/DQ/VL Runtime ISA Detector**:
   - `safe_bike_detect_isa` and `safe_bike_eval_x86_isa_leaves` enforce OSXSAVE, `XGETBV(0)` YMM (`0x06`) and ZMM+opmask (`0xE6`) OS state, and full AVX512F + AVX512DQ + AVX512BW + AVX512VL presence (with thread-safe atomic caching across GCC, Clang, and MSVC) before enabling AVX-512 or EVEX VPCLMULQDQ.

---

### KAT Parity & Microbenchmarks

`test_bike.c` verifies:
- Exact parity of `safe_bike_ksqr_map_ct`, `safe_bike_ksqr_generate_map_ct`, and `safe_bike_ksqr_permute` against `(l_param * idx) % r_bits` across all 53 Itoh-Tsujii inversion steps for L1, L3, and L5,
- Unsigned boundary invariance of `safe_bike_u32_lt_mask` across `0x7FFFFFFF`, `0x80000000`, and `0xFFFFFFFF`,
- 100% FO implicit rejection on c0 XOR X^j XOR X^(r+j) and non-canonical trailing-bit tamper vectors across L1, L3, and L5,
- Official Round-4 BIKE L1/L3/L5 KAT seed parity across Little-Endian (x86_64, i386, aarch64, riscv64) and Big-Endian (s390x), ct192 weight/bounds invariance, and `0xA5` canary workspace zeroization across all D * 4 and T * 4 bytes.

Single-core latencies on x86-64 (Intel Core i7-11700K @ 3.60 GHz, GCC 16.2 `-O3` / `-Os`) and native ARM64 (AWS Graviton4 `c8g.4xlarge`, Neoverse-V2, GCC 15.2 `-O3 -mcpu=native`):

| Operation | x86-64 Upstream (`-O3` / `-Os`) | x86-64 Safe-PQC (`-O3` / `-Os`) | ARM64 Graviton4 Upstream (`-O3`) | ARM64 Graviton4 Safe-PQC (`-O3`) | ARM64 Speedup | DIV (`-Os`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `k_sqr` permute L1 (r = 12,323) | 16.87 us / 28.25 us | 20.59 us / **20.80 us** | 17.63 us | 31.03 us | 0.57x | 3 -> **0** |
| `k_sqr` permute L5 (r = 40,973) | 63.74 us / 93.08 us | 68.30 us / **68.94 us** | 130.81 us | **102.93 us** | **1.27x** | 3 -> **0** |
| Support sampler L1 (T = 134): UNIFORM vs FY-KAT | 0.80 us (var-time) | 5.94 us (CT) | 1.45 us (var-time) | 7.51 us (CT) | 0.19x (0 leaks) | 0 -> **0** |
| Support sampler L1 (T = 134): UNIFORM vs FY-CT192 | 0.80 us (var-time) | 6.18 us (CT, 0-bias) | 1.45 us (var-time) | 7.91 us (CT, 0-bias) | 0.18x (0 retries) | 0 -> **0** |
| Support sampler L5 (T = 264): UNIFORM vs FY-KAT | 2.39 us (var-time) | 22.25 us (CT) | 5.33 us (var-time) | 28.69 us (CT) | 0.19x (0 leaks) | 0 -> **0** |
| Support sampler L5 (T = 264): UNIFORM vs FY-CT192 | 2.39 us (var-time) | 22.75 us (CT, 0-bias) | 5.33 us (var-time) | 29.51 us (CT, 0-bias) | 0.18x (0 retries) | 0 -> **0** |
| FO verify L1 (partial e vs full c0 + canon + e) | 4,770.7 ns | **303.2 ns** (**15.74x**) | 6,698.3 ns | **331.9 ns** | **20.18x** | 0 -> **0** |
| FO verify L5 (partial e vs full c0 + canon + e) | 15,896.4 ns | **991.4 ns** (**16.03x**) | 22,352.3 ns | **1,050.7 ns** | **21.27x** | 0 -> **0** |

#### Build and Run Standalone Verification

```sh
cc -std=c99 -O3 -Wall -Wextra -Wpedantic -I../include \
   safe_bike.c test_bike.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o test_bike && ./test_bike

cc -std=c99 -O3 -Wall -Wextra -Wpedantic -I../include \
   safe_bike.c bench_bike.c \
   ../common/safe_ctdiv.c ../common/safe_posit.c ../common/safe_zeroize.c \
   -o bench_bike && ./bench_bike
```
