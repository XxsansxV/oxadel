# Oxadel Roadmap

## Completed Milestones

### Point 1 — Stabilize & Wire Up
- [x] Wire `OXADEL::oxadel`, CTest (`oxadel_abi_matrix`, `oxadel_palette`, `oxadel_fuzz_parser`), `pyproject.toml`, and GitHub/GitLab CI.
- [x] Fix OOB reads, 64-bit offset overflows, thread-safe exception propagation, codebook/palette/Anti-Rot bounds checks, and `ctypes` buffer safety.
- [x] Add 5,000-case parser mutation fuzzing under ASan/UBSan (`-Wall -Wextra -Werror`).
- [x] Add fair VCEG-M33 BD-Rate benchmark harness (`scripts/bench_bd_rate.py`) vs `libjpeg-turbo` and `cjxl -e 7`.

### Point 2 — Beat JPEG Decisively on Photos
- [x] 5-level IEEE-754 `float` CDF 9/7 lifting, continuous CSF quantization, unbiased LL + detail dead-zone, and wavelet-domain CfL.
- [x] Hybrid-uint rANS (zero clamping up to `|v| = 540,676`), Paeth `LL` DPCM, 4×4 significance skipping, varint shared codebooks.
- [x] Single-pass Parseval RGB-equivalent SSE + amortized codebook RDO, multi-`K` palette selection, and exact integer 9-3-3-1 chroma upsampling.

### Point 3 — Compete with JPEG XL, ARM64 & High-Resolution Optimization
- [x] Zero-bit causal L1 texture + `LL` Weber-Fechner luminance masking (`Q < 88`) and multithreaded SIMD (SSE2 + NEON) Edge-Preserving Loop Filter (EPF, `Q < 72`, wavelet tiles only).
- [x] 52-context rANS with causal oriented sign prediction, binary `is_last_nz`, orientation-aware 4×4 scan, context-adaptive RDOQ, and precompiled division-free encode/decode tables.
- [x] Palette Mode 4: 8-neighbor (`256`-context) JBIG-style binary range coder + 2D causal neighbor-match multi-color range coder (beats `cjxl -d 0 -e 7` by 39% on 8K `test_maze_original.png`).
- [x] Resolution-aware auto `max_tile` (`256` `< 8 MP`, `512` `>= 8 MP`), frequency-weighted chromatic CSF, exact non-overlapping 4:2:0 odd-leaf chroma ownership, and post-Phase-2 shared-codebook lossless fallback guard.
- [x] Explicit AArch64 NEON kernels (color conversion, CDF 9/7, EPF, Anti-Rot `GF(2^8)`), runtime-dispatched ARMv8/SSE4.2 hardware CRC-32C, and `-ffp-contract=off` cross-arch float determinism.
- [x] Deprecate and remove legacy WIMF v1/v2/v3 codebase and vendored Zstandard dependency — repository is now 100% pure, zero-dependency Oxadel.

---

### Point 4 — Perceptual XYB, Full C ABI, Native Packaging & x86-64 AVX2 Parity
- [x] **Perceptual color & metric expansion:** added `OXADEL_COLOR_XYB` cube-root opsin perceptual color space (`src/oxadel_color.cpp`, `src/oxadel_c.cpp`, Python API & `--color-space xyb` CLI) plus 4-scale Y-MS-SSIM tracking (`--ms-ssim`) in `scripts/bench_bd_rate.py`, cutting `landscape_2k` Y-SSIM gap vs `cjxl -e 7` to `+2.5%` at 1.5× faster decode (`kodim03` `-3.5%` SSIM).
- [x] **Complete declared C ABI surface:** implemented tile-selective `use_roi` decode (19.2× faster 1080p crop decode on 68.1 MP at 39.7 ms), progressive `target_layer` preview decode, cooperative `is_cancelled` / `on_progress` callbacks, and 16-bit HDR lossy float CDF 9/7 wavelets.
- [x] **Packaging, native CLI & conformance:** added self-contained `setup.py` CMake wheel hook bundling `liboxadel` (`py3-none-<platform>` wheels), standalone zero-dependency native C CLI (`tools/oxadel_cli.c` → `oxadel-cli` supporting 8/16-bit PGM/PPM/PAM), and deterministic conformance suite (`tests/cpp/test_oxadel_conformance.cpp`).
- [x] **Runtime-dispatched x86-64 AVX2 SIMD parity:** added CPUID + XGETBV-guarded `src/oxadel_simd_avx2.cpp` (baseline binary remains portable SSE2; strict non-FMA `-ffp-contract=off` verified bit-identical to scalar/SSE2 via `oxadel_simd_parity`): `GF(2^8)` Anti-Rot **7.2×**, YCoCg-R **6.1×**, RGB→YCbCr420 **4.6×**, YCbCr420→RGB **3.6–3.8×**, RGB EPF **3.5×**, and CDF 9/7 lifting — delivering **23–31% faster** end-to-end high-res decode (`68.1 MP` in `763 ms`, **89 MP/s**).
