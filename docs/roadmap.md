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

## Point 4 — Active Next Priorities

- [ ] **Perceptual color & metric expansion:** optional XYB opponent color space (`OXADEL_COLOR_XYB`) and Butteraugli / SSIMULACRA2 tracking to close the remaining high-res Y-SSIM gap (`+5%` to `+34%` on 6–68 MP scenery).
- [ ] **Finish C ABI features:** implement `use_roi` tile-selective decode, progressive `target_layer` preview decode, and 10/12/16-bit HDR lossy wavelets.
- [ ] **Packaging & native CLI:** bundle `liboxadel` inside Python wheels (`scikit-build-core` or CMake build hook), add a standalone zero-dependency native C CLI, and lock down cross-arch golden `.oxd` conformance vectors.
- [ ] **x86-64 AVX2 parity:** add runtime-dispatched AVX2 kernels for wavelet lifting and color conversion mirroring AArch64 NEON.
