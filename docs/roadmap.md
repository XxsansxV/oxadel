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

---

## Planned

### Point 5 — Hardening & Format Freeze (audit of 2026-12-13)

Findings from a code review plus targeted probing of the C ABI, Python API, CLI and container. Each item has the evidence it came from and a proposed fix. The sections are in priority order: fix P0 before anything ships, and finish P1 before calling the bitstream 1.0.

#### P0 — Crashes, silent data loss & broken contracts

- [ ] **`lossless=1` + `color_space=YCBCR_444` segfaults the encoder.**
  - *Evidence:* For YCbCr 4:4:4, the encoder fills only the float planes (`src/oxadel_c.cpp:405-423`). The lossless path then reads the empty `int16` planes. This crashes with SIGSEGV on any 768×512 image, at every thread count. `tests/test_abi_matrix.cpp:85` skips YCbCr + lossless as "lossy by definition", which hides the crash.
  - *Fix:* In `oxadel_encode`, reject lossless with any color space other than `AUTO`/`GRAY`/`RGB`/`YCOCG_R` (return `INVALID_ARGUMENT`), or coerce it to YCoCg-R the way XYB already is. Change the matrix test to assert the rejection instead of skipping the case. Add a debug assert that the integer planes are non-empty on the lossless path.
- [ ] **`lossless=1` + `color_space=YCBCR_420` writes a lossy file flagged as lossless.**
  - *Evidence:* The header has the lossless bit set, but the decoded pixels are off by up to 73 levels on `kodim23` and 37 on `test_synthetic_ui`.
  - *Fix:* Same validation as above. Also add a lossless self-check in debug and CI builds: decode and compare before returning.
- [ ] **Invalid enum values are accepted.**
  - *Evidence:* `color_space=17` encodes successfully, then the decoder rejects the file ("invalid color space"). `tile_codec=9` is silently accepted.
  - *Fix:* Range-check `color_space`, `tile_codec` and every other enum in `oxadel_encode` and return `INVALID_ARGUMENT`.
- [ ] **Forcing `color_space=GRAY` on an RGB image silently drops the color.**
  - *Evidence:* The encode succeeds, but the round trip is off by up to 255.
  - *Fix:* Reject `GRAY` when `channels >= 3`, or make the conversion explicit and documented.
- [ ] **Python drops alpha for LA, PA and transparent-palette images.**
  - *Evidence:* `oxadel/api.py` converts every mode other than L/RGB/RGBA to RGB. Lossless LA, PA and P-with-transparency inputs all decode as 3 channels.
  - *Fix:* Map LA to native 2-channel input (the C core and `OxadelImage.pil` already handle LA). Map PA and P-with-`transparency` to RGBA.
- [ ] **Python can't produce a valid image from a 16-bit decode, or encode 16-bit input at all.**
  - *Evidence:* `OxadelImage.pil` ignores `bit_depth`. A 16-bit RGB file decodes to a garbage 8-bit image (mean error 74 levels against an 8-bit reference). `encode()` hard-codes `bytes_per_sample = 1`.
  - *Fix:* Use `I;16` for 16-bit grayscale. For 16-bit RGB/RGBA, return a NumPy array or raise a clear error. Accept `I;16` and 16-bit arrays in `encode()`.
- [ ] **Decoded metadata is corrupted, and over-read, when it contains a NUL byte.**
  - *Evidence:* `metadata_json` is declared as `c_char_p` in `_OxadelDecodedImage` (`oxadel/api.py:121`). Reading the field makes a bytes object truncated at the first NUL. `string_at(..., metadata_len)` then reads past the end of that temporary: `'a\x00b'` comes back as `'a\x00\x00'`.
  - *Fix:* Declare the field as `c_void_p`. Optionally, enforce valid UTF-8 at encode time, since the spec says "UTF-8 JSON".
- [ ] **`target_bytes` reports success when it misses the budget.**
  - *Evidence:* With a budget below the smallest possible file, it returns an over-budget file with `OK` status (`target_bytes=100` gives 7,578 bytes). From the code (`src/oxadel_c.cpp:202-222`): any error or cancellation during the search `break`s out and returns the last candidate as `OK`.
  - *Fix:* Return a distinct status (e.g. `OXADEL_STATUS_BUDGET_UNREACHABLE`) along with the closest result. Propagate `CANCELLED` and other errors unchanged.
- [ ] **ROI decode isn't pixel-identical to a full decode for 4:2:0 files.**
  - *Evidence:* The crop's border rows and columns are off by up to 11 levels at Q50 and 4–6 at Q75–Q90. With 4:4:4 or YCoCg-R the crop matches exactly. The cause is `ycbcr420_to_rgb` running on the cropped box, so it clamps at the box edge instead of reading the neighboring tile's chroma. `tests/test_abi_matrix.cpp` only tests ROI on lossless files.
  - *Fix:* Decode a one-chroma-sample margin from neighboring tiles, or upsample before cropping. Add a lossy (4:2:0) ROI-vs-full test. `scripts/bench_configs.py` already reports this.
- [ ] **The Pillow plugin decodes the whole image inside `Image.open()`.**
  - *Evidence:* `OxadelImageFile._open` calls `decode()`. Pillow's `MAX_IMAGE_PIXELS` decompression-bomb check runs only after the full decode, and opening a file just to read its size costs a full decode.
  - *Fix:* In `_open`, parse only the 64-byte header to get size and mode, then let Pillow's bomb check run. Decode in `load()`.

#### P1 — Bitstream & container stability (before freezing 1.0)

- [ ] **Decoder output depends on encoder heuristics.**
  - *Evidence:* Deblocking (`Q < 65`) and the edge-preserving filter (`Q < 78`) are chosen by comparing the header's quality byte with constants (`src/oxadel_c.cpp:2254-2257`). The docs say `Q < 75` and `Q < 72`. Re-tuning these constants changes the decoded output of every existing file.
  - *Fix:* Write explicit filter flags and strengths into the header. The decoder applies only what is signaled and never looks at `quality`.
- [ ] **The version byte is never validated.**
  - *Evidence:* `read_header` stores `data[4]` without checking it (`src/oxadel_core.cpp:317`). The encoder always writes `1`, even though the entropy coder has changed several times.
  - *Fix:* Reject unknown major versions. Bump the version on every bitstream change until the freeze, and write a short policy on what can change after it.
- [ ] **There are no golden conformance vectors.**
  - *Evidence:* `tests/cpp/test_oxadel_conformance.cpp` prints a hash but doesn't compare it to a stored value, so nothing tests that files decode the same across versions or architectures.
  - *Fix:* Check in a small corpus of `.oxd` files (lossy, lossless, alpha, 16-bit, palette, Anti-Rot, ROI) with expected decoded hashes. Verify them in CI on x86-64, AArch64, macOS and Windows.
- [ ] **Float determinism is only partly enforced.**
  - *Evidence:* `-ffp-contract=off` applies to `oxadel_wavelet.cpp` and `oxadel_simd_avx2.cpp` only. The decode-side float code in `oxadel_color.cpp` (XYB, which uses `cbrt`/`pow`) and `oxadel_c.cpp` (16-bit, CfL) isn't covered.
  - *Fix:* Apply the flag to every file that does decode-side float math, or set it target-wide. Replace libm calls on the decode path with bit-exact LUTs or polynomials. The golden vectors above will catch regressions.
- [ ] **The quadtree stream is dead data.**
  - *Evidence:* The decoder takes tile geometry from the leaf directory. `walk_quadtree` is only called by itself, so it's unreachable. Corrupting the tree stream has no effect on the output, and the stream has no CRC.
  - *Fix:* Either drop the tree stream, or derive geometry from it and remove `x`/`y`/`w`/`h` from the leaf records.
- [ ] **The leaf directory is large, unprotected and loosely validated.**
  - *Evidence:* It uses fixed, uncompressed 40-byte records. At `max_tile=64` on `test_synthetic_ui` that's 10 KB of a 44 KB file (23%). The directory has no CRC. Overlapping tiles and holes are accepted, and holes decode as flat color (the buffer is `calloc`-zeroed, so nothing leaks).
  - *Fix:* Use a varint directory with relative offsets, add a CRC over the directory, and have the decoder reject any directory that doesn't tile the image exactly.
- [ ] **Anti-Rot doesn't protect the structures it depends on.**
  - *Evidence:* A one-byte flip anywhere in a tile payload is repaired. A one-byte flip in the header, leaf directory or shared codebook makes an Anti-Rot file undecodable. The overhead is 37% on an 8-tile image (52.9 KB → 72.5 KB).
  - *Fix:* Add a redundant header copy (e.g. at the end of the file) and Reed-Solomon protection for metadata, the directory and the codebook. Scale parity with leaf count and document the real overhead.
- [ ] **Trailing bytes after the payload are accepted silently.**
  - *Fix:* Decide this in the spec: either reject trailing data, or define a tagged extension area.
- [ ] **`struct_size` checking prevents compatible ABI growth.**
  - *Evidence:* `options->struct_size != sizeof(*options)` is rejected (`src/oxadel_c.cpp:166`, `:1353`), so adding any field will break every caller compiled against the old header. `struct_size = 0` is accepted and the full struct is read anyway.
  - *Fix:* Accept `struct_size <= sizeof`, copy only that prefix, and give the remaining fields their defaults. Reject `struct_size == 0`.
- [ ] **Python `inspect()` doesn't validate anything.**
  - *Evidence:* There's no header CRC or version check: 64 bytes of `OXAD` followed by zeros returns `0x0`.
  - *Fix:* Verify the CRC and version, or expose a native `oxadel_inspect` in the C ABI so the logic exists in one place.

#### P2 — Features that don't do what they say

- [ ] **`target_layer` isn't progressive decoding.**
  - *Evidence:* It zeroes detail bands *after* the full entropy decode (`apply_target_layer_mask`). Output is always full resolution, it's no faster (42 ms vs 45 ms on 6.3 MP), and every layer `>= 2` gives the same result. The bitstream also isn't ordered so that a truncated file could be decoded.
  - *Fix:* Either document it honestly as a "preview filter", or implement real progression: per-band offsets so dropped bands are never entropy-decoded, output at 1/2ⁿ resolution, and an LL-first payload order that allows streaming.
- [ ] **Forced `tile_codec` is a preference, not a guarantee.**
  - *Evidence:* `PALETTE` falls back to wavelet when a tile has more than 256 colors (lossless palette on a photo is byte-identical to wavelet). `PREDICTIVE` is always lossless, even at Q75.
  - *Fix:* Document the fallback, and add a strict mode that returns an error when the forced codec can't be used.
- [ ] **There's no way to see the effective settings.**
  - *Evidence:* XYB is silently replaced with YCoCg-R in lossless mode, and AUTO choices aren't reported.
  - *Fix:* Add an optional encode-stats struct listing the effective color space, a histogram of codecs per tile, and the number of `target_bytes` iterations.

#### P3 — Compression gaps

- [ ] **Lossless on photos trails WebP lossless and JPEG XL by 7–18%.**
  - *Evidence (bpp):* `kodim23` 9.01 vs WebP-LL 8.61 / JXL 7.62. `kodim01` 10.93 vs 10.16 / 9.37. `landscape_2k` 9.53 vs 9.48 / 8.57.
  - *Cause:* The predictive coder (`src/oxadel_predictive.cpp`) works per channel in raw RGB with no color decorrelation. It picks one of four PNG-style predictors per row, has thin contexts, and decodes bit by bit (about 10 MP/s, the slowest path).
  - *Fix:* Run predictive coding on YCoCg-R or subtract-green. Add per-pixel MED/gradient and JXL-style weighted predictors. Use contexts based on local gradient magnitude, and multi-symbol adaptive coding instead of the binary decomposition.
- [ ] **Lossless UI and graphics content trails WebP by about 5×.**
  - *Evidence:* `test_synthetic_ui` (689 colors): Oxadel 0.34 bpp, WebP-LL 0.07, JXL 0.24. Every tile builds its own palette, and nothing references content in other tiles.
  - *Fix:* Add an image-wide palette when there are ≤ 256 colors in total, LZ77/copy references across tiles, and larger tiles for graphics.
- [ ] **Lossy alpha images waste bits on invisible pixels.**
  - *Evidence:* Fully transparent pixels still have their RGB coded at full cost. Zeroing the RGB under `alpha == 0` cuts a Q50 RGBA file from 23.1 KB to 9.5 KB (−59%) with identical visible output.
  - *Fix:* In lossy mode, flatten or smooth color under `alpha == 0` before the transform, and make RDO alpha-aware.
- [ ] **The perceptual gap on high-res photos remains.**
  - *Evidence:* Y-SSIM BD-Rate vs `cjxl -e 7` is +12% to +34% on the 25–68 MP corpus. XYB exists but isn't the default.
  - *Fix:* Track SSIMULACRA2 and Butteraugli, tune RDO against them, and decide when XYB should be the default.
- [ ] **The benchmark methodology risks overfitting.**
  - *Evidence:* The tuning images are the benchmark images (4 of the 24 Kodak images plus a handful of others), and the headline metric is PSNR, which the encoder optimizes directly. The README and `docs/oxadel-format.md` quote different numbers for the same runs.
  - *Fix:* Freeze a held-out test set nobody tunes on (full Kodak-24, CLIC, a screenshot set). Report SSIMULACRA2 and lossless results against WebP-LL and JXL. Generate the README tables from script output.

#### P4 — Performance & memory

- [ ] **Encoder peak memory is high.**
  - *Evidence:* On the 68.1 MP image (204 MB raw): lossless encode peaks at 2.4 GB of RSS (about 12× the input), Q75 encode at 767 MB, and lossless decode at 643 MB. The Python round trip adds about 500 MB of copies.
  - *Fix:* Do color conversion per tile instead of keeping whole-image float planes, and free each stage's buffers as soon as they're consumed. In Python, pass the input buffer without copying (`from_buffer` on a writable buffer or memoryview, instead of `create_string_buffer`), and decode into a preallocated `bytearray` instead of `string_at` plus `bytes()`.
- [ ] **`target_bytes` reruns the whole encoder.**
  - *Evidence:* About 7 full encodes in the bisection, 4.2× the time of a single encode, redoing color conversion, tiling and transforms each time.
  - *Fix:* Compute the transform and tiling once and re-run only quantization and entropy coding per quality. Seed the search from a rate model to cut the iterations.
- [ ] **Thread scheduling is static and spawns threads on every call.**
  - *Evidence:* Leaves are split into contiguous ranges with no work stealing, so mixed content load-balances poorly. Small images have few leaves (Kodak = 8, so at most 8-way parallelism). New `std::thread`s are created for every stage of every call, with no global cap, so concurrent callers oversubscribe the CPU.
  - *Fix:* Use an atomic work queue over leaves, a persistent pool (or a caller-supplied executor callback in the C ABI), and finer-grained work for small images.

#### P5 — API, tooling, docs & maintainability

- [ ] **The native CLI wraps out-of-range numbers silently.**
  - *Evidence:* `tools/oxadel_cli.c` parses with `atoi` and casts to `uint8_t`/`uint16_t`, so `--quality 300` becomes 44 and `--max-tile 70000` wraps.
  - *Fix:* Parse with `strtol` plus range checks, and print an error for out-of-range values.
- [ ] **Python clamps arguments silently, and its ranges differ from C's.**
  - *Evidence:* `quality=0` becomes 1, `max_tile=16` becomes 64, and `max_tile=5000` becomes 1024. The C ABI accepts `max_tile` 16–4096.
  - *Fix:* Raise `ValueError` and use the same ranges as the C ABI.
- [ ] **The Pillow `save()` only exposes part of the encoder.**
  - *Evidence:* It ignores `color_space`, `tile_codec`, `min_tile`, `target_bytes` and `metadata`. EXIF and ICC profiles are dropped.
  - *Fix:* Pass all options through. Store ICC and EXIF in the container (a tagged metadata block), not only free-text metadata.
- [ ] **Packaging has stale and unneeded entries.**
  - *Evidence:* `numpy` is a hard dependency but never imported by the package. The project URLs in `pyproject.toml` point to the old WorstImageFormat repo. The library search order (repo root, `build/`, `/usr/lib`, …) can load a stale or mismatched `liboxadel`, with no version check.
  - *Fix:* Drop `numpy`, update the URLs, and check `oxadel_version_number()` against the binding's expected ABI when the library loads.
- [ ] **The docs have drifted from the code.**
  - *Evidence:* `docs/oxadel-format.md` still calls ROI and `target_layer` "reserved/planned", refers to `include/oxif.h` and `find_package(WIMF ...)` (neither exists), and its thresholds (deblock, EPF, 4:2:0 cutoff, palette `K` set, default tile sizes) don't match the code. README "Active Next Priorities" lists completed work, and the README and spec benchmark tables disagree.
  - *Fix:* Do one sync pass now. Afterwards, generate the constants tables from a single header and the benchmark tables from script output.
- [ ] **`src/oxadel_c.cpp` holds most of the codec.**
  - *Evidence:* The encoder and decoder are each a single function of about 900 lines inside the API layer, with per-codec and 16-bit paths inlined. The color-space/mode mismatch behind the P0 segfault is the kind of bug this structure makes likely.
  - *Fix:* Split it into `encoder.cpp`/`decoder.cpp` with per-codec tile functions and a typed `EncodePlan` (color space, planes, codecs) that is validated once up front. Keep `oxadel_c.cpp` as a thin ABI wrapper. Do this alongside the P1 format work.
- [ ] **The commit history is hard to use.**
  - *Evidence:* Messages like "yes" and "even better yes" sit on top of commits that change the bitstream.
  - *Fix:* Use descriptive commit messages, and a CHANGELOG entry tagged "bitstream change" whenever the format changes.
