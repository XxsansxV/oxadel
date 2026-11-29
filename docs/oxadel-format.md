# Oxadel Codec & Container Specification

**Oxadel** (`.oxd`, `.oxadel`, magic `OXAD`) is a zero-dependency C++17 / C ABI hybrid image codec forked from [WIMF (`WorstImageFormat`)](https://github.com/0kogg/WorstImageFormat). It is designed to beat JPEG decisively in both file size and image quality and compete directly with JPEG XL while keeping fast multi-threaded CPU encode/decode.

---

## 1. Container Layout

All multi-byte integer fields are stored **little-endian** with explicit byte-wise serialization (endian-safe and alignment-safe on x86-64, AArch64, and 32-bit ARM).

```text
+------------------------------------------------------+
| 64-byte Header ("OXAD", flags, geometry, CRC-32C)    |
+------------------------------------------------------+
| Optional Metadata (UTF-8 JSON / EXIF, metadata_len)  |
+------------------------------------------------------+
| Quadtree Split Stream (tree_len bytes)               |
+------------------------------------------------------+
| Shared Section (shared_table_len bytes):             |
|   - [4B cb_len] Shared rANS Codebook (varint freqs)  |
|   - Optional Anti-Rot Reed-Solomon Parity Shards     |
+------------------------------------------------------+
| Leaf Directory (leaf_count * 40-byte records)        |
+------------------------------------------------------+
| Concatenated Leaf Payloads (payload_len bytes)       |
+------------------------------------------------------+
```

- **Integrity:** Both the 64-byte header (bytes `0..59`) and every leaf payload are protected by **CRC-32C (Castagnoli, `0x82F63B78`)**. When Anti-Rot is disabled, the decoder validates every leaf's CRC-32C directly before reconstruction; when enabled, `check_and_repair()` repairs up to 2 corrupted tiles per stripe of 8 using `GF(2^8)` Reed-Solomon parity.
- **Parser hardening:** Container offsets, leaf coordinates, codebook frequency sums, symbol indices, palette indices, and 4:2:0 chroma dimensions are strictly bounds-checked with 64-bit overflow guards before allocation or pixel writes.

---

## 2. Color Spaces & Chroma Processing

- **Lossless (`Q >= 98` or `lossless=1`):** Reversible integer **YCoCg-R** (`OXADEL_COLOR_YCOCG_R`, 4:4:4) for 8-bit RGB/RGBA; grayscale (`OXADEL_COLOR_GRAY`) for 1–2 channels.
- **Lossy (`Q < 98`):**
  - **Q < 85:** Single-pass fused **BT.601 YCbCr 4:2:0** (`rgb_to_ycbcr420_f32`) with 2×2 box chroma averaging and exact integer **9-3-3-1 triangle upsampling** on decode (`ycbcr420_to_rgb`).
  - **Q 85–97:** **BT.601 YCbCr 4:4:4** (`OXADEL_COLOR_YCBCR_444`).
- **Wavelet-domain Chroma-from-Luma (CfL):** Each lossy chroma plane fits a linear predictor `alpha_cb, alpha_cr` (Q7 fixed-point, 2 bytes per wavelet tile) against the reconstructed luma high-frequency subbands, subtracting predictable chroma energy before quantization.

---

## 3. Adaptive Quadtree & Hybrid Tile Codecs

`build_quadtree_adaptive()` splits large images up to `max_tile` (default `256`) and adaptively subdivides heterogeneous tiles down to `min_tile` (default `64`) when edge/variance differences indicate mixed photo + UI content.

Each leaf independently selects the optimal codec via single-pass **Parseval RGB-equivalent SSE + amortized codebook RDO**:

| Codec | Enum | Use Case |
|---|---|---|
| **Wavelet** | `OXADEL_CODEC_WAVELET` (1) | Photographs and smooth gradients — 5-level IEEE-754 `float` CDF 9/7 (lossy) or reversible integer CDF 5/3 (lossless) |
| **Palette** | `OXADEL_CODEC_PALETTE` (2) | Flat graphics, icons, UI — up to 256 local colors (`K ∈ {32, 64, 128, 256}` RDO candidates) with RLE / row-copy / LZ77 index packing |
| **Predictive** | `OXADEL_CODEC_PREDICTIVE` (3) | Sharp text, crisp UI, and 16-bit lossless — Paeth-like spatial prediction + adaptive binary range coder |
| **Raw** | `OXADEL_CODEC_RAW` (4) | Uncompressed fallback when no codec beats raw size |

---

## 4. Perceptual Quantization, Visual Masking, RDOQ & Loop Filters

- **HVS CSF subband quantization** (`compute_step_size_f` in `src/oxadel_wavelet.cpp`):
  - Smooth monotonic base step `base_step = 1.35 + 56.0 * ((100 - Q) / 100)^1.85` (floor `>= 1.35` guarantees Q97 stays below Q99/lossless).
  - Perceptual HVS CSF weights across levels (`L5 = 0.68`, `L4 = 0.72`, `L3 = 0.80`, `L2 = 0.94`, `L1 = 1.12`, `HH1 = 1.50`, smoothly blending flat above Q75) and balanced 4:2:0 chroma allocation (`1.12`, blending toward `1.00` at high Q).
- **Zero-bit causal visual & Weber-Fechner luminance masking (`Q < 88`):**
  - `build_causal_mask_map()` modulates `L1` quantization steps from already-dequantized `L2` texture energy (`smooth_boost = 0.10`, `tex_atten = 0.18`) AND local `LL` brightness (`-8%` finer in dark shadows, `+8%` coarser in bright highlights — capturing XYB-style Weber-Fechner contrast sensitivity with zero signaling overhead).
- **Context-adaptive & sign-prediction-aware 4×4 RDOQ (`quantize_detail_band_rdoq`):**
  - Single-pass Lagrangian soft-thresholding (`λ = c_lam * step^2`, scaled gently on `L3..5` and stronger on `L1/HH1`) conditioned on causal quantized neighbors (`left`/`up`/`parent`) and exact sign-predictor bit cost, plus trailing-nonzero and isolated 4×4 block pruning. Strictly monotonic with `Q` and zero decode overhead.
- **Post-decode loop filters (8-bit lossy):**
  - **Tile-seam deblocking** (`apply_deblock_filter`, `Q < 75`): filters only actual internal leaf seams.
  - **Edge-Preserving Loop Filter (EPF)** (`apply_epf_filter`, `Q < 72`): 5-tap joint-guided integer tent-kernel bilateral filter (`sigma = 0.55 * step * fade`, `center_w = 4 * sigma`) scoped strictly to `OXADEL_CODEC_WAVELET` leaves, using a bit-exact 28-bit reciprocal table.

---

## 5. Entropy Coding (rANS)

Implemented in `src/oxadel_entropy.hpp` and `src/oxadel_entropy.cpp`:

- **52-context, 28-symbol hybrid-uint rANS** (`SCALE = 4096`):
  - `sym 0` = zero, `sym 1..8` = exact magnitudes `1..8` (0 magnitude extra bits), `sym 9..27` = hybrid-uint classes covering `|v|` up to `540,676`.
  - Reversible **Paeth DPCM** on the `LL` subband with neighbor-residual contexts.
  - **1-bit subband-all-zero skip** before scanning 4×4 blocks.
  - **6-state parent-conditioned 4×4 block significance** (`par_nz * 3 + left_nz + up_nz`, split across Luma `L2+`, Luma `L1 HL/LH`, and Luma `L1 HH`/Chroma).
  - **Orientation-aware 4×4 block scan:** column-major for `HL` (vertical edges), row-major for `LH`/`HH`, with causal `up-right` / `down-left` activity neighbors.
  - **Causal oriented sign prediction** (8 binary contexts split across Luma `L2+` vs Luma `L1`/Chroma): exploits the 85–97% high-pass sign anti-correlation and 65–81% low-pass sign correlation in CDF 9/7 detail subbands (falling back to 1 raw bit when causal neighbors are zero).
  - **Dedicated 4-context binary `is_last_nz`** emitted only after nonzero coefficients (eliminating inline `EOB` symbols from coefficient alphabets).
- **Shared image-level codebook:** serialized with compact varint frequencies in the container's shared section.
- **High-speed encode/decode tables:**
  - `EncodedCodebook` precomputes 44-bit reciprocals (`q = (r * rcp) >> 44`), removing integer division from the rANS encode inner loop.
  - `DecodedCodebook` precomputes `lut[52][4096]` once per image instead of per tile.

---

## 6. Architecture, SIMD & Determinism

- **AArch64 / ARM64 NEON (baseline ISA, always enabled on `__aarch64__` / `_M_ARM64`):**
  - Color conversion (`src/oxadel_color.cpp`): `vld3q_u8`/`vst3q_u8` and `vld4q_u8`/`vst4q_u8` for YCoCg-R and YCbCr 4:2:0 (`vpaddlq_u8` 2×2 box filter + integer 9-3-3-1 upsampling).
  - Wavelet lifting (`src/oxadel_wavelet.cpp`): `vld2q_f32`/`vst2q_f32` horizontal split/recombine and `float32x4_t` 1D + 8-column vertical CDF 9/7 lifting.
  - EPF (`src/oxadel_core.cpp`): 8-pixel RGB NEON loop (`vld3_u8`/`vst3_u8`, `vabdl_u8`, `vmlal_s16`).
  - Anti-Rot (`src/oxadel_anti_rot.cpp`): split-nibble `vqtbl1q_u8` `GF(2^8)` parity accumulation.
- **Hardware CRC-32C** (`src/oxadel_crc.cpp`):
  - AArch64: `__crc32cd/w/h/b` compiled with `-march=armv8-a+crc` on Linux and runtime-probed via `getauxval(AT_HWCAP)` (Linux), `IsProcessorFeaturePresent(PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE)` (Windows ARM64), or always-on (Apple Silicon).
  - x86-64: SSE4.2 `_mm_crc32_u64/32/8` runtime-probed via CPUID (`ECX` bit 20), scoped with `__attribute__((target("sse4.2")))`.
  - Universal scalar Castagnoli table fallback.
- **Cross-architecture float determinism:** `CMakeLists.txt` sets `-ffp-contract=off` on `src/oxadel_wavelet.cpp` so AArch64's default FMA contraction does not diverge from x86-64 baseline floating-point lifting.

---

## 7. Public C ABI & Python API

- **Header:** `include/oxadel.h` (with legacy compatibility alias `include/oxif.h`).
- **CMake target:** `OXADEL::oxadel` (installed alongside `WIMF::wimf` via `find_package(WIMF CONFIG REQUIRED)`).
- **Thread & exception safety:** Worker pools capture exceptions via `std::exception_ptr` and translate them into `oxadel_status` codes — no C++ exception crosses the C boundary.
- **Note on reserved decode fields:** `use_roi` and `target_layer` are present in `oxadel_decode_options` for ABI stability and initialized to `0`, and are planned for implementation in a subsequent milestone.

---

## 8. Benchmarks & Verification

Run the fair VCEG-M33 BD-Rate harness against `libjpeg-turbo` (`optimize=True`) and `cjxl -e 7`:

```bash
python3 scripts/bench_bd_rate.py --threads 0       # High-res corpus (tests/data/highres/)
python3 scripts/bench_bd_rate.py --standard --threads 1  # Legacy standard corpus (tests/data/standard/)
```

Reference measurements (`threads=1`, negative BD-Rate / positive BD-PSNR = Oxadel wins):

| Image | vs JPEG 4:2:0 (PSNR) | vs JPEG 4:2:0 (SSIM) | vs JPEG BD-PSNR | vs JXL `-e 7` (PSNR) | vs JXL `-e 7` (SSIM) |
|---|---:|---:|---:|---:|---:|
| `kodim01.png` (768×512) | **-29.2%** | **-24.5%** | **+2.8 dB** | **-1.8%** | +1.1% |
| `kodim03.png` (768×512) | **-41.0%** | **-26.3%** | **+2.8 dB** | **-28.3%** | **-0.9%** |
| `kodim05.png` (768×512) | **-31.6%** | **-24.2%** | **+3.0 dB** | **-12.0%** | **-0.9%** |
| `kodim23.png` (768×512) | **-44.6%** | **-29.9%** | **+2.3 dB** | **-27.9%** | **-3.7%** |
| `test_synthetic_ui.png` (960×640) | **-64.1%** | **-59.4%** | n/a | **-44.8%** | **-38.7%** |
| `landscape_2k.png` (3072×2048, 4T) | **-40.4%** | **-19.0%** | **+1.2 dB** | **-2.1%** | +10.5% |

Throughput on `kodim01.png` (768×512, Q75, 141.2 KB, x86-64):
- **4 threads:** encode ~27.4 ms, decode ~12.3 ms.
- `landscape_2k.png` (3072×2048, 4 threads): encode ~164–272 ms (vs `cjxl -e 7` ~1.4–2.4 s), decode ~111 ms at Q65.

Run the full native + sanitizer + Python test suites:

```bash
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DOXADEL_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
pytest tests/oxadel/test_oxadel.py tests/oxadel/test_monotonicity.py tests/oxadel/test_fullsize_monotonicity.py -v
```
