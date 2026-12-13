# Oxadel (The Citadel of Pixels)

[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**Oxadel** (`.oxd` / `.oxadel`, magic `OXAD`) is a zero-dependency C++17 / C ABI hybrid image codec engineered to beat JPEG decisively in file size and picture quality and compete with JPEG XL. Originally forked from [WIMF (`WorstImageFormat`)](https://github.com/0kogg/WorstImageFormat), the legacy WIMF codebase has been deprecated and removed in favor of the pure Oxadel engine.

## Highlights

- **Adaptive hybrid quadtree tiling:** Resolution-aware auto tiling (`256×256` for `< 8 MP`, `512×512` for `>= 8 MP`) where every leaf chooses Wavelet, Palette (`K ∈ {16, 32, 64, 128, 256}`), Predictive range coding, or Raw via Parseval RDO + post-Phase-2 shared-codebook guard.
- **High-precision wavelets & perceptual coding:** 5-level IEEE-754 `float` CDF 9/7 (8-bit and 16-bit HDR lossy) and reversible CDF 5/3 (lossless), optional perceptual **XYB** opponent color space (`OXADEL_COLOR_XYB`), HVS CSF + frequency-weighted chromatic CSF subband weighting, zero-bit causal L1 texture + `LL` Weber-Fechner luminance masking, context-adaptive & sign-prediction-aware 4×4 RDOQ, and wavelet-domain Chroma-from-Luma (CfL).
- **52-context rANS entropy engine:** Hybrid-uint magnitude coding (exact `1..8` without extra bits, up to `|v| = 540,676`), Paeth `LL` DPCM, 1-bit subband-all-zero skip, 6-state parent-conditioned 4×4 block-significance skipping, orientation-aware 4×4 scan (`HL` column-major, `LH`/`HH` row-major), causal oriented sign prediction (85–97% accurate), binary `is_last_nz`, compact varint shared codebooks, and precompiled division-free encode/decode tables.
- **2D contextual adaptive palette coder (Mode 4):** 8-neighbor (`256`-context) JBIG-style adaptive binary range coder for 2-color sharp/line-art graphics and 2D causal neighbor-match (`W, N, NW, NE`) + adaptive binary-tree index coder for 3–256 color UI/diagrams (39% smaller than `cjxl -d 0 -e 7` on 8K binary graphics).
- **Tile-selective ROI, progressive preview & callbacks:** Tight bounding-box ROI decoding (`use_roi` — **19.2× faster** 1080p crop decode on 68.1 MP images at `39.7 ms`), progressive `target_layer` preview decoding, and cooperative `is_cancelled` / `on_progress` callbacks across the C ABI and Python API.
- **Multithreaded SIMD Edge-Preserving Loop Filter (EPF) & seam deblocking:** Deterministic strip-parallel bilateral ringing suppression (wavelet tiles only, keeping palette/UI tiles crisp) with runtime-dispatched x86-64 AVX2, baseline SSE2, and AArch64 NEON kernels.
- **Self-healing Anti-Rot:** Optional `GF(2^8)` Reed-Solomon parity capable of repairing up to 2 corrupted tiles per stripe, backed by Castagnoli CRC-32C checksums.
- **Portable SIMD & ARM64/AVX2 parity:** Runtime-dispatched x86-64 AVX2 kernels (CPUID + XGETBV guarded, non-FMA, verified bit-identical to scalar/SSE2: color conversion up to 6.1×, Anti-Rot `GF(2^8)` 7.2×, RGB EPF 3.5×, CDF 9/7 lifting), explicit AArch64 NEON kernels, runtime-dispatched hardware CRC-32C (ARMv8 `__crc32c*` & x86-64 SSE4.2 `_mm_crc32_*`), and cross-architecture float determinism (`-ffp-contract=off`).
- **Hardened C ABI & standalone native CLI:** Zero external dependencies (`OXADEL::oxadel` / `include/oxadel.h`), standalone zero-dependency C CLI (`oxadel-cli` supporting PGM/PPM/PAM 8-bit & 16-bit), self-contained `setup.py` CMake wheel bundling, strict bounds/overflow checks, thread-safe exception containment, and 5,000-case mutation fuzz + conformance coverage under ASan/UBSan.

See the full technical specification in [docs/oxadel-format.md](docs/oxadel-format.md).

---

## Benchmarks (VCEG-M33 BD-Rate)

Measured with `python3 scripts/bench_bd_rate.py --threads 0` against `libjpeg-turbo` (`optimize=True`, 4:2:0) and `cjxl -e 7`. Negative BD-Rate and positive BD-PSNR mean Oxadel wins.

### High-Resolution Corpus (`tests/data/highres/`)

| Image | Resolution | vs JPEG 4:2:0 (PSNR) | vs JPEG 4:2:0 (SSIM) | vs JXL `-e 7` (PSNR) | vs JXL `-e 7` (SSIM) | Oxadel Enc / Dec (Q75) | JXL `-e 7` Enc / Dec (`d=1.0`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `roger-benz` (scenery) | 6192×4128 (25.6 MP) | **-23.6%**¹ | **-3.9%**¹ | +1.6% | +34.3% | 1.31 s / 0.53 s | 5.23 s / 0.34 s |
| `siva-adimulam` (scenery) | 6697×4465 (29.9 MP) | **-29.3%**¹ | **-8.7%**¹ | **-7.5%** (+0.5 dB) | +21.0% | 1.12 s / 0.59 s | 7.10 s / 0.43 s |
| `abishigan-raguraam` (scenery) | 11000×6191 (68.1 MP) | **-19.3%**¹ | **-2.1%**¹ | +7.4% | +12.0% | 4.02 s / 1.51 s | 12.43 s / 0.77 s |
| `landscape_2k.png` (scenery) | 3072×2048 (6.3 MP) | **-37.0%** | **-22.0%** | +6.5% | +5.0% | 0.19 s / 0.10 s | 1.28 s / 0.10 s |
| `test_maze_original.png` (8K flat/sharp) | 7680×4320 (33.2 MP) | **108.1 KB lossless**² | — | **108.1 KB lossless**² | — | 1.58 s / 0.67 s | 5.86 s / 0.41 s |

> ¹ The three Unsplash `.jpg` sources were originally saved as JPEG Q88 4:2:0, creating a +9.5 to +11 dB `libjpeg-turbo` Q88 DCT-grid self-resonance spike (where JPEG Q88 > Q94). Outside that resonance band (e.g. `abishigan-raguraam` Q35 vs JPEG Q40), Oxadel is up to **68% smaller** at higher PSNR.
>
> ² On 8K `test_maze_original.png`, Oxadel hits exact lossless at **108.1 KB** (`0.03 bpp`) from Q65+, smaller than JPEG's entire lossy curve (`998–3,000 KB`) and JXL's entire lossy curve (`868–1,496 KB`). In native 8K RGBA lossless mode (126.6 MB raw): Oxadel **`109.1 KB`** vs `cjxl -d 0 -e 7` **`179.5 KB`** (-39.2%) vs PNG **`827.0 KB`** (-86.8%).

### Standard Kodak & UI Corpus (`tests/data/standard/`)

| Image | vs JPEG 4:2:0 (PSNR) | vs JPEG 4:2:0 (SSIM) | vs JPEG BD-PSNR | vs JXL `-e 7` (PSNR) | vs JXL `-e 7` (SSIM) |
|---|---:|---:|---:|---:|---:|
| `kodim01.png` (768×512) | **-29.1%** | **-25.6%** | **+2.8 dB** | **-1.4%** | **0.0%** |
| `kodim03.png` (768×512) | **-40.0%** | **-27.7%** | **+2.7 dB** | **-27.1%** | **-2.9%** |
| `kodim05.png` (768×512) | **-30.4%** | **-25.3%** | **+2.9 dB** | **-10.4%** | **-2.2%** |
| `kodim23.png` (768×512) | **-42.2%** | **-31.2%** | **+2.1 dB** | **-24.7%** | **-5.9%** |
| `test_synthetic_ui.png` (960×640) | **11.5–17.7 KB** (54.6–98.2 dB) | — | — | **+29.1 dB BD-PSNR** | — |

---

## Compiling from Source

Oxadel (`liboxadel`) has **zero external library dependencies** — only a C++17 compiler, CMake, and standard system threads (`pthreads` / Win32 threads).

### Prerequisites

- **C++17 compiler:** GCC 9+, Clang 10+, Apple Clang, or MSVC 2019+
- **CMake:** 3.16 or newer
- **Optional (for Python bindings & CLI):** Python 3.10+, `pip`, `pillow`, `numpy`

### Linux & macOS (x86-64 and ARM64 / Apple Silicon)

```bash
# Configure and compile liboxadel (shared library) + C++ test suite
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DOXADEL_BUILD_TESTS=ON
cmake --build build -j
```

This produces `build/liboxadel.so` (Linux) or `build/liboxadel.dylib` (macOS).

To build **only** `liboxadel` without tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DOXADEL_BUILD_TESTS=OFF
cmake --build build -j
```

To install `liboxadel`, `include/oxadel.h`, and CMake package configs system-wide (e.g. `/usr/local` or `/opt/homebrew`):

```bash
cmake --install build --prefix /usr/local
```

### Windows (MSVC)

```powershell
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DOXADEL_BUILD_TESTS=ON
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

This produces `build\Release\oxadel.dll` and `build\Release\oxadel.lib`.

### CMake Options

| Option | Default | Description |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | Set `ON` to build `liboxadel.so`/`.dylib`/`oxadel.dll` (required for the Python `ctypes` API). |
| `CMAKE_BUILD_TYPE` | — | `Release` for optimized builds, `RelWithDebInfo` for profiling/sanitizers. |
| `OXADEL_BUILD_CLI` | `ON` | Builds standalone zero-dependency native C CLI (`oxadel-cli` from `tools/oxadel_cli.c`). |
| `OXADEL_BUILD_TESTS` | `ON` | Builds CTest targets (`oxadel_abi_matrix`, `oxadel_palette`, `oxadel_fuzz_parser`, `oxadel_conformance`, `oxadel_simd_parity`, `oxadel_cli_roundtrip`). |

### Running Tests & Sanitizers

```bash
# Native C/C++ tests (274-combo ABI matrix, palette unit tests, 5,000-case parser fuzz suite)
ctest --test-dir build --output-on-failure

# Python tests (roundtrip, anti-rot, multithreading, monotonicity on standard & 6–68 MP high-res images)
pytest tests/oxadel/test_oxadel.py tests/oxadel/test_monotonicity.py tests/oxadel/test_fullsize_monotonicity.py -v

# AddressSanitizer + UndefinedBehaviorSanitizer verification
cmake -S . -B build-asan -DBUILD_SHARED_LIBS=ON -DOXADEL_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

---

## Installation (Python & CLI)

`setup.py` automatically invokes CMake during `pip install` / wheel builds to compile and bundle `liboxadel` directly inside the installed `oxadel/` package (producing self-contained `py3-none-<platform>` wheels):

```bash
# Self-contained install (compiles and bundles liboxadel automatically via CMake)
python3 -m pip install .

# Or editable development install with an existing CMake build in ./build
OXADEL_SKIP_CMAKE=1 python3 -m pip install -e .
```

To use the standalone zero-dependency native C CLI without Python:

```bash
./build/oxadel-cli encode input.ppm output.oxd -q 85 --xyb
./build/oxadel-cli inspect output.oxd
./build/oxadel-cli decode output.oxd crop.ppm --roi 100 100 512 512
```

> **Library discovery:** `oxadel/api.py` automatically searches `OXADEL_LIB_PATH`, the repository root, `oxadel/`, `build/`, `cmake-build/`, `/opt/homebrew/lib`, `/usr/local/lib`, and `/usr/lib` for `liboxadel.so`, `liboxadel.dylib`, or `oxadel.dll`. If you install outside those locations (or on Windows under `build\Release\`), set:
> ```bash
> export OXADEL_LIB_PATH=/path/to/liboxadel.so   # PowerShell: $env:OXADEL_LIB_PATH="...\oxadel.dll"
> ```

---

## Usage

### Command-Line Interface (`oxadel`)

After `pip install`, use the `oxadel` command (or `python3 -m oxadel.commands` directly from a source checkout):

```bash
# Lossy encode (quality 1..100, default 80)
oxadel encode photo.png photo.oxd --quality 75

# Bit-exact lossless encode
oxadel encode diagram.png diagram.oxd --lossless

# Archival encode with Reed-Solomon Anti-Rot self-healing parity & explicit thread count
oxadel encode master.png master.oxadel --quality 90 --anti-rot --threads 8

# Override tile size (0 = auto: 256 for <8 MP, 512 for >=8 MP)
oxadel encode huge_8k.png huge_8k.oxd --quality 80 --max-tile 512

# Decode to PNG, JPEG, PPM, etc.
oxadel decode photo.oxd restored.png --threads 0

# Inspect container header & properties without full pixel decode
oxadel inspect photo.oxd
```

### Python API (`import oxadel`)

```python
from PIL import Image
import oxadel

img = Image.open("tests/data/standard/kodim01.png")

# Encode to bytes (quality 1..100, threads=0 uses all CPU cores)
data = oxadel.encode(img, quality=75, threads=0)

# Bit-exact lossless
lossless_data = oxadel.encode(img, lossless=True)

# Target file-size rate control (native C bisection)
budget_data = oxadel.encode(img, target_bytes=100_000)

# Self-healing Anti-Rot + UTF-8 JSON metadata
archival_data = oxadel.encode(
    img,
    quality=85,
    anti_rot=True,
    metadata='{"author": "Oxadel", "license": "CC0"}',
)

# Decode from bytes
decoded = oxadel.decode(data, threads=0)
decoded.pil.save("decoded.png")
print(decoded.width, decoded.height, decoded.channels, decoded.was_repaired)

# File helpers & fast header inspection
oxadel.save("photo.oxd", img, quality=80)
loaded = oxadel.open("photo.oxd")
print(oxadel.inspect(data))
```

#### Python `oxadel.encode()` Options

| Option | Values | Default | Description |
|---|---|---|---|
| `quality` | `1`–`100` | `80` | Continuous lossy quality scale (`98+` routes to bit-exact lossless). |
| `lossless` | `bool` | `False` | Require 100% bit-exact pixel reconstruction. |
| `max_tile` | `0`, `64`–`1024` | `0` | Maximum quadtree tile size (`0` = auto: `256` for `<8 MP`, `512` for `>=8 MP`). |
| `min_tile` | `None` or `16`–`1024` | `None` | Minimum adaptive tile size (`None` = auto: `max_tile` for photos, `64` for graphics). |
| `threads` | `0` or positive `int` | `0` | Worker thread count (`0` = automatic multi-core concurrency). |
| `anti_rot` | `bool` | `False` | Append `GF(2^8)` Reed-Solomon parity (repairs up to 2 corrupted tiles per stripe). |
| `target_bytes` | `None` or `int` | `None` | Native C bisection rate control targeting `<= target_bytes`. |
| `metadata` | `None` or `str` | `None` | Optional UTF-8 metadata string (e.g. JSON) stored in the container. |
| `tile_codec` | `OXADEL_CODEC_*` | `0` (`AUTO`) | Force `AUTO`, `WAVELET`, `PALETTE`, `PREDICTIVE`, or `RAW`. |
| `color_space` | `OXADEL_COLOR_*` | `0` (`AUTO`) | Force `AUTO`, `GRAY`, `RGB`, `YCOCG_R`, `YCBCR_444`, `YCBCR_420`, or `XYB`. |

`oxadel.decode(data, ...)` also supports `roi=(x, y, width, height)` for tile-selective crop decoding and `target_layer=1|2|0` for progressive resolution/detail previews.

### Pillow Plugin

Importing `oxadel` automatically registers `.oxd` and `.oxadel` with Pillow:

```python
from PIL import Image
import oxadel  # registers the OXADEL Pillow plugin

img = Image.open("photo.png")
img.save("photo.oxd", quality=80, anti_rot=True)

restored = Image.open("photo.oxd")
restored.save("restored.png")
```

### C / C++ Embedding (`include/oxadel.h`)

Link against `OXADEL::oxadel` (via `add_subdirectory` or after `cmake --install` + `find_package(Oxadel REQUIRED)`):

```c
#include "oxadel.h"
#include <stdio.h>

int roundtrip_rgb(const uint8_t* rgb, uint32_t w, uint32_t h) {
    oxadel_image_view view = {
        .data = rgb, .width = w, .height = h,
        .channels = 3, .bytes_per_sample = 1, .row_stride = (size_t)w * 3
    };

    oxadel_encode_options enc_opt;
    oxadel_encode_options_init(&enc_opt);
    enc_opt.quality = 80;
    enc_opt.threads = 0; /* auto */

    uint8_t* oxd_bytes = NULL;
    size_t oxd_size = 0;
    oxadel_status st = oxadel_encode(&view, &enc_opt, &oxd_bytes, &oxd_size);
    if (st.code != OXADEL_STATUS_OK) {
        fprintf(stderr, "encode error: %s\n", st.message);
        return 1;
    }

    oxadel_decode_options dec_opt;
    oxadel_decode_options_init(&dec_opt);
    oxadel_decoded_image dec = {0};
    st = oxadel_decode(oxd_bytes, oxd_size, &dec_opt, &dec);
    oxadel_free_buffer(oxd_bytes);
    if (st.code != OXADEL_STATUS_OK) {
        fprintf(stderr, "decode error: %s\n", st.message);
        return 1;
    }

    /* Use dec.pixels (dec.width x dec.height x dec.channels) ... */
    oxadel_free_image(&dec);
    return 0;
}
```

Compile directly against an installed or local build:

```bash
cc example.c -Iinclude -Lbuild -Wl,-rpath,'$ORIGIN/build' -loxadel -o example
```

### Running Benchmarks

```bash
# Default high-resolution corpus (tests/data/highres/, 6–68 MP)
python3 scripts/bench_bd_rate.py --threads 0

# Standard Kodak & synthetic UI corpus (tests/data/standard/)
python3 scripts/bench_bd_rate.py --standard --threads 0

# Specific images (skip JPEG XL with --no-jxl if cjxl/djxl are not installed)
python3 scripts/bench_bd_rate.py path/to/image.png --threads 0
```

`scripts/bench_configs.py` is an Oxadel-only sweep over encoder settings: lossy quality, lossless, forced tile codec, forced color space, Anti-Rot overhead and ROI decode. It writes a Markdown report and JSON to `./bench-configs/`:

```bash
# Standard corpus, full grid
python3 scripts/bench_configs.py

# High-res corpus, only Q75 + lossless configs, best of 3 timings
python3 scripts/bench_configs.py --highres --quick --repeat 3
```

---

## Documentation & Roadmap

- [Oxadel Format & Architecture](docs/oxadel-format.md)
- [Native C ABI & Embedding Guide](docs/native-core.md)
- [Roadmap](docs/roadmap.md)
- [Release Checklist](docs/release-checklist.md)
- [Changelog](CHANGELOG.md)

### Active Next Priorities

- Close the remaining high-res perceptual Y-SSIM gap vs JPEG XL (`+5%` to `+34%` on 6–68 MP scenery) via an optional XYB/opponent perceptual color space (`OXADEL_COLOR_XYB`) and Butteraugli/SSIMULACRA2 tracking.
- Implement `use_roi` tile-selective decode and progressive `target_layer` decode in `include/oxadel.h`, and extend lossy wavelets to 10/12/16-bit HDR.
- Bundle `liboxadel` directly into Python wheels (including `manylinux_2_28_aarch64`) and add a standalone dependency-free native C CLI.
- Add runtime-dispatched x86-64 AVX2 kernels (wavelet lifting & color conversion) mirroring Oxadel's AArch64 NEON kernels.

## Contributors

- [Okogg](https://github.com/0kogg)
- [ddwmv](https://github.com/ddwmv/)
- [XxsansxV](https://github.com/XxsansxV)

## License

Oxadel is licensed under [GPL-3.0-or-later](LICENSE).
