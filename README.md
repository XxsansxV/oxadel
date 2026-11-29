# Oxadel (fork of WIMF — Worst IMage Format)

[![PyPI](https://img.shields.io/pypi/v/wimf.svg)](https://pypi.org/project/wimf/)
[![Python](https://img.shields.io/pypi/pyversions/wimf.svg)](https://pypi.org/project/wimf/)
[![CI](https://github.com/benchware/WorstImageFormat/actions/workflows/ci.yml/badge.svg)](https://github.com/benchware/WorstImageFormat/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/wimf.svg)](https://github.com/benchware/WorstImageFormat/blob/main/LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/benchware/WorstImageFormat/main/.github/assets/white.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/benchware/WorstImageFormat/main/.github/assets/dark.png">
    <img alt="Worst Image Format" src="https://raw.githubusercontent.com/benchware/WorstImageFormat/main/.github/assets/dark.png" width="500">
  </picture>
</p>

**Oxadel** (`.oxd` / `.oxadel`, magic `OXAD`) is a zero-dependency C++17 / C ABI hybrid image codec forked from [WIMF (`WorstImageFormat`)](https://github.com/0kogg/WorstImageFormat). It is engineered to beat JPEG decisively in file size and picture quality and compete with JPEG XL, while keeping legacy WIMF v1/v2/v3 tooling intact in the same repository.

## Oxadel Highlights

- **Adaptive hybrid quadtree tiling:** Resolution-aware auto tiling (`256×256` for `< 8 MP`, `512×512` for `>= 8 MP`) where every leaf chooses Wavelet, Palette (`K ∈ {16, 32, 64, 128, 256}`), Predictive range coding, or Raw via Parseval RDO + post-Phase-2 codebook guard.
- **High-precision wavelets & perceptual coding:** 5-level IEEE-754 `float` CDF 9/7 (lossy) and reversible CDF 5/3 (lossless), HVS CSF + frequency-weighted chromatic CSF subband weighting, zero-bit causal L1 texture + `LL` Weber-Fechner luminance masking, context-adaptive & sign-prediction-aware 4×4 RDOQ, and wavelet-domain Chroma-from-Luma (CfL).
- **52-context rANS entropy engine:** Hybrid-uint magnitude coding (exact `1..8` without extra bits, up to `|v| = 540,676`), Paeth `LL` DPCM, 1-bit subband-all-zero skip, 6-state parent-conditioned 4×4 block-significance skipping, orientation-aware 4×4 scan (`HL` column-major, `LH`/`HH` row-major), causal oriented sign prediction (85–97% accurate), binary `is_last_nz`, compact varint shared codebooks, and precompiled division-free encode/decode tables.
- **2D contextual adaptive palette coder (Mode 4):** 8-neighbor (`256`-context) JBIG-style adaptive binary range coder for 2-color sharp/line-art graphics and 2D causal neighbor-match (`W, N, NW, NE`) + adaptive binary-tree index coder for 3–256 color UI/diagrams (beats `cjxl -d 0 -e 7` on 8K binary graphics by 39%).
- **Multithreaded SIMD Edge-Preserving Loop Filter (EPF) & seam deblocking:** Deterministic strip-parallel bilateral ringing suppression (wavelet tiles only, keeping palette/UI tiles crisp) with baseline x86-64 SSE2 and AArch64 NEON kernels.
- **Self-healing Anti-Rot:** Optional `GF(2^8)` Reed-Solomon parity capable of repairing up to 2 corrupted tiles per stripe, backed by Castagnoli CRC-32C checksums.
- **Portable SIMD & ARM64 support:** Explicit AArch64 NEON kernels (color conversion, CDF 9/7 lifting, EPF, Anti-Rot `GF(2^8)`), baseline x86-64 SSE2 EPF, runtime-dispatched hardware CRC-32C (ARMv8 `__crc32c*` & x86-64 SSE4.2 `_mm_crc32_*`), and cross-architecture float determinism (`-ffp-contract=off`).
- **Hardened C ABI:** Zero external dependencies (`OXADEL::oxadel` / `include/oxadel.h`), strict bounds/overflow checks, thread-safe exception containment, and 5,000-case mutation fuzz coverage under ASan/UBSan.

See the full technical specification in [docs/oxadel-format.md](docs/oxadel-format.md).

## Oxadel Benchmarks (VCEG-M33 BD-Rate)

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
- **Optional (for Python bindings & CLI):** Python 3.10+, `pip`, `pillow`, `numpy` (and `pybind11` + `zstandard` if also building the legacy `wimf` C++ extensions)

### Linux & macOS (x86-64 and ARM64 / Apple Silicon)

```bash
git clone https://github.com/benchware/WorstImageFormat.git oxadel
cd oxadel

# Configure and compile liboxadel (shared library) + C++ test suite
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DWIMF_BUILD_TESTS=ON
cmake --build build -j
```

This produces:
- `build/liboxadel.so` (Linux) or `build/liboxadel.dylib` (macOS)
- `build/libwimf.so` / `build/libwimf.dylib` (legacy WIMF C core)
- `build/wimf-native` (standalone PGM/PPM ↔ WIMF CLI when `-DWIMF_BUILD_TOOLS=ON`)

To compile **only** `liboxadel` without tests or legacy tools:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWIMF_BUILD_TESTS=OFF -DWIMF_BUILD_TOOLS=OFF
cmake --build build --target oxadel -j
```

To install `liboxadel`, `include/oxadel.h`, and CMake package configs system-wide (e.g. `/usr/local` or `/opt/homebrew`):

```bash
cmake --install build --prefix /usr/local
```

### Windows (MSVC)

```powershell
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DWIMF_BUILD_TESTS=ON
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

This produces `build\Release\oxadel.dll` and `build\Release\oxadel.lib`.

### Useful CMake Options

| Option | Default | Description |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | Set `ON` to build `liboxadel.so`/`.dylib`/`oxadel.dll` (required for the Python `ctypes` API). |
| `CMAKE_BUILD_TYPE` | — | `Release` for optimized builds, `RelWithDebInfo` for profiling/sanitizers. |
| `WIMF_BUILD_TESTS` | `ON` | Builds CTest targets including `oxadel_abi_matrix`, `oxadel_palette`, and `oxadel_fuzz_parser`. |
| `WIMF_BUILD_TOOLS` | `ON` | Builds the standalone `wimf-native` binary. |
| `WIMF_BUILD_BENCHMARKS` | `OFF` | Builds native SIMD micro-benchmarks (`wimf-simd-bench`, `wimf-rd-sweep`). |

### Running Tests & Sanitizers

```bash
# Native C/C++ tests (8 targets: ABI matrix, palette coder, 5,000-case fuzz parser, SIMD kernels)
ctest --test-dir build --output-on-failure

# Python tests (roundtrip, anti-rot, multithreading, monotonicity on standard & 6–68 MP high-res images)
pytest tests/oxadel/test_oxadel.py tests/oxadel/test_monotonicity.py tests/oxadel/test_fullsize_monotonicity.py -v

# AddressSanitizer + UndefinedBehaviorSanitizer verification
cmake -S . -B build-asan -DBUILD_SHARED_LIBS=ON -DWIMF_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan --target oxadel_palette_test oxadel_abi_matrix_test oxadel_fuzz_parser_test -j
./build-asan/oxadel_palette_test
./build-asan/oxadel_abi_matrix_test
./build-asan/oxadel_fuzz_parser_test
```

---

## Installation (Python & CLI)

### 1. From Source (Recommended for Oxadel)

First compile the shared `liboxadel` library (see [Compiling from Source](#compiling-from-source)), then install the Python package (which exposes the `oxadel` module, Pillow plugin, and `oxadel` CLI):

```bash
# Build native liboxadel first
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build --target oxadel -j

# Editable install for development (or drop -e for a regular install)
python3 -m pip install -e .
```

> **Library discovery:** `oxadel/api.py` automatically searches `OXADEL_LIB_PATH`, the repository root, `oxadel/`, `build/`, `cmake-build/`, `/opt/homebrew/lib`, `/usr/local/lib`, and `/usr/lib` for `liboxadel.so`, `liboxadel.dylib`, or `oxadel.dll`. If you install outside those locations (or on Windows under `build/Release/`), set:
> ```bash
> export OXADEL_LIB_PATH=/path/to/liboxadel.so   # PowerShell: $env:OXADEL_LIB_PATH="...\oxadel.dll"
> ```

### 2. Published Package (Legacy WIMF)

Pre-built wheels for the upstream `wimf` package (Python 3.10–3.14 on Linux x86-64, Linux ARM64 `manylinux_2_28_aarch64`, Windows x86-64, macOS Intel, and macOS Apple Silicon) can be installed via:

```bash
python3 -m pip install wimf
```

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
| `color_space` | `OXADEL_COLOR_*` | `0` (`AUTO`) | Force `AUTO`, `GRAY`, `RGB`, `YCOCG_R`, `YCBCR_444`, or `YCBCR_420`. |

### Pillow Plugin

Importing `oxadel` automatically registers `.oxd`, `.oxadel`, `.oxy`, and `.oxif` with Pillow:

```python
from PIL import Image
import oxadel  # registers the OXADEL Pillow plugin

img = Image.open("photo.png")
img.save("photo.oxd", quality=80, anti_rot=True)

restored = Image.open("photo.oxd")
restored.save("restored.png")
```

### C / C++ Embedding (`include/oxadel.h`)

Link against `OXADEL::oxadel` (via `add_subdirectory`) or `WIMF::oxadel` (after `cmake --install` + `find_package(WIMF REQUIRED)`):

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

---

## WIMF (Upstream Legacy & Compatibility Core)

This repository also retains the original WIMF Python frontend and portable C++17 WIM2/WIM3 backend. Every 128×128 WIM2 tile independently chooses Raw, Predictive, Palette, or CDF Wavelet coding and records its mode, entropy backend, bounds, size, offset, and checksum.

### WIMF Highlights

- Per-tile hybrid selection with `Fast`, `Balanced`, and `Extreme` search presets.
- Exact lossless coding and quality-controlled CDF 9/7 lossy wavelets.
- Palette coding for local regions with at most 256 colors.
- Spatial prediction with row-level predictor selection.
- Independently decodable tiles for bounded ROI reads.
- RGB, RGBA, grayscale, and 8/10/16-bit pixel pipelines.
- Zstandard-compressed structured symbols and per-tile CRC32 checksums.
- Optional WIM2 anti-rot data capable of repairing up to two damaged shards.
- Indexed WIM2 chrono states with random state decoding.
- Portable C++17 kernels with NEON and AVX2 SIMD acceleration and a Python reference fallback.

### WIMF Installation

See [Compiling from Source](#compiling-from-source) and [Installation (Python & CLI)](#installation-python--cli) above. The legacy `wimf` package requires a C++17 compiler and `pybind11` when building from source, or can be installed from PyPI (`python3 -m pip install wimf`).

## Choose a configuration

| Goal | Recommended settings | Notes |
|---|---|---|
| General photographs | `quality=7, preset="Balanced", codec="auto"` | Default; lets every tile choose its best family. |
| Maximum compression search | `preset="Extreme", codec="auto"` | Evaluates every eligible tile mode and encodes more slowly. |
| Fast preview or batch work | `preset="Fast", codec="auto"` | Evaluates one classified mode plus Raw fallback. |
| Exact archival pixels | `lossless=True, codec="auto"` | Chooses the smallest exact candidate per tile. |
| Force photographic coding | `codec="wavelet"` | CDF 9/7 lossy or reversible CDF 5/3 lossless. |
| Flat graphics and icons | `codec="palette"` | Uses a local palette where eligible and Raw fallback otherwise. |
| Text and sharp edges | `codec="predictive"` | Reversible spatial prediction in lossless mode. |
| Diagnostic baseline | `codec="raw"` | Minimal codec logic; usually the largest output. |

Quality ranges from 1 through 10. Every quality is continuously tested under `Fast`, `Balanced`, and `Extreme`; the preset changes search effort, while quality controls lossy quantization.

## Python API

```python
from PIL import Image
import wimf

image = Image.open("photo.png")

# Balanced per-tile selection is the default.
output = wimf.save("photo.wimf", image, quality=7)

# Exact reconstruction and explicit legacy output.
wimf.save("exact.wimf", image, lossless=True)
wimf.save("legacy.wimf", image, lossless=True, format_version=1)

decoded = wimf.open("photo.wimf")
decoded.pil.save("decoded.png")

# Memory-only applications can use bytes directly.
payload = wimf.encode(image, lossless=True, metadata={"author": "Arrow"})
decoded = wimf.decode(payload)
details = wimf.inspect(payload)
```

`codec` accepts `auto`, `wavelet`, `predictive`, `palette`, or `raw`. `preset` accepts `Fast`, `Balanced`, or `Extreme`.

### Complete save options

| Option | Values | Default | Meaning |
|---|---|---|---|
| `quality` | `1`–`10` | `7` | Lossy quality and rate-distortion target. |
| `lossless` | Boolean | `False` | Require exact pixel reconstruction. |
| `preset` | `Fast`, `Balanced`, `Extreme` | `Balanced` | Number of candidate modes evaluated per tile. |
| `codec` | `auto`, `wavelet`, `predictive`, `palette`, `raw` | `auto` | Automatic hybrid selection or forced family. |
| `format_version` | `1`, `2` | `2` | WIM2 output or explicit legacy WIMF output. |
| `threads` | positive integer or `None` | `None` | Conservative automatic count or explicit tile workers. |
| `anti_rot` | Boolean | `False` | Append WIM2 protection capable of bounded recovery. |
| `metadata` | dictionary | `{}` | Application metadata stored in the container. |

### ROI decoding

```python
decoder = wimf.WIMFDecoder("large.wimf")
region = decoder.decode(roi=(1024, 768, 640, 480))
```

Only intersecting WIM2 tile payloads are decompressed.

### Anti-rot and chrono history

```python
encoder = wimf.WIMFEncoder(image).set_anti_rot()
encoder.add_chrono_state(edited_image)
payload = encoder.encode(lossless=True)

decoder = wimf.WIMFDecoder(payload)
original = decoder.decode_chrono_state(0)
edited = decoder.decode_chrono_state(1)
print(decoder.was_protected, decoder.was_repaired)
```

WIM2 extensions are appended after the base tile payload. Existing WIM2 files remain valid and older readers can still decode the primary image.

### Metadata without recompression

```python
updated = wimf.rewrite_metadata(payload, {"author": "Arrow", "license": "CC0"})
```

WIM2 tile payloads remain byte-for-byte identical. Tile offsets and checksums are recalculated, history is retained, and anti-rot protection is regenerated when present.

### Text transports

```python
text = wimf.to_base64(payload, wrap=76)
assert wimf.from_base64(text) == payload

assert wimf.from_base16(wimf.to_base16(payload)) == payload
assert wimf.from_base32(wimf.to_base32(payload)) == payload

url = wimf.to_data_url(payload)
assert wimf.from_data_url(url) == payload
```

These helpers use strict RFC 4648 parsing, bounded input sizes, and whitespace-tolerant decoding. Data URLs use Base64 and the `image/x-wimf` MIME type. Base16, Base32, and Base64 are transport encodings-not compression-and expand data by roughly 100%, 60%, and 33%, respectively.

### Runtime diagnostics

```python
print(wimf.runtime_info())
```

The result reports whether native kernels are active, architecture, SIMD path, hardware and effective thread counts, codec version, and Zstandard version.

### Mandelbrot example

The included generator renders a Mandelbrot set with NumPy and writes WIMF directly:

```bash
python examples/mandelbrot_wimf.py mandelbrot.wimf --width 1920 --height 1080 --quality 7
```

Use `--lossless`, force a tile mode with `--codec`, or zoom using `--center-x`, `--center-y`, and `--span`.

## Command-line tools

The unified command covers the normal workflow:

```bash
wimf encode photo.png photo.wimf --quality 7
wimf encode artwork.png artwork.wimf --lossless
wimf decode photo.wimf photo.png
wimf decode huge.wimf crop.png --roi 100 200 640 480
wimf info photo.wimf
wimf runtime
wimf view photo.wimf
wimf base16 encode photo.wimf photo.hex
wimf base32 encode photo.wimf photo.b32
wimf base64 encode photo.wimf photo.txt --data-url
wimf corrupt photo.wimf damaged.wimf --seed 42 --area payload
wimf diagnose damaged.wimf --unsafe-preview damaged-preview.png
```

Run `wimf <command> --help` for focused options. Metadata uses repeatable `--metadata KEY=VALUE` arguments. The original specialized commands remain available:

- `wimf-convert` and `wimf-meta` are deprecated compatibility tools in 2.2. Use the unified `wimf` CLI or WIMF Studio.
- AWIF authoring is deprecated. Existing animations remain readable, including historical timing metadata.
- `wimf-studio` opens the encoder, comparison viewer, tile inspector, protection/history tools, and codec lab.
- `wimf-view` is a compatibility alias that opens WIMF Studio.
- `wimf-cat` renders supported images in compatible terminals.
- `wimf-meta` inspects and edits legacy metadata.

Native C/C++ builds also provide `wimf-native`, a dependency-free process bridge for lossless PGM/PPM ↔ WIMF conversion.

## Tested feature matrix

| Feature | Status | Continuous verification |
|---|---|---|
| WIM2 Raw, Predictive, Palette, and Wavelet | Implemented | Forced modes, automatic mixed modes, exact/lossy reconstruction |
| Qualities and presets | Implemented | All qualities 1–10 × Fast/Balanced/Extreme |
| RGB, RGBA, grayscale, LA, depth channel | Implemented | Odd dimensions, edge tiles, alpha, five-channel depth access |
| 8-, 10-, and 16-bit pixels | Implemented | Exact high-bit-depth lossless round trips and native/reference parity |
| ROI and independent tiles | Implemented | Cross-tile crops and checksum-isolated corruption |
| Threading and cancellation | Implemented | Deterministic 1/2/4-thread output, progress contract, bounded cancellation |
| Metadata rewrite | Implemented | Tile payload identity, history retention, anti-rot regeneration |
| Anti-rot | Experimental | Two-shard repair, three-shard rejection, damaged parity, protected history |
| Chrono history | Experimental | Unchanged/changed states, ordering, random state access, protected history |
| Base16, Base32, Base64, and data URLs | Implemented | Strict alphabets, MIME validation, whitespace and safety bounds |
| Corruption laboratory | Experimental | Header, metadata, index, payload, extension, and parity targeting |
| AWIF animation | Legacy decode compatibility | Committed fixtures and malformed-input safety |
| WIMF v1, `.wif`, and `ROT!` | Deprecated authoring; legacy decoding | Warning coverage, migration, and protected decode |
| WIMF Studio and headless CLI | Implemented | Headless state tests, command help, installed-wheel smoke tests |

The visual report separately exercises synthetic mixed content, a credited nature photograph, and a credited animal photograph. It publishes decoded outputs, amplified differences, exact configurations, tile-mode counts, timings, WIMF payloads, and JSON metrics as CI artifacts.

## Compatibility and status

| Capability | WIM2 | Legacy decode |
|---|---|---|
| Hybrid still images | Implemented | WIMF v1 supported |
| Lossless and lossy coding | Implemented | Supported |
| ROI and independent tiles | Implemented | Format-dependent |
| Anti-rot | Two-shard WIM2 extension | `ROT!` supported |
| Chrono history | Indexed WIM2 extension | AWIF states supported |
| Animation creation | Legacy-only | AWIF encode/decode with preserved timing |
| Wavelet watermark creation | Planned | v1 only |

See the [Oxadel format & architecture guide](docs/oxadel-format.md), [WIM2 format overview](docs/wim2-format.md), [legacy migration guide](docs/legacy-migration.md), [native embedding guide](docs/native-core.md), [desktop/application integrations](docs/integrations.md), [adoption roadmap](docs/roadmap.md), and [release checklist](docs/release-checklist.md).

## Verification and roadmap

CI separates Python quality, cross-platform API/feature tests (Linux x86-64, Linux ARM64, Windows, macOS Apple Silicon), legacy decode compatibility, standalone C++ (including Oxadel CTest targets), ASan/UBSan sanitizers (x86-64 & ARM64 with 5,000-case Oxadel parser fuzzing), packaging, visual evidence, and non-blocking performance measurements. Active next priorities:

- Close the remaining high-res perceptual Y-SSIM gap vs JPEG XL (`+5%` to `+34%` on 6–68 MP scenery) via an optional XYB/opponent perceptual color space (`OXADEL_COLOR_XYB`) and Butteraugli/SSIMULACRA2 tracking.
- Implement `use_roi` and progressive `target_layer` decode in the Oxadel C ABI (`include/oxadel.h`) and extend lossy wavelets to 10/12/16-bit HDR.
- Bundle `liboxadel` directly into Python wheels (including `manylinux_2_28_aarch64`) and add a standalone dependency-free `oxadel` native CLI.
- Add runtime-dispatched x86-64 AVX2 kernels (wavelet lifting & color conversion) mirroring Oxadel's AArch64 NEON kernels.
- Preserve legacy WIMF v1/v2/v3 decoding and conformance suites alongside Oxadel.

Target performance is at least 10 MP/s Balanced encoding and 50 MP/s decoding on reference hardware; benchmark results are hardware-dependent and are not claimed until measured.

## License

WIMF is licensed under GPL-3.0-or-later.

## Reporting bugs

WIMF is experimental. If something breaks, please [open a GitHub issue](https://github.com/benchware/WorstImageFormat/issues) with your operating system, Python version, `wimf runtime --json` output, and a minimal sample file when possible. WIMF Studio's **Help → Report a Bug** command copies the relevant runtime diagnostics and opens the issue page.
