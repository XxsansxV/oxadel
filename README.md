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

- **Adaptive hybrid quadtree tiling:** Every leaf chooses Wavelet, Palette (`K ∈ {32, 64, 128, 256}`), Predictive range coding, or Raw via single-pass Parseval RDO.
- **High-precision wavelets & perceptual coding:** 5-level IEEE-754 `float` CDF 9/7 (lossy) and reversible CDF 5/3 (lossless), HVS CSF subband weighting, zero-bit causal L1 texture + `LL` Weber-Fechner luminance masking, context-adaptive & sign-prediction-aware 4×4 RDOQ, and wavelet-domain Chroma-from-Luma (CfL).
- **52-context rANS entropy engine:** Hybrid-uint magnitude coding (exact `1..8` without extra bits, up to `|v| = 540,676`), Paeth `LL` DPCM, 1-bit subband-all-zero skip, 6-state parent-conditioned 4×4 block-significance skipping, orientation-aware 4×4 scan (`HL` column-major, `LH`/`HH` row-major), causal oriented sign prediction (85–97% accurate), binary `is_last_nz`, compact varint shared codebooks, and precompiled division-free encode/decode tables.
- **Edge-Preserving Loop Filter (EPF) & seam deblocking:** Leaf-scoped bilateral ringing suppression (wavelet tiles only, keeping palette/UI tiles crisp) with a division-free 28-bit reciprocal table.
- **Self-healing Anti-Rot:** Optional `GF(2^8)` Reed-Solomon parity capable of repairing up to 2 corrupted tiles per stripe, backed by Castagnoli CRC-32C checksums.
- **Portable SIMD & ARM64 support:** Explicit AArch64 NEON kernels (color conversion, CDF 9/7 lifting, EPF, Anti-Rot `GF(2^8)`), runtime-dispatched hardware CRC-32C (ARMv8 `__crc32c*` & x86-64 SSE4.2 `_mm_crc32_*`), and cross-architecture float determinism (`-ffp-contract=off`).
- **Hardened C ABI:** Zero external dependencies (`OXADEL::oxadel` / `include/oxadel.h`), strict bounds/overflow checks, thread-safe exception containment, and 5,000-case mutation fuzz coverage under ASan/UBSan.

See the full technical specification in [docs/oxadel-format.md](docs/oxadel-format.md).

## Oxadel Benchmarks (VCEG-M33 BD-Rate)

Measured with `python3 scripts/bench_bd_rate.py ... --threads 1` against `libjpeg-turbo` (`optimize=True`, 4:2:0) and `cjxl -e 7`. Negative BD-Rate and positive BD-PSNR mean Oxadel wins.

| Image | vs JPEG 4:2:0 (PSNR) | vs JPEG 4:2:0 (SSIM) | vs JPEG BD-PSNR | vs JXL `-e 7` (PSNR) | vs JXL `-e 7` (SSIM) |
|---|---:|---:|---:|---:|---:|
| `kodim01.png` (768×512) | **-29.2%** | **-24.5%** | **+2.8 dB** | **-1.8%** | +1.1% |
| `kodim03.png` (768×512) | **-41.0%** | **-26.3%** | **+2.8 dB** | **-28.3%** | **-0.9%** |
| `kodim05.png` (768×512) | **-31.6%** | **-24.2%** | **+3.0 dB** | **-12.0%** | **-0.9%** |
| `kodim23.png` (768×512) | **-44.6%** | **-29.9%** | **+2.3 dB** | **-27.9%** | **-3.7%** |
| `test_synthetic_ui.png` (960×640) | **-64.1%** | **-59.4%** | n/a | **-44.8%** | **-38.7%** |
| `landscape_2k.png` (3072×2048, 4T) | **-40.4%** | **-19.0%** | **+1.2 dB** | **-2.1%** | +10.5% |

**Throughput (`kodim01.png`, 768×512, Q75, 141.2 KB, x86-64):**
- **4 threads:** encode ~27.4 ms, decode ~12.3 ms.
- **`landscape_2k.png` (6.3 MP, 4 threads):** encode ~164–272 ms (vs `cjxl -e 7` ~1,373–2,408 ms), decode ~111 ms at Q65.

> Oxadel beats `libjpeg-turbo` decisively across every image (`-29%` to `-64%` PSNR BD-Rate, `+2.3` to `+3.0 dB` on Kodak), beats `cjxl -e 7` on **RGB PSNR on all 6 images**, and beats `cjxl -e 7` on **perceptual Y-SSIM on 4 of 5 benchmark fixtures** (`kodim03`, `kodim05`, `kodim23`, `test_synthetic_ui`) while sitting within `+1.1%` on `kodim01`.

## Oxadel Quick Start

Build the native `liboxadel` shared library and run the C++ & Python test suites:

```bash
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DWIMF_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
pytest tests/oxadel/test_oxadel.py tests/oxadel/test_monotonicity.py -v
```

Use Oxadel from Python (`oxadel/api.py` automatically discovers `build/liboxadel.so`, `cmake-build/`, `/opt/homebrew/lib`, or `OXADEL_LIB_PATH`):

```python
from PIL import Image
import oxadel

img = Image.open("tests/data/standard/kodim01.png")
data = oxadel.encode(img, quality=75, threads=4)       # or lossless=True, anti_rot=True, target_bytes=...
decoded = oxadel.decode(data, threads=4)
decoded.pil.save("decoded.png")
print(oxadel.inspect(data))
```

Or via the CLI:

```bash
oxadel encode photo.png photo.oxd --quality 80
oxadel decode photo.oxd restored.png
oxadel inspect photo.oxd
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

### Installation

Install the published package with Python 3.10 or newer:

```bash
python -m pip install wimf
```

CI and release workflows target Linux x86-64, Linux ARM64 (`manylinux_2_28_aarch64`), Windows x86-64, macOS Intel, and macOS Apple Silicon across CPython 3.10–3.14.

For local development (including Oxadel):

```bash
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DWIMF_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python -m pip install -e .
```

Source installations require a C++17 compiler and pybind11 for WIMF extensions, and CMake for `liboxadel`.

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

- Close the remaining ~6–8% perceptual SSIM gap vs JPEG XL via RDOQ soft-thresholding and an XYB/opponent perceptual color space.
- Implement `use_roi` and progressive `target_layer` decode in the Oxadel C ABI (`include/oxadel.h`) and extend lossy wavelets to 10/12/16-bit HDR.
- Bundle `liboxadel` directly into Python wheels (including `manylinux_2_28_aarch64`) and add a standalone dependency-free `oxadel` native CLI.
- Add runtime-dispatched x86-64 AVX2 kernels mirroring Oxadel's AArch64 NEON kernels and parallelize EPF across tiles.
- Preserve legacy WIMF v1/v2/v3 decoding and conformance suites alongside Oxadel.

Target performance is at least 10 MP/s Balanced encoding and 50 MP/s decoding on reference hardware; benchmark results are hardware-dependent and are not claimed until measured.

## License

WIMF is licensed under GPL-3.0-or-later.

## Reporting bugs

WIMF is experimental. If something breaks, please [open a GitHub issue](https://github.com/benchware/WorstImageFormat/issues) with your operating system, Python version, `wimf runtime --json` output, and a minimal sample file when possible. WIMF Studio's **Help → Report a Bug** command copies the relevant runtime diagnostics and opens the issue page.
