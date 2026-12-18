#!/usr/bin/env python3
"""
Oxadel configuration sweep benchmark (Oxadel only, no other codecs).

Port of the legacy WIMF ``wimf_only_benchmark.py``. For every input image it
encodes and decodes with a grid of Oxadel settings and records size,
compression ratio, encode/decode speed, PSNR and max error:

  - lossy quality sweep (tile codec AUTO, color space AUTO)
  - lossless (tile codec AUTO)
  - forced tile codec (WAVELET / PALETTE / PREDICTIVE / RAW), lossy and lossless
  - forced color space (RGB / YCoCg-R / YCbCr 4:4:4 / YCbCr 4:2:0 / XYB), lossy
  - Anti-Rot overhead (lossy and lossless)
  - ROI decode: crop decode vs full decode speed, plus pixel agreement

WIMF's Fast/Balanced/Extreme presets have no Oxadel equivalent. The
color-space sweep takes their place as the second encoder axis.

For pure codec timing, encoding and decoding run in memory (no disk I/O).
Lossless configs are checked for bit-exactness and flagged if they are not exact.

Usage:
  python3 scripts/bench_configs.py                       # tests/data/standard/
  python3 scripts/bench_configs.py --highres --quick     # 6-68 MP corpus, reduced grid
  python3 scripts/bench_configs.py path/to/dir img.png -o results/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import oxadel  # noqa: E402
from oxadel import api as oxadel_api  # noqa: E402

STANDARD_DIR = ROOT / "tests" / "data" / "standard"
HIGHRES_DIR = ROOT / "tests" / "data" / "highres"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif", ".ppm", ".pgm", ".oxd", ".oxadel"}

LOSSY_QUALITIES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
REFERENCE_QUALITY = 75  # quality used for the codec / color-space / anti-rot / ROI sweeps
ROI_SIZE = (1920, 1080)

CODECS = {
    "auto": oxadel.OXADEL_CODEC_AUTO,
    "wavelet": oxadel.OXADEL_CODEC_WAVELET,
    "palette": oxadel.OXADEL_CODEC_PALETTE,
    "predictive": oxadel.OXADEL_CODEC_PREDICTIVE,
    "raw": oxadel.OXADEL_CODEC_RAW,
}

COLOR_SPACES = {
    "auto": oxadel.OXADEL_COLOR_AUTO,
    "rgb": oxadel.OXADEL_COLOR_RGB,
    "ycocg_r": oxadel.OXADEL_COLOR_YCOCG_R,
    "ycbcr_444": oxadel.OXADEL_COLOR_YCBCR_444,
    "ycbcr_420": oxadel.OXADEL_COLOR_YCBCR_420,
    "xyb": oxadel.OXADEL_COLOR_XYB,
}


# ============================================================
# CONFIGURATIONS
# ============================================================


def make_config(
    group: str, quality: int | None, codec: str = "auto", color_space: str = "auto", anti_rot: bool = False
) -> dict[str, Any]:
    return {
        "group": group,
        "lossless": quality is None,
        "quality": quality,
        "codec": codec,
        "color_space": color_space,
        "anti_rot": anti_rot,
    }


def get_configs(quick: bool = False) -> dict[str, dict[str, Any]]:
    """Build the configuration grid. ``quick`` keeps only the reference quality and lossless configs."""
    q = REFERENCE_QUALITY
    configs: dict[str, dict[str, Any]] = {}

    # Lossy quality sweep (auto codec, auto color)
    for quality in sorted(set(LOSSY_QUALITIES + [q])):
        if quick and quality != q:
            continue
        configs[f"lossy Q{quality}"] = make_config("quality", quality)

    # Lossless (auto)
    configs["lossless"] = make_config("quality", None)

    # Forced tile codec, lossy at the reference quality and lossless
    for codec in CODECS:
        if codec == "auto":
            continue  # already covered above
        configs[f"lossy Q{q} codec={codec}"] = make_config("codec", q, codec=codec)
        configs[f"lossless codec={codec}"] = make_config("codec", None, codec=codec)

    # Forced color space, lossy at the reference quality
    for cs in COLOR_SPACES:
        if cs == "auto":
            continue
        configs[f"lossy Q{q} color={cs}"] = make_config("color_space", q, color_space=cs)

    # Anti-Rot parity overhead
    configs[f"lossy Q{q} anti-rot"] = make_config("anti_rot", q, anti_rot=True)
    configs["lossless anti-rot"] = make_config("anti_rot", None, anti_rot=True)

    return configs


def encode_kwargs(config: dict[str, Any], threads: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "threads": threads,
        "tile_codec": CODECS[config["codec"]],
        "color_space": COLOR_SPACES[config["color_space"]],
        "anti_rot": config["anti_rot"],
    }
    if config["lossless"]:
        kwargs["lossless"] = True
    else:
        kwargs["quality"] = config["quality"]
    return kwargs


# ============================================================
# BENCHMARK FUNCTIONS
# ============================================================


def load_image(path: Path) -> Image.Image:
    """Load an image in a mode Oxadel encodes natively (L, RGB or RGBA) without dropping alpha."""
    img = Image.open(path)
    img.load()
    if img.mode in ("L", "RGB", "RGBA"):
        return img
    if img.mode == "LA" or (img.mode == "P" and "transparency" in img.info) or img.mode == "PA":
        return img.convert("RGBA")
    if img.mode == "1":
        return img.convert("L")
    return img.convert("RGB")


def to_array(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img)
    return arr[:, :, None] if arr.ndim == 2 else arr


def compute_metrics(orig: np.ndarray, dec: np.ndarray) -> dict[str, Any]:
    """MSE / PSNR / max abs error over all channels, computed in row strips to bound memory."""
    if orig.shape != dec.shape:
        raise ValueError(f"decoded shape {dec.shape} != original shape {orig.shape}")
    sse = 0.0
    max_err = 0
    for y in range(0, orig.shape[0], 512):
        diff = orig[y : y + 512].astype(np.int32) - dec[y : y + 512].astype(np.int32)
        sse += float(np.sum(diff.astype(np.float64) ** 2))
        if diff.size:
            max_err = max(max_err, int(np.abs(diff).max()))
    mse = sse / float(orig.size)
    psnr = None if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)  # None = exact (infinite PSNR)
    return {"mse": mse, "psnr": psnr, "max_error": max_err}


def timed(fn, repeat: int):
    """Run ``fn`` ``repeat`` times; return (last result, best wall time in seconds)."""
    best = float("inf")
    result = None
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return result, best


def run_config(img: Image.Image, orig: np.ndarray, config: dict[str, Any], threads: int, repeat: int) -> dict[str, Any]:
    kwargs = encode_kwargs(config, threads)
    data, enc_s = timed(lambda: oxadel.encode(img, **kwargs), repeat)
    decoded, dec_s = timed(lambda: oxadel.decode(data, threads=threads), repeat)

    metrics = compute_metrics(orig, to_array(decoded.pil))
    header = oxadel.inspect(data)
    mpx = orig.shape[0] * orig.shape[1] / 1_000_000
    file_size = len(data)

    return {
        **config,
        "file_size_bytes": file_size,
        "file_size_kb": file_size / 1024,
        "bpp": file_size * 8 / (orig.shape[0] * orig.shape[1]),
        "compression_ratio": orig.nbytes / file_size if file_size else 0.0,
        "encode_time_s": enc_s,
        "decode_time_s": dec_s,
        "encode_mpx_s": mpx / enc_s if enc_s > 0 else 0.0,
        "decode_mpx_s": mpx / dec_s if dec_s > 0 else 0.0,
        **metrics,
        "lossless_violation": bool(config["lossless"] and metrics["max_error"] != 0),
        "stored_color_space": header["color_space"],
        "leaf_count": header["leaf_count"],
    }


def run_roi_test(img: Image.Image, threads: int, repeat: int) -> dict[str, Any]:
    """Time a centered ROI crop decode against a full decode of the same stream."""
    w, h = img.size
    rw, rh = min(ROI_SIZE[0], w), min(ROI_SIZE[1], h)
    rx, ry = (w - rw) // 2, (h - rh) // 2

    data = oxadel.encode(img, quality=REFERENCE_QUALITY, threads=threads)
    full, full_s = timed(lambda: oxadel.decode(data, threads=threads), repeat)
    roi, roi_s = timed(lambda: oxadel.decode(data, threads=threads, roi=(rx, ry, rw, rh)), repeat)

    full_crop = to_array(full.pil)[ry : ry + rh, rx : rx + rw]
    roi_arr = to_array(roi.pil)
    result = {
        "quality": REFERENCE_QUALITY,
        "roi": [rx, ry, rw, rh],
        "roi_output_size": [roi.width, roi.height],
        "full_decode_time_s": full_s,
        "roi_decode_time_s": roi_s,
        "speedup": full_s / roi_s if roi_s > 0 else 0.0,
    }
    if roi_arr.shape == full_crop.shape:
        result["max_error_vs_full_decode"] = int(np.abs(roi_arr.astype(np.int32) - full_crop.astype(np.int32)).max())
    else:
        result["max_error_vs_full_decode"] = None
        result["note"] = f"ROI output {roi_arr.shape} differs from requested crop {full_crop.shape}"
    return result


def benchmark_image(
    image_path: Path, configs: dict[str, dict[str, Any]], threads: int, repeat: int, roi: bool
) -> dict[str, Any]:
    print(f"\n📸 {image_path.name}")
    try:
        img = load_image(image_path)
    except Exception as e:
        print(f"   ❌ Failed to load: {e}")
        return {"image": image_path.name, "error": str(e)}

    orig = to_array(img)
    width, height = img.size
    print(f"   {width}×{height}, mode {img.mode}")

    results: dict[str, Any] = {
        "image": image_path.name,
        "path": str(image_path),
        "width": width,
        "height": height,
        "mode": img.mode,
        "channels": orig.shape[2],
        "raw_bytes": int(orig.nbytes),
        "timestamp": datetime.now().isoformat(),
        "configs": {},
    }

    for i, (name, config) in enumerate(configs.items(), 1):
        prefix = f"   [{i:>2}/{len(configs)}] {name:<28}"
        try:
            r = run_config(img, orig, config, threads, repeat)
        except Exception as e:
            print(f"{prefix} ❌ {e}")
            results["configs"][name] = {**config, "error": str(e)}
            continue
        results["configs"][name] = r
        psnr = "exact" if r["psnr"] is None else f"{r['psnr']:.2f} dB"
        warn = "  ⚠️ NOT BIT-EXACT" if r["lossless_violation"] else ""
        print(
            f"{prefix} {r['file_size_kb']:9.1f} KB {r['compression_ratio']:7.2f}× "
            f"enc {r['encode_time_s'] * 1000:8.1f} ms  dec {r['decode_time_s'] * 1000:8.1f} ms  {psnr}{warn}"
        )

    if roi:
        try:
            r = run_roi_test(img, threads, repeat)
            results["roi_test"] = r
            print(
                f"   ROI {r['roi'][2]}×{r['roi'][3]}: {r['roi_decode_time_s'] * 1000:.1f} ms vs full "
                f"{r['full_decode_time_s'] * 1000:.1f} ms ({r['speedup']:.1f}×), "
                f"max err vs full decode: {r['max_error_vs_full_decode']}"
            )
        except Exception as e:
            print(f"   ROI test ❌ {e}")
            results["roi_test"] = {"error": str(e)}

    return results


def scan_images(inputs: list[Path]) -> list[Path]:
    """Expand files and directories (one level of subfolders, like the legacy script) into image paths."""
    found = set()
    for p in inputs:
        if p.is_file():
            found.add(p.resolve())
        elif p.is_dir():
            for f in list(p.iterdir()) + [g for d in p.iterdir() if d.is_dir() for g in d.iterdir()]:
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    found.add(f.resolve())
        else:
            print(f"⚠️  Skipping missing input: {p}")
    return sorted(found)


def runtime_info(threads: int) -> dict[str, Any]:
    lib = oxadel_api._lib
    return {
        "codec_version": lib.oxadel_version_string().decode("utf-8", errors="replace") if lib else None,
        "python_package": oxadel.__version__,
        "library_path": getattr(lib, "_name", None),
        "threads": threads if threads > 0 else f"auto ({os.cpu_count()} CPUs)",
    }


# ============================================================
# REPORT
# ============================================================


def fmt_psnr(psnr: float | None) -> str:
    return "∞" if psnr is None else f"{psnr:.2f}"


def generate_report(results: list[dict[str, Any]], runtime: dict[str, Any], output_dir: Path) -> Path:
    lines = [
        "# Oxadel Configuration Benchmark",
        "",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## System",
        f"- **OS**: {platform.system()} {platform.release()}",
        f"- **Architecture**: {platform.machine()}",
        f"- **Python**: {platform.python_version()}",
        f"- **CPU count**: {os.cpu_count()}",
        "",
        "## Oxadel runtime",
        f"- **Codec**: {runtime['codec_version']}",
        f"- **Python package**: {runtime['python_package']}",
        f"- **Library**: `{runtime['library_path']}`",
        f"- **Threads**: {runtime['threads']}",
        "",
        "Timings are best-of-N wall clock for in-memory encode/decode. Ratio is raw pixel bytes / file size. "
        "PSNR ∞ = bit-exact.",
    ]

    for res in results:
        if "error" in res:
            lines += ["", f"## ❌ {res['image']}", "```", res["error"], "```"]
            continue

        lines += [
            "",
            f"## {res['image']}",
            f"- **Resolution**: {res['width']}×{res['height']} ({res['width'] * res['height'] / 1e6:.1f} MP)",
            f"- **Mode**: {res['mode']} ({res['channels']} ch, raw {res['raw_bytes'] / 1024:.1f} KB)",
            "",
            "| Config | Size (KB) | bpp | Ratio | Enc (ms) | Dec (ms) | Enc MP/s | Dec MP/s | PSNR (dB) | Max err | Stored color |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        ok = {n: d for n, d in res["configs"].items() if "error" not in d}
        for name, d in sorted(ok.items(), key=lambda x: x[1]["file_size_bytes"]):
            flag = " ⚠️" if d["lossless_violation"] else ""
            lines.append(
                f"| {name}{flag} | {d['file_size_kb']:.1f} | {d['bpp']:.3f} | {d['compression_ratio']:.2f}× | "
                f"{d['encode_time_s'] * 1000:.1f} | {d['decode_time_s'] * 1000:.1f} | {d['encode_mpx_s']:.1f} | "
                f"{d['decode_mpx_s']:.1f} | {fmt_psnr(d['psnr'])} | {d['max_error']} | {d['stored_color_space']} |"
            )
        failed = {n: d for n, d in res["configs"].items() if "error" in d}
        if failed:
            lines += ["", "**Failed configs:**"]
            lines += [f"- `{n}`: {d['error']}" for n, d in failed.items()]

        if ok:
            lines += ["", "### Best"]
            fe = max(ok.items(), key=lambda x: x[1]["encode_mpx_s"])
            fd = max(ok.items(), key=lambda x: x[1]["decode_mpx_s"])
            lines.append(f"- **Fastest encode**: {fe[0]} ({fe[1]['encode_mpx_s']:.1f} MP/s)")
            lines.append(f"- **Fastest decode**: {fd[0]} ({fd[1]['decode_mpx_s']:.1f} MP/s)")
            exact = {n: d for n, d in ok.items() if d["lossless"] and not d["lossless_violation"]}
            if exact:
                b = min(exact.items(), key=lambda x: x[1]["file_size_bytes"])
                lines.append(
                    f"- **Smallest lossless**: {b[0]} ({b[1]['file_size_kb']:.1f} KB, {b[1]['compression_ratio']:.2f}×)"
                )
            ref = {n: d for n, d in ok.items() if d["quality"] == REFERENCE_QUALITY and d["psnr"] is not None}
            if ref:
                b = min(ref.items(), key=lambda x: x[1]["file_size_bytes"])
                lines.append(
                    f"- **Smallest at Q{REFERENCE_QUALITY}**: {b[0]} ({b[1]['file_size_kb']:.1f} KB, {fmt_psnr(b[1]['psnr'])} dB)"
                )
                b = max(ref.items(), key=lambda x: x[1]["psnr"])
                lines.append(
                    f"- **Best PSNR at Q{REFERENCE_QUALITY}**: {b[0]} ({fmt_psnr(b[1]['psnr'])} dB, {b[1]['file_size_kb']:.1f} KB)"
                )

            base_lossy = ok.get(f"lossy Q{REFERENCE_QUALITY}")
            base_ll = ok.get("lossless")
            ar_lossy = ok.get(f"lossy Q{REFERENCE_QUALITY} anti-rot")
            ar_ll = ok.get("lossless anti-rot")
            overheads = []
            if base_lossy and ar_lossy:
                overheads.append(
                    f"+{(ar_lossy['file_size_bytes'] / base_lossy['file_size_bytes'] - 1) * 100:.1f}% lossy Q{REFERENCE_QUALITY}"
                )
            if base_ll and ar_ll:
                overheads.append(f"+{(ar_ll['file_size_bytes'] / base_ll['file_size_bytes'] - 1) * 100:.1f}% lossless")
            if overheads:
                lines.append(f"- **Anti-Rot overhead**: {', '.join(overheads)}")

        roi = res.get("roi_test")
        if roi:
            lines += ["", "### ROI decode"]
            if "error" in roi:
                lines.append(f"- ❌ {roi['error']}")
            else:
                rx, ry, rw, rh = roi["roi"]
                lines.append(f"- **Region**: {rw}×{rh} at ({rx}, {ry}), Q{roi['quality']}")
                lines.append(
                    f"- **ROI decode**: {roi['roi_decode_time_s'] * 1000:.1f} ms vs full "
                    f"{roi['full_decode_time_s'] * 1000:.1f} ms (**{roi['speedup']:.1f}×**)"
                )
                lines.append(f"- **Max error vs full-decode crop**: {roi['max_error_vs_full_decode']}")
                if "note" in roi:
                    lines.append(f"- ⚠️ {roi['note']}")

    report_path = output_dir / "oxadel_config_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


# ============================================================
# MAIN
# ============================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Oxadel configuration sweep benchmark")
    parser.add_argument(
        "inputs", nargs="*", type=Path, help="Image files and/or directories (default: tests/data/standard/)"
    )
    parser.add_argument(
        "--highres", action="store_true", help="Use tests/data/highres/ (6-68 MP) as the default corpus"
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("bench-configs"), help="Output directory (default: ./bench-configs)"
    )
    parser.add_argument("--max-images", "-m", type=int, default=None, help="Maximum number of images to test")
    parser.add_argument("--threads", "-t", type=int, default=0, help="Oxadel codec threads (default: 0 = auto)")
    parser.add_argument(
        "--repeat", "-r", type=int, default=1, help="Runs per encode/decode; the best time is kept (default: 1)"
    )
    parser.add_argument("--quick", "-q", action="store_true", help=f"Only Q{REFERENCE_QUALITY} and lossless configs")
    parser.add_argument("--no-roi", action="store_true", help="Skip the ROI decode test")
    args = parser.parse_args()

    if oxadel_api._lib is None:
        print("❌ liboxadel not found. Build it (cmake ... -DBUILD_SHARED_LIBS=ON) or set OXADEL_LIB_PATH.")
        return 1

    inputs = args.inputs or [HIGHRES_DIR if args.highres else STANDARD_DIR]
    images = scan_images(inputs)
    if not images:
        print(f"❌ No images found in: {', '.join(map(str, inputs))}")
        return 1
    if args.max_images:
        images = images[: args.max_images]

    configs = get_configs(quick=args.quick)
    runtime = runtime_info(args.threads)

    print("=" * 78)
    print("OXADEL CONFIGURATION BENCHMARK")
    print("=" * 78)
    print(f"Codec:   {runtime['codec_version']}  ({runtime['library_path']})")
    print(f"System:  {platform.platform()}, Python {platform.python_version()}")
    print(f"Threads: {runtime['threads']}, repeat: {args.repeat}")
    print(f"Configs: {len(configs)}{' (quick)' if args.quick else ''}{'' if args.no_roi else ' + ROI test'}")
    print(f"Images:  {len(images)}")

    results = [benchmark_image(p, configs, args.threads, args.repeat, roi=not args.no_roi) for p in images]

    args.output.mkdir(parents=True, exist_ok=True)
    report_path = generate_report(results, runtime, args.output)
    json_path = args.output / "oxadel_config_results.json"
    json_path.write_text(json.dumps({"runtime": runtime, "results": results}, indent=2), encoding="utf-8")

    violations = [
        (r["image"], n) for r in results for n, d in r.get("configs", {}).items() if d.get("lossless_violation")
    ]
    print("\n" + "=" * 78)
    print(f"📄 Report: {report_path}")
    print(f"📊 JSON:   {json_path}")
    if violations:
        print(f"⚠️  {len(violations)} lossless config(s) were NOT bit-exact:")
        for img, name in violations:
            print(f"   - {img}: {name}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
