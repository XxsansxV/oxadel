#!/usr/bin/env python3
"""
Fair Rate-Distortion & BD-Rate Benchmark Harness for Oxadel.

Compares Oxadel against:
  - JPEG 4:2:0 (Pillow / libjpeg-turbo, optimize=True)
  - JPEG 4:4:4 (Pillow / libjpeg-turbo, optimize=True, subsampling="4:4:4")
  - WebP (Pillow / libwebp, when supported)
  - JPEG XL (cjxl -e 7 / djxl, when installed on PATH)

Computes Bjontegaard Delta Rate (BD-Rate %) and BD-PSNR (dB) over the
overlapping quality region using cubic polynomial integration in log-rate space
(VCEG-M33). Negative BD-Rate means Oxadel uses FEWER bytes for equal PSNR;
positive BD-Rate means Oxadel uses MORE bytes than the reference codec.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import oxadel  # noqa: E402


DEFAULT_IMAGES = [
    ROOT / "tests" / "data" / "kodim01.png",
    ROOT / "tests" / "data" / "kodim03.png",
    ROOT / "tests" / "data" / "kodim05.png",
    ROOT / "tests" / "data" / "kodim23.png",
    ROOT / "tests" / "data" / "test_synthetic_ui.png",
]


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return 99.99
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_y_psnr(a: np.ndarray, b: np.ndarray) -> float:
    y1 = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    y2 = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    diff = y1 - y2
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return 99.99
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_y_ssim(a: np.ndarray, b: np.ndarray) -> float:
    y1 = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    y2 = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    h = (y1.shape[0] // 8) * 8
    w = (y1.shape[1] // 8) * 8
    y1 = y1[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    y2 = y2[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    m1 = y1.mean(axis=1)
    m2 = y2.mean(axis=1)
    v1 = y1.var(axis=1, ddof=1)
    v2 = y2.var(axis=1, ddof=1)
    cov = ((y1 - m1[:, None]) * (y2 - m2[:, None])).sum(axis=1) / 63.0
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    s = ((2.0 * m1 * m2 + c1) * (2.0 * cov + c2)) / ((m1**2 + m2**2 + c1) * (v1 + v2 + c2))
    return float(s.mean())


def ssim_to_db(ssim: float) -> float:
    return -10.0 * math.log10(max(1e-6, 1.0 - ssim))


def bd_rate(rate_ref: List[float], psnr_ref: List[float], rate_test: List[float], psnr_test: List[float]) -> Optional[float]:
    """Bjontegaard Delta Rate (%) of test relative to ref. Negative = test is smaller."""
    pairs_ref = sorted(zip(psnr_ref, rate_ref))
    pairs_test = sorted(zip(psnr_test, rate_test))
    if len(pairs_ref) < 4 or len(pairs_test) < 4:
        return None
    p1 = np.array([p for p, _ in pairs_ref], dtype=np.float64)
    r1 = np.log(np.array([r for _, r in pairs_ref], dtype=np.float64))
    p2 = np.array([p for p, _ in pairs_test], dtype=np.float64)
    r2 = np.log(np.array([r for _, r in pairs_test], dtype=np.float64))

    min_p = max(p1.min(), p2.min())
    max_p = min(p1.max(), p2.max())
    if max_p <= min_p + 0.1:
        return None

    poly1 = np.polyfit(p1, r1, 3)
    poly2 = np.polyfit(p2, r2, 3)
    int1 = np.polyint(poly1)
    int2 = np.polyint(poly2)
    avg_diff = ((np.polyval(int2, max_p) - np.polyval(int2, min_p)) - (np.polyval(int1, max_p) - np.polyval(int1, min_p))) / (max_p - min_p)
    return float((math.exp(avg_diff) - 1.0) * 100.0)


def bd_psnr(rate_ref: List[float], psnr_ref: List[float], rate_test: List[float], psnr_test: List[float]) -> Optional[float]:
    """Bjontegaard Delta PSNR (dB) of test relative to ref. Positive = test is higher quality."""
    pairs_ref = sorted(zip(rate_ref, psnr_ref))
    pairs_test = sorted(zip(rate_test, psnr_test))
    if len(pairs_ref) < 4 or len(pairs_test) < 4:
        return None
    r1 = np.log(np.array([r for r, _ in pairs_ref], dtype=np.float64))
    p1 = np.array([p for _, p in pairs_ref], dtype=np.float64)
    r2 = np.log(np.array([r for r, _ in pairs_test], dtype=np.float64))
    p2 = np.array([p for _, p in pairs_test], dtype=np.float64)

    min_r = max(r1.min(), r2.min())
    max_r = min(r1.max(), r2.max())
    if max_r <= min_r + 0.05:
        return None

    poly1 = np.polyfit(r1, p1, 3)
    poly2 = np.polyfit(r2, p2, 3)
    int1 = np.polyint(poly1)
    int2 = np.polyint(poly2)
    avg_diff = ((np.polyval(int2, max_r) - np.polyval(int2, min_r)) - (np.polyval(int1, max_r) - np.polyval(int1, min_r))) / (max_r - min_r)
    return float(avg_diff)


def bench_oxadel_curve(img: Image.Image, orig: np.ndarray, qualities: List[int], threads: int) -> List[Dict]:
    points = []
    pixels = orig.shape[0] * orig.shape[1]
    for q in qualities:
        t0 = time.perf_counter()
        data = oxadel.encode(img, quality=q, threads=threads)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        dec = oxadel.decode(data, threads=threads)
        dec_ms = (time.perf_counter() - t0) * 1000.0
        rec = np.frombuffer(dec.raw_bytes, dtype=np.uint8).reshape(orig.shape)
        points.append({
            "param": f"Q{q}",
            "bytes": len(data),
            "bpp": len(data) * 8.0 / pixels,
            "psnr": compute_psnr(orig, rec),
            "y_psnr": compute_y_psnr(orig, rec),
            "ssim": compute_y_ssim(orig, rec),
            "enc_ms": enc_ms,
            "dec_ms": dec_ms,
        })
    return points


def bench_jpeg_curve(img: Image.Image, orig: np.ndarray, qualities: List[int], subsampling: str) -> List[Dict]:
    points = []
    pixels = orig.shape[0] * orig.shape[1]
    for q in qualities:
        buf = io.BytesIO()
        t0 = time.perf_counter()
        img.save(buf, format="JPEG", quality=q, optimize=True, subsampling=subsampling)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        data = buf.getvalue()
        t0 = time.perf_counter()
        rec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        dec_ms = (time.perf_counter() - t0) * 1000.0
        points.append({
            "param": f"Q{q}",
            "bytes": len(data),
            "bpp": len(data) * 8.0 / pixels,
            "psnr": compute_psnr(orig, rec),
            "y_psnr": compute_y_psnr(orig, rec),
            "ssim": compute_y_ssim(orig, rec),
            "enc_ms": enc_ms,
            "dec_ms": dec_ms,
        })
    return points


def bench_jxl_curve(path: Path, orig: np.ndarray, distances: List[float], effort: int) -> List[Dict]:
    points = []
    pixels = orig.shape[0] * orig.shape[1]
    with tempfile.TemporaryDirectory() as tmp:
        for d in distances:
            out_jxl = os.path.join(tmp, f"d{d}.jxl")
            out_ppm = os.path.join(tmp, f"d{d}.ppm")
            t0 = time.perf_counter()
            subprocess.run(["cjxl", str(path), out_jxl, "-d", str(d), "-e", str(effort)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            enc_ms = (time.perf_counter() - t0) * 1000.0
            sz = os.path.getsize(out_jxl)
            t0 = time.perf_counter()
            subprocess.run(["djxl", out_jxl, out_ppm],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            dec_ms = (time.perf_counter() - t0) * 1000.0
            rec = np.asarray(Image.open(out_ppm).convert("RGB"))
            points.append({
                "param": f"d={d}",
                "bytes": sz,
                "bpp": sz * 8.0 / pixels,
                "psnr": compute_psnr(orig, rec),
                "y_psnr": compute_y_psnr(orig, rec),
                "ssim": compute_y_ssim(orig, rec),
                "enc_ms": enc_ms,
                "dec_ms": dec_ms,
            })
    return points


def fmt_bd(val: Optional[float], unit: str) -> str:
    if val is None:
        return "   n/a"
    return f"{val:+6.1f}{unit}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fair BD-Rate benchmark for Oxadel vs JPEG and JPEG XL")
    parser.add_argument("images", nargs="*", help="Image paths (defaults to Kodak + synthetic UI fixtures)")
    parser.add_argument("--threads", type=int, default=1, help="Oxadel threads (default: 1 for fair single-core comparison)")
    parser.add_argument("--no-jxl", action="store_true", help="Skip JPEG XL even if cjxl/djxl are installed")
    parser.add_argument("--jxl-effort", type=int, default=7, help="cjxl effort (default: 7)")
    args = parser.parse_args()

    image_paths = [Path(p) for p in args.images] if args.images else [p for p in DEFAULT_IMAGES if p.exists()]
    if not image_paths:
        print("No input images found.", file=sys.stderr)
        return 1

    has_jxl = (not args.no_jxl) and shutil.which("cjxl") and shutil.which("djxl")
    ox_qs = [35, 50, 65, 75, 85, 92]
    jpg_qs = [40, 55, 70, 80, 88, 94]
    jxl_ds = [4.0, 3.0, 2.0, 1.5, 1.0, 0.5]

    summary_rows: List[Tuple[str, Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]] = []

    print("=" * 102)
    print(f"OXADEL FAIR BD-RATE BENCHMARK (threads={args.threads}; negative BD-Rate = Oxadel smaller)")
    print("Note: Oxadel & JPEG timings are in-process; JXL timings include cjxl/djxl CLI process overhead.")
    print("=" * 102)

    for path in image_paths:
        img = Image.open(path).convert("RGB")
        orig = np.asarray(img, dtype=np.uint8)
        ox_pts = bench_oxadel_curve(img, orig, ox_qs, args.threads)
        j420_pts = bench_jpeg_curve(img, orig, jpg_qs, "4:2:0")
        j444_pts = bench_jpeg_curve(img, orig, jpg_qs, "4:4:4")
        jxl_pts = bench_jxl_curve(path, orig, jxl_ds, args.jxl_effort) if has_jxl else []

        bdr_j420 = bd_rate([p["bpp"] for p in j420_pts], [p["psnr"] for p in j420_pts],
                           [p["bpp"] for p in ox_pts], [p["psnr"] for p in ox_pts])
        bdp_j420 = bd_psnr([p["bpp"] for p in j420_pts], [p["psnr"] for p in j420_pts],
                           [p["bpp"] for p in ox_pts], [p["psnr"] for p in ox_pts])
        bdr_ssim_j = bd_rate([p["bpp"] for p in j420_pts], [ssim_to_db(p["ssim"]) for p in j420_pts],
                             [p["bpp"] for p in ox_pts], [ssim_to_db(p["ssim"]) for p in ox_pts])
        bdr_jxl = bd_rate([p["bpp"] for p in jxl_pts], [p["psnr"] for p in jxl_pts],
                          [p["bpp"] for p in ox_pts], [p["psnr"] for p in ox_pts]) if jxl_pts else None
        bdr_ssim_x = bd_rate([p["bpp"] for p in jxl_pts], [ssim_to_db(p["ssim"]) for p in jxl_pts],
                             [p["bpp"] for p in ox_pts], [ssim_to_db(p["ssim"]) for p in ox_pts]) if jxl_pts else None
        bdp_jxl = bd_psnr([p["bpp"] for p in jxl_pts], [p["psnr"] for p in jxl_pts],
                          [p["bpp"] for p in ox_pts], [p["psnr"] for p in ox_pts]) if jxl_pts else None
        summary_rows.append((path.name, bdr_j420, bdr_ssim_j, bdp_j420, bdr_jxl, bdr_ssim_x))

        print(f"\n--- {path.name} ({img.width}x{img.height}) ---")
        print(f"{'Codec':<16} | {'Param':<6} | {'KB':>7} | {'bpp':>5} | {'PSNR':>6} | {'Y-PSNR':>6} | {'SSIM':>6} | {'Enc ms':>7} | {'Dec ms':>7}")
        print("-" * 102)
        for label, pts in [("Oxadel", ox_pts), ("JPEG 4:2:0", j420_pts), ("JPEG 4:4:4", j444_pts)] + ([("JXL", jxl_pts)] if jxl_pts else []):
            for p in pts:
                print(f"{label:<16} | {p['param']:<6} | {p['bytes']/1024:7.1f} | {p['bpp']:5.2f} | {p['psnr']:6.2f} | {p['y_psnr']:6.2f} | {p['ssim']:6.4f} | {p['enc_ms']:7.1f} | {p['dec_ms']:7.1f}")
        print(f"  => Oxadel vs JPEG 4:2:0: PSNR BD-Rate {fmt_bd(bdr_j420, '%')}, SSIM BD-Rate {fmt_bd(bdr_ssim_j, '%')}, BD-PSNR {fmt_bd(bdp_j420, ' dB')}")
        if has_jxl:
            print(f"  => Oxadel vs JXL -e {args.jxl_effort}:  PSNR BD-Rate {fmt_bd(bdr_jxl, '%')}, SSIM BD-Rate {fmt_bd(bdr_ssim_x, '%')}, BD-PSNR {fmt_bd(bdp_jxl, ' dB')}")

    print("\n" + "=" * 102)
    print("BD-RATE SUMMARY (negative BD-Rate / positive BD-PSNR = Oxadel wins)")
    print(f"{'Image':<22} | {'vs JPEG PSNR':>13} | {'vs JPEG SSIM':>13} | {'JPEG BD-PSNR':>12} | {'vs JXL PSNR':>12} | {'vs JXL SSIM':>12}")
    print("-" * 102)
    for name, bdr_j, bdrs_j, bdp_j, bdr_x, bdrs_x in summary_rows:
        print(f"{name:<22} | {fmt_bd(bdr_j, '%'):>13} | {fmt_bd(bdrs_j, '%'):>13} | {fmt_bd(bdp_j, ' dB'):>12} | {fmt_bd(bdr_x, '%'):>12} | {fmt_bd(bdrs_x, '%'):>12}")
    print("=" * 102)
    return 0


if __name__ == "__main__":
    sys.exit(main())
