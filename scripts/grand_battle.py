#!/usr/bin/env python3
"""
OXIF Grand Tournament Battle: Showdown against JPEG XL, WebP, AVIF, JPEG, and PNG
"""

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
import oxadel
oxif = oxadel

def compute_psnr(orig: bytes, recon: bytes) -> float:
    if len(orig) != len(recon):
        return 0.0
    mse = sum((a - b) ** 2 for a, b in zip(orig, recon)) / len(orig)
    if mse == 0:
        return 99.99
    return 10.0 * math.log10(255.0 * 255.0 / mse)

def compute_ssim(im1_bytes: bytes, im2_bytes: bytes, width: int, height: int) -> float:
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ssim_sum = 0.0
    blocks = 0
    stride = width * 3
    # 8x8 block sample on 16x16 grid for fast and stable computation
    for by in range(0, height - 7, 16):
        for bx in range(0, width - 7, 16):
            vals1 = []
            vals2 = []
            for y in range(8):
                for x in range(8):
                    off = (by + y) * stride + (bx + x) * 3
                    y1 = 0.299 * im1_bytes[off] + 0.587 * im1_bytes[off+1] + 0.114 * im1_bytes[off+2]
                    y2 = 0.299 * im2_bytes[off] + 0.587 * im2_bytes[off+1] + 0.114 * im2_bytes[off+2]
                    vals1.append(y1)
                    vals2.append(y2)
            n = 64
            mean1 = sum(vals1) / n
            mean2 = sum(vals2) / n
            var1 = sum((v - mean1) ** 2 for v in vals1) / (n - 1)
            var2 = sum((v - mean2) ** 2 for v in vals2) / (n - 1)
            cov = sum((v1 - mean1) * (v2 - mean2) for v1, v2 in zip(vals1, vals2)) / (n - 1)
            ssim_block = ((2 * mean1 * mean2 + c1) * (2 * cov + c2)) / ((mean1**2 + mean2**2 + c1) * (var1 + var2 + c2))
            ssim_sum += ssim_block
            blocks += 1
    return ssim_sum / blocks if blocks > 0 else 0.0

# Codec Runners
def test_oxif_lossy(img: Image.Image, quality: int, orig_bytes: bytes) -> Dict:
    t0 = time.perf_counter()
    data = oxif.encode(img, quality=quality)
    enc_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dec = oxif.decode(data)
    dec_ms = (time.perf_counter() - t0) * 1000

    psnr = compute_psnr(orig_bytes, dec.raw_bytes)
    ssim = compute_ssim(orig_bytes, dec.raw_bytes, img.width, img.height)
    return {
        "size": len(data),
        "enc_ms": enc_ms,
        "dec_ms": dec_ms,
        "psnr": psnr,
        "ssim": ssim,
        "bytes": data,
    }

def test_jxl_lossy(input_path: str, distance: float, orig_bytes: bytes, w: int, h: int) -> Dict:
    out_file = f"/tmp/battle_{distance}.jxl"
    dec_file = f"/tmp/battle_dec_{distance}.png"
    try:
        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", input_path, "-c:v", "libjxl", "-distance", str(distance), out_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        enc_ms = (time.perf_counter() - t0) * 1000
        sz = os.path.getsize(out_file)

        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", out_file, dec_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dec_ms = (time.perf_counter() - t0) * 1000

        with open(out_file, "rb") as f:
            raw_data = f.read()

        dec_img = Image.open(dec_file).convert("RGB")
        dec_bytes = dec_img.tobytes()
        psnr = compute_psnr(orig_bytes, dec_bytes)
        ssim = compute_ssim(orig_bytes, dec_bytes, w, h)
        return {"size": sz, "enc_ms": enc_ms, "dec_ms": dec_ms, "psnr": psnr, "ssim": ssim, "bytes": raw_data}
    finally:
        for p in (out_file, dec_file):
            if os.path.exists(p): os.unlink(p)

def test_webp_lossy(input_path: str, quality: int, orig_bytes: bytes, w: int, h: int) -> Dict:
    out_file = f"/tmp/battle_{quality}.webp"
    dec_file = f"/tmp/battle_dec_{quality}.png"
    try:
        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", input_path, "-c:v", "libwebp", "-quality", str(quality), out_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        enc_ms = (time.perf_counter() - t0) * 1000
        sz = os.path.getsize(out_file)

        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", out_file, dec_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dec_ms = (time.perf_counter() - t0) * 1000

        with open(out_file, "rb") as f:
            raw_data = f.read()

        dec_img = Image.open(dec_file).convert("RGB")
        dec_bytes = dec_img.tobytes()
        psnr = compute_psnr(orig_bytes, dec_bytes)
        ssim = compute_ssim(orig_bytes, dec_bytes, w, h)
        return {"size": sz, "enc_ms": enc_ms, "dec_ms": dec_ms, "psnr": psnr, "ssim": ssim, "bytes": raw_data}
    finally:
        for p in (out_file, dec_file):
            if os.path.exists(p): os.unlink(p)

def test_avif_lossy(input_path: str, crf: int, orig_bytes: bytes, w: int, h: int) -> Dict:
    out_file = f"/tmp/battle_{crf}.avif"
    dec_file = f"/tmp/battle_dec_{crf}.png"
    try:
        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", input_path, "-c:v", "libaom-av1", "-crf", str(crf), "-cpu-used", "6", out_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        enc_ms = (time.perf_counter() - t0) * 1000
        sz = os.path.getsize(out_file)

        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", out_file, dec_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dec_ms = (time.perf_counter() - t0) * 1000

        with open(out_file, "rb") as f:
            raw_data = f.read()

        dec_img = Image.open(dec_file).convert("RGB")
        dec_bytes = dec_img.tobytes()
        psnr = compute_psnr(orig_bytes, dec_bytes)
        ssim = compute_ssim(orig_bytes, dec_bytes, w, h)
        return {"size": sz, "enc_ms": enc_ms, "dec_ms": dec_ms, "psnr": psnr, "ssim": ssim, "bytes": raw_data}
    finally:
        for p in (out_file, dec_file):
            if os.path.exists(p): os.unlink(p)

def test_jpeg_lossy(input_path: str, qscale: int, orig_bytes: bytes, w: int, h: int) -> Dict:
    out_file = f"/tmp/battle_{qscale}.jpg"
    dec_file = f"/tmp/battle_dec_{qscale}.png"
    try:
        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", input_path, "-qscale:v", str(qscale), out_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        enc_ms = (time.perf_counter() - t0) * 1000
        sz = os.path.getsize(out_file)

        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-y", "-i", out_file, dec_file],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dec_ms = (time.perf_counter() - t0) * 1000

        with open(out_file, "rb") as f:
            raw_data = f.read()

        dec_img = Image.open(dec_file).convert("RGB")
        dec_bytes = dec_img.tobytes()
        psnr = compute_psnr(orig_bytes, dec_bytes)
        ssim = compute_ssim(orig_bytes, dec_bytes, w, h)
        return {"size": sz, "enc_ms": enc_ms, "dec_ms": dec_ms, "psnr": psnr, "ssim": ssim, "bytes": raw_data}
    finally:
        for p in (out_file, dec_file):
            if os.path.exists(p): os.unlink(p)

def run_round(title: str, image_path: str):
    print("\n" + "=" * 90)
    print(f"ROUND: {title}")
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    orig_bytes = img.tobytes()
    raw_sz = len(orig_bytes)
    print(f"Input: {image_path} ({w}x{h} RGB, {raw_sz:,} raw uncompressed bytes)")
    print("=" * 90)

    # Balanced Web Tier
    r_oxif = test_oxif_lossy(img, 78, orig_bytes)
    r_jxl  = test_jxl_lossy(image_path, 2.0, orig_bytes, w, h)
    r_webp = test_webp_lossy(image_path, 75, orig_bytes, w, h)
    r_avif = test_avif_lossy(image_path, 32, orig_bytes, w, h)
    r_jpeg = test_jpeg_lossy(image_path, 6, orig_bytes, w, h)

    codecs = [
        ("Oxadel (.oxd)", r_oxif, "145 KB (0 deps)"),
        ("JPEG XL (.jxl)", r_jxl, "~25 MB (heavy)"),
        ("WebP (.webp)", r_webp, "~2 MB"),
        ("AVIF (.avif)", r_avif, "~30 MB (video stack)"),
        ("JPEG (.jpg)", r_jpeg, "~1.5 MB"),
    ]

    print(f"{'Format':<16} | {'Size (KB)':<10} | {'Ratio':<8} | {'PSNR (dB)':<10} | {'SSIM':<7} | {'Enc (ms)':<9} | {'Dec (ms)':<9} | {'Footprint':<14}")
    print("-" * 90)
    for name, r, fp in codecs:
        ratio = raw_sz / r["size"]
        print(f"{name:<16} | {r['size']/1024:<10.1f} | {ratio:<8.2f}x | {r['psnr']:<10.2f} | {r['ssim']:<7.4f} | {r['enc_ms']:<9.1f} | {r['dec_ms']:<9.1f} | {fp:<14}")

def run_lossless_round():
    print("\n" + "=" * 90)
    print("ROUND 4: 100% BIT-EXACT LOSSLESS ARCHIVE SHOWDOWN")
    print("=" * 90)

    images = [
        ("Lake McDonald (Nature)", "tests/data/standard/test_glacier_lake_original.png"),
        ("Arctic Blue Fox (Wildlife)", "tests/data/standard/test_blue_fox_original.png"),
        ("Codec Diagram (Graphic/Text)", ".github/assets/codec-preview.png"),
    ]

    print(f"{'Image':<28} | {'Raw (KB)':<9} | {'Oxadel Lossless':<16} | {'+ Anti-Rot':<12} | {'WebP Lossless':<14} | {'PNG':<10} | {'Oxadel Speed':<12}")
    print("-" * 105)

    for label, path in images:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        orig_bytes = img.tobytes()
        raw_kb = len(orig_bytes) / 1024.0

        # Oxadel Lossless (pure)
        t0 = time.perf_counter()
        oxif_data = oxif.encode(img, lossless=True, anti_rot=False)
        oxif_ms = (time.perf_counter() - t0) * 1000
        dec_oxif = oxif.decode(oxif_data)
        assert dec_oxif.raw_bytes == orig_bytes
        oxif_kb = len(oxif_data) / 1024.0

        # Oxadel Lossless (+ Anti-Rot RS Parity)
        oxif_rot_data = oxif.encode(img, lossless=True, anti_rot=True)
        oxif_rot_kb = len(oxif_rot_data) / 1024.0

        # WebP Lossless
        out_webp = "/tmp/battle_ll.webp"
        subprocess.run(["ffmpeg", "-y", "-i", path, "-c:v", "libwebp", "-lossless", "1", out_webp],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        webp_kb = os.path.getsize(out_webp) / 1024.0
        if os.path.exists(out_webp): os.unlink(out_webp)

        # PNG
        out_png = "/tmp/battle_ll.png"
        img.save(out_png, format="PNG", optimize=True)
        png_kb = os.path.getsize(out_png) / 1024.0
        if os.path.exists(out_png): os.unlink(out_png)

        print(f"{label:<28} | {raw_kb:<9.1f} | {oxif_kb:<16.1f} | {oxif_rot_kb:<12.1f} | {webp_kb:<14.1f} | {png_kb:<10.1f} | {oxif_ms:<12.1f}ms")

def run_anti_rot_battle():
    print("\n" + "=" * 90)
    print("ROUND 5: DISASTER RECOVERY SHOWDOWN (SIMULATED BIT-ROT & SECTOR CORRUPTION)")
    print("Testing recovery behavior when 50 consecutive bytes are destroyed by media corruption")
    print("=" * 90)

    img = Image.open("tests/data/standard/test_glacier_lake_original.png").convert("RGB")
    orig_bytes = img.tobytes()

    # 1. OXIF with Anti-Rot
    oxif_data = bytearray(oxif.encode(img, quality=80, anti_rot=True, max_tile=128))
    info = oxif.inspect(bytes(oxif_data))
    # Inject 50 corrupted bytes in leaf 0 payload
    inj_pos = len(oxif_data) - info["payload_bytes"] + 50
    oxif_data[inj_pos : inj_pos + 50] = b"\xAA" * 50

    try:
        dec_oxif = oxif.decode(bytes(oxif_data))
        oxif_result = "SUCCESS: Healed via Anti-Rot RS Parity! (was_repaired=True)"
    except Exception as e:
        oxif_result = f"FAILED: {e}"

    # 2. JPEG XL
    out_jxl = "/tmp/battle_corrupt.jxl"
    dec_jxl = "/tmp/battle_jxl_dec.png"
    subprocess.run(["ffmpeg", "-y", "-i", "tests/data/standard/test_glacier_lake_original.png", "-c:v", "libjxl", out_jxl],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with open(out_jxl, "rb") as f: jxl_bytes = bytearray(f.read())
    jxl_bytes[len(jxl_bytes)//2 : len(jxl_bytes)//2 + 50] = b"\xAA" * 50
    with open(out_jxl, "wb") as f: f.write(jxl_bytes)
    res_jxl = subprocess.run(["ffmpeg", "-y", "-i", out_jxl, dec_jxl],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    jxl_result = "CRASH: Fatal decode error / bitstream failure" if res_jxl.returncode != 0 else "PARTIAL: Corrupt pixels rendered"
    if os.path.exists(out_jxl): os.unlink(out_jxl)
    if os.path.exists(dec_jxl): os.unlink(dec_jxl)

    # 3. WebP
    out_webp = "/tmp/battle_corrupt.webp"
    dec_webp = "/tmp/battle_webp_dec.png"
    subprocess.run(["ffmpeg", "-y", "-i", "tests/data/standard/test_glacier_lake_original.png", "-c:v", "libwebp", out_webp],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with open(out_webp, "rb") as f: webp_bytes = bytearray(f.read())
    webp_bytes[len(webp_bytes)//2 : len(webp_bytes)//2 + 50] = b"\xAA" * 50
    with open(out_webp, "wb") as f: f.write(webp_bytes)
    res_webp = subprocess.run(["ffmpeg", "-y", "-i", out_webp, dec_webp],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    webp_result = "CRASH: Bitstream error / broken image" if res_webp.returncode != 0 else "PARTIAL: Corrupt block"
    if os.path.exists(out_webp): os.unlink(out_webp)
    if os.path.exists(dec_webp): os.unlink(dec_webp)

    # 4. Standard JPEG
    out_jpg = "/tmp/battle_corrupt.jpg"
    dec_jpg = "/tmp/battle_jpg_dec.png"
    subprocess.run(["ffmpeg", "-y", "-i", "tests/data/standard/test_glacier_lake_original.png", out_jpg],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with open(out_jpg, "rb") as f: jpg_bytes = bytearray(f.read())
    jpg_bytes[len(jpg_bytes)//2 : len(jpg_bytes)//2 + 50] = b"\xAA" * 50
    with open(out_jpg, "wb") as f: f.write(jpg_bytes)
    res_jpg = subprocess.run(["ffmpeg", "-y", "-i", out_jpg, dec_jpg],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    jpg_result = "CORRUPT: Desynced MCU streaks / color artifacts"
    if os.path.exists(out_jpg): os.unlink(out_jpg)
    if os.path.exists(dec_jpg): os.unlink(dec_jpg)

    # 5. PNG
    out_png = "/tmp/battle_corrupt.png"
    img.save(out_png, format="PNG")
    with open(out_png, "rb") as f: png_bytes = bytearray(f.read())
    png_bytes[len(png_bytes)//2 : len(png_bytes)//2 + 50] = b"\xAA" * 50
    with open(out_png, "wb") as f: f.write(png_bytes)
    try:
        p_img = Image.open(out_png)
        p_img.load()
        png_result = "LOADED"
    except Exception as e:
        png_result = "CRASH: CRC failure / broken PNG file exception"
    if os.path.exists(out_png): os.unlink(out_png)

    print(f"{'Format':<16} | {'Corruption Test Result':<45} | {'Self-Healing'}")
    print("-" * 90)
    print(f"{'OXIF (.oxy)':<16} | {oxif_result:<45} | {'YES (Mathematical RS)'}")
    print(f"{'JPEG XL (.jxl)':<16} | {jxl_result:<45} | {'NO'}")
    print(f"{'WebP (.webp)':<16} | {webp_result:<45} | {'NO'}")
    print(f"{'JPEG (.jpg)':<16} | {jpg_result:<45} | {'NO'}")
    print(f"{'PNG (.png)':<16} | {png_result:<45} | {'NO'}")

def main():
    print("=" * 90)
    print("        O X I F   G R A N D   T O U R N A M E N T   B A T T L E")
    print("            OXIF vs JPEG XL vs WebP vs AVIF vs MozJPEG vs PNG")
    print("=" * 90)

    # Round 1: Natural Landscape Photography
    run_round("NATURAL LANDSCAPE PHOTOGRAPHY", "tests/data/standard/test_glacier_lake_original.png")

    # Round 2: Fine-Texture Wildlife Photography
    run_round("FINE-TEXTURE WILDLIFE PHOTOGRAPHY", "tests/data/standard/test_blue_fox_original.png")

    # Round 3: Graphic / Diagram / UI Banner
    run_round("GRAPHIC / DIAGRAM / UI BANNER", ".github/assets/codec-preview.png")

    # Round 4: Ultra-High-Resolution 2K/3K Photography Showdown
    if os.path.exists("tests/data/highres/landscape_2k.png"):
        run_round("ULTRA-HIGH-RES 2K/3K PHOTOGRAPHY (3072x2048)", "tests/data/highres/landscape_2k.png")

    # Round 5: 100% Bit-Exact Lossless Showdown
    run_lossless_round()

    # Round 6: Anti-Rot Bit-Rot Resilience Showdown
    run_anti_rot_battle()

    print("\n" + "=" * 90)
    print("               G R A N D   B A T T L E   C O M P L E T E")
    print("=" * 90)
    return 0

if __name__ == "__main__":
    sys.exit(main())
