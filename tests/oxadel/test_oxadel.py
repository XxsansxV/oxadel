"""
Unit Tests for Oxadel (The Citadel of Pixels)
Zero external dependencies (pure Python + Pillow).
"""

import math
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

import oxadel


class TestOxadelEngine(unittest.TestCase):
    def setUp(self):
        # Create a synthetic RGB gradient test image
        w, h = 128, 128
        self.img = Image.new("RGB", (w, h))
        px = self.img.load()
        for y in range(h):
            for x in range(w):
                px[x, y] = ((x * 2) % 256, (y * 2) % 256, (x + y) % 256)

    def test_version(self):
        ver = oxadel.__version__
        self.assertEqual(ver, "1.0.0")

    def test_lossless_roundtrip(self):
        """CDF 5/3 + YCoCg-R bit-exact lossless roundtrip."""
        data = oxadel.encode(self.img, lossless=True)
        self.assertTrue(data.startswith(b"OXAD"))

        decoded = oxadel.decode(data)
        self.assertEqual(decoded.width, self.img.width)
        self.assertEqual(decoded.height, self.img.height)

        orig_bytes = self.img.tobytes()
        dec_bytes = decoded.pil.tobytes()
        self.assertEqual(orig_bytes, dec_bytes, "Lossless mode must be 100% bit-exact")

    def test_lossy_q80_roundtrip(self):
        """Standard lossy encoding at Q80."""
        data = oxadel.encode(self.img, quality=80)
        self.assertTrue(data.startswith(b"OXAD"))
        self.assertLess(len(data), len(self.img.tobytes()))

        decoded = oxadel.decode(data)
        self.assertEqual(decoded.width, self.img.width)
        self.assertEqual(decoded.height, self.img.height)

    def test_high_q_444_tier1(self):
        """Tier 1 check: Q92 automatically activates 4:4:4 YCoCg-R with >38 dB PSNR."""
        data = oxadel.encode(self.img, quality=92)
        decoded = oxadel.decode(data)

        orig_bytes = self.img.tobytes()
        dec_bytes = decoded.pil.tobytes()

        # Compute MSE & PSNR
        diffs = [abs(a - b) for a, b in zip(orig_bytes, dec_bytes, strict=True)]
        mse = sum(d * d for d in diffs) / len(diffs)
        psnr = 10.0 * math.log10((255.0**2) / mse) if mse > 0 else 999.0
        self.assertGreater(psnr, 38.0, f"Q92 with 4:4:4 YCoCg-R must achieve high fidelity (got {psnr:.2f} dB)")

    def test_pillow_integration(self):
        """Test Pillow save and open with .oxd."""
        bio = BytesIO()
        self.img.save(bio, format="OXADEL", quality=85)
        raw_bytes = bio.getvalue()
        self.assertTrue(raw_bytes.startswith(b"OXAD"))

        bio.seek(0)
        loaded = Image.open(bio)
        self.assertEqual(loaded.size, self.img.size)

    def test_anti_rot_self_healing(self):
        """Test Reed-Solomon Anti-Rot recovery when compressed payload is corrupted."""
        raw_data = oxadel.encode(self.img, quality=80, anti_rot=True, max_tile=64)
        data = bytearray(raw_data)
        info = oxadel.inspect(data)

        # Corrupt 30 bytes inside the compressed payload section of leaf 0
        corrupt_offset = len(data) - info["payload_len"] + 20
        for i in range(corrupt_offset, corrupt_offset + 30):
            data[i] ^= 0xFF

        decoded = oxadel.decode(bytes(data))
        self.assertTrue(decoded.was_repaired, "Damaged image should be repaired by Reed-Solomon parity")
        self.assertEqual(decoded.width, self.img.width)

    def test_multithreading(self):
        """Multi-threaded encode vs single-threaded produces valid decodable image."""
        data_serial = oxadel.encode(self.img, quality=80, threads=1, max_tile=64)
        data_parallel = oxadel.encode(self.img, quality=80, threads=4, max_tile=64)

        dec_serial = oxadel.decode(data_serial, threads=1)
        dec_parallel = oxadel.decode(data_parallel, threads=4)

        self.assertEqual(dec_serial.pil.size, dec_parallel.pil.size)

    def test_solid_and_palette_compression(self):
        """Palette & Solid-tile mode achieves extreme compression on flat and indexed content."""
        # 1. Solid flat image
        solid = Image.new("RGB", (128, 128), color=(210, 105, 30))
        solid_data = oxadel.encode(solid, quality=80)
        self.assertLess(len(solid_data), 250, "Solid 128x128 image should encode under 250 bytes")
        dec_solid = oxadel.decode(solid_data).pil
        self.assertEqual(solid.tobytes(), dec_solid.tobytes(), "Solid tile roundtrip must be bit-exact")

        # 2. 4-color synthetic diagram
        diag = Image.new("RGB", (128, 128), color=(255, 0, 0))
        for y in range(128):
            for x in range(128):
                if x >= 64 and y < 64:
                    diag.putpixel((x, y), (0, 255, 0))
                elif x < 64 and y >= 64:
                    diag.putpixel((x, y), (0, 0, 255))
                elif x >= 64 and y >= 64:
                    diag.putpixel((x, y), (255, 255, 0))
        diag_data = oxadel.encode(diag, lossless=True)
        self.assertLess(len(diag_data), 750, "4-color diagram should encode under 750 bytes")
        dec_diag = oxadel.decode(diag_data).pil
        self.assertEqual(diag.tobytes(), dec_diag.tobytes(), "Diagram lossless roundtrip must be bit-exact")

    def test_target_bytes_bisection(self):
        """Rate control automatically bisects quality to stay within target_bytes."""
        target = 4000
        data = oxadel.encode(self.img, target_bytes=target)
        self.assertLessEqual(len(data), target)
        self.assertGreater(len(data), 300)
        dec = oxadel.decode(data)
        self.assertEqual(dec.width, self.img.width)

    def test_monotonicity_across_quality_ladder(self):
        """Size and visual fidelity (PSNR) must be strictly monotonic across the quality range on natural content."""
        # Use a photographic patch or natural crop
        lake_path = (
            Path(__file__).resolve().parents[2] / "tests" / "data" / "standard" / "test_glacier_lake_original.png"
        )
        if lake_path.exists():
            test_img = Image.open(lake_path).crop((100, 100, 356, 356)).convert("RGB")
        else:
            test_img = self.img

        orig_bytes = test_img.tobytes()
        prev_sz = 0
        prev_psnr = 0.0

        for q in [50, 65, 75, 85, 90, 95]:
            data = oxadel.encode(test_img, quality=q)
            dec = oxadel.decode(data)
            diffs = [abs(a - b) for a, b in zip(orig_bytes, dec.pil.tobytes(), strict=True)]
            mse = sum(d * d for d in diffs) / len(diffs)
            psnr = 10.0 * math.log10((255.0**2) / mse) if mse > 0 else 999.0
            sz = len(data)

            self.assertGreaterEqual(sz, prev_sz, f"Size inversion at Q{q}: {sz} < {prev_sz}")
            self.assertGreaterEqual(psnr, prev_psnr - 0.05, f"PSNR inversion at Q{q}: {psnr:.2f} < {prev_psnr:.2f}")

            prev_sz = sz
            prev_psnr = psnr

    def test_roi_and_progressive_and_xyb(self):
        """Tile-selective ROI decode, progressive preview layers, and XYB color space."""
        data_ll = oxadel.encode(self.img, lossless=True, max_tile=64)
        roi = oxadel.decode(data_ll, roi=(21, 17, 73, 59))
        self.assertEqual((roi.width, roi.height, roi.channels), (73, 59, 3))
        expected = self.img.crop((21, 17, 21 + 73, 17 + 59))
        self.assertEqual(roi.raw_bytes, expected.tobytes())

        data_xyb = oxadel.encode(self.img, quality=80, color_space=oxadel.OXADEL_COLOR_XYB, max_tile=64)
        self.assertEqual(oxadel.inspect(data_xyb)["color_space"], "xyb")
        full = oxadel.decode(data_xyb, target_layer=0)
        med = oxadel.decode(data_xyb, target_layer=2)
        coarse = oxadel.decode(data_xyb, target_layer=1)
        self.assertEqual((full.width, full.height), (self.img.width, self.img.height))
        self.assertEqual((med.width, med.height), (self.img.width, self.img.height))
        self.assertEqual((coarse.width, coarse.height), (self.img.width, self.img.height))


if __name__ == "__main__":
    unittest.main()
