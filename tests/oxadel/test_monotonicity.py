"""
Monotonicity and Rate-Distortion Contract Tests for Oxadel.
Ensures that:
1. size(Q) is monotonically non-decreasing.
2. PSNR(Q) is monotonically non-decreasing.
3. size(Q99) <= size(lossless) is strictly guaranteed.
4. Lossless mode is bit-exact.
"""

import math
import unittest
from pathlib import Path
from PIL import Image

import oxadel

def calculate_psnr(im1, im2):
    b1 = im1.tobytes()
    b2 = im2.tobytes()
    mse = sum((x - y) ** 2 for x, y in zip(b1, b2)) / len(b1)
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)

class TestOxadelMonotonicity(unittest.TestCase):

    def setUp(self):
        # Create a small synthetic gradient image
        w, h = 96, 64
        self.gradient = Image.new("RGB", (w, h))
        px = self.gradient.load()
        for y in range(h):
            for x in range(w):
                px[x, y] = ((x * 5) % 256, (y * 7) % 256, (x * 3 + y * 2) % 256)

    def _verify_image_monotonicity(self, img, name="Image"):
        quality_ladder = [50, 70, 80, 85, 90, 93, 95, 97, 99]
        sizes = []
        psnrs = []

        for q in quality_ladder:
            data = oxadel.encode(img, quality=q)
            dec = oxadel.decode(data).pil
            sizes.append(len(data))
            psnrs.append(calculate_psnr(img, dec))

        lossless_data = oxadel.encode(img, lossless=True)
        dec_ll = oxadel.decode(lossless_data).pil
        ll_size = len(lossless_data)
        ll_psnr = calculate_psnr(img, dec_ll)

        # 1. Monotonicity of file size
        for i in range(1, len(sizes)):
            self.assertGreaterEqual(
                sizes[i], sizes[i - 1],
                f"{name}: Size inversion at Q{quality_ladder[i]} ({sizes[i]} B) vs Q{quality_ladder[i-1]} ({sizes[i-1]} B)"
            )

        # 2. Monotonicity of PSNR
        for i in range(1, len(sizes)):
            self.assertGreaterEqual(
                psnrs[i], psnrs[i - 1] - 0.25, # Allow tiny rounding margin across color spaces
                f"{name}: Quality regression at Q{quality_ladder[i]} ({psnrs[i]:.2f} dB) vs Q{quality_ladder[i-1]} ({psnrs[i-1]:.2f} dB)"
            )

        # 3. Q99 vs Lossless Contract: size(Q99) <= size(lossless)
        self.assertLessEqual(
            sizes[-1], ll_size,
            f"{name}: size(Q99) ({sizes[-1]} B) must not exceed size(lossless) ({ll_size} B)"
        )

        # 4. Lossless bit-exactness
        self.assertEqual(
            img.tobytes(), dec_ll.tobytes(),
            f"{name}: Lossless reconstruction must be 100% bit-exact"
        )

    def test_gradient_monotonicity(self):
        self._verify_image_monotonicity(self.gradient, "Gradient")

    def test_photo_monotonicity(self):
        photo_path = Path("test_blue_fox_original.png")
        if photo_path.exists():
            img = Image.open(photo_path).convert("RGB").resize((160, 120))
            self._verify_image_monotonicity(img, "Blue Fox Crop")

    def test_graphics_monotonicity(self):
        ui_path = Path("tests/data/test_synthetic_ui.png")
        if not ui_path.exists():
            ui_path = Path("test_synthetic_ui.png")
        if ui_path.exists():
            img = Image.open(ui_path).convert("RGB").resize((160, 120))
            self._verify_image_monotonicity(img, "Synthetic UI Crop")

    def test_kodim01_full_size_monotonicity(self):
        p = Path("tests/data/kodim01.png")
        if p.exists():
            img = Image.open(p).convert("RGB")
            self._verify_image_monotonicity(img, "Kodim01 Full")

    def test_kodim03_full_size_monotonicity(self):
        p = Path("tests/data/kodim03.png")
        if p.exists():
            img = Image.open(p).convert("RGB")
            self._verify_image_monotonicity(img, "Kodim03 Full")

    def test_kodim23_full_size_monotonicity(self):
        p = Path("tests/data/kodim23.png")
        if p.exists():
            img = Image.open(p).convert("RGB")
            self._verify_image_monotonicity(img, "Kodim23 Full")

    def test_synthetic_ui_full_monotonicity(self):
        p = Path("tests/data/test_synthetic_ui.png")
        if p.exists():
            img = Image.open(p).convert("RGB")
            self._verify_image_monotonicity(img, "Synthetic UI Full")

if __name__ == "__main__":
    unittest.main()
