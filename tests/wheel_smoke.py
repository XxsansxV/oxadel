"""Installed-package smoke test for Oxadel."""

import subprocess
import sys
from pathlib import Path

# Avoid tests/oxadel/ shadowing the top-level oxadel package when invoked directly.
_tests_dir = str(Path(__file__).resolve().parent)
if sys.path and sys.path[0] == _tests_dir:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import oxadel  # noqa: E402


def main():
    rng = np.random.default_rng(20261129)

    # Lossless RGB roundtrip
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    img_rgb = Image.fromarray(rgb, mode="RGB")
    data = oxadel.encode(img_rgb, lossless=True)
    assert data.startswith(b"OXAD")
    dec = oxadel.decode(data)
    assert dec.raw_bytes == img_rgb.tobytes()

    # Lossy RGBA + Anti-Rot roundtrip
    rgba = rng.integers(0, 256, (48, 48, 4), dtype=np.uint8)
    img_rgba = Image.fromarray(rgba, mode="RGBA")
    ar_data = oxadel.encode(img_rgba, quality=80, anti_rot=True)
    info = oxadel.inspect(ar_data)
    assert info["magic"] == "OXAD" and info["anti_rot"] is True
    dec_rgba = oxadel.decode(ar_data)
    assert (dec_rgba.width, dec_rgba.height, dec_rgba.channels) == (48, 48, 4)

    # Grayscale lossless roundtrip
    gray = rng.integers(0, 256, (37, 41), dtype=np.uint8)
    img_gray = Image.fromarray(gray, mode="L")
    g_data = oxadel.encode(img_gray, lossless=True)
    assert oxadel.decode(g_data).raw_bytes == img_gray.tobytes()

    # CLI help check
    subprocess.run([sys.executable, "-m", "oxadel.commands", "--help"], check=True, capture_output=True)
    print("Oxadel smoke test passed")


if __name__ == "__main__":
    main()
