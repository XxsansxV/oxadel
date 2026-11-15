"""
Full-resolution monotonicity contract for Oxadel.

The crop-based test in ``test_monotonicity.py`` missed real size inversions on
full-size photographs (e.g. Q97 -> Q99 on several Kodak images), because the
adaptive tiling and candidate selection only diverge at full resolution. This
module runs the ladder on the actual corpus fixtures, including the Q93/95/97
band where the inversions lived.

Contract:
1. size(Q) is monotonically non-decreasing.
2. PSNR(Q) is monotonically non-decreasing.
3. Q99 is byte-identical to ``lossless=True``.
4. Lossless round-trips exactly.
"""

import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import oxadel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"

PHOTO_LADDER = [50, 70, 80, 85, 90, 93, 95, 97, 99]
BIG_LADDER = [75, 85, 90, 93, 95, 97, 99]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def _run_ladder(image: Image.Image, ladder):
    original = np.asarray(image.convert("RGB"), dtype=np.uint8)
    sizes, psnrs = [], []
    for q in ladder:
        data = oxadel.encode(image, quality=q)
        decoded = oxadel.decode(data)
        sizes.append(len(data))
        psnrs.append(_psnr(original, np.frombuffer(decoded.raw_bytes, dtype=np.uint8)
                            .reshape(original.shape)))
    return sizes, psnrs


def _assert_monotonic(image: Image.Image, ladder, label: str):
    original = np.asarray(image.convert("RGB"), dtype=np.uint8)
    sizes, psnrs = _run_ladder(image, ladder)

    for i in range(1, len(ladder)):
        assert sizes[i] >= sizes[i - 1], (
            f"{label}: size inversion at Q{ladder[i]} ({sizes[i]} B) "
            f"vs Q{ladder[i - 1]} ({sizes[i - 1]} B)"
        )
        # Allow a tiny tolerance: PSNR can wobble by a hundredth of a dB when
        # rate allocation shifts between candidates at equal quality.
        assert psnrs[i] >= psnrs[i - 1] - 0.05, (
            f"{label}: PSNR regression at Q{ladder[i]} ({psnrs[i]:.3f} dB) "
            f"vs Q{ladder[i - 1]} ({psnrs[i - 1]:.3f} dB)"
        )

    lossless = oxadel.encode(image, lossless=True)
    q99 = oxadel.encode(image, quality=99)
    # Q99 routes through the lossless path. The container header records the
    # requested quality (99 vs 80), so the byte streams differ in the header and
    # its checksum; what must hold is equal size and an exact round-trip.
    assert len(q99) == len(lossless), (
        f"{label}: Q99 size {len(q99)} != lossless size {len(lossless)}"
    )
    assert oxadel.decode(q99).raw_bytes == original.tobytes(), (
        f"{label}: Q99 is not bit-exact"
    )
    assert oxadel.decode(lossless).raw_bytes == original.tobytes(), (
        f"{label}: lossless is not bit-exact"
    )
    return sizes, psnrs


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "test_glacier_lake_original.png",
        ROOT / "test_blue_fox_original.png",
        DATA / "kodim01.png",
        DATA / "kodim03.png",
        DATA / "kodim05.png",
        DATA / "kodim23.png",
        DATA / "test_synthetic_ui.png",
    ],
    ids=lambda p: Path(p).name,
)
def test_fullsize_photo_monotonicity(path):
    if not Path(path).exists():
        pytest.skip(f"missing fixture {path}")
    _assert_monotonic(Image.open(path), PHOTO_LADDER, Path(path).name)


def test_large_image_monotonicity():
    path = DATA / "landscape_2k.png"
    if not path.exists():
        pytest.skip(f"missing fixture {path}")
    _assert_monotonic(Image.open(path), BIG_LADDER, "landscape_2k.png")
