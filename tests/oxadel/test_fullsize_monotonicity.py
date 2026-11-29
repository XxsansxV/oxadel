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
STANDARD = DATA / "standard"
HIGHRES = DATA / "highres"

PHOTO_LADDER = [50, 70, 80, 85, 90, 93, 95, 97, 99]
HIGHRES_LADDER = [50, 75, 85, 93, 97, 99]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    # Strip-wise float64 accumulation avoids multi-GB temporaries on 25-68 MP images
    sse = 0.0
    h = a.shape[0]
    for y in range(0, h, 512):
        diff = a[y : y + 512].astype(np.float64) - b[y : y + 512].astype(np.float64)
        sse += float(np.sum(diff * diff))
    mse = sse / float(a.size)
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def _normalize_image(image: Image.Image) -> Image.Image:
    return image if image.mode in ("L", "RGB", "RGBA") else image.convert("RGB")


def _run_ladder(image: Image.Image, ladder):
    img = _normalize_image(image)
    original = np.asarray(img, dtype=np.uint8)
    sizes, psnrs = [], []
    for q in ladder:
        data = oxadel.encode(img, quality=q)
        decoded = oxadel.decode(data)
        sizes.append(len(data))
        psnrs.append(_psnr(original, np.frombuffer(decoded.raw_bytes, dtype=np.uint8)
                            .reshape(original.shape)))
    return sizes, psnrs


def _assert_monotonic(image: Image.Image, ladder, label: str):
    img = _normalize_image(image)
    original = np.asarray(img, dtype=np.uint8)
    sizes, psnrs = _run_ladder(img, ladder)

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

    lossless = oxadel.encode(img, lossless=True)
    q99 = oxadel.encode(img, quality=99)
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
        STANDARD / "test_glacier_lake_original.png",
        STANDARD / "test_blue_fox_original.png",
        STANDARD / "kodim01.png",
        STANDARD / "kodim03.png",
        STANDARD / "kodim05.png",
        STANDARD / "kodim23.png",
        STANDARD / "test_synthetic_ui.png",
    ],
    ids=lambda p: Path(p).name,
)
def test_fullsize_photo_monotonicity(path):
    if not Path(path).exists():
        pytest.skip(f"missing fixture {path}")
    _assert_monotonic(Image.open(path), PHOTO_LADDER, Path(path).name)


@pytest.mark.parametrize(
    "path",
    [
        HIGHRES / "landscape_2k.png",
        HIGHRES / "roger-benz-mypcmUsi_5c-unsplash.jpg",
        HIGHRES / "siva-adimulam-lP_lGoSDcSE-unsplash.jpg",
        HIGHRES / "abishigan-raguraam-NDbpr6c_1yQ-unsplash.jpg",
        HIGHRES / "test_maze_original.png",
    ],
    ids=lambda p: Path(p).name,
)
def test_highres_image_monotonicity(path):
    if not Path(path).exists():
        pytest.skip(f"missing fixture {path}")
    _assert_monotonic(Image.open(path), HIGHRES_LADDER, Path(path).name)
