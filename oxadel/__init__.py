"""
Oxadel - The Citadel of Pixels
Official Extensions: .oxd (everyday standard), .oxadel (formal / archival)
"""

from .api import (
    OXADEL_CODEC_AUTO,
    OXADEL_CODEC_INTRA_DCT,
    OXADEL_CODEC_PALETTE,
    OXADEL_CODEC_PREDICTIVE,
    OXADEL_CODEC_RAW,
    OXADEL_CODEC_WAVELET,
    OXADEL_COLOR_AUTO,
    OXADEL_COLOR_GRAY,
    OXADEL_COLOR_RGB,
    OXADEL_COLOR_XYB,
    OXADEL_COLOR_YCBCR_420,
    OXADEL_COLOR_YCBCR_444,
    OXADEL_COLOR_YCOCG_R,
    OxadelImage,
    decode,
    encode,
    inspect,
    open,
    save,
)

__version__ = "1.0.0"

# Auto-register Pillow plugin if Pillow is installed
try:
    from . import pillow_plugin  # noqa: F401
except ImportError:
    pass

__all__ = [
    "OxadelImage",
    "encode",
    "decode",
    "open",
    "save",
    "inspect",
    "__version__",
    "OXADEL_CODEC_AUTO",
    "OXADEL_CODEC_WAVELET",
    "OXADEL_CODEC_PALETTE",
    "OXADEL_CODEC_PREDICTIVE",
    "OXADEL_CODEC_INTRA_DCT",
    "OXADEL_CODEC_RAW",
    "OXADEL_COLOR_AUTO",
    "OXADEL_COLOR_GRAY",
    "OXADEL_COLOR_RGB",
    "OXADEL_COLOR_YCOCG_R",
    "OXADEL_COLOR_YCBCR_444",
    "OXADEL_COLOR_YCBCR_420",
    "OXADEL_COLOR_XYB",
]
