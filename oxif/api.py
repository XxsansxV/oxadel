"""
OXIF (OXygen Image Format) Python API
Supports extensions: .oxy, .oxif, .oxygen
"""

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Try loading native liboxif
_lib = None
_lib_paths = [
    Path(__file__).resolve().parent.parent / "liboxif.so",
    Path(__file__).resolve().parent / "liboxif.so",
    Path("/usr/local/lib/liboxif.so"),
    Path("/usr/lib/liboxif.so"),
]

for p in _lib_paths:
    if p.exists():
        try:
            _lib = ctypes.CDLL(str(p))
            break
        except Exception:
            pass

# Tile Codecs
OXIF_CODEC_AUTO = 0
OXIF_CODEC_WAVELET = 1
OXIF_CODEC_PALETTE = 2
OXIF_CODEC_PREDICTIVE = 3
OXIF_CODEC_INTRA_DCT = 3  # Backward-compatible alias
OXIF_CODEC_RAW = 4

# Color Spaces
OXIF_COLOR_AUTO = 0
OXIF_COLOR_GRAY = 1
OXIF_COLOR_RGB = 2
OXIF_COLOR_YCOCG_R = 3
OXIF_COLOR_YCBCR_444 = 4
OXIF_COLOR_YCBCR_420 = 5

# C ABI Structures
class _OxifStatus(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("message", ctypes.c_char * 256),
    ]

class _OxifImageView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_char_p),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint8),
        ("bytes_per_sample", ctypes.c_uint8),
        ("row_stride", ctypes.c_size_t),
    ]

class _OxifEncodeOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("quality", ctypes.c_uint8),
        ("lossless", ctypes.c_uint8),
        ("color_space", ctypes.c_uint8),
        ("tile_codec", ctypes.c_uint8),
        ("max_tile", ctypes.c_uint16),
        ("min_tile", ctypes.c_uint16),
        ("threads", ctypes.c_uint32),
        ("anti_rot", ctypes.c_uint8),
        ("deblock", ctypes.c_uint8),
        ("target_bytes", ctypes.c_uint64),
        ("metadata_json", ctypes.c_char_p),
        ("metadata_len", ctypes.c_size_t),
        ("operation_context", ctypes.c_void_p),
        ("is_cancelled", ctypes.c_void_p),
        ("on_progress", ctypes.c_void_p),
    ]

class _OxifDecodeOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("threads", ctypes.c_uint32),
        ("deblock", ctypes.c_uint8),
        ("target_layer", ctypes.c_uint8),
        ("use_roi", ctypes.c_uint8),
        ("roi_x", ctypes.c_uint32),
        ("roi_y", ctypes.c_uint32),
        ("roi_width", ctypes.c_uint32),
        ("roi_height", ctypes.c_uint32),
        ("max_output_bytes", ctypes.c_uint64),
        ("operation_context", ctypes.c_void_p),
        ("is_cancelled", ctypes.c_void_p),
        ("on_progress", ctypes.c_void_p),
    ]

class _OxifDecodedImage(ctypes.Structure):
    _fields_ = [
        ("pixels", ctypes.POINTER(ctypes.c_uint8)),
        ("pixel_bytes", ctypes.c_size_t),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint8),
        ("bytes_per_sample", ctypes.c_uint8),
        ("bit_depth", ctypes.c_uint8),
        ("was_repaired", ctypes.c_uint8),
        ("metadata_json", ctypes.c_char_p),
        ("metadata_len", ctypes.c_size_t),
    ]

if _lib:
    _lib.oxif_encode_options_init.argtypes = [ctypes.POINTER(_OxifEncodeOptions)]
    _lib.oxif_encode_options_init.restype = None

    _lib.oxif_decode_options_init.argtypes = [ctypes.POINTER(_OxifDecodeOptions)]
    _lib.oxif_decode_options_init.restype = None

    _lib.oxif_encode.argtypes = [
        ctypes.POINTER(_OxifImageView),
        ctypes.POINTER(_OxifEncodeOptions),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _lib.oxif_encode.restype = _OxifStatus

    _lib.oxif_decode.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_OxifDecodeOptions),
        ctypes.POINTER(_OxifDecodedImage),
    ]
    _lib.oxif_decode.restype = _OxifStatus

    _lib.oxif_free_buffer.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    _lib.oxif_free_buffer.restype = None

    _lib.oxif_free_image.argtypes = [ctypes.POINTER(_OxifDecodedImage)]
    _lib.oxif_free_image.restype = None

    _lib.oxif_version_string.argtypes = []
    _lib.oxif_version_string.restype = ctypes.c_char_p

class OXIFImage:
    """Decoded OXIF image container."""
    def __init__(self, pixels: bytes, width: int, height: int, channels: int, bit_depth: int = 8, metadata: str = "", was_repaired: bool = False):
        self.raw_bytes = pixels
        self.width = width
        self.height = height
        self.channels = channels
        self.bit_depth = bit_depth
        self.metadata = metadata
        self.was_repaired = was_repaired

    @property
    def pil(self):
        """Convert to PIL Image."""
        from PIL import Image
        mode_map = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}
        mode = mode_map.get(self.channels, "RGB")
        return Image.frombytes(mode, (self.width, self.height), self.raw_bytes)

    def save(self, fp: Union[str, Path], **kwargs):
        """Save this image to a file."""
        return save(fp, self, **kwargs)

def encode(image: Any, quality: int = 80, lossless: bool = False, max_tile: int = 256,
           anti_rot: bool = False, threads: int = 0, metadata: Optional[str] = None,
           target_bytes: Optional[int] = None, tile_codec: int = 0, color_space: int = 0,
           min_tile: Optional[int] = None) -> bytes:
    """Encode an image (PIL Image, bytes, or OXIFImage) into OXIF (.oxy / .oxif) format.
    
    If target_bytes is provided, native C bisection rate control automatically discovers
    the highest visual quality that stays within the budget.
    """
    if not _lib:
        raise RuntimeError("liboxif native library not loaded")

    from PIL import Image

    if isinstance(image, OXIFImage):
        data = image.raw_bytes
        width, height = image.width, image.height
        channels = image.channels
    elif isinstance(image, Image.Image):
        if image.mode not in ("L", "RGB", "RGBA"):
            image = image.convert("RGB")
        width, height = image.size
        channels = len(image.getbands())
        data = image.tobytes()
    else:
        raise TypeError("Expected PIL Image or OXIFImage")

    view = _OxifImageView()
    view.data = data
    view.width = width
    view.height = height
    view.channels = channels
    view.bytes_per_sample = 1
    view.row_stride = width * channels

    opt = _OxifEncodeOptions()
    _lib.oxif_encode_options_init(ctypes.byref(opt))
    opt.quality = max(1, min(100, int(quality)))
    opt.lossless = 1 if lossless else 0
    opt.max_tile = max(64, min(1024, int(max_tile)))
    if min_tile is not None:
        opt.min_tile = max(16, min(1024, int(min_tile)))
    opt.threads = int(threads)
    opt.anti_rot = 1 if anti_rot else 0
    opt.tile_codec = int(tile_codec)
    opt.color_space = int(color_space)
    opt.target_bytes = int(target_bytes) if target_bytes is not None else 0

    meta_bytes = None
    if metadata:
        meta_bytes = metadata.encode("utf-8")
        opt.metadata_json = meta_bytes
        opt.metadata_len = len(meta_bytes)

    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_size = ctypes.c_size_t(0)

    status = _lib.oxif_encode(ctypes.byref(view), ctypes.byref(opt), ctypes.byref(out_ptr), ctypes.byref(out_size))
    if status.code != 0:
        raise RuntimeError(f"OXIF encoding failed: {status.message.decode('utf-8', errors='replace')}")

    try:
        result = ctypes.string_at(out_ptr, out_size.value)
    finally:
        _lib.oxif_free_buffer(out_ptr)

    return result

def decode(data: bytes) -> OXIFImage:
    """Decode OXIF (.oxy / .oxif) bytes into an OXIFImage."""
    if not _lib:
        raise RuntimeError("liboxif native library not loaded")

    dec_opt = _OxifDecodeOptions()
    _lib.oxif_decode_options_init(ctypes.byref(dec_opt))

    decoded = _OxifDecodedImage()
    status = _lib.oxif_decode(data, len(data), ctypes.byref(dec_opt), ctypes.byref(decoded))
    if status.code != 0:
        raise RuntimeError(f"OXIF decoding failed: {status.message.decode('utf-8', errors='replace')}")

    try:
        raw_pixels = ctypes.string_at(decoded.pixels, decoded.pixel_bytes)
        meta_str = ""
        if decoded.metadata_json:
            meta_str = ctypes.string_at(decoded.metadata_json, decoded.metadata_len).decode("utf-8", errors="replace")

        return OXIFImage(
            pixels=raw_pixels,
            width=decoded.width,
            height=decoded.height,
            channels=decoded.channels,
            bit_depth=decoded.bit_depth,
            metadata=meta_str,
            was_repaired=bool(decoded.was_repaired),
        )
    finally:
        _lib.oxif_free_image(ctypes.byref(decoded))

def open(fp: Union[str, Path]) -> OXIFImage:
    """Open an .oxy, .oxif, or .oxygen image file."""
    with Path(fp).open("rb") as f:
        data = f.read()
    return decode(data)

def save(fp: Union[str, Path], image: Any, **kwargs):
    """Save an image as .oxy or .oxif."""
    data = encode(image, **kwargs)
    with Path(fp).open("wb") as f:
        f.write(data)

def inspect(data: bytes) -> Dict[str, Any]:
    """Inspect OXIF container header without full decode."""
    if len(data) < 64:
        raise ValueError("truncated OXIF file")
    if data[:4] != b"OXIF":
        raise ValueError("not an OXIF container")

    import struct
    version = data[4]
    profile = data[5]
    color_space = data[6]
    depth = data[7]
    channels = data[8]
    flags = data[9]
    width, height = struct.unpack_from("<II", data, 10)
    max_tile = struct.unpack_from("<H", data, 18)[0]
    quality = data[20]
    leaf_count, meta_len, tree_len, shared_len = struct.unpack_from("<IIII", data, 21)
    payload_len = struct.unpack_from("<Q", data, 37)[0]

    cs_names = {0: "auto", 1: "gray", 2: "rgb", 3: "ycocg_r", 4: "ycbcr_444", 5: "ycbcr_420"}

    return {
        "magic": "OXIF",
        "version": version,
        "width": width,
        "height": height,
        "channels": channels,
        "bit_depth": depth,
        "color_space": cs_names.get(color_space, f"unknown({color_space})"),
        "quality": quality,
        "lossless": bool(flags & 1),
        "deblock": bool(flags & 2),
        "anti_rot": bool(flags & 8),
        "leaf_count": leaf_count,
        "max_tile": max_tile,
        "payload_bytes": payload_len,
        "file_size": len(data),
    }
