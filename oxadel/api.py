"""
Oxadel (The Citadel of Pixels) Python API
Supports extensions: .oxd, .oxadel, and legacy .oxy, .oxif
"""

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Try loading native liboxadel
_lib = None
_lib_names = ["liboxadel.so", "liboxadel.dylib", "oxadel.dll", "liboxif.so"]
_root_dir = Path(__file__).resolve().parent.parent
_pkg_dir = Path(__file__).resolve().parent
_lib_paths = []
if os.environ.get("OXADEL_LIB_PATH"):
    _lib_paths.append(Path(os.environ["OXADEL_LIB_PATH"]))
for _base in (
    _root_dir,
    _pkg_dir,
    _root_dir / "cmake-build",
    _root_dir / "build",
    Path("/opt/homebrew/lib"),
    Path("/usr/local/lib"),
    Path("/usr/lib"),
):
    for _name in _lib_names:
        _lib_paths.append(_base / _name)

for p in _lib_paths:
    if p.exists():
        try:
            _lib = ctypes.CDLL(str(p))
            break
        except Exception:
            pass

# Tile Codecs
OXADEL_CODEC_AUTO = 0
OXADEL_CODEC_WAVELET = 1
OXADEL_CODEC_PALETTE = 2
OXADEL_CODEC_PREDICTIVE = 3
OXADEL_CODEC_INTRA_DCT = 3  # Backward-compatible alias
OXADEL_CODEC_RAW = 4

# Color Spaces
OXADEL_COLOR_AUTO = 0
OXADEL_COLOR_GRAY = 1
OXADEL_COLOR_RGB = 2
OXADEL_COLOR_YCOCG_R = 3
OXADEL_COLOR_YCBCR_444 = 4
OXADEL_COLOR_YCBCR_420 = 5

# C ABI Structures
class _OxadelStatus(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("message", ctypes.c_char * 256),
    ]

class _OxadelImageView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint8),
        ("bytes_per_sample", ctypes.c_uint8),
        ("row_stride", ctypes.c_size_t),
    ]

class _OxadelEncodeOptions(ctypes.Structure):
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

class _OxadelDecodeOptions(ctypes.Structure):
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

class _OxadelDecodedImage(ctypes.Structure):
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
    _lib.oxadel_encode_options_init.argtypes = [ctypes.POINTER(_OxadelEncodeOptions)]
    _lib.oxadel_encode_options_init.restype = None

    _lib.oxadel_decode_options_init.argtypes = [ctypes.POINTER(_OxadelDecodeOptions)]
    _lib.oxadel_decode_options_init.restype = None

    _lib.oxadel_encode.argtypes = [
        ctypes.POINTER(_OxadelImageView),
        ctypes.POINTER(_OxadelEncodeOptions),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _lib.oxadel_encode.restype = _OxadelStatus

    _lib.oxadel_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_OxadelDecodeOptions),
        ctypes.POINTER(_OxadelDecodedImage),
    ]
    _lib.oxadel_decode.restype = _OxadelStatus

    _lib.oxadel_free_buffer.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    _lib.oxadel_free_buffer.restype = None

    _lib.oxadel_free_image.argtypes = [ctypes.POINTER(_OxadelDecodedImage)]
    _lib.oxadel_free_image.restype = None

    _lib.oxadel_version_string.argtypes = []
    _lib.oxadel_version_string.restype = ctypes.c_char_p


class OxadelImage:
    """Decoded Oxadel image container."""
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


def encode(image: Any, quality: int = 80, lossless: bool = False, max_tile: int = 0,
           anti_rot: bool = False, threads: int = 0, metadata: Optional[str] = None,
           target_bytes: Optional[int] = None, tile_codec: int = 0, color_space: int = 0,
           min_tile: Optional[int] = None) -> bytes:
    """Encode an image into Oxadel (.oxd / .oxadel) format.
    
    If target_bytes is provided, native C bisection rate control automatically discovers
    the highest visual quality that stays within the budget.
    """
    if not _lib:
        raise RuntimeError("liboxadel native library not loaded")

    from PIL import Image

    if isinstance(image, OxadelImage):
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
        raise TypeError("Expected PIL Image or OxadelImage")

    raw_buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data) if not isinstance(data, bytes) else ctypes.create_string_buffer(data, len(data))
    view = _OxadelImageView()
    view.data = ctypes.addressof(raw_buf)
    view.width = width
    view.height = height
    view.channels = channels
    view.bytes_per_sample = 1
    view.row_stride = width * channels

    opt = _OxadelEncodeOptions()
    _lib.oxadel_encode_options_init(ctypes.byref(opt))
    opt.quality = max(1, min(100, int(quality)))
    opt.lossless = 1 if lossless else 0
    opt.max_tile = 0 if int(max_tile) == 0 else max(64, min(1024, int(max_tile)))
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

    status = _lib.oxadel_encode(ctypes.byref(view), ctypes.byref(opt), ctypes.byref(out_ptr), ctypes.byref(out_size))
    if status.code != 0:
        raise RuntimeError(f"Oxadel encoding failed: {status.message.decode('utf-8', errors='replace')}")

    try:
        result = ctypes.string_at(out_ptr, out_size.value)
    finally:
        _lib.oxadel_free_buffer(out_ptr)

    return result


def decode(data: Union[bytes, bytearray, memoryview], threads: int = 0) -> OxadelImage:
    """Decode an Oxadel (.oxd / .oxadel / legacy .oxy) byte stream."""
    if not _lib:
        raise RuntimeError("liboxadel native library not loaded")

    if not isinstance(data, bytes):
        data = bytes(data)

    opt = _OxadelDecodeOptions()
    _lib.oxadel_decode_options_init(ctypes.byref(opt))
    opt.threads = int(threads)

    out_img = _OxadelDecodedImage()
    in_buf = ctypes.create_string_buffer(data, len(data))

    status = _lib.oxadel_decode(ctypes.addressof(in_buf), len(data), ctypes.byref(opt), ctypes.byref(out_img))
    if status.code != 0:
        raise RuntimeError(f"Oxadel decoding failed: {status.message.decode('utf-8', errors='replace')}")

    try:
        raw_pixels = bytes(ctypes.string_at(out_img.pixels, out_img.pixel_bytes))
        metadata_str = ""
        if out_img.metadata_json and out_img.metadata_len > 0:
            metadata_str = ctypes.string_at(out_img.metadata_json, out_img.metadata_len).decode("utf-8", errors="replace")

        return OxadelImage(
            pixels=raw_pixels,
            width=out_img.width,
            height=out_img.height,
            channels=out_img.channels,
            bit_depth=out_img.bit_depth,
            metadata=metadata_str,
            was_repaired=(out_img.was_repaired != 0),
        )
    finally:
        _lib.oxadel_free_image(ctypes.byref(out_img))


import builtins

def open(fp: Union[str, Path, bytes]):
    """Open an Oxadel image file and return an OxadelImage."""
    if isinstance(fp, (str, Path)):
        with builtins.open(fp, "rb") as f:
            data = f.read()
    else:
        data = fp
    return decode(data)


def save(fp: Union[str, Path], image: Any, **kwargs):
    """Encode image and save to file."""
    data = encode(image, **kwargs)
    with builtins.open(fp, "wb") as f:
        f.write(data)


def inspect(data: bytes) -> Dict[str, Any]:
    """Parse container headers and metadata without full decompression."""
    if len(data) < 20:
        raise ValueError("Header too small")
    magic = data[:4]
    import struct

    if magic in (b"OXAD", b"OXIF"):
        if len(data) < 64:
            raise ValueError("Oxadel header too small")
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
            "magic": magic.decode("ascii", errors="replace"),
            "version": version,
            "profile": "Resilient (Anti-Rot)" if profile == 2 else "Standard",
            "width": width,
            "height": height,
            "dimensions": f"{width}x{height}",
            "channels": channels,
            "depth": depth,
            "bit_depth": depth,
            "color_space": cs_names.get(color_space, f"unknown({color_space})"),
            "lossless": bool(flags & 1),
            "deblock": bool(flags & 2),
            "anti_rot": bool(flags & 8),
            "quality": quality,
            "max_tile": max_tile,
            "leaf_count": leaf_count,
            "metadata_len": meta_len,
            "payload_len": payload_len,
            "payload_bytes": payload_len,
            "file_size": len(data),
        }
    elif magic == b"WIM3":
        if len(data) < 32:
            raise ValueError("WIM3 header too small")
        depth = 8 if data[6] == 0 else 16
        channels = data[7]
        width, height = struct.unpack_from("<II", data, 8)
        max_tile = struct.unpack_from("<H", data, 16)[0]
        quality = data[18]
        lossless = bool(data[19])
        return {
            "magic": "WIM3",
            "version": 3,
            "profile": "WIM3",
            "width": width,
            "height": height,
            "dimensions": f"{width}x{height}",
            "channels": channels,
            "depth": depth,
            "bit_depth": depth,
            "color_space": "ycocg_r" if lossless else "wavelet",
            "lossless": lossless,
            "deblock": False,
            "anti_rot": False,
            "quality": quality,
            "max_tile": max_tile,
            "leaf_count": 0,
            "metadata_len": 0,
            "payload_len": len(data) - 32,
            "payload_bytes": len(data) - 32,
            "file_size": len(data),
        }
    elif magic == b"WIM2":
        if len(data) < 24:
            raise ValueError("WIM2 header too small")
        width, height = struct.unpack_from("<II", data, 4)
        channels = data[12]
        return {
            "magic": "WIM2",
            "version": 2,
            "profile": "WIM2",
            "width": width,
            "height": height,
            "dimensions": f"{width}x{height}",
            "channels": channels,
            "depth": 8,
            "bit_depth": 8,
            "color_space": "wim2",
            "lossless": True,
            "deblock": False,
            "anti_rot": False,
            "quality": 100,
            "max_tile": 256,
            "leaf_count": 0,
            "metadata_len": 0,
            "payload_len": len(data) - 24,
            "payload_bytes": len(data) - 24,
            "file_size": len(data),
        }
    else:
        raise ValueError(f"Not an Oxadel / OXIF container (magic: {magic})")

# Backward compatibility alias
OXIFImage = OxadelImage
