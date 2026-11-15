"""
Pillow Plugin for OXIF (OXygen Image Format)
Enables PIL.Image.open("photo.oxy"), PIL.Image.open("photo.oxif"),
and image.save("output.oxy").
"""

from io import BytesIO
from PIL import Image, ImageFile
from .api import decode, encode

def _accept(prefix: bytes) -> bool:
    return len(prefix) >= 4 and prefix[:4] == b"OXIF"

class OxifImageFile(ImageFile.ImageFile):
    format = "OXIF"
    format_description = "OXygen Image Format (.oxy / .oxif)"

    def _open(self):
        payload = self.fp.read()
        oxif_img = decode(payload)
        self._decoded = oxif_img.pil
        self._size = self._decoded.size
        self._mode = self._decoded.mode
        if oxif_img.metadata:
            self.info["metadata"] = oxif_img.metadata
        self.tile = []

    def load(self):
        if getattr(self, "_decoded", None) is not None:
            self.im = self._decoded.im
            self._decoded.readonly = True
        return Image.Image.load(self)

def _save(im: Image.Image, fp, filename):
    quality = im.encoderinfo.get("quality", 80)
    lossless = im.encoderinfo.get("lossless", False)
    max_tile = im.encoderinfo.get("max_tile", 256)

    data = encode(im, quality=quality, lossless=lossless, max_tile=max_tile)
    fp.write(data)

# Register with Pillow
Image.register_open(OxifImageFile.format, OxifImageFile, _accept)
Image.register_save(OxifImageFile.format, _save)
Image.register_extension(OxifImageFile.format, ".oxy")
Image.register_extension(OxifImageFile.format, ".oxif")
Image.register_extension(OxifImageFile.format, ".oxygen")
Image.register_mime(OxifImageFile.format, "image/oxif")
Image.register_mime(OxifImageFile.format, "image/oxygen")
