"""
Pillow Plugin for Oxadel (The Citadel of Pixels)
Enables PIL.Image.open("photo.oxd"), PIL.Image.open("photo.oxadel"),
and image.save("output.oxd").
"""

from io import BytesIO
from PIL import Image, ImageFile
from .api import decode, encode

def _accept(prefix: bytes) -> bool:
    return len(prefix) >= 4 and (prefix[:4] == b"OXAD" or prefix[:4] == b"OXIF")

class OxadelImageFile(ImageFile.ImageFile):
    format = "OXADEL"
    format_description = "Oxadel Image Format (.oxd / .oxadel)"

    def _open(self):
        payload = self.fp.read()
        ox_img = decode(payload)
        self._decoded = ox_img.pil
        self._size = self._decoded.size
        self._mode = self._decoded.mode
        if ox_img.metadata:
            self.info["metadata"] = ox_img.metadata
        self.info["was_repaired"] = ox_img.was_repaired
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
    anti_rot = im.encoderinfo.get("anti_rot", False)
    threads = im.encoderinfo.get("threads", 0)

    data = encode(im, quality=quality, lossless=lossless, max_tile=max_tile,
                  anti_rot=anti_rot, threads=threads)
    fp.write(data)

# Register with Pillow
Image.register_open(OxadelImageFile.format, OxadelImageFile, _accept)
Image.register_save(OxadelImageFile.format, _save)
Image.register_extension(OxadelImageFile.format, ".oxd")
Image.register_extension(OxadelImageFile.format, ".oxadel")
Image.register_extension(OxadelImageFile.format, ".oxy")
Image.register_extension(OxadelImageFile.format, ".oxif")
Image.register_mime(OxadelImageFile.format, "image/oxadel")
Image.register_mime(OxadelImageFile.format, "image/oxd")
Image.register_mime(OxadelImageFile.format, "image/oxif")
