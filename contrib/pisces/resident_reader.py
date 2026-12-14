"""One explicitly scoped Tesseract 5 reader for small offline test patches.

The object stays in a disposable worker. Its end-of-session RSS is not a
promise of memory reclamation until the worker itself exits.
"""
from ctypes import CDLL, c_char_p, c_int, c_void_p, string_at

import numpy as np
from PIL import Image


def library():
    # libtesseract 5 capi.h. Never pass pixels via null-terminated text.
    lib = CDLL("libtesseract.so.5")
    for name, output, inputs in (
        ("TessBaseAPICreate", c_void_p, []),
        ("TessBaseAPIInit3", c_int, [c_void_p, c_char_p, c_char_p]),
        ("TessBaseAPISetPageSegMode", None, [c_void_p, c_int]),
        ("TessBaseAPISetImage", None, [c_void_p, c_void_p, c_int, c_int, c_int, c_int]),
        ("TessBaseAPIGetUTF8Text", c_void_p, [c_void_p]),
        ("TessBaseAPIMeanTextConf", c_int, [c_void_p]),
        ("TessDeleteText", None, [c_void_p]),
        ("TessBaseAPIClear", None, [c_void_p]),
        ("TessBaseAPIDelete", None, [c_void_p]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = output, inputs
    return lib


class Reader:
    def __init__(self, language):
        if language not in ("eng", "chi_sim"):
            raise ValueError("unsupported language")
        self.lib = library()
        self.handle = self.lib.TessBaseAPICreate()
        if not self.handle:
            raise MemoryError("could not allocate Tesseract reader")
        if self.lib.TessBaseAPIInit3(self.handle, None, language.encode()):
            self.close()
            raise RuntimeError("Tesseract init failed")
        self.lib.TessBaseAPISetPageSegMode(self.handle, 6)

    def close(self):
        if self.handle:
            self.lib.TessBaseAPIDelete(self.handle)
            self.handle = None

    def read(self, pixels, *, scale=2):
        if not self.handle:
            raise RuntimeError("reader is closed")
        if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3
                or not 0 < pixels.size <= 290*84*3):
            raise ValueError("expected one RGB patch within the readout budget")
        if type(scale) is not int or scale not in (1, 2, 3, 4):
            raise ValueError("unsupported OCR scale")
        source = Image.fromarray(pixels)
        image = source.resize((scale*source.width, scale*source.height))
        data = image.tobytes()
        self.lib.TessBaseAPISetImage(self.handle, data, image.width, image.height, 3, 3*image.width)
        result = None
        try:
            result = self.lib.TessBaseAPIGetUTF8Text(self.handle)
            if not result:
                raise RuntimeError("OCR failed")
            return string_at(result).decode().strip(), self.lib.TessBaseAPIMeanTextConf(self.handle)
        finally:
            if result:
                self.lib.TessDeleteText(result)
            self.lib.TessBaseAPIClear(self.handle)
