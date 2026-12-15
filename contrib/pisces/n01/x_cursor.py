"""Read the device's presented pointer pixels, distinct from the X root.

This file also runs alone on the dedicated display. No event injection,
window discovery, cursor name, key state, clipboard or application query.
"""
import base64
import ctypes as c
from hashlib import sha256
import time
import zlib


class CursorImage(c.Structure):
    # Public XFixesCursorImage prefix. Pixels are premultiplied ARGB32
    # values carried in ABI-sized unsigned longs, even on 64-bit Xlib.
    _fields_ = [("x",c.c_short),("y",c.c_short)]+[
        (k,c.c_ushort) for k in ("width","height","xhot","yhot")]+[
        ("serial",c.c_ulong),("pixels",c.POINTER(c.c_ulong))]


class CursorPixels:
    def __init__(self,display):
        self.display = display
        self.cached = None
        x = c.CDLL("libX11.so.6")
        root = x.XDefaultRootWindow
        root.argtypes,root.restype = [c.c_void_p],c.c_ulong
        self.root = root(display)
        query = self.query = x.XQueryPointer
        query.argtypes = [c.c_void_p,c.c_ulong]+[c.POINTER(c.c_ulong)]*2+[
            c.POINTER(c.c_int)]*4+[c.POINTER(c.c_uint)]
        query.restype = c.c_int
        self.read = None
        try:
            fx = c.CDLL("libXfixes.so.3")
            x = c.CDLL("libX11.so.6")
            ext = fx.XFixesQueryExtension
            ext.argtypes = [c.c_void_p,c.POINTER(c.c_int),c.POINTER(c.c_int)]
            ext.restype = c.c_int
            if not ext(display,c.byref(c.c_int()),c.byref(c.c_int())):
                return
            self.free = x.XFree
            self.free.argtypes = [c.c_void_p]
            self.free.restype = c.c_int
            self.read = fx.XFixesGetCursorImage
            self.read.argtypes = [c.c_void_p]
            self.read.restype = c.POINTER(CursorImage)
        except (OSError,AttributeError):
            self.read = None

    def position(self,shape):
        """A missing or unusually large cursor bitmap need not erase its hotspot."""
        root,child,mask = c.c_ulong(),c.c_ulong(),c.c_uint()
        xy = [c.c_int() for _ in range(4)]
        if not self.query(self.display,self.root,c.byref(root),c.byref(child),
                *[c.byref(n) for n in xy],c.byref(mask)):
            return None
        point = [n.value for n in xy[:2]]
        if all(0<=a<n for a,n in zip(point,shape)):
            return dict(point=point,sampled=time.time(),source="XQueryPointer")

    def sample(self,shape):
        if self.read is None:
            return None
        src = self.read(self.display)
        if not src:
            return None
        try:
            taken = time.time()
            pixel = src.contents
            w,h = pixel.width,pixel.height
            if (not 1<=w<=128 or not 1<=h<=128 or not pixel.pixels or
                    not 0<=pixel.x<shape[0] or not 0<=pixel.y<shape[1] or
                    pixel.xhot>=w or pixel.yhot>=h):
                return None
            key = pixel.serial,w,h,pixel.xhot,pixel.yhot
            if self.cached is None or self.cached[0]!=key:
                raw = b"".join((pixel.pixels[i]&0xffffffff).to_bytes(4,"big") for i in range(w*h))
                packed = base64.b64encode(zlib.compress(raw,2)).decode("ascii")
                if len(packed)>16384:
                    return None
                self.cached = key,dict(format="xfixes-argb/1",shape=[w,h],
                                       hot=[pixel.xhot,pixel.yhot],pixels=packed,
                                       sha256=sha256(raw).hexdigest())
            return dict(self.cached[1],point=[pixel.x,pixel.y],sampled=taken)
        finally:
            self.free(src)
