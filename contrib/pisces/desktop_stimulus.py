"""Separate test producer for a private X11 desktop with PulseAudio."""
from ctypes import CDLL, c_char_p, c_int, c_uint, c_ulong, c_void_p
import math
import random
import subprocess
import time
from array import array


def trial():
    lib = CDLL("libX11.so.6")

    def bind(name, result, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
        return fn

    display = bind("XOpenDisplay", c_void_p, c_char_p)(None)
    if not display:
        raise RuntimeError("no display")
    root = bind("XDefaultRootWindow", c_ulong, c_void_p)(display)
    new = bind("XCreateSimpleWindow", c_ulong, c_void_p, c_ulong, c_int, c_int,
               c_uint, c_uint, c_uint, c_ulong, c_ulong)
    show = bind("XMapWindow", c_int, c_void_p, c_ulong)
    paint = bind("XSetWindowBackground", c_int, c_void_p, c_ulong, c_ulong)
    clear = bind("XClearWindow", c_int, c_void_p, c_ulong)
    flush = bind("XFlush", c_int, c_void_p)
    # Use window-manager position hints to avoid covering a central login window.
    from ctypes import c_long
    hints = bind("XSetWMNormalHints", None, c_void_p, c_ulong, c_void_p)
    windows = []
    for x in (96, 1184):
        window = new(display, root, x, 620, 96, 96, 0, 0, 0)
        geometry = (c_long*32)(1)
        hints(display, window, geometry)
        show(display, window)
        windows.append(window)
    flush(display)
    time.sleep(3)
    rng = random.Random(914)
    colors = [0, 0]
    try:
        for _ in range(4):
            order = [0, 1]*4
            rng.shuffle(order)
            for key in order:
                samples = array("h", (int(4200*math.sin(math.tau*(440 << key)*i/16000)) for i in range(2400)))
                p = subprocess.Popen(["pacat", "-d", "pisces", "--playback", "--raw", "--rate=16000",
                                      "--format=s16le", "--channels=1", "--latency-msec=40"], stdin=subprocess.PIPE)
                colors[key] ^= 0xffffff
                paint(display, windows[key], colors[key])
                clear(display, windows[key])
                flush(display)
                p.communicate(samples.tobytes(), timeout=3)
                if p.returncode:
                    raise RuntimeError("tone playback failed")
                time.sleep(.66)
    finally:
        bind("XCloseDisplay", c_int, c_void_p)(display)


if __name__ == "__main__":
    trial()
