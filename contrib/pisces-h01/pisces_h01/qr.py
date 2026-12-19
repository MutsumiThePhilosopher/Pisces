"""Local QR image geometry only. No payload extraction, URI handling or network calls.

The camera is a private official-client login screen. Callers must never persist
a frame or a terminal image, or use an unrelated window as input.
"""
from __future__ import annotations

import ctypes as c
from pathlib import Path


class Unavailable(Exception):
    pass


def check(value, code):
    if not value:
        raise Unavailable(code)


def bounds(buf, width, height, library):
    """Return unique QR corners from an 8-bit image. Do not fetch decoded data."""
    check(0 < width <= 1600 and 0 < height <= 1200 and len(buf)==width*height, "frame_size")
    check(isinstance(library, Path) and library.is_absolute(), "library")
    lib = c.CDLL(str(library))
    v, u = c.c_void_p, c.c_uint

    def fn(name, result, *args):
        f = getattr(lib,"zbar_"+name)
        f.restype, f.argtypes = result, args
        return f

    s = fn("image_scanner_create",v)()
    check(s,"scanner")
    try:
        p = fn("image_create",v)()
        check(p,"buffer")
        try:
            fn("image_scanner_set_config",c.c_int,v,c.c_int,c.c_int,c.c_int)(s,0,0,0)
            fn("image_scanner_set_config",c.c_int,v,c.c_int,c.c_int,c.c_int)(s,64,0,1)
            fn("image_set_format",None,v,c.c_ulong)(p,0x30303859)  # Y800
            fn("image_set_size",None,v,u,u)(p,width,height)
            fn("image_set_data",None,v,c.c_char_p,c.c_ulong,v)(p,buf,len(buf),None)
            found = fn("scan_image",c.c_int,v,v)(s,p)
            if found <= 0:
                return None
            symbol = fn("image_first_symbol",v,v)(p)
            check(found==1 and symbol and fn("symbol_get_type",c.c_int,v)(symbol)==64
                  and fn("symbol_get_loc_size",u,v)(symbol)==4, "ambiguous_code")
            x,y = [[fn("symbol_get_loc_"+k,c.c_int,v,u)(symbol,j) for j in range(4)]
                   for k in ("x","y")]
            check(0<=min(x)<max(x)<width and 0<=min(y)<max(y)<height, "geometry")
            return min(x),min(y),max(x),max(y)
        finally:
            fn("image_destroy",None,v)(p)
    finally:
        fn("image_scanner_destroy",None,v)(s)


def finder_cells(n):
    for ox,oy in ((0,0),(0,n-7),(n-7,0)):
        for y in range(7):
            for x in range(7):
                yield ox+x, oy+y, int(max(abs(y-3),abs(x-3))!=2)


def pattern(q):
    """Finder squares and the two timing patterns determine the module pitch."""
    n = len(q)
    return all(q[y][x]==b for x,y,b in finder_cells(n)) and all(
        q[6][i]==q[i][6]==(i%2==0) for i in range(8,n-8))


def square(gray, width, box):
    left, top, right, bottom = box
    size = right-left
    check(110<=size<=360 and abs(size-(bottom-top))<=3, "unexpected_size")
    options = []
    for n in range(21,min(size//2,97)+1,4):
        xs = [left + int((x+.5)*(right-left)/n) for x in range(n)]
        ys = [top + int((y+.5)*(bottom-top)/n) for y in range(n)]
        q = [bytearray(gray[y*width+x]<170 for x in xs) for y in ys]
        # A stylised frame may use circles or a logo in the three positional
        # marks. Only normalise those fixed patterns. No data or timing cells
        # may be replaced. Reject any ambiguous pitch or undecodable result.
        bad = sum(q[y][x]!=b for x,y,b in finder_cells(n))
        for x,y,b in finder_cells(n):
            q[y][x]=b
        if bad<=60 and pattern(q):
            options.append(tuple(map(bytes,q)))
    check(len(options)==1,"module_pitch")
    return options[0]


def margin(q):
    n = len(q)
    check(21<=n<=97 and (n-21)%4==0 and all(len(row)==n and max(row)<=1 for row in q)
          and pattern(q), "not_a_code")
    white = bytes(n+8)
    return (white,)*4+tuple(bytes(4)+row+bytes(4) for row in q)+(white,)*4


def raster(q, scale=5):
    rows = margin(q)
    image = b"".join((b"".join(bytes([0 if x else 255])*scale for x in row))*scale for row in rows)
    return image, scale*len(rows)


def lines(q):
    # A terminal cell is usually twice as tall as it is wide. Emit two
    # square modules per cell with an extra white row below the quiet zone.
    rows = margin(q)+(bytes(len(q)+8),)
    chars = " ▄▀█"
    return ["".join(chars[2*a+b] for a,b in zip(u,v)) for u,v in zip(rows[::2],rows[1::2])]


def sample(gray, width, height, library):
    rect = bounds(gray,width,height,library)
    if rect is None:
        return None
    q = square(gray,width,rect)
    img, n = raster(q)
    check(bounds(img,n,n,library) is not None, "not_scannable")
    return q


def terminal(q, columns, rows):
    """Return a short-lived high-contrast frame for an operator's tty."""
    grid = lines(q)
    check(columns>=len(grid[0])+2 and rows>=len(grid)+1,"terminal_too_small")
    # Use the alternate screen and no line wider than the terminal. The
    # caller restores it before printing any status or accepting commands.
    return ("\x1b[?1049h\x1b[?25l\x1b[H\x1b[2J\x1b[38;2;0;0;0;48;2;255;255;255m"
            + "\r\n".join(grid) + "\x1b[0m").encode()


RESTORE = b"\x1b[0m\x1b[2J\x1b[H\x1b[?25h\x1b[?1049l"
