"""A *synthetic* reference pattern on XFCE/VTE, never a real client or login.

Only launch via deploy/desktop-lab --terminal. Xvfb has an empty desktop,
an unprivileged user, no network and no user configuration. Capture no data
outside this namespace. Do not write, print or return screen pixels.
"""
import ctypes as c
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve()
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE))
from pisces_h01 import qr
from pisces_h01.codec import canonical, require

LABEL=b"Pisces H01 - plain terminal calibration - no link, account or login"
CASES=((37,24),(41,32))
PATTERNS=HERE.with_name("terminal-patterns.txt")


def generate():
    """Reproduce the tracked synthetic masks locally with libqrencode 4."""
    class Code(c.Structure):
        _fields_=(("version",c.c_int),("width",c.c_int),("data",c.POINTER(c.c_ubyte)))
    lib=c.CDLL("libqrencode.so.4")
    lib.QRcode_encodeData.restype=c.POINTER(Code)
    lib.QRcode_encodeData.argtypes=(c.c_int,c.c_char_p,c.c_int,c.c_int)
    lib.QRcode_free.argtypes=(c.POINTER(Code),)
    for n,_ in CASES:
        ref=lib.QRcode_encodeData(len(LABEL),LABEL,(n-17)//4,1)
        require(ref and ref.contents.width==n,"size")
        try:
            print(f"PISCES-H01-TEST-{n}")
            for y in range(n):
                print("".join(".#"[ref.contents.data[y*n+x]&1] for x in range(n)))
        finally:
            lib.QRcode_free(ref)


def pattern(n):
    rows=PATTERNS.read_text().splitlines()
    start=rows.index(f"PISCES-H01-TEST-{n}")+1
    values=tuple(bytes(".#".index(ch) for ch in row) for row in rows[start:start+n])
    require(len(values)==n and qr.pattern(values),"pattern")
    return values


def show(index):
    n,rows=CASES[index]
    cli=runpy.run_path(str(BASE/"deploy/qq-scan"))
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as tty:
        tty.connect("/tmp/lab/screen")
        tty.send(bytes([int(os.isatty(i)) for i in (0,1,2)]))
        size=cli["console"]()
        tty.send(bytes(size))
        require(size.columns==80 and size.lines==rows,"terminal_geometry")
        q=pattern(n)
        tty.send(b"Q"+bytes([n])+b"".join(q))
        require(cli["receive"](tty,True)=="transition","state")
        tty.send(b"restored")
        tty.settimeout(8)
        require(tty.recv(12)==b"cleared","screen_still_present")


def find(lib,gdk):
    # This Xvfb server belongs solely to the networkless namespace. The
    # only application here is a fresh terminal showing the static mask.
    screen=gdk.get_default_root_window()
    width,height=screen.get_width(),screen.get_height()
    require((width,height)==(1280,900),"screen")
    img=gdk.pixbuf_get_from_window(screen,0,0,width,height)
    rgb=img.get_pixels()
    # R=G=B for QR data. Read just one plane. No stored images.
    span,channels=img.get_rowstride(),img.get_n_channels()
    data=b"".join(rgb[k*span:k*span+width*channels:channels] for k in range(height))
    return qr.bounds(data,width,height,lib)


def monitor():
    import gi
    gi.require_version("Gdk","3.0")
    from gi.repository import Gdk
    lib=Path("/typelibs/libzbar.so.0.3.0")
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as srv:
        srv.bind("/tmp/lab/screen")
        srv.settimeout(8)
        srv.listen(1)
        for i,(n,rows) in enumerate(CASES):
            gray,w=qr.raster(pattern(n))
            require(qr.bounds(gray,w,w,lib) is not None, "reference")
            term=subprocess.Popen(["/usr/bin/xfce4-terminal","--disable-server",
                                   "--geometry=80x"+str(rows),"--working-directory=/tmp/lab",
                                   "-x","/usr/bin/python3","-IB",str(HERE),"--child",str(i)],stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                conn,_=srv.accept()
                with conn:
                    conn.settimeout(6)
                    require(conn.recv(8)==bytes([1]*3),"tty")
                    require(conn.recv(8)==bytes([80,rows]),"terminal_size")
                    frame=conn.recv(4000)
                    require(frame==b"Q"+bytes([n])+b"".join(pattern(n)),"synthetic")
                    require(find(lib,Gdk) is None,"initial_display")
                    conn.send(frame)
                    deadline=time.monotonic()+6
                    result=None
                    while time.monotonic()<deadline and result is None:
                        time.sleep(.15)
                        result=find(lib,Gdk)
                    require(result,"rendered_pattern_not_readable")
                    x1,y1,x2,y2=result
                    conn.send(b"transition")
                    require(conn.recv(20)==b"restored","response")
                    # Confirm the reference disappeared with the terminal
                    # process still running and its child waiting for us.
                    time.sleep(.2)
                    require(find(lib,Gdk) is None and term.poll() is None,"not_cleared")
                    conn.send(b"cleared")
                require(term.wait(timeout=6)==0,"terminal_exit")
                time.sleep(.15)
                require(find(lib,Gdk) is None,"residual")
                print(canonical(dict(isolated=True,application="xfce4-terminal",real_login=False,
                                     modules=n,columns=80,rows=rows,width=x2-x1,height=y2-y1,
                                     scannable=True,restored=True,cleared_before_exit=True)),flush=True)
            finally:
                if term.poll() is None:
                    term.terminate()
                    term.wait(timeout=3)


if __name__=="__main__":
    if sys.argv[1:]==["--generate-synthetic"] and os.geteuid()>0:
        generate()
        sys.exit(0)
    require(sys.flags.isolated and os.geteuid()>0 and socket.gethostname()=="h01-desktop-test"
            and Path.cwd()==Path("/tmp/lab") and not Path("/opt/QQ").exists()
            and {n for i,n in socket.if_nameindex()}<={"lo"} and os.environ["DISPLAY"].startswith(":"),
            "private_desktop_required")
    if len(sys.argv)==3 and sys.argv[1]=="--child":
        show(int(sys.argv[2]))
    else:
        require(len(sys.argv)==1,"args")
        monitor()
