"""Test equipment for an empty Xvfb display. No window data reaches the learner."""
import ctypes as c
import os
import time

from PIL import Image,ImageGrab
import numpy as np

from surface_lab import guard


W,H = 800,500
WHEEL = (4,5,6,7)


def function(lib,name,types,result=c.c_int):
    f = getattr(lib,name)
    f.argtypes = types
    f.restype = result
    return f


class Display:
    def __init__(self):
        guard()
        x = c.CDLL("libX11.so.6")
        xt = c.CDLL("libXtst.so.6")
        pointer,number,index,flag = c.c_void_p,c.c_int,c.c_ulong,c.c_uint
        self.display = function(x,"XOpenDisplay",[c.c_char_p],pointer)(None)
        if not self.display:
            raise OSError("virtual desktop unavailable")
        self.sync = function(x,"XSync",[pointer,number])
        self.button = function(xt,"XTestFakeButtonEvent",[pointer,flag,number,index])
        self.move = function(xt,"XTestFakeMotionEvent",[pointer,number,number,number,index])
        self.server = function(x,"XDefaultRootWindow",[pointer],index)(self.display)
        self.resize = function(x,"XMoveResizeWindow",[pointer,index,number,number,flag,flag])
        self.children = function(x,"XQueryTree",[pointer,index,c.POINTER(index),c.POINTER(index),
                                                c.POINTER(c.POINTER(index)),c.POINTER(flag)])
        self.free = function(x,"XFree",[pointer])
        self.geometry = function(x,"XGetGeometry",[pointer,index,c.POINTER(index),c.POINTER(number),
                                 c.POINTER(number)]+4*[c.POINTER(flag)])
        args = [pointer,c.POINTER(c.c_ubyte),number]
        self.get = function(x,"XGetPointerMapping",args)
        self.set = function(x,"XSetPointerMapping",args)
        self.base = self.mapping()
        if self.base[:7]!=list(range(1,8)):
            raise ValueError("expected fresh device")
        self.profile = 1
        self.position(0,0)

    def mapping(self):
        codes = (c.c_ubyte*256)()
        size = self.get(self.display,codes,len(codes))
        return list(codes[:size])

    def natural(self,polarity):
        """Change the device mapping inside this disposable X server only."""
        codes = self.base[:]
        if polarity==-1:
            codes[3:7] = [5,4,7,6]
        elif polarity!=1:
            raise ValueError("invalid device")
        rc = self.set(self.display,(c.c_ubyte*len(codes))(*codes),len(codes))
        if rc or self.mapping()!=codes:
            raise ValueError("mapping not applied")
        self.profile = polarity

    def windows(self):
        """Use only to place a lab window. No handles in the saved stream."""
        root,parent = c.c_ulong(),c.c_ulong()
        items,count = c.POINTER(c.c_ulong)(),c.c_uint()
        if not self.children(self.display,self.server,c.byref(root),c.byref(parent),
                             c.byref(items),c.byref(count)):
            raise OSError("lab window discovery failed")
        try:
            ids = list(items[:count.value]) if count.value else []
        finally:
            if items:
                self.free(items)
        result = []
        for win in ids:
            fields = [c.c_int(),c.c_int()]+[c.c_uint() for _ in range(4)]
            if self.geometry(self.display,win,c.byref(root),*[c.byref(v) for v in fields]):
                a,b,w,h,_,_ = (v.value for v in fields)
                if w>=120 and h>=80:
                    result.append((win,(a,b,w,h)))
        return result

    def place(self,win,rect):
        self.resize(self.display,win,*rect)
        self.sync(self.display,0)

    def position(self,x,y):
        if not (0<=x<W and 0<=y<H) or not self.move(self.display,0,x,y,0):
            raise ValueError("pointer must be in the virtual screen")

    def press(self,key,down):
        if not self.button(self.display,key,int(down),0):
            raise RuntimeError("device error")

    def perform(self,command):
        """(normalized x,y, wheel x,y, contact, normalized dx,dy) or all-zero wait."""
        if len(command)!=7 or not all(np.isfinite(v) for v in command):
            raise ValueError("invalid motor input")
        x,y,h,v,press,dx,dy = command
        if (press not in (0,1) or h*v or (h or v) and press or
                int(h)!=h or int(v)!=v or max(abs(h),abs(v))>6):
            raise ValueError("invalid motion")
        if any(command):
            a,b = int(x*W),int(y*H)
            self.position(a,b)
            if h or v:
                for _ in range(abs(int(h or v))):
                    key = (6 if h else 4)+int((h or v)>0)
                    self.press(key,True)
                    self.press(key,False)
            if press:
                self.press(1,True)
                try:
                    if dx or dy:
                        for i in range(1,7):
                            self.position(a+round(dx*W*i/6),b+round(dy*H*i/6))
                finally:
                    self.press(1,False)
        self.sync(self.display,0)

    def see(self,dest=None):
        frame = ImageGrab.grab(xdisplay=os.environ["DISPLAY"])
        if frame.mode!="RGB" or frame.size!=(W,H):
            raise ValueError("wrong screen")
        if dest is not None:
            frame.save(dest)
        return np.asarray(frame.resize((160,100),Image.Resampling.BOX))

    def locate(self,exclude,timeout=6):
        end = time.monotonic()+timeout
        while time.monotonic()<end:
            choices = [i for i,rect in self.windows() if i not in exclude]
            if choices:
                return choices[-1]
            time.sleep(.03)
        raise TimeoutError("lab window did not appear")
