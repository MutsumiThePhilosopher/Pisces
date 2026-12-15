"""Read foreground hints on an authorized, dedicated X11 display.

Only the active client's public title is read. Keyboard focus can belong
to a child, a transient or a different window. Neither these hints nor
their text participate in input identity, grants or dispatch. Checked
XCB requests handle a window disappearing without a global X error hook.
"""
import ctypes as c
import math
import os
import time
import unicodedata


def window_title(text):
    # Bound a single line of untrusted application text, including bidi controls.
    text = "".join(" " if unicodedata.category(x).startswith("C") else x for x in text)
    return " ".join(text.split()).replace("<|","＜｜")[:160] or None


def window_key(row):
    return tuple(row[k] for k in ("active","focus","relation","title","property")) if row else None


def check_window(row,at):
    if (type(row) is not dict or set(row)!={"version","active","focus","title","property",
            "sampled","relation"} or row["version"]!="x11-foreground/1"
            or any(type(row[k])!=int or not 0<=row[k]<2**32 for k in ("active","focus"))
            or row["active"]==1 or type(at) not in (int,float)
            or type(row["sampled"]) not in (int,float) or not math.isfinite(row["sampled"])
            or not 0<row["sampled"]<8e9 or not 0<=row["sampled"]-at<=.25):
        raise ValueError("unbound window observation")
    title = row["title"]
    if (title is None and row["property"] is not None or title is not None and
            (not row["active"] or type(title)!=str or len(title)>160 or window_title(title)!=title
             or row["property"] not in ("_NET_WM_VISIBLE_NAME","_NET_WM_NAME","WM_NAME"))):
        raise ValueError("invalid active window title")
    active,focus = row["active"],row["focus"]
    allowed = (("none",) if not focus else ("pointer",) if focus==1 else
               ("unknown",) if not active else ("self",) if active==focus else
               ("child","outside","unknown"))
    if row["relation"] not in allowed:
        raise ValueError("inconsistent keyboard focus")


class Foreground:
    """Use the camera connection. No keystroke, hidden window or document queries."""
    def __init__(self,source):
        p,u,b = c.c_void_p,c.c_uint32,c.c_uint8
        self.root = source.root
        self.display = source.display
        def fn(lib,name,restype,*args):
            f = getattr(lib,name)
            f.argtypes,f.restype = args,restype
            return f
        self.conn = fn(c.CDLL("libX11-xcb.so.1"),"XGetXCBConnection",p,p)(self.display)
        if not self.conn:
            raise OSError("no XCB connection")
        self.drop = fn(c.CDLL(None),"free",None,p)
        self.atom = fn(source.x,"XInternAtom",c.c_ulong,p,c.c_char_p,c.c_int)
        self.atoms = {}
        x = c.CDLL("libxcb.so.1")
        # Each checked request returns a cookie consisting of a uint32 sequence.
        for key,args in (("get_property",(b,u,u,u,u,u)),("get_input_focus",()),("query_tree",(u,))):
            setattr(self,key,fn(x,"xcb_"+key,u,p,*args))
            setattr(self,key+"_reply",fn(x,"xcb_"+key+"_reply",p,p,u,c.POINTER(p)))

    def read(self,name,*args):
        sequence = getattr(self,name)(self.conn,*args)
        error = c.c_void_p()
        raw = getattr(self,name+"_reply")(self.conn,sequence,c.byref(error))
        try:
            if error or not raw:
                raise OSError("X11 window changed")
            # All three replies have a 32-byte fixed header in native byte order.
            words = c.cast(raw,c.POINTER(c.c_uint32))
            if name=="get_input_focus":
                return words[2]
            if name=="query_tree":
                return words[3]   # parent only
            bits = c.c_ubyte.from_address(raw+1).value
            units = words[4]
            if bits not in (8,32) or not units:
                return None
            size = units*(bits//8)
            if size>min(640,words[1]*4):
                raise OSError("invalid property length")
            return words[2],bits,c.string_at(raw+32,size)
        finally:
            self.drop(raw)
            self.drop(error)

    def intern(self,name):
        if name not in self.atoms:
            self.atoms[name] = self.atom(self.display,name.encode("ascii"),0)
        return self.atoms[name]

    def prop(self,w,name):
        # Xfwm can append a zero word to the single EWMH window ID.
        length = 1 if name=="_NET_ACTIVE_WINDOW" else 160
        return self.read("get_property",0,w,self.intern(name),0,0,length)

    def inspect(self):
        value = self.prop(self.root,"_NET_ACTIVE_WINDOW")
        if not value or value[:2]!=(33,32) or len(value[2])!=4:  # XA_WINDOW
            return None
        active = c.c_uint32.from_buffer_copy(value[2]).value
        if active==1 or active==self.root:
            return None
        focus = self.read("get_input_focus")
        relation = "unknown"
        if focus<=1:
            relation = "pointer" if focus else "none"
        elif active:
            parent = focus
            for _ in range(16):
                if parent==active:
                    relation = "self" if focus==active else "child"
                    break
                if parent==self.root:
                    relation = "outside"
                    break
                parent = self.read("query_tree",parent)
        title = source = None
        if active:
            for name in ("_NET_WM_VISIBLE_NAME","_NET_WM_NAME","WM_NAME"):
                prop = self.prop(active,name)
                if not prop or prop[1]!=8:
                    continue
                encoding = ("utf-8" if prop[0]==self.intern("UTF8_STRING") else
                            "latin-1" if name=="WM_NAME" and prop[0]==31 else None)
                if encoding:
                    title = window_title(prop[2].split(b"\0",1)[0].decode(encoding,errors="replace"))
                    if title:
                        source = name
                        break
        return dict(version="x11-foreground/1",active=active,focus=focus,title=title,
                    property=source,relation=relation,sampled=time.time())

    def sample(self):
        try:
            return self.inspect()
        except OSError:
            return None


def window_sensor(source,enabled):
    if enabled and os.environ.get("XDG_SESSION_TYPE","").lower()!="wayland" and not os.getenv("WAYLAND_DISPLAY"):
        try:
            return Foreground(source)
        except (AttributeError,OSError):
            pass
    return None


def window_at(sensor,before,at):
    if sensor and before:
        after = sensor.sample()
        if (window_key(before)==window_key(after)
                and at-.25<=before["sampled"]<=at<=after["sampled"]<=at+.25):
            check_window(after,at)
            return after
