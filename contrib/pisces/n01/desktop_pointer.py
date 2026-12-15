"""X11 device for a dedicated account. Only a bounded pointer capability.

The operator sets which local windows accept a button. Window metadata are
used for authority checks only, never for interpretation, aiming or replies.
No keyboard, menus by name, system commands, document API or clipboard.
"""
import base64
import ctypes as c
import time
import zlib

if __package__:
    from .desktop_readonly import view
    from .pointer import validate,check_pixels


def bind(lib,key,types,result=c.c_int):
    method = getattr(lib,key)
    method.argtypes = types
    method.restype = result
    return method


class Hint(c.Structure):
    _fields_ = [("name",c.c_void_p),("kind",c.c_void_p)]


class Pointer:
    def __init__(self):
        x = c.CDLL("libX11.so.6")
        xt = c.CDLL("libXtst.so.6")
        p,i,w,u = c.c_void_p,c.c_int,c.c_ulong,c.c_uint
        self.root = bind(x,"XDefaultRootWindow",[p],w)
        self.sync = bind(x,"XSync",[p,i])
        self.free = bind(x,"XFree",[p])
        self.close = bind(x,"XCloseDisplay",[p])
        self.translate = bind(x,"XTranslateCoordinates",[p,w,w,i,i,c.POINTER(i),c.POINTER(i),c.POINTER(w)])
        self.probe = bind(x,"XGetClassHint",[p,w,c.POINTER(Hint)])
        self.query = bind(x,"XQueryPointer",[p,w,c.POINTER(w),c.POINTER(w)]+4*[c.POINTER(i)]+[c.POINTER(u)])
        self.motion = bind(xt,"XTestFakeMotionEvent",[p,i,i,i,w])
        self.press = bind(xt,"XTestFakeButtonEvent",[p,u,i,w])
        self.d = bind(x,"XOpenDisplay",[c.c_char_p],p)(None)
        if not self.d:
            raise OSError("no_screen")
        self.window = self.root(self.d)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close(self.d)

    def position(self):
        root,child = c.c_ulong(),c.c_ulong()
        xy = [c.c_int() for _ in range(4)]
        mask = c.c_uint()
        if not self.query(self.d,self.window,c.byref(root),c.byref(child),
                          *[c.byref(a) for a in xy],c.byref(mask)):
            raise OSError("pointer_unavailable")
        if mask.value & 0x1fed:   # buttons, shift, control, alt, and command modifiers
            raise ValueError("pointer_busy")
        return [xy[0].value,xy[1].value]

    def surface(self,x,y):
        window = self.window
        for _ in range(16):
            child,a,b = c.c_ulong(),c.c_int(),c.c_int()
            if not self.translate(self.d,self.window,window,x,y,c.byref(a),c.byref(b),c.byref(child)):
                break
            if not child.value:
                break
            window = child.value
            info = Hint()
            if self.probe(self.d,window,c.byref(info)):
                try:
                    if info.kind:
                        return window,c.string_at(info.kind).decode("utf-8",errors="replace").casefold()
                finally:
                    for k in [info.name,info.kind]:
                        if k:
                            self.free(k)
        return window,None

    def tap(self,key):
        try:
            if not self.press(self.d,key,1,0):
                raise OSError("button_unconfirmed")
        finally:
            if not self.press(self.d,key,0,0):
                raise OSError("release_unconfirmed")
            self.sync(self.d,0)


def screen():
    reading,picture = view({})
    return reading,picture,zlib.decompress(base64.b64decode(picture["rgb"],validate=True))


def device(spec,permitted,execution):
    reply = dict(id=spec["id"])
    if spec["tool"]=="look":
        result,block = view(spec["args"])
        with Pointer() as mouse:
            result["cursor"] = mouse.position()
        return dict(reply,status="ok",result=result,picture=block)
    if spec["tool"]!="mouse":
        raise ValueError("not_granted")
    args = spec["args"]
    validate(args)
    anchor = spec["anchor"]
    x,y = args["x"],args["y"]
    action = args["action"]
    with Pointer() as mouse:
        before = mouse.position()
        target,kind = mouse.surface(x,y)
        if action!="move" and kind not in permitted.get(action,()):
            raise ValueError("navigation_only")
        shot,_,raw = screen()
        w,h = shot["shape"]
        if [w,h]!=anchor["shape"] or not (0<=x<w and 0<=y<h):
            raise ValueError("out_of_range")
        if action!="move" and not check_pixels(raw,[w,h],args,anchor):
            raise ValueError("target_changed")
        if before!=mouse.position() or (target,kind)!=mouse.surface(x,y):
            raise ValueError("target_changed")
        # Crossing this boundary makes an incomplete reply uncertain.
        reply["began"] = time.time()
        execution["began"] = reply["began"]
        if not mouse.motion(mouse.d,0,x,y,0):
            raise OSError("motion_unconfirmed")
        mouse.sync(mouse.d,0)
        taps = 0
        if action!="move":
            time.sleep(.04)
            if mouse.position()!=[x,y] or (target,kind)!=mouse.surface(x,y):
                return dict(reply,status="unknown",reason="target_changed")
            key = 4 if action=="scroll_up" else 5 if action=="scroll_down" else 1
            for j in range(2 if action=="double_click" else 1):
                if j:
                    time.sleep(.065)
                    if mouse.position()!=[x,y] or (target,kind)!=mouse.surface(x,y):
                        return dict(reply,status="unknown",reason="target_changed")
                mouse.tap(key)
                taps += 1
        time.sleep(.65 if action in ("double_click","move") else .35)
        after = mouse.position()
    result,block = view({})
    result.update(action=action,cursor=after,earlier_cursor=before,button_cycles=taps,
                  placed=after==[x,y],verified_at=shot["observed"],began=reply["began"])
    return dict(id=spec["id"],status="ok",result=result,picture=block)


def handle_desktop(spec,permitted):
    execution = {}
    try:
        return device(spec,permitted,execution)
    except ValueError as ex:
        reasons = {"not_granted","out_of_range","no_screen","target_changed","navigation_only","pointer_busy"}
        if not execution and str(ex) in reasons:
            return dict(id=spec["id"],status="failed",reason=str(ex))
        return dict(id=spec["id"],status="unknown",reason="device_unconfirmed")
    except Exception:
        return dict(id=spec["id"],status="unknown",reason="device_unconfirmed")
