"""X11 device for a dedicated account. Only a bounded pointer capability.

The operator sets which local windows accept a button. Scoped observations
can carry the active title and focus. These hints confer no authority.
An optional focused keyboard must be explicitly bundled and permitted.
"""
import base64
import ctypes as c
import time
import zlib

if __package__:
    from .desktop_readonly import view
    from .pointer import validate,check_pixels
    from .x_cursor import CursorPixels


def bundle(*,keyboard=False):
    """A stdlib-only device, with neither document reads nor passive monitoring."""
    from pathlib import Path
    here = Path(__file__)
    surface = here.with_name("passive_source.py").read_text().split("def sample(")[0]
    reader = here.with_name("desktop_readonly.py").read_text()
    reader = reader[reader.index("def view("):reader.index("def handle(")]
    checks = here.with_name("pointer.py").read_text().split("def anchor(")[0]
    parts = [surface,reader,checks,here.with_name("x_cursor.py").read_text(),here.read_text()]
    if keyboard:
        parts.extend([here.with_name("x_foreground.py").read_text(),
                      here.with_name("desktop_input.py").read_text().split("if __package__:")[0],
                      here.with_name("desktop_focus.py").read_text(),
                      here.with_name("desktop_keyboard.py").read_text()])
    return "\n".join(parts)


def pointer_bind(lib,key,types,result=c.c_int):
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
        self.root = pointer_bind(x,"XDefaultRootWindow",[p],w)
        self.sync = pointer_bind(x,"XSync",[p,i])
        self.free = pointer_bind(x,"XFree",[p])
        self.close = pointer_bind(x,"XCloseDisplay",[p])
        self.translate = pointer_bind(x,"XTranslateCoordinates",[p,w,w,i,i,c.POINTER(i),c.POINTER(i),c.POINTER(w)])
        self.probe = pointer_bind(x,"XGetClassHint",[p,w,c.POINTER(Hint)])
        self.query = pointer_bind(x,"XQueryPointer",[p,w,c.POINTER(w),c.POINTER(w)]+4*[c.POINTER(i)]+[c.POINTER(u)])
        self.dimensions = [pointer_bind(x,name,[p,i]) for name in ("XDisplayWidth","XDisplayHeight")]
        self.default = pointer_bind(x,"XDefaultScreen",[p])
        self.warp = pointer_bind(x,"XWarpPointer",[p,w,w,i,i,u,u,i,i])
        self.motion = pointer_bind(xt,"XTestFakeMotionEvent",[p,i,i,i,w])
        self.press = pointer_bind(xt,"XTestFakeButtonEvent",[p,u,i,w])
        self.d = pointer_bind(x,"XOpenDisplay",[c.c_char_p],p)(None)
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

    def size(self):
        return [f(self.d,self.default(self.d)) for f in self.dimensions]

    def step(self,dx,dy):
        # Both windows None means an actual relative motion. No acceleration
        # and no jump back to an old absolute position if the device drifted.
        if not self.warp(self.d,0,0,0,0,0,0,dx,dy):
            raise OSError("motion_unconfirmed")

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


def capture_pointer(mouse,result,block):
    layer = CursorPixels(mouse.d).sample(result["shape"])
    if (layer and layer["point"]==result["cursor"]
            and abs(layer["sampled"]-result["observed"])<=.25):
        block["layer"] = layer


def device(spec,permitted,execution):
    reply = dict(id=spec["id"])
    scoped = spec.get("contract")=="input-sequence/2"
    if spec["tool"]=="look":
        result,block = view(spec["args"],foreground=scoped and permitted.get("boundary")=="isolated")
        with Pointer() as mouse:
            result["cursor"] = mouse.position()
            capture_pointer(mouse,result,block)
            if scoped and permitted.get("boundary")=="isolated":
                if __package__:
                    from .desktop_focus import Focus as Witness
                else:
                    Witness = Focus
                result["focus"],_ = Witness(mouse,permitted).snapshot()
        return dict(reply,status="ok",result=result,picture=block)
    if (spec["tool"]=="keys" or scoped and spec["tool"]=="mouse") and permitted.get("keyboard"):
        if __package__:
            from .desktop_keyboard import key_sequence as operate
        else:
            operate = key_sequence
        return operate(spec,permitted,execution)
    if spec["tool"]!="mouse" or scoped:
        raise ValueError("not_granted")
    args = spec["args"]
    validate(args)
    if "step" in args:
        raise ValueError("not_granted")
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
        capture_pointer(mouse,result,block)
    return dict(id=spec["id"],status="ok",result=result,picture=block)


def handle_desktop(spec,permitted):
    execution = {}
    try:
        return device(spec,permitted,execution)
    except ValueError as ex:
        reasons = {"not_granted","out_of_range","no_screen","target_changed","navigation_only","pointer_busy",
                   "focus_changed","keyboard_scope","input_timeout","key_unavailable"}
        if not execution and str(ex) in reasons:
            return dict(id=spec["id"],status="failed",reason=str(ex))
        return dict(id=spec["id"],status="unknown",reason="device_unconfirmed")
    except Exception:
        return dict(id=spec["id"],status="unknown",reason="device_unconfirmed")
