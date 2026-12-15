"""One focused X11 keyboard on the same display as the pointer.

Only the physical device uses class and focus, solely to enforce scope.
No window name, application state, clipboard or document goes to the model.
Unicode is entered by the ordinary GTK Unicode input method.
"""
import ctypes as c
import subprocess
import time

if __package__:
    from .desktop_input import events_ok
    from .desktop_pointer import Pointer,pointer_bind,Hint,capture_pointer,device
    from .desktop_readonly import view


def focus_target(mouse):
    x = c.CDLL("libX11.so.6")
    w = c.c_ulong
    current,revert = w(),c.c_int()
    focus = pointer_bind(x,"XGetInputFocus",[c.c_void_p,c.POINTER(w),c.POINTER(c.c_int)])
    focus(mouse.d,c.byref(current),c.byref(revert))
    target = current.value
    query = pointer_bind(x,"XQueryTree",[c.c_void_p,w,c.POINTER(w),c.POINTER(w),
                        c.POINTER(c.POINTER(w)),c.POINTER(c.c_uint)])
    for _ in range(16):
        if target<=1 or target==mouse.window:
            break
        info = Hint()
        if mouse.probe(mouse.d,target,c.byref(info)):
            try:
                if info.kind:
                    return current.value,target,c.string_at(info.kind).decode(errors="replace").casefold()
            finally:
                for value in (info.name,info.kind):
                    if value:
                        mouse.free(value)
        root,parent,num,children = w(),w(),c.c_uint(),c.POINTER(w)()
        if not query(mouse.d,target,c.byref(root),c.byref(parent),c.byref(children),c.byref(num)):
            break
        if children:
            mouse.free(children)
        target = parent.value
    return current.value,target,None


def may_save(window,allowed):
    # An X11 authority check only. Do not return the title or use it to aim.
    if not allowed:
        return False
    proc = subprocess.run(["xprop","-id",str(window),"-notype","_NET_WM_NAME"],
                          capture_output=True,timeout=2,check=True)
    title = proc.stdout.decode("utf-8").partition(" = ")[2].strip().strip('"').lstrip("* ")
    document = title.partition(" - ")[0]
    return document in allowed


class Keyboard:
    def __init__(self,mouse):
        self.mouse = mouse
        x,t = c.CDLL("libX11.so.6"),c.CDLL("libXtst.so.6")
        p,u,w = c.c_void_p,c.c_uint,c.c_ulong
        self.send = pointer_bind(t,"XTestFakeKeyEvent",[p,u,c.c_int,w])
        self.symbol = pointer_bind(x,"XStringToKeysym",[c.c_char_p],w)
        self.number = pointer_bind(x,"XKeysymToKeycode",[p,w],c.c_ubyte)

    def chord(self,keys):
        names = {"Ctrl":"Control_L","Shift":"Shift_L","Alt":"Alt_L","Enter":"Return"}
        codes = [self.number(self.mouse.d,self.symbol(names.get(k,k).encode("ascii")))
                 for k in keys.split("+")]
        if not codes or not all(codes):
            raise ValueError("key_unavailable")
        pressed = []
        try:
            for code in codes:
                if not self.send(self.mouse.d,code,1,0):
                    raise OSError("key_unconfirmed")
                pressed.append(code)
        finally:
            ok = True
            for code in reversed(pressed):
                if not self.send(self.mouse.d,code,0,0):
                    ok = False
            self.mouse.sync(self.mouse.d,0)
            if not ok:
                raise OSError("release_unconfirmed")

    def type_text(self,text,target,deadline):
        for value in text:
            if time.monotonic()>deadline or focus_target(self.mouse)!=target:
                raise ValueError("focus_changed")
            # Hex input also keeps punctuation and non-ASCII independent of
            # the physical key layout. No X keymap changes or clipboard reads.
            self.chord("Ctrl+Shift+u")
            for digit in format(ord(value),"x"):
                self.chord(digit)
            self.chord("space")


def key_sequence(spec,permitted,execution):
    from_device = spec["args"]["events"]
    events_ok(from_device)
    if not permitted.get("keyboard"):
        raise ValueError("not_granted")
    anchors = iter(spec["anchor"])
    deadline = time.monotonic()+12
    completed,taps = 0,0
    with Pointer() as mouse:
        before = mouse.position()
        keys = Keyboard(mouse)
        for step in from_device:
            if time.monotonic()>deadline:
                raise ValueError("input_timeout")
            if "mouse" in step:
                result = device(dict(id=spec["id"],tool="mouse",args=step["mouse"],
                                anchor=next(anchors)),permitted,execution)
                if result["status"]!="ok":
                    raise ValueError("target_changed")
                taps += result["result"]["button_cycles"]
            else:
                target = focus_target(mouse)
                _,window,kind = target
                key = step.get("key")
                switch = key in ("Alt+Tab","Alt+Shift+Tab","Ctrl+Alt+d")
                if not switch:
                    if kind not in permitted["keyboard"]:
                        raise ValueError("keyboard_scope")
                    if kind not in permitted.get("editors",()):
                        if not key or key not in ("Left","Right","Up","Down","Home","End",
                                        "Page_Up","Page_Down","Tab","Shift+Tab","Escape","Enter"):
                            raise ValueError("keyboard_scope")
                    if key=="Ctrl+s" and not may_save(window,permitted.get("save",())):
                        raise ValueError("keyboard_scope")
                mouse.position()
                if focus_target(mouse)!=target:
                    raise ValueError("focus_changed")
                execution.setdefault("began",time.time())
                if key:
                    keys.chord(key)
                    time.sleep(.24 if switch else .07)
                else:
                    keys.type_text(step["text"],target,deadline)
            completed += 1
            execution["completed"] = completed
        time.sleep(.35)
        result,block = view({})
        result.update(action="keys",earlier_cursor=before,cursor=mouse.position(),
                      button_cycles=taps,events=completed,began=execution["began"])
        capture_pointer(mouse,result,block)
    return dict(id=spec["id"],status="ok",result=result,picture=block)
