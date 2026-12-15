"""Literal X11 input on an isolated display, with a durable prefix receipt.

Only a final sequence can reach this module. It observes focus and visible
effects, never interprets document contents or retries an uncertain input.
"""
import ctypes as c
import os
import select
import time

if __package__:
    from .desktop_input import (events_ok,steps_for,identifier,permission_limits,
                                WIRE,token_of,receipt_ok)
    from .desktop_pointer import Pointer,pointer_bind,capture_pointer,screen
    from .desktop_focus import Focus,focus_target,grant_for
    from .desktop_readonly import view
    from .pointer import check_pixels,STEPS


SWITCH = ("Alt+Tab","Alt+Shift+Tab","Ctrl+Alt+d")
NAV = ("Left","Right","Up","Down","Home","End","Page_Up","Page_Down","Tab",
       "Shift+Tab","Escape","Enter","Ctrl+Home","Ctrl+End","Ctrl+Left","Ctrl+Right")
EDIT = ("Delete","BackSpace","Ctrl+a","Ctrl+z","Ctrl+y","Shift+Home","Shift+End",
        "Shift+Left","Shift+Right","Shift+Up","Shift+Down")
ALLOWED = dict(editor=NAV+EDIT+("Ctrl+f","Ctrl+g","Ctrl+n","Ctrl+s","F3"),
               browser=NAV+EDIT+("Ctrl+l","Ctrl+t","Ctrl+w","Ctrl+f","Ctrl+r",
                    "Ctrl+Tab","Ctrl+Shift+Tab","Ctrl+Page_Up","Ctrl+Page_Down",
                    "Alt+Left","Alt+Right","F3","F5"),
               terminal=NAV+("Ctrl+a","Ctrl+b","Ctrl+c","Ctrl+d","Ctrl+e","Ctrl+f",
                          "Ctrl+h","Ctrl+j","Ctrl+k","Ctrl+l","Ctrl+r","Ctrl+u","Ctrl+w",
                          "Delete","BackSpace"),
               viewer=NAV+("Ctrl+f","F3"),files=NAV+("Ctrl+l","Ctrl+f"))


def interrupted(permitted):
    test = permitted.get("cancel")
    if test and test():
        return True
    fd = os.environ.get("PISCES_CANCEL_FD")
    return fd is not None and bool(select.select([int(fd)],[],[],0)[0])


def location(state):
    return state.get("location") or {}


def editable(state):
    here = location(state)
    if here.get("dialog") or here.get("document") or here.get("role")=="password text":
        return False
    if state["role"]=="terminal":
        return here.get("role")=="terminal"
    return state["role"] in ("editor","browser","files") and bool(here.get("editable"))


def same(left,right,*,field=True):
    return (left and right and left.get("client") and left["client"]==right["client"]
            and (not field or location(left).get("target")==location(right).get("target")))


def legal(state,grant,key):
    if not grant or not state or state["role"] not in ALLOWED:
        return False
    if location(state).get("dialog"):
        return False
    if not key:
        return editable(state)
    if key=="Ctrl+s" and not grant.get("write"):
        return False
    if not grant.get("submit"):
        if key=="Enter" and state["role"] in ("terminal","browser","files"):
            return False
        if key in ("Ctrl+j","Ctrl+d") and state["role"]=="terminal":
            return False
    return key in ALLOWED[state["role"]] and key in grant.get("keys",ALLOWED[state["role"]])


class Keyboard:
    def __init__(self,mouse):
        self.mouse = mouse
        x,t = c.CDLL("libX11.so.6"),c.CDLL("libXtst.so.6")
        p,u,w = c.c_void_p,c.c_uint,c.c_ulong
        self.send = pointer_bind(t,"XTestFakeKeyEvent",[p,u,c.c_int,w])
        self.symbol = pointer_bind(x,"XStringToKeysym",[c.c_char_p],w)
        self.number = pointer_bind(x,"XKeysymToKeycode",[p,w],c.c_ubyte)
        self.reverse = pointer_bind(x,"XkbKeycodeToKeysym",[p,c.c_ubyte,c.c_int,c.c_int],w)
        self.held = []

    def release(self):
        failed = []
        while self.held:
            code = self.held.pop()
            if not self.send(self.mouse.d,code,0,0):
                failed.append(code)
        self.mouse.sync(self.mouse.d,0)
        if failed:
            self.held = list(reversed(failed))
            raise OSError("release_unconfirmed")

    def codes(self,codes):
        if not codes or not all(codes):
            raise ValueError("key_unavailable")
        try:
            for code in codes:
                self.held.append(code)
                if not self.send(self.mouse.d,code,1,0):
                    raise OSError("key_unconfirmed")
        finally:
            self.release()

    def chord(self,keys):
        names = {"Ctrl":"Control_L","Shift":"Shift_L","Alt":"Alt_L","Enter":"Return"}
        codes = [self.number(self.mouse.d,self.symbol(names.get(k,k).encode("ascii")))
                 for k in keys.split("+")]
        self.codes(codes)

    def literal(self,char,method,guard):
        # Resolve printable ASCII through the actual XKB layout, including
        # punctuation. No key-map injection, file lookup or clipboard reads.
        if 32<=ord(char)<=126:
            key = self.number(self.mouse.d,ord(char))
            shift = self.number(self.mouse.d,self.symbol(b"Shift_L"))
            if key:
                for level in (0,1):
                    if self.reverse(self.mouse.d,key,0,level)==ord(char):
                        self.codes(([shift] if level else [])+[key])
                        return "xkb"
        if method!="gtk-unicode":
            raise ValueError("text_method_unavailable")
        self.chord("Ctrl+Shift+u")
        for digit in format(ord(char),"x"):
            guard()
            self.chord(digit)
        guard()
        self.chord("space")
        return method


def active_picture(mouse,*,foreground=False):
    result,block = view({},foreground=foreground)
    result["cursor"] = mouse.position()
    capture_pointer(mouse,result,block)
    return result,block


def checkpoint_input(item,permitted):
    """The owner acknowledges each checkpoint before further physical input."""
    relay = permitted.get("checkpoint")
    if relay:
        relay(item)
        return
    fd = os.environ.get("PISCES_PREFIX_FD")
    if fd is None:
        return
    import json
    chunk = (json.dumps(item,separators=(",",":"),ensure_ascii=False)+"\n").encode()
    if os.write(int(fd),chunk)!=len(chunk):
        raise OSError("lost device checkpoint")
    os.fsync(int(fd))


def receipt(spec,events,reason,lifecycle):
    source = steps_for(spec)
    n = sum(e["status"]=="input-confirmed" for e in events)
    return dict(version=WIRE,id=spec["id"],activity=spec.get("activity"),
            proposal=spec.get("proposal"),at_revision=spec.get("version"),
            input=token_of(source),events=events,confirmed=n,
            unknown=n if len(events)>n else None,unsent=list(range(len(events),len(source))),
            reason=reason,lifecycle=lifecycle,application=None,goal=None)


def converge(watcher,previous,step,target,deadline,cancel):
    """Prove a mechanical continuation, or return to cognition with evidence."""
    key = step.get("key")
    role = previous.get("role")
    command = step.get("mouse",{}).get("action")
    end = min(deadline,time.monotonic()+1.35)
    if key in SWITCH:
        cond = lambda s,g:s["window"]!=previous["window"] and s["epoch"]>previous["epoch"]
        state,grant = watcher.wait(cond,end,cancel)
        # A changed (even permitted) application is not the intended one.
        return state,grant,"destination_unproven"
    if key in ("Ctrl+r","F5","Alt+Left","Alt+Right","Ctrl+w","Ctrl+n",
               "Ctrl+Tab","Ctrl+Shift+Tab","Ctrl+Page_Up","Ctrl+Page_Down") or (
                 key in ("Enter","Ctrl+j","Ctrl+d","Ctrl+c") and role!="editor"):
        return (*watcher.snapshot(),"observe_result")
    if key in ("Ctrl+l","Ctrl+t","Ctrl+f") and role!="terminal":
        def cond(s,g):
            return (same(previous,s,field=False) and editable(s)
                    and (not same(previous,s) or key=="Ctrl+l" and role=="browser"
                         and location(s).get("toolbar")))
        state,grant = watcher.wait(cond,end,cancel)
        return state,grant,None if state else "mode_unproven"
    if command and command!="move":
        if command=="double_click" or command.startswith("scroll"):
            return (*watcher.snapshot(),"observe_result")
        def clicked(s,g):
            box = location(s).get("box")
            if not box or s["window"]!=target or not g or not editable(s):
                return False
            x,y,w,h = box
            return x<=step["mouse"]["x"]<x+w and y<=step["mouse"]["y"]<y+h
        state,grant = watcher.wait(clicked,end,cancel)
        return state,grant,None if state else "target_unproven"
    if key in ("Tab","Shift+Tab","Escape") and role!="terminal":
        return (*watcher.snapshot(),"observe_focus")
    state,grant = watcher.snapshot()
    return state,grant,(None if same(previous,state) and state["epoch"]==previous["epoch"]
                        else "focus_changed")


def key_sequence(spec,permitted,execution):
    source = steps_for(spec)
    events_ok(source)
    if not permitted.get("keyboard") or permitted.get("boundary")!="isolated":
        raise ValueError("not_granted")
    if not permitted.get("session"):
        raise ValueError("invalid_scope")
    anchors = iter(spec["anchor"] if spec["tool"]=="keys" else [spec["anchor"]])
    max_steps,max_chars,seconds = permission_limits(permitted)
    deadline = time.monotonic()+seconds
    cancel = lambda:interrupted(permitted)
    events,actions = [],0
    stop = None
    lifecycle = "no-program-assertion"
    current = None
    total = 0
    with Pointer() as mouse:
        before = mouse.position()
        watcher = Focus(mouse,permitted)
        keys = Keyboard(mouse)
        previous = spec.get("focus")
        def budget():
            if cancel():
                raise ValueError("cancelled")
            if time.monotonic()>deadline or time.time()>=permitted.get("expires",float("inf")):
                raise ValueError("input_timeout")
        try:
            for index,step in enumerate(source):
                budget()
                total += len(step.get("text",""))
                if index>=max_steps or total>max_chars:
                    stop = "segment_capacity"
                    break
                state,grant = watcher.snapshot()
                if not state:
                    stop = "focus_changed"
                    break
                key,arg = step.get("key"),step.get("mouse")
                target = None
                basis = dict(focus=state)
                if arg:
                    x,y,action = arg["x"],arg["y"],arg["action"]
                    anchor = next(anchors)
                    relative = "step" in arg
                    if relative and (spec.get("contract")!=WIRE or mouse.position()!=arg["origin"]
                                     or mouse.size()!=arg["shape"] or anchor["shape"]!=arg["shape"]):
                        stop = "target_changed"
                        break
                    target,kind = mouse.surface(x,y)
                    target_grant = grant_for(mouse,target,kind,permitted)
                    if action!="move" and (not target_grant or kind not in permitted.get(action,())):
                        stop = "navigation_only"
                        break
                    if relative and action=="move":
                        shot = dict(shape=mouse.size(),observed=time.time())
                    else:
                        shot,_,raw = screen()
                    if (shot["shape"]!=anchor["shape"] or
                            not (0<=x<shot["shape"][0] and 0<=y<shot["shape"][1]) or
                            action!="move" and not check_pixels(raw,shot["shape"],arg,anchor) or
                            (target,kind)!=mouse.surface(x,y)):
                        stop = "target_changed"
                        break
                    basis.update(anchor=anchor,checked=shot["observed"],window=target,app=kind)
                    if relative:
                        basis["origin"] = mouse.position()
                        if basis["origin"]!=arg["origin"]:
                            stop = "target_changed"
                            break
                elif key not in SWITCH:
                    if not legal(state,grant,key):
                        stop = "keyboard_scope"
                        break
                    if not same(previous,state) or (index and previous["epoch"]!=state["epoch"]):
                        stop = "focus_changed" if previous else "observe_focus"
                        break
                    if not key and any(ord(t)>126 for t in step["text"]) and grant.get("text")!="gtk-unicode":
                        stop = "text_method_unavailable"
                        break
                elif not permitted.get("switch"):
                    stop = "keyboard_scope"
                    break
                def guard():
                    budget()
                    watcher.events()
                    if (watcher.serial!=state["epoch"] or
                            focus_target(mouse)!=(state["focus"],state["window"],state["app"])):
                        raise ValueError("focus_changed")
                mouse.position()
                guard()
                current = dict(id=identifier(spec,index),index=index,actual=step,basis=basis,
                               began=time.time(),status="unknown")
                execution.setdefault("began",current["began"])
                events.append(current)
                attempted = False
                checkpoint_input(current,permitted)
                # Revalidate after the potentially blocking durable ACK.
                guard()
                if not arg and key not in SWITCH:
                    fresh,_ = watcher.snapshot()
                    if not same(state,fresh) or not fresh or fresh["epoch"]!=state["epoch"]:
                        raise ValueError("focus_changed")
                if arg:
                    if action!="move":
                        refreshed,_,pixels = screen()
                        if (not check_pixels(pixels,refreshed["shape"],arg,anchor) or
                                (target,kind)!=mouse.surface(x,y) or
                                grant_for(mouse,target,kind,permitted)!=target_grant):
                            raise ValueError("target_changed")
                        basis["last_check"] = refreshed["observed"]
                    budget()
                    if relative:
                        if mouse.position()!=arg["origin"] or mouse.size()!=arg["shape"]:
                            raise ValueError("target_changed")
                        if action=="move":
                            attempted = True
                            mouse.step(*STEPS[arg["step"]])
                    else:
                        attempted = True
                        if not mouse.motion(mouse.d,0,x,y,0):
                            raise OSError("motion_unconfirmed")
                    mouse.sync(mouse.d,0)
                    point = mouse.position()
                    if point!=[x,y]:
                        raise OSError("motion_unconfirmed")
                    if relative:
                        current["cursor"] = point
                    current.update(placed=True,cycles=0)
                    if action!="move":
                        lifecycle = "external-effects-may-continue"
                        button = 4 if action=="scroll_up" else 5 if action=="scroll_down" else 1
                        for tap in range(2 if action=="double_click" else 1):
                            budget()
                            if mouse.position()!=[x,y] or mouse.surface(x,y)!=(target,kind):
                                raise ValueError("target_changed")
                            attempted = True
                            mouse.tap(button)
                            actions += 1
                            current["cycles"] += 1
                elif key:
                    guard()
                    attempted = True
                    keys.chord(key)
                    if key in ("Enter","Ctrl+j","Ctrl+d","Ctrl+c","Ctrl+w","Ctrl+s","Ctrl+t"):
                        lifecycle = "external-effects-may-continue"
                else:
                    methods = set()
                    current.update(characters=0,methods=[])
                    for char in step["text"]:
                        guard()
                        attempted = True
                        methods.add(keys.literal(char,grant.get("text"),guard))
                        current["characters"] += 1
                        current["methods"] = sorted(methods)
                        # Toolkit focus can change inside a single top-level
                        # window. Recheck the field during a literal run.
                        fresh,_ = watcher.snapshot()
                        if not same(state,fresh):
                            raise ValueError("focus_changed")
                current.update(status="input-confirmed",ended=time.time())
                checkpoint_input(current,permitted)
                execution["completed"] = index+1
                if index+1<len(source):
                    previous,_,stop = converge(watcher,state,step,target,deadline,cancel)
                    current.update(after=previous,barrier=stop or "mechanical")
                    if cancel():
                        stop = "cancelled"
                    if stop:
                        break
        except (ValueError,OSError,StopIteration) as error:
            reason = str(error)
            stop = reason if reason in ("cancelled","input_timeout","focus_changed","target_changed",
                    "motion_unconfirmed","button_unconfirmed","key_unavailable","key_unconfirmed",
                    "release_unconfirmed","text_method_unavailable","pointer_busy") else "device_unconfirmed"
            if current:
                current.setdefault("ended",time.time())
                if current["status"]=="unknown" and not attempted:
                    events.pop()
                    current["status"] = "not-dispatched"
                    try:
                        checkpoint_input(current,permitted)
                    except (ValueError,OSError):
                        pass
        finally:
            keys.release()
        seq = receipt(spec,events,stop,lifecycle)
        status = receipt_ok(spec,seq)
        try:
            if spec.get("feedback")=="stream/1" and not spec["args"].get("photo"):
                # The AV feed owns sight. A measured end position does not
                # assert that a click worked or a page finished loading.
                result = dict(cursor=mouse.position(),cursor_sampled=time.time(),
                              shape=mouse.size(),feedback="stream/1")
                picture = None
            else:
                result,picture = active_picture(mouse,foreground=spec.get('contract')==WIRE
                                                 and permitted.get('boundary')=='isolated')
            focus,_ = watcher.snapshot()
        except (ValueError,OSError):
            result,picture,focus = {},None,None
        result.update(action=spec["tool"] if spec["tool"]=="keys" else spec["args"]["action"],
                      earlier_cursor=before,button_cycles=actions,events=seq["confirmed"],
                      began=execution.get("began"),sequence=seq,focus=focus)
        if spec["tool"]=="mouse" and events:
            result.update(placed=events[0].get("placed",False),verified_at=events[0]["basis"]["checked"])
        return dict(id=spec["id"],status=status,reason=stop,result=result,picture=picture)
