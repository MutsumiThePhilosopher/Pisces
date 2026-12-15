"""Local focus evidence, usable inside the operator's isolated X display.

No titles, document contents, off-screen text, clipboard or command line.
An X11 class is only metadata. XRes binds the client to a kernel process;
the environment operator must separately confine and authorize that client.
"""
import ctypes as c
from hashlib import sha256
import json
import os
import select
import time

if __package__:
    from .desktop_pointer import Hint,pointer_bind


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


class ClientSelector(c.Structure):
    _fields_ = [("client",c.c_ulong),("mask",c.c_uint)]


class ClientResult(c.Structure):
    _fields_ = [("spec",ClientSelector),("length",c.c_long),("value",c.c_void_p)]


def client(mouse,window):
    """Server-authenticated local identity. Never trust _NET_WM_PID."""
    if not window or window<=1 or window==mouse.window:
        return None
    lib = c.CDLL("libXRes.so.1")
    ids = c.POINTER(ClientResult)()
    n = c.c_long()
    spec = ClientSelector(window,2)
    query = pointer_bind(lib,"XResQueryClientIds",[c.c_void_p,c.c_long,c.POINTER(ClientSelector),
                             c.POINTER(c.c_long),c.POINTER(c.POINTER(ClientResult))])
    query(mouse.d,1,c.byref(spec),c.byref(n),c.byref(ids))
    if not ids:
        return None
    try:
        read = pointer_bind(lib,"XResGetClientPid",[c.POINTER(ClientResult)])
        pids = {read(c.byref(ids[i])) for i in range(n.value)}
        if len(pids)!=1 or min(pids)<=0:
            return None
        pid, = pids
        path = "/proc/"+str(pid)
        if os.stat(path).st_uid!=os.getuid():
            return None
        with open(path+"/stat","rb") as f:
            born = int(f.read().rsplit(b") ",1)[1].split()[19])
        return dict(pid=pid,born=born,executable=os.readlink(path+"/exe"))
    finally:
        pointer_bind(lib,"XResClientIdsDestroy",[c.c_long,c.POINTER(ClientResult)],None)(n,ids)


def grant_for(mouse,window,kind,permitted):
    """Roles and allowed operations are private device configuration only."""
    if permitted.get("boundary")!="isolated" or not kind:
        return None
    identity = client(mouse,window)
    if not identity:
        return None
    for grant in permitted.get("clients",()):
        if (grant.get("class")==kind and grant.get("exe")==identity["executable"]
                and grant.get("pid",identity["pid"])==identity["pid"]
                and grant.get("born",identity["born"])==identity["born"]
                and grant.get("window",window)==window):
            if grant.get("role")=="terminal" and not permitted.get("confined_shell"):
                continue
            if grant.get("role")=="browser" and not permitted.get("confined_browser"):
                continue
            return dict(grant,**identity,window=window)
    return None


def identity_tag(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:32]


class Location:
    """Optional AT-SPI focus witness. Read role and states, never text or names."""
    def __init__(self):
        a = c.CDLL("libatspi.so.0")
        g = c.CDLL("libgobject-2.0.so.0")
        p,i = c.c_void_p,c.c_int
        pointer_bind(a,"atspi_set_timeout",[i,i],None)(100,300)
        if pointer_bind(a,"atspi_init",[])() not in (0,1):
            raise OSError("no_focus_witness")
        self.drop = pointer_bind(g,"g_object_unref",[p],None)
        self.free = pointer_bind(g,"g_free",[p],None)
        self.desktop = pointer_bind(a,"atspi_get_desktop",[i],p)
        self.pump = pointer_bind(g,"g_main_context_iteration",[p,i])
        self.child = pointer_bind(a,"atspi_accessible_get_child_at_index",[p,i,p],p)
        self.count = pointer_bind(a,"atspi_accessible_get_child_count",[p,p])
        self.role = pointer_bind(a,"atspi_accessible_get_role_name",[p,p],p)
        self.pid = pointer_bind(a,"atspi_accessible_get_process_id",[p,p],c.c_uint)
        self.states = pointer_bind(a,"atspi_accessible_get_state_set",[p],p)
        self.has = pointer_bind(a,"atspi_state_set_contains",[p,i])
        self.ident = pointer_bind(a,"atspi_accessible_get_id",[p,p])

        self.component = pointer_bind(a,"atspi_accessible_get_component_iface",[p],p)
        self.bounds = pointer_bind(a,"atspi_component_get_extents",[p,i,p],c.POINTER(i))
        self.dispose = pointer_bind(a,"atspi_rect_free",[p],None)

    def geometry(self,obj):
        handle = self.component(obj)
        if not handle:
            return None
        try:
            rect = self.bounds(handle,0,None)
            if not rect:
                return None
            try:
                x,y,width,height = rect[:4]
                if width>0 and height>0:
                    return [x,y,width,height]
            finally:
                self.dispose(rect)
        finally:
            self.drop(handle)

    def focused(self,pid):
        for _ in range(32):
            if not self.pump(None,0):
                break
        root = self.desktop(0)
        if not root:
            return None
        found = []
        count = 0
        start = time.monotonic()
        def visit(obj,ancestors,path):
            nonlocal count
            count += 1
            if count>360 or len(ancestors)>20 or time.monotonic()-start>.28:
                return
            raw = self.role(obj,None)
            if not raw:
                return
            role = c.string_at(raw).decode(errors="replace")
            self.free(raw)
            states = self.states(obj)
            if not states:
                return
            try:
                focused,editable,active = [bool(self.has(states,i)) for i in (12,7,1)]
            finally:
                self.drop(states)
            if role in ("frame","dialog","window") and not active:
                return
            if focused:
                found.append(dict(role=role,editable=editable,box=self.geometry(obj),
                        toolbar="tool bar" in ancestors,
                        target=identity_tag([pid,path,role,self.ident(obj,None)]),
                        document=any(s.startswith("document") for s in ancestors),
                        dialog="dialog" in ancestors))
            # The contents of web documents are not an authority surface.
            if role.startswith("document"):
                return
            for j in range(min(128,self.count(obj,None))):
                child = self.child(obj,j,None)
                if child:
                    try:
                        visit(child,(*ancestors,role),(*path,j))
                    finally:
                        self.drop(child)
                if count>360 or time.monotonic()-start>.28:
                    break
        try:
            for i in range(min(32,self.count(root,None))):
                app = self.child(root,i,None)
                if app:
                    try:
                        if self.pid(app,None)==pid:
                            visit(app,(),())
                    finally:
                        self.drop(app)
        finally:
            self.drop(root)
        useful = [f for f in found if f["editable"] or f["role"]=="terminal"]
        return useful[0] if len(useful)==1 else None


class Focus:
    def __init__(self,mouse,permissions):
        self.mouse,self.permissions = mouse,permissions
        self.serial = 0
        self.watched = set()
        self.locator = None
        if permissions.get("location")=="at-spi":
            try:
                self.locator = Location()
            except (OSError,AttributeError):
                pass
        x = c.CDLL("libX11.so.6")
        self.monitor = pointer_bind(x,"XSelectInput",[c.c_void_p,c.c_ulong,c.c_long])
        self.pending = pointer_bind(x,"XPending",[c.c_void_p])
        self.take = pointer_bind(x,"XNextEvent",[c.c_void_p,c.c_void_p])
        self.fd = pointer_bind(x,"XConnectionNumber",[c.c_void_p])(mouse.d)
        self.display = identity_tag([os.environ.get("DISPLAY"),mouse.window,
                                    permissions.get("session")])

    def events(self):
        self.mouse.sync(self.mouse.d,0)
        event = (c.c_long*24)()
        for _ in range(4096):
            if not self.pending(self.mouse.d):
                return
            self.take(self.mouse.d,c.byref(event))
            if int(event[0])&0xffffffff in (9,10,17,18):
                self.serial += 1
        raise ValueError("unstable_focus")

    def snapshot(self):
        self.events()
        f,w,kind = focus_target(self.mouse)
        grant = grant_for(self.mouse,w,kind,self.permissions)
        if w>1 and w!=self.mouse.window and w not in self.watched:
            self.monitor(self.mouse.d,w,(1<<21)|(1<<17))
            self.watched.add(w)
        loc = self.locator.focused(grant["pid"]) if grant and self.locator else None
        self.events()
        if (f,w,kind)!=focus_target(self.mouse):
            return None,None
        source = [self.display,f,w,kind,grant and grant["pid"],grant and grant["born"]]
        obj = dict(version="focus/2",window=w,focus=f,app=kind,epoch=self.serial,
                   client=identity_tag(source) if grant else None,
                   role=grant.get("role") if grant else None,location=loc,
                   observed=time.time(),source="XGetInputFocus+XRes",epoch_scope="one input sequence",
                   location_source="AT-SPI" if loc else None,
                   coordinates="X11 root pixels",scale=None,cwd=None)
        return obj,grant

    def wait(self,test,deadline,cancel):
        while time.monotonic()<deadline and not cancel():
            state,grant = self.snapshot()
            if state and test(state,grant):
                return state,grant
            # X events wake immediately. A bounded poll also serves toolkit
            # focus events delivered on a different file descriptor.
            select.select([self.fd],[],[],max(0.,min(.025,deadline-time.monotonic())))
        return None,None
