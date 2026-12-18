"""Offscreen UI integration. Only a fresh X server, session bus and synthetic GTK windows.

The launcher mounts no display socket, HOME, QQ executable/profile, login
materials, private identities or network. This test cannot establish a login.
"""
from pathlib import Path
import os
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve()
sys.path.insert(0,str(HERE.parents[1]))
from pisces_h01 import desktop_status as surface
from pisces_h01.codec import canonical, require

SAMPLES=(
    ("signed_in_surface", [*surface.NAV]),
    ("login_required", [("push button","登录")]),
    ("offline_notice", [*surface.NAV,("push button","重新登录")]),
    ("unverified_surface", [*surface.NAV,surface.NAV[-1]]),
    ("unverified_surface", surface.NAV[:1]),
)


def application(index):
    import gi
    gi.require_version("Gtk","3.0")
    from gi.repository import Gtk
    window=Gtk.Window(title="Isolated accessibility test")
    box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    window.add(box)
    for role,label in SAMPLES[index][1]:
        button=Gtk.ToggleButton if role=="toggle button" else Gtk.Button
        box.add(button(label=label))
    entry=Gtk.Entry()
    entry.set_text("untrusted text is not an account or a navigation control")
    box.add(entry)
    window.show_all()
    print("ready",flush=True)
    Gtk.main()


def check():
    import gi
    gi.require_version("Atspi","2.0")
    from gi.repository import Atspi, GLib
    launcher=subprocess.Popen(["/usr/libexec/at-spi-bus-launcher","--launch-immediately"],
                               stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        time.sleep(.65)
        Atspi.init()
        for index,(expected,_) in enumerate(SAMPLES):
            p=subprocess.Popen([sys.executable,"-IB",str(HERE),"--fixture",str(index)],
                               stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
            try:
                require(p.stdout.readline(32)==b"ready\n","fixture_start")
                deadline=time.monotonic()+7
                count=0
                while time.monotonic()<deadline:
                    surface.pump(GLib)
                    tree=Atspi.get_desktop(0)
                    count=sum(tree.get_child_at_index(i).get_process_id()==p.pid
                              for i in range(tree.get_child_count()))
                    if count==1:
                        break
                    time.sleep(.1)
                require(count==1,"fixture_pid")
                time.sleep(.25)
                seen=surface.stable(p,Atspi,GLib)
                print(canonical(dict(case=index+1,surface=seen[0],expected=expected,
                                     isolated=True,identifiers=False,client="GTK3")),flush=True)
                require(seen==(expected,None,None),"fixture_state")
            finally:
                p.terminate()
                p.wait(timeout=4)
                p.stdout.close()
            require(surface.observe(p,Atspi)==("client_exited",None,None),"exit")
        Atspi.exit()
    finally:
        launcher.terminate()
        launcher.wait(timeout=4)


if __name__=="__main__":
    require(sys.flags.isolated and os.geteuid()>0 and socket.gethostname()=="h01-desktop-test"
            and Path.cwd()==Path("/tmp/lab") and not Path("/opt/QQ").exists()
            and {n for i,n in socket.if_nameindex()}<={"lo"} and os.environ["DISPLAY"].startswith(":"),
            "private_desktop_required")
    if len(sys.argv)==3 and sys.argv[1]=="--fixture":
        application(int(sys.argv[2]))
    else:
        require(len(sys.argv)==1,"args")
        check()
