"""Synthetic modules only. Never print a login frame, even on failure."""
import unittest
from native import BASE
from pisces_h01 import qr


def design(n):
    q = [bytearray((x+y*11+x*y*3)%17>7 for x in range(n)) for y in range(n)]
    for x,y,b in qr.finder_cells(n):
        q[y][x]=b
    for i in range(8,n-8):
        q[i][6]=q[6][i]=int(i%2==0)
    return tuple(map(bytes,q))


class LoginImage(unittest.TestCase):
    def test_roundtrip_pixels_geometry_and_terminal_safety(self):
        for size in (33,37,41,57):
            with self.subTest(dimension=size):
                q = design(size)
                gray,width=qr.raster(q)
                box=(20,20,width-20,width-20)
                self.assertEqual(qr.square(gray,width,box),q)
                grid=qr.lines(q)
                self.assertEqual(len(grid),(size+9)//2)
                self.assertTrue(all(set(line)<=set(" ▄▀█") and len(line)==size+8 for line in grid))
                decoded=[]
                for line in grid:
                    higher,lower=zip(*(divmod(" ▄▀█".index(ch),2) for ch in line))
                    decoded.extend((bytes(higher),bytes(lower)))
                self.assertEqual(tuple(decoded[:-1]),qr.margin(q))
                self.assertIn(b"\x1b[?1049h",qr.terminal(q,88,36))
                with self.assertRaises(qr.Unavailable):
                    qr.terminal(q,size,80)
                with self.assertRaises(qr.Unavailable):
                    qr.terminal(q,80,10)

    def test_reject_ambiguous_size_and_broken_timing(self):
        q = design(37)
        with self.assertRaises(qr.Unavailable):
            qr.square(bytes(256*256),256,(32,32,220,220))
        with self.assertRaises(qr.Unavailable):
            qr.square(bytes(512*512),512,(32,32,220,245))
        with self.assertRaises(qr.Unavailable):
            qr.lines(q[:6]+(bytes(37),)+q[7:])

    def test_refuse_redirected_session_and_isolate_command(self):
        import json
        import runpy
        import subprocess
        from pisces_h01 import desktop_login as ui
        path=BASE/"deploy/qq-scan"
        result=subprocess.run([path,"--scan"],stdin=subprocess.DEVNULL,capture_output=True,timeout=6)
        self.assertEqual(result.returncode,2)
        self.assertEqual(result.stdout,b"")
        self.assertEqual(json.loads(result.stderr)["category"],"private_interactive_terminal_required")
        cli=runpy.run_path(str(path))
        for mode in (False,True):
            scope=cli["Profile"](cli["STORAGE"]/("profile-"+"b"*16),3291,3291,821,41) if mode else None
            args=cli["arguments"](mode,"ph01-qq-login.service","/run/dummy/view",scope=scope)
            for item in ("StandardInput=null","StandardOutput=null","StandardError=null",
                         "PrivateTmp=yes","PrivateDevices=yes","ProtectSystem=strict","Restart=no",
                         "User="+ui.USER,"ProtectHome=tmpfs","LimitCORE=0"):
                self.assertIn(item,args)
            self.assertNotIn("--no-sandbox",args)
            self.assertFalse(any("password" in arg.lower() for arg in args))
            self.assertNotIn("ReadWritePaths="+str(ui.PROFILE),args)
            mounts=[x for x in args if x.startswith("BindPaths=")]
            self.assertEqual(mounts,[f"BindPaths={scope.path}:{ui.PROFILE/scope.path.name}"] if mode else [])
            self.assertIn("H01_QQ_BIND="+("821.41" if mode else ""),args)
            self.assertEqual(any(x.startswith("TemporaryFileSystem="+str(ui.PROFILE)+":") for x in args),mode)
            self.assertEqual("InaccessiblePaths="+str(ui.PROFILE) in args,not mode)
            self.assertIn("-nolisten tcp"," ".join(args))
            self.assertEqual(args[-2],"show" if mode else "probe")

    def test_terminal_uses_a_real_pty_and_restores_it(self):
        import fcntl
        import os
        import pty
        import runpy
        import socket
        import struct
        import termios
        cli=runpy.run_path(str(BASE/"deploy/qq-scan"))
        from contextlib import ExitStack
        with ExitStack() as stack:
            a,b=map(stack.enter_context,socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET))
            pid,fd=pty.fork()
            if pid==0:
                try:
                    os.environ["TERM"]="xterm-256color"
                    fcntl.ioctl(1,termios.TIOCSWINSZ,struct.pack("HHHH",24,80,0,0))
                    b.close()
                    state=cli["receive"](a,True)
                    os._exit(0 if state=="transition" else 3)
                except BaseException:
                    os._exit(4)
            self.addCleanup(os.close,fd)
            a.close()
            q=design(37)
            b.send(b"Q"+bytes([len(q)])+b"".join(q))
            b.send(b"transition")
            msg=bytearray()
            while len(msg)<10000:
                try:
                    data=os.read(fd,4096)
                except OSError:
                    break
                if not data:
                    break
                msg.extend(data)
            self.assertEqual(os.waitpid(pid,0)[1],0)
            self.assertTrue(msg.endswith(qr.RESTORE))
            self.assertTrue(msg.startswith(b"\x1b[?1049h"))
            self.assertEqual(msg.count("█".encode()),sum(l.count("█") for l in qr.lines(q)))

    def test_profile_probe_and_post_scan_control_boundary(self):
        import runpy
        from types import SimpleNamespace
        from pisces_h01 import desktop_login as ui
        cli = runpy.run_path(str(BASE/"deploy/qq-scan"))
        from pathlib import Path
        profile = cli["Profile"](Path("/run/ph01-bind-x_01/profile-eeeeeeeeccccdddd"),3701,3702,811,17)
        args = cli["arguments"](False, "ph01-qq-check-1234567890ab.service", "/run/dummy/view", True, profile)
        self.assertIn(f"BindPaths={profile.path}:{ui.PROFILE/profile.path.name}",args)
        self.assertIn("H01_QQ_BIND=811.17",args)
        self.assertNotIn("ReadWritePaths="+str(ui.PROFILE), args)
        self.assertNotIn("InaccessiblePaths="+str(ui.PROFILE), args)
        self.assertTrue(any(x.startswith("TemporaryFileSystem="+str(ui.PROFILE)+":")
                            and x.endswith("mode=0700,uid=3701,gid=3702") for x in args))
        self.assertEqual(args[-2], "test-profile")
        with self.assertRaises(qr.Unavailable):
            cli["arguments"](True, "ph01-qq-login.service", "/run/dummy/view", True, profile)
        for override in (None, profile, profile._replace(path=ui.PROFILE/profile.path.name),
                         profile._replace(path=cli["STORAGE"]/"profile-../invalid"),
                         profile._replace(path=Path("/etc")/profile.path.name),
                         profile._replace(path=cli["STORAGE"]/profile.path.name,uid=0)):
            with self.assertRaises(qr.Unavailable):
                cli["arguments"](True, "ph01-qq-login.service", "/run/dummy/view", scope=override)
        with self.assertRaises(qr.Unavailable):
            cli["arguments"](False, "ph01-qq-check-1234567890ab.service", "/run/dummy/view", True,
                             profile._replace(path=cli["STORAGE"]/profile.path.name))
        api = SimpleNamespace(StateType=SimpleNamespace(DEFUNCT=0, SHOWING=1),
                              CoordType=SimpleNamespace(SCREEN=0))
        data = SimpleNamespace(x=11, y=12, width=196, height=196)
        image = SimpleNamespace(get_state_set=lambda: SimpleNamespace(contains=lambda k:k==1),
                                get_component_iface=lambda:SimpleNamespace(get_extents=lambda _:data))
        marker = (image, (11,12,196,196))
        self.assertTrue(ui.visible(marker, api))
        data.width = 120
        self.assertFalse(ui.visible(marker, api))
        image.get_state_set = lambda: SimpleNamespace(contains=lambda k:k==0)
        self.assertFalse(ui.visible(marker, api))
