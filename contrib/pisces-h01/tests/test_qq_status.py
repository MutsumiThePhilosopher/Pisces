"""No real session or personal data. A real login-screen check is a deployment operation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import socket
import threading
from types import SimpleNamespace
import unittest

from native import BASE
from pisces_h01 import desktop_status as ds
from pisces_h01.qr import Unavailable


class Node:
    def __init__(self,role, name=None, css="", kids=(), pid=123):
        self.role,self.word,self.css,self.kids,self.pid=role,name,css,kids,pid
    def get_process_id(self):
        return self.pid
    def get_role_name(self):
        return self.role
    def get_name(self):
        assert self.word is not None, "out-of-scope name"
        return self.word
    def get_attributes(self):
        return {"class":self.css}
    def get_state_set(self):
        return SimpleNamespace(contains=lambda k:k==1)
    def get_child_count(self):
        assert self.role not in ("entry","password text","text"), "must skip text"
        assert not self.css.startswith("chat-msg"), "must skip messages"
        return len(self.kids)
    def get_child_at_index(self,i):
        return self.kids[i]


API=SimpleNamespace(StateType=SimpleNamespace(DEFUNCT=0, SHOWING=1))
POLICY=dict(owner="51821",peer="71339",label="sample")
NAV=tuple(Node(*q) for q in ds.NAV)


class Indicators(unittest.TestCase):
    def test_T10_T12_application_chrome_is_not_a_transport(self):
        fake=Node("section",css="chat-msg-area__vlist",kids=(
            Node("static","51821","account-info__qq"),Node("image")))
        app=Node("application",kids=(Node("frame",kids=(
            Node("entry"),Node("password text"),Node("text"),Node("static"),fake,*NAV,
            Node("static","QQ号：51821","account-info__qq"),
            Node("static","71339","buddy-profile__header-uid"))),))
        point=ds.walk(app,API)
        self.assertEqual(point,("signed_in_surface","51821","71339"))
        key=os.urandom(32)
        envelope=ds.encode(point,key)
        result=ds.decode(envelope,key,POLICY)
        self.assertEqual((result["owner_indicator"],result["peer_profile_indicator"]),("matches","matches"))
        self.assertFalse(any(result[k] for k in ("account_verified","peer_verified","delivery")))
        for value in (b"51821",b"71339",b"sample"):
            self.assertNotIn(value,json.dumps(result).encode())
        self.assertNotEqual(envelope,ds.encode(point,os.urandom(32)))
        other=ds.decode(envelope,key,dict(POLICY,owner="64241"))
        self.assertEqual((other["owner_indicator"],other["peer_profile_indicator"]),("different","not_checked"))
        stale=ds.decode(envelope,os.urandom(32),POLICY)
        self.assertEqual(stale["owner_indicator"],"different")
        self.assertFalse(stale["delivery"])

    def test_T12_logout_missing_reordered_and_incomplete_controls(self):
        for prompt,state in ((Node("image","二维码"),"login_required"),
                             (Node("push button","重新登录"),"offline_notice"),
                             (Node("static","已扫码","login-confirm"),"mobile_confirmation")):
            item=Node("application",kids=(*NAV,prompt,Node("static","51821","account-info__qq")))
            self.assertEqual(ds.walk(item,API),(state,None,None))
        for children in (NAV[:2],NAV+NAV,(*NAV,Node("section",kids=(Node("static"),)*97))):
            self.assertEqual(ds.walk(Node("application",kids=children),API),("unverified_surface",None,None))
        for malformed in (["51821","51821"],["51821 other"],["X51821"],["５１８２１"],["QQ:51821\n51821"]):
            self.assertEqual(ds.summary(ds.NAV,malformed,["71339"],True),("signed_in_surface",None,None))
        self.assertEqual(ds.summary(ds.NAV,["51821"],["51821"],True),("signed_in_surface","51821",None))
        self.assertEqual(ds.summary(ds.NAV,[],["51821"],True),("signed_in_surface",None,None))
        client=SimpleNamespace(pid=123,poll=lambda:None)
        for apps in ((Node("application",kids=NAV,pid=653),),(Node("application",kids=NAV),)*2):
            api=SimpleNamespace(get_desktop=lambda i:Node("desktop frame",kids=apps))
            self.assertEqual(ds.observe(client,api),("unverified_surface",None,None))

    def test_T12_fixed_status_request_and_peer_credentials(self):
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        with a,b:
            calls=[]
            def read():
                calls.append(True)
                return "login_required",None,None
            agent=threading.Thread(target=ds.respond,args=(a,read,os.geteuid()))
            agent.start()
            try:
                result=ds.inquire(b,POLICY)
            finally:
                agent.join(3)
            self.assertFalse(agent.is_alive())
            self.assertEqual((result["surface"],calls),("login_required",[True]))
            self.assertNotIn(POLICY["owner"],json.dumps(result))
            with self.assertRaises(Unavailable):
                ds.respond(a,read,os.geteuid()+1)
            for request in (b"unknown",ds.HEADER+bytes(33),b"send message"):
                b.send(request)
                with self.assertRaises(Unavailable):
                    ds.respond(a,read,os.geteuid())
            self.assertEqual(calls,[True])
            key=bytes(32)
            for frame in (b"sent", ds.HEADER+b"\xff"+bytes(64),
                          ds.encode(("offline_notice","51821",None),key)):
                with self.assertRaises(Unavailable):
                    ds.decode(frame,key,POLICY)

    def test_T12_wait_for_phone_and_stop_on_conflicting_or_terminal_states(self):
        cli=runpy.run_path(str(BASE/"deploy/qq-scan"))
        state=ds.decode(ds.encode(("login_required",None,None),bytes(32)),bytes(32),POLICY)
        steps=[dict(state,surface=x) for x in ("transition","login_required","mobile_confirmation",
                                                "signed_in_surface","client_exited")]
        now=[0.0]
        def delay(dt):
            now[0]+=dt
        shown=cli["observe_confirmation"](lambda:steps.pop(0),lambda:now[0],delay)
        self.assertEqual(shown["surface"],"signed_in_surface")
        self.assertEqual((len(steps),now[0]),(1,6))
        self.assertFalse(any(shown[k] for k in ("account_verified","delivery","peer_verified")))
        new=dict(shown,screen="transition")
        self.assertIn("仍关闭",cli["guidance"](new))
        self.assertIn("--stop",cli["guidance"](dict(new,owner_indicator="different")))
        for value in ("offline_notice","client_exited"):
            recent=cli["observe_confirmation"](lambda:dict(state,surface=value),lambda:now[0],delay)
            self.assertEqual(now[0],6)
            self.assertIn("--status",cli["guidance"](dict(recent,screen="transition")))
        now[0]=0
        pending=cli["observe_confirmation"](lambda:state,lambda:now[0],delay)
        self.assertEqual(now[0],44)
        self.assertIn("--verify-login",cli["guidance"](dict(pending,screen="transition")))
        self.assertIn("重新运行",cli["guidance"](dict(screen="expired")))
        with self.assertRaises(Unavailable):
            cli["observe_confirmation"](lambda:dict(state,delivery=True),lambda:now[0],delay)
        with self.assertRaises(Unavailable):
            cli["observe_confirmation"](lambda:dict(state,surface="unknown"),lambda:now[0],delay)
        with self.assertRaisesRegex(Unavailable,"application_changed"):
            def gone():
                raise Unavailable("application_changed")
            cli["observe_confirmation"](gone,lambda:now[0],delay)

    def test_T12_no_competing_login_or_desktop_probe_during_a_view(self):
        import tempfile
        from unittest.mock import patch
        cli=runpy.run_path(str(BASE/"deploy/qq-scan"))
        lock=cli["viewer_lock"]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            marker=path/"policy"
            marker.touch(mode=0o600)
            state=False
            with patch.dict(lock.__wrapped__.__globals__, POLICY=marker,service=lambda *_:state), \
                    patch.object(ds,"socket_dir",return_value=path/"control"):
                with lock():
                    with self.assertRaisesRegex(Unavailable,"viewer_busy"),lock():
                        self.fail("competing desktop")
                with lock():
                    pass
                state=True
                with self.assertRaisesRegex(Unavailable,"already_active"),lock():
                    self.fail("active desktop")
                state=False
                (path/"control").mkdir()
                with self.assertRaisesRegex(Unavailable,"already_active"),lock():
                    self.fail("stale session path")
            self.assertEqual(marker.read_bytes(),b"")
        with patch("subprocess.run",return_value=SimpleNamespace(stdout=b"",returncode=1)):
            with self.assertRaisesRegex(Unavailable,"service_state_unknown"):
                cli["service"]("ph01-qq-login.service","is-active")


    def test_T12_no_port_no_new_principal_and_bounded_directory(self):
        cli=runpy.run_path(str(BASE/"deploy/qq-scan"))
        unit="ph01-qq-login.service"
        self.assertEqual(ds.socket_dir(unit),Path("/run/ph01-qq-login"))
        for bad in ("ph01-qq-other.service","../session","ph01-qq-login/service","service"):
            with self.assertRaises(Unavailable):
                ds.socket_dir(bad)
        scope=cli["Profile"](cli["STORAGE"]/("profile-"+"a"*16),3291,3291,701,71)
        args=cli["arguments"](True,unit,"/run/dummy/view",scope=scope)
        for prop in ("RuntimeDirectoryMode=0700","RuntimeDirectory=ph01-qq-login",
                     "StandardOutput=null","StandardError=null","Restart=no","RuntimeMaxSec=43200"):
            self.assertIn(prop,args)
        self.assertFalse(any(key in " ".join(args) for key in POLICY.values()))
