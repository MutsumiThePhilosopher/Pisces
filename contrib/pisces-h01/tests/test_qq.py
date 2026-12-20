"""Real chat, transport TLS and native trajectory. Only the two QQ endpoints are synthetic."""
from __future__ import annotations

import hashlib
import hmac
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import secrets
import ssl
import subprocess
import threading
from unittest.mock import patch

from support import Case
from sandbox.native import until
from sandbox.profile import install
from pisces_h01 import budget, experience, qq
from pisces_h01.codec import Fault, Rejected, canonical, millis, parse
from pisces_h01.config import write_private
from pisces_h01.runtime import replay, session
from pisces_h01.store import state_digest


class PrivateQQ(Case):
    def setUp(self):
        super().setUp()
        # Fresh arbitrary identifiers and ephemeral secrets per isolated test.
        self.d = self.home / "qq"
        self.pin = secrets.token_hex(32)
        self.client = patch.object(qq, "desktop", return_value=self.pin)
        self.tray = self.client.start()
        self.addCleanup(self.client.stop)
        self.peer = 50000 + secrets.randbelow(90000)
        self.owner = self.peer + 1
        self.request = dict(label="Local test client", owner=str(self.owner), peer=str(self.peer))
        self.info = qq.pair(self.d, self.request)
        self.b = qq.binding(self.d)
        self.g = dict(owner=str(self.owner), port=12345, certificate=secrets.token_hex(32),
                      bearer=secrets.token_urlsafe(24), webhook=secrets.token_urlsafe(24),
                      pin=self.pin, root=self.root, expires=millis()+300000)
        self.address = qq._address(self.control, self.g, self.b)
        self.text = "Literal $(touch should-not-exist) ' ; test"
        self.sent = []
        self.timeout = False

    def sign(self, **kw):
        e = dict(post_type="message", self_id=self.owner, message_type="private", sub_type="friend",
                 user_id=self.peer, sender=dict(user_id=self.peer, nickname="example"),
                 message=[dict(type="text", data=dict(text=self.text))],
                 message_id=-123456, time=millis()//1000)
        raw = canonical({**e, **kw})
        return dict(body=raw, signature="sha1="+hmac.new(self.g["webhook"].encode(), raw.encode(),
                                                          "sha1").hexdigest())

    def test_one_peer_no_implicit_sender_or_silent_repin(self):
        policy = qq.status(self.d, self.request)
        self.assertTrue(policy["verified_policy"])
        self.assertFalse(policy["gateway_configured"] or policy["unattended_delivery"])
        self.assertEqual(policy["peer_count"], 1)
        self.assertNotIn(str(self.peer), canonical(policy))
        self.assertNotIn(self.pin, canonical(policy))
        self.assertEqual((self.d / "pair.json").stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.d.stat().st_mode & 0o777, 0o700)
        for peer in ([str(self.peer)], None, self.peer, "*", "name", str(self.peer)+" ", True):
            with self.assertRaises(Rejected):
                qq.policy(dict(self.request, peer=peer))
        for owner in (str(self.peer), None, self.owner, "*", "name"):
            with self.assertRaisesRegex(Rejected, "distinct_login_id"):
                qq.policy(dict(self.request, owner=owner))
        with self.assertRaisesRegex(Rejected, "binding_mismatch"):
            qq.status(self.d, dict(self.request, owner=str(self.owner+1)))
        other = self.home / "other.json"
        write_private(other, canonical(dict(self.g, owner=str(self.owner+1))).encode())
        with self.assertRaisesRegex(Rejected, "login_id"):
            qq._credentials(other, self.control, self.b)
        with self.assertRaisesRegex(Rejected, "binding_exists"):
            qq.pair(self.d, self.request)
        with self.assertRaisesRegex(Rejected, "binding_mismatch"):
            qq.status(self.d, dict(self.request, peer=str(self.peer+2)))
        self.tray.return_value = secrets.token_hex(32)
        with self.assertRaisesRegex(Rejected, "client_changed"):
            qq.status(self.d)
        self.tray.return_value = self.pin
        with patch.dict(os.environ, HEADLONG_H01_CONTROL=str(self.control.directory)):
            res = qq.main(["sample", str(self.d)])
            self.assertIn("observation", res)
            with self.assertRaises(FileNotFoundError):
                qq.main(["approve-reply", str(self.d)])
        self.assertFalse(self.native.rows("message") or self.native.rows("delivery"))
        (self.d / "pair.json").chmod(0o644)
        with self.assertRaisesRegex(Fault, "unsafe_control_permissions"):
            qq.binding(self.d)

    def test_signature_numeric_pair_no_groups_no_media(self):
        with session(self.control) as r:
            r.drain()
            for kw in (dict(message_type="group"), dict(group_id=1), dict(sub_type="other"),
                       dict(user_id=self.owner), dict(self_id=self.peer+2), dict(user_id=str(self.peer)),
                       dict(sender=dict(user_id=self.peer+2, nickname="example")), dict(sender={}),
                       dict(time=0), dict(message="[CQ:at,qq=all]"), dict(post_type="message_sent"),
                       dict(message=[dict(type="image", data=dict(file="..."))]),
                       dict(message=[dict(type="text", data=dict(text="[CQ:at,qq=all]"))])):
                with self.assertRaises(Rejected):
                    qq.accept(r, self.d, self.g, self.b, self.sign(**kw))
            event = self.sign()
            event["body"] += " "
            with self.assertRaisesRegex(Rejected, "bad_signature"):
                qq.accept(r, self.d, self.g, self.b, event)
        self.assertFalse(self.native.rows("message"))
        self.assertEqual(qq.inbound(self.g, self.b, self.sign()), (-123456, self.text))

    def gateway(self, *, provisioned=True):
        cert, key = self.home / "cert.pem", self.home / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
                        "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key, "-out", cert,
                        "-days", "1", "-subj", "/CN=localhost"], capture_output=True, check=True)
        test = self

        class Endpoint(BaseHTTPRequestHandler):
            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError):
                    # The certificate mismatch test disconnects before HTTP.
                    if getattr(self, "raw_requestline", b""):
                        raise

            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer " + test.g["bearer"]:
                    self.send_error(401)
                    return
                data = parse(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/get_login_info":
                    reply = dict(user_id=test.owner)
                elif self.path == "/send_private_msg":
                    test.sent.append(data)
                    if test.timeout:
                        return
                    reply = dict(message_id=7)
                else:
                    self.send_error(403)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(canonical(dict(status="ok", retcode=0, data=reply)).encode())

        api = HTTPServer(("127.0.0.1", 0), Endpoint)
        self.addCleanup(api.server_close)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        api.socket = ctx.wrap_socket(api.socket, server_side=True)
        worker = threading.Thread(target=api.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(api.shutdown)
        der = ssl.PEM_cert_to_DER_cert(cert.read_text())
        self.g.update(port=api.server_address[1], certificate=hashlib.sha256(der).hexdigest())
        if provisioned:
            write_private(self.d / "relay.json", canonical(self.g).encode())
        budget.create(self.control.directory, "offline-h01", max_calls=4, max_seconds=300, max_output=64)

    def test_T12_closed_grant_attested_login_expiry_and_offline_revocation(self):
        self.gateway(provisioned=False)
        path = self.d/"relay.json"
        def invoke(op, obj=None):
            payload = io.TextIOWrapper(io.BytesIO(canonical(obj).encode()))
            with patch.dict(os.environ, HEADLONG_H01_CONTROL=str(self.control.directory)), \
                    patch("sys.stdin", payload):
                result = qq.main([op, str(self.d)])
            for secret in (self.g["webhook"], self.g["bearer"], self.pin, self.g["certificate"]):
                self.assertNotIn(secret, canonical(result))
            return result
        data = {k:self.g[k] for k in qq.PROFILE}
        for change in (dict(pin=self.pin), dict(owner=str(self.owner)), dict(port=22),
                       dict(expires=millis()+3700000), dict(expires=millis()-1),
                       dict(webhook=self.g["bearer"]), dict(certificate="0"*64)):
            with self.assertRaises(Rejected):
                invoke("provision", dict(data, **change))
            self.assertFalse(path.exists())
        self.owner += 2
        with self.assertRaisesRegex(Rejected, "wrong_login"):
            invoke("provision", data)
        self.assertFalse(path.exists())
        self.owner -= 2
        verified = invoke("provision", data)
        self.assertEqual(verified, invoke("verify-transport"))
        self.assertTrue(verified["account_verified"])
        self.assertFalse(verified["unattended_delivery"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(qq._credentials(path, self.control, self.b), self.g)
        with self.assertRaisesRegex(Rejected, "already_provisioned"):
            invoke("provision", data)
        self.owner += 2
        with self.assertRaisesRegex(Rejected, "wrong_login"):
            invoke("verify-transport")
        self.tray.return_value = secrets.token_hex(32)
        for attempt in range(2):
            self.assertFalse(qq.main(["revoke", str(self.d)])["gateway_configured"])
        self.assertFalse(path.exists() or self.sent or self.native.rows("message"))
        self.assertTrue((self.d/"pair.json").exists())

    def reply(self, target):
        self.native.call("chat", "reply", "--reply-to", self.parent, target, data="Thanks.")
        return dict(reply=self.native.rows("message")[-1]["step_id"],
                    sha256=hashlib.sha256(b"Thanks.").hexdigest())

    def test_signed_import_rejects_mismatched_target_and_unsolicited_send(self):
        self.gateway()
        with self.assertRaisesRegex(Rejected, "server_mismatch"):
            qq._post(dict(self.g, certificate="0"*64), "get_login_info", {})
        with session(self.control) as r:
            r.drain()
            self.owner += 2
            with self.assertRaisesRegex(Rejected, "wrong_login"):
                qq.accept(r, self.d, self.g, self.b, self.sign(self_id=int(self.g["owner"])))
            self.owner -= 2
            res = qq.accept(r, self.d, self.g, self.b, self.sign())
            self.parent = res["message"]
            with self.assertRaisesRegex(Rejected, "already_reserved"):
                qq.accept(r, self.d, self.g, self.b, self.sign())
            # The real TLS, chat import and duplicate check can take over
            # one second. Exercise both sides of the exact rate boundary.
            first,=r.db.execute("""SELECT occurred FROM observations
                        WHERE object=? AND json_extract(detail,'$.topic')='qq.in'""",
                        (self.address,)).fetchone()
            next_event=self.sign(message_id=123,time=first//1000)
            with patch.object(qq,"millis",return_value=first+999):
                with self.assertRaisesRegex(Rejected, "rate_limit"):
                    qq.accept(r, self.d, self.g, self.b, next_event)
            with patch.object(qq,"millis",return_value=first+1000):
                following=qq.accept(r, self.d, self.g, self.b, next_event)
            self.assertNotEqual(self.parent,following["message"])
            self.assertEqual(self.native.rows("message")[0]["content"], self.text)
            self.assertFalse((self.native.id / "should-not-exist").exists())
            other = self.reply("another")
            r.drain()
            with self.assertRaisesRegex(Rejected, "no_contact"):
                qq.approve(r, self.d, self.g, self.b, other)
            r.authority(dict(account=experience.account_id("qq", self.address), contact=True,
                             visible=True, reason="offline peer"))
            with self.assertRaisesRegex(Rejected, "reply_only"):
                qq.approve(r, self.d, self.g, self.b, other)
            self.native.call("chat", "send", "--to", self.address, "--from", self.native.name,
                             data="Unsolicited.")
            r.drain()
            with self.assertRaises(Rejected):
                qq.approve(r, self.d, self.g, self.b,
                           dict(other, reply=self.native.rows("message")[-1]["step_id"]))
            self.assertFalse(self.sent)
        self.assertFalse(self.native.rows("delivery"))

    def roundtrip(self, uncertain):
        self.gateway()
        with session(self.control) as r:
            r.drain()
            self.parent = qq.accept(r, self.d, self.g, self.b, self.sign())["message"]
            r.authority(dict(account=experience.account_id("qq", self.address), contact=True,
                             visible=True, reason="offline peer"))
            obj = self.reply(self.address)
            r.drain()
            with self.assertRaisesRegex(Rejected, "review_mismatch"):
                qq.approve(r, self.d, self.g, self.b, dict(obj, sha256="0"*64))
            with self.assertRaisesRegex(Rejected, "sending_disabled"):
                qq.approve(r, self.d, self.g, self.b, obj)
        self.control = self.control.configure(dict(external_delivery_enabled=True))
        with session(self.control) as r:
            budget.pause(self.control.directory)
            with self.assertRaisesRegex(Rejected, "inactive_budget"):
                qq.approve(r, self.d, self.g, self.b, obj)
            budget.pause(self.control.directory, False)
            self.timeout = uncertain
            if uncertain:
                with self.assertRaisesRegex(Fault, "transport_failed"):
                    qq.approve(r, self.d, self.g, self.b, obj)
            else:
                self.assertTrue(qq.approve(r, self.d, self.g, self.b, obj)["gateway_accepted"])
            with self.assertRaisesRegex(Rejected, "already_reserved"):
                qq.approve(r, self.d, self.g, self.b, obj)
            r.drain()
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0], dict(user_id=self.peer, auto_escape=True,
                         message=[dict(type="text", data=dict(text="Thanks."))]))
        notice, = self.native.rows("delivery")
        self.assertEqual(notice["status"], "failed" if uncertain else "delivered")
        self.assertEqual(notice["trigger_step"], obj["reply"])
        for secret in (self.g["webhook"], self.g["bearer"], self.pin):
            self.assertNotIn(secret, self.native.log.read_text())
        self.assertNotIn(self.g["owner"], [str(v) for row in self.native.rows() for v in row.values()])

    def test_native_accepted_once_to_pinned_recipient_only(self):
        self.roundtrip(False)

    def test_uncertain_transport_never_retries(self):
        self.roundtrip(True)

    def test_T10_T11_T12_signed_input_native_responder_to_one_private_receipt(self):
        self.gateway()
        n = self.native
        install(n, self.control)
        event = self.sign()
        n.start()
        with session(self.control) as r:
            r.drain()
            parent = qq.accept(r, self.d, self.g, self.b, event)["message"]
            r.authority(dict(account=experience.account_id("qq", self.address), contact=True,
                             visible=True, reason="only this simulated peer"))
            with self.assertRaisesRegex(Rejected, "already_reserved"):
                qq.accept(r, self.d, self.g, self.b, event)
        until(lambda: len(n.rows("message")) == 2, label="one local private reply")
        n.stop()
        self.assertTrue(not self.sent and not n.rows("delivery"))
        received, response = n.rows("message")
        self.assertEqual(received["step_id"], parent)
        self.assertEqual(response["reply_to"], parent)
        self.assertEqual(response["content"], "Local receipt.")
        self.assertEqual(len(n.rows("reply_claim")), 1)
        self.assertEqual(len(n.requests("responder")), 1)
        self.assertEqual(n.requests("responder")[0]["messages"][-1]["content"], self.text)
        self.assertFalse(list(self.home.rglob("should-not-exist")))
        choice = dict(reply=response["step_id"], sha256=hashlib.sha256(response["content"].encode()).hexdigest())
        self.control = self.control.configure(dict(external_delivery_enabled=True))
        with session(self.control) as r:
            r.drain()
            self.assertEqual(qq.review(r, self.g, self.b, dict(reply=choice["reply"])), choice)
            self.assertFalse(self.sent)
            self.assertTrue(qq.approve(r, self.d, self.g, self.b, choice)["gateway_accepted"])
            with self.assertRaisesRegex(Rejected, "already_reserved"):
                qq.review(r, self.g, self.b, dict(reply=choice["reply"]))
            with self.assertRaisesRegex(Rejected, "already_reserved"):
                qq.approve(r, self.d, self.g, self.b, choice)
            r.drain()
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0]["user_id"], self.peer)
        self.assertEqual(self.sent[0]["message"][0]["data"]["text"], response["content"])
        self.assertEqual(len(n.rows("delivery")), 1)
        for secret in (self.g["webhook"], self.g["bearer"], self.pin):
            self.assertNotIn(secret, n.log.read_text())
