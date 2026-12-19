"""Native offline receipts, strict public destinations and inert page text. No Internet required."""
import base64
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from native import Native
from pisces_h01 import budget, library, public_read as web, web_content
from pisces_h01.codec import Rejected, canonical, parse
from pisces_h01.config import Control
from pisces_h01.runtime import session, replay
from pisces_h01.store import state_digest
from sandbox import public_io, web_worker, web_gate


class Browse(unittest.TestCase):
    def test_T08_T12_search_limit_is_usable_and_does_not_echo_rejected_input(self):
        for unit in ("a b ", "行星"):
            query=(unit*72)[:71]+"x"
            self.assertEqual(len(query),72)
            self.assertEqual(web.request("search",{"query":query})["query"],query)
            for n in (73,75,77):
                with self.assertRaises(Rejected) as refusal:
                    web.request("search",{"query":query+"a"*(n-72)})
                self.assertEqual(str(refusal.exception),"search_query_1_to_72_characters")
                self.assertNotIn(query,str(refusal.exception))
        with self.assertRaisesRegex(Rejected,"search_query_1_to_72_characters"):
            web.request("search",{"query":"ﬀ "*35+"x"})

    def test_public_routes_and_denials(self):
        for uri in ("http://example.org/", "file:///etc/shadow", "https://127.0.0.1", "https://[::1]",
                    "https://1.2.3.4:443", "https://user@example.org/", "https://example.org:81/",
                    "https://a.ts.net", "https://m.internal/", "https://localhost/",
                    "https://example.org/%2e%2e/test", "https://example.org/%252e",
                    "https://example.org/%0aTest", "https://example.org/a?session=something",
                    "https://example.org/path?id=12345678", "https://example.org/#redirect",
                    "https://some.private.local/", "https://example.org/?"+"token"+"=value",
                    "https://example.org/?url=https://example.net", "https://example.org/subscribe",
                    "https://example.org/?id=foo&id=bar", "https://example.org/%40private"):
            with self.subTest(uri=uri), self.assertRaises(Rejected):
                web.request("open", dict(url=uri))
        for s in ("a"+"@example.org", "123456789", "data\ntext", "你好；", "$(command)", "x"*80):
            with self.assertRaises(Rejected):
                web.request("search", dict(query=s))
        for req in (web.request("search", dict(query="南极极光")),
                    web.request("open", dict(url="https://example.org/文字?q=optics", page=3))):
            self.assertEqual(web.validate(req), req)
        with self.assertRaises(Rejected):
            web.validate(dict(req, producer="operator"))
        for ip in ("0.0.0.0","10.0.0.2","100.64.0.1","169.254.169.254","172.24.0.1","192.168.2.1",
                   "127.0.0.1","192.0.2.1","224.0.0.1","255.255.255.255","::1","fe80::1",
                   "fc00::1","::ffff:10.0.0.1","64:ff9b::a00:1","2002:a00:1::1","ff01::1"):
            with self.subTest(ip=ip), self.assertRaises(Rejected):
                web.public_ip(ip)
        records = [(socket.AF_INET,1,6,"",(a,443)) for a in ("1.1.1.1","10.2.3.4")]
        with patch("socket.getaddrinfo", return_value=records), self.assertRaises(Rejected):
            web_worker.destination("example.org")

    def test_inert_search_and_article_output(self):
        base = "https://example.org/"
        raw = """<title>Weather</title><p>One</p><script>alert(1)</script>
                 <form><input>password</form><style>body{}</style><span hidden>hidden</span>
                 <a href="/two">Two</a><a href="//localhost/">Hidden target</a>
                 <p>$(touch nope)</p>""".encode()
        article = web_content.extract(base, "text/html", "utf-8", raw)
        self.assertEqual(article["title"], "Weather")
        self.assertIn("$(touch nope)", article["text"])
        self.assertNotIn("alert", article["text"])
        self.assertNotIn("password", article["text"])
        self.assertTrue(article["untrusted"])
        self.assertEqual(article["links"], [dict(title="Two", url=base+"two")])
        self.assertEqual(web_content.extract(base,"text/plain","utf-8",b"x"*(web.PAGE+5),
                                             page=2)["text"], "x"*5)
        self.assertEqual(web_content.extract(base,"image/png","utf-8",raw)["status"], "unsupported")
        encoded = base64.urlsafe_b64encode((base+"long").encode()).decode().rstrip("=")
        html = ('<h2><a href="https://www.bing.com/ck/a?u=a1'+encoded+'">A</a></h2>').encode()
        results = web_content.extract("https://cn.bing.com/search?q=rain", "text/html", "utf-8",
                                      html, search=True)
        self.assertEqual(results["links"], [dict(title="A", url=base+"long")])
        self.assertEqual(results["text"], "")
        with self.assertRaises(Rejected):
            web.result(dict(article, command="unsafe"))

    def test_T08_T12_native_read_receipts_budget_and_no_replay(self):
        with tempfile.TemporaryDirectory() as td, Native(td, personal=True) as n:
            (n.id/"library").mkdir(mode=0o700)
            c = Control.create(Path(td)/"private", n.id, n.root, dict(h01_enabled=True))
            budget.create(c.directory, "offline-h01", max_calls=3, max_output=512, max_seconds=120)
            draft = "A synthetic private sentence that should remain local."
            with session(c) as r:
                r.drain()
                library.offer(r, draft, [], 1, public_reads=1)
            run = n.append("shellm-run", source="monolith")
            row = dict(type="public.read", request=web.request("search", dict(query="rainbow refraction")))
            with self.assertRaisesRegex(Rejected,"no_web_grant"):
                public_io.call(c, run, row, False)
            x,y = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            with x, y, patch.dict(os.environ,{web.KEY:str(y.fileno())}):
                with self.assertRaisesRegex(Rejected,"private_excerpt"):
                    public_io.call(c, run, dict(type="public.read",request=web.request(
                        "search",dict(query="synthetic private sentence"))), True)
                x.sendall(canonical(web.failure("offline")).encode())
                res = public_io.call(c, run, row, True)
                self.assertEqual(res["web"],web.failure("offline"))
                self.assertEqual(res["remaining"],0)
                self.assertEqual(parse(x.recv(2048)),dict(index=0,request=row["request"]))
                with self.assertRaisesRegex(Rejected, "web_limit"):
                    public_io.call(c, run, row, True)
                with session(c) as r:
                    r.drain()
                    digest = state_digest(r.db)
                self.assertEqual(replay(c)["digest"],digest)
                x.setblocking(False)
                with self.assertRaises(BlockingIOError):
                    x.recv(2048)
                budget.pause(c.directory)
                with self.assertRaisesRegex(Rejected, "paused"):
                    public_io.call(c, run, row, True)
            events = [s for s in n.rows("h01") if s["kind"].startswith("h01.web.")]
            self.assertEqual([e["kind"] for e in events], ["h01.web.requested","h01.web.received"])
            self.assertIn(run, events[0]["causal_refs"])
            self.assertEqual(events[1]["causal_refs"], [events[0]["step_id"]])
            self.assertEqual(res["id"],events[1]["step_id"])
            from collections import Counter
            from sandbox import night_review
            steps = n.rows()
            offer = night_review.entry(steps,"library.offered")
            counts = Counter()
            night_review.check_reads(steps,offer,counts)
            self.assertEqual((counts["attempts"],counts["ok"]),(1,0))
            with self.assertRaisesRegex(Rejected,"public_receipt"):
                night_review.check_reads(steps+[events[1]],offer,Counter())
            with self.assertRaisesRegex(Rejected,"public_budget"):
                night_review.check_reads(steps+[events[0]],offer,Counter())
            with self.assertRaisesRegex(Rejected,"public_scope"):
                night_review.check_reads(steps+[dict(events[1],mode="hypothetical")],offer,Counter())
            self.assertNotIn("rainbow refraction",canonical(events))
            self.assertNotIn("private sentence",canonical(events))
            self.assertNotIn("CODEX_HOME",web_gate.ENV)

    def test_T08_T12_sealed_command_reaches_operator_and_observes_refusal(self):
        # No simulated web pages. Return a real operator denial to both calls.
        import subprocess
        import runpy
        import select
        from sandbox import vault
        from native import BASE
        from pisces_h01 import native_model as provider
        trial = runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        probe = runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
        with tempfile.TemporaryDirectory() as path:
            slot = str(Path(path)/"private")
            with vault.locked(slot, provider.SIMULATED, True), subprocess.Popen(
                    [BASE/"deploy/sealed-lab", "--local", "wake-new", slot],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env=dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TZ="UTC")) as proc:
                def send(obj):
                    proc.stdin.write((canonical(obj)+"\n").encode())
                    proc.stdin.flush()
                send(dict(model=provider.SIMULATED, calls=3, seconds=270, edition=1,
                          draft="Temporary synthetic reading material.", feeds=[], public_reads=2))
                reads, turns = [], 0
                try:
                    for _ in range(6):
                        self.assertTrue(select.select([proc.stdout], [], [], 35)[0])
                        msg = parse(proc.stdout.readline(), provider.LIMIT+1024)
                        if "public_read" in msg:
                            item = msg["public_read"]
                            self.assertEqual(item["index"], len(reads))
                            reads.append(web.validate(item["request"])["op"])
                            send(web.failure("denied"))
                        elif "turn" in msg:
                            prompt = msg["turn"]["prompt"]
                            if turns:
                                self.assertIn('"status":"denied"', prompt["messages"][-1]["content"])
                                for key in ("web_reads_left","block_reads_left"):
                                    self.assertIn('"'+key+'":'+str(2-turns),prompt["messages"][-1]["content"])
                            else:
                                self.assertIn("at most two per Bash block",prompt["messages"][0]["content"])
                                self.assertIn("1 to 72 characters",prompt["messages"][0]["content"])
                                self.assertNotIn("rainbow optics",prompt["messages"][0]["content"])
                            _, reply = trial["turn"](None, dict(probe, wake_turns=3-turns), prompt)
                            send(reply)
                            turns += 1
                        else:
                            self.assertIn("result", msg, msg.get("failure"))
                            self.assertTrue(msg["result"]["replay_matches"])
                            self.assertEqual(msg["result"]["shell_exits"], [0,0,0])
                            break
                    self.assertEqual(proc.wait(timeout=20), 0)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                self.assertEqual((turns, reads), (3, ["search", "open"]))
