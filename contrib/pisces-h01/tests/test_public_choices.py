"""Public reading with a simulated provider, web transport, original sources and slot."""

import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import test_paired_public as fixture

from pisces_h01 import public_read as web
from pisces_h01.codec import Rejected, hashed
from pisces_h01.public_choices import outbound
from sandbox import web_gate
from sandbox.period_channel import Authority
from sandbox.period_mail import Mailbox
from sandbox.public_excerpts import excerpts, load
from sandbox.public_filter import Filter


def opened(url, page=1):
    return web.request("open", {"url": url, "page": page})


def search(query):
    return web.request("search", {"query": query})


def article(url):
    return {
        "status": "ok",
        "untrusted": True,
        "url": url,
        "title": "Published",
        "text": "Read only. $(touch injected)",
        "page": 1,
        "links": [],
        "more": False,
        "truncated": False,
    }


class Query(unittest.TestCase):
    def test_numeric_paper_identifiers_require_a_canonical_arxiv_abstract(self):
        for paper in (
            "0704.0001",
            "1412.9999v1",
            "1501.00001",
            "2304.03442",
            "2304.03442v12",
        ):
            request = opened("https://arxiv.org/abs/" + paper)
            self.assertEqual(outbound(request), request)
        for url in (
            "https://example.org/abs/2304.03442",
            "https://arxiv.org.example.org/abs/2304.03442",
            "https://arxiv.org/abs/2304.03442?lang=en",
            "https://arxiv.org/abs/2304.03442/1234567",
            "https://arxiv.org/search/2304.03442",
            "https://arxiv.org/abs/0703.1234",
            "https://arxiv.org/abs/1412.12345",
            "https://arxiv.org/abs/2300.03442",
            "https://arxiv.org/abs/2313.03442",
            "https://arxiv.org/abs/2304.00000",
            "https://arxiv.org/abs/2304.0344",
            "https://arxiv.org/abs/2304.03442v0",
            "https://arxiv.org/abs/2304.03442v1234567",
            "https://arxiv.org/abs/2304.03442-1234",
        ):
            with self.subTest(url=url), self.assertRaises(Rejected):
                outbound(opened(url))
        with self.assertRaises(Rejected):
            outbound(search("paper 2304.03442"))
        self.assertIn(
            b"230403442", excerpts(opened("https://arxiv.org/abs/2304.03442"))
        )

    def test_paper_number_colliding_with_private_data_is_not_exempt(self):
        req = opened("https://arxiv.org/abs/2304.03442v2")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "source.csv").write_text("identifier,comment\n230-403-442,internal\n")
            index = load(p)
            self.assertTrue(any(span in index for span in excerpts(req)))

    def test_unlisted_query_and_direct_page(self):
        for request in (
            search("How does eclipse magnitude work"),
            search("古代刻漏中的水温补偿"),
            opened("https://example.org/observation"),
            opened("https://example.org/词条?lang=zh", 2),
        ):
            self.assertEqual(outbound(request), request)

    def test_contacts_identifiers_and_token_shapes_never_leave(self):
        for value in (
            "authorization  example",
            "secret",
            "3 4 5 6 7 8 9",
            "sk-livecandidateabc123",
            "账号 口令",
            "192.168.1.1",
            "cookie",
            "１２３４５６７",
            "one@example.org",
            "private key",
            "github_pat_abcdefghij",
        ):
            with self.subTest(value=value), self.assertRaises(Rejected):
                outbound(search(value))
        for url in (
            "https://example.org/a?query=sk-abcdtest9988",
            "https://example.org/私钥",
            "https://localhost/path",
            "https://example.org/1-2-3-4-5-6-7",
            "https://example.org/private%20key",
            "https://example.org/signin",
        ):
            with self.subTest(url=url), self.assertRaises(Rejected):
                outbound(opened(url))

    def test_csv_and_xlsx_visible_cells_are_local_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "notes.csv").write_text(
                "a,b\n" + "x" * 65528 + "绝不向外传输的私人长句"
            )
            (p / "source.csv").write_bytes("另一个需要过滤的句子".encode("gb18030"))
            with ZipFile(p / "cells.xlsx", "w") as z:
                z.writestr("xl/worksheets/sheet1.xml", "<x><v>3</v></x>")
                z.writestr(
                    "xl/sharedStrings.xml", "<s><t>无关人员的</t><t>联络信息</t></s>"
                )
            buf = load(p)
            for req in (
                search("调查 绝不向外传输的私人长句"),
                search("另一个需要过滤的句子"),
                opened("https://example.org/无关人员的联络信息"),
                opened("https://example.org/?q=无关人员的联络信息"),
            ):
                self.assertTrue(any(span in buf for span in excerpts(req)))
            self.assertFalse(
                any(s in buf for s in excerpts(search("水星上的地质结构")))
            )

    def test_directory_symlink_or_bad_sheet_stops_filter(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "data.csv").write_text("synthetic")
            (p / "extra.csv").symlink_to(p / "data.csv")
            with self.assertRaises(ValueError):
                load(p)
            (p / "extra.csv").unlink()
            data = BytesIO()
            with ZipFile(data, "w") as z:
                z.writestr("xl/worksheets/sheet1.xml", "<!DOCTYPE data><x/>")
            (p / "data.xlsx").write_bytes(data.getvalue())
            with self.assertRaises(ValueError):
                load(p)


class TrustedBoundary(unittest.TestCase):
    def setUp(self):
        case = fixture.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.c = case.c
        g = case.grant()
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())) / "slot"
        self.base.mkdir()
        self.guard = {"instance": "test"}
        self.enterContext(
            patch.object(web_gate.vault, "layout", return_value=(self.base, self.guard))
        )
        self.enabled = self.enterContext(
            patch.object(web_gate, "grant", return_value=4)
        )
        self.read = self.enterContext(
            patch.object(web_gate, "run_worker", autospec=True)
        )
        terms = dict(self.c.obj, guard=hashed(self.guard), until=int(time.time()) + 300)
        span = SimpleNamespace(obj=terms, stamp=hashed(terms), stopping=lambda: False)
        owner = SimpleNamespace(
            real=True,
            info=self.guard,
            base=self.base,
            continuity=SimpleNamespace(span=span),
            path=self.base / "v2",
            slot="slot",
            elapsed=time.monotonic,
            started=terms["until"] - 300,
            until=terms["until"],
            carry={
                "reading": terms["reading"],
                "authority": span.stamp,
                "until": terms["until"],
            },
            left=lambda: 200,
        )
        self.a = SimpleNamespace(
            p=owner, grant=g, web=None, permitted=lambda: True, draining=False
        )
        self.mail = self.a.mail = SimpleNamespace(
            permitted=lambda: None,
            current=lambda _v: None,
            version=1,
            received=0,
            a=self.a,
            g=g,
        )
        check = self.check = Filter.__new__(Filter)
        check.stamp = terms["reading"]
        check.process = object()
        check.clear = lambda request: True
        self.worker = web_gate.PairedReads(self.a, check)
        Authority.attach_web(self.a, self.worker)
        self.entry = search("月相的季节性观测")

    def issue(self, index, req):
        return Mailbox.execute(
            self.mail, "sample", "web", {"job": {"index": index, "request": req}}
        )

    def test_no_per_period_cap_or_first_search_required(self):
        reqs = [
            opened("https://example.org/one"),
            self.entry,
            *(search("light scattering experiment " + str(i)) for i in range(29)),
        ]
        self.read.return_value = article("https://example.org/one")
        for n, request in enumerate(reqs):
            self.assertEqual(self.issue(n, request)["status"], "ok")
        self.assertEqual([c.args[0] for c in self.read.call_args_list], reqs)
        self.assertEqual((self.worker.fetched, self.worker.ok), (31, 31))
        for index in (0, 3, 4, len(reqs) - 1, False):
            with self.subTest(index=index), self.assertRaises(Rejected):
                self.issue(index, self.entry)
        self.assertEqual(self.read.call_count, len(reqs))

    def test_local_match_or_unavailable_never_reaches_wire(self):
        self.check.clear = lambda req: False
        self.assertEqual(self.issue(0, self.entry), web.failure("denied"))
        self.check.process = None
        self.assertEqual(self.issue(1, self.entry), web.failure("denied"))
        self.read.assert_not_called()

    def test_inbound_drain_and_unbound_worker_cannot_send(self):
        self.mail.received = 1
        with self.assertRaisesRegex(Rejected, "private_period"):
            self.issue(0, self.entry)
        self.mail.received = 0
        self.a.draining = True
        self.assertEqual(self.issue(0, self.entry), web.failure("denied"))
        self.a.draining = False
        self.a.web = web_gate.Reads("slot", time.monotonic(), live=True)
        with self.assertRaisesRegex(Rejected, "public_handoff"):
            self.issue(1, self.entry)
        self.read.assert_not_called()

    def test_failed_index_disables_network_without_killing_period(self):
        self.check.process = None
        self.a.web = None
        Authority.attach_web(self.a, web_gate.PairedReads(self.a, self.check))
        self.assertFalse(self.a.web.available())
        self.assertEqual(self.issue(0, self.entry), web.failure("denied"))
        self.read.assert_not_called()

    def test_arrival_during_original_check_suppresses_request(self):
        def changed(req):
            self.mail.received += 1
            return True

        self.check.clear = changed
        self.assertEqual(self.issue(0, self.entry), web.failure("denied"))
        self.read.assert_not_called()

    def test_operator_disable_before_and_during_request(self):
        self.enabled.return_value = 0
        self.assertEqual(self.issue(0, self.entry), web.failure("denied"))
        self.read.assert_not_called()
        self.enabled.return_value = 4

        def revoke(req):
            self.enabled.return_value = 0
            return article("https://example.org/one")

        self.read.side_effect = revoke
        self.assertEqual(self.issue(1, self.entry), web.failure("denied"))
        self.read.assert_called_once()

    def test_lease_scope_and_slot(self):
        self.a.web = None
        for reads in (0, 1, 3):
            self.enabled.return_value = reads
            with self.assertRaisesRegex(Rejected, "public_slot"):
                web_gate.PairedReads(self.a, self.check)
        self.enabled.return_value = 4
        with self.assertRaises(Rejected):
            Authority.attach_web(
                self.a, web_gate.Reads("slot", time.monotonic(), live=True)
            )
        self.a.p.continuity.span.obj = dict(self.c.obj, allow="not-a-consent")
        with self.assertRaises(Rejected):
            web_gate.PairedReads(self.a, self.check)
        self.read.assert_not_called()

    def test_consumed_timeout_never_retries(self):
        self.read.return_value = web.failure("timeout")
        self.assertEqual(self.issue(0, self.entry), web.failure("timeout"))
        self.assertEqual((self.worker.fetched, self.worker.ok), (1, 0))
        with self.assertRaisesRegex(Rejected, "spent_read"):
            self.issue(0, self.entry)
        self.assertEqual(self.read.call_count, 1)
