"""A bounded Slack history page may be the oldest page, even in reverse order."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pisces_h01.codec import Rejected, canonical
from pisces_h01.config import write_private
from pisces_h01.continuity.journal import uuid4
from sandbox import slack_pair, slack_api, slack_gate
from test_slack_pair import BINDING, OWNER, FakeWeb, synthetic


class History(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.now = 1796500000
        self.start = self.now - 20
        self.web = FakeWeb()
        self.actions = []
        self.accepted = []
        self.reverse = self.overlap = False
        self.break_page = ""
        self.transcript = []
        self.store = slack_pair.Store(self.home/"operator", rpc=self.transport, clock=lambda: self.now)
        self.enterContext(self.store.locked(creating=True))
        self.slot = uuid4()
        write_private(self.store.owner, canonical(OWNER).encode())
        write_private(self.store.creds, canonical(dict(token=synthetic(), binding=BINDING,
                      after=f"{self.start}.000001")).encode())
        self.cursor = self.store.root/"cursor"

    def transport(self, token, method, data):
        if method != "conversations.history":
            return self.web(token, method, data)
        slack_api.token_syntax(token)
        self.assertEqual(data["channel"], BINDING["channel"])
        self.assertEqual(data["limit"], 15)
        self.assertFalse(data["inclusive"])
        self.assertFalse(data["include_all_metadata"])
        self.actions.append((self.now, data.copy()))
        self.now += 3
        values = [v for v in self.transcript if data["oldest"] < v["ts"] < data.get("latest","9")]
        backward = self.reverse or "latest" in data and self.reverse is None
        if backward:
            values = values[::-1]
        first = int(data["cursor"][2:]) if "cursor" in data else 0
        page = values[first:first+15]
        end = first+len(page)
        more = end < len(values)
        nxt = "p-"+str(end-int(self.overlap)) if more else ""
        if first and self.break_page == "loop":
            nxt, more = data["cursor"], True
        if first and self.break_page == "lost":
            nxt, more = "", True
        if first and self.break_page == "429":
            raise slack_api.RateLimited("11")
        return dict(ok=True, messages=page if backward else page[::-1], has_more=more,
                    response_metadata={"next_cursor":nxt}), self.web.scopes

    def add(self, i, bot=False):
        self.now += 1
        item = dict(user=BINDING["actor"] if bot else OWNER["user"], type="message",
                    ts=f"{self.now}.000123", text=f"synthetic {i}")
        if bot:
            item["bot_id"] = BINDING["bot"]
        self.transcript.append(item)
        return item

    def poll(self):
        self.now += 4
        reader = slack_gate.Exchange(self.store, self.slot, self.store.allowed, real=False)
        return reader.begin("reply", period_start=self.start, active_start=self.start,
                            revisions=True, inbox=slack_gate.Inbox(), before_claim=self.store.allowed,
                            durable=lambda t,text,at,s:self.accepted.append((text,s["phase"],t["instance"])))

    def seed(self):
        for i in range(15):
            self.add(i, bot=i%2 != 0)
        self.poll()
        self.assertEqual(len(self.accepted), 8)
        self.actions.clear()
        self.add(15, bot=True)
        for i in range(16,19):
            self.add(i)

    def test_pending_after_full_seen_page(self):
        self.seed()
        self.poll()
        self.assertEqual([a for a,_,_ in self.accepted[8:]],
                         ["synthetic 16", "synthetic 17", "synthetic 18"])
        self.assertEqual(len(self.actions), 2)
        self.assertEqual(len({x["latest"] for _,x in self.actions}), 1)
        self.assertGreaterEqual(self.actions[1][0]-self.actions[0][0], slack_gate.INTERNAL_POLL)
        self.assertEqual(self.store.read(self.cursor)["after"], self.transcript[-1]["ts"])
        self.assertIsNone(self.poll())
        self.assertEqual(len(self.accepted), 11)
        self.assertNotIn("synthetic", self.cursor.read_text())

    def test_reverse_burst_and_edit_outside_first_page(self):
        self.seed()
        self.reverse = self.overlap = True
        self.transcript[0].update(text="correction", edited=dict(user=OWNER["user"],ts=f"{self.now}.010000"))
        self.poll()
        self.assertEqual(self.accepted[8][:2], ("correction","edited"))
        self.assertEqual(len(self.accepted), 12)
        for i in range(19,53):
            self.add(i)
        self.poll()
        self.assertEqual([x[0] for x in self.accepted[-34:]], [f"synthetic {i}" for i in range(19,53)])
        self.assertEqual(len({k for _,_,k in self.accepted}), len(self.accepted))
        self.assertIsNone(self.poll())
        self.assertEqual(len(self.accepted), 46)

    def test_unproven_pagination_never_advances_or_delivers(self):
        self.seed()
        before = self.cursor.read_bytes()
        self.reverse = True
        for failure in ("loop", "lost", "429"):
            self.break_page = failure
            with self.assertRaises(Rejected):
                self.poll()
            self.assertEqual(self.cursor.read_bytes(), before)
            self.assertEqual(len(self.accepted), 8)
        n = len(self.actions)
        with self.assertRaisesRegex(Rejected,"cooldown"):
            self.poll()
        self.assertEqual(len(self.actions), n)
        self.now += 12
        self.break_page = ""
        self.poll()
        self.assertEqual(len(self.accepted), 11)
        self.assertFalse(any(m=="chat.postMessage" for m,_ in self.web.calls))
