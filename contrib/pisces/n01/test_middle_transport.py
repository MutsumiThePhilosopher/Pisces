"""No cloud, ledger copies, staged inputs or desktop effects."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch,Mock

from . import accelerator,middle_service,middle_transport as wire,neural_worker as worker,release,ordinary
from .conjecture import digest


def request():
    material = dict(version="weights",records=[dict(text="The currently selected file")])
    return dict(op="plan",prompt="What changed?",read=[],limit=192,thinking=128,revision="4b",
                seed=1,middle=material,neural=middle_service.packet("weights","origin",material))


class Transport(unittest.TestCase):
    def test_only_the_pinned_current_plan_crosses(self):
        plan = request()
        self.assertIn(b'"middle":',wire.encode(plan,"weights"))
        for wrong in (dict(plan,op="meaning"),dict(plan,ledger="old"),dict(plan,read=[dict(projection="stub")]),
                      dict(plan,middle=dict(plan["middle"],records=[dict(text="changed")]))):
            with self.assertRaises(ValueError):
                wire.encode(wrong,"weights")
        with self.assertRaises(ValueError):
            wire.encode(plan,"another")

    def test_channel_switches_only_between_samples(self):
        # The same local child remains the association and visual worker.
        ch = worker.Channel(Path("assets"),release=(Path("f"),"weights"),middle_service=Path("gpu"))
        self.addCleanup(ch.close)
        ch.child = Mock()
        ch.child.poll.return_value = None
        self.addCleanup(setattr,ch,"child",None)
        ch.exchange = Mock(return_value=dict(device="cpu"))
        with patch.object(accelerator,"enabled",return_value=True) as ready, \
             patch.object(wire,"exchange",return_value=dict(device="cuda:0")) as remote, \
             patch.object(accelerator,"exchange",side_effect=AssertionError):
            ch.send(dict(op="meaning",prompt="field"),[{}])
            self.assertEqual(ch.drain(2)["device"],"cpu")
            ch.send(request())
            with self.assertRaises(ValueError):
                ch.send(request())
            ready.return_value = False
            self.assertEqual(ch.drain(2)["device"],"cuda:0")
            ch.send(request())
            self.assertEqual(ch.drain(2)["device"],"cpu")
            ready.return_value = True
            plan = request()
            plan["middle"]["records"][0]["text"] = "密码：example"
            plan["neural"] = middle_service.packet("weights","origin",plan["middle"])
            ch.send(plan)
            self.assertEqual(ch.drain(2)["device"],"cpu")
            remote.assert_called_once()
            self.assertEqual(ch.exchange.call_count,3)

    def test_failure_does_not_reroll_the_same_plan(self):
        ch = worker.Channel(Path("assets"),release=(Path("f"),"weights"),middle_service=Path("gpu"))
        self.addCleanup(ch.close)
        with patch.object(accelerator,"enabled",return_value=True), \
             patch.object(wire,"exchange",side_effect=ConnectionError) as remote:
            ch.send(request())
            self.assertEqual(ch.drain(2)["error"],"ConnectionError")
            self.assertIsNone(ch.child)
            remote.assert_called_once()

    def test_legacy_endpoint_cannot_drop_the_middle(self):
        with self.assertRaises(ValueError):
            accelerator.request(request(),[])
        with self.assertRaises(ValueError):
            worker.Channel(Path("assets"),endpoint=Path("gpu"),release=(Path("f"),"weights"))
        with self.assertRaises(ValueError):
            worker.Channel(Path("assets"),middle_service=Path("gpu"))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                release.preflight(Path(d),SimpleNamespace(middle_service=Path("gpu")),Path("assets"))

    def test_handover_pins_both_the_study_and_the_device(self):
        old = dict(code="a",commit="c1",limit=release.limits(),files={"source.tar.zst":"old",
            "model":"tensor"},qualified=True,history={"tail":"owner"},device={"scope":"only"},
            version="weights",schema={"input":"keyboard"})
        new = dict(old,code="b",commit="c2",limit=release.limits(True),
                   files=dict(old["files"],**{"source.tar.zst":"new"}))
        release.same_weights(old,new)
        for key in ("version","history","device","schema","limit","qualified","files"):
            changed = deepcopy(new)
            if key=="files":
                changed[key]["model"] = "another"
            else:
                changed[key] = False
            with self.assertRaises(ValueError):
                release.same_weights(old,changed)

    def test_handover_cannot_rewind_an_advanced_owner(self):
        base = dict(stop=dict(epoch=2,through=90),trace="id",resident="s",configuration="c")
        current = dict(base,stop=dict(epoch=3,through=120))
        candidate = SimpleNamespace(history=base,version="weights",device="seat")
        prior = dict(frontier=digest(base),model="weights",device="seat")
        with patch.object(release,"cursor",return_value=base["stop"]) as cursor:
            release.continuation(None,current,prior,candidate,"seat")
            for row in (base,dict(current,trace="wrong"),dict(current,resident="another")):
                with self.assertRaises(ValueError):
                    release.continuation(None,row,prior,candidate,"seat")
            cursor.return_value = dict(epoch=2,through=90,tail="fork")
            with self.assertRaises(ValueError):
                release.continuation(None,current,prior,candidate,"seat")

    def test_stream_input_samples_after_settlement(self):
        brain = object.__new__(ordinary.Brain)
        brain.order = dict(kind="issued",tool="mouse",feedback="stream/1")
        brain.slot = SimpleNamespace(take=Mock(side_effect=[None,dict(status="confirmed")]))
        brain.paused = lambda:False
        brain.observe_pause = brain.service_change = lambda:None
        brain.clock = Mock()
        brain.active = None
        brain.running = brain.caught_up = True
        brain.permit = lambda:"admit"
        brain.alarms,brain.requests = {"visual":("frame",1,1)},[]
        brain.next_try = brain.attempts = 0
        brain.begin = Mock()
        brain.control = SimpleNamespace(project=Mock())
        brain.receive = lambda _:setattr(brain,"order",None)
        brain.pump()
        brain.begin.assert_not_called()
        brain.pump()
        brain.begin.assert_called_once()
        self.assertEqual(brain.clock.call_count,2)
