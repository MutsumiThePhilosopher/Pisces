"""Contract tests for one ordinary runtime, with no private observations or accounts."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zlib

import torch

import journal
from ledger import Ledger
from runtime import Controller,RunOptions
from . import action_space as actions,ordinary,sensory,trajectory,witnesses,world


def packet(seq,*,terminal=False):
    # Test the camera protocol on a static screen. No inference of ability
    # or of the behaviour of any real messaging application from this input.
    t = 1.+seq*10.1
    pixels = bytes(48000)
    return dict(seq=seq,terminal=terminal,t=t,utc=1700000000.+t,frames=seq*10+1,
                timestamp=t,gap=1.,process=t*.02,reaped=0.,features=[],peak=None,
                shape=[1280,800],native=None,view=b64encode(zlib.compress(pixels)).decode(),
                sha256=sha256(pixels).hexdigest(),monitor=False,blocks=0,failures=0,detail=True)


class Daily(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ledger = Ledger(self.root/"control.sqlite3")
        self.db = self.ledger.db
        self.addCleanup(self.db.close)
        with torch.random.fork_rng():
            torch.manual_seed(1)
            self.net = world.World(world.Spec(width=12,branches=3,memory=7)).eval()
        self.log = self.open_log()

    def open_log(self,readonly=False):
        return trajectory.Journal(self.ledger,self.net,"world","language",readonly=readonly)

    def test_foreground_can_change_during_a_single_effect(self):
        from . import activities as a
        from types import SimpleNamespace as S
        tasks = a.Activities()
        before = tasks.prepare(dict(goal="read an earlier entry",tool="find"),
                               "proposal",1,"lease")
        tasks.put(before)
        tasks.put(tasks.reflect(dict(question="which date?"),"think",2))
        self.assertEqual(tasks.get()["request"],"lease")
        tasks.put(tasks.reflect(dict(activity="an interruption",goal="check"),
                                "other",3))
        tasks.put(tasks.receive("a1",dict(tool="find"),dict(status="confirmed"),4,"receipt"))
        self.assertEqual(tasks.get()["id"],"a2")
        self.assertEqual(tasks.states["a1"]["last"],"receipt")
        self.assertEqual(tasks.states["a1"]["question"],"which date?")
        self.assertIsNone(tasks.states["a1"]["request"])
        # Exercise the real dispatch pump with an outstanding, unfinished
        # tool. There is no external device or model in this boundary check.
        brain = object.__new__(ordinary.Brain)
        calls = []
        brain.order = dict(kind="issued",id="lease")
        brain.slot = S(take=lambda:None)
        brain.clock = brain.observe_pause = brain.service_change = lambda:None
        brain.permit = lambda:"admit"
        brain.paused = lambda:False
        brain.requests = []
        brain.alarms = {}
        brain.active = None
        brain.caught_up = brain.running = brain.accelerated = True
        brain.next_try = brain.attempts = 0
        brain.control = S(project=lambda:None)
        brain.begin = lambda:calls.append(brain.triggers())
        brain.pump()
        self.assertFalse(calls)
        brain.alarms["visual"] = ("scene",20,1)
        brain.pump()
        self.assertEqual(calls[0]["kinds"],["visual"])
        self.assertEqual(brain.order["id"],"lease")

    def test_changed_input_binds_a_new_prediction_before_one_preparation(self):
        # The previous turn proposed a new tab. Now the author wants the
        # address field in the current one. There is deliberately no executor.
        from collections import Counter
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import activities as a,operations
        from .conjecture import digest
        uid = "developer:decision"
        with self.db:
            trajectory.transaction(self.db)
            self.log.record(uid,a.LANGUAGE,dict(kind="started"),kind="receipt")
        relay = self.root/"unavailable"
        relay.touch(mode=0o600)
        snap = dict(desktop_input=True,refs={},default_refs=[],tools=["keys"],
                    history=self.log.history.version,scope=operations.public_scope(relay),
                    when=trajectory.stamp(),control=1,data={},
                    prospect=dict(intent="earlier",parameters=digest(["keys",dict(
                        events=[dict(key="Ctrl+t")])])))
        work = ordinary.Work(uid,snap,middle=dict(version="test"))
        request = a.parse('{"input":"<Ctrl+l>"}',snapshot=snap)
        args,refs = a.dispatchable(request,snap)
        operations.validate("keys",args)
        brain = object.__new__(ordinary.Brain)
        brain.control_version = brain.epoch = 1
        brain.db,brain.log,brain.root = self.db,self.log,self.root
        brain.control = S(stop=False)
        brain.revision = "language"
        brain.permit = lambda:"admit"
        brain.activities = a.Activities()
        brain.resident = S(meaning=None,release=S(version="world"),generation=1)
        brain.slot = S(tools=["keys"],bridge=relay)
        brain.order = None
        brain.eye = S(last_condition=None)
        brain.pointer_uncertain = False
        brain.practice = S(plan=lambda *args:None)
        brain.associations = S(bound={},accept=lambda *args:None)
        brain.experiences = S(annotate=lambda *args:None)
        brain.decisions = Counter()
        trial = dict(as_of=dict(version="world",generation=1))
        with patch.object(self.log.session.owner,"prospect",return_value=trial) as evaluate:
            brain.consider_input(work,request,args,refs,[])
            evaluate.assert_called_once_with(brain.resident,tool="keys",args=args,refs=refs,permitted=True)
        order = brain.order
        self.assertEqual(order["kind"],"prepared")
        self.assertEqual(order["prospect"]["intent"],uid)
        self.assertEqual(brain.decisions,{"keys":1})
        self.assertIsNone(brain.check(order))
        revised = dict(order,args=dict(events=[dict(key="Ctrl+t")]))
        self.assertEqual(brain.check(revised),"prediction_mismatch")
        self.assertEqual(self.log.read(order["proposal"])["prediction"],digest(order["prospect"]))
        self.assertFalse(any(x.speaker==a.REPORT for x in self.log.history.events))

    def test_ordinary_no_silent_substitution(self):
        self.assertEqual(RunOptions().model,"n02")
        with self.assertRaisesRegex(ValueError,"--assets"):
            Controller(self.root,RunOptions())
        with self.assertRaisesRegex(ValueError,"unknown controller"):
            Controller(self.root,RunOptions(model="guess"))
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            ordinary.configure(self.root,self.root)
        self.assertFalse((self.root/"neural.json").exists())
        (self.root/"neural.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"separate state"):
            Controller(self.root,RunOptions(model="script"))

    def note(self,k,text,version=0,public=True):
        m = dict(command="remember" if text else "withdraw-note",subject=k,text=text,after=version)
        e = journal.edit(self.ledger,m,100+version)
        if not public:
            e["visible_to"] = ["another"]
        self.ledger.ingest(e)
        return witnesses.uid(e["id"])

    def test_a_correction_retires_dependent_readings_on_restart(self):
        first = self.note("sampling","The readings differ.")
        unseen = self.note("unrelated","Unshared",public=False)
        second = self.note("report","Only a small area changed.")
        source = witnesses.Visible(self.log)
        source.sync()
        self.assertIsNone(self.log.history.read(unseen))
        with self.db:
            trajectory.transaction(self.db)
            self.log.record("comparison","workbench/1",{},[first,second])
            detail = dict(note="Uncertain interpretation",evidence=[first,second])
            self.log.record("memory","test",detail,["comparison"])
        source.retain("memory",detail)
        self.assertEqual(source.recall([first])["ref"],"memory")
        before = self.log.history.version
        third = self.note("sampling","Only the sampling rates differ.",1)
        source.sync()
        self.assertEqual(source.status()["superseded"],1)
        self.assertIsNone(source.recall([second,third]))
        reopened = self.open_log(readonly=True)
        view = witnesses.Visible(reopened)
        self.assertEqual(view.revisions,1)
        h = reopened.history
        self.assertIsNotNone(h.available("memory",100,known=before))
        self.assertIsNotNone(h.read("memory"))
        self.assertIsNone(h.available("memory",100))
        self.assertIsNotNone(h.available(second,100))
        self.assertIsNotNone(h.available(third,100))
        self.note("sampling",None,2)
        source.sync()
        self.assertIsNone(self.log.history.available(third,100))
        self.assertEqual(self.log.history.version,before+2)

    def test_a_truncated_interpretation_is_not_recalled(self):
        view = witnesses.Visible(self.log)
        view.retain("end",dict(note="I thought",evidence=["p"],truncated=True))
        self.assertFalse(view.notes)

    def test_rereading_preserves_the_event_and_an_unrelated_hypothesis(self):
        """Two different readings of an unchanged view, followed by a correction."""
        from PIL import Image
        from . import activities as a,av_recall,av_state,operations,visual_memory
        from . import reappraisal as review
        from .conjecture import canonical
        log = self.log
        index = av_recall.Experiences(log)
        frame = visual_memory.encoding(Image.new("RGB",(300,150)),"first","view")
        with self.db:
            trajectory.transaction(self.db)
            log.record("first","sensor",dict())
            code = visual_memory.bind_pixels(log,frame)
        def observe(n):
            t = "turn:"+str(n)
            source = "capture:"+str(n)
            snap = dict(history=log.history.version,when=n*1_000_000,activity="a1",version=n,
                        model="m",visual="v",state=None,perception=dict(version=av_state.VERSION,
                        contacts=[]),refs={"e1":source},tools=["look"],default_refs=[source])
            index.readings.offer(snap,[dict(frame,source=source)],[dict(ref="e1")])
            with self.db:
                trajectory.transaction(self.db)
                log.record(t,a.LANGUAGE,dict(kind="started"))
                log.record(source,"sensor",dict())
                link = trajectory.attachment(self.db,canonical(dict(context=snap)).encode())
                log.record("working:"+t,a.LANGUAGE,dict(turn=t,perception=True,request=link,
                           codes=[code]),[t,code])
            index.bind(t,snap,link,[code])
            return t,snap
        def reflect(n,**changes):
            t,snap = observe(n)
            req = a.parse(canonical(dict(refs=["e1"],**changes)))
            _,refs = a.dispatchable(req,snap)
            review.check(log.history,req,snap,refs,snap["when"])
            uid = "reflection:"+t
            row = dict(turn=t,request=req,refs=refs,produced=snap["when"],activity="a1")
            with self.db:
                trajectory.transaction(self.db)
                log.record(uid,a.INNER,row,[t])
                review.write(log,uid,row,snap)
            index.annotate(uid,row)
            return uid,snap
        old,_ = reflect(1,finding="我移动了指针。",idea="可能需要更大的视野。")
        newer,_ = reflect(2,finding="刚才请求的是拍照。")
        index = av_recall.Experiences(self.open_log(True))
        before = log.history.version
        corrected,snap = reflect(3,corrects=["r1"],finding="未要求移动，图中有一个指针。")
        self.assertIn("当前画面依据",review.reminder(snap))
        self.assertEqual(snap["reviews"]["r1"]["uid"],review.claim(old,"finding"))
        self.assertEqual(snap["refs"]["e1"],"capture:3")
        self.assertEqual(review.target(dict(corrects=["r1","r2"]),snap),
                         [review.claim(old,"finding"),review.claim(newer,"finding")])
        h = self.open_log(True).history
        old_claim = review.claim(old,"finding")
        self.assertTrue(h.available(old_claim,4_000_000,known=before))
        self.assertIsNone(h.available(old_claim,4_000_000))
        self.assertTrue(h.available(old,4_000_000))
        self.assertTrue(h.available(review.claim(old,"idea"),4_000_000))
        self.assertTrue(h.available(review.claim(newer,"finding"),4_000_000))
        self.assertEqual(h.roots[review.claim(corrected,"finding")],{"capture:3"})
        self.assertFalse(operations.find(h,dict(query="我移动了指针"),4_000_000)["matches"])
        self.assertTrue(operations.find(h,dict(query="更大的视野"),4_000_000)["matches"])
        with self.assertRaises(ValueError):
            a.parse('{"corrects":"r1","tool":"look","refs":["e1"],"finding":"我看错了。"}')
        with self.assertRaises(ValueError):
            a.dispatchable(a.parse('{"corrects":"r3","refs":["e1"],"finding":"我看错了。"}'),snap)
        with self.assertRaises(ValueError):
            review.check(h,dict(corrects="r1"),snap,["capture:3"],4_000_000)
        index = av_recall.Experiences(self.open_log(True))
        self.assertFalse(observe(4)[1].get("reviews"))

    def test_replay_boundary_not_an_extra_observation(self):
        with self.db:
            trajectory.transaction(self.db)
            self.log.record("before","local",dict(label="before the first frame"))
        eye = sensory.Field(self.log,self.root)
        with self.db:
            first = eye.consume("archive",packet(0),True)
        self.assertTrue(first["ready"])
        self.assertIsNotNone(self.log.history.read("before"))
        view = self.log.read(first["uid"])["summary"]
        self.assertTrue(view["visual_covered"])
        self.assertIsNone(view["audio_covered"])
        old = self.log.status()
        restored = self.open_log()
        self.assertEqual(old,restored.status())
        eye = sensory.Field(restored,self.root)
        with self.db:
            self.assertTrue(eye.consume("archive",packet(0),True)["duplicate"])
        self.assertEqual(old,restored.status())
        with self.assertRaisesRegex(ValueError,"reused"):
            eye.consume("archive",dict(packet(0),terminal=True),True)
        with self.db:
            outcome = eye.consume("archive",packet(1),True)
        self.assertFalse(restored.read(outcome["uid"])["visual"]["gap"])
        self.assertEqual(restored.session.owner.observations,2)
        self.assertEqual(restored.session.status()["received"],0)
        self.assertIsNone(restored.session.owner.pending)
        self.assertEqual(restored.session.owner.serial,0)
        with self.db:
            eye.consume("archive",packet(2,terminal=True),True)
        check = self.open_log(True)
        self.assertEqual(restored.status(),check.status())
        self.assertEqual(sensory.Field(check,self.root).counters,eye.counters)
        self.assertIsNone(check.session.owner.pending)

    def test_sensor_failures_not_scored_as_stillness(self):
        eye = sensory.Field(self.log,self.root)
        with self.assertRaisesRegex(ValueError,"declared"):
            eye.consume("old",packet(0),False)
        with self.db:
            eye.consume("old",packet(0),True)
            bad = eye.consume("old",dict(packet(1),sha256=None,view=None,failures=1),True)
            again = eye.consume("old",dict(packet(2),failures=1),True)
        self.assertTrue(self.log.read(bad["uid"])["visual"]["censored"])
        self.assertTrue(self.log.read(again["uid"])["visual"]["gap"])
        self.assertEqual(self.log.session.status()["received"],0)
        with self.assertRaisesRegex(ValueError,"discontinuous"):
            eye.consume("old",packet(4),True)

    def test_broken_memory_must_not_trigger_a_replacement(self):
        with self.db:
            trajectory.transaction(self.db)
            self.log.record("p","local",dict(text="an experience"))
        with self.db:
            self.db.execute("UPDATE neural_blob SET data=?",(zlib.compress(b"[]"),))
        with self.assertRaisesRegex(ValueError,"changed"):
            self.open_log(True)

    def test_an_activity_may_have_a_model_supplied_name(self):
        from .activities import Activities
        memory = Activities()
        first = memory.prepare({"goal":"continue"},"p1",10,"r1")
        memory.put(first)
        memory.put(memory.receive("a1",{"tool":"measure"},{"status":"confirmed"},11,"c1"))
        name = "查看变化的来由"
        other = memory.prepare({"activity":name},"p2",12,"r2")
        self.assertNotEqual(other["id"],first["id"])
        self.assertIsNone(other["last"])
        memory.put(other)
        self.assertEqual(memory.select({"activity":name}),other["id"])
        self.assertEqual(memory.select({"activity":"a1"}),first["id"])
        self.assertEqual(memory.states["a1"]["last"],"c1")

    def test_pointer_can_return_between_thoughts_on_an_unchanged_desktop(self):
        import time
        from . import working_memory
        eye = sensory.Field(self.log,self.root)
        first = int(time.time())-6
        for i,xy in enumerate(([112,80],[428,350],[428,350],[112,80])):
            at = first+i*.25
            point = dict(sampled=at,point=xy,sha256=sha256(b"cursor").hexdigest())
            frame = dict(packet(i),t=1+i*.25,timestamp=1+i*.25,frames=1+i,
                         utc=at,acquired=at,camera=dict(cursor=point))
            with self.db:
                eye.consume("desktop",frame,False)
        start,end = (first-1)*1000000,(first+1)*1000000
        summary = eye.sampled_since(start,end)
        key = "最近实测指针位置_连续相同位置只列首次"
        self.assertEqual(summary["像素变动包数"],0)
        self.assertEqual(summary[key]["采样包号_距今毫秒_横纵像素"],
                         [[0,1000,112,80],[1,750,428,350],[3,250,112,80]])
        self.assertEqual(sensory.Field(self.open_log(),self.root).sampled_since(start,end),summary)
        snap = dict(data={"身份":"observer","上个已处理快照后":summary},
                    tools=["mouse"],refs={},when=end)
        self.assertIn("[1,750,428,350]",working_memory.prompt(snap,[]))
        self.assertNotIn(key,eye.sampled_since(end-450000,end))
        eye.recent_samples[-1]["gap"] = True
        self.assertNotIn(key,eye.sampled_since(start,end))

    def test_observation_waiting_for_an_upgrade_keeps_its_time(self):
        from . import live_relay
        import time
        eye = sensory.Field(self.log,self.root)
        when = time.time()-42.
        frame = dict(packet(0),utc=when,acquired=when)
        with self.assertRaisesRegex(ValueError,"declared"):
            eye.consume("desktop",frame,False)
        received = round((when+.1)*1e6)
        with self.db:
            hit = eye.consume("desktop",frame,False,relay_at=received)
        self.assertEqual(self.log.history.read(hit["uid"]).happened,round(when*1e6))
        self.assertIsNone(self.log.read(hit["uid"])["visual"]["prior"])
        restored = sensory.Field(self.open_log(),self.root)
        self.assertTrue(restored.consume("desktop",frame,False,relay_at=received)["duplicate"])
        self.assertEqual(restored.counters["live"],1)
        before = int((when-1)*1e6)
        view = eye.sampled_since(before,received)
        self.assertEqual(view["采样包数"],1)
        self.assertEqual(view["监音包数"],0)
        self.assertEqual(restored.sampled_since(before,received),view)
        self.assertEqual(restored.sampled_since(received,received+5000000)["采样包数"],0)
        self.assertFalse(live_relay.upgrading(self.root,1))
        live_relay.migration_marker(self.root,1)
        self.assertTrue(live_relay.upgrading(self.root,1))
        self.assertFalse(live_relay.upgrading(self.root,2))

    def test_wait_applies_to_a_visual_change_during_generation(self):
        from .activities import Activities
        owner = object.__new__(ordinary.Brain)
        owner.activities = Activities()
        owner.alarms = {}
        owner.notify("visual","f1",100)
        owner.notify("visual","f2",101)
        owner.notify("deadline","another",102)
        args = dict(events=["input","sound"],seconds=30)
        proposal = dict(tool="wait",args=args)
        owner.activities.put(owner.activities.prepare(proposal,"p",103,"r"))
        owner.notify("sound","s",104)
        outcome = owner.activities.receive("a1",proposal,dict(status="confirmed"),105,"c")
        self.assertEqual(owner.excluded_alarms(outcome),
                         {"visual":dict(ref="f2",first=100,count=2)})
        self.assertEqual(outcome["watch"]["due"],30000105)
        failed = owner.activities.receive("a1",proposal,dict(status="failed"),105,"c")
        self.assertFalse(owner.excluded_alarms(failed))

    def test_normal_choices_are_bound_to_offered_actions(self):
        offer = actions.menu(["rest","measure"],{})
        result = dict(selected=1,logits=[0.,1.],conditional=[.27,.73])
        self.assertEqual(actions.choose(offer,result),"measure")
        with self.assertRaises(ValueError):
            actions.choose(offer,dict(result,selected=0))
        self.assertIsNone(actions.forecast("未知")["repeated"])
        self.assertIs(actions.forecast("旧\n重复")["repeated"],True)
        self.assertIs(actions.forecast("新\n变化")["repeated"],False)

    def test_pointer_uses_only_visible_target_and_disables_file_shortcuts(self):
        from . import pointer,passive_source,operations
        import numpy as np
        old = operations.allowed(self.root)
        new = operations.allowed(self.root,True)
        self.assertNotIn("mouse",old)
        self.assertIn("mouse",new)
        self.assertFalse({"read","list"}.intersection(new))
        size = [847,569]
        w,h = size
        raw = np.arange(w*h*3,dtype=np.uint8).tobytes()
        field = passive_source.reduce_display((w,h,[raw[k::3] for k in range(3)]),None,None)
        args = dict(x=322,y=278,action="click")
        operations.validate("mouse",args)
        anchor = dict(shape=size,method="overview",seal=pointer.neighborhood(field,size,args))
        self.assertTrue(pointer.check_pixels(raw,size,args,anchor))
        changed = bytearray(raw)
        changed[:36] = bytes(36)
        self.assertTrue(pointer.check_pixels(changed,size,args,anchor))
        offset = 3*(w*args["y"]+args["x"])
        changed[offset:offset+40] = bytes(40)
        self.assertFalse(pointer.check_pixels(changed,size,args,anchor))

    def test_carried_goal_keeps_its_original_author_and_revision(self):
        from . import activities as a,working_memory
        tasks = a.Activities()
        with self.db:
            trajectory.transaction(self.db)
            self.log.record("scene",sensory.VERSION,{},at=10)
            self.log.record("r1",a.INNER,dict(request=dict(goal="learn",refs=["e2"]),
                            refs=["scene"],produced=20),at=20)
            self.log.record("r2",a.INNER,dict(request=dict(question="where",refs=[]),
                            refs=["scene"],produced=30),at=30)
        tasks.put(tasks.reflect(dict(goal="learn"),"r1",20))
        tasks.put(tasks.reflect(dict(question="where"),"r2",30))
        tasks.put(tasks.prepare(dict(tool="look"),"r3",40,"action"))
        tasks.put(tasks.receive("a1",dict(tool="look"),dict(status="confirmed"),50,"result"))
        o = working_memory.authorship(self.log,tasks,60,str)
        self.assertEqual([e["当时记录"] for e in o],["r1","r2"])
        self.assertTrue(o[0]["自己显式引用"])
        self.assertFalse(o[1]["自己显式引用"])
        self.assertEqual(o[0]["关联的来源种类和数目"],{"视听采样":1})
        tasks.put(tasks.reflect(dict(goal="reconsider"),"r4",70))
        self.assertEqual(tasks.authored["a1"]["goal"],"r4")

    def test_no_action_is_a_valid_update_not_a_device_order(self):
        from . import activities as a,operations
        keys = operations.allowed(self.root,True)
        self.assertFalse({"wait","rest","pause_activity","finish"}.intersection(keys))
        snap = dict(tools=keys,refs={"e1":"one"},default_refs=["one"])
        request = a.parse('{"question":"What changed?","refs":["e1"]}')
        self.assertNotIn("tool",request)
        self.assertEqual(a.dispatchable(request,snap),({},["one"]))
        item = a.Activities().reflect(request,"reflection",101)
        self.assertIsNone(item["request"])
        self.assertIsNone(item["watch"])
        self.assertEqual(item["phase"],"open")
        self.assertNotIn("tool",a.parse("{}"))
        with self.assertRaises(ValueError):
            a.parse("not JSON")
        with self.assertRaises(ValueError):
            a.dispatchable(a.parse('{"tool":"wait","args":{"seconds":5}}'),snap)
        self.assertEqual(a.dispatchable(a.parse('{"tool":"wait","args":{"seconds":5}}'),
                         dict(snap,tools=["wait"]))[0]["seconds"],5)
