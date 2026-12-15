"""Small checks for observed failure modes. No claims about desktop semantics."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
import zlib

import numpy as np
from PIL import Image
import torch

from ledger import Ledger
from . import av_audio,av_core,av_features,av_hearing,av_recall,av_relay,av_source,av_state
from . import trajectory,world
from .av_assets import VOICE,VISION,REVIEW
from . import av_review,av_listen,operations,av_regions,av_focus,visual_memory


def keyframe(pixels):
    return dict(sha256=sha256(pixels).hexdigest(),
                rgb=base64.b64encode(zlib.compress(pixels,2)).decode())


class Transport(unittest.TestCase):
    def test_relocation_and_foveal_window_do_not_pin_a_location(self):
        from PIL import ImageDraw
        # A white-space separated mark and its caption, at two origins.
        img = Image.new("RGB",(680,412),(35,50,55))
        def patch(x,y):
            drawing = ImageDraw.Draw(img)
            drawing.rounded_rectangle((x-10,y,x+10,y+20),3,fill="white")
            drawing.text((x-22,y+45),"example",fill="white")
        patch(148,85)
        patch(418,223)
        baseline = av_regions.candidates(img)
        self.assertGreaterEqual(len(baseline),2)
        first = av_regions.choose(img,[],None,"tap",1.)
        second = av_regions.choose(img,["examined/"+first[0]],None,"tap",1.)
        self.assertNotEqual(first[2],second[2])
        for key,crop,(x,y,w,h),points,priority in (first,second):
            self.assertTrue(all(x<=a<x+w and y<=b<y+h for a,b in points))
            self.assertLess(crop.width*crop.height,200000)
        self.assertFalse(av_regions.candidates(Image.new("RGB",(219,151))))

    def test_foveal_read_keeps_registration_without_other_images(self):
        image = Image.new("RGB",(81,83))
        detail = visual_memory.encoding(image,"eye","region")
        detail["area"] = dict(rect=[450,30,81,83],when=29.,sites=[[480,70]],priority=1.,ref="eye")
        overview = visual_memory.encoding(Image.new("RGB",(95,70)),"eye","panorama")
        snap = dict(perception={"contacts":[]},data={},refs={},images=[],default_refs=[],
                    when=30000000,panorama={"ref":"eye"},detail=detail["area"],
                    trigger={"kinds":["continuous"]},cues=["earlier"])
        focus = av_focus.Focus()
        result = focus.allocate(snap,[overview,detail])
        self.assertEqual(result,[detail])
        self.assertNotIn("panorama",snap)
        self.assertEqual(snap["focus"]["material"]["图号"],1)
        self.assertEqual(snap["default_refs"],["eye"])
        focus.bound(snap)
        focus.considered(dict(request=dict(question="接下来会发生什么")))
        follow = dict(snap,when=40000000)
        focus.allocate(follow,[overview,detail])
        self.assertTrue(follow["focus"]["pursued"])
        focus.bound(follow)
        focus.considered(dict(request=dict(question="接下来又会发生什么")))
        self.assertIsNone(focus.resume(41000000))

    def test_voice_can_take_the_floor_without_a_picture_or_an_operation(self):
        heard = dict(依据="e1",距采样秒=3.,暂定转写="听不太清")
        snap = dict(perception={"contacts":["av:voice"]},data={"回环里听见的话_身份与内容未核实":[heard]},
                    refs={"e1":"av:voice"},images=[],default_refs=[],
                    when=30000000,trigger={"kinds":["sound"]})
        frames = [visual_memory.encoding(Image.new("RGB",(95,70)),"eye","panorama")]
        result = av_focus.Focus().allocate(snap,frames)
        self.assertFalse(result)
        self.assertEqual(snap["focus"]["material"],heard)
        self.assertNotIn("tool",snap)

    def test_prior_finding_can_return_without_a_preselected_action(self):
        from .av_interests import Opportunities
        interests = Opportunities()
        interests.history = lambda k,t:k!="withdrawn"
        interests.enter(dict(data={"身份":"整理会议资料，弄清目前安排"}))
        for i,text in enumerate(("照片里有一片树叶","发现会议资料待确认","会议资料已修改")):
            source = "withdrawn" if i==2 else str(i)
            fixation = dict(rect=[10*i,40,60,50],key="pixels/"+str(i),source=source,when=200)
            interests.record(fixation,dict(request=dict(finding=text),refs=[source]),"note"+str(i))
        bid = interests.bid(300)
        self.assertEqual(bid["uid"],"note1")
        self.assertNotIn("tool",bid)
        interests.enter(dict(focus={"follows":bid["key"],"decision":"inquiry/1"}))
        self.assertNotEqual(interests.bid(400)["uid"],bid["uid"])
        interests.enter({})
        self.assertIsNone(interests.bid(1900_000_000))

    def test_self_goal_recalls_grounded_position_and_respects_withdrawal(self):
        from .av_interests import Opportunities
        index = Opportunities()
        active = {"earlier","source","goal","later"}
        index.history = lambda k,t:k in active
        sight = dict(rect=[56,179,81,96],key="pixels/123",source="source",when=100)
        index.record(sight,dict(request=dict(finding="这张图的下方标着本周会议资料"),
                     refs=["source"]),"earlier")
        index.record(None,dict(request=dict(goal="找到本周会议资料"),activity="a",
                     produced=200,refs=["source"]),"goal")
        index.record(dict(sight,when=300),dict(request=dict(finding="这张图很亮"),
                     refs=["source"]),"later")
        result = index.locate(400)
        self.assertEqual((result["uid"],result["goal_ref"]),("earlier","goal"))
        self.assertEqual(result["key"],sight["key"])
        self.assertNotIn("tool",result)
        active.remove("source")
        self.assertIsNone(index.locate(450))
        active.add("source")
        index.record(None,dict(request=dict(done=True),activity="a"),"response")
        self.assertIsNone(index.locate(500))

    def test_current_view_rechecks_position_after_motion_or_window_change(self):
        from unittest.mock import patch
        orig = Image.new("RGB",(352,246),(33,72,91))
        native = dict(canvas=keyframe(orig.tobytes()),shape=list(orig.size),sha256="valid")
        thread = dict(初次视野="origin",早先范围=[110,123,60,65])
        report = dict(tool="mouse",result=dict(current_at_capture=True,observed=40.,
                      box=[50,60,240,150],shape=list(orig.size)))
        image = orig.crop((50,60,290,210))
        with patch.object(visual_memory.sensory,"locate",return_value=native):
            a = visual_memory.recheck(None,thread,image,report,"new")
            self.assertEqual(a["source"],"new")
            self.assertEqual(a["context"]["rect"],thread["早先范围"])
            self.assertIn("相同",thread["所看局部像素核对"])
            image.paste((64,128,0),(60,65,95,95))
            b = visual_memory.recheck(None,thread,image,report,"second")
            self.assertNotEqual(a["view"],b["view"])
            self.assertIn("变化",thread["所看局部像素核对"])
            report["result"]["box"][0] = 111
            self.assertIsNone(visual_memory.recheck(None,thread,image,report,"third"))
            report["tool"] = "inspect"
            self.assertIsNone(visual_memory.recheck(None,thread,image,report,"past"))

    def test_motor_coordinates_follow_shown_structure_and_exact_result(self):
        from . import pointer,activities as a
        snap = dict(refs={"e1":"history"},tools=["mouse"],default_refs=["history"])
        area = dict(rect=[20,82,148,133],sites=[[90,190],[88,111]])
        pointer.register(snap,[dict(source="current",area=area)])
        action = a.parse('{"tool":"mouse","args":{"action":"click","point":"p1"}}')
        bound,refs = a.dispatchable(action,snap)
        self.assertEqual(bound,dict(action="click",x=88,y=111))
        self.assertEqual(refs,["history","current"])
        self.assertNotIn("x",action["args"])
        later = dict(tools=["mouse"],refs={},default_refs=[],
                     investigating=dict(早先位置=area["sites"]))
        patch = dict(source="new",context=area,matched=False)
        pointer.register(later,[{},patch])
        with self.assertRaises(ValueError):
            a.dispatchable(action,later)
        patch["matched"] = True
        pointer.register(later,[{},patch])
        self.assertEqual(a.dispatchable(action,later),(bound,["new"]))

    def test_unfinished_goal_can_resume_after_relevant_feedback_only(self):
        from .av_interests import Opportunities
        index = Opportunities()
        index.history = lambda k,t:True
        sight = dict(rect=[10,90,130,170],key="pixels/1",source="photo",when=100)
        index.record(sight,dict(request=dict(finding="记录是本周活动日程表"),
                     refs=["photo"]),"read")
        goal = "查看本周活动日程表"
        index.record(None,dict(request=dict(goal=goal),produced=200,activity="w"),"aim")
        index.enter(dict(focus=dict(goal_ref="aim")))
        self.assertIsNone(index.locate(300))
        index.enter({})  # An interrupted turn did not use it.
        self.assertEqual(index.locate(310)["goal_ref"],"aim")
        index.enter(dict(focus=dict(goal_ref="aim")))
        index.record(None,dict(request=dict(tool="mouse"),activity="w"),"asked")
        index.enter(dict(investigating=dict(自己提出的目标=goal)))
        step = dict(request=dict(finding="光标还没有移到活动日程表上"),produced=400,activity="w")
        index.record(None,step,"follow")
        index.enter({})
        index.record(None,dict(request=dict(goal="确定电脑的音量"),produced=500,activity="w"),"new")
        pending = index.locate(600)
        self.assertTrue(pending["interrupted"])
        self.assertEqual(pending["progress_ref"],"follow")
        index.enter(dict(focus=dict(goal_ref="aim")))
        index.record(None,dict(request=dict(tool="mouse"),activity="w"),"second-ask")
        index.enter(dict(investigating=dict(自己提出的目标=goal)))
        index.record(None,step,"second")
        self.assertIsNone(index.locate(700))

    def test_difference_retains_tiny_changes_outside_the_region(self):
        from .av_consequence import difference
        left = Image.new("RGB",(500,360),(34,49,81))
        right = left.copy()
        right.paste((255,255,255),(471,3,474,10))
        area = [50,120,150,100]
        diff = difference(left,right,(20,20),area)
        self.assertEqual(diff["变化外框"],[491,23,3,7])
        self.assertEqual(diff["原关注区内变动像素"],0)
        right.putpixel((31,108),(32,17,92))
        diff = difference(left,right,(20,20),area)
        self.assertEqual((diff["原关注区内变动像素"],diff["变动像素"]),(1,22))

    def test_surround_follows_a_surface_not_the_desktop_origin(self):
        from PIL import ImageDraw
        from .av_layout import surround
        for x,y in ((15,25),(213,118)):
            image = Image.new("RGB",(960,600),(28,40,61))
            draw = ImageDraw.Draw(image)
            draw.rectangle((x,y,x+471,y+289),fill=(245,244,246))
            for j in range(6):
                draw.text((x+25,y+15+28*j),"An earlier draft in a long paragraph",fill=(10,15,20))
            small = [x+34,y+41,119,74]
            rect = surround(image,small)
            self.assertEqual(rect,[x,y,472,290])
            capture = dict(box=[130,60,960,600],shape=[1200,760],observed=339.)
            larger = visual_memory.neighborhood("r",image,capture,dict(
                           rect=[small[0]+130,small[1]+60,119,74]))
            self.assertEqual(larger["source"],"r")
            self.assertEqual(larger["context"]["rect"],[x+130,y+60,472,290])

    def test_sparse_refresh_and_still_view_have_a_new_capture(self):
        previous = keyframe(os.urandom(96*63*3))
        raw = zlib.decompress(base64.b64decode(previous["rgb"]))
        current = keyframe(raw[:190]+bytes(12)+raw[202:])
        patch = av_source.residual(current,previous)
        self.assertIn("delta",patch)
        entry = dict(shape=[96,63],canvas=patch,seq=2)
        out = av_relay.restore_canvas(entry,previous)
        self.assertEqual(out,current)
        entry["canvas"] = av_source.residual(current,current)
        self.assertEqual(av_relay.restore_canvas(entry,current),current)
        with self.assertRaises(ValueError):
            av_relay.restore_canvas(dict(entry,canvas=patch),current)

    def test_native_rate_and_disconnect(self):
        m = av_audio.Mixer()
        def block(at):
            return dict(device="test.monitor",epoch=1,rate=48000,format="s16le",channels=2,
                        first=at,frames=3840,end_ns=time.time_ns(),stalled=False,
                        ticks=[round(1.e9*at/48000)+20_000_000*i for i in range(4)],
                        pcm=base64.b64encode(zlib.compress(bytes(15360))).decode())
        a = m.receive(block(0),time.time())
        b = m.receive(block(7680),time.time())
        self.assertFalse(a["gap"])
        self.assertTrue(b["gap"])
        self.assertEqual((len(a["wave"]),b["start"]),(1280,2560))
        self.assertFalse(a["wave"].any())
        with self.assertRaises(ValueError):
            m.receive(block(7680),time.time())

    def test_old_samples_expire_without_wrapping_into_the_present(self):
        ring = av_hearing.Ring(1)
        wave = np.arange(9000,dtype=np.int16)
        ring.append(0,wave)
        ring.append(9000,wave)
        self.assertEqual(ring.first,2000)
        np.testing.assert_array_equal(ring.read(9000,18000),wave)
        with self.assertRaises(ValueError):
            ring.read(1999,2000)

    def test_visual_overload_retains_change_context(self):
        q = av_relay.Latest(3)
        for i in range(3):
            q.add(dict(seq=i,canvas=i==0))
        self.assertEqual(q.add(dict(seq=3))["seq"],1)
        self.assertEqual([q.take()["seq"] for _ in range(3)],[0,2,3])


class Evidence(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.ledger = Ledger(Path(self.root.name)/"control.sqlite3")
        self.addCleanup(self.ledger.db.close)
        with torch.random.fork_rng():
            self.net = world.World(world.Spec(width=12,branches=3,memory=7)).eval()
        self.log = trajectory.Journal(self.ledger,self.net,"w","l")
        self.p = av_state.Percepts(self.log)

    def publish(self,row):
        now = trajectory.stamp()
        packet = dict(av=1,index=self.p.next.get("tap",0),data=row,computed=now/1e6)
        result = self.p.accept("tap",packet,now)
        self.assertTrue(self.p.accept("tap",packet,now)["duplicate"])
        return result["uid"]

    def capture(self,first=0,gap=False):
        return self.publish(dict(kind="audio",channel="system.monitor/1",start=first,
                     end=first+10240,blocks=8,native_samples=[first*3,(first+10240)*3],
                     captured=time.time(),detector=VOICE,steps=20,peak=0,source_shape=[48000,2],
                     gap=gap,commitment=sha256(bytes(30720)).hexdigest()))

    def transcript(self,version,final,end=10240):
        return self.publish(dict(kind="transcript",channel="system.monitor/1",encoder=VOICE,
                     version=version,final=final,text="欢迎大家来" if final else "欢迎大",
                     start=0,end=end,captured=time.time()))

    def test_bound_pixels_can_only_stand_for_remote_inputs(self):
        from . import accelerator, handover_review
        source = "sample"
        view = visual_memory.encoding(Image.new("RGB",(311,259),(140,140,36)),source,"view")
        with self.ledger.db:
            trajectory.transaction(self.ledger.db)
            self.log.record(source,"test",dict(screen=view["view"]))
            uid = visual_memory.bind_pixels(self.log,view)
        record = self.log.read(uid)
        visual_memory.verify_pixels(self.ledger.db,uid,record)
        self.assertEqual(record["view"],view["view"])
        with self.assertRaises(ValueError):
            visual_memory.verify_pixels(self.ledger.db,uid,dict(record,source="unknown"))
        read = [visual_memory.code(self.log,uid)]
        request = dict(op="plan",prompt="?",limit=60,revision="l",read=read)
        packet = json.loads(accelerator.request(request,[view]))
        self.assertEqual(packet["images"][0]["hash"],record["view"])
        with self.assertRaises(ValueError):
            handover_review.check_math(dict(result={"imprints":[]},report={}),[uid],{uid:record})
        self.assertIsNone(visual_memory.compare(self.log,uid,uid))

    def test_replacement_retires_dependent_conclusion_not_observation(self):
        root = self.capture()
        prior = self.transcript(1,False)
        at = trajectory.stamp()
        version = self.log.history.version
        with self.ledger.db:
            trajectory.transaction(self.ledger.db)
            self.log.record("pending","test",{},[prior])
            self.log.record("performed","test",{},kind="receipt")
        last = self.transcript(2,True)
        h = self.log.history
        self.assertIsNotNone(h.available(prior,at,known=version))
        self.assertIsNone(h.available("pending",trajectory.stamp()))
        self.assertIsNotNone(h.available("performed",trajectory.stamp()))
        self.assertEqual(h.roots[last],h.roots[prior])
        self.assertEqual(h.roots[last],{root})
        other = trajectory.Journal(self.ledger,self.net,"w","l",readonly=True)
        self.assertEqual(av_state.Percepts(other).status(),self.p.status())
        self.assertEqual(len(self.p.a.voices),1)

    def test_interpretation_cannot_bridge_a_device_gap(self):
        self.capture()
        self.capture(12800,True)
        with self.assertRaisesRegex(ValueError,"missing samples"):
            self.transcript(1,True,end=18000)

    def test_no_cosine_across_incompatible_versions(self):
        a = av_recall.Contact("first","old",np.ones(384),1.,None)
        b = av_recall.Contact("later","new",np.ones(384),2.,None)
        self.assertIsNone(av_recall.similarity(a,b))

    def test_recheck_is_not_another_sample_or_independent_witness(self):
        self.capture()
        first = dict(kind="transcript",channel="system.monitor/1",encoder=VOICE,
                     version=1,final=True,reason="endpoint",text="识别模",
                     start=0,end=10240,captured=time.time())
        uid = self.publish(first)
        new = dict(first,encoder=REVIEW,reason="review",version=2,
                   changed=True,text="识别模型")
        with self.assertRaisesRegex(ValueError,"identical final"):
            self.publish(dict(new,end=10000))
        with self.assertRaisesRegex(ValueError,"identical final"):
            self.publish(dict(new,changed=False))
        last = self.publish(new)
        self.assertIsNone(self.log.history.available(uid,trajectory.stamp()))
        self.assertEqual(self.log.read(last)["review_of"],uid)
        self.assertEqual(self.log.history.roots[uid],self.log.history.roots[last])
        self.assertEqual(self.p.counters["received_samples"],10240)
        self.assertEqual(self.p.counters["disagreed"],1)
        with self.assertRaisesRegex(ValueError,"identical final"):
            self.publish(dict(new,version=3,changed=False))
        self.assertEqual(av_state.Percepts(self.log).status(),self.p.status())

    def test_deliberate_reinspection_is_bound_to_the_slot_and_source(self):
        self.capture()
        ref = self.transcript(1,True)
        effects = operations.Slot(Path(self.root.name),None)
        self.addCleanup(effects.close)
        effects.tools.append("listen")
        order = dict(id="effect:"+"f"*64,scope=None,tool="listen",issued=trajectory.stamp())
        with self.assertRaises(ValueError):
            av_listen.prepare(self.log,ref,"another")
        bound = av_listen.prepare(self.log,ref,"tap")
        effects.submit(order,self.log.history,bound)
        out = []
        ring = av_hearing.Ring(1)
        ring.append(0,np.zeros(10240,np.int16))
        lane = SimpleNamespace(listener=SimpleNamespace(ring=ring))
        reviewer = av_review.Review(None,out.append,lambda _:lambda pcm:"同一段")
        reviewer.worker.start()
        for _ in range(2):
            reviewer.ask(effects.listening.intent)
        reviewer.dispatch({bound["channel"]:lane})
        reviewer.finish()
        self.assertEqual(len(out),1)
        row = out[0]
        key = self.publish(row)
        self.assertEqual(self.log.history.roots[ref],self.log.history.roots[key])
        effects.listening.match("tap",dict(row,end=8000),key)
        self.assertIsNone(effects.take())
        effects.listening.match("tap",row,key)
        receipt = effects.take()
        self.assertEqual(receipt["status"],"confirmed")
        self.assertEqual(receipt["effect"],order["id"])
        self.assertIsNone(effects.take())
        ring.append(10240,np.zeros(16000,np.int16))
        reviewer.submit(ring,dict(bound,effect=order["id"]))
        self.assertEqual(out[-1]["reason"],"expired")

    def test_matching_review_keeps_first_appearance(self):
        self.capture()
        before = dict(kind="transcript",channel="system.monitor/1",encoder=VOICE,
                     version=1,final=True,reason="limit",text="明天",
                     start=0,end=10240,captured=time.time())
        uid = self.publish(before)
        second = self.publish(dict(before,encoder=REVIEW,version=2,changed=False,reason="review"))
        self.assertIsNotNone(self.log.history.available(uid,trajectory.stamp()))
        self.assertEqual(self.log.history.roots[uid],self.log.history.roots[second])
        self.assertEqual(self.p.counters["disagreed"],0)


@unittest.skipUnless(os.getenv("PISCES_AV_ASSETS"),"requires pinned local AV01 assets")
class Models(unittest.TestCase):
    def test_valid_pixel_coverage_for_edges(self):
        from .av_encoders import DINO
        img = Image.new("RGB",(208,96))
        model = DINO(os.environ["PISCES_AV_ASSETS"])
        p = model(img,(464,584,208,96))
        self.assertAlmostEqual(float(p.weights.sum()*196),208*96,places=2)
        self.assertLess(float(p.weights[-1,-1]),1.)
        xy = p.centers()
        self.assertLess(float(xy[...,0].max()),672)
        self.assertLess(float(xy[...,1].max()),680)
        self.assertEqual(tuple(p.vectors.shape),(7,15,384))
