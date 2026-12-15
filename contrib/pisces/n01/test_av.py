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
    def test_full_field_forecast_compares_the_same_channel_and_clock(self):
        from . import optics,regulation
        a = np.full((100,160,3),156,np.uint8)
        b = a.copy()
        b[76:82,89,2] -= 36
        got = regulation.activation(a.tobytes(),b.tobytes())
        reading,_ = optics.compare(torch.as_tensor(a[None]),torch.as_tensor(b[None]),weighted_only=True)
        self.assertAlmostEqual(got,float(reading[0,:,0].mean()),7)
        scale = regulation.Scale()
        for i in range(11):
            item = dict(predicted_change=.2,prior=str(i-1),prediction=str(i),elapsed=10.,
                        horizon=10.,gap=i==0,live=i!=0)
            s = scale.observe(str(i),item,(a if i%2==0 else b).tobytes(),{} if i<10 else None)
        self.assertEqual(s["n"],10)
        self.assertNotIn("earlier_adjusted",s["settled"])
        self.assertAlmostEqual(s["adjusted"],got)
        r = scale.observe("11",dict(item,prior="10",prediction="11"),a.tobytes())
        self.assertEqual(r["settled"]["measured"],0.)
        self.assertEqual(r["settled"]["earlier_adjusted"],s["adjusted"])
        s = scale.observe("12",dict(item,prior="11",live=False),b.tobytes())
        self.assertNotIn("settled",s)
        self.assertEqual(s["n"],11)

    def test_pressure_projection_needs_real_follow_up_not_a_status_change(self):
        from . import regulation,physiology
        trace = regulation.Exposure()
        def taken(t=0,value=4000):
            sample = physiology.InteroceptionEvent("headroom","memory-cgroup","bytes",
                                 None if value is None else value*2**20,t*10**6,
                                 coverage=float(value is not None))
            return trace.observe(str(t),sample,dict(steps=10,horizon=60.,floor=768*2**20,
                                 status="exposed",fraction=.2))
        for t in range(0,60,10):
            self.assertEqual(taken(t)["n"],0)
        s = taken(60)
        self.assertEqual((s["n"],s["hit"]),(1,0))
        self.assertEqual(taken(70,None),dict(status="missing"))
        self.assertEqual(taken(135)["n"],1)
        self.assertIsNone(taken(200)["resolved"])

    def test_pointer_device_preserves_shadow_and_excludes_cursor_from_rgb(self):
        from unittest.mock import Mock
        from . import desktop_pointer,passive_source
        from .test_m01 import display
        scope = {"__package__":None,"__name__":"__main__"}
        device = desktop_pointer.bundle()
        exec(compile(device,"<device>","exec"),scope)
        self.assertNotIn("document",scope)
        self.assertNotIn("observe",scope)
        self.assertIsNot(scope["bind"],scope["pointer_bind"])
        pixels = np.full((210,370,3),252,np.uint8)
        pixels[18:,230:240,:] -= np.arange(0,20,2,dtype=np.uint8)[None,:,None]
        pixels[18:,240:,:] = [148,191,206]
        frame = display(pixels)
        source = scope["Refresh"] = Mock()
        source.return_value.grab.return_value = frame
        info,block = scope["view"]({"box":[213,15,57,151]})
        source.return_value.close.assert_called_once()
        wide = passive_source.wide(passive_source.native(frame,None)[0])
        self.assertEqual(info["raster_source"],"x-root/v1")
        self.assertEqual(visual_memory.picture(block).tobytes(),pixels[15:166,213:270].tobytes())
        self.assertEqual(scope["view"]({})[1]["seal"],wide["sha256"])
        source.return_value.grab.side_effect = ValueError("no_screen")
        with self.assertRaises(ValueError):
            scope["view"]({})
        self.assertEqual(source.return_value.close.call_count,3)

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

    def test_registered_gaze_and_sound_share_the_actual_working_set(self):
        from . import activities as a,av_interests,working_memory as wm
        heard = dict(依据="e1",距采样秒=3.,暂定转写="听不太清")
        detail = dict(source="eye",view="pixels",
                      area=dict(rect=[450,30,81,83],shape=[1280,800],sites=[[480,70]]))
        overview = dict(source="eye",view="all")
        snap = dict(perception={"contacts":["av:voice"]},tools=["look"],
                    data={"身份":"Pisces","回环里听见的话_身份与内容未核实":[heard]},
                    refs={"e1":"av:voice","e2":"eye"},images=[],default_refs=[],
                    when=30000000,panorama={"ref":"eye"},detail=detail["area"],
                    trigger={"kinds":["sound"]},grounding=dict(visible={"内存":3201}))
        focus = av_focus.Focus()
        frames = focus.allocate(snap,[overview,detail])
        self.assertEqual(frames,[overview,detail])
        self.assertNotIn("focus",snap)
        av_focus.register(snap,frames)
        snap["shown"] = [dict(ref="e2",view=f["view"]) for f in frames]
        msg = wm.prompt(snap,[dict(ref="e2"),dict(ref="e2")])
        self.assertIn("听不太清",msg)
        self.assertIn("3201",msg)
        q = a.parse('{"attend":"图二","question":"这个位置有什么变化？"}')
        self.assertEqual(a.dispatchable(q,snap),({},["eye"]))
        point = av_interests.bind(q,snap)
        self.assertEqual(point["rect"],detail["area"]["rect"])
        focus.considered(dict(request=q,attention=point),"author")
        self.assertIsNone(focus.resume(41000000,[100,100]))
        self.assertEqual(focus.resume(41000000)["view"],"pixels")
        newer = dict(snap,when=41000000)
        focus.allocate(newer,[overview,dict(detail,view="changed")])
        self.assertFalse(newer["directed"]["同范围画面像素一致"])
        self.assertEqual(newer["directed_by"],"author")
        focus.bound(newer)
        self.assertIsNone(focus.resume(42000000))
        with self.assertRaises(ValueError):
            a.dispatchable(a.parse('{"attend":"图三"}'),snap)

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

    def test_own_activity_keeps_its_checkpoint_across_a_distraction(self):
        from . import activities as a
        tasks = a.Activities()
        request = a.parse('{"activity":"查旧资料","goal":"确认时间","resume_when":"收到更新",'
                          '"reason":"仍在等资料","revisit_s":120}')
        tasks.put(tasks.reflect(request,"old",100))
        tasks.put(tasks.reflect(dict(activity="读新材料"),"new",200))
        self.assertEqual(list(tasks.times()),[("a1",120000100,"old")])
        tasks.put(tasks.reflect(dict(activity="a1",question="几点？"),"then",300))
        self.assertEqual(tasks.get()["resume_when"],"收到更新")
        self.assertEqual(tasks.authored["a1"]["goal"],"old")
        self.assertIsNone(tasks.get()["request"])
        tasks.put(tasks.reflect(dict(done=True,reason="已确认"),"done",400))
        self.assertEqual(list(tasks.times()),[])
        self.assertEqual(tasks.get()["phase"],"finish")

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

    def test_extent_uses_native_edges_before_downsampling(self):
        from .av_layout import edge_contacts
        from PIL import ImageDraw
        frame = Image.new("RGB",(636,310),(235,235,235))
        draw = ImageDraw.Draw(frame)
        draw.line((0,0,0,309),fill="black")
        for y in (38,67,90):
            draw.rectangle((570,y,635,y+4),fill="black")
        draw.point((401,0),fill="black")
        self.assertEqual(edge_contacts(frame),{"右":{"段数":3,
                         "边缘像素区间":[[38,42],[67,71],[90,94]]}})
        self.assertFalse(edge_contacts(frame.crop((2,100,636,310))))

    def test_partly_covered_surface_is_not_a_restored_screenshot(self):
        from .av_overlap import texture,compare
        from PIL import ImageDraw
        old = Image.new("RGB",(520,370),"white")
        draw = ImageDraw.Draw(old)
        for y in range(20,325,31):
            draw.text((15,y),"An earlier note with an unsolved question. "*2,fill="black")
        current = old.copy()
        tex = texture(old)
        self.assertIsNone(compare(tex,texture(current)))
        current.paste((183,188,189),(217,116,520,370))
        link = compare(tex,texture(current))
        self.assertGreater(link["shared"],0)
        self.assertGreater(link["lost"],0)
        self.assertIsNone(compare(tex,texture(Image.new("RGB",old.size,"white"))))

    def test_source_of_current_action_is_never_the_recalled_screen(self):
        from . import pointer
        focus = av_focus.Focus()
        snap = dict(perception=dict(contacts=[]),images=[],refs={},data={},default_refs=[],
                    when=27_000_000,trigger=dict(kinds=["visual"]),
                    panorama=dict(ref="other",shape=[800,600],rect=[0,0,800,600]),
                    overlap_bid=dict(key="overlap/image",shape=[800,600],old="yesterday",current="now",
                         now=26.,rect=[410,190,300,240],score=.9,
                         stats=dict(total=51,shared=22,lost=25)))
        focus.allocate(snap,[])
        self.assertEqual(snap["detail"]["ref"],"now")
        self.assertEqual(snap["default_refs"],["now","yesterday"])
        self.assertNotIn("panorama",snap)
        with self.assertRaises(ValueError):
            pointer.anchor(None,snap,dict(action="click",x=45,y=50))

    def test_photo_rich_page_keeps_the_full_field_and_replays(self):
        from . import sensory,passive_source
        import sqlite3
        # A dense viewport with a picture, then a small local update.
        w,h = 1440,900
        page = np.full((h,w,3),245,dtype=np.uint8)
        rng = np.random.default_rng(41)
        page[140:540,150:670] = rng.integers(256,size=(400,520,3),dtype=np.uint8)
        def frame():
            planes = [page[:,:,n].tobytes() for n in range(3)]
            return passive_source.wide((w,h,planes),limit=None)
        first = frame()
        self.assertGreater(len(first["rgb"]),524288)
        page[180:196,1010:1056] = [23,45,180]
        current = frame()
        patch = av_source.residual(current,first)
        self.assertIn("delta",patch)
        row = dict(shape=[w,h],canvas=patch,sha256="field")
        av_relay.restore_canvas(row,first)
        self.assertEqual(sensory.native_field(row),page.tobytes())
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE TABLE neural_blob(id TEXT PRIMARY KEY,data BLOB NOT NULL)")
            with db:
                trajectory.transaction(db)
                key = trajectory.attachment(db,trajectory.canonical(row).encode(),
                                            limit=sensory.FIELD_LIMIT)
            self.assertEqual(sensory.packet_at(db,key),row)
            with self.assertRaises(ValueError):
                sensory.native_field(dict(row,shape=[160,100]))
        finally:
            db.close()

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

    def test_comparison_captions_refer_only_to_displayed_images(self):
        from . import activities as a,working_memory
        snap = dict(refs=dict(e2="other",e5="present",e9="past"),when=80_000_000,
                    overlap=dict(earlier=17.,now=78.,rect=[0,0,80,130],shape=[600,400],
                                 edges={},old="past",current="present"),
                    tools=[],focus=dict(material={}),default_refs=[])
        frames = [dict(ref="e9"),dict(ref="e5")]
        with self.assertRaises(ValueError):
            working_memory.juxtapose(snap,{},frames[::-1],"")
        working_memory.juxtapose(snap,{},frames,"")
        for term in ("图二","图2","2"):
            req = a.parse(json.dumps(dict(refs=[term],finding="different")))
            self.assertEqual(a.dispatchable(req,snap)[1],["present"])
            with self.assertRaises(ValueError):
                a.dispatchable(req,dict(snap,figure_refs={}))
        req = a.parse('{"refs":["图一","图二","e2"]}')
        self.assertEqual(a.dispatchable(req,snap)[1],["past","present","other"])

    def test_actual_pointer_premultiplication_clipping_and_age(self):
        from . import av_pointer_view as pv
        frame = Image.new("RGB",(480,280),(10,80,100))
        # The hot pixel is right on the screen edge; a second test uses a crop.
        raw = bytes([128,128,0,0]*4)
        sprite = dict(format="xfixes-argb/1",shape=[2,2],hot=[1,1],point=[0,0],
                     sampled=123.02,pixels=base64.b64encode(zlib.compress(raw)).decode(),
                     sha256=sha256(raw).hexdigest())
        merged,reading = pv.compose(frame,sprite,[480,280],123.,[0,0,480,280])
        self.assertEqual(frame.getpixel((0,0)),(10,80,100))
        self.assertEqual(merged.getpixel((0,0)),(133,40,50))
        self.assertEqual(merged.getpixel((1,0)),frame.getpixel((1,0)))
        self.assertEqual(reading["point"],[0,0])
        crop = frame.crop((50,0,480,280))
        self.assertIsNone(pv.compose(crop,sprite,[480,280],123.,[50,0,430,280])[1])
        with self.assertRaises(ValueError):
            pv.compose(frame,sprite,[480,280],125.,[0,0,480,280])
        with self.assertRaises(ValueError):
            pv.decode(dict(sprite,hot=[3,2]),[480,280],123.)
        with self.assertRaises(ValueError):
            pv.validate_camera(dict(camera=dict(layer=sprite,cursor=dict(sprite,point=[0,1])),
                                    shape=[480,280],acquired=123.))

    def test_latest_camera_position_is_not_an_unconfirmed_motor_effect(self):
        from .av_consequence import position
        log = SimpleNamespace(history=SimpleNamespace(available=lambda k,t:True),
                     read=lambda k:dict(tool="mouse",status="unknown"))
        measurement = dict(uid="frame",point=[45,34],shape=[120,90],sampled=100.)
        check = position(log,["order"],103000000,str,measurement)
        self.assertEqual(check["最近实测指针"],[45,34])
        self.assertEqual(check["我的一次鼠标操作结果未知"],"order")
        self.assertNotIn("我上次操作鼠标的回执",check)
        self.assertIsNone(position(log,["order"],180000000,str,measurement))

    def test_an_accepted_mouse_request_may_have_zero_displacement(self):
        from .av_consequence import position
        result = dict(current_at_capture=True,cursor=[400,220],earlier_cursor=[400,220],
                      observed=99.,shape=[900,640],action="move")
        log = SimpleNamespace(history=SimpleNamespace(available=lambda k,t:True),
              read=lambda k:dict(tool="mouse",status="confirmed",picture=True,result=result))
        measured = position(log,["result"],101000000,str)
        self.assertEqual(measured["我上次操作鼠标的回执"]["指针净位移像素"],[0,0])

    def test_a_delayed_capture_is_not_a_gap_between_sources(self):
        from .av_coverage import Freshness,describe
        feed = Freshness()
        def camera(stream,at,received,seq=0):
            feed.accept(stream,dict(seq=seq,acquired=at,terminal=False,sha256="field",monitor=True),
                        round(received*1.e6))
        camera("one",100.,100.1)
        self.assertFalse(describe(feed.summary(101.,99.)))
        # A connection can go away without delivering a last message.
        held = feed.summary(117.,99.)
        self.assertEqual(held["image"],"no_update")
        self.assertEqual(held["sound"],"no_update")
        camera("one",100.6,117.6,1)
        late = feed.summary(118.,99.)
        self.assertEqual(late["image"],"delayed")
        self.assertNotIn("boundary",late)
        self.assertEqual(late["delayed_input"]["peak_s"],17.)
        camera("two",167.829,167.93)
        recovered = feed.summary(168.,None)
        self.assertTrue(recovered["live"])
        self.assertEqual(recovered["sound"],"unseen")
        self.assertEqual(recovered["boundary"]["interval"],67.229)
        camera("three",166.,168.2)
        self.assertLess(feed.summary(168.3,167.)["boundary"]["interval"],0.)

    def test_wall_time_union_does_not_count_an_overlapping_capture_twice(self):
        from .av_timing import distribution,intervals
        result = intervals([(7.,9.),(3.,5.),(4.,6.)])
        self.assertEqual(result["unique_s"],5.)
        self.assertEqual(result["overlap_s"],1.)
        self.assertEqual(result["total_gap_s"],1.)
        self.assertEqual(distribution([.1,.2,.4,.9])["p95"],.9)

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

    def test_only_same_path_confirmations_predict_the_next_inspection(self):
        from . import av_outcomes as effects,activities as a,reappraisal
        from .av_regions import magnify
        db = self.ledger.db
        practice = effects.Practice(self.log)
        image = Image.new("RGB",(400,320),"white")
        sample = dict(box=[0,0,400,320],shape=[400,320],current_at_capture=True,
                      raster_source=effects.SOURCE,observed=20.)
        target = [130,140,96,80]
        request = dict(tool="look",args={})
        def take(ref,im,at):
            record = dict(picture=visual_memory.store(db,visual_memory.pixel_block(im)),
                     tool="look",effect=ref,order="act",status="confirmed",
                     result=dict(sample,observed=at),arrived=round((at+.5)*1.e6))
            self.log.record(ref,a.REPORT,record,at=record["arrived"],kind="receipt")
            return record
        def view(ref,at):
            s = dict(images=[ref],refs=dict(e1=ref),data={},when=at,
                     investigating={"早先范围":target})
            f = visual_memory.encoding(magnify(image.crop((130,140,226,220))),ref,"check/130-140-96-80")
            f["context"] = dict(rect=target)
            s["shown"] = reappraisal.shown(s,[f],[dict(ref="e1")])
            practice.offer(s,[f])
            return s
        with db:
            trajectory.transaction(db)
            take("earlier",image,20.)
            snap = view("earlier",22000000)
            before = practice.plan(snap,request,{},23000000)
            self.assertEqual(before["prediction"]["condition"],"untried")
            image.putpixel((228,153),(40,40,40))
            fresh = take("new",image,25.)
            missing = dict(fresh,result=dict(fresh["result"],raster_source=None))
            self.assertIsNone(effects.settle(db,practice.pending,"new",missing))
            self.assertIsNone(effects.settle(db,practice.pending,"new",dict(fresh,status="unknown")))
            measured = practice.deliver(dict(vision=before),"new",fresh)
            self.assertEqual(measured["center"]["changed"],0)
            self.assertEqual(measured["ring"]["changed"],1)
            self.assertIsNone(measured["scores"]["center"])
            practice.remember("seen:new",measured)
            snap = view("new",27000000)
            self.assertEqual(snap["action_history"]["实测"][0]["周边有像素差异次数"],1)
            estimate = practice.plan(snap,request,{},28000000)["prediction"]
            self.assertEqual(estimate["condition"],"same_view")
            self.assertLess(estimate["center"]["probability"],estimate["ring"]["probability"])
            self.assertEqual(len(list(effects.distinct([measured,measured],28000000))),1)
            self.assertEqual(len(list(practice.earlier(23000000))),0)
            other = dict(tool="mouse",args=dict(action="move",x=210,y=185))
            self.assertEqual(practice.plan(snap,other,other["args"],29000000)["prediction"]["count"],0)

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

    def test_pointer_input_is_independent_from_click_verification_image(self):
        from . import av_pointer_view as pv
        image = Image.new("RGB",(640,480),"white")
        block = visual_memory.pixel_block(image)
        raw = bytes([255,0,0,0]*128)
        block["layer"] = dict(format="xfixes-argb/1",shape=[8,16],hot=[1,0],point=[10,40],
                     sampled=100.02,pixels=base64.b64encode(zlib.compress(raw)).decode(),
                     sha256=sha256(raw).hexdigest())
        r = dict(shape=[640,480],box=[0,0,640,480],current_at_capture=True,
                 observed=100.,cursor=[10,40])
        db = self.ledger.db
        with db:
            trajectory.transaction(db)
            record = visual_memory.store(db,block)
            record["layer"] = pv.store(db,block,r)
        view,patch = visual_memory.requested(db,dict(picture=record,result=r),image,"now")
        self.assertEqual(patch["context"]["rect"],[0,0,256,168])
        self.assertEqual(patch["cursor_layer"]["point"],[10,40])
        self.assertNotEqual(view["view"],visual_memory.encoding(image,"now","requested-view")["view"])
        self.assertEqual(visual_memory.retrieve(db,record).tobytes(),image.tobytes())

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

    def test_attention_reuses_the_heard_interval_without_a_desktop_effect(self):
        from . import ordinary,native_memory,activities as a
        root = self.capture()
        source = self.transcript(1,True)
        focus = dict(source=source)
        self.assertIsNone(av_listen.attend(self.log,focus,"old-stream","old"))
        self.assertEqual(focus["hearing"],"outside-current-buffer")
        focus = dict(source=source)
        job = av_listen.attend(self.log,focus,"tap","reflection")
        with self.ledger.db:
            trajectory.transaction(self.ledger.db)
            self.log.record(job.author,a.INNER,dict(attention=focus),[source])
        row = dict(kind="inspection",encoder=REVIEW,text="欢迎大家来听",
                   **{k:v for k,v in job.intent.items() if k!="capture_source"})
        key = self.publish(row)
        brain = ordinary.Brain.__new__(ordinary.Brain)
        brain.db,brain.log,brain.rehearing = self.ledger.db,self.log,job
        alerts = []
        brain.notify = lambda *args:alerts.append(args)
        job.match("tap",dict(row,start=1),key)
        brain.review_hearing()
        self.assertFalse(alerts)
        job.match("tap",row,key)
        brain.review_hearing()
        brain.review_hearing()
        self.assertIsNone(brain.rehearing)
        [(kind,ref)] = alerts
        self.assertEqual(kind,"sound")
        self.assertEqual(self.log.history.roots[ref],{root})
        event = self.log.history.available(ref,trajectory.stamp())
        self.assertIn(row["text"],native_memory.visible_text(event,self.log.read(ref),self.log))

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
