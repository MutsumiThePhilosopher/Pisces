from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audible_focus import HeardLocation
from contrast_strip import strip
from panel_grade import grade
from panel_listener import view
from panel_replay import command
from panel_scene import schedule


class Coupling(unittest.TestCase):
    def test_sound_alone_after_practice(self):
        surface = np.zeros((128, 192, 3), np.uint8)
        self.assertIsNone(view(None, surface, None))
        learner = HeardLocation()
        learner.see(0, surface)
        for t in range(180, 16500, 180):
            if t % 4140 == 180:
                learner.cue(t, 7, "repeated")
            current = surface.copy()
            if t < 12000 and 180 <= t%4140 < 1350:
                current[16:48, 48:112] = 160
            for row in learner.see(t,current):
                if t < 12000:
                    self.assertIsNone(row["guess"])
                else:
                    self.assertEqual(row["guess"],[48,16,112,48])
                    self.assertFalse(row["checked"])
        self.assertEqual(len(learner.learned[7]),4)

    def test_swapping_and_fresh_motion(self):
        f = np.zeros((192,208,3), np.uint8)
        for action, expected in (("exchange",False),("normal",True)):
            worker = HeardLocation()
            worker.see(0, f)
            for key,x in enumerate((1,7)):
                learned = np.zeros((12,13),bool)
                learned[1:3,x:x+4] = True
                worker.learned[key].extend([learned]*4)
            worker.cue(150,0,"segment", intervention=action)
            after = f.copy()
            after[16:48,16:80]=255
            self.assertFalse(worker.see(180,after))
            hit, = worker.see(540, after)
            self.assertEqual(hit["checked"],expected)
            self.assertFalse(worker.see(600,after))
            worker.see(5300,after)
            self.assertIsNone(worker.expected(0,5300))

    def test_same_strokes_on_both_backgrounds(self):
        f = np.zeros((44,198,3),np.uint8)
        f[:] = np.arange(44, dtype=np.uint8)[:,None,None]+22
        f[0] = f[-1] = 211
        f[:,6] = 196
        f[13:28,17:24] = 111
        f[12:23,57:102:4] += 125
        original = f.copy()
        a, b = strip(f), strip(255-f)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(f,original)
        self.assertLess(a.shape[1],80)
        self.assertTrue(np.all(a[:5]==255))
        self.assertTrue((a==0).any())
        self.assertEqual(strip(f[:1]).shape,f[:1].shape)

    def test_no_answer_key_or_sound_templates(self):
        cmd = [str(v) for v in command(None)]
        for secret in ("panel_scene.py","panel_grade.py","panel_protocol.json","panel_books.json",
                       "trace.json","output.pcm","panel_apps.py"):
            self.assertFalse(any(v.endswith(secret) for v in cmd))
        self.assertEqual(cmd[cmd.index("/usr/share/sounds")-1],"--tmpfs")
        self.assertIn("--unshare-all",cmd)
        jobs = list(schedule(731,0))
        contrast = list(schedule(731,1))
        relevant = [(a,b) for a,b in zip(jobs,contrast) if a["kind"]=="pair"]
        self.assertEqual(len(relevant),22)
        self.assertTrue(all(a["light"]==b["light"] and a["clip"]!=b["clip"] for a,b in relevant))

    def test_control_uses_same_time_and_counts_extra(self):
        truth = dict(titles=["Notes"],boxes=[[6,10,76,40]],prompts=[
            dict(kind="speech", requested=50),
            dict(phase="probe", requested=150, duration=2., kind="pair",light=0),
            dict(phase="probe", requested=4010, duration=2., kind="sound",light=None)])
        labels = json.dumps({"examiner":truth}).encode()
        right = dict(text="Notes",bounds=[0,0,80,40])
        wrong = dict(text="Notes",bounds=[95,0,160,50])
        rows = [dict(at=t-300,decided=t,exchanged=wrong["bounds"],variants={
            "corroborated": right if t==470 else None, "expected":right,
            "change":wrong,"swapped":None}) for t in (470,800,4650,7200)]
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/"trace.json").write_bytes(labels)
            result = grade(p,dict(source=sha256(labels).hexdigest(),decisions=rows))
        self.assertEqual(result["alternative_location"],1)
        counts = {k:v["counts"] for k,v in result["result"].items()}
        self.assertEqual(counts["corroborated"]["pair_read"],1)
        self.assertEqual(counts["expected"]["pair_multiple"],1)
        self.assertEqual(counts["change_at_check"]["pair_wrong_region"],1)
        self.assertEqual(counts["expected"]["sound_unverified"],1)
        self.assertEqual(counts["expected"]["extra"],1)
