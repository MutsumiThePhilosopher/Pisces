"""Temporal bookkeeping, grouping and prequential scoring. No semantic scripts."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from ledger import Ledger
from . import av_dynamics as d,av_features,av_state,trajectory,world
from .av_assets import VISION


def frame(i,*,rect=(30,20,44,36)):
    vec = np.zeros(384,dtype=np.float32)
    vec[i%2] = 1.
    return d.Frame("f"+str(i),float(i),str(i%2),vec,rect,(360,240),"primary","detail")


def proposal(frames,issued):
    return dict(basis=[f.uid for f in frames],schema=d.FORMAT,
                model="e"*64,issued_us=issued,seconds=1.,
                probabilities=[.1,.25,.10,.15,.15,.20,.05])


class Temporal(unittest.TestCase):
    def test_one_field_and_one_target_even_if_several_frames_match(self):
        seen = [frame(i) for i in range(1,7)]
        x,period = d.example(seen)
        self.assertEqual(x.shape,(6,d.INPUTS))
        self.assertEqual(period,1.)
        hit = d.target(seen,frame(7))
        self.assertEqual(hit.tolist(),[False,True,False,True,False,True,False])
        r = d.outcome(proposal(seen,6100000),seen,frame(7))
        self.assertEqual(r["probability"],.6)
        self.assertTrue(r["predicted"])
        with self.assertRaises(ValueError):
            d.target(seen,frame(7,rect=(65,20,44,36)))
        with self.assertRaises(ValueError):
            d.example(seen[:-1]+[frame(300)])

    def test_no_credit_for_lookahead_or_implicit_observations(self):
        memory = d.Recurrence()
        seen = [frame(i) for i in range(1,7)]
        for old in seen[:-1]:
            self.assertIsNone(memory.advance(old,None))
        memory.advance(seen[-1],proposal(seen,7100000))
        self.assertIsNone(memory.advance(frame(7),None))
        self.assertEqual(memory.late,1)
        self.assertIsNone(memory.predict(frame(8)))
        self.assertIsNone(memory.advance(frame(8),None))
        self.assertEqual(memory.total,0)
        memory.advance(frame(9),proposal([frame(i) for i in range(4,10)],9010000))
        self.assertIsNone(memory.advance(frame(10,rect=(65,20,44,36)),None))
        memory.clear("secondary")
        self.assertEqual(len(memory.pending),1)
        memory.clear("primary")
        self.assertEqual(memory.expired,1)
        self.assertIsNone(memory.advance(frame(11),None))

    def test_replay_uses_exact_committed_forecast_without_the_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ledger = Ledger(root/"control.sqlite3")
            self.addCleanup(ledger.db.close)
            with torch.random.fork_rng():
                net = world.World(world.Spec(width=12,branches=3,memory=7)).eval()
                model = d.Predictor()
            checkpoint = root/"testing.safetensors"
            save_file(model.state_dict(),str(checkpoint),metadata=dict(
                schema=d.FORMAT,vision=VISION,views="detail",cases="1",train_through="1"))
            log = trajectory.Journal(ledger,net,"w","l")
            state = av_state.Percepts(log,checkpoint)
            t = time.time()
            for i in range(7):
                f = frame(i)
                vec = av_features.pack(f.feature)
                entry = dict(kind="vision",view=f.view,rect=list(f.rect),native=list(f.shape),
                             sample=i,frame=i,encoder=VISION,vector=vec,cached=i>1,
                             pixels=f.pixels,edge=.9,coverage=.95,captured=t-5.4+i,
                             local=[dict(cell=0,vector=vec)])
                packet = dict(av=1,index=i,computed=time.time(),data=entry)
                with patch.object(av_state,"image_parent",return_value="bound"):
                    state.accept("primary",packet,trajectory.stamp())
                    state.accept("primary",packet,trajectory.stamp())
            issued = [json.loads(body).get("forecast") for body, in ledger.db.execute(
                "SELECT body FROM audit WHERE kind='percept' ORDER BY seq")]
            self.assertEqual([bool(r) for r in issued],[False]*5+[True,True])
            self.assertEqual(state.temporal.total,1)
            other = trajectory.Journal(ledger,net,"w","l",readonly=True)
            offline = av_state.Percepts(other)
            self.assertEqual(offline.temporal.total,1)
            self.assertEqual(offline.temporal.recent,state.temporal.recent)
            self.assertEqual(offline.temporal.pending,state.temporal.pending)
            self.assertEqual(offline.v.last,state.v.last)
            self.assertEqual(offline.tail,state.tail)
            self.assertIsNone(offline.temporal.network)
            self.assertEqual(offline.v.last[-1]["learned"]["basis"],"av:primary:5")


if __name__=="__main__":
    unittest.main()
